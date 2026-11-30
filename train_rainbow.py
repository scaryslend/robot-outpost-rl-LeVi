import argparse
import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim

from env.gym_wrapper import RobotAlienGarden
from rainbow_agent import FrameStackWrapper, PrioritizedReplayBuffer, RainbowNetwork


def get_device():
    return torch.device(
        "cuda" if torch.cuda.is_available() else
        "mps" if torch.backends.mps.is_available() else "cpu"
    )


def make_env(frame_stack=4):
    return FrameStackWrapper(RobotAlienGarden(), k=frame_stack)


@torch.inference_mode()
def evaluate_rainbow(model, seeds, frame_stack=4):
    was_training = model.training
    model.eval()
    env = make_env(frame_stack=frame_stack)
    model_device = next(model.parameters()).device
    scores = []
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        score = 0.0
        while True:
            obs_t = torch.as_tensor(obs[None], device=model_device)
            q_dist = model(obs_t)
            q_values = torch.sum(q_dist * model.support, dim=2)
            action = q_values.argmax(dim=1).item()
            obs, reward, terminated, truncated, _ = env.step(action)
            score += reward
            if terminated or truncated:
                scores.append(score)
                break
    if was_training:
        model.train()
    return np.array(scores)


def train(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = get_device()
    print(f"Training Rainbow on device: {device}, seed: {args.seed}", flush=True)

    env = make_env(frame_stack=args.frame_stack)
    env.action_space.seed(args.seed)

    in_channels = 3 * args.frame_stack
    q_network = RainbowNetwork(
        in_channels=in_channels,
        n_actions=env.action_space.n,
        n_atoms=args.n_atoms,
        v_min=args.v_min,
        v_max=args.v_max,
    ).to(device)

    target_network = RainbowNetwork(
        in_channels=in_channels,
        n_actions=env.action_space.n,
        n_atoms=args.n_atoms,
        v_min=args.v_min,
        v_max=args.v_max,
    ).to(device)
    target_network.load_state_dict(q_network.state_dict())
    target_network.eval()

    optimizer = optim.Adam(q_network.parameters(), lr=args.lr, eps=1.5e-4)

    rb = PrioritizedReplayBuffer(
        capacity=args.buffer_size,
        obs_shape=env.observation_space.shape,
        device=device,
        n_step=args.n_step,
        gamma=args.gamma,
        alpha=0.5,
        beta=0.4,
    )

    obs, _ = env.reset(seed=args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    start_time = time.time()

    with (args.output / "training.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("steps", "validation_mean_survival", "validation_win_rate"))

        for global_step in range(args.total_steps):
            steps = global_step + 1
            rb.beta = min(1.0, 0.4 + global_step * 0.6 / args.total_steps)

            if steps <= args.learning_starts:
                action = env.action_space.sample()
            else:
                q_network.reset_noise()
                with torch.no_grad():
                    obs_t = torch.as_tensor(obs[None], device=device)
                    q_dist = q_network(obs_t)
                    q_values = torch.sum(q_dist * q_network.support, dim=2)
                    action = q_values.argmax(dim=1).item()

            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            rb.add(obs, action, float(reward), next_obs, terminated)

            if done:
                obs, _ = env.reset()
            else:
                obs = next_obs

            if steps > args.learning_starts and steps % args.train_frequency == 0 and rb.size >= args.batch_size:
                q_network.reset_noise()
                target_network.reset_noise()
                data = rb.sample(args.batch_size)

                with torch.no_grad():
                    support = target_network.support
                    next_dist_target = target_network(data.next_observations)
                    next_dist_online = q_network(data.next_observations)

                    next_q_online = torch.sum(next_dist_online * support, dim=2)
                    best_actions = torch.argmax(next_q_online, dim=1)
                    next_pmfs = next_dist_target[torch.arange(args.batch_size), best_actions]

                    gamma_n = args.gamma ** args.n_step
                    tz = (data.rewards + gamma_n * support * (1.0 - data.dones.float())).clamp(
                        q_network.v_min, q_network.v_max
                    )
                    b = (tz - q_network.v_min) / q_network.delta_z
                    l = b.floor().clamp(0, args.n_atoms - 1)
                    u = b.ceil().clamp(0, args.n_atoms - 1)

                    d_m_l = (u.float() + (l == b).float() - b) * next_pmfs
                    d_m_u = (b - l) * next_pmfs

                    target_pmfs = torch.zeros_like(next_pmfs)
                    for i in range(args.batch_size):
                        target_pmfs[i].index_add_(0, l[i].long(), d_m_l[i])
                        target_pmfs[i].index_add_(0, u[i].long(), d_m_u[i])

                dist = q_network(data.observations)
                pred_dist = dist.gather(1, data.actions.unsqueeze(-1).expand(-1, -1, args.n_atoms)).squeeze(1)
                log_pred = torch.log(pred_dist.clamp(min=1e-5, max=1.0 - 1e-5))

                loss_per_sample = -(target_pmfs * log_pred).sum(dim=1)
                loss = (loss_per_sample * data.weights.squeeze()).mean()

                rb.update_priorities(data.indices, loss_per_sample.detach().cpu().numpy())

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(q_network.parameters(), 10.0)
                optimizer.step()

            if steps % args.target_network_frequency == 0:
                target_network.load_state_dict(q_network.state_dict())

            if steps % 2000 == 0 and steps % 10000 != 0:
                sps = int(steps / (time.time() - start_time))
                print(f"... step {steps:6d}/{args.total_steps} ({sps} steps/s)", flush=True)

            if steps % 10000 == 0:
                scores = evaluate_rainbow(q_network, range(100000, 100050), frame_stack=args.frame_stack)
                row = (steps, scores.mean(), (scores == 100).mean())
                writer.writerow(row)
                file.flush()
                print(f"Step {steps:6d} | Mean survival: {row[1]:6.2f}/100 | Win rate: {row[2]*100:5.1f}%", flush=True)

    torch.save(q_network.state_dict(), args.output / "checkpoint.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--total-steps", type=int, default=100000)
    parser.add_argument("--output", type=Path, default=Path("runs/rainbow_s7"))
    parser.add_argument("--frame-stack", type=int, default=2)
    parser.add_argument("--buffer-size", type=int, default=25000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--n-step", type=int, default=3)
    parser.add_argument("--n-atoms", type=int, default=21)
    parser.add_argument("--v-min", type=float, default=0.0)
    parser.add_argument("--v-max", type=float, default=70.0)
    parser.add_argument("--learning-starts", type=int, default=1000)
    parser.add_argument("--train-frequency", type=int, default=2)
    parser.add_argument("--target-network-frequency", type=int, default=1000)
    train(parser.parse_args())