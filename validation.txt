import argparse

import torch

from train import QNetwork, evaluate


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a Nature CNN checkpoint on 500 episodes.")
    parser.add_argument("checkpoint")
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = QNetwork()
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    model.eval()
    scores = evaluate(model, range(200000, 200500))
    print(f"Episodes: {len(scores)}")
    print(f"Mean return: {scores.mean():.2f}/100")
    print(f"Wins: {(scores == 100).sum()}/{len(scores)}")
