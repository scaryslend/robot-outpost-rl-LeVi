import collections
import math
from collections import deque

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class FrameStackWrapper(gym.Wrapper):
    def __init__(self, env, k=2):
        super().__init__(env)
        self.k = k
        self.frames = deque(maxlen=k)
        c, h, w = env.observation_space.shape
        self.observation_space = gym.spaces.Box(
            low=0, high=255, shape=(c * k, h, w), dtype=np.uint8
        )

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        for _ in range(self.k):
            self.frames.append(obs)
        return self._get_obs(), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.frames.append(obs)
        return self._get_obs(), reward, terminated, truncated, info

    def _get_obs(self):
        return np.concatenate(list(self.frames), axis=0)


class NoisyLinear(nn.Module):
    def __init__(self, in_features, out_features, std_init=0.25):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.std_init = std_init

        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features))
        self.weight_sigma = nn.Parameter(torch.empty(out_features, in_features))
        self.register_buffer("weight_epsilon", torch.empty(out_features, in_features))

        self.bias_mu = nn.Parameter(torch.empty(out_features))
        self.bias_sigma = nn.Parameter(torch.empty(out_features))
        self.register_buffer("bias_epsilon", torch.empty(out_features))

        self.reset_parameters()
        self.reset_noise()

    def reset_parameters(self):
        mu_range = 1 / math.sqrt(self.in_features)
        self.weight_mu.data.uniform_(-mu_range, mu_range)
        self.weight_sigma.data.fill_(self.std_init / math.sqrt(self.in_features))
        self.bias_mu.data.uniform_(-mu_range, mu_range)
        self.bias_sigma.data.fill_(self.std_init / math.sqrt(self.out_features))

    def _scale_noise(self, size):
        x = torch.randn(size, device=self.weight_mu.device)
        return x.sign().mul_(x.abs().sqrt_())

    def reset_noise(self):
        epsilon_in = self._scale_noise(self.in_features)
        epsilon_out = self._scale_noise(self.out_features)
        self.weight_epsilon.copy_(epsilon_out.ger(epsilon_in))
        self.bias_epsilon.copy_(epsilon_out)

    def forward(self, input):
        if self.training:
            weight = self.weight_mu + self.weight_sigma * self.weight_epsilon
            bias = self.bias_mu + self.bias_sigma * self.bias_epsilon
        else:
            weight = self.weight_mu
            bias = self.bias_mu
        return F.linear(input, weight, bias)


class RainbowNetwork(nn.Module):
    def __init__(self, in_channels=6, n_actions=101, n_atoms=21, v_min=0.0, v_max=70.0):
        super().__init__()
        self.n_atoms = n_atoms
        self.v_min = v_min
        self.v_max = v_max
        self.delta_z = (v_max - v_min) / (n_atoms - 1)
        self.n_actions = n_actions
        self.register_buffer("support", torch.linspace(v_min, v_max, n_atoms))

        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        conv_output_size = 64 * 6 * 16

        self.value_head = nn.Sequential(
            NoisyLinear(conv_output_size, 512),
            nn.ReLU(),
            NoisyLinear(512, n_atoms),
        )
        self.advantage_head = nn.Sequential(
            NoisyLinear(conv_output_size, 512),
            nn.ReLU(),
            NoisyLinear(512, n_atoms * n_actions),
        )

    def forward(self, x):
        h = self.encoder(x.float() / 255.0)
        value = self.value_head(h).view(-1, 1, self.n_atoms)
        advantage = self.advantage_head(h).view(-1, self.n_actions, self.n_atoms)
        q_atoms = value + advantage - advantage.mean(dim=1, keepdim=True)
        return F.softmax(q_atoms, dim=2)

    def reset_noise(self):
        for module in (self.value_head, self.advantage_head):
            for layer in module:
                if isinstance(layer, NoisyLinear):
                    layer.reset_noise()


PrioritizedBatch = collections.namedtuple(
    "PrioritizedBatch",
    ["observations", "actions", "rewards", "next_observations", "dones", "indices", "weights"],
)


class PrioritizedReplayBuffer:
    """Надёжный и быстрый PER-буфер без сложных деревьев сегментов."""
    def __init__(self, capacity, obs_shape, device, n_step=6, gamma=0.995, alpha=0.5, beta=0.4, eps=1e-6):
        self.capacity = capacity
        self.device = device
        self.n_step = n_step
        self.gamma = gamma
        self.alpha = alpha
        self.beta = beta
        self.eps = eps

        self.buffer_obs = np.zeros((capacity,) + obs_shape, dtype=np.uint8)
        self.buffer_next_obs = np.zeros((capacity,) + obs_shape, dtype=np.uint8)
        self.buffer_actions = np.zeros(capacity, dtype=np.int64)
        self.buffer_rewards = np.zeros(capacity, dtype=np.float32)
        self.buffer_dones = np.zeros(capacity, dtype=np.bool_)
        self.priorities = np.zeros(capacity, dtype=np.float32)

        self.pos = 0
        self.size = 0
        self.max_priority = 1.0
        self.n_step_buffer = deque(maxlen=n_step)

    def _get_n_step_info(self):
        reward = 0.0
        next_obs = self.n_step_buffer[-1][3]
        done = self.n_step_buffer[-1][4]
        for i in range(len(self.n_step_buffer)):
            reward += (self.gamma ** i) * self.n_step_buffer[i][2]
            if self.n_step_buffer[i][4]:
                next_obs = self.n_step_buffer[i][3]
                done = True
                break
        return reward, next_obs, done

    def _insert(self, obs, action, reward, next_obs, done):
        idx = self.pos
        self.buffer_obs[idx] = obs
        self.buffer_next_obs[idx] = next_obs
        self.buffer_actions[idx] = action
        self.buffer_rewards[idx] = reward
        self.buffer_dones[idx] = done
        self.priorities[idx] = self.max_priority ** self.alpha
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def add(self, obs, action, reward, next_obs, done):
        self.n_step_buffer.append((obs, action, reward, next_obs, done))
        if len(self.n_step_buffer) < self.n_step:
            if done:
                self.n_step_buffer.clear()
            return

        r, n_obs, d = self._get_n_step_info()
        self._insert(self.n_step_buffer[0][0], self.n_step_buffer[0][1], r, n_obs, d)

        if done:
            while len(self.n_step_buffer) > 1:
                self.n_step_buffer.popleft()
                r, n_obs, d = self._get_n_step_info()
                self._insert(self.n_step_buffer[0][0], self.n_step_buffer[0][1], r, n_obs, d)
            self.n_step_buffer.clear()

    def sample(self, batch_size):
        prios = self.priorities[:self.size]
        probs = prios / prios.sum()
        indices = np.random.choice(self.size, size=batch_size, p=probs)

        weights = (self.size * probs[indices]) ** (-self.beta)
        weights = weights / weights.max()

        return PrioritizedBatch(
            observations=torch.from_numpy(self.buffer_obs[indices]).to(self.device),
            actions=torch.from_numpy(self.buffer_actions[indices]).to(self.device).unsqueeze(1),
            rewards=torch.from_numpy(self.buffer_rewards[indices]).to(self.device).unsqueeze(1),
            next_observations=torch.from_numpy(self.buffer_next_obs[indices]).to(self.device),
            dones=torch.from_numpy(self.buffer_dones[indices]).to(self.device).unsqueeze(1),
            indices=indices,
            weights=torch.from_numpy(weights.astype(np.float32)).to(self.device).unsqueeze(1),
        )

    def update_priorities(self, indices, priorities):
        priorities = np.abs(priorities) + self.eps
        self.max_priority = max(self.max_priority, float(priorities.max()))
        self.priorities[indices] = priorities ** self.alpha