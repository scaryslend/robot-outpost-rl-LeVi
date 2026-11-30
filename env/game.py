import random

import numpy as np


class Garden:
    # 5 lanes x 5 cells. 0 wait, 1..75 plant, 76..100 remove.
    COST = (0, 3, 5, 2)  # sunflower, shooter, potato
    LIMIT = 5
    HORIZON = 100
    ZOMBIE_HP = (6, 7)

    def reset(self, seed):
        self.rng = random.Random(seed)
        self.plants = np.zeros((5, 5), dtype=np.int64)
        self.age = np.zeros((5, 5), dtype=np.int64)
        self.potato_hp = np.zeros((5, 5), dtype=np.int64)
        self.plants[2, 0] = 1  # Start with a plant so the loss rule is meaningful.
        self.zombies = []  # [lane, position (0..7), hp]
        self.coins = 5
        self.wave_period = 15
        self.wave_sizes = (1, 1, 2, 2)
        self.zombie_hp = self.ZOMBIE_HP
        self.t = 0
        self.kills = 0
        self.leaks = 0
        self.ended = False
        self.lost = False

    def won(self):
        return self.ended and not self.lost and self.t == self.HORIZON and np.any(self.plants)

    def legal(self):
        mask = np.zeros(101, dtype=bool)
        mask[0] = True
        for kind in (1, 2, 3):
            if self.coins >= self.COST[kind]:
                mask[1 + (kind - 1) * 25:1 + kind * 25] = self.plants.ravel() == 0
        if np.count_nonzero(self.plants) > 1:
            mask[76:] = self.plants.ravel() != 0
        return mask

    def step(self, action):
        if self.ended or not 0 <= action < 101 or not self.legal()[action]:
            raise ValueError('illegal action')
        if 1 <= action <= 75:
            kind = (action - 1) // 25 + 1
            lane, col = divmod((action - 1) % 25, 5)
            self.plants[lane, col] = kind
            self.potato_hp[lane, col] = 3 if kind == 3 else 1
            self.coins -= self.COST[kind]
        elif action >= 76:
            lane, col = divmod(action - 76, 5)
            self.coins = min(self.LIMIT, self.coins + max(1, self.COST[self.plants[lane, col]] // 2))
            self.plants[lane, col] = 0
            self.age[lane, col] = self.potato_hp[lane, col] = 0

        self.t += 1
        reward = 0.0
        for lane, col in np.argwhere(self.plants == 1):
            self.age[lane, col] += 1
            if self.age[lane, col] <= 2 or self.age[lane, col] % 2 == 0:
                self.coins = min(self.LIMIT, self.coins + 1)
            if self.age[lane, col] >= 10:
                self.plants[lane, col] = 0
                self.age[lane, col] = 0
        if self.t % self.wave_period == 0:
            for _ in range(self.rng.choice(self.wave_sizes)):
                self.zombies.append([self.rng.randrange(5), 7, self.rng.choice(self.zombie_hp)])

        if self.t % 2 == 0:
            for lane in range(5):
                for col in np.flatnonzero(self.plants[lane] == 2):
                    candidates = [z for z in self.zombies if z[0] == lane and z[1] > col + 1]
                    if candidates:
                        min(candidates, key=lambda z: z[1])[2] -= 1
        for zombie in self.zombies[:]:
            if zombie[2] <= 0:
                self.zombies.remove(zombie)
                self.kills += 1
        if self.t % 2 == 0:
            eaten = False
            for zombie in self.zombies[:]:
                lane, pos, _ = zombie
                col = pos - 1
                if 0 <= col < 5 and self.plants[lane, col]:
                    self.potato_hp[lane, col] -= 1
                    if self.potato_hp[lane, col] <= 0:
                        self.plants[lane, col] = 0
                        self.age[lane, col] = 0
                        eaten = True
                else:
                    zombie[1] -= 1
                    if zombie[1] <= 0:
                        self.zombies.remove(zombie)
                        self.leaks += 1
                        self.lost = True
            if eaten and not np.any(self.plants):
                self.lost = True
        self.ended = self.lost or self.t >= self.HORIZON
        reward = 0.0 if self.lost else 1.0
        return reward, self.ended
