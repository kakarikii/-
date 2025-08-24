from __future__ import annotations

import math
import pickle
import random
from pathlib import Path
from typing import Dict, Tuple


class TabularQLearner:
    def __init__(
        self,
        num_actions: int,
        alpha: float = 0.2,
        gamma: float = 0.95,
        epsilon_start: float = 0.2,
        epsilon_min: float = 0.02,
        epsilon_decay: float = 0.999,
        seed: int | None = None,
    ) -> None:
        self.num_actions = num_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.random = random.Random(seed)
        self.q_values: Dict[Tuple[int, int], float] = {}

    @staticmethod
    def encode_state(dx_sign: int, dy_sign: int, has_los: bool, dist_bucket: int) -> int:
        # dx_sign, dy_sign in {-1,0,1} -> map to {0,1,2}
        dx = dx_sign + 1
        dy = dy_sign + 1
        los = 1 if has_los else 0
        # state id in [0, 3*3*2*3)
        return ((dx * 3 + dy) * 2 + los) * 3 + dist_bucket

    def select_action(self, state_id: int) -> int:
        if self.random.random() < self.epsilon:
            return self.random.randrange(self.num_actions)
        # Greedy
        best_a = 0
        best_q = -1e9
        for a in range(self.num_actions):
            q = self.q_values.get((state_id, a), 0.0)
            if q > best_q:
                best_q = q
                best_a = a
        return best_a

    def update(self, state_id: int, action: int, reward: float, next_state_id: int, done: bool) -> None:
        old_q = self.q_values.get((state_id, action), 0.0)
        if done:
            target = reward
        else:
            max_next = max(self.q_values.get((next_state_id, a), 0.0) for a in range(self.num_actions))
            target = reward + self.gamma * max_next
        new_q = (1 - self.alpha) * old_q + self.alpha * target
        self.q_values[(state_id, action)] = new_q

    def decay(self) -> None:
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({
                "num_actions": self.num_actions,
                "alpha": self.alpha,
                "gamma": self.gamma,
                "epsilon": self.epsilon,
                "epsilon_min": self.epsilon_min,
                "epsilon_decay": self.epsilon_decay,
                "q_values": self.q_values,
            }, f)

    @classmethod
    def load(cls, path: str | Path) -> "TabularQLearner":
        with open(path, "rb") as f:
            data = pickle.load(f)
        agent = cls(
            num_actions=data["num_actions"],
            alpha=data["alpha"],
            gamma=data["gamma"],
            epsilon_start=data["epsilon"],
            epsilon_min=data["epsilon_min"],
            epsilon_decay=data["epsilon_decay"],
        )
        agent.q_values = data["q_values"]
        return agent

