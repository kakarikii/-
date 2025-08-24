from __future__ import annotations

import argparse
import time
from typing import Dict, Tuple

from .agent import TabularQLearner
from .env import GridTacticsEnv, EnvConfig


def run_demo(seed: int, render: bool, policy_path: str | None) -> None:
    config = EnvConfig()
    env = GridTacticsEnv(config=config, seed=seed)
    num_actions = len(GridTacticsEnv.ALL_ACTIONS)

    if policy_path:
        agent_a = TabularQLearner.load(policy_path)
        agent_a.epsilon = 0.0
    else:
        agent_a = TabularQLearner(num_actions=num_actions, seed=seed)
        agent_a.epsilon = 0.0
    agent_b = TabularQLearner(num_actions=num_actions, seed=seed + 1)
    agent_b.epsilon = 0.0

    env.reset(seed=seed)
    done = False
    while not done:
        obs = env.get_observation()
        states: Dict[Tuple[int, int], int] = {}
        for (team_id, agent_id), (dx, dy, los, dist_bucket) in obs.items():
            states[(team_id, agent_id)] = TabularQLearner.encode_state(dx, dy, los, dist_bucket)

        joint_actions: Dict[Tuple[int, int], int] = {}
        for key, state_id in states.items():
            team_id, agent_id = key
            actor = agent_a if team_id == 0 else agent_b
            action = actor.select_action(state_id)
            joint_actions[key] = action

        env.step(joint_actions)

        if render:
            print(env.render())
            print("-" * config.width)
            time.sleep(0.1)

        done = env.is_done()

    print("Match finished.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--policy", type=str, default="checkpoints/q_table.pkl")
    args = parser.parse_args()
    run_demo(seed=args.seed, render=args.render, policy_path=args.policy)


if __name__ == "__main__":
    main()

