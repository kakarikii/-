from __future__ import annotations

import argparse
from typing import Dict, Tuple

from .agent import TabularQLearner
from .env import GridTacticsEnv, EnvConfig


def run_training(episodes: int, seed: int, save_path: str) -> None:
    config = EnvConfig()
    env = GridTacticsEnv(config=config, seed=seed)
    num_actions = len(GridTacticsEnv.ALL_ACTIONS)
    agent_a = TabularQLearner(num_actions=num_actions, seed=seed)
    agent_b = TabularQLearner(num_actions=num_actions, seed=seed + 1)

    for ep in range(episodes):
        env.reset(seed=seed + ep)
        obs = env.get_observation()
        # Map per-agent state ids
        states: Dict[Tuple[int, int], int] = {}
        for (team_id, agent_id), (dx, dy, los, dist_bucket) in obs.items():
            states[(team_id, agent_id)] = TabularQLearner.encode_state(dx, dy, los, dist_bucket)

        done = False
        while not done:
            # Select actions for each agent independently from their team agent
            joint_actions: Dict[Tuple[int, int], int] = {}
            for (team_id, agent_id), state_id in states.items():
                actor = agent_a if team_id == 0 else agent_b
                action = actor.select_action(state_id)
                joint_actions[(team_id, agent_id)] = action

            rewards = env.step(joint_actions)
            next_obs = env.get_observation()
            next_states: Dict[Tuple[int, int], int] = {}
            for (team_id, agent_id), (dx, dy, los, dist_bucket) in next_obs.items():
                next_states[(team_id, agent_id)] = TabularQLearner.encode_state(dx, dy, los, dist_bucket)

            done = env.is_done()

            # Update learners
            for key, state_id in states.items():
                team_id, agent_id = key
                actor = agent_a if team_id == 0 else agent_b
                action = joint_actions[key]
                reward = rewards.get(key, 0.0)
                next_state_id = next_states[key]
                actor.update(state_id, action, reward, next_state_id, done)

            states = next_states
            agent_a.decay(); agent_b.decay()

        if (ep + 1) % max(1, episodes // 10) == 0:
            print(f"Episode {ep+1}/{episodes} - epsA={agent_a.epsilon:.3f} epsB={agent_b.epsilon:.3f}")

    # Save team 0 policy by default
    agent_a.save(save_path)
    print(f"Saved Q-table to {save_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save", type=str, default="checkpoints/q_table.pkl")
    args = parser.parse_args()
    run_training(episodes=args.episodes, seed=args.seed, save_path=args.save)


if __name__ == "__main__":
    main()

