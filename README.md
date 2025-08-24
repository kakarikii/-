AI vs AI Tactical Simulator (Grid-based)

Overview
This is a minimal grid-based tactical simulator inspired by team shooters. Two teams of agents play matches on a small map with walls and cover. Agents learn via self-play Q-learning to move, take cover, get line-of-sight, and shoot. The goal is to eliminate the opposing team.

Features
- Discrete grid environment with random cover
- Two teams, simultaneous actions
- Simple line-of-sight and shooting mechanics
- Tabular Q-learning with epsilon-greedy exploration
- Self-play training and demo match rendering in ASCII

Quickstart
- Python 3.10+

Install deps:
```bash
pip install -r requirements.txt
```

Train briefly (100 episodes):
```bash
python -m ai_tactics.train --episodes 100 --seed 42
```

Run a demo match with the learned policy:
```bash
python -m ai_tactics.play --seed 7 --render
```

Notes
- Training for thousands of episodes generally yields better behavior.
- The simulator is intentionally simple and optimized for clarity.
- Policies are saved to `checkpoints/q_table.pkl` by default.
