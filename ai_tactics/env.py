from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


Action = int


@dataclass
class AgentState:
    team_id: int  # 0 or 1
    agent_id: int  # index within team
    x: int
    y: int
    alive: bool = True


@dataclass
class EnvConfig:
    width: int = 11
    height: int = 11
    num_agents_per_team: int = 2
    max_steps: int = 100
    wall_density: float = 0.12
    shot_range: int = 6
    step_penalty: float = -0.01
    kill_reward: float = 1.0
    death_penalty: float = -1.0


class GridTacticsEnv:
    EMPTY = 0
    WALL = 1

    # Actions
    STAY = 0
    UP = 1
    DOWN = 2
    LEFT = 3
    RIGHT = 4
    SHOOT_UP = 5
    SHOOT_DOWN = 6
    SHOOT_LEFT = 7
    SHOOT_RIGHT = 8
    ALL_ACTIONS = [STAY, UP, DOWN, LEFT, RIGHT, SHOOT_UP, SHOOT_DOWN, SHOOT_LEFT, SHOOT_RIGHT]

    def __init__(self, config: EnvConfig, seed: Optional[int] = None):
        self.config = config
        self.random = random.Random(seed)
        self.width = config.width
        self.height = config.height
        self.grid: List[List[int]] = [[self.EMPTY for _ in range(self.width)] for _ in range(self.height)]
        self.team_to_agents: Dict[int, List[AgentState]] = {0: [], 1: []}
        self.step_count = 0
        self._spawn_map_and_agents()

    # Public API
    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self.random.seed(seed)
        self.grid = [[self.EMPTY for _ in range(self.width)] for _ in range(self.height)]
        self.team_to_agents = {0: [], 1: []}
        self.step_count = 0
        self._spawn_map_and_agents()

    def is_done(self) -> bool:
        return self.step_count >= self.config.max_steps or self._team_eliminated(0) or self._team_eliminated(1)

    def get_observation(self) -> Dict[Tuple[int, int], Tuple[int, int, bool, int]]:
        """
        Returns a per-agent observation keyed by (team_id, agent_id).
        Observation is a compact discrete feature tuple:
          (dx_sign, dy_sign, has_line_of_sight, distance_bucket)
        - dx_sign in {-1, 0, 1}
        - dy_sign in {-1, 0, 1}
        - has_line_of_sight bool
        - distance_bucket in {0: close<=2, 1: mid<=4, 2: far>4}
        Uses nearest enemy.
        Dead agents receive a dummy observation (0,0,False,2).
        """
        obs: Dict[Tuple[int, int], Tuple[int, int, bool, int]] = {}
        for team_id, agents in self.team_to_agents.items():
            enemy_team = 1 - team_id
            enemy_positions = [(a.x, a.y) for a in self.team_to_agents[enemy_team] if a.alive]
            for agent in agents:
                if not agent.alive:
                    obs[(team_id, agent.agent_id)] = (0, 0, False, 2)
                    continue
                if not enemy_positions:
                    obs[(team_id, agent.agent_id)] = (0, 0, False, 2)
                    continue
                nearest = min(enemy_positions, key=lambda p: abs(p[0] - agent.x) + abs(p[1] - agent.y))
                dx = nearest[0] - agent.x
                dy = nearest[1] - agent.y
                dx_sign = -1 if dx < 0 else (1 if dx > 0 else 0)
                dy_sign = -1 if dy < 0 else (1 if dy > 0 else 0)
                manhattan = abs(dx) + abs(dy)
                if manhattan <= 2:
                    dist_bucket = 0
                elif manhattan <= 4:
                    dist_bucket = 1
                else:
                    dist_bucket = 2
                has_los = self._has_line_of_sight(agent.x, agent.y, nearest[0], nearest[1])
                obs[(team_id, agent.agent_id)] = (dx_sign, dy_sign, has_los, dist_bucket)
        return obs

    def step(self, joint_actions: Dict[Tuple[int, int], Action]) -> Dict[Tuple[int, int], float]:
        """Apply a joint action for all agents. Returns per-agent rewards."""
        self.step_count += 1
        rewards: Dict[Tuple[int, int], float] = {}
        # Default step penalty for alive agents
        for team_id, agents in self.team_to_agents.items():
            for agent in agents:
                if agent.alive:
                    rewards[(team_id, agent.agent_id)] = self.config.step_penalty
                else:
                    rewards[(team_id, agent.agent_id)] = 0.0

        # First resolve movement
        intended_positions: Dict[Tuple[int, int], Tuple[int, int]] = {}
        for team_id, agents in self.team_to_agents.items():
            for agent in agents:
                if not agent.alive:
                    intended_positions[(team_id, agent.agent_id)] = (agent.x, agent.y)
                    continue
                action = joint_actions.get((team_id, agent.agent_id), self.STAY)
                nx, ny = agent.x, agent.y
                if action == self.UP:
                    ny -= 1
                elif action == self.DOWN:
                    ny += 1
                elif action == self.LEFT:
                    nx -= 1
                elif action == self.RIGHT:
                    nx += 1
                # clamp to grid and avoid walls
                if self._in_bounds(nx, ny) and self.grid[ny][nx] != self.WALL:
                    intended_positions[(team_id, agent.agent_id)] = (nx, ny)
                else:
                    intended_positions[(team_id, agent.agent_id)] = (agent.x, agent.y)

        # Prevent collisions: if multiple agents attempt same tile, they stay
        pos_to_owners: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
        for key, pos in intended_positions.items():
            pos_to_owners.setdefault(pos, []).append(key)
        for pos, owners in pos_to_owners.items():
            if len(owners) > 1:
                # collide -> all stay
                for team_id, agent_id in owners:
                    intended_positions[(team_id, agent_id)] = self._get_agent(team_id, agent_id).x, self._get_agent(team_id, agent_id).y

        # Apply movement
        for team_id, agents in self.team_to_agents.items():
            for agent in agents:
                nx, ny = intended_positions[(team_id, agent.agent_id)]
                agent.x, agent.y = nx, ny

        # Resolve shooting
        # Process in arbitrary but consistent order: team 0 agents then team 1
        for team_id in [0, 1]:
            for agent in self.team_to_agents[team_id]:
                if not agent.alive:
                    continue
                action = joint_actions.get((team_id, agent.agent_id), self.STAY)
                shot_dir: Optional[Tuple[int, int]] = None
                if action == self.SHOOT_UP:
                    shot_dir = (0, -1)
                elif action == self.SHOOT_DOWN:
                    shot_dir = (0, 1)
                elif action == self.SHOOT_LEFT:
                    shot_dir = (-1, 0)
                elif action == self.SHOOT_RIGHT:
                    shot_dir = (1, 0)
                if shot_dir is None:
                    continue
                hit = self._raycast_and_hit(agent, shot_dir)
                if hit is not None:
                    enemy_team_id, enemy_agent_id = hit
                    # rewards
                    rewards[(team_id, agent.agent_id)] += self.config.kill_reward
                    rewards[(enemy_team_id, enemy_agent_id)] += self.config.death_penalty

        return rewards

    def render(self) -> str:
        """Return an ASCII representation of the grid and agents."""
        canvas = [[" "] * self.width for _ in range(self.height)]
        for y in range(self.height):
            for x in range(self.width):
                if self.grid[y][x] == self.WALL:
                    canvas[y][x] = "#"
        for agent in self.team_to_agents[0]:
            if agent.alive:
                canvas[agent.y][agent.x] = "A"
        for agent in self.team_to_agents[1]:
            if agent.alive:
                canvas[agent.y][agent.x] = "B"
        lines = ["".join(row) for row in canvas]
        return "\n".join(lines)

    # Internal helpers
    def _spawn_map_and_agents(self) -> None:
        # Place walls randomly, ensure borders are open
        for y in range(self.height):
            for x in range(self.width):
                if self.random.random() < self.config.wall_density:
                    self.grid[y][x] = self.WALL
        # Carve spawn lanes left and right
        for y in range(self.height):
            self.grid[y][1] = self.EMPTY
            self.grid[y][self.width - 2] = self.EMPTY

        # Spawn team 0 on left, team 1 on right
        self.team_to_agents = {0: [], 1: []}
        for i in range(self.config.num_agents_per_team):
            x0 = 1
            y0 = 1 + 2 * i
            x1 = self.width - 2
            y1 = self.height - 2 - 2 * i
            y0 = max(1, min(self.height - 2, y0))
            y1 = max(1, min(self.height - 2, y1))
            self.team_to_agents[0].append(AgentState(team_id=0, agent_id=i, x=x0, y=y0))
            self.team_to_agents[1].append(AgentState(team_id=1, agent_id=i, x=x1, y=y1))

        # Ensure spawn tiles are empty
        for team_id, agents in self.team_to_agents.items():
            for a in agents:
                self.grid[a.y][a.x] = self.EMPTY

    def _team_eliminated(self, team_id: int) -> bool:
        return all(not a.alive for a in self.team_to_agents[team_id])

    def _in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.width and 0 <= y < self.height

    def _has_line_of_sight(self, x0: int, y0: int, x1: int, y1: int) -> bool:
        if x0 == x1:
            step = 1 if y1 > y0 else -1
            for y in range(y0 + step, y1, step):
                if self.grid[y][x0] == self.WALL:
                    return False
            return True
        if y0 == y1:
            step = 1 if x1 > x0 else -1
            for x in range(x0 + step, x1, step):
                if self.grid[y0][x] == self.WALL:
                    return False
            return True
        return False

    def _raycast_and_hit(self, shooter: AgentState, direction: Tuple[int, int]) -> Optional[Tuple[int, int]]:
        dx, dy = direction
        x, y = shooter.x, shooter.y
        for _ in range(self.config.shot_range):
            x += dx
            y += dy
            if not self._in_bounds(x, y):
                return None
            if self.grid[y][x] == self.WALL:
                return None
            # Check hit
            for enemy in self.team_to_agents[1 - shooter.team_id]:
                if enemy.alive and enemy.x == x and enemy.y == y:
                    enemy.alive = False
                    return (enemy.team_id, enemy.agent_id)
        return None

    def _get_agent(self, team_id: int, agent_id: int) -> AgentState:
        for a in self.team_to_agents[team_id]:
            if a.agent_id == agent_id:
                return a
        raise KeyError(f"Agent not found: team={team_id} id={agent_id}")

