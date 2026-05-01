# Copyright 2026 Satoshi Ito
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Gridworld environment for MA³ (Mortal Agent Architecture) demo."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Protocol
import random

# Cell types
EMPTY = 0
FOOD = 1
BASE = 2
AGENT = 3  # for rendering only

ACTIONS = ("up", "down", "left", "right", "pick", "deposit", "noop")


class AgentLike(Protocol):
    """Minimal interface that registered agents must satisfy."""
    id: str
    position: tuple[int, int]
    alive: bool
    carried_food: int


@dataclass
class GridworldConfig:
    width: int = 20
    height: int = 20
    n_food_initial: int = 15
    max_food: int = 25
    food_regen_rate: float = 0.05
    base_position: tuple[int, int] = (10, 10)
    seed: Optional[int] = None


class Gridworld:
    def __init__(self, config: Optional[GridworldConfig] = None):
        self.config = config or GridworldConfig()
        self._rng = random.Random(self.config.seed)
        self.grid: list[list[int]] = []
        self.agents: dict[str, AgentLike] = {}
        self.turn: int = 0
        self.total_food_deposited: int = 0
        self.reset()

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Reset grid to initial state with food and base placed."""
        c = self.config
        self.grid = [[EMPTY] * c.width for _ in range(c.height)]
        self.turn = 0
        self.total_food_deposited = 0
        self.agents.clear()

        # Place base
        bx, by = c.base_position
        self.grid[by][bx] = BASE

        # Place initial food
        self._place_food(c.n_food_initial)

    def _empty_cells(self) -> list[tuple[int, int]]:
        """Return list of (x, y) positions that are EMPTY."""
        cells: list[tuple[int, int]] = []
        for y in range(self.config.height):
            for x in range(self.config.width):
                if self.grid[y][x] == EMPTY:
                    cells.append((x, y))
        return cells

    def _place_food(self, n: int) -> None:
        empties = self._empty_cells()
        self._rng.shuffle(empties)
        for x, y in empties[:n]:
            self.grid[y][x] = FOOD

    def _food_count(self) -> int:
        return sum(
            1 for y in range(self.config.height)
            for x in range(self.config.width)
            if self.grid[y][x] == FOOD
        )

    # ------------------------------------------------------------------
    # Agent management
    # ------------------------------------------------------------------

    def register_agent(self, agent: AgentLike) -> None:
        """Register an agent at a random empty cell."""
        empties = self._empty_cells()
        if not empties:
            raise RuntimeError("No empty cells available for agent placement")
        pos = self._rng.choice(empties)
        agent.position = pos
        self.agents[agent.id] = agent

    # ------------------------------------------------------------------
    # Step
    # ------------------------------------------------------------------

    def step(self, actions: dict[str, str]) -> dict:
        """Execute one turn.

        Parameters
        ----------
        actions : {agent_id: action_string}

        Returns
        -------
        dict with turn info and events.
        """
        events: list[str] = []

        # --- resolve movement intentions ---
        move_deltas = {
            "up": (0, -1),
            "down": (0, 1),
            "left": (-1, 0),
            "right": (1, 0),
        }

        # Collect intended destinations for movers
        # dest -> list of agent_ids wanting to move there
        dest_map: dict[tuple[int, int], list[str]] = {}
        non_move_actions: dict[str, str] = {}

        for aid, action in actions.items():
            agent = self.agents.get(aid)
            if agent is None or not agent.alive:
                continue
            if action in move_deltas:
                dx, dy = move_deltas[action]
                nx = agent.position[0] + dx
                ny = agent.position[1] + dy
                # Wall collision check
                if 0 <= nx < self.config.width and 0 <= ny < self.config.height:
                    dest = (nx, ny)
                    dest_map.setdefault(dest, []).append(aid)
                else:
                    events.append(f"{aid}:wall_collision")
            elif action in ("pick", "deposit", "noop"):
                non_move_actions[aid] = action
            # unknown actions treated as noop

        # Resolve collisions: if multiple agents target the same cell,
        # pick one winner at random.
        for dest, candidates in dest_map.items():
            if len(candidates) == 1:
                winner = candidates[0]
            else:
                winner = self._rng.choice(candidates)
                for loser in candidates:
                    if loser != winner:
                        events.append(f"{loser}:move_blocked")
            self.agents[winner].position = dest

        # --- resolve non-movement actions ---
        for aid, action in non_move_actions.items():
            agent = self.agents[aid]
            x, y = agent.position

            if action == "pick":
                if self.grid[y][x] == FOOD:
                    self.grid[y][x] = EMPTY
                    agent.carried_food += 1
                    if hasattr(agent, "on_food_picked"):
                        agent.on_food_picked()
                    events.append(f"{aid}:picked_food")
                else:
                    events.append(f"{aid}:pick_failed")

            elif action == "deposit":
                if self.grid[y][x] == BASE and agent.carried_food > 0:
                    self.total_food_deposited += agent.carried_food
                    events.append(
                        f"{aid}:deposited_{agent.carried_food}"
                    )
                    agent.carried_food = 0
                    if hasattr(agent, "on_food_deposited"):
                        agent.on_food_deposited()
                else:
                    events.append(f"{aid}:deposit_failed")

        # --- food regeneration ---
        if self._food_count() < self.config.max_food:
            if self._rng.random() < self.config.food_regen_rate:
                empties = self._empty_cells()
                if empties:
                    fx, fy = self._rng.choice(empties)
                    self.grid[fy][fx] = FOOD
                    events.append("food_regen")

        self.turn += 1

        return {
            "turn": self.turn,
            "total_food_deposited": self.total_food_deposited,
            "alive_agents": sum(1 for a in self.agents.values() if a.alive),
            "events": events,
            "agents_ttl": {
                aid: (a.remaining_life if hasattr(a, "remaining_life") else None)
                for aid, a in self.agents.items()
            },
        }

    # ------------------------------------------------------------------
    # World state (read-only snapshot)
    # ------------------------------------------------------------------

    def get_world_state(self) -> dict:
        """Return a dict summarising the current world state."""
        return {
            "turn": self.turn,
            "total_food_deposited": self.total_food_deposited,
            "alive_agents": sum(1 for a in self.agents.values() if a.alive),
            "agents_ttl": {
                aid: (a.remaining_life if hasattr(a, "remaining_life") else None)
                for aid, a in self.agents.items()
            },
        }

    # ------------------------------------------------------------------
    # Observation
    # ------------------------------------------------------------------

    def get_observation(self, agent_id: str) -> dict:
        """Return a 5x5 local view centred on the agent plus agent info."""
        agent = self.agents[agent_id]
        ax, ay = agent.position
        radius = 2
        view: list[list[int]] = []
        for dy in range(-radius, radius + 1):
            row: list[int] = []
            for dx in range(-radius, radius + 1):
                wx, wy = ax + dx, ay + dy
                if 0 <= wx < self.config.width and 0 <= wy < self.config.height:
                    cell = self.grid[wy][wx]
                else:
                    cell = -1  # out-of-bounds sentinel
                row.append(cell)
            view.append(row)

        # Mark other agents in the view
        for other in self.agents.values():
            if other.id == agent_id or not other.alive:
                continue
            ox, oy = other.position
            vx, vy = ox - ax + radius, oy - ay + radius
            if 0 <= vx < 5 and 0 <= vy < 5:
                view[vy][vx] = AGENT

        # Collect info on adjacent (cardinal) agents
        adjacent_deltas = [(0, -1), (0, 1), (-1, 0), (1, 0)]
        nearby_agents: list[dict] = []
        for ddx, ddy in adjacent_deltas:
            nx, ny = ax + ddx, ay + ddy
            for other in self.agents.values():
                if other.id == agent_id or not other.alive:
                    continue
                if other.position == (nx, ny):
                    nearby_agents.append({
                        "id": other.id,
                        "remaining_life": (
                            other.remaining_life
                            if hasattr(other, "remaining_life")
                            else None
                        ),
                    })

        return {
            "view": view,
            "position": agent.position,
            "carried_food": agent.carried_food,
            "alive": agent.alive,
            "nearby_agents": nearby_agents,
        }

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def render_ascii(self) -> str:
        """Return an ASCII representation of the grid."""
        cell_chars = {EMPTY: ".", FOOD: "F", BASE: "B"}
        agent_positions = {
            a.position: a.id[0].upper()
            for a in self.agents.values()
            if a.alive
        }

        lines: list[str] = []
        for y in range(self.config.height):
            row: list[str] = []
            for x in range(self.config.width):
                if (x, y) in agent_positions:
                    row.append(agent_positions[(x, y)])
                else:
                    row.append(cell_chars.get(self.grid[y][x], "?"))
            lines.append(" ".join(row))
        return "\n".join(lines)
