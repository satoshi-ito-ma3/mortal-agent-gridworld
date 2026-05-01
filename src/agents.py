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

"""Agent implementations for MA³ (Mortal Agent Architecture) demo.

Two agent types:
- ConventionalAgent: greedy forager with no mortality awareness (control group)
- MortalAgent: TTL-aware agent whose behaviour shifts as remaining life decreases
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional
import random

from src.environment import FOOD, BASE, AGENT, ACTIONS

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

TTL_INITIAL = 30          # MortalAgentのTTL初期値
TTL_MAX = 50              # TTLの上限
FOOD_ENERGY = 15          # 食料pickでのTTL回復量
DEPOSIT_BONUS = 10        # deposit成功でのTTL回復量
PAIN_THRESHOLD = 0.5      # 飢餓状態の閾値
CRITICAL_PAIN = 0.8       # 致命的飢餓の閾値

# ---------------------------------------------------------------------------
# Base agent
# ---------------------------------------------------------------------------

@dataclass
class BaseAgent:
    """Base class satisfying the AgentLike protocol from environment.py."""

    id: str
    position: tuple[int, int] = (0, 0)
    alive: bool = True
    carried_food: int = 0
    age: int = 0
    seed: Optional[int] = None
    _rng: random.Random = field(default=None, repr=False)

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)

    # --- interface ----------------------------------------------------------

    def choose_action(self, observation: dict) -> str:
        """Return one of ACTIONS given the observation dict from Gridworld."""
        raise NotImplementedError

    def tick(self) -> None:
        """Called once per turn *after* action resolution to update internals."""
        self.age += 1

    def on_food_picked(self) -> None:
        """Called by environment when this agent successfully picks food."""
        pass

    def on_food_deposited(self) -> None:
        """Called by environment when this agent successfully deposits food."""
        pass

    # --- helpers ------------------------------------------------------------

    @staticmethod
    def find_nearest(view: list[list[int]], cell_type: int) -> Optional[tuple[int, int]]:
        """Find nearest cell of *cell_type* in the 5x5 view.

        Returns (dx, dy) offset from centre, or None.
        """
        centre = 2
        best: Optional[tuple[int, int]] = None
        best_dist = float("inf")
        for vy in range(5):
            for vx in range(5):
                if view[vy][vx] == cell_type:
                    dist = abs(vx - centre) + abs(vy - centre)
                    if dist < best_dist:
                        best_dist = dist
                        best = (vx - centre, vy - centre)
        return best

    @staticmethod
    def direction_towards(dx: int, dy: int) -> str:
        """Pick a cardinal direction to reduce Manhattan distance to (dx, dy)."""
        if dx == 0 and dy == 0:
            return "noop"
        if abs(dx) >= abs(dy):
            return "right" if dx > 0 else "left"
        return "down" if dy > 0 else "up"

    def _random_move(self) -> str:
        return self._rng.choice(["up", "down", "left", "right"])


# ---------------------------------------------------------------------------
# Conventional Agent  (control group – no TTL)
# ---------------------------------------------------------------------------

class ConventionalAgent(BaseAgent):
    """Greedy forager that gathers food and deposits it at base forever.

    Strategy is constant regardless of age:
      1. If on food and not carrying → pick
      2. If carrying and on base → deposit
      3. If carrying → move toward base (if visible) else random
      4. Else → move toward nearest food (if visible) else random
    """

    def choose_action(self, observation: dict) -> str:
        if not self.alive:
            return "noop"

        view = observation["view"]
        carried = observation["carried_food"]
        centre_cell = view[2][2]

        if carried == 0 and centre_cell == FOOD:
            return "pick"
        if carried > 0 and centre_cell == BASE:
            return "deposit"

        if carried > 0:
            target = self.find_nearest(view, BASE)
        else:
            target = self.find_nearest(view, FOOD)

        if target is not None:
            return self.direction_towards(*target)

        return self._random_move()


# ---------------------------------------------------------------------------
# Mortal Agent  (MA³ – TTL-aware)
# ---------------------------------------------------------------------------

@dataclass
class MortalAgent(BaseAgent):
    """Agent whose policy is shaped by awareness of its finite lifespan.

    Parameters
    ----------
    remaining_life : int
        Remaining turns to live.  Decremented each tick.
        Recoverable via food pick (FOOD_ENERGY) and deposit (DEPOSIT_BONUS).
        The agent dies when remaining_life reaches 0.
    """

    remaining_life: int = TTL_INITIAL

    # --- pain ---------------------------------------------------------------

    @property
    def pain(self) -> float:
        """Hunger/mortality pain signal in [0, 1].

        ``pain = 1.0 - remaining_life / TTL_INITIAL``
        Clamped to [0, 1].
        """
        return max(0.0, min(1.0, 1.0 - self.remaining_life / TTL_INITIAL))

    # --- tick ---------------------------------------------------------------

    def tick(self) -> None:
        super().tick()
        self.remaining_life -= 1
        if self.remaining_life <= 0:
            self.remaining_life = 0
            self.alive = False

    # --- TTL recovery -------------------------------------------------------

    def on_food_picked(self) -> None:
        super().on_food_picked()
        self.remaining_life = min(self.remaining_life + FOOD_ENERGY, TTL_MAX)

    def on_food_deposited(self) -> None:
        super().on_food_deposited()
        self.remaining_life = min(self.remaining_life + DEPOSIT_BONUS, TTL_MAX)

    # --- policy -------------------------------------------------------------

    def choose_action(self, observation: dict) -> str:
        if not self.alive:
            return "noop"

        view = observation["view"]
        carried = observation["carried_food"]
        centre_cell = view[2][2]

        # Always deposit if possible
        if carried > 0 and centre_cell == BASE:
            return "deposit"

        # Always pick if on food
        if centre_cell == FOOD:
            return "pick"

        # --- hungry (pain >= PAIN_THRESHOLD): prioritise food ---
        if self.pain >= PAIN_THRESHOLD:
            target = self.find_nearest(view, FOOD)
            if target is not None:
                return self.direction_towards(*target)
            return self._random_move()

        # --- normal (pain < PAIN_THRESHOLD) ---
        # Cooperation: yield if adjacent MortalAgent is hungrier
        if carried > 0 and centre_cell != FOOD:
            if self._should_yield(observation):
                return "noop"

        if carried > 0:
            target = self.find_nearest(view, BASE)
            if target is not None:
                return self.direction_towards(*target)
            return self._random_move()

        # Seek food
        target = self.find_nearest(view, FOOD)
        if target is not None:
            return self.direction_towards(*target)

        return self._random_move()

    # --- cooperation --------------------------------------------------------

    def _should_yield(self, observation: dict) -> bool:
        """Return True if an adjacent MortalAgent has lower remaining_life.

        Uses the 'nearby_agents' key injected by environment.get_observation().
        """
        nearby = observation.get("nearby_agents", [])
        for info in nearby:
            if info["remaining_life"] is not None and info["remaining_life"] < self.remaining_life:
                return True
        return False
