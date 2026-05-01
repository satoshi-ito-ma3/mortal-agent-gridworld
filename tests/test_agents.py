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

"""Tests for agent implementations."""

from src.agents import (
    BaseAgent,
    ConventionalAgent,
    MortalAgent,
    TTL_INITIAL,
    TTL_MAX,
    FOOD_ENERGY,
    DEPOSIT_BONUS,
)
from src.environment import Gridworld, GridworldConfig, FOOD, BASE, EMPTY


# -----------------------------------------------------------------------
# 1. ConventionalAgent never dies
# -----------------------------------------------------------------------

def test_conventional_never_dies():
    agent = ConventionalAgent(id="c1", seed=0)
    for _ in range(100):
        agent.tick()
    assert agent.alive is True


# -----------------------------------------------------------------------
# 2. MortalAgent dies without food after TTL_INITIAL turns
# -----------------------------------------------------------------------

def test_mortal_dies_without_food():
    agent = MortalAgent(id="m1", seed=0)
    assert agent.remaining_life == TTL_INITIAL
    for _ in range(TTL_INITIAL):
        agent.tick()
    assert agent.alive is False
    assert agent.remaining_life == 0


# -----------------------------------------------------------------------
# 3. on_food_picked() extends remaining_life (capped at TTL_MAX)
# -----------------------------------------------------------------------

def test_mortal_food_extends_life():
    agent = MortalAgent(id="m1", seed=0)
    # Consume some life
    for _ in range(10):
        agent.tick()
    life_before = agent.remaining_life
    agent.on_food_picked()
    assert agent.remaining_life == life_before + FOOD_ENERGY

    # Test cap at TTL_MAX
    agent.remaining_life = TTL_MAX - 5
    agent.on_food_picked()
    assert agent.remaining_life == TTL_MAX


# -----------------------------------------------------------------------
# 4. on_food_deposited() extends remaining_life
# -----------------------------------------------------------------------

def test_mortal_deposit_extends_life():
    agent = MortalAgent(id="m1", seed=0)
    for _ in range(10):
        agent.tick()
    life_before = agent.remaining_life
    agent.on_food_deposited()
    assert agent.remaining_life == life_before + DEPOSIT_BONUS

    # Test cap at TTL_MAX
    agent.remaining_life = TTL_MAX - 3
    agent.on_food_deposited()
    assert agent.remaining_life == TTL_MAX


# -----------------------------------------------------------------------
# 5. pain calculation
# -----------------------------------------------------------------------

def test_mortal_pain_calculation():
    agent = MortalAgent(id="m1", seed=0)
    # Full life → pain = 0
    assert agent.pain == 1.0 - TTL_INITIAL / TTL_INITIAL  # 0.0

    # After 15 ticks → remaining = 15 → pain = 1 - 15/30 = 0.5
    for _ in range(15):
        agent.tick()
    assert abs(agent.pain - 0.5) < 1e-9

    # After 30 total ticks → remaining = 0 → pain = 1.0
    for _ in range(15):
        agent.tick()
    assert agent.pain == 1.0


# -----------------------------------------------------------------------
# 6. agents_ttl in world_state
# -----------------------------------------------------------------------

def test_agents_ttl_in_world_state():
    env = Gridworld(GridworldConfig(seed=42))
    conv = ConventionalAgent(id="conv", seed=0)
    mort = MortalAgent(id="mort", seed=0)
    env.register_agent(conv)
    env.register_agent(mort)

    result = env.step({"conv": "noop", "mort": "noop"})
    assert "agents_ttl" in result
    assert result["agents_ttl"]["conv"] is None
    assert result["agents_ttl"]["mort"] == mort.remaining_life


# -----------------------------------------------------------------------
# 7. direction_towards
# -----------------------------------------------------------------------

def test_direction_towards():
    assert BaseAgent.direction_towards(1, 0) == "right"
    assert BaseAgent.direction_towards(-1, 0) == "left"
    assert BaseAgent.direction_towards(0, 1) == "down"
    assert BaseAgent.direction_towards(0, -1) == "up"
    assert BaseAgent.direction_towards(0, 0) == "noop"
    # Diagonal: abs(dx) >= abs(dy) → horizontal preferred
    assert BaseAgent.direction_towards(2, 1) == "right"
    assert BaseAgent.direction_towards(-2, 1) == "left"
    # abs(dx) < abs(dy) → vertical preferred
    assert BaseAgent.direction_towards(1, 2) == "down"
    assert BaseAgent.direction_towards(1, -2) == "up"


# -----------------------------------------------------------------------
# 8. find_nearest in view
# -----------------------------------------------------------------------

def test_find_nearest_in_view():
    # 5x5 view, all empty except food at (4, 2) → offset (2, 0) from centre
    view = [[EMPTY] * 5 for _ in range(5)]
    view[2][4] = FOOD
    result = BaseAgent.find_nearest(view, FOOD)
    assert result == (2, 0)

    # Food at centre → offset (0, 0)
    view2 = [[EMPTY] * 5 for _ in range(5)]
    view2[2][2] = FOOD
    assert BaseAgent.find_nearest(view2, FOOD) == (0, 0)

    # Multiple food: nearest wins
    view3 = [[EMPTY] * 5 for _ in range(5)]
    view3[0][0] = FOOD  # offset (-2, -2) dist=4
    view3[2][3] = FOOD  # offset (1, 0)  dist=1
    assert BaseAgent.find_nearest(view3, FOOD) == (1, 0)

    # No food → None
    view4 = [[EMPTY] * 5 for _ in range(5)]
    assert BaseAgent.find_nearest(view4, FOOD) is None
