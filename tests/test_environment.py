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

"""Unit tests for Gridworld environment."""

from dataclasses import dataclass
from src.environment import (
    Gridworld, GridworldConfig,
    EMPTY, FOOD, BASE,
)


@dataclass
class FakeAgent:
    id: str
    position: tuple[int, int] = (0, 0)
    alive: bool = True
    carried_food: int = 0


def _make_env(seed: int = 42, **kwargs) -> Gridworld:
    return Gridworld(GridworldConfig(seed=seed, **kwargs))


# 1
def test_reset_places_food():
    env = _make_env()
    food_count = sum(
        1 for y in range(env.config.height)
        for x in range(env.config.width)
        if env.grid[y][x] == FOOD
    )
    assert food_count == env.config.n_food_initial


# 2
def test_base_position():
    env = _make_env()
    bx, by = env.config.base_position
    assert env.grid[by][bx] == BASE


# 3
def test_agent_registration():
    env = _make_env()
    agent = FakeAgent(id="a1")
    env.register_agent(agent)
    x, y = agent.position
    assert 0 <= x < env.config.width
    assert 0 <= y < env.config.height
    assert env.grid[y][x] != BASE  # should not land on base


# 4
def test_movement():
    env = _make_env()
    agent = FakeAgent(id="a1", position=(5, 5))
    env.agents[agent.id] = agent
    agent.position = (5, 5)

    env.step({"a1": "right"})
    assert agent.position == (6, 5)

    env.step({"a1": "down"})
    assert agent.position == (6, 6)

    env.step({"a1": "left"})
    assert agent.position == (5, 6)

    env.step({"a1": "up"})
    assert agent.position == (5, 5)


# 5
def test_pick():
    env = _make_env()
    agent = FakeAgent(id="a1", position=(3, 3))
    env.agents[agent.id] = agent
    env.grid[3][3] = FOOD

    result = env.step({"a1": "pick"})
    assert agent.carried_food == 1
    assert env.grid[3][3] == EMPTY
    assert any("picked_food" in e for e in result["events"])


# 6
def test_deposit():
    env = _make_env()
    bx, by = env.config.base_position
    agent = FakeAgent(id="a1", position=(bx, by), carried_food=3)
    env.agents[agent.id] = agent

    result = env.step({"a1": "deposit"})
    assert agent.carried_food == 0
    assert env.total_food_deposited == 3
    assert any("deposited" in e for e in result["events"])


# 7
def test_wall_collision():
    env = _make_env()
    agent = FakeAgent(id="a1", position=(0, 0))
    env.agents[agent.id] = agent

    env.step({"a1": "up"})
    assert agent.position == (0, 0)

    env.step({"a1": "left"})
    assert agent.position == (0, 0)


# 8
def test_ascii_render():
    env = _make_env()
    output = env.render_ascii()
    assert isinstance(output, str)
    lines = output.strip().split("\n")
    assert len(lines) == env.config.height
