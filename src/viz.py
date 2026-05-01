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

"""Visualisation helpers for the Mortal Agent Gridworld Streamlit app."""

from __future__ import annotations

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

from src.environment import Gridworld, EMPTY, FOOD, BASE
from src.agents import MortalAgent, PAIN_THRESHOLD, TTL_INITIAL, TTL_MAX


def render_world(
    world: Gridworld,
    agents: list,
    world_label: str,
    show_ttl: bool = False,
) -> plt.Figure:
    """Render a Gridworld as a matplotlib Figure.

    Parameters
    ----------
    world : Gridworld
    agents : list of BaseAgent
    world_label : str – title for the axes
    show_ttl : bool – if True draw TTL bars and colour hungry agents red
    """
    w, h = world.config.width, world.config.height
    fig, ax = plt.subplots(figsize=(4, 4))

    # --- grid background ---
    for y in range(h):
        for x in range(w):
            cell = world.grid[y][x]
            if cell == FOOD:
                ax.add_patch(
                    patches.Circle((x, y), 0.3, color="#4CAF50", zorder=2)
                )
            elif cell == BASE:
                ax.add_patch(
                    patches.Rectangle(
                        (x - 0.35, y - 0.35), 0.7, 0.7,
                        color="#2196F3", zorder=2,
                    )
                )
            else:
                ax.add_patch(
                    patches.Rectangle(
                        (x - 0.5, y - 0.5), 1, 1,
                        facecolor="#EEEEEE", edgecolor="#DDDDDD",
                        linewidth=0.5, zorder=0,
                    )
                )

    # --- agents ---
    for agent in agents:
        x, y = agent.position
        if not agent.alive:
            ax.plot(x, y, marker="x", markersize=10, color="grey", zorder=4)
            continue

        # Colour: red if hungry MortalAgent, else black
        colour = "black"
        if show_ttl and isinstance(agent, MortalAgent) and agent.pain >= PAIN_THRESHOLD:
            colour = "#E53935"

        ax.add_patch(
            patches.Circle((x, y), 0.35, facecolor=colour, edgecolor="white",
                           linewidth=1.2, zorder=4)
        )

        # Carried food indicator
        if agent.carried_food > 0:
            ax.text(x, y - 0.15, "+", color="white", fontsize=8,
                    ha="center", va="center", fontweight="bold", zorder=5)

        # TTL bar
        if show_ttl and isinstance(agent, MortalAgent):
            base_w = 0.5
            bonus_max_w = base_w * ((TTL_MAX - TTL_INITIAL) / TTL_INITIAL)
            total_w = base_w + bonus_max_w
            bar_x = x - 0.25

            if agent.remaining_life <= TTL_INITIAL:
                # Green/red bar: proportion of initial life
                bar_w = base_w * (agent.remaining_life / TTL_INITIAL)
                bar_color = "#4CAF50" if agent.pain < PAIN_THRESHOLD else "#E53935"
                ax.add_patch(
                    patches.Rectangle(
                        (bar_x, y + 0.4), bar_w, 0.12,
                        facecolor=bar_color, zorder=5,
                    )
                )
            else:
                # Green bar: full (TTL_INITIAL)
                ax.add_patch(
                    patches.Rectangle(
                        (bar_x, y + 0.4), base_w, 0.12,
                        facecolor="#4CAF50", zorder=5,
                    )
                )
                # Gold bar: bonus life beyond TTL_INITIAL
                bonus = agent.remaining_life - TTL_INITIAL
                gold_w = bonus_max_w * (bonus / (TTL_MAX - TTL_INITIAL))
                ax.add_patch(
                    patches.Rectangle(
                        (bar_x + base_w, y + 0.4), gold_w, 0.12,
                        facecolor="#DAA520", zorder=5,
                    )
                )

            # Bar background
            ax.add_patch(
                patches.Rectangle(
                    (bar_x, y + 0.4), total_w, 0.12,
                    facecolor="none", edgecolor="grey", linewidth=0.5,
                    zorder=5,
                )
            )

    ax.set_title(world_label, fontsize=12, fontweight="bold")
    ax.set_xlim(-0.5, w - 0.5)
    ax.set_ylim(h - 0.5, -0.5)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    plt.tight_layout()
    return fig


def render_comparison_charts(history: dict) -> tuple[plt.Figure, plt.Figure]:
    """Return two figures: deposited-over-time and alive-over-time.

    Parameters
    ----------
    history : dict with keys 'turns', 'conv_deposited', 'mort_deposited',
              'conv_alive', 'mort_alive'.

    Returns
    -------
    (fig_deposited, fig_alive)
    """
    turns = history["turns"]

    # --- Deposited over time ---
    fig_dep, ax_dep = plt.subplots(figsize=(5, 2.5))
    ax_dep.plot(turns, history["conv_deposited"], color="#2196F3", label="Conventional", linewidth=2)
    ax_dep.plot(turns, history["mort_deposited"], color="#E53935", label="Mortal (MA³)", linewidth=2, linestyle="--")
    ax_dep.set_xlabel("Turn")
    ax_dep.set_ylabel("Cumulative Deposited")
    ax_dep.set_title("Task Performance Over Time")
    ax_dep.legend(fontsize=9)
    ax_dep.grid(True, alpha=0.3)
    plt.tight_layout()

    # --- Alive over time ---
    fig_alive, ax_alive = plt.subplots(figsize=(5, 2.5))
    ax_alive.plot(turns, history["conv_alive"], color="#2196F3", label="Conventional", linewidth=2)
    ax_alive.plot(turns, history["mort_alive"], color="#E53935", label="Mortal (MA³)", linewidth=2, linestyle="--")
    ax_alive.set_xlabel("Turn")
    ax_alive.set_ylabel("Alive Agents")
    ax_alive.set_ylim(-0.2, 3.5)
    ax_alive.set_title("Survival Over Time")
    ax_alive.legend(fontsize=9)
    ax_alive.grid(True, alpha=0.3)
    plt.tight_layout()

    return fig_dep, fig_alive
