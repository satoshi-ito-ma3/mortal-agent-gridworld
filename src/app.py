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

"""Streamlit app – two-panel comparison of Conventional vs Mortal agents."""

import time
import streamlit as st
import matplotlib.pyplot as plt
import pandas as pd

from src.environment import Gridworld, GridworldConfig
from src.agents import ConventionalAgent, MortalAgent, PAIN_THRESHOLD
from src.viz import render_world, render_comparison_charts

st.set_page_config(page_title="Mortal Agent Gridworld", layout="wide")

# -----------------------------------------------------------------------
# Header
# -----------------------------------------------------------------------

st.title("Mortal Agent Gridworld v0.1")

st.markdown(
    "**Task:** 3 agents collect food scattered across a 20x20 grid, "
    "then deposit it at the central base. Each team has the same goal. "
    "The difference is mortality: Conventional agents never die. "
    "Mortal agents starve without food."
)

st.markdown(
    "**What to watch:**\n"
    "- Left (Conventional): agents never die. Baseline behavior.\n"
    "- Right (Mortal, MA3): agents accumulate pain as they starve "
    "(color shifts), then die. Survival pressure reshapes their strategy.\n"
    "- Bottom metrics: *Deposited* = task performance. *Alive* = survival.\n\n"
    "Both teams start identical. Watch how mortality changes behavior over time."
)

st.caption(
    "Note: v0.1 agents are rule-based (no learning). "
    "Mortal Agents have hardcoded rules that switch behavior "
    "based on pain level. Self-improving agents (Principles 5 & 6 "
    "in the MA\u00b3 whitepaper) are planned for v0.2+."
)

# -----------------------------------------------------------------------
# Sidebar – control panel
# -----------------------------------------------------------------------

with st.sidebar:
    st.header("Controls")
    seed = st.number_input("Seed", value=42, min_value=0, step=1)
    max_turns = st.slider("Max turns", 50, 500, 200)
    speed = st.slider("Auto speed (sec)", 0.05, 1.0, 0.2, step=0.05)
    mode = st.radio("Mode", ["Auto", "Manual"])

    col_btn1, col_btn2 = st.columns(2)
    if mode == "Auto":
        with col_btn1:
            start_btn = st.button("Start")
        with col_btn2:
            pause_btn = st.button("Pause")
    else:
        start_btn = False
        pause_btn = False
        step_btn = st.button("Step")

    reset_btn = st.button("Reset")


# -----------------------------------------------------------------------
# Initialisation helpers
# -----------------------------------------------------------------------

def init_worlds(seed_val: int) -> None:
    """Create both worlds and agents from the same seed."""
    config = GridworldConfig(seed=seed_val)

    conv_world = Gridworld(config=GridworldConfig(seed=seed_val))
    mort_world = Gridworld(config=GridworldConfig(seed=seed_val))

    conv_agents = []
    mort_agents = []
    for i in range(3):
        ca = ConventionalAgent(id=f"c{i}", seed=seed_val + i)
        ma = MortalAgent(id=f"m{i}", seed=seed_val + i)
        conv_world.register_agent(ca)
        mort_world.register_agent(ma)
        conv_agents.append(ca)
        mort_agents.append(ma)

    st.session_state.conv_world = conv_world
    st.session_state.mort_world = mort_world
    st.session_state.conv_agents = conv_agents
    st.session_state.mort_agents = mort_agents
    st.session_state.history = {
        "turns": [],
        "conv_deposited": [],
        "mort_deposited": [],
        "conv_alive": [],
        "mort_alive": [],
        "conv_picked": [],
        "mort_picked": [],
    }
    st.session_state.current_turn = 0
    st.session_state.running = False


def step_worlds() -> None:
    """Advance both worlds by one turn."""
    conv_world = st.session_state.conv_world
    mort_world = st.session_state.mort_world
    conv_agents = st.session_state.conv_agents
    mort_agents = st.session_state.mort_agents

    # Conventional world
    conv_actions = {}
    for a in conv_agents:
        if a.alive:
            obs = conv_world.get_observation(a.id)
            conv_actions[a.id] = a.choose_action(obs)
    conv_result = conv_world.step(conv_actions)
    for a in conv_agents:
        a.tick()

    # Mortal world
    mort_actions = {}
    for a in mort_agents:
        if a.alive:
            obs = mort_world.get_observation(a.id)
            mort_actions[a.id] = a.choose_action(obs)
    mort_result = mort_world.step(mort_actions)
    for a in mort_agents:
        if a.alive:
            a.tick()

    st.session_state.current_turn += 1

    h = st.session_state.history
    h["turns"].append(st.session_state.current_turn)
    h["conv_deposited"].append(conv_result["total_food_deposited"])
    h["mort_deposited"].append(mort_result["total_food_deposited"])
    h["conv_alive"].append(conv_result["alive_agents"])
    h["mort_alive"].append(mort_result["alive_agents"])

    prev_conv_picked = h["conv_picked"][-1] if h["conv_picked"] else 0
    prev_mort_picked = h["mort_picked"][-1] if h["mort_picked"] else 0
    conv_new = sum(1 for e in conv_result["events"] if "picked_food" in e)
    mort_new = sum(1 for e in mort_result["events"] if "picked_food" in e)
    h["conv_picked"].append(prev_conv_picked + conv_new)
    h["mort_picked"].append(prev_mort_picked + mort_new)


# -----------------------------------------------------------------------
# State init / reset
# -----------------------------------------------------------------------

if "conv_world" not in st.session_state or reset_btn:
    init_worlds(seed)

if start_btn:
    st.session_state.running = True
if pause_btn:
    st.session_state.running = False

# Manual step
if mode == "Manual" and step_btn:
    if st.session_state.current_turn < max_turns:
        step_worlds()

# -----------------------------------------------------------------------
# Render – main grid area
# -----------------------------------------------------------------------

col_left, col_right = st.columns(2)

with col_left:
    st.caption("Legend: agent (immortal) / food / base")
    fig_conv = render_world(
        st.session_state.conv_world,
        st.session_state.conv_agents,
        "Conventional Agents",
        show_ttl=False,
    )
    st.pyplot(fig_conv)
    plt.close(fig_conv)

    conv_ws = st.session_state.conv_world.get_world_state()
    h = st.session_state.history
    conv_picked = h["conv_picked"][-1] if h["conv_picked"] else 0
    st.markdown(
        f"**Turn:** {st.session_state.current_turn}/{max_turns} &nbsp; "
        f"**Alive:** {conv_ws['alive_agents']}/3 &nbsp; "
        f"**Food picked:** {conv_picked} &nbsp; "
        f"**Deposited:** {conv_ws['total_food_deposited']}"
    )

with col_right:
    st.caption("Legend: agent (color=pain) / dead / food / base")
    fig_mort = render_world(
        st.session_state.mort_world,
        st.session_state.mort_agents,
        "Mortal Agents (MA\u00b3)",
        show_ttl=True,
    )
    st.pyplot(fig_mort)
    plt.close(fig_mort)

    mort_ws = st.session_state.mort_world.get_world_state()
    mort_picked = h["mort_picked"][-1] if h["mort_picked"] else 0
    alive_mort = [a for a in st.session_state.mort_agents if a.alive]
    avg_pain = sum(a.pain for a in alive_mort) / len(alive_mort) if alive_mort else 0.0
    deaths = 3 - mort_ws["alive_agents"]
    st.markdown(
        f"**Turn:** {st.session_state.current_turn}/{max_turns} &nbsp; "
        f"**Alive:** {mort_ws['alive_agents']}/3 &nbsp; "
        f"**Food picked:** {mort_picked} &nbsp; "
        f"**Deposited:** {mort_ws['total_food_deposited']}<br>"
        f"**Avg pain:** {avg_pain:.2f} &nbsp; "
        f"**Deaths:** {deaths}",
        unsafe_allow_html=True,
    )

    # Agent detail table
    rows = []
    for a in st.session_state.mort_agents:
        rows.append({
            "Agent": a.id,
            "Alive": a.alive,
            "Remaining Life": a.remaining_life,
            "Pain": round(a.pain, 3),
            "Carried": a.carried_food,
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

# -----------------------------------------------------------------------
# Render – comparison charts
# -----------------------------------------------------------------------

h = st.session_state.history
if len(h["turns"]) > 0:
    fig_dep, fig_alive = render_comparison_charts(h)

    chart_left, chart_right = st.columns(2)
    with chart_left:
        st.pyplot(fig_dep)
        plt.close(fig_dep)
    with chart_right:
        st.pyplot(fig_alive)
        plt.close(fig_alive)

# -----------------------------------------------------------------------
# Auto-advance loop
# -----------------------------------------------------------------------

if st.session_state.running and st.session_state.current_turn < max_turns:
    # Check if all mortal agents are dead – keep running conv for comparison
    time.sleep(speed)
    step_worlds()
    st.rerun()
elif st.session_state.running and st.session_state.current_turn >= max_turns:
    st.session_state.running = False
    st.toast("Simulation complete!")
