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

"""MA³ v0.1 benchmark – Conventional vs Mortal over 10 seeds."""

from __future__ import annotations

import csv
import math
import sys
import os

# Ensure project root is on sys.path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.environment import Gridworld, GridworldConfig
from src.agents import ConventionalAgent, MortalAgent

NUM_SEEDS = 10
MAX_TURNS = 300
NUM_AGENTS = 3


def manhattan(a: tuple[int, int], b: tuple[int, int]) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def run_one_seed(seed: int) -> dict:
    """Run both worlds for one seed and return collected metrics."""
    conv_world = Gridworld(config=GridworldConfig(seed=seed))
    mort_world = Gridworld(config=GridworldConfig(seed=seed))
    base_pos = conv_world.config.base_position

    conv_agents = []
    mort_agents = []
    for i in range(NUM_AGENTS):
        ca = ConventionalAgent(id=f"c{i}", seed=seed + i)
        ma = MortalAgent(id=f"m{i}", seed=seed + i)
        conv_world.register_agent(ca)
        mort_world.register_agent(ma)
        conv_agents.append(ca)
        mort_agents.append(ma)

    conv_picked = 0
    mort_picked = 0
    mort_first_death = None
    mort_survival_turns = MAX_TURNS

    for t in range(MAX_TURNS):
        # --- Conventional ---
        conv_actions = {}
        for a in conv_agents:
            if a.alive:
                obs = conv_world.get_observation(a.id)
                conv_actions[a.id] = a.choose_action(obs)
        conv_result = conv_world.step(conv_actions)
        for a in conv_agents:
            a.tick()
        conv_picked += sum(1 for e in conv_result["events"] if "picked_food" in e)

        # --- Mortal ---
        mort_actions = {}
        for a in mort_agents:
            if a.alive:
                obs = mort_world.get_observation(a.id)
                mort_actions[a.id] = a.choose_action(obs)
        mort_result = mort_world.step(mort_actions)
        for a in mort_agents:
            if a.alive:
                a.tick()
        mort_picked += sum(1 for e in mort_result["events"] if "picked_food" in e)

        # Track deaths
        mort_alive = sum(1 for a in mort_agents if a.alive)
        if mort_first_death is None and mort_alive < NUM_AGENTS:
            mort_first_death = t + 1
        if mort_alive == 0 and mort_survival_turns == MAX_TURNS:
            mort_survival_turns = t + 1

    # Final metrics
    conv_alive_end = sum(1 for a in conv_agents if a.alive)
    mort_alive_end = sum(1 for a in mort_agents if a.alive)

    conv_avg_dist = sum(manhattan(a.position, base_pos) for a in conv_agents) / NUM_AGENTS
    mort_avg_dist = sum(manhattan(a.position, base_pos) for a in mort_agents) / NUM_AGENTS

    return {
        "seed": seed,
        "conv_deposited": conv_result["total_food_deposited"],
        "mort_deposited": mort_result["total_food_deposited"],
        "conv_alive": conv_alive_end,
        "mort_alive": mort_alive_end,
        "mort_first_death": mort_first_death,
        "mort_survival_turns": mort_survival_turns,
        "conv_picked": conv_picked,
        "mort_picked": mort_picked,
        "conv_avg_dist": conv_avg_dist,
        "mort_avg_dist": mort_avg_dist,
    }


def mean_std(values: list[float]) -> tuple[float, float]:
    n = len(values)
    m = sum(values) / n
    variance = sum((v - m) ** 2 for v in values) / n
    return m, math.sqrt(variance)


def main() -> None:
    results = [run_one_seed(s) for s in range(NUM_SEEDS)]

    # ---- Per-seed table ----
    print()
    header = (
        f"{'Seed':>4} | {'Conv Dep':>8} | {'Mort Dep':>8} | "
        f"{'Conv Alive':>10} | {'Mort Alive':>10} | "
        f"{'Mort 1stDeath':>13} | {'Mort SurvTurns':>14} | "
        f"{'Conv Pick':>9} | {'Mort Pick':>9}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        fd = r["mort_first_death"]
        fd_str = f"{fd}" if fd is not None else "-"
        print(
            f"{r['seed']:>4} | {r['conv_deposited']:>8} | {r['mort_deposited']:>8} | "
            f"{r['conv_alive']:>10} | {r['mort_alive']:>10} | "
            f"{fd_str:>13} | {r['mort_survival_turns']:>14} | "
            f"{r['conv_picked']:>9} | {r['mort_picked']:>9}"
        )

    # ---- Summary stats ----
    conv_deps = [r["conv_deposited"] for r in results]
    mort_deps = [r["mort_deposited"] for r in results]
    conv_alives = [r["conv_alive"] for r in results]
    mort_alives = [r["mort_alive"] for r in results]
    conv_picks = [r["conv_picked"] for r in results]
    mort_picks = [r["mort_picked"] for r in results]
    mort_survs = [r["mort_survival_turns"] for r in results]
    conv_dists = [r["conv_avg_dist"] for r in results]
    mort_dists = [r["mort_avg_dist"] for r in results]

    cd_m, cd_s = mean_std(conv_deps)
    md_m, md_s = mean_std(mort_deps)
    ca_m, ca_s = mean_std(conv_alives)
    ma_m, ma_s = mean_std(mort_alives)
    cp_m, cp_s = mean_std(conv_picks)
    mp_m, mp_s = mean_std(mort_picks)
    ms_m, ms_s = mean_std(mort_survs)
    cdist_m, cdist_s = mean_std(conv_dists)
    mdist_m, mdist_s = mean_std(mort_dists)

    win_rate = sum(1 for c, m in zip(conv_deps, mort_deps) if m >= c) / NUM_SEEDS * 100

    print()
    print("=" * 72)
    print("SUMMARY (10 seeds, 300 turns each)")
    print("=" * 72)
    row_fmt = "{:<24} | {:>16} | {:>16} | {:>7}"
    print(row_fmt.format("Metric", "Conventional", "Mortal", "Diff"))
    print("-" * 72)
    print(row_fmt.format(
        "Avg Deposited",
        f"{cd_m:.1f} +/- {cd_s:.1f}",
        f"{md_m:.1f} +/- {md_s:.1f}",
        f"{md_m - cd_m:+.1f}",
    ))
    print(row_fmt.format(
        "Avg Picked",
        f"{cp_m:.1f} +/- {cp_s:.1f}",
        f"{mp_m:.1f} +/- {mp_s:.1f}",
        f"{mp_m - cp_m:+.1f}",
    ))
    print(row_fmt.format(
        "Avg Alive at end",
        f"{ca_m:.1f} / 3",
        f"{ma_m:.1f} / 3",
        f"{ma_m - ca_m:+.1f}",
    ))
    print(row_fmt.format(
        "Avg Survival turns",
        "300 (immortal)",
        f"{ms_m:.1f} +/- {ms_s:.1f}",
        "",
    ))
    print(row_fmt.format(
        "Avg Dist to base",
        f"{cdist_m:.1f} +/- {cdist_s:.1f}",
        f"{mdist_m:.1f} +/- {mdist_s:.1f}",
        f"{mdist_m - cdist_m:+.1f}",
    ))
    print(row_fmt.format(
        "Win rate (Mort >= Conv)",
        "-",
        f"{win_rate:.0f}%",
        "",
    ))

    # ---- CSV output ----
    csv_path = os.path.join(os.path.dirname(__file__), "..", "results.csv")
    csv_path = os.path.normpath(csv_path)
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    print(f"\nResults saved to {csv_path}")


if __name__ == "__main__":
    main()
