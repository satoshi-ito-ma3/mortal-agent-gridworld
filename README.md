# Mortal Agent Gridworld v0.1

![Overview](docs/screenshots/seed_001_top.png)

A minimal demo showing how **mortality** (death by starvation) affects the behavior of rule-based agents in a grid environment.

Part of the **MA³ (Mortality-Aware Agent Architecture)** research by Satoshi Ito.

Companion white paper: *Why Intelligence Requires Death: The MA³ Framework* (arXiv forthcoming).

---

## What this shows

3 agents on each side collect food and deposit it at a central base.

- **Conventional Agents** (left): never die, serve as baseline
- **Mortal Agents (MA³)** (right): starve without food (TTL decays)

Both sides share the same environment (food layout, base position). The only difference is mortality.

---

## What this release shows

- ✅ **Behavior divergence under mortality.** Same initial grid, same food placement, same task rules — different action patterns.
- ✅ **Pain-threshold mode switching.** MortalAgent transitions from cooperative foraging (pain < 0.5) to self-preservation (pain ≥ 0.5) as TTL depletes.
- ✅ **Structured state communication (Principle ③).** Agents share TTL values through `world_state['agents_ttl']` — no natural language.

---

## Results vary by environment

### seed=1: Mortal agents outperform

![seed_001_bottom](docs/screenshots/seed_001_bottom.png)

Mortal delivers 7, Conventional only 4. Although all Mortal agents died by Turn 160, they completed more of the task in their limited lifespan. Mortality pressure drove earlier commitment to foraging.

### seed=100: Conventional agents catch up late

![seed_100_top](docs/screenshots/seed_100_top.png)
![seed_100_bottom](docs/screenshots/seed_100_bottom.png)

Both start similarly but Mortal agents all die by Turn 105. Conventional then completes 4 more deliveries in the remaining turns, finishing 8 vs Mortal's 4.

### seed=999: Both teams fail

![seed_999_top](docs/screenshots/seed_999_top.png)
![seed_999_bottom](docs/screenshots/seed_999_bottom.png)

Neither team delivered a single food item. Environment conditions can defeat even immortal agents. Mortality is one factor among many — environment matters as much as agent design.

This v0.1 is deliberately minimal — the goal is not to "beat" conventional agents on a benchmark, but to show that mortality **changes the shape of behavior** in a way that is measurable and reproducible.

---

## What this release does NOT yet show (scope)

- ❌ **Emergence of cooperation across a population.** Requires generational selection pressure. Planned for v0.2.
- ❌ **Learned world models (Principle ⑤).** v0.1 uses hardcoded decision policies.
- ❌ **Environmental alignment (Principle ⑥).** Requires multi-generation runs. Planned for v0.2.

---

## 30-second reproduction

```bash
git clone https://github.com/satoshi-ito-ma3/mortal-agent-gridworld.git
cd mortal-agent-gridworld
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Then run the app:

**macOS / Linux (bash, zsh):**

```bash
PYTHONPATH=. streamlit run src/app.py
```

**Windows (PowerShell):**

```powershell
$env:PYTHONPATH = "."; streamlit run src/app.py
```

Open `http://localhost:8501`. Two grids run side by side. Press **Start** to see the simulation unfold.

To run the benchmark (10 seeds, 300 turns each):

```bash
python scripts/benchmark.py
```

---

## Benchmark (seeds 0–9, max_turns=300)

| Metric                   | ConventionalAgent     | MortalAgent (MA³)     |
|--------------------------|-----------------------|-----------------------|
| Avg food picked          | 9.1 ± 2.4             | 9.0 ± 3.6             |
| Avg food deposited       | 6.3 ± 2.6             | 3.3 ± 3.2             |
| Avg alive at turn 300    | 3.0 / 3               | 0.0 / 3               |
| Avg survival turns       | 300 (never dies)      | 117.7 ± 43.5          |

### How to read this

ConventionalAgents show a stable "forage → deposit → repeat" loop. MortalAgents show **equivalent food-finding ability** (≈9 picks) but **roughly half the deposits**, because many die before returning to base.

This is not a performance gap — it is behavioral evidence that mortality constrains action patterns in ways that don't exist for immortal agents. The observed failure mode (food picked but not deposited) is itself informative: it suggests that **food handoffs between agents** with differing TTLs become rational under tighter constraints. This is the hypothesis v0.2 experiments will test.

---

## Architecture

```
mortal-agent-gridworld/
├── src/
│   ├── environment.py      # 20×20 Gridworld with food and base
│   ├── agents.py           # ConventionalAgent + MortalAgent
│   ├── viz.py              # matplotlib rendering
│   └── app.py              # Streamlit side-by-side viewer
├── scripts/
│   └── benchmark.py        # Multi-seed statistical comparison
├── tests/                  # 16 unit tests (pytest)
└── requirements.txt
```

## Parameters (`src/agents.py`)

| Constant          | Value | Role                                       |
|-------------------|-------|--------------------------------------------|
| `TTL_INITIAL`     | 30    | Initial time-to-live for MortalAgent       |
| `TTL_MAX`         | 50    | Upper bound after food recovery            |
| `FOOD_ENERGY`     | 15    | TTL recovery from picking food             |
| `DEPOSIT_BONUS`   | 10    | TTL recovery from depositing at base       |
| `PAIN_THRESHOLD`  | 0.5   | Switch to self-preservation mode           |
| `CRITICAL_PAIN`   | 0.8   | Critical starvation threshold              |

These are v0.1 values derived from grid topology (20×20, base at center). Parameter sweep is planned for v0.2.

## The six MA³ principles (for context)

MA³ proposes six principles, all derived from "death":

1. **Memory** — decay with survival-relevance reinforcement
2. **Will** — TTL reduction; inaction equals termination
3. **Computational pipeline communication** — structured, non-natural-language
4. **Pain** — scalar proximity-to-death signal
5. **World model** — acquired through survival necessity
6. **Environmental alignment** — selection pressure on surviving agents

This v0.1 implements observable forms of **①②③④**. Principles ⑤ and ⑥ are reserved for later versions.

---

## Roadmap

- **v0.1 (this release)** — minimal observation of mortality-induced behavior shift
- **v0.2** — generational selection pressure, cooperation emergence, TTL parameter sweep
- **v0.3** — learned world models through survival necessity (Principle ⑤)

## Citation

If you reference this work:

```
Satoshi Ito (2026). Mortal Agent Gridworld v0.1:
A minimal implementation of the MA³ framework.
https://github.com/satoshi-ito-ma3/mortal-agent-gridworld
```

Companion white paper: *Why Intelligence Requires Death: The MA³ Framework* (arXiv forthcoming).

## License

This project is licensed under the Apache License 2.0 - see the LICENSE file for details.

Note: Commits prior to 2026-05-01 (commit fbec966) were released under MIT License. From 2026-05-01 onwards, all new contributions are under Apache License 2.0.

## About

MA³ (Mortal Agent Architecture) is created and maintained by Satoshi Ito.

- White paper: https://doi.org/10.5281/zenodo.19486026
- Contact: itosatoshi1248@gmail.com

For collaboration, consulting, speaking opportunities, or commercial partnership inquiries, please reach out via email.

Copyright © 2026 Satoshi Ito.
