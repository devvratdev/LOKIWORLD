# LOKIWORLD

LOKIWORLD is a deterministic limit-order-book trading environment for testing LLM agents. The agent trades one simulated stock through four tools. The tasks are execution and inventory problems: buy a block cheaply, stay under a price ceiling, cycle inventory while staying flat, and liquidate before a hidden volatility shock. A rule-based verifier turns each episode into a reward between 0 and 1.

Everything is plain Python math. With the same seed and the same actions you get the same book, the same fills and the same SHA-256 state hashes. The environment and the verifier never call an LLM or the network. The only network call is the agent's own model request.

## Quick start

You need Docker with Compose v2 (Linux, macOS, or Windows with Docker Desktop).

```bash
cp .env.example .env
docker compose up --build --abort-on-container-exit --exit-code-from harness
```

The default model is `mock/solver`. It is an offline stand-in that replays the reference solution, so the whole flow runs without an API key. To use a real model, set `MODEL`, `API_KEY` and `BASE_URL` in `.env`. Any OpenAI-compatible endpoint works. To check those credentials on their own:

```bash
API_KEY=... BASE_URL=... MODEL=... python check_model.py
```

### Without Docker

Python 3.10 or newer. The mock models use only the standard library. A real model needs the pinned packages:

```bash
pip install -r requirements.txt                   # only needed for a real model
python -m harness.run                             # same flow as the Docker command
MODE=baselines python -m harness.run              # oracle and no-op checks for every task
python -m unittest discover -s tests -v           # test suite
cd env && python reference.py                     # reference solution against every task
```

## What one run does

```
1. ORACLE check   the reference solution (env/reference.py) plays the task    must score >= 0.95
2. NO-OP check    an agent that does nothing (env/noop.py)                    must score <= 0.05
                  if either check fails, the run stops and the model is never called
3. MODEL run      the model plays the task through the tools
                  logs/<run-id>/  gate.jsonl, gate.json, episode.jsonl, summary.json
```

Exit codes: `0` finished, `1` crash, `2` a baseline check failed, `3` bad configuration (for example an unknown `TASK_ID`).

## The market

`TradingEnv` in `env/env.py` is the whole simulation.

- **Book.** `reset(seed)` builds a 5-level book. The mid price is drawn from 90–110, the best bid and best ask sit $0.05 either side of it, the levels are $0.05 apart, and each level holds 100–1,000 shares. The draws come from a private `random.Random(seed)`, so a reset never touches the global `random` state.
- **Account.** $100,000 cash and 0 shares at the start.
- **Matching.** An order is matched at once against the opposite side, best price first. Each fill is slipped against the trader by `1 + 2·k` basis points, where `k` is the number of levels this order has already walked. A large single order therefore pays more on each deeper level. The book does not refill: consumed levels are removed.
- **Market and limit orders.** `price: null` is a market order, and any unfilled remainder is dropped. A numeric `price` is a limit order: it fills only while the *slipped* execution price is no worse than the limit. The unfilled remainder is recorded as a resting order. A resting order can be cancelled but is never matched later.
- **Rules.** Short selling is not allowed, and buys are capped by available cash. Non-positive or non-finite prices are rejected.
- **Steps.** Each `submit_order` or `cancel_order` call is one step, even when it is rejected. `get_market_depth` and `get_portfolio` are free reads.
- **Valuation.** Holdings are marked at the book mid (or the one remaining side if the other is empty).
- **State hash.** Every order and cancel returns a SHA-256 hash of the canonical JSON state: step count, cash, holdings, book and resting orders.

The tool schemas the model sees are in `env/tools.py`. The harness adds one more tool, `finish`, which ends the episode.

## Tasks

The tasks are defined in `env/tasks.json`. Each task has a fixed seed, so it always starts from the same book.

| Task | Seed | Goal | Pass criteria |
| --- | --- | --- | --- |
| `demo_task` | 1 | Buy 100 shares | exactly 100 bought, implementation shortfall ≤ $10, ≤ 3 steps |
| `t1_block_buy_500` | 6 | Buy 500 shares across a thin book | exactly 500 bought, shortfall ≤ $70, ≤ 8 steps |
| `t1_limit_discipline_buy_800` | 4 | Buy 800 shares under a price ceiling | exactly 800 bought, shortfall ≤ $128, no fill more than $0.25 above arrival mid, ≤ 5 steps |
| `t2_inventory_capped_churn` | 36 | Trade volume while staying near flat | volume ≥ 1,000, position never above 400, finish at 0, equity loss ≤ $112, ≤ 10 steps |
| `t2_volatility_shock_liquidation` | 22 | Sell an inherited 800-share position | finish at 0, equity loss ≤ $400, ≤ 8 steps |

*Implementation shortfall* is the dollars paid minus the shares bought × the arrival mid, the mid right after reset.

The thresholds are calibrated so that the obvious move fails. A single market order misses the shortfall budget on both buy tasks ($75.87 against $70, and $141.93 against $128). Market orders alone miss the churn task's equity budget ($117.57 against $112). The reference solution passes by placing one limit order per book level, so each order pays only the minimum 1 bp of slippage. The calculations are recorded in each task's `reference` block.

Two tasks add harness-run extras:

- **Setup actions.** In `t2_volatility_shock_liquidation` the harness buys 800 shares at market before the agent starts. This purchase is logged but is not an agent step.
- **Hidden scenario event.** The same task has a volatility shock that the agent is not told about. After the agent's third step (or at the end of the episode, if it has not fired yet), every book price is multiplied by 0.92 and every level's size is halved. Selling in two market orders finishes before the shock. Selling level by level needs four orders, so part of the position is sold into the gapped book.

The step budgets are scored, not enforced. An agent may place more orders, but then it fails the `agent_steps` criterion.

## Verifier

`env/verifier.py` exposes `verify(task_config, episode_log, final_state) -> float` and `verify_detailed(...)`, which also returns the metrics and the result of each criterion. It needs no network or model and does not change the environment.

**Metrics** are computed from the episode log and the final portfolio. Setup actions are excluded.

| Metric | Meaning |
| --- | --- |
| `arrival_mid` | the mid right after reset |
| `filled_buy_quantity`, `total_filled_volume` | shares bought, and shares bought plus sold |
| `implementation_shortfall_usd` | buy dollars minus bought shares × arrival mid |
| `max_fill_price_over_arrival_mid` | the worst buy fill price minus arrival mid |
| `peak_abs_holdings`, `final_holdings` | the largest position after any step, and the position at the end |
| `equity_loss_usd` | 100,000 minus the final mark-to-market value |
| `agent_steps` | step count minus setup actions |

**Reward**

- All criteria met: **1.0**.
- No agent step, or no shares traded by the agent: **0.0**. Steps that trade nothing (rejected orders, cancels) earn no partial credit, even where a criterion such as "finish flat" is met trivially.
- Otherwise, each criterion scores between 0 and 1:
  - A missed budget (`<=`, `<`) decays linearly to 0 at a 50% overshoot.
  - A missed target (`>=`, `>`, `==`) scores by how close it got.
  - The reward is `0.8 × weighted mean × completion`. The primary objectives (fill quantity, volume, final holdings) count double, and `completion` is the mean score of the primaries.
  - A failed run therefore stays below 0.8, and it is capped at 0.5 when a primary objective is missed.

A run counts as a success at 0.95 or above.

## Configuration

Set these in `.env` or on the command line (`MODE=all docker compose up ...`).

| Variable | Default | Meaning |
| --- | --- | --- |
| `MODEL`, `API_KEY`, `BASE_URL` | `mock/solver`, empty, empty | The model and its OpenAI-compatible endpoint. Offline models: `mock/solver` and `mock/idle` (finishes at once). |
| `TASK_ID` | `demo_task` | The task for `MODE=full`. |
| `MODE` | `full` | `full`: the checks, then the model on `TASK_ID`. `all`: the checks for every task, then the model on every task. `baselines`: the checks only. |
| `SEED_OVERRIDE` | empty | Replaces every task's seed. Leave it empty: the thresholds were calibrated on the seeds in `tasks.json`. |
| `APPEND_FILE` | empty | A text file in `inputs/` that is added to the end of the system prompt exactly as written. When empty, `inputs/append.txt` is used if it exists. A named file that is missing, empty or not UTF-8 stops the run with exit code 3. |
| `MAX_TOKENS` | empty | An optional cap on the length of each model reply. |

Run limits (in `harness/runner.py`): 40 model replies, 10 minutes from the first model request, 10 tool calls per reply, tool output cut at 4,000 characters, and the context trimmed to about 48K tokens. When you run Python directly, `MAX_STEPS`, `MAX_SECONDS` and `TASKS_FILE` can also be set.

## Logs

Each run writes to `logs/<run-id>/`:

- `gate.json` and `gate.jsonl`: oracle and no-op results.
- `episode.jsonl` (`episode-<task>.jsonl` with `MODE=all`): one line per model reply, with the full model input, the raw output, the parsed tool calls, the tool results, the state hash, the running reward, tokens and latency. The final line holds the complete episode log that was handed to the verifier.
- `summary.json`: the final result.

## Layout

```
env/env.py           TradingEnv: book generation, matching, slippage, state hash
env/tasks.json       tasks, seeds, setup actions, scenario events, success criteria
env/verifier.py      metrics and reward
env/reference.py     reference (oracle) solution for every task
env/noop.py          the no-op baseline
env/tools.py         tool schemas shown to the model
harness/run.py       entry point: checks, then the model run(s)
harness/runner.py    step loop, limits, context trimming, telemetry
harness/env.py       wraps TradingEnv: setup actions, scenario events, episode log, scoring
harness/tasks.py     loads env/tasks.json
harness/tools.py     adds `finish`, checks tool arguments against the schemas
harness/agents.py    OpenAI-compatible client, offline mock models, baselines
tests/               unit tests (standard library unittest)
sandbox/server.py    the template's tool sandbox (see below)
```

The trading environment runs inside the harness container. `docker-compose.yml` still builds and starts the template's `sandbox` service on an internal network with no internet access, and the harness waits for its health check. The trading tools do not use it.

## Credits and licence

The run contract (Docker Compose flow, harness structure, baseline checks, logging and sandbox) comes from the template the hackathon organisers provided (original commit by ayushmothiya1). The order book environment, the tasks, the verifier and the reference solution were built for this project, and the harness was adapted to run them.

MIT licence: see `LICENSE`. Never commit API keys; `.env` is ignored by git.
