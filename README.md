# play_deathchase

RL training setup for **3D Deathchase** (ZX Spectrum, 1983, Micromega) using a custom **Fuse ML socket bridge** and a Python PPO agent.

**Current best:** `checkpoints/tick_penalty50.zip` crashes about once every 106 minutes of play (31 crashes in 180 games). It continues from `checkpoints/tick_600k.zip`, which was trained from scratch in 11 minutes and crashes about once every 67 minutes. The original best, `checkpoints/checkpoint_current.zip`, crashes about once every 3.7 minutes. See [Per-tick model](#per-tick-model). To watch it play:

```bash
.venv/bin/python evaluate.py checkpoints/tick_penalty50 --watch --episodes 1
```

---

## Background

This project follows on from `play_manic_miner`, which attempted to train a PPO agent to play Manic Miner on the ZX Spectrum. That project failed because Manic Miner is fundamentally a planning problem — all keys must be collected in a valid order before the portal can be reached, making partial progress worthless and the reward horizon far too long for model-free RL.

Deathchase was chosen as a better fit for PPO because it is a **reactive control problem**, not a planning problem:

- Every step presents the same type of decision independently
- The reward signal is immediate: kill a bike, avoid a tree, stay at speed
- There are no irreversible positional decisions that strand future objectives
- Episode quality degrades gracefully — partial progress (staying alive longer, killing one of two bikes) has clear value

---

## The game

3D Deathchase is a pseudo-3D motorcycle chase game. The player rides through a forest chasing two enemy motorcycles per level.

**Controls:**
| Key | Action |
|-----|--------|
| `1` | Steer left |
| `0` | Steer right |
| `9` | Accelerate |
| `8` | Brake |
| `space` | Fire photon bolt |

**Mechanics:**
- The player must reach **full speed** before firing is possible — the game engine hard-blocks the fire input at any lower speed
- Enemy bikes appear at three distance stages (far → medium → near → in range); only in-range bikes can be shot
- Photon bolt trajectory is steered by moving left/right while firing
- Hitting a tree costs a life immediately (no slow-down or recovery)
- Each level has two enemy bikes; killing both advances to the next level

---

## Infrastructure

The emulator bridge (`ml_client.py`) is reused directly from `play_manic_miner`. It communicates with a modified build of the **Fuse ZX Spectrum emulator** over a UNIX socket, providing:

- `STEP_ATTRS <key_chord> <frames>` — advance the emulator and return the 32×24 attribute grid
- `READ <addr> <len>` — read arbitrary ZX Spectrum memory
- `WRITE <addr> <hex>` — write to memory
- `RESET` — reload the `.szx` snapshot to a known start state

One fix was required in the Fuse bridge source before this project could work: the key chord parser treated the string `"0"` as a no-op sentinel, making the Deathchase right-steer key (`0`) impossible to send. The fix removes `"0"` from the no-op list; `"-"` is used as the no-op chord instead.

---

## Memory map

All addresses verified against Ritchie Swann's annotated disassembly at https://ritchie333.github.io/deathchase/

| Variable | Address | Format |
|---|---|---|
| Score | `$6BCD` | 6 ASCII digit bytes — memory value × 10 = displayed score |
| Lives | `$6987` | ASCII char (`'3'` = 3 lives, `'0'` = game over) |
| Speed | `$5DEC` | `0` = full speed, non-zero = slower |
| Bikes remaining | `$5DD2` | byte count |
| Bike distance stage | `$5DD6` | `0`=far, `1`=medium, `2`=near, `3`=in range |
| Bike 1/2 active | `$5DC8` | bit 0 = bike 1, bit 1 = bike 2 |
| Bike 1/2 X position | `$5DC6`/`$5DC7` | pixel position 0–255 |
| Photon bolt active | `$5DD7` | `1` = bolt in flight |

**Score encoding note:** The game stores the score without its trailing zero. Memory value `38` displays as `380` on screen. Each bike kill adds 1,000 memory units, so it earns +100 under the original reward function below, twice the death penalty.

---

## Observation space

A flat float32 vector of 41 values, combining memory reads and attribute grid parsing:

| Index | Feature | Source |
|---|---|---|
| 0 | At full speed | Memory `$5DEC` |
| 1 | Bikes remaining (normalised 0–1) | Memory `$5DD2` |
| 2 | Bike distance stage (normalised 0–1) | Memory `$5DD6` |
| 3 | In-range flag | Memory `$5DD6 == 3` |
| 4 | Bike 1 X offset from player centre | Memory `$5DC6` |
| 5 | Bike 2 X offset from player centre | Memory `$5DC7` |
| 6 | Bike 1 active | Memory `$5DC8` bit 0 |
| 7 | Bike 2 active | Memory `$5DC8` bit 1 |
| 8 | Bolt in flight | Memory `$5DD7` |
| 9–40 | Tree column danger (32 values) | Attribute grid — red/magenta ink in playfield rows 0–19; value = normalised row of closest trunk in that column (0 = no tree, 1.0 = tree at bottom of screen) |

---

## Action space

9 discrete actions, all accelerate-biased (brake excluded — the agent should learn that acceleration is almost always correct):

| # | Chord | Use |
|---|---|---|
| 0 | `9` | Accelerate straight |
| 1 | `9+1` | Accelerate + steer left |
| 2 | `9+0` | Accelerate + steer right |
| 3 | `9+space` | Accelerate + fire |
| 4 | `9+space+1` | Accelerate + fire + steer left |
| 5 | `9+space+0` | Accelerate + fire + steer right |
| 6 | `-` | No-op |
| 7 | `space+1` | Fire + steer left (coasting) |
| 8 | `space+0` | Fire + steer right (coasting) |

---

## Reward function

| Signal | Value | Condition |
|---|---|---|
| Kill reward | `score_delta / 10.0` | Score increased this step |
| Death penalty | `−50.0` | Life lost |
| Speed reward | `+0.001` | At full speed |
| Range reward | `+0.005` | Bike in range and bikes remaining |

---

## Training results

Training used PPO (`MlpPolicy`, hidden layers `[128, 128]`) via Stable Baselines3.

| Phase | Avg episode steps | Avg reward | Notes |
|---|---|---|---|
| Ep 1–200 | 188 | 1.5 | Random play, dying in ~9 seconds |
| Ep 301–400 | 261 | 48 | Breakthrough — reliable kills begin |
| Ep 701–800 | 721 | 257 | Surviving across multiple levels |
| Ep 1401–1600 | 1,611 | 677 | Consistent multi-level play |
| Ep 2401–2600 | 1,955 | 866 | Peak average performance (pre-checkpoint-2) |
| Last 20 (post-checkpoint-2) | 2,454 | 1,239 | New peak after LR reduction |
| Peak (post-checkpoint-3) | 3,260 | 1,459 | Continued improvement at LR 5e-5 |

**Best single episode:** 13,426 steps (~13.5 minutes of uninterrupted play on one life).

The agent learned to:
1. Maintain full speed (required for firing)
2. Avoid tree trunks by steering
3. Close distance to enemy bikes and shoot them when in range

---

## Checkpoints

Named checkpoints are saved in `checkpoints/`. Each represents a stable policy worth preserving. The settings used to reach each checkpoint are documented below so the training progression can be reproduced.

| File | Best episode | Avg reward | Description |
|---|---|---|---|
| `checkpoints/checkpoint_ep3350_r874.zip` | 6,419 steps | 874 | First strong checkpoint — consistent multi-level survival |
| `checkpoints/checkpoint_ep2_r6109.zip` | 11,563 steps | 1,239 | New all-time best — raised performance floor |
| `checkpoints/checkpoint_ep58_r7169.zip` | 13,426 steps | 1,459 peak | New all-time best — ~13.5 minutes on one life |
| `checkpoints/checkpoint_current.zip` | 13,426 steps | ~2,900 avg | Training state at wrap-up — resume from here |

### How each checkpoint was reached

**checkpoint_ep3350_r874** — trained from scratch with default settings:
```bash
.venv/bin/python run_loop.py --iterations 20 --timesteps 200000
# repeated across many sessions with --continue-model
# learning rate: 3e-4 (default), then reduced to 5e-5 partway through
```

**checkpoint_ep2_r6109** — resumed from `checkpoint_ep3350_r874` with reduced learning rate:
```bash
.venv/bin/python run_loop.py --iterations 20 --timesteps 200000 \
  --train-args "--load-model checkpoints/checkpoint_ep3350_r874 --learning-rate 5e-5"
```
LR of 5e-5 stabilised the policy and reduced oscillation compared to the default 3e-4.

**checkpoint_ep58_r7169** — continued from `checkpoint_ep2_r6109` at the same LR:
```bash
.venv/bin/python run_loop.py --iterations 20 --timesteps 200000 \
  --continue-model --train-args "--learning-rate 5e-5"
# repeated across multiple sessions
```

**checkpoint_current** — training state at wrap-up, continuing from `checkpoint_ep58_r7169`:
```bash
.venv/bin/python run_loop.py --iterations 20 --timesteps 200000 \
  --continue-model --train-args "--learning-rate 5e-5"
# repeated across multiple sessions until plateau at ~2,900 avg steps
```

### To resume training from wrap-up point
```bash
.venv/bin/python run_loop.py --iterations 20 --timesteps 200000 \
  --train-args "--load-model checkpoints/checkpoint_current --learning-rate 5e-5"
```

### To watch the trained agent
```bash
.venv/bin/python run_loop.py --visual --fuse-speed 2500 --scale 2 --timesteps 10000 \
  --train-args "--load-model checkpoints/checkpoint_current --learning-rate 5e-5"
```

---

## Evaluating a model

Training figures come from a policy that is still exploring, always from the same start. To measure or compare models, use `evaluate.py`. It plays 90 games with fixed random seeds and reports deaths per minute of play, by sector, with confidence intervals:

```bash
.venv/bin/python evaluate.py checkpoints/checkpoint_current
.venv/bin/python evaluate.py checkpoints/checkpoint_current --stochastic --out eval.json
```

It launches its own headless Fuse instances (2 by default, see `--workers`) on private sockets and closes them afterwards.

`analysis/ram_players.py` shows what the game allows. Its players read tree positions from memory, so they are references, not learned policies:

```bash
.venv/bin/python analysis/ram_players.py shield    # trained model + override of fatal steers
.venv/bin/python analysis/ram_players.py planner   # look-ahead only, no model
.venv/bin/python analysis/ram_players.py rhythm    # steers on alternate ticks, ignores trees
```

---

## Per-tick model

The original model (sections above) plateaued for reasons other than not knowing that trees move: showing it four frames instead of one barely helped. `deathchase_tick_env.py` and `train_tick.py` change what looked most likely to matter:

| | Original | Per-tick |
|---|---|---|
| Decisions | Every 3 frames | Once per pass of the game's main loop (6-7 frames), when the keys are read |
| Trees | One rough value per column, from screen colours | Exact positions from the game's own grid |
| Steering state | Not visible | Visible |
| Reward | About +100 per bike, -50 per death | A crash costs as much as 50 bikes earn (5 bikes for `tick_600k` and `tick_3600k`) |
| Crash signal | When the life counter drops, about a second late | On the tick it happens |
| Starts | Always the same state in sector 1 | Random seed, sectors 1-8 |

These were changed together, so how much each one contributed is not known.

The models over the same 90 seeded games, capped at 20 minutes of game time:

| | `checkpoint_current` | `tick_600k` | `tick_3600k` | `tick_penalty50` |
|---|---|---|---|---|
| Training | Original | From scratch, crash penalty 5 | `tick_600k` + 3M ticks, penalty 5 | `tick_600k` + 600k ticks, penalty 50 |
| Games ending in a crash | 90 | 21 | 37 | 12 |
| Mean game (minutes, capped at 20) | 3.7 | 17.8 | 15.7 | 18.8 |
| Crashes per minute (95% CI) | 0.273 (0.243-0.309) | 0.013 (0.008-0.019) | 0.026 (0.019-0.035) | 0.007 (0.003-0.012) |
| Bikes per minute (approximate) | 4.7 | 4.0 | 4.8 | 4.3 |

On 90 further games (`--first-seed 1000`), `tick_600k` crashed in 26 and `tick_penalty50` in 19. Over all 180 games that is 47 against 31, or 0.015 (0.011-0.019) against 0.009 (0.006-0.013) crashes per minute. A gap that size would arise by chance about 1 time in 16, so `tick_penalty50` is probably, not certainly, better.

At a penalty of 5, more training made the model shoot more and crash more: after about 500,000 extra ticks, 53 of the 90 games ended in a crash. At 50 that did not happen. Each setting was trained only once.

The game adds 15,000 points for finishing sector 8. That is no longer counted as 15 bikes, in the results or the reward. The models above were trained while it was, and `evaluate.py` figures saved before this change are too high.

The game always seems to leave an escape: a look-ahead player that knows the rules played four 39-minute runs without crashing. So the remaining crashes should be avoidable.

**Train from scratch, or continue** (uses 6 headless Fuse instances by default; Ctrl-C saves first):
```bash
.venv/bin/python train_tick.py --timesteps 600000
.venv/bin/python train_tick.py --timesteps 600000 --learning-rate 2e-4 --load-model checkpoints/tick_penalty50
```

Add `--watch` to either command to open a window that plays short games at normal speed, using the newest version of the model each time. Training continues at full speed behind it, and closing the window does not stop it.

The result is saved as `tick_model.zip`, which git ignores. Copy a good one into `checkpoints/` under its own name.

---

## Status

`checkpoints/tick_penalty50.zip` is the final model. Training stopped here because further gains looked small for the time they would take. It still crashes about once every 106 minutes.

How it was trained, with 6 environments and the other `train_tick.py` settings at their defaults:

| Stage | Start | Ticks | Learning rate | Crash penalty | Result |
|---|---|---|---|---|---|
| 1 | From scratch | 600,000 | 3e-4 (default) | 5 | `tick_600k` |
| 2 | `tick_600k` | 600,000 | 2e-4 | 50 | `tick_penalty50` |

The code now uses the stage 2 penalty (`CRASH_PENALTY` in `deathchase_tick_env.py`). Training from scratch at 50 has not been tried.

If anyone picks this up again: crashes are now rare, so try `--n-steps 2048` to put more of them in each update, or start games shortly before a crash to practise the hard moments.

---

## Setup

**Requirements:** Python 3.9+, Fuse with ML bridge compiled from `../fuse/` with the `"0"` no-op fix applied. Use a build that includes the December 2026 event-timer fix: without it, Fuse can lock up or crash at high `--speed`.

```bash
cd play_deathchase
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

`.venv` holds this project's Python packages. Git ignores it, so never commit it. If it goes missing or breaks, delete it and run the last two commands again. Commit `requirements.txt` instead, which lists what to install.

**Run headless training from current best checkpoint:**
```bash
.venv/bin/python run_loop.py --iterations 20 --timesteps 200000 \
  --train-args "--load-model checkpoints/checkpoint_ep2_r6109 --learning-rate 5e-5"
```

**Watch the trained agent (2500% speed, 2× window):**
```bash
.venv/bin/python run_loop.py --visual --fuse-speed 2500 --scale 2 --timesteps 10000 \
  --train-args "--load-model checkpoints/checkpoint_ep2_r6109 --learning-rate 5e-5"
```

**Start fresh (no model):**
```bash
.venv/bin/python run_loop.py --iterations 20 --timesteps 200000
```

---

## Files

| File | Purpose |
|---|---|
| `deathchase_env.py` | Gymnasium environment — observation, actions, reward |
| `deathchase_data.py` | ZX Spectrum memory map constants |
| `deathchase_tick_env.py` | Per-tick environment used by the current best model |
| `train_tick.py` | Trains the per-tick model |
| `train.py` | Original PPO training entry point |
| `run_loop.py` | Orchestrates Fuse launch and training iterations |
| `evaluate.py` | Measures a trained model over seeded games |
| `analysis/ram_players.py` | Reference players that read tree positions from memory |
| `analysis/plan.c`, `analysis/sim.c` | C port of the tree, steering and collision code, used by the reference players |
| `requirements.txt` | Python packages to install into `.venv` |
| `ml_client.py` | UNIX socket client for the Fuse ML bridge |
| `deathchase.szx` | Fuse save state used as episode reset point |
| `3D Death Chase (1983)(Micromega).tzx` | Original tape image |
| `checkpoints/` | Named model checkpoints |
