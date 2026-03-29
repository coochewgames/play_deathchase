# play_deathchase

RL training setup for **3D Deathchase** (ZX Spectrum, 1983, Micromega) using a custom **Fuse ML socket bridge** and a Python PPO agent.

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

**Score encoding note:** The game stores the score without its trailing zero. Memory value `38` displays as `380` on screen. Each bike kill adds 10 memory units (= 100 displayed points).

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

Training used PPO (`MlpPolicy`, hidden layers `[128, 128]`) via Stable Baselines3. Total training: ~4M PPO timesteps across multiple sessions.

| Phase | Avg episode steps | Avg reward | Notes |
|---|---|---|---|
| Ep 1–200 | 188 | 1.5 | Random play, dying in ~9 seconds |
| Ep 301–400 | 261 | 48 | Breakthrough — reliable kills begin |
| Ep 701–800 | 721 | 257 | Surviving across multiple levels |
| Ep 1401–1600 | 1,611 | 677 | Consistent multi-level play |
| Ep 2401–2600 | 1,955 | 866 | Peak average performance |

**Best single episode:** 6,419 steps (~6.5 minutes of uninterrupted play on one life).

The agent learned to:
1. Maintain full speed (required for firing)
2. Avoid tree trunks by steering
3. Close distance to enemy bikes and shoot them when in range

---

## Checkpoints

| File | Episodes | Avg reward | Description |
|---|---|---|---|
| `checkpoints/checkpoint_ep3350_r874.zip` | 3,350 | 874 | First strong checkpoint — consistent multi-level survival |

To restore from a checkpoint:
```bash
.venv/bin/python run_loop.py --iterations 10 --timesteps 200000 --continue-model \
  --train-args "--load-model checkpoints/checkpoint_ep3350_r874"
```

---

## Setup

**Requirements:** Python 3.9+, Fuse with ML bridge compiled from `../fuse/` with the `"0"` no-op fix applied.

```bash
cd play_deathchase
python3 -m venv .venv
source .venv/bin/activate
pip install stable-baselines3 gymnasium numpy torch
```

**Run headless training:**
```bash
.venv/bin/python run_loop.py --iterations 10 --timesteps 200000 --continue-model
```

**Watch the trained agent:**
```bash
.venv/bin/python run_loop.py --visual --timesteps 10000 --continue-model \
  --train-args "--visual-pace-ms 20"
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
| `train.py` | PPO training entry point |
| `run_loop.py` | Orchestrates Fuse launch and training iterations |
| `ml_client.py` | UNIX socket client for the Fuse ML bridge |
| `deathchase.szx` | Fuse save state used as episode reset point |
| `3D Death Chase (1983)(Micromega).tzx` | Original tape image |
| `checkpoints/` | Named model checkpoints |
