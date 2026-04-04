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

## Next steps

The policy has plateaued at around 2,900 avg steps / 13,426 best. Avenues to explore next:

### 1. Increase the range reward
The range reward (`+0.005` per step with a bike in range) is very small relative to the kill reward. Increasing it may encourage the agent to pursue bikes more aggressively rather than hanging back.
```bash
--train-args "--load-model checkpoints/checkpoint_current --learning-rate 5e-5 --range-reward 0.02"
```
Risk: agent may chase bikes while ignoring trees. Watch a visual run to check behaviour.

### 2. Reduce learning rate further
LR 5e-5 has been stable but the policy may still be oscillating slightly. Trying 2e-5 could tighten the floor without sacrificing progress.
```bash
--train-args "--load-model checkpoints/checkpoint_current --learning-rate 2e-5"
```

### 3. Expand the network
The current `[128, 128]` MLP may lack capacity to improve further. Trying `[256, 256]` gives the policy more expressiveness — but requires training from scratch or significant re-learning from the checkpoint.
```bash
--train-args "--load-model checkpoints/checkpoint_current --learning-rate 5e-5 --net-arch 256,256"
```
Note: changing `net-arch` when loading an existing model will be rejected by SB3 — the architecture must match. This option requires starting fresh or retraining from an early checkpoint.

### 4. Reduce the death penalty slightly
The current penalty of `−50` makes survival the overwhelming priority. Reducing to `−30` may allow the agent to accept slightly more risk in exchange for faster kills. Combine with option 1 for best effect.
```bash
--train-args "--load-model checkpoints/checkpoint_current --learning-rate 5e-5 --death-penalty 30"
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
| `train.py` | PPO training entry point |
| `run_loop.py` | Orchestrates Fuse launch and training iterations |
| `ml_client.py` | UNIX socket client for the Fuse ML bridge |
| `deathchase.szx` | Fuse save state used as episode reset point |
| `3D Death Chase (1983)(Micromega).tzx` | Original tape image |
| `checkpoints/` | Named model checkpoints |
