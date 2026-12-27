#!/usr/bin/env python3
"""Players that read tree positions from memory, to show what is achievable.

    python analysis/ram_players.py shield --model checkpoints/checkpoint_current
    python analysis/ram_players.py planner
    python analysis/ram_players.py rhythm

shield   A trained model, with any steer that leads to a certain crash replaced.
planner  No model: looks ahead through every steering choice and picks a safe one.
rhythm   Ignores the trees: steers only on ticks when no new row of trees appears.
         --wrong-beat steers on the other ticks instead, and should crash quickly.

These are references for what the game allows, not learned policies. plan.c and
sim.c are a C port of the game's own tree, steering and collision code.
A tick is one pass of the game's main loop: 6-7 frames at full speed.
"""

from __future__ import annotations

import argparse
import ctypes
import os
import random
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from deathchase_env import ACTIONS, DeathchaseEnv                       # noqa: E402
from run_loop import (FUSE_SNAPSHOT, FUSE_SPEED_HEADLESS, launch_fuse,  # noqa: E402
                      wait_for_fuse)

GRID_ADDR, GRID_LEN = 0x7CA0, 0x360   # 32 bytes per row; non-zero = tree
PARITY_ADDR = 0x64F3                  # flips each tick; bit 0 set = new row of trees
STEER_ADDR  = 0x5E36                  # widths patched into the game's steering code
STATE_ADDR  = 0x5DC0                  # 45 bytes of game variables


class TreeState(ctypes.Structure):    # must match S in sim.c
    _fields_ = [("g", ctypes.c_uint8 * GRID_LEN), ("par", ctypes.c_uint8), ("hb", ctypes.c_int8),
                ("l", ctypes.c_uint8), ("r", ctypes.c_uint8), ("f", ctypes.c_uint8)]


def build_planner(tmp: str) -> ctypes.CDLL:
    lib = os.path.join(tmp, "plan.so")
    subprocess.run(["cc", "-O2", "-w", "-shared", "-fPIC", "-o", lib, os.path.join(HERE, "plan.c")], check=True)
    return ctypes.CDLL(lib)


def read_trees(client) -> TreeState:
    s = TreeState()
    s.g[:] = list(client.read_bytes(GRID_ADDR, GRID_LEN))
    s.par = client.read_bytes(PARITY_ADDR, 1)[0]
    hb = client.read_bytes(0x5DDF, 1)[0]
    s.hb = hb - 256 if hb > 127 else hb
    code = client.read_bytes(STEER_ADDR, 0x5E90 - STEER_ADDR)
    s.l, s.r, s.f = code[0], code[0x5E5C - STEER_ADDR], code[0x5E8F - STEER_ADDR]
    return s


def safe_steers(planner, state: TreeState, depth: int) -> set[int]:
    """Steers (-1 left, 0 straight, 1 right) that can still survive `depth` ticks."""
    mask = planner.safemask(ctypes.byref(state), depth)
    return {a for a in (-1, 0, 1) if mask >> (a + 1) & 1}


def next_tick(client, chord: str, max_frames: int = 5000) -> bool:
    before = client.read_bytes(PARITY_ADDR, 1)
    for _ in range(max_frames):          # level changes can take 400+ frames
        client.step_attrs(chord, 1)
        if client.read_bytes(PARITY_ADDR, 1) != before:
            client.step_attrs(chord, 1)  # let the game finish updating the trees
            return True
    return False


def steer_of(action: int) -> int:
    keys = ACTIONS[action].split("+")
    return -1 if "1" in keys else 1 if "0" in keys else 0


def shielded_action(action: int, safe: set[int]) -> int:
    want = steer_of(action)
    if not safe or want in safe:
        return action
    steer = next(a for a in (0, -want, 1, -1) if a in safe)
    keys = ["9"] + (["space"] if "space" in ACTIONS[action] else []) + {-1: ["1"], 0: [], 1: ["0"]}[steer]
    return ACTIONS.index("+".join(keys))


def bike_direction(game: bytes) -> int:
    xs = [x for x, bit in ((game[6], 1), (game[7], 2)) if game[8] & bit and x < 0x21]
    if not xs:
        return 0
    x = min(xs, key=lambda v: abs(v - 16))
    return (x > 16) - (x < 16)


def play_shield(env, planner, args, obs) -> str:
    from stable_baselines3 import PPO

    model = PPO.load(args.model, device="cpu")
    changed = 0
    for step in range(1, args.limit + 1):
        wanted = int(model.predict(obs, deterministic=True)[0])
        action = shielded_action(wanted, safe_steers(planner, read_trees(env._client), 6))
        changed += action != wanted
        obs, _, died, _, _ = env.step(action)
        if died:
            break
    return f"{'DIED' if died else 'survived'} after {step:,} steps; {100 * changed / step:.2f}% of moves changed"


def play_by_tick(env, planner, args, rng) -> str:
    client, lives = env._client, env._lives
    chord = "9"
    for tick in range(1, args.limit + 1):
        if not next_tick(client, chord):
            return f"STUCK after {tick:,} ticks"
        if client.read_bytes(0x6987, 1)[0] - 0x30 < lives:
            return f"DIED after {tick:,} ticks"
        game = client.read_bytes(STATE_ADDR, 45)
        want = bike_direction(game)
        if args.player == "planner":
            state = read_trees(client)
            safe = safe_steers(planner, state, 12) or safe_steers(planner, state, 2) or {-1, 0, 1}
            steer = next(a for a in (want, 0, -1, 1) if a in safe)
        else:
            new_row = client.read_bytes(PARITY_ADDR, 1)[0] & 1
            steer = 0 if new_row != args.wrong_beat else want or rng.choice((-1, 1))
        fire = game[22] == 3 and game[23] == 0 and game[44] == 0
        chord = "9" + ("+space" if fire else "") + {-1: "+1", 0: "", 1: "+0"}[steer]
    return f"survived {args.limit:,} ticks"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("player", choices=("shield", "planner", "rhythm"))
    p.add_argument("--model", default=os.path.join(HERE, "..", "checkpoints", "checkpoint_current"))
    p.add_argument("--limit", type=int, default=5000, help="Steps (shield) or ticks (others) to play")
    p.add_argument("--seed",  type=int, default=0)
    p.add_argument("--wrong-beat", action="store_true", help="rhythm only: the version that should crash")
    args = p.parse_args()

    tmp, fuse, env = tempfile.mkdtemp(prefix="dc-"), None, None
    try:
        planner = build_planner(tmp)
        sock = os.path.join(tmp, "ram.sock")
        fuse = launch_fuse(sock, FUSE_SNAPSHOT, FUSE_SPEED_HEADLESS, visual=False)
        if not wait_for_fuse(sock, 30, 0.25):
            sys.exit("Fuse did not become ready")
        env = DeathchaseEnv(socket_path=sock, max_steps=0)
        obs, _ = env.reset()
        rng = random.Random(args.seed)
        env._client.write_bytes(0x5CB0, bytes([rng.randrange(256), rng.randrange(8)]))
        env._client.write_bytes(0x5DCF, bytes([rng.randrange(256), rng.randrange(256)]))
        play = play_shield(env, planner, args, obs) if args.player == "shield" else play_by_tick(env, planner, args, rng)
        sector = env._client.read_bytes(0x5DD1, 1)[0]
        score = env._read_score_and_lives()[0]
        print(f"{args.player} seed {args.seed}: {play}; {score // 1000} bikes, in sector {sector}")
    finally:
        if env is not None:
            env.close()
        if fuse is not None:
            try:
                fuse.wait(3)
            except subprocess.TimeoutExpired:
                fuse.kill()
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
