#!/usr/bin/env python3
"""Measure how well a trained model plays, separately from training.

    python evaluate.py checkpoints/checkpoint_current
    python evaluate.py checkpoints/checkpoint_current --stochastic --out eval.json
    python evaluate.py checkpoints/checkpoint_current --watch --episodes 1

Every episode N uses random seed N, so two models evaluated with the same
--episodes and --first-seed face the same starting forests and can be compared.
An episode ends at the first crash. One that reaches --max-minutes of game time
counts as survived, not as a death.

Works with models from train.py and train_tick.py: the matching environment is
chosen from the model. Their steps differ in length, so compare minutes of play.

Each worker launches its own headless Fuse on a private socket, so this never
touches the default socket used by run_loop.py.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import multiprocessing as mp
import os
import random
import shutil
import signal
import subprocess
import sys
import tempfile

import numpy as np

# Memory written to vary each episode, and read to track progress
RNG_SEED_ADDR    = 0x5CB0   # 2 bytes: tree/bike random generator (high byte 0-7)
RNG_COUNTER_ADDR = 0x5DCF   # 2 bytes
SECTOR_ADDR      = 0x5DD1   # 1-8; returns to 1 after sector 8
SECTORS          = 8
BIKE_SCORE       = 1000     # score units in memory for one bike
FRAMES_PER_MIN   = 50 * 60


def play_episode(env, model, seed: int, deterministic: bool, max_frames: int) -> dict:
    import torch

    torch.manual_seed(seed)
    rng = random.Random(seed)
    obs, _ = env.reset(seed=seed)
    client = env._client
    client.write_bytes(RNG_SEED_ADDR, bytes([rng.randrange(256), rng.randrange(8)]))
    client.write_bytes(RNG_COUNTER_ADDR, bytes([rng.randrange(256), rng.randrange(256)]))

    frames = [0] * SECTORS
    last_frame = client.get_info()["frame_count"]
    score = env._score
    steps = bikes = 0
    while True:
        sector = client.read_bytes(SECTOR_ADDR, 1)[0]
        action, _ = model.predict(obs, deterministic=deterministic)
        obs, _, died, _, info = env.step(int(action))
        steps += 1
        frame = client.get_info()["frame_count"]
        frames[min(max(sector, 1), SECTORS) - 1] += frame - last_frame
        last_frame = frame
        bikes += max(0, info["score"] - score) // BIKE_SCORE
        score = info["score"]
        if died or sum(frames) >= max_frames:
            return {"seed": seed, "steps": steps, "died": bool(died), "bikes": bikes,
                    "end_sector": sector, "frames_by_sector": frames}


def worker(index: int, args, seeds, results, tmp: str) -> None:
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))   # so `finally` runs
    env = fuse = None
    try:
        import torch
        from stable_baselines3 import PPO
        from deathchase_env import DeathchaseEnv
        from deathchase_tick_env import OBS_SIZE as TICK_OBS_SIZE, DeathchaseTickEnv
        from run_loop import launch_fuse, wait_for_fuse

        torch.set_num_threads(1)
        sock = os.path.join(tmp, f"{index}.sock")
        with contextlib.redirect_stdout(io.StringIO()):
            fuse = launch_fuse(sock, args.snapshot, args.fuse_speed, visual=args.watch, scale=2)
            ready = wait_for_fuse(sock, 30, 0.25)
        if not ready:
            raise RuntimeError("Fuse did not become ready in 30 s")
        model = PPO.load(args.model, device="cpu")
        if model.observation_space.shape == (TICK_OBS_SIZE,):
            env = DeathchaseTickEnv(sock, headless=not args.watch)
        else:
            env = DeathchaseEnv(socket_path=sock, max_steps=0, headless=not args.watch,
                                frames_per_action=args.frames_per_action)
        while True:
            seed = seeds.get()
            if seed is None:
                break
            results.put(play_episode(env, model, seed, not args.stochastic,
                                     int(args.max_minutes * FRAMES_PER_MIN)))
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        results.put({"error": f"worker {index}: {type(exc).__name__}: {exc}"})
    finally:
        # A second signal must not cut this short, or Fuse is left running
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        if env is not None:
            env.close()
        if fuse is not None:
            for stop in (lambda: None, fuse.terminate, fuse.kill):
                stop()
                try:
                    fuse.wait(3)
                    break
                except subprocess.TimeoutExpired:
                    continue


def summarise(episodes: list[dict]) -> dict:
    steps   = np.array([e["steps"] for e in episodes])
    died    = np.array([e["died"] for e in episodes])
    minutes = np.array([sum(e["frames_by_sector"]) for e in episodes]) / FRAMES_PER_MIN

    # Resample whole episodes to get 95% intervals
    pick = np.random.default_rng(0).integers(len(episodes), size=(5000, len(episodes)))
    interval = lambda x: [float(v) for v in np.percentile(x, [2.5, 97.5])]
    rate_ci = interval(died[pick].sum(1) / minutes[pick].sum(1))
    if not died.any():
        rate_ci = [0.0, 3.0 / float(minutes.sum())]   # "rule of three" upper bound

    by_sector = []
    for s in range(SECTORS):
        mins = sum(e["frames_by_sector"][s] for e in episodes) / FRAMES_PER_MIN
        deaths = sum(e["died"] and e["end_sector"] == s + 1 for e in episodes)
        by_sector.append({"sector": s + 1, "minutes": mins, "deaths": deaths})

    return {
        "episodes": len(episodes), "deaths": int(died.sum()),
        "survived_to_cap": int((~died).sum()),
        "mean_minutes": float(minutes.mean()), "mean_minutes_ci95": interval(minutes[pick].mean(1)),
        "median_minutes": float(np.median(minutes)), "max_minutes": float(minutes.max()),
        "mean_steps": float(steps.mean()),
        "deaths_per_minute": float(died.sum() / minutes.sum()),
        "deaths_per_minute_ci95": rate_ci,
        "bikes_per_minute": float(sum(e["bikes"] for e in episodes) / minutes.sum()),
        "by_sector": by_sector,
    }


def report(args, s: dict) -> None:
    mode = "stochastic" if args.stochastic else "deterministic"
    print(f"\n{args.model} ({mode}): {s['episodes']} episodes, {s['deaths']} deaths, "
          f"{s['survived_to_cap']} survived to the {args.max_minutes:g}-minute cap")
    lo, hi = s["mean_minutes_ci95"]
    print(f"  Episode length    mean {s['mean_minutes']:.2f} minutes of play (95% CI {lo:.2f}-{hi:.2f}), "
          f"median {s['median_minutes']:.2f}, max {s['max_minutes']:.2f}; mean {s['mean_steps']:,.0f} steps")
    lo, hi = s["deaths_per_minute_ci95"]
    print(f"  Deaths            {s['deaths_per_minute']:.3f} per minute of play "
          f"(95% CI {lo:.3f}-{hi:.3f})")
    print(f"  Bikes shot        {s['bikes_per_minute']:.2f} per minute of play")
    print("  Sector   minutes   deaths   deaths/min")
    for r in s["by_sector"]:
        rate = f"{r['deaths'] / r['minutes']:.3f}" if r["minutes"] else "-"
        print(f"  {r['sector']:>6} {r['minutes']:>9.1f} {r['deaths']:>8} {rate:>12}")


def parse_args() -> argparse.Namespace:
    from run_loop import FUSE_SNAPSHOT

    p = argparse.ArgumentParser(description="Evaluate a Deathchase model")
    p.add_argument("model", help="Model path, with or without .zip")
    p.add_argument("--episodes",   type=int, default=90)
    p.add_argument("--first-seed", type=int, default=0)
    p.add_argument("--max-minutes", type=float, default=20, help="Game time at which to stop an episode")
    p.add_argument("--stochastic", action="store_true",
                   help="Sample actions as in training (default: always take the best action)")
    p.add_argument("--frames-per-action", type=int, default=3, help="For train.py models only")
    p.add_argument("--workers",    type=int, default=2, help="Emulators to run at once")
    p.add_argument("--watch",      action="store_true", help="Show one game at a time, at normal speed")
    p.add_argument("--fuse-speed", type=int, default=None,
                   help="Emulation speed %% (default: 100 with --watch, otherwise 100000)")
    p.add_argument("--snapshot",   default=FUSE_SNAPSHOT)
    p.add_argument("--out",        default="", help="Also save full results as JSON")
    args = p.parse_args()
    if args.watch:
        args.workers = 1
    if args.fuse_speed is None:
        args.fuse_speed = 100 if args.watch else 100_000
    if args.episodes < 1 or args.workers < 1 or args.max_minutes <= 0:
        p.error("--episodes and --workers must be at least 1, and --max-minutes above 0")
    if not os.path.exists(args.model) and not os.path.exists(args.model + ".zip"):
        p.error(f"model not found: {args.model}")
    return args


def main() -> int:
    args = parse_args()
    signal.signal(signal.SIGTERM, signal.default_int_handler)   # clean up when killed too
    ctx = mp.get_context("spawn")
    seeds, results = ctx.Queue(), ctx.Queue()
    for seed in range(args.first_seed, args.first_seed + args.episodes):
        seeds.put(seed)
    count = min(args.workers, args.episodes)
    for _ in range(count):
        seeds.put(None)

    tmp = tempfile.mkdtemp(prefix="dc-")
    procs = [ctx.Process(target=worker, args=(i, args, seeds, results, tmp)) for i in range(count)]
    episodes, error = [], ""
    try:
        for proc in procs:
            proc.start()
        while len(episodes) < args.episodes and not error:
            try:
                item = results.get(timeout=1)
            except Exception:   # queue.Empty
                if not any(proc.is_alive() for proc in procs) and results.empty():
                    error = "all workers stopped early"
                continue
            if "error" in item:
                error = item["error"]
                break
            episodes.append(item)
            end = "died" if item["died"] else "survived"
            minutes = sum(item["frames_by_sector"]) / FRAMES_PER_MIN
            print(f"[{len(episodes)}/{args.episodes}] seed {item['seed']}: {end} at {minutes:.2f} min, "
                  f"sector {item['end_sector']}, {item['bikes']} bikes", flush=True)
    except KeyboardInterrupt:
        error = "interrupted"
    finally:
        for proc in procs:
            if error and proc.is_alive():
                proc.terminate()
            if proc.pid:
                proc.join(15)
        shutil.rmtree(tmp, ignore_errors=True)

    # A partial set would favour whichever episodes finished first, so don't score it
    if error:
        print(f"\nERROR: {error}. {len(episodes)} of {args.episodes} episodes finished; "
              "no summary, because a partial set is biased.", file=sys.stderr)
        return 1

    episodes.sort(key=lambda e: e["seed"])
    summary = summarise(episodes)
    report(args, summary)
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"settings": vars(args), "summary": summary, "episodes": episodes}, f, indent=1)
        print(f"\nSaved {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
