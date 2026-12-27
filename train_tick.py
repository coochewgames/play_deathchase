#!/usr/bin/env python3
"""Train PPO on deathchase_tick_env.py (one decision per game tick).

    .venv/bin/python train_tick.py --timesteps 2000000
    .venv/bin/python train_tick.py --timesteps 2000000 --load-model tick_model

Add --watch to see the model improve: a separate window plays short games at
normal speed, loading the newest version of the model before each one. Training
carries on at full speed behind it, and closing the window does not stop it.

Launches its own headless Fuse per environment and closes them all at the end.
Ctrl-C saves the model before stopping. Measure the result with evaluate.py.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import multiprocessing as mp
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections import deque

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.vec_env import SubprocVecEnv

from deathchase_tick_env import DeathchaseTickEnv
from run_loop import FUSE_SNAPSHOT, launch_fuse, wait_for_fuse

FRAMES_PER_MIN = 50 * 60


class Progress(BaseCallback):
    """Log every episode, and print death and kill rates every `every` ticks."""

    def __init__(self, log_path: str, every: int):
        super().__init__()
        self.log_path, self.every, self.next_print = log_path, every, every
        self.recent = deque(maxlen=300)
        self.started = time.time()

    def _on_training_start(self) -> None:
        self.next_print += self.num_timesteps

    def _on_step(self) -> bool:
        for info, done in zip(self.locals["infos"], self.locals["dones"]):
            if not done:
                continue
            episode = {k: int(info[k]) for k in ("start_sector", "sector", "frames", "bikes")}
            episode.update(timestep=self.num_timesteps, died=not info.get("TimeLimit.truncated", False))
            self.recent.append(episode)
            with open(self.log_path, "a") as f:
                f.write(json.dumps(episode) + "\n")
        if self.num_timesteps >= self.next_print and self.recent:
            self.next_print += self.every
            rate = lambda eps: sum(e["died"] for e in eps) * FRAMES_PER_MIN / max(1, sum(e["frames"] for e in eps))
            groups = "  ".join(
                f"s{lo}-{hi} {rate(eps):.2f}" for lo, hi in ((1, 2), (3, 4), (5, 6), (7, 8))
                if (eps := [e for e in self.recent if lo <= e["start_sector"] <= hi]))
            minutes = sum(e["frames"] for e in self.recent) / FRAMES_PER_MIN
            print(f"{self.num_timesteps:>10,} ticks  {time.time() - self.started:6.0f}s  "
                  f"deaths/min {rate(self.recent):6.2f}  (by start sector: {groups})  "
                  f"bikes/min {sum(e['bikes'] for e in self.recent) / minutes:5.2f}", flush=True)
        return True


class SaveLatest(BaseCallback):
    """Keep a copy of the newest model for the --watch window."""

    def __init__(self, path: str):
        super().__init__()
        self.path = path

    def _on_step(self) -> bool:
        return True

    def _on_rollout_start(self) -> None:
        self.model.save(self.path + ".new.zip")
        os.replace(self.path + ".new.zip", self.path)            # never half-written


def show_games(sock: str, model_path: str) -> None:
    """Play the newest model at normal speed until the window or training closes."""
    import torch

    signal.signal(signal.SIGINT, signal.SIG_IGN)                 # the parent stops us
    torch.set_num_threads(1)
    env = DeathchaseTickEnv(sock, max_ticks=470, start_sectors=tuple(range(1, 9)), headless=False)
    try:
        while True:
            if not os.path.exists(model_path):
                time.sleep(0.5)
                continue
            model = PPO.load(model_path, device="cpu")
            obs, _ = env.reset()
            sector = 0
            done = False
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, _, died, stopped, info = env.step(int(action))
                done = died or stopped
                if info["sector"] != sector:
                    sector = info["sector"]
                    env._client.cmd(f"OVERLAY TRAINED {model.num_timesteps // 1000}K TICKS - SECTOR {sector}")
            time.sleep(1.0)
    except (RuntimeError, OSError):
        pass                                                     # window closed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train PPO with one decision per game tick")
    p.add_argument("--timesteps",     type=int,   default=2_000_000, help="Game ticks, over all environments")
    p.add_argument("--envs",          type=int,   default=6, help="Emulators to run at once")
    p.add_argument("--model-out",     default="tick_model")
    p.add_argument("--load-model",    default="")
    p.add_argument("--episode-log",   default="episode_log_tick.jsonl")
    p.add_argument("--checkpoint-freq", type=int, default=250_000, help="Ticks between checkpoints (0 = none)")
    p.add_argument("--max-ticks",     type=int,   default=3000, help="End an uncrashed episode here")
    p.add_argument("--learning-rate", type=float, default=3e-4, help="Falls steadily to a tenth of this")
    p.add_argument("--gamma",         type=float, default=0.99)
    p.add_argument("--ent-coef",      type=float, default=0.005)
    p.add_argument("--n-steps",       type=int,   default=512, help="Ticks per environment per update")
    p.add_argument("--batch-size",    type=int,   default=256)
    p.add_argument("--net-arch",      default="256,256")
    p.add_argument("--seed",          type=int,   default=0)
    p.add_argument("--fuse-speed",    type=int,   default=100_000)
    p.add_argument("--watch",         action="store_true", help="Show the newest model playing while it trains")
    p.add_argument("--scale",         type=int,   default=2, help="Window size with --watch: 1-4")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    signal.signal(signal.SIGTERM, signal.default_int_handler)   # save and clean up when killed too
    schedule = lambda left: args.learning_rate * (0.1 + 0.9 * left)
    tmp, fuses, vec_env, model, status = tempfile.mkdtemp(prefix="dc-"), [], None, None, 0
    viewer = None
    try:
        socks = [os.path.join(tmp, f"{i}.sock") for i in range(args.envs)]
        with contextlib.redirect_stdout(io.StringIO()):
            for sock in socks:
                fuses.append(launch_fuse(sock, FUSE_SNAPSHOT, args.fuse_speed, visual=False))
            ready = all(wait_for_fuse(sock, 30, 0.25) for sock in socks)
        if not ready:
            raise RuntimeError("Fuse did not become ready in 30 s")

        vec_env = SubprocVecEnv(
            [lambda s=s: DeathchaseTickEnv(s, args.max_ticks, start_sectors=tuple(range(1, 9))) for s in socks],
            start_method="spawn")
        if args.load_model:
            model = PPO.load(args.load_model, env=vec_env, device="cpu", custom_objects={
                "learning_rate": schedule, "lr_schedule": schedule, "ent_coef": args.ent_coef,
                "gamma": args.gamma, "n_steps": args.n_steps, "batch_size": args.batch_size})
            model.set_random_seed(args.seed)
        else:
            layers = [int(x) for x in args.net_arch.split(",")]
            model = PPO("MlpPolicy", vec_env, learning_rate=schedule, n_steps=args.n_steps,
                        batch_size=args.batch_size, gamma=args.gamma, ent_coef=args.ent_coef,
                        target_kl=0.03, policy_kwargs={"net_arch": layers}, device="cpu", seed=args.seed)

        callbacks = [Progress(args.episode_log, every=50_000)]
        if args.watch:
            sock, latest = os.path.join(tmp, "watch.sock"), os.path.join(tmp, "latest.zip")
            with contextlib.redirect_stdout(io.StringIO()):
                fuses.append(launch_fuse(sock, FUSE_SNAPSHOT, 100, visual=True, scale=args.scale))
                ready = wait_for_fuse(sock, 30, 0.25)
            if ready:
                viewer = mp.get_context("spawn").Process(target=show_games, args=(sock, latest), daemon=True)
                viewer.start()
                callbacks.append(SaveLatest(latest))
            else:
                print("The --watch window did not open; training without it.")
        if args.checkpoint_freq:
            callbacks.append(CheckpointCallback(max(1, args.checkpoint_freq // args.envs),
                                                "checkpoints", name_prefix="ckpt_" + os.path.basename(args.model_out)))
        # A loaded model carries on counting from where it stopped
        model.learn(args.timesteps, callback=callbacks, reset_num_timesteps=not args.load_model)
    except KeyboardInterrupt:
        print("\nInterrupted.")
        status = 130
    except (RuntimeError, OSError, EOFError) as exc:
        print(f"\nERROR: training stopped early: {type(exc).__name__}: {exc}", file=sys.stderr)
        status = 1
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)           # don't cut the clean-up short
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        if viewer is not None:
            viewer.terminate()
        if model is not None and model.num_timesteps:
            model.save(args.model_out)
            print(f"Saved {args.model_out}.zip after {model.num_timesteps:,} ticks")
        for fuse in fuses:
            fuse.terminate()
        for fuse in fuses:
            try:
                fuse.wait(5)
            except subprocess.TimeoutExpired:
                fuse.kill()
        if vec_env is not None:
            for proc in vec_env.processes:
                proc.terminate()
        shutil.rmtree(tmp, ignore_errors=True)
    return status


if __name__ == "__main__":
    sys.exit(main())
