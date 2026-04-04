#!/usr/bin/env python3
"""Train PPO on the Deathchase environment."""

from __future__ import annotations

import argparse
import json
import logging
import socket
from typing import Any, Dict

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.utils import get_schedule_fn
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor

from deathchase_env import DeathchaseEnv

logging.basicConfig(
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


# ── Episode logger ─────────────────────────────────────────────────────────────

from stable_baselines3.common.callbacks import BaseCallback


class EpisodeLoggerCallback(BaseCallback):
    """Write one JSON line per episode to a .jsonl log file."""

    def __init__(self, log_path: str):
        super().__init__()
        self.log_path = log_path
        self._ep_count = 0
        self._reset()

    def _reset(self) -> None:
        self._ep_steps = 0
        self._ep_reward = 0.0
        self._ep_score = 0
        self._ep_kills = 0

    def _on_step(self) -> bool:
        infos   = self.locals.get("infos", [])
        rewards = self.locals.get("rewards", [])
        dones   = self.locals.get("dones", [])
        if not infos:
            return True

        info   = infos[0] if isinstance(infos[0], dict) else {}
        reward = float(rewards[0]) if rewards else 0.0
        done   = bool(dones[0]) if dones else False

        self._ep_steps  += 1
        self._ep_reward += reward
        self._ep_kills  += int(info.get("kills", 0))
        if isinstance(info.get("score"), int):
            self._ep_score = info["score"]

        if done:
            self._ep_count += 1
            record: Dict[str, Any] = {
                "episode":      self._ep_count,
                "timestep":     self.num_timesteps,
                "steps":        self._ep_steps,
                "total_reward": round(self._ep_reward, 3),
                "score":        self._ep_score,
                "kills":        self._ep_kills,
            }
            try:
                with open(self.log_path, "a") as f:
                    f.write(json.dumps(record) + "\n")
            except Exception as exc:
                logger.warning("Failed to write episode log: %s", exc)
            self._reset()

        return True


# ── CLI ────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train PPO on Deathchase")
    p.add_argument("--socket",            default="/tmp/fuse-ml.sock")
    p.add_argument("--socket-timeout-s",  type=float, default=30.0)
    p.add_argument("--timesteps",         type=int,   default=200_000)
    p.add_argument("--frames-per-action", type=int,   default=3)
    p.add_argument("--max-steps",         type=int,   default=0,
                   help="Max steps per episode (0 = unlimited, episode ends on death only)")
    p.add_argument("--model-out",         default="deathchase_model")
    p.add_argument("--load-model",        default="")
    p.add_argument("--episode-log",       default="episode_log.jsonl")
    p.add_argument("--checkpoint-dir",    default="checkpoints",
                   help="Directory for automatic periodic checkpoints")
    p.add_argument("--checkpoint-freq",   type=int, default=10_000,
                   help="Save a checkpoint every N timesteps (0 = disabled)")
    p.add_argument("--tensorboard-log",   default=None)
    p.add_argument("--warmup-steps",      type=int,   default=5)
    p.add_argument("--kill-reward",       type=float, default=1.0)
    p.add_argument("--death-penalty",     type=float, default=50.0)
    p.add_argument("--speed-reward",      type=float, default=0.001)
    p.add_argument("--range-reward",      type=float, default=0.005)
    p.add_argument("--ent-coef",          type=float, default=0.01)
    p.add_argument("--gamma",             type=float, default=0.99)
    p.add_argument("--n-steps",           type=int,   default=2048)
    p.add_argument("--batch-size",        type=int,   default=64)
    p.add_argument("--learning-rate",     type=float, default=3e-4)
    p.add_argument("--net-arch",          default="128,128",
                   help="MLP hidden layer sizes, comma-separated (default: 128,128)")
    p.add_argument("--visual",            action="store_true")
    p.add_argument("--visual-pace-ms",    type=int,   default=0)
    p.add_argument("--device",            default="auto",
                   help="PyTorch device: auto, cpu, cuda, mps")
    return p.parse_args()


def resolve_device(requested: str) -> str:
    # MlpPolicy trains faster on CPU — GPU dispatch overhead dominates for small nets.
    # Only use GPU if explicitly requested.
    if requested == "auto":
        return "cpu"
    return requested


# ── main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    args   = parse_args()
    device = resolve_device(args.device)
    logger.info("Using device: %s", device)

    net_arch = [int(x) for x in args.net_arch.split(",")]

    def make_env():
        return DeathchaseEnv(
            socket_path       = args.socket,
            socket_timeout_s  = args.socket_timeout_s,
            frames_per_action = args.frames_per_action,
            max_steps         = args.max_steps,
            headless          = not args.visual,
            visual_pace_ms    = args.visual_pace_ms,
            warmup_steps      = args.warmup_steps,
            kill_reward       = args.kill_reward,
            death_penalty     = args.death_penalty,
            speed_reward      = args.speed_reward,
            range_reward      = args.range_reward,
        )

    vec_env = VecMonitor(DummyVecEnv([make_env]))

    policy_kwargs = {"net_arch": net_arch}

    if args.load_model:
        model = PPO.load(
            args.load_model,
            env    = vec_env,
            device = device,
            tensorboard_log = args.tensorboard_log,
        )
        model.learning_rate = args.learning_rate
        model.lr_schedule   = get_schedule_fn(args.learning_rate)
        for pg in model.policy.optimizer.param_groups:
            pg["lr"] = args.learning_rate
        logger.info("Loaded model from %s", args.load_model)
    else:
        model = PPO(
            "MlpPolicy",
            vec_env,
            verbose         = 1,
            n_steps         = args.n_steps,
            batch_size      = args.batch_size,
            learning_rate   = args.learning_rate,
            gamma           = args.gamma,
            ent_coef        = args.ent_coef,
            policy_kwargs   = policy_kwargs,
            device          = device,
            tensorboard_log = args.tensorboard_log,
        )

    callbacks = [EpisodeLoggerCallback(args.episode_log)]
    if args.checkpoint_freq > 0:
        import os
        os.makedirs(args.checkpoint_dir, exist_ok=True)
        callbacks.append(CheckpointCallback(
            save_freq    = args.checkpoint_freq,
            save_path    = args.checkpoint_dir,
            name_prefix  = "ckpt",
            verbose      = 0,
        ))

    learn_completed = False
    timed_out       = False
    try:
        try:
            model.learn(
                total_timesteps    = args.timesteps,
                progress_bar       = False,
                callback           = callbacks,
                reset_num_timesteps= True,
            )
            learn_completed = True
        except socket.timeout as exc:
            timed_out = True
            logger.warning("Socket timed out; saving partial model: %s", exc)
        except (RuntimeError, OSError) as exc:
            logger.warning("Emulator connection lost; saving partial model: %s", exc)
    finally:
        try:
            model.save(args.model_out)
            label  = ("partial (timeout)"    if timed_out
                      else ("partial (emulator lost)" if not learn_completed else ""))
            suffix = f" [{label}]" if label else ""
            logger.info("Saved model to %s.zip%s", args.model_out, suffix)
        except Exception as exc:
            logger.error("Failed to save model: %s", exc)
        try:
            vec_env.env_method("quit_emulator")
        except Exception:
            pass
        vec_env.close()


if __name__ == "__main__":
    main()
