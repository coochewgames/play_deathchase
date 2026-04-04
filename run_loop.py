#!/usr/bin/env python3
"""Orchestrate Fuse + Deathchase training iterations.

Usage (single run):
    python run_loop.py

Usage (N iterations, continuing from previous model):
    python run_loop.py --iterations 10 --timesteps 100000 --continue-model

Extra train.py flags can be passed after --train-args:
    python run_loop.py --train-args "--death-penalty 3.0 --ent-coef 0.02"
"""

from __future__ import annotations

import argparse
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

# ── defaults ───────────────────────────────────────────────────────────────────

FUSE_BIN          = "/Users/roddy/Dev/fuse/fuse/fuse"
FUSE_SOCKET       = "/tmp/fuse-ml.sock"
FUSE_SNAPSHOT     = "/Users/roddy/Dev/fuse/play_deathchase/deathchase.szx"
FUSE_SPEED_HEADLESS = 3000   # emulation speed % when headless (no rendering overhead)
FUSE_SPEED_VISUAL   = 100    # emulation speed % when visual (100 = real-time)
FUSE_READY_TIMEOUT_S = 30
FUSE_READY_POLL_S    = 0.25

PYTHON       = str(Path(sys.executable))
TRAIN_SCRIPT = str(Path(__file__).parent / "train.py")
MODEL_PATH   = "deathchase_model"
EPISODE_LOG  = "episode_log.jsonl"


# ── Fuse process management ────────────────────────────────────────────────────

def _readline_sock(sock: socket.socket) -> str:
    buf = b""
    while b"\n" not in buf:
        chunk = sock.recv(4096)
        if not chunk:
            raise RuntimeError("socket closed")
        buf += chunk
    line, _ = buf.split(b"\n", 1)
    return line.decode("utf-8", errors="replace").strip()


def kill_existing_fuse(socket_path: str) -> None:
    if not os.path.exists(socket_path):
        return
    try:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(3.0)
        sock.connect(socket_path)
        _readline_sock(sock)
        sock.sendall(b"QUIT\n")
        try:
            _readline_sock(sock)
        except Exception:
            pass
        sock.close()
        print("[loop] Sent QUIT to existing Fuse instance.")
        time.sleep(1.0)
    except Exception:
        pass
    try:
        os.unlink(socket_path)
    except FileNotFoundError:
        pass


def launch_fuse(socket_path: str, snapshot: str, speed: int, visual: bool, scale: int = 1) -> subprocess.Popen:
    env = os.environ.copy()
    env["FUSE_ML_MODE"]            = "1"
    env["FUSE_ML_SOCKET"]          = socket_path
    env["FUSE_ML_RESET_SNAPSHOT"]  = snapshot
    if not visual:
        env["FUSE_ML_VISUAL"] = "0"

    cmd = [FUSE_BIN, f"--speed={speed}"]
    if visual and scale > 1:
        scaler_id = f"{scale}x" if scale <= 4 else "4x"
        cmd += [f"--graphics-filter={scaler_id}"]
    print(f"[loop] Launching Fuse: {' '.join(cmd)}")
    return subprocess.Popen(
        cmd,
        env    = env,
        cwd    = str(Path(FUSE_BIN).parent),
        stdout = subprocess.DEVNULL,
        stderr = subprocess.DEVNULL,
    )


def wait_for_fuse(socket_path: str, timeout_s: float, poll_s: float) -> bool:
    deadline = time.monotonic() + timeout_s
    attempt  = 0
    while time.monotonic() < deadline:
        attempt += 1
        try:
            if not os.path.exists(socket_path):
                raise FileNotFoundError
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.settimeout(2.0)
            sock.connect(socket_path)
            banner = _readline_sock(sock)
            if not banner.startswith("OK READY"):
                sock.close()
                raise RuntimeError(f"unexpected banner: {banner!r}")
            sock.sendall(b"PING\n")
            pong = _readline_sock(sock)
            sock.close()
            if "PONG" in pong or pong.startswith("OK"):
                print(f"[loop] Fuse ready after {attempt} poll(s).")
                return True
        except Exception:
            pass
        time.sleep(poll_s)
    return False


# ── training subprocess ────────────────────────────────────────────────────────

def run_training(
    timesteps:   int,
    model_out:   str,
    episode_log: str,
    load_model:  str,
    extra_args:  list[str],
    visual:      bool,
) -> int:
    cmd = [
        PYTHON, TRAIN_SCRIPT,
        "--timesteps",  str(timesteps),
        "--model-out",  model_out,
        "--episode-log", episode_log,
        "--socket",     FUSE_SOCKET,
    ]
    if load_model and Path(load_model + ".zip").exists():
        cmd += ["--load-model", load_model]
        print(f"[loop] Continuing from model: {load_model}.zip")
    else:
        print("[loop] Starting fresh model.")
    if visual:
        cmd.append("--visual")
    cmd += extra_args
    print(f"[loop] Training: {' '.join(cmd)}\n")
    return subprocess.run(cmd).returncode


# ── argument parsing ───────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fuse + Deathchase training loop")
    p.add_argument("--iterations",    type=int,  default=1)
    p.add_argument("--timesteps",     type=int,  default=100_000)
    p.add_argument("--model-out",     default=MODEL_PATH)
    p.add_argument("--episode-log",   default=EPISODE_LOG)
    p.add_argument("--continue-model",action="store_true",
                   help="Load --model-out if it exists and continue training")
    p.add_argument("--visual",        action="store_true")
    p.add_argument("--scale",         type=int, default=1,
                   help="Display scale factor when using --visual (1, 2, 3, or 4)")
    p.add_argument("--fuse-speed",    type=int, default=None,
                   help="Emulation speed %% (default: 3000 headless, 100 visual)")
    p.add_argument("--snapshot",      default=FUSE_SNAPSHOT)
    p.add_argument("--train-args",    default="",
                   help="Extra arguments forwarded to train.py (quote the whole string)")
    return p.parse_args()


# ── main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    args            = parse_args()
    extra_train_args = args.train_args.split() if args.train_args.strip() else []
    fuse_speed = args.fuse_speed if args.fuse_speed is not None else (
        FUSE_SPEED_VISUAL if args.visual else FUSE_SPEED_HEADLESS
    )
    fuse_proc: subprocess.Popen | None = None

    def shutdown(signum=None, frame=None):
        print("\n[loop] Interrupted — shutting down.")
        if fuse_proc and fuse_proc.poll() is None:
            try:
                fuse_proc.terminate()
            except Exception:
                pass
        sys.exit(1)

    signal.signal(signal.SIGINT,  shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    for iteration in range(1, args.iterations + 1):
        print(f"\n{'━' * 60}")
        print(f"  ITERATION {iteration} / {args.iterations}")
        print(f"{'━' * 60}\n")

        kill_existing_fuse(FUSE_SOCKET)

        fuse_proc = launch_fuse(FUSE_SOCKET, args.snapshot, fuse_speed, args.visual, args.scale)

        print(f"[loop] Waiting for Fuse (up to {FUSE_READY_TIMEOUT_S}s)…")
        if not wait_for_fuse(FUSE_SOCKET, FUSE_READY_TIMEOUT_S, FUSE_READY_POLL_S):
            print("[loop] ERROR: Fuse did not become ready in time.")
            if fuse_proc.poll() is None:
                fuse_proc.terminate()
            sys.exit(1)

        load_model = args.model_out if args.continue_model else ""
        rc = run_training(
            timesteps   = args.timesteps,
            model_out   = args.model_out,
            episode_log = args.episode_log,
            load_model  = load_model,
            extra_args  = extra_train_args,
            visual      = args.visual,
        )
        if rc != 0:
            print(f"[loop] WARNING: train.py exited with code {rc}")

        if fuse_proc.poll() is None:
            print("[loop] Fuse still running — sending QUIT.")
            kill_existing_fuse(FUSE_SOCKET)
            try:
                fuse_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                fuse_proc.terminate()
        fuse_proc = None

        if iteration < args.iterations:
            print(f"\n[loop] Iteration {iteration} complete. Next in 2s…")
            time.sleep(2.0)
            args.continue_model = True

    print("\n[loop] All iterations complete.")


if __name__ == "__main__":
    main()
