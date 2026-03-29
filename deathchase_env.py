#!/usr/bin/env python3
"""Gymnasium environment for 3D Deathchase (ZX Spectrum, 1983).

Observation: flat float32 vector of length OBS_SIZE (41 values).

  [0]     at_full_speed   — 1.0 if speed register == 0, else 0.0
  [1]     bikes_remaining — bikes left this level, normalised to [0, 1] over max 2
  [2]     bike_frame      — distance stage (0=far … 3=in range), normalised to [0, 1]
  [3]     in_range        — 1.0 when bike_frame == 3 (shooting is effective)
  [4]     bike1_x         — bike 1 X position relative to player centre (−1 … +1)
  [5]     bike2_x         — bike 2 X position relative to player centre (−1 … +1)
  [6]     bike1_active    — 1.0 if bike 1 is currently on screen
  [7]     bike2_active    — 1.0 if bike 2 is currently on screen
  [8]     bolt_active     — 1.0 if a photon bolt is currently in flight
  [9:41]  tree_danger[c]  — per-column danger value for columns 0–31:
                            0.0 = no tree trunk in that column,
                            otherwise max_occupied_row / (PLAYFIELD_ROWS−1),
                            so a trunk cell at row 19 (closest) → 1.0.

Actions: 9 discrete key chords (see ACTIONS list).
  The agent should almost always accelerate; fire is only possible at full speed.

Reward:
  +kill_reward    per 100 score points gained  (one bike kill ≈ +1.0)
  +speed_reward   per step at full speed        (encourages staying fast)
  +range_reward   per step with a bike in range (encourages closing distance)
  −death_penalty  when a life is lost
"""

from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from ml_client import FuseMLClient
from deathchase_data import (
    GAME_BATCH_ADDR,
    GAME_BATCH_LEN,
    INK_RED,
    INK_MAGENTA,
    LIVES_ADDR,
    OFF_BIKE1_X,
    OFF_BIKE2_X,
    OFF_BIKE_ACTIVE,
    OFF_BIKE_FRAME,
    OFF_BIKES_REM,
    OFF_BOLT_FIRING,
    OFF_SPEED,
    PLAYFIELD_ROWS,
    PLAYER_X_CENTRE,
    SCORE_ADDR,
    SCORE_LEN,
    SCREEN_COLS,
)

# ── Action space ───────────────────────────────────────────────────────────────

ACTIONS = [
    "9",          # 0: accelerate (straight)
    "9+1",        # 1: accelerate + steer left
    "9+0",        # 2: accelerate + steer right
    "9+space",    # 3: accelerate + fire
    "9+space+1",  # 4: accelerate + fire + steer left
    "9+space+0",  # 5: accelerate + fire + steer right
    "-",          # 6: no-op
    "space+1",    # 7: fire + steer left  (no accelerate — coasting)
    "space+0",    # 8: fire + steer right (no accelerate — coasting)
]

OBS_SIZE = 9 + SCREEN_COLS   # 41


def _decode_score(data: bytes) -> int:
    """Decode a 6-byte ASCII score, e.g. b'000380' → 380.

    The game increments digit bytes one at a time with carry propagation; a byte
    can briefly overshoot '9' (0x39) before wrapping.  Any non-digit byte is
    treated as '0' so a mid-update read doesn't raise an exception.
    """
    digits = "".join(chr(b) if 0x30 <= b <= 0x39 else "0" for b in data)
    return int(digits)


class DeathchaseEnv(gym.Env):
    """Deathchase environment backed by the Fuse ML socket bridge."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        socket_path: str = "/tmp/fuse-ml.sock",
        socket_timeout_s: float = 30.0,
        frames_per_action: int = 3,
        max_steps: int = 2000,
        headless: bool = True,
        visual_pace_ms: int = 0,
        warmup_steps: int = 5,
        kill_reward: float = 1.0,
        death_penalty: float = 2.0,
        speed_reward: float = 0.001,
        range_reward: float = 0.005,
    ):
        super().__init__()
        self.socket_path = socket_path
        self.socket_timeout_s = socket_timeout_s
        self.frames_per_action = frames_per_action
        self.max_steps = max_steps
        self.headless = headless
        self.visual_pace_ms = visual_pace_ms
        self.warmup_steps = warmup_steps
        self.kill_reward = kill_reward
        self.death_penalty = death_penalty
        self.speed_reward = speed_reward
        self.range_reward = range_reward

        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(OBS_SIZE,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(len(ACTIONS))

        self._client: FuseMLClient | None = None
        self._score: int = 0
        self._lives: int = 0
        self._step_count: int = 0

    # ── connection ─────────────────────────────────────────────────────────────

    def _connect(self) -> None:
        if self._client is None:
            self._client = FuseMLClient(self.socket_path, self.socket_timeout_s)
            if self.headless:
                self._client.mode_headless()
            else:
                self._client.mode_visual(self.visual_pace_ms)

    # ── memory helpers ─────────────────────────────────────────────────────────

    def _read_score_and_lives(self) -> tuple[int, int]:
        score_data = self._client.read_bytes(SCORE_ADDR, SCORE_LEN)
        lives_data = self._client.read_bytes(LIVES_ADDR, 1)
        score = _decode_score(score_data)
        lives = lives_data[0] - 0x30   # ASCII char → integer
        return score, lives

    def _read_game_batch(self) -> bytes:
        return self._client.read_bytes(GAME_BATCH_ADDR, GAME_BATCH_LEN)

    # ── observation construction ───────────────────────────────────────────────

    def _build_obs(self, attr_bytes: bytes, game: bytes) -> np.ndarray:
        obs = np.zeros(OBS_SIZE, dtype=np.float32)

        # [0] Speed
        obs[0] = 1.0 if game[OFF_SPEED] == 0 else 0.0

        # [1] Bikes remaining (0, 1, or 2)
        obs[1] = min(int(game[OFF_BIKES_REM]), 2) / 2.0

        # [2–3] Bike distance / in-range
        bike_frame = int(game[OFF_BIKE_FRAME])
        obs[2] = min(bike_frame, 3) / 3.0
        obs[3] = 1.0 if bike_frame >= 3 else 0.0

        # [4–7] Individual bike positions and active flags
        bike_active = int(game[OFF_BIKE_ACTIVE])
        bike1_on = bool(bike_active & 0x01)
        bike2_on = bool(bike_active & 0x02)
        obs[6] = 1.0 if bike1_on else 0.0
        obs[7] = 1.0 if bike2_on else 0.0
        if bike1_on:
            obs[4] = (int(game[OFF_BIKE1_X]) - PLAYER_X_CENTRE) / PLAYER_X_CENTRE
        if bike2_on:
            obs[5] = (int(game[OFF_BIKE2_X]) - PLAYER_X_CENTRE) / PLAYER_X_CENTRE

        # [8] Bolt in flight
        obs[8] = 1.0 if game[OFF_BOLT_FIRING] else 0.0

        # [9:41] Tree column danger
        # Attribute bytes from step_attrs cover the full 32×24 screen.
        # Playfield is rows 0–(PLAYFIELD_ROWS−1); we look for red or magenta ink.
        screen = np.frombuffer(
            attr_bytes[: PLAYFIELD_ROWS * SCREEN_COLS], dtype=np.uint8
        ).reshape(PLAYFIELD_ROWS, SCREEN_COLS)
        ink = screen & 0x07
        tree_mask = (ink == INK_RED) | (ink == INK_MAGENTA)
        for col in range(SCREEN_COLS):
            rows = np.where(tree_mask[:, col])[0]
            if rows.size:
                obs[9 + col] = float(rows.max()) / (PLAYFIELD_ROWS - 1)

        return obs

    # ── Gymnasium API ──────────────────────────────────────────────────────────

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._connect()
        self._client.reset()

        for _ in range(self.warmup_steps):
            self._client.step_attrs("-", self.frames_per_action)

        self._score, self._lives = self._read_score_and_lives()
        self._step_count = 0

        _, attr_bytes = self._client.step_attrs("-", self.frames_per_action)
        game = self._read_game_batch()
        return self._build_obs(attr_bytes, game), {}

    def step(self, action: int):
        assert self._client is not None, "reset() must be called before step()"

        chord = ACTIONS[int(action)]
        _, attr_bytes = self._client.step_attrs(chord, self.frames_per_action)
        game = self._read_game_batch()

        new_score, new_lives = self._read_score_and_lives()

        score_delta = max(0, new_score - self._score)
        life_lost   = new_lives < self._lives

        reward = (score_delta / 10.0) * self.kill_reward
        if life_lost:
            reward -= self.death_penalty
        if game[OFF_SPEED] == 0:
            reward += self.speed_reward
        if int(game[OFF_BIKE_FRAME]) >= 3 and int(game[OFF_BIKES_REM]) > 0:
            reward += self.range_reward

        self._score = new_score
        self._lives = new_lives
        self._step_count += 1

        terminated = life_lost
        truncated  = (not terminated) and (self.max_steps > 0) and (self._step_count >= self.max_steps)

        info = {
            "score": new_score,
            "lives": new_lives,
            "life_lost": life_lost,
            "step": self._step_count,
            "kills": score_delta // 10,
        }
        return self._build_obs(attr_bytes, game), reward, terminated, truncated, info

    # ── lifecycle ──────────────────────────────────────────────────────────────

    def set_runtime_mode(self, headless: bool) -> None:
        if self._client is not None:
            if headless:
                self._client.mode_headless()
            else:
                self._client.mode_visual(self.visual_pace_ms)

    def quit_emulator(self) -> None:
        if self._client is not None:
            try:
                self._client.quit()
            except Exception:
                pass
            try:
                self._client.close()
            except Exception:
                pass
            self._client = None

    def close(self) -> None:
        self.quit_emulator()
