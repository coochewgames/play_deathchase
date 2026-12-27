#!/usr/bin/env python3
"""Deathchase environment that makes one decision per game tick.

Differences from deathchase_env.py (which is unchanged, and still used by the
older checkpoints):

  Timing       One step is one pass of the game's main loop (6-7 frames at full
               speed), not a fixed 3 frames, so every action is read by the game.
  Observation  Tree positions come from the game's own grid in memory, and the
               agent can see its steering state. See build_obs().
  Reward       +1 per bike shot, -50 for a crash, both times REWARD_SCALE. At -5,
               long training bought more bikes with more crashes.
  Crash        The episode ends on the tick of the crash, not about a second
               later when the life counter drops.
  Start        reset() varies the random seed and, if asked, the sector.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from deathchase_env import _decode_score
from ml_client import FuseMLClient

# Accelerate is always held: braking only postpones a crash.
ACTIONS = ["9+1", "9", "9+0", "9+space+1", "9+space", "9+space+0"]

# ── Memory ─────────────────────────────────────────────────────────────────────
GAME_ADDR   = 0x5DC0                     # game variables, up to the steering code
LEFT_ADDR   = 0x5E36                     # widths the game patches into its own
RIGHT_ADDR  = 0x5E5C                     # steering code; they depend on past steers
GAME_LEN    = RIGHT_ADDR - GAME_ADDR + 1
SECTOR_ADDR = 0x5DD1                     # 1-8
FOREST_ADDR = 0x5B00                     # 256 bytes that new tree rows are cut from
PARITY_ADDR = 0x64F3                     # flips each tick; bit 0 set = new tree row next
LIVES_ADDR  = 0x6987
SCORE_ADDR  = 0x6BCD
GRID_ADDR   = 0x7CA0                     # 24 rows of 32 cells, non-zero = tree
ROWS, COLS  = 24, 32
FRONT_CELL  = 0x7F8E - GRID_ADDR         # first of the 5 cells tested for a crash
TREES_BY_SECTOR = (7, 15, 25, 35, 45, 55, 65, 75)

# ── Observation layout ─────────────────────────────────────────────────────────
NEAR_ROWS  = 4                           # nearest rows are given cell by cell...
NEAR_COLS  = slice(6, 27)                # ...for the columns that steering can reach
N_STATE    = 16
OBS_SIZE   = N_STATE + COLS + NEAR_ROWS * (NEAR_COLS.stop - NEAR_COLS.start)

BIKE_REWARD   = 1.0
CRASH_PENALTY = 50.0
REWARD_SCALE  = 0.1                      # keeps rewards small enough for PPO to learn steadily
BIKE_SCORE    = 1000                     # score units in memory per bike
LOOP_BONUS    = 15000                    # score units for finishing sector 8


def bikes_shot(before: int, after: int) -> int:
    """Bikes behind a score change, leaving out the bonus for finishing sector 8."""
    gained = max(0, after - before)
    return (gained - LOOP_BONUS if gained >= LOOP_BONUS else gained) // BIKE_SCORE


def _signed(b: int) -> int:
    return b - 256 if b > 127 else b


def build_obs(game: bytes, parity: int, grid: np.ndarray) -> np.ndarray:
    """State, then nearest tree per column, then the nearest rows cell by cell."""
    obs = np.zeros(OBS_SIZE, dtype=np.float32)
    g = lambda addr: game[addr - GAME_ADDR]
    active, stage = g(0x5DC8), min(g(0x5DD6), 3)

    obs[0] = parity & 1
    obs[1] = _signed(g(0x5DDF))                          # steering now: -1, 0, 1
    obs[2] = (g(LEFT_ADDR) - 8) / 6.0
    obs[3] = (g(RIGHT_ADDR) - 5) / 8.0
    obs[4] = g(0x5DEC) == 0                              # full speed
    obs[5] = min(g(0x5DD2), 2) / 2.0                     # bikes left
    obs[6] = stage / 3.0                                 # bike distance
    obs[7] = stage == 3                                  # in range
    obs[8] = g(0x5DD7) != 0                              # bolt in flight
    obs[9] = g(SECTOR_ADDR) / 8.0
    for i in (0, 1):
        x = g(0x5DC6 + i)                                # screen column, 16 = centre
        if active >> i & 1 and x <= COLS:
            obs[10 + 3 * i] = 1.0
            obs[11 + 3 * i] = (x - 16) / 16.0
            obs[12 + 3 * i] = np.clip(_signed(g(0x5DC0 + i)), -1, 1)   # its direction

    nearest = np.where(grid.any(0), ROWS - 1 - grid[::-1].argmax(0), -1)
    obs[N_STATE:N_STATE + COLS] = (nearest + 1) / ROWS   # 0 = no tree, 1 = front row
    obs[N_STATE + COLS:] = grid[-NEAR_ROWS:, NEAR_COLS].ravel()
    return obs


def make_forest(sector: int, rng: np.random.Generator) -> bytes:
    """Same rule as the game ($64B7): random trees, none within 3 cells of another."""
    forest = np.zeros(256, dtype=np.uint8)
    forest[rng.integers(0, 256, TREES_BY_SECTOR[sector - 1])] = 0x20
    for i in range(256):
        if forest[i]:
            forest[[(i + k) & 255 for k in (1, 2, 3)]] = 0
    return forest.tobytes()


class DeathchaseTickEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, socket_path: str, max_ticks: int = 0, start_sectors: tuple = (1,),
                 headless: bool = True, visual_pace_ms: int = 0, socket_timeout_s: float = 30.0):
        super().__init__()
        self.socket_path, self.socket_timeout_s = socket_path, socket_timeout_s
        self.max_ticks, self.start_sectors = max_ticks, start_sectors
        self.headless, self.visual_pace_ms = headless, visual_pace_ms
        self.observation_space = spaces.Box(-1.0, 1.0, (OBS_SIZE,), np.float32)
        self.action_space = spaces.Discrete(len(ACTIONS))
        self._client: FuseMLClient | None = None

    # ── emulator ───────────────────────────────────────────────────────────────

    def _connect(self) -> None:
        if self._client is None:
            self._client = FuseMLClient(self.socket_path, self.socket_timeout_s)
            if self.headless:
                self._client.mode_headless()
            else:
                self._client.mode_visual(self.visual_pace_ms)

    def _run_tick(self, chord: str) -> int:
        """Hold chord until the game has finished one more tick. Returns frames used."""
        c, before, frames = self._client, self._parity, 4
        frame, _ = c.step_attrs(chord, frames)           # a tick is never this short
        while True:
            now = c.read_bytes(PARITY_ADDR, 1)[0]
            if now != before:
                c.step_attrs(chord, 1)                   # let it finish moving the trees
                self._parity = now
                return frames + 1
            if frames > 5000:                            # level changes take 400+
                raise RuntimeError("Deathchase stopped running its main loop")
            c.step_attrs(chord, 1)
            frames += 1

    def _observe(self) -> np.ndarray:
        c = self._client
        self._game = c.read_bytes(GAME_ADDR, GAME_LEN)
        grid = np.frombuffer(c.read_bytes(GRID_ADDR, ROWS * COLS), np.uint8) != 0
        front = FRONT_CELL + _signed(self._game[0x5DDF - GAME_ADDR])
        self._crashed = bool(grid[front:front + 5].any())
        return build_obs(self._game, self._parity, grid.reshape(ROWS, COLS))

    def _read_score_and_lives(self) -> tuple[int, int]:
        c = self._client
        return _decode_score(c.read_bytes(SCORE_ADDR, 6)), c.read_bytes(LIVES_ADDR, 1)[0] - 0x30

    # ── Gymnasium API ──────────────────────────────────────────────────────────

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._connect()
        c, rng = self._client, self.np_random
        c.reset()
        c.step_attrs("-", 18)
        c.write_bytes(0x5CB0, bytes([int(rng.integers(256)), int(rng.integers(8))]))
        c.write_bytes(0x5DCF, rng.integers(0, 256, 2, dtype=np.uint8).tobytes())
        sector = int(rng.choice(self.start_sectors))
        if sector != 1:
            c.write_bytes(SECTOR_ADDR, bytes([sector]))
            c.write_bytes(FOREST_ADDR, make_forest(sector, rng))
        self._parity = c.read_bytes(PARITY_ADDR, 1)[0]
        self._run_tick("9")
        self._ticks = self._frames = self._bikes = 0
        self._start_sector = sector
        obs = self._observe()
        self._score, self._lives = self._read_score_and_lives()
        return obs, {}

    def step(self, action: int):
        self._frames += self._run_tick(ACTIONS[int(action)])
        self._ticks += 1
        obs = self._observe()
        score, lives = self._read_score_and_lives()
        bikes = bikes_shot(self._score, score)
        died = self._crashed or lives < self._lives
        self._score, self._lives = score, lives
        self._bikes += bikes

        reward = REWARD_SCALE * (BIKE_REWARD * bikes - (CRASH_PENALTY if died else 0.0))
        truncated = not died and 0 < self.max_ticks <= self._ticks
        info = {"score": score, "lives": lives, "bikes": self._bikes, "frames": self._frames,
                "sector": self._game[SECTOR_ADDR - GAME_ADDR], "start_sector": self._start_sector}
        return obs, reward, died, truncated, info

    def quit_emulator(self) -> None:
        if self._client is not None:
            for stop in (self._client.quit, self._client.close):
                try:
                    stop()
                except Exception:
                    pass
            self._client = None

    close = quit_emulator
