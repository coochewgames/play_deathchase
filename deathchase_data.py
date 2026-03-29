#!/usr/bin/env python3
"""Deathchase ZX Spectrum memory map constants.

Source: Ritchie Swann's annotated disassembly
https://ritchie333.github.io/deathchase/
"""

# ── Score and lives ────────────────────────────────────────────────────────────

# Score: 6 ASCII digit bytes decoded as int.
# The game displays the score with a trailing zero not stored in memory —
# memory value 38 appears on screen as "380".  Multiply by 10 for display score.
# Each bike kill increments the memory value by ~10 (= 100 displayed points).
SCORE_ADDR = 0x6BCD
SCORE_LEN  = 6

# Lives: single ASCII char — '3' (0x33) = 3 lives, '0' (0x30) = game over
LIVES_ADDR = 0x6987

# ── Game state batch read ──────────────────────────────────────────────────────
# One read of GAME_BATCH_LEN bytes from GAME_BATCH_ADDR covers all
# frequently-polled game variables.  Offsets below are relative to GAME_BATCH_ADDR.

GAME_BATCH_ADDR = 0x5DC0
GAME_BATCH_LEN  = 0x5DEC - 0x5DC0 + 1   # 45 bytes ($5DC0–$5DEC inclusive)

OFF_BIKE1_DIR   = 0x5DC0 - GAME_BATCH_ADDR   # 0  — 0xFF=left, 0x00=centre, 0x01=right
OFF_BIKE2_DIR   = 0x5DC1 - GAME_BATCH_ADDR   # 1
OFF_BIKE1_X     = 0x5DC6 - GAME_BATCH_ADDR   # 6  — horizontal pixel position (0–255)
OFF_BIKE2_X     = 0x5DC7 - GAME_BATCH_ADDR   # 7
OFF_BIKE_ACTIVE = 0x5DC8 - GAME_BATCH_ADDR   # 8  — bit 0 = bike 1, bit 1 = bike 2
OFF_BIKES_REM   = 0x5DD2 - GAME_BATCH_ADDR   # 18 — bikes remaining on this level
OFF_DAY_NIGHT   = 0x5DD3 - GAME_BATCH_ADDR   # 19 — 0x55/0xAA alternates per level
OFF_BIKE_FRAME  = 0x5DD6 - GAME_BATCH_ADDR   # 22 — 0=far, 1=medium, 2=near, 3=in range
OFF_BOLT_FIRING = 0x5DD7 - GAME_BATCH_ADDR   # 23 — 1 = photon bolt in flight
OFF_BOLT_HIT    = 0x5DDE - GAME_BATCH_ADDR   # 30 — bit 0 set when bolt hits enemy
OFF_HANDLEBAR   = 0x5DDF - GAME_BATCH_ADDR   # 31 — signed byte: -1=left, 0=centre, 1=right
OFF_SPEED       = 0x5DEC - GAME_BATCH_ADDR   # 44 — 0 = full speed; non-zero = slower

# ── Screen geometry ────────────────────────────────────────────────────────────
SCREEN_COLS    = 32
SCREEN_ROWS    = 24
PLAYFIELD_ROWS = 20   # rows 0–19: 3D game view; rows 20–23: status bar

# ── ZX Spectrum ink colour indices (bits 2–0 of attribute byte) ────────────────
INK_RED     = 2   # tree trunks
INK_MAGENTA = 3   # enemy bikes (magenta variant) / some tree trunks
INK_YELLOW  = 6   # enemy bikes (yellow variant)

# ── Player reference ───────────────────────────────────────────────────────────
# The player's bike is always rendered at the bottom-centre of the playfield.
# Bike X positions from memory are pixel values on a 0–255 scale; player centre ≈ 128.
PLAYER_X_CENTRE = 128
