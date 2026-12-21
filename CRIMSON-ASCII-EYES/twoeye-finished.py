#!/usr/bin/env python3
"""
CRIMSON ASCII EYES — V18 ANATOMICAL DETAIL / SPHERICAL CORNEA / CRESCENT GRIN

Paired spherical eyes with detailed iris/cornea shading, precise binocular
mouse tracking, a built-in animated horror grin, and a refined reptile-eye mode.

Dependencies: numpy, pygame
Run: python3 eye-color-v17-devil-grin-reptile.py

Controls:
  Move mouse: each eye tracks the pointer with independent 3D convergence
  Right click: toggle both eyes between human / crocodile mode
  G: show / hide the animated creepy grin
  ESC: quit
"""

from __future__ import annotations

import math
import numpy as np
import pygame


# ============================================================
# CONFIGURATION — keep the original ASCII layout
# ============================================================

WIDTH = 1280
HEIGHT = 720
# 3 gives sharper eyes while keeping the output ASCII grid unchanged.
# Set this to 4 on a slower computer for a lighter render.
RENDER_SCALE = 3
RW = WIDTH // RENDER_SCALE
RH = HEIGHT // RENDER_SCALE

CELL_W = 8
CELL_H = 12
COLS = WIDTH // CELL_W
ROWS = HEIGHT // CELL_H
BLOCK_W = RW / COLS  # fractional source pixels per ASCII character cell
BLOCK_H = RH // ROWS  # exact vertical grouping for this 16:9 layout
ASCII_WIDTH = COLS * CELL_W
ASCII_HEIGHT = ROWS * CELL_H
FPS = 24

CHARS = (
    " .'`^,:;Il!i><~+_-?][}{1)(|\\/*tfjrxnuvcz"
    "XYUJCLQ0OZmwqpdbkhao*#MW&8%B@$"
)

# Original red/white ASCII palette retained.
PALETTE = np.array(
    [
        (92, 0, 7),
        (148, 0, 10),
        (205, 8, 18),
        (255, 52, 62),
        (105, 94, 93),
        (154, 145, 142),
        (216, 207, 201),
        (255, 248, 240),
    ],
    dtype=np.uint8,
)


# ============================================================
# EYE GEOMETRY
# ============================================================

EYE_CX = RW * 0.50
EYE_CY = RH * 0.50
EYE_RX = RW * 0.45
EYE_RY = RH * 0.38

PX = (np.arange(RW, dtype=np.float32)[None, :] - EYE_CX) / EYE_RX
PY = (np.arange(RH, dtype=np.float32)[:, None] - EYE_CY) / EYE_RY
PX, PY = np.broadcast_arrays(PX, PY)
XEDGE = np.sqrt(np.clip(1.0 - PX * PX, 0.0, 1.0))

# The globe is circular in 3D projection. The eyelids crop it into an almond.
BALL_RADIUS = EYE_RX * 1.045
IRIS_ANGLE = 0.425                   # angular radius; projects to about 59 px
HUMAN_PUPIL_RATIO = 0.365

# Spherical texture domain. It covers the full visible surface even when the
# globe turns sideways (local longitude can exceed +/- 90 degrees).
VEIN_U_MIN = -1.78
VEIN_U_MAX = 1.78
VEIN_V_MIN = -0.70
VEIN_V_MAX = 0.70
VEIN_LONGITUDE_SCALE = 1.35
VEIN_LATITUDE_SCALE = 1.10

# Screen-space unit normals of the visible sphere.
SCREEN_NX = (np.arange(RW, dtype=np.float32)[None, :] - EYE_CX) / BALL_RADIUS
SCREEN_NY = (EYE_CY - np.arange(RH, dtype=np.float32)[:, None]) / BALL_RADIUS
SCREEN_NX, SCREEN_NY = np.broadcast_arrays(SCREEN_NX, SCREEN_NY)
SCREEN_R2 = SCREEN_NX * SCREEN_NX + SCREEN_NY * SCREEN_NY
BALL_MASK = SCREEN_R2 <= 1.0
SCREEN_NZ = np.sqrt(np.clip(1.0 - SCREEN_R2, 0.0, 1.0))


# ============================================================
# STATIC SURFACE TEXTURE
# ============================================================

rng = np.random.default_rng(23)
noise = rng.random((RH, RW), dtype=np.float32)
grain = rng.random((RH, RW), dtype=np.float32)

bg_speckle = (
    (noise > 0.972).astype(np.float32)
    * rng.uniform(0.08, 0.25, (RH, RW)).astype(np.float32)
)
BG_BASE = 0.010 + 0.012 * grain + bg_speckle * 0.22
BG_RED = BG_BASE * 1.8
BG_GREEN = BG_BASE * 0.12
BG_BLUE = BG_BASE * 0.16

sclera_noise = rng.random((RH, RW), dtype=np.float32)
uv_u = np.linspace(VEIN_U_MIN, VEIN_U_MAX, RW, dtype=np.float32)[None, :]
uv_v = np.linspace(VEIN_V_MIN, VEIN_V_MAX, RH, dtype=np.float32)[:, None]
scan = np.sin(np.arange(RH, dtype=np.float32)[:, None] * 1.15) * 0.5 + 0.5
sclera_base = np.clip(
    0.795 + 0.035 * (1.0 - np.abs(uv_u) / VEIN_U_MAX)
    - 0.040 * np.abs(uv_v) / VEIN_V_MAX,
    0.0,
    1.0,
)
SCLERA_TEXTURE = np.clip(
    sclera_base + (sclera_noise - 0.5) * 0.050 + (scan - 0.5) * 0.016,
    0.0,
    1.0,
).astype(np.float32)

FRAME_BUFFER = np.empty((RH, RW, 3), dtype=np.float32)

# A seamless polar material for the iris. Unlike repeated sine spokes alone,
# these deterministic, smoothed noise maps break up the regular pattern into
# fine stromal fibres, crypts and small radial variations.
IRIS_POLAR_H = 512
IRIS_POLAR_W = 144
_iris_rng = np.random.default_rng(1807)
_iris_raw = _iris_rng.random((IRIS_POLAR_H, IRIS_POLAR_W), dtype=np.float32)
_iris_coarse = _iris_raw.copy()
for _ in range(3):
    _iris_coarse = (
        _iris_coarse * 0.42
        + np.roll(_iris_coarse, 1, axis=0) * 0.13
        + np.roll(_iris_coarse, -1, axis=0) * 0.13
        + np.roll(_iris_coarse, 1, axis=1) * 0.13
        + np.roll(_iris_coarse, -1, axis=1) * 0.13
        + np.roll(np.roll(_iris_coarse, 1, axis=0), 1, axis=1) * 0.03
        + np.roll(np.roll(_iris_coarse, -1, axis=0), -1, axis=1) * 0.03
    )
IRIS_POLAR_COARSE = np.clip(_iris_coarse, 0.0, 1.0).astype(np.float32)
IRIS_POLAR_FINE = _iris_raw.astype(np.float32)

# Fine, low-contrast tissue variation in the white of the eye. This is fixed
# in material space so it follows the globe when the eye rotates.
_sclera_marble_rng = np.random.default_rng(1811)
SCLERA_MARBLE = _sclera_marble_rng.random((RH, RW), dtype=np.float32)
SCLERA_MARBLE = (
    SCLERA_MARBLE * 0.52
    + np.roll(SCLERA_MARBLE, 1, axis=0) * 0.12
    + np.roll(SCLERA_MARBLE, -1, axis=0) * 0.12
    + np.roll(SCLERA_MARBLE, 1, axis=1) * 0.12
    + np.roll(SCLERA_MARBLE, -1, axis=1) * 0.12
).astype(np.float32)

# Ominous near-black crimson ambience: very fine grain and a restrained
# red halo around the eye, with no extra animated background effects.
BG_GRAIN = rng.random((RH, RW), dtype=np.float32)
BG_SPECKLE = (
    (rng.random((RH, RW), dtype=np.float32) > 0.978).astype(np.float32)
    * rng.uniform(0.04, 0.18, (RH, RW)).astype(np.float32)
)
BG_BASE = 0.004 + 0.006 * BG_GRAIN + BG_SPECKLE * 0.10
BG_RED = BG_BASE * 1.55
BG_GREEN = BG_BASE * 0.10
BG_BLUE = BG_BASE * 0.13


# ============================================================
# MODERATE, BRANCHED SCLERA VESSELS
# ============================================================

def build_vein_mask() -> np.ndarray:
    """Rasterize the reference file's red vessel paths as a sclera texture.

    The Bézier paths and their asymmetry are taken from the newly supplied
    reference file. Their normalized x/y coordinates are stored as a surface
    texture and later sampled using the rotated sphere's longitude/latitude.
    """
    field = np.zeros((RH, RW), dtype=np.float32)

    # Keep the reference curves in their original normalized coordinates,
    # but extend the UV field far enough to cover the globe's turned side.
    x_min, x_max = VEIN_U_MIN, VEIN_U_MAX
    y_min, y_max = VEIN_V_MIN, VEIN_V_MAX
    px_grid, py_grid = np.meshgrid(
        np.linspace(x_min, x_max, RW, dtype=np.float32),
        np.linspace(y_min, y_max, RH, dtype=np.float32),
    )

    # These are the user's reference curves, not a newly invented pattern.
    # Main vessels are slightly stronger; smaller paths act as natural branches.
    curves = [
        # Left sclera
        ((-1.10, -0.10), (-0.76, -0.15), (-0.43, -0.27), 0.016, 0.88),
        ((-1.10,  0.03), (-0.76,  0.02), (-0.42,  0.13), 0.0155, 0.90),
        ((-1.10,  0.20), (-0.75,  0.24), (-0.48,  0.31), 0.015, 0.84),
        ((-0.89, -0.13), (-0.66, -0.25), (-0.57, -0.39), 0.0105, 0.72),
        ((-0.82, -0.20), (-0.57, -0.17), (-0.46, -0.11), 0.0095, 0.68),
        ((-0.90,  0.08), (-0.67,  0.12), (-0.57,  0.25), 0.0105, 0.72),
        ((-0.82,  0.19), (-0.60,  0.14), (-0.47,  0.08), 0.015, 0.66),
        ((-0.98, -0.27), (-0.73, -0.32), (-0.62, -0.42), 0.0072, 0.56),
        ((-0.98,  0.27), (-0.73,  0.32), (-0.62,  0.42), 0.0072, 0.56),
        # Right sclera
        (( 1.10, -0.15), ( 0.80, -0.10), ( 0.45, -0.30), 0.016, 0.88),
        (( 1.10,  0.05), ( 0.78,  0.08), ( 0.40,  0.15), 0.0155, 0.90),
        (( 1.10,  0.25), ( 0.75,  0.30), ( 0.50,  0.35), 0.0145, 0.82),
        (( 0.85, -0.20), ( 0.65, -0.28), ( 0.55, -0.40), 0.0105, 0.70),
        (( 0.80,  0.18), ( 0.60,  0.22), ( 0.48,  0.12), 0.0095, 0.67),
        (( 0.95, -0.35), ( 0.70, -0.40), ( 0.55, -0.30), 0.0072, 0.55),
        (( 0.90,  0.40), ( 0.68,  0.45), ( 0.52,  0.38), 0.0072, 0.55),
    ]

    # Extend the outer roots of the reference's six main vessels. The
    # extension is a quadratic continuation whose tangent matches the
    # original Bézier at the join, so it has no visible break while the eye
    # rotates and the far-side sclera comes into view.
    continued_curves = []
    for p0, p1, p2, base_width, base_strength in curves:
        continued_curves.append((p0, p1, p2, base_width, base_strength))
        if abs(p0[0]) >= 1.05:
            ext_x = math.copysign(1.72, p0[0])
            ext_start = (ext_x, 3.0 * p0[1] - 2.0 * p1[1])
            ext_control = (2.0 * p0[0] - p1[0], 2.0 * p0[1] - p1[1])
            continued_curves.append((
                ext_start, ext_control, p0,
                base_width * 0.78, base_strength * 0.82,
            ))
    curves = continued_curves

    t_values = np.linspace(0.0, 1.0, 42, dtype=np.float32)
    segment_count = len(t_values) - 1

    for p0, p1, p2, base_width, base_strength in curves:
        points = []
        for tv in t_values:
            omt = 1.0 - float(tv)
            bx = omt * omt * p0[0] + 2.0 * omt * tv * p1[0] + tv * tv * p2[0]
            by = omt * omt * p0[1] + 2.0 * omt * tv * p1[1] + tv * tv * p2[1]
            points.append((bx, by))

        for index in range(segment_count):
            x1, y1 = points[index]
            x2, y2 = points[index + 1]
            vx, vy = x2 - x1, y2 - y1
            denom = max(vx * vx + vy * vy, 1e-9)
            dx = px_grid - x1
            dy = py_grid - y1
            proj = np.clip((dx * vx + dy * vy) / denom, 0.0, 1.0)
            nearest_x = x1 + proj * vx
            nearest_y = y1 + proj * vy
            distance = np.sqrt((px_grid - nearest_x) ** 2 + (py_grid - nearest_y) ** 2)

            along = (index + proj) / segment_count
            # A vessel begins a little fuller at its root and delicately tapers.
            width = base_width * 0.72 * (1.0 - 0.30 * along)
            strength = base_strength * (1.0 - 0.22 * along)
            core = strength * np.exp(-((distance / np.maximum(width, 1e-5)) ** 2))
            halo = strength * 0.085 * np.exp(-((distance / (width * 2.0)) ** 2))
            np.maximum(field, core + halo, out=field)

    return np.clip(field, 0.0, 1.0).astype(np.float32)


VEIN_FIELD = build_vein_mask()


def sample_texture(texture: np.ndarray, sample_x: np.ndarray, sample_y: np.ndarray,
                   outside: float = 0.0) -> np.ndarray:
    """Bilinearly sample a local eye texture at projected surface coordinates."""
    valid = (
        (sample_x >= 0.0) & (sample_x < RW - 1.0)
        & (sample_y >= 0.0) & (sample_y < RH - 1.0)
    )
    sx = np.clip(sample_x, 0.0, RW - 1.001)
    sy = np.clip(sample_y, 0.0, RH - 1.001)

    x0 = sx.astype(np.int32)
    y0 = sy.astype(np.int32)
    x1 = x0 + 1
    y1 = y0 + 1
    fx = sx - x0
    fy = sy - y0

    top = texture[y0, x0] * (1.0 - fx) + texture[y0, x1] * fx
    bottom = texture[y1, x0] * (1.0 - fx) + texture[y1, x1] * fx
    sampled = top * (1.0 - fy) + bottom * fy
    if outside != 0.0:
        sampled = np.where(valid, sampled, outside)
    else:
        sampled = np.where(valid, sampled, 0.0)
    return sampled.astype(np.float32, copy=False)



def sample_polar_texture(texture: np.ndarray, angle: np.ndarray, radius: np.ndarray) -> np.ndarray:
    """Bilinearly sample a seamless (angle, radius) iris material map."""
    h, w = texture.shape
    angle_pos = np.mod((angle + math.pi) * (h / (2.0 * math.pi)), h)
    radius_pos = np.clip(radius, 0.0, 1.0) * (w - 1)
    a0 = np.floor(angle_pos).astype(np.int32)
    r0 = np.floor(radius_pos).astype(np.int32)
    a1 = (a0 + 1) % h
    r1 = np.minimum(r0 + 1, w - 1)
    fa = angle_pos - a0
    fr = radius_pos - r0
    top = texture[a0, r0] * (1.0 - fr) + texture[a0, r1] * fr
    bottom = texture[a1, r0] * (1.0 - fr) + texture[a1, r1] * fr
    return (top * (1.0 - fa) + bottom * fa).astype(np.float32, copy=False)


def smoothstep(a: float, b: float, x: float) -> float:
    if b <= a:
        return 1.0 if x >= b else 0.0
    value = np.clip((x - a) / (b - a), 0.0, 1.0)
    return float(value * value * (3.0 - 2.0 * value))


# ============================================================
# EYE CONTROLLER
# ============================================================

class Eye:
    def __init__(self) -> None:
        self.time = 0.0
        self.eye_yaws = np.zeros(2, dtype=np.float32)
        self.eye_pitches = np.zeros(2, dtype=np.float32)
        self.mouse_x = WIDTH * 0.5
        self.mouse_y = HEIGHT * 0.5
        self.blink = 1.0
        self.show_grin = True

        # Start in normal human-eye mode. Right-click enters crocodile mode.
        self.crocodile_mode = False

        self.rng = np.random.default_rng(42)
        self.next_blink = float(self.rng.uniform(2.6, 4.0))
        self.blinking = False
        self.blink_elapsed = 0.0
        # A quick, natural blink. The aperture never reaches zero, so the
        # whole eye does not vanish into the dark background for a frame.
        self.blink_duration = 0.155
        self.blink_min_aperture = 0.17

        # Rare, brief digital disturbances.  They are deliberately subtle:
        # the eye remains the focus and there is no Matrix-style background.
        self.next_glitch = float(self.rng.uniform(5.0, 8.5))
        self.glitch_timer = 0.0
        self.glitch_strength = 0.0

        # A tiny involuntary gaze twitch adds an unsettling, living quality.
        self.next_twitch = float(self.rng.uniform(4.0, 7.0))
        self.twitch_timer = 0.0
        self.twitch_strength = 0.0
        self.twitch_sign = 1.0

        # Brief, irregular exposure flickers add a haunted-film quality.
        self.next_flicker = float(self.rng.uniform(8.0, 13.0))
        self.flicker_strength = 0.0

    def update(self, dt: float, mouse: tuple[float, float]) -> None:
        self.time += dt

        # Rare one-beat twitch: a quick, tiny saccade followed by a smooth settle.
        if self.twitch_timer > 0.0:
            self.twitch_timer = max(0.0, self.twitch_timer - dt)
        elif self.time >= self.next_twitch:
            self.twitch_timer = float(self.rng.uniform(0.075, 0.13))
            self.twitch_strength = float(self.rng.uniform(0.010, 0.022))
            self.twitch_sign = -1.0 if self.rng.random() < 0.5 else 1.0
            self.next_twitch = self.time + float(self.rng.uniform(5.0, 9.0))

        twitch_envelope = 0.0
        if self.twitch_timer > 0.0:
            progress = 1.0 - self.twitch_timer / 0.13
            twitch_envelope = math.sin(math.pi * np.clip(progress, 0.0, 1.0))

        # Brief, infrequent signal tear; never a constant screen effect.
        if self.glitch_timer > 0.0:
            self.glitch_timer = max(0.0, self.glitch_timer - dt)
        elif self.time >= self.next_glitch:
            self.glitch_timer = float(self.rng.uniform(0.045, 0.085))
            self.glitch_strength = float(self.rng.uniform(0.35, 0.72))
            self.next_glitch = self.time + float(self.rng.uniform(6.0, 10.0))

        self.flicker_strength *= math.exp(-dt * 22.0)
        if self.time >= self.next_flicker:
            self.flicker_strength = float(self.rng.uniform(0.10, 0.19))
            self.next_flicker = self.time + float(self.rng.uniform(9.0, 16.0))

        # Binocular tracking: each eye aims from its own physical position
        # toward the mouse point. This creates natural convergence instead of
        # rotating both irises by the exact same angle (parallel-eye drift).
        self.mouse_x = float(np.clip(mouse[0], 0.0, WIDTH))
        self.mouse_y = float(np.clip(mouse[1], 0.0, HEIGHT))
        eye_centres_x = (WIDTH * 0.22, WIDTH * 0.78)
        face_eye_y = HEIGHT * 0.50
        focal_length_x = 900.0
        focal_length_y = 950.0
        follow = 1.0 - math.exp(-14.5 * dt)

        for index, eye_cx in enumerate(eye_centres_x):
            dx = self.mouse_x - eye_cx
            dy = self.mouse_y - face_eye_y
            target_yaw = float(np.clip(math.atan2(dx, focal_length_x), -0.58, 0.58))
            target_pitch = float(np.clip(-math.atan2(dy, focal_length_y), -0.29, 0.29))

            if twitch_envelope > 0.0:
                target_yaw += self.twitch_sign * self.twitch_strength * twitch_envelope
                target_pitch -= self.twitch_sign * self.twitch_strength * 0.18 * twitch_envelope

            self.eye_yaws[index] += (target_yaw - self.eye_yaws[index]) * follow
            self.eye_pitches[index] += (target_pitch - self.eye_pitches[index]) * follow

        # Faster, cleaner blink with a small remaining opening. This reads as
        # a quick eyelid movement instead of a full-screen blackout.
        if not self.blinking and self.time >= self.next_blink:
            self.blinking = True
            self.blink_elapsed = 0.0

        if self.blinking:
            self.blink_elapsed += dt
            close_duration = self.blink_duration * 0.40
            minimum = self.blink_min_aperture
            if self.blink_elapsed < close_duration:
                amount = smoothstep(0.0, close_duration, self.blink_elapsed)
                self.blink = 1.0 - (1.0 - minimum) * amount
            else:
                reopen_duration = self.blink_duration - close_duration
                amount = smoothstep(
                    close_duration,
                    self.blink_duration,
                    self.blink_elapsed,
                )
                self.blink = minimum + (1.0 - minimum) * amount

            if self.blink_elapsed >= self.blink_duration:
                self.blink = 1.0
                self.blinking = False
                self.next_blink = self.time + float(self.rng.uniform(2.6, 4.0))
        else:
            self.blink = 1.0


# ============================================================
# MAIN IMAGE RENDERER — ROTATING SPHERICAL EYEBALL
# ============================================================

def render_single_eye(
    eye: Eye, center_x: float, center_y: float, eye_scale: float, yaw_offset: float = 0.0
) -> tuple[np.ndarray, tuple[int, int]]:
    t = eye.time

    # Each eye is rendered in its own compact crop.  This preserves the
    # original single-eye renderer's geometry while fitting two matched eyes
    # into the same 16:9 ASCII canvas without shrinking them excessively.
    EYE_CX = float(center_x)
    EYE_CY = float(center_y)
    EYE_RX = (RW * 0.45) * eye_scale
    EYE_RY = (RH * 0.38) * eye_scale
    BALL_RADIUS = EYE_RX * 1.045

    pad_x = max(8, int(round(EYE_RX * (0.16 if eye.crocodile_mode else 0.14))))
    pad_y = max(7, int(round(EYE_RY * (0.58 if eye.crocodile_mode else 0.36))))
    x0 = max(0, int(math.floor(EYE_CX - EYE_RX - pad_x)))
    x1 = min(RW, int(math.ceil(EYE_CX + EYE_RX + pad_x)))
    y0 = max(0, int(math.floor(EYE_CY - EYE_RY - pad_y)))
    y1 = min(RH, int(math.ceil(EYE_CY + EYE_RY + pad_y)))

    xx, yy = np.meshgrid(
        np.arange(x0, x1, dtype=np.float32),
        np.arange(y0, y1, dtype=np.float32),
    )
    PX = (xx - EYE_CX) / EYE_RX
    PY = (yy - EYE_CY) / EYE_RY
    XEDGE = np.sqrt(np.clip(1.0 - PX * PX, 0.0, 1.0))

    SCREEN_NX = (xx - EYE_CX) / BALL_RADIUS
    SCREEN_NY = (EYE_CY - yy) / BALL_RADIUS
    SCREEN_R2 = SCREEN_NX * SCREEN_NX + SCREEN_NY * SCREEN_NY
    BALL_MASK = SCREEN_R2 <= 1.0
    SCREEN_NZ = np.sqrt(np.clip(1.0 - SCREEN_R2, 0.0, 1.0))

    image = np.empty((y1 - y0, x1 - x0, 3), dtype=np.float32)

    # Dark crimson atmosphere: a faint red halo and low-level film grain.
    radial = np.sqrt(PX * PX + (PY * 0.82) ** 2)
    eye_halo = np.exp(-((radial - 0.91) / 0.20) ** 2)
    slow_pulse = 0.94 + 0.06 * (0.5 + 0.5 * math.sin(t * 0.72))
    image[..., 0] = BG_RED[y0:y1, x0:x1] + eye_halo * (0.012 * slow_pulse)
    image[..., 1] = BG_GREEN[y0:y1, x0:x1] + eye_halo * 0.0008
    image[..., 2] = BG_BLUE[y0:y1, x0:x1] + eye_halo * 0.0012

    # Human almond opening versus a reptilian eye.  Reptile mode is kept
    # intentionally open enough to preserve the globe's volume: the heavy
    # brow, slit pupil and amber iris identify it, not an almost-closed slit.
    if eye.crocodile_mode:
        # The reptile eye is a long, angular almond with a raised outer corner.
        # The mirrored term makes both eyes slope naturally toward the bridge.
        inner_sign = 1.0 if yaw_offset > 0.0 else -1.0
        lid_shape = np.power(XEDGE, 0.72) * eye.blink
        outer_lift = -inner_sign * PX
        upper_aperture = lid_shape * (0.565 + 0.040 * outer_lift)
        upper_aperture += lid_shape * 0.052 * np.exp(-((PX + inner_sign * 0.24) / 0.30) ** 2)
        lower_aperture = lid_shape * (0.455 - 0.018 * outer_lift)
        lower_aperture += lid_shape * 0.018 * np.exp(-((PX - inner_sign * 0.34) / 0.42) ** 2)
    else:
        lid_shape = np.power(XEDGE, 0.96) * eye.blink
        upper_aperture = lid_shape * (0.91 - 0.035 * PX)
        lower_aperture = lid_shape * (0.83 + 0.020 * PX)

    inside = (
        (np.abs(PX) < 1.0)
        & (PY > -upper_aperture)
        & (PY < lower_aperture)
    )
    upper_edge_dist = PY + upper_aperture
    lower_edge_dist = lower_aperture - PY
    edge_dist = np.minimum(upper_edge_dist, lower_edge_dist)

    # ----------------------------------------------------------
    # 3D ROTATION: rotate the sphere's surface coordinates, not
    # independent 2D circles. Iris, pupil, texture and vessels all
    # use the same inverse rotation and therefore stay attached.
    # ----------------------------------------------------------
    eye_index = 0 if center_x < RW * 0.5 else 1
    # The two eyes receive different angles toward the same cursor position.
    # Tiny physiological micro-movements prevent a mechanically rigid stare.
    yaw = float(eye.eye_yaws[eye_index]) + yaw_offset
    yaw += 0.0012 * math.sin(t * 1.7 + eye_index * 0.23)
    pitch = float(eye.eye_pitches[eye_index]) + 0.0010 * math.sin(t * 1.35 + 0.7 + eye_index * 0.18)
    cy = math.cos(yaw)
    sy = math.sin(yaw)
    cp = math.cos(pitch)
    sp = math.sin(pitch)

    # Inverse rotation: R = Ry(yaw) @ Rx(-pitch), local = R^T * screenNormal.
    temp_x = cy * SCREEN_NX - sy * SCREEN_NZ
    temp_y = SCREEN_NY
    temp_z = sy * SCREEN_NX + cy * SCREEN_NZ

    local_x = temp_x
    local_y = cp * temp_y - sp * temp_z
    local_z = sp * temp_y + cp * temp_z

    # Stronger spherical lighting: soft ambient fill, directional key light,
    # natural edge falloff and a restrained wet-surface specular response.
    light_x, light_y, light_z = -0.50, 0.56, 0.66
    light_len = math.sqrt(light_x * light_x + light_y * light_y + light_z * light_z)
    light_x /= light_len
    light_y /= light_len
    light_z /= light_len

    ndotl = SCREEN_NX * light_x + SCREEN_NY * light_y + SCREEN_NZ * light_z
    diffuse = np.clip(ndotl, 0.0, 1.0)
    wrapped_diffuse = np.clip((ndotl + 0.20) / 1.20, 0.0, 1.0)
    # A second, very soft fill light prevents the shadow side from going flat.
    fill_x, fill_y, fill_z = 0.58, -0.20, 0.79
    fill_len = math.sqrt(fill_x * fill_x + fill_y * fill_y + fill_z * fill_z)
    fill_x, fill_y, fill_z = fill_x / fill_len, fill_y / fill_len, fill_z / fill_len
    fill_dot = np.clip(
        SCREEN_NX * fill_x + SCREEN_NY * fill_y + SCREEN_NZ * fill_z,
        0.0,
        1.0,
    )
    light_factor = 0.105 + 1.04 * (wrapped_diffuse ** 1.62) + 0.115 * fill_dot

    # Stronger spherical roll-off: the silhouette and lower globe fall into
    # shadow, making the eyeball read as a rounded object inside the lids.
    ambient_occlusion = 0.20 + 0.80 * np.power(SCREEN_NZ, 0.72)
    edge_falloff = 0.72 + 0.28 * SCREEN_NZ
    subsurface = np.power(1.0 - SCREEN_NZ, 2.15)
    sphere_rim_shadow = 0.16 * np.exp(-((SCREEN_NZ - 0.045) / 0.105) ** 2)

    # Blinn-Phong sheen on the moist sclera.  This broad, faint highlight
    # makes the globe read as a rounded wet surface instead of a flat disk.
    half_x, half_y, half_z = light_x, light_y, light_z + 1.0
    half_len = math.sqrt(half_x * half_x + half_y * half_y + half_z * half_z)
    half_x, half_y, half_z = half_x / half_len, half_y / half_len, half_z / half_len
    spec_dot = np.clip(
        SCREEN_NX * half_x + SCREEN_NY * half_y + SCREEN_NZ * half_z,
        0.0,
        1.0,
    )
    sclera_specular = (
        np.power(spec_dot, 58.0) * 0.48
        + np.power(spec_dot, 13.0) * 0.052
    )

    # A narrow crimson rim light catches the curved silhouette and separates
    # the globe from the dark socket, making the spherical volume easier to read.
    sphere_fresnel = np.power(1.0 - SCREEN_NZ, 2.65)
    rim_light = sphere_fresnel * (0.035 + 0.055 * np.clip(ndotl + 0.25, 0.0, 1.0))

    # Spherical UVs are used for sclera and veins alike. This prevents the
    # texture from stretching or disappearing on the far side during a turn.
    longitude = np.arctan2(local_x, local_z)
    latitude = np.arctan2(
        local_y,
        np.sqrt(local_x * local_x + local_z * local_z) + 1e-6,
    )
    vein_u = longitude / VEIN_LONGITUDE_SCALE
    vein_v = -latitude / VEIN_LATITUDE_SCALE
    texture_x = (vein_u - VEIN_U_MIN) * ((RW - 1) / (VEIN_U_MAX - VEIN_U_MIN))
    texture_y = (vein_v - VEIN_V_MIN) * ((RH - 1) / (VEIN_V_MAX - VEIN_V_MIN))

    sclera_tex = sample_texture(SCLERA_TEXTURE, texture_x, texture_y, outside=0.77)
    sclera_marble = sample_texture(SCLERA_MARBLE, texture_x, texture_y, outside=0.5)
    # Very subtle ivory/blue-grey marbling gives the sclera tissue depth without
    # making the white look dirty or allowing the crimson horror light to stain it.
    sclera_tissue = 0.986 + (sclera_marble - 0.5) * 0.030
    sclera_tex *= sclera_tissue
    base = sclera_tex * light_factor * ambient_occlusion * edge_falloff
    base *= 1.0 - sphere_rim_shadow
    # Keep the sclera close to neutral ivory at every gaze angle. The old
    # red-heavy subsurface term made shadowed parts of the white surface warm
    # enough to be mistaken for red in the ASCII color quantizer.
    base_r = np.clip(base * 0.985 + subsurface * 0.060 + sclera_specular + rim_light * 0.16, 0.0, 1.0)
    base_g = np.clip(base * 0.978 + subsurface * 0.055 + sclera_specular * 0.99 + rim_light * 0.14, 0.0, 1.0)
    base_b = np.clip(base * 0.970 + subsurface * 0.050 + sclera_specular * 0.97 + rim_light * 0.15, 0.0, 1.0)

    # The eyeball fills the opening; the dark socket only appears outside its sphere.
    sclera_visible = inside & BALL_MASK
    socket_gap = inside & ~BALL_MASK

    image[..., 0] = np.where(socket_gap, 0.060, image[..., 0])
    image[..., 1] = np.where(socket_gap, 0.004, image[..., 1])
    image[..., 2] = np.where(socket_gap, 0.010, image[..., 2])

    image[..., 0] = np.where(sclera_visible, base_r, image[..., 0])
    image[..., 1] = np.where(sclera_visible, base_g, image[..., 1])
    image[..., 2] = np.where(sclera_visible, base_b, image[..., 2])

    # ----------------------------------------------------------
    # FEW, THIN RED VESSELS ON THE SPHERICAL SCLERA ONLY
    # ----------------------------------------------------------
    # Sample the capillary map in spherical longitude/latitude. Unlike a flat
    # screen-space mask, this keeps every vessel attached to the rotating globe.
    iris_angle = np.arccos(np.clip(local_z, -1.0, 1.0))
    # `longitude` must use the signed local_z. Clamping local_z to positive
    # values folds the back-side coordinates onto +/-90 degrees and was the
    # main reason the capillaries stopped short when the eye looked sideways.
    vein_x = (vein_u - VEIN_U_MIN) * ((RW - 1) / (VEIN_U_MAX - VEIN_U_MIN))
    vein_y = (vein_v - VEIN_V_MIN) * ((RH - 1) / (VEIN_V_MAX - VEIN_V_MIN))
    vein_texture = sample_texture(VEIN_FIELD, vein_x, vein_y)

    # Do not clip veins by the local front-facing hemisphere. The screen-space
    # sphere mask already identifies the visible globe; its turned side may
    # have local_z < 0 and must still carry the vessel texture to the silhouette.
    vein_region = (
        sclera_visible
        & (np.abs(longitude) < 2.36)
        & (np.abs(latitude) < 0.62)
        & (iris_angle > IRIS_ANGLE * 1.035)
    )
    vessel_pulse = 0.965 + 0.035 * (0.5 + 0.5 * math.sin(t * 1.7 + 0.4))
    vein_alpha = np.clip(vein_texture * 1.12 * vessel_pulse, 0.0, 0.43)
    vein_alpha *= vein_region.astype(np.float32)
    vein_alpha *= 0.88 + 0.12 * np.clip(SCREEN_NZ, 0.0, 1.0)

    # Soft dark-crimson capillary cores with a restrained red edge tint.
    # This keeps the reference's recognizable vessel paths without neon lines.
    vein_r, vein_g, vein_b = 0.58, 0.012, 0.026
    image[..., 0] = image[..., 0] * (1.0 - vein_alpha) + vein_r * vein_alpha
    image[..., 1] = image[..., 1] * (1.0 - vein_alpha) + vein_g * vein_alpha
    image[..., 2] = image[..., 2] * (1.0 - vein_alpha) + vein_b * vein_alpha

    # Contact shadow around the iris: a soft occlusion ring gives the iris
    # depth above the sclera instead of making it look printed on a flat disk.
    iris_contact = np.exp(-((iris_angle - IRIS_ANGLE * 1.025) / 0.034) ** 2)
    iris_contact *= sclera_visible.astype(np.float32)
    iris_contact *= (iris_angle >= IRIS_ANGLE).astype(np.float32) * 0.34
    image[..., 0] *= 1.0 - iris_contact
    image[..., 1] *= 1.0 - iris_contact
    image[..., 2] *= 1.0 - iris_contact

    # ----------------------------------------------------------
    # IRIS: a circular patch on the rotated front of the sphere
    # ----------------------------------------------------------
    iris_mask = (iris_angle < IRIS_ANGLE) & inside & BALL_MASK & (local_z > 0.0)
    ir = np.clip(iris_angle / IRIS_ANGLE, 0.0, 1.0)
    angle = np.arctan2(local_y, local_x)

    # Natural iris fibres are irregular rather than perfectly repeated spokes.
    # A warped angular coordinate, polar noise and several radial scales create
    # the appearance of bundled stromal fibres and tiny crypts.
    angular_warp = (
        angle
        + 0.030 * np.sin(angle * 7.0 + 0.7)
        + 0.014 * np.sin(angle * 17.0 - 1.1)
        + 0.007 * np.sin(angle * 31.0 + 0.4)
    )
    polar_coarse = sample_polar_texture(IRIS_POLAR_COARSE, angular_warp, ir)
    polar_fine = sample_polar_texture(IRIS_POLAR_FINE, angular_warp * 1.003, ir)
    fibre_phase = (
        angular_warp * 48.0
        + ir * 12.5
        + 1.55 * np.sin(angular_warp * 9.0 + ir * 6.0)
        + 0.55 * np.sin(angular_warp * 21.0 - ir * 11.0)
    )
    fibre_ridges = np.power(np.clip(0.5 + 0.5 * np.cos(fibre_phase), 0.0, 1.0), 2.7)
    fibre_gaps = np.power(np.clip(0.5 + 0.5 * np.cos(fibre_phase + 1.35), 0.0, 1.0), 3.2)
    radial_bundles = 0.5 + 0.5 * np.sin(
        angular_warp * 73.0 + ir * 27.0 + 1.2 * np.sin(angular_warp * 11.0)
    )
    micro_striation = 0.5 + 0.5 * np.sin(
        angular_warp * 137.0 + ir * 49.0 + 0.8 * np.sin(angular_warp * 23.0)
    )
    crypt_speckle = np.clip(0.60 * polar_coarse + 0.40 * polar_fine, 0.0, 1.0)

    iris_dome = np.clip(1.0 - ir * ir, 0.0, 1.0)
    iris_crypts = np.clip(0.34 + 0.66 * crypt_speckle, 0.0, 1.0)
    limbal = np.clip((ir - 0.79) / 0.21, 0.0, 1.0)
    # The collarette is slightly scalloped, not a mathematically perfect circle.
    collarette_radius = (
        0.475
        + 0.014 * np.sin(angular_warp * 7.0 + 0.3)
        + 0.006 * np.sin(angular_warp * 15.0 - 0.8)
    )
    collarette = np.exp(-((ir - collarette_radius) / 0.052) ** 2)
    radial_fibres = np.clip(0.22 + 0.55 * fibre_ridges + 0.23 * radial_bundles, 0.0, 1.0)
    deep_grooves = np.power(fibre_gaps, 1.25) * (0.40 + 0.60 * np.clip((ir - 0.30) / 0.70, 0.0, 1.0))
    # Fine contraction furrows are strongest near the outer iris border.
    outer_furrows = np.power(
        np.clip(0.5 + 0.5 * np.sin(angular_warp * 35.0 + ir * 18.0), 0.0, 1.0),
        5.0,
    ) * np.clip((ir - 0.68) / 0.32, 0.0, 1.0)
    # Treat the iris as a gently raised, ridged disc.  The local dome normals
    # respond to the same moving light as the eyeball, adding real shading cues.
    iris_radius_unit = np.clip(np.sin(iris_angle) / max(math.sin(IRIS_ANGLE), 1e-5), 0.0, 1.0)
    dome_slope = 0.53 * iris_radius_unit
    iris_nx = dome_slope * np.cos(angle)
    iris_ny = dome_slope * np.sin(angle)
    iris_nz = np.sqrt(np.clip(1.0 - iris_nx * iris_nx - iris_ny * iris_ny, 0.0, 1.0))

    # Rotate the key light into eye-local coordinates for the iris dome.
    local_light_x = cy * light_x - sy * light_z
    local_light_z0 = sy * light_x + cy * light_z
    local_light_y = cp * light_y - sp * local_light_z0
    local_light_z = sp * light_y + cp * local_light_z0
    iris_light = np.clip(
        iris_nx * local_light_x + iris_ny * local_light_y + iris_nz * local_light_z,
        0.0,
        1.0,
    )

    iris_shade = (0.34 + 0.66 * polar_coarse) * (0.25 + 0.75 * iris_dome)
    iris_shade *= 0.78 + 0.22 * iris_crypts
    iris_shade *= 0.66 + 0.34 * radial_fibres
    iris_shade *= 1.0 - 0.72 * limbal
    iris_shade *= 0.30 + 0.70 * iris_light
    iris_shade *= 0.82 + 0.18 * diffuse
    iris_shade *= 0.84 + 0.22 * collarette
    iris_shade *= 1.0 - 0.34 * deep_grooves
    iris_shade *= 0.91 + 0.09 * micro_striation
    iris_shade *= 0.92 + 0.08 * polar_fine
    iris_shade *= 1.0 - 0.16 * outer_furrows

    # A scalloped collarette and the pupillary ruff add the fine ring details
    # visible in a close-up iris, while remaining subtle at ASCII resolution.
    collarette_shadow = np.exp(-((ir - collarette_radius) / 0.024) ** 2)
    pupil_ruff_radius = 0.385 + 0.010 * np.sin(angular_warp * 9.0 + 0.5)
    pupillary_ruff = np.exp(-((ir - pupil_ruff_radius) / 0.025) ** 2)
    ridge_highlight = np.power(np.clip(radial_fibres, 0.0, 1.0), 6.0) * (0.13 + 0.18 * iris_light)
    crypt_shadow = np.power(np.clip(1.0 - polar_coarse, 0.0, 1.0), 2.2) * 0.11
    iris_shade *= 1.0 - 0.20 * collarette_shadow
    iris_shade *= 1.0 - 0.14 * crypt_shadow
    iris_shade = np.clip(
        iris_shade + ridge_highlight * (1.0 - limbal) + pupillary_ruff * 0.10,
        0.0,
        1.0,
    )

    iris_pulse = 0.90 + 0.10 * (0.5 + 0.5 * math.sin(t * 1.15 + 0.25))
    iris_r = np.clip((0.16 + 0.77 * iris_shade) * iris_pulse, 0.0, 1.0)
    iris_g = 0.006 + iris_shade * 0.023 + pupillary_ruff * 0.004
    iris_b = 0.012 + iris_shade * 0.029 + pupillary_ruff * 0.004
    if eye.crocodile_mode:
        # Reptilian iris: antique gold at the lit center, copper toward the rim.
        amber_furrows = np.power(
            np.clip(0.5 + 0.5 * np.sin(angle * 29.0 + ir * 18.0), 0.0, 1.0),
            5.0,
        )
        amber_shade = np.clip(iris_shade * (0.88 + 0.12 * amber_furrows), 0.0, 1.0)
        iris_r = np.clip((0.39 + 0.58 * amber_shade) * iris_pulse, 0.0, 1.0)
        iris_g = 0.075 + amber_shade * 0.315
        iris_b = 0.006 + amber_shade * 0.024

    image[..., 0] = np.where(iris_mask, iris_r, image[..., 0])
    image[..., 1] = np.where(iris_mask, iris_g, image[..., 1])
    image[..., 2] = np.where(iris_mask, iris_b, image[..., 2])

    # Tiny irregular crypts and radial furrows are embedded in the iris tissue.
    # They add close-up detail without turning the iris into evenly spaced spokes.
    crypt_mark = (crypt_shadow * 0.12 + outer_furrows * 0.055) * iris_mask
    image[..., 0] *= 1.0 - crypt_mark * 0.46
    image[..., 1] *= 1.0 - crypt_mark * 0.55
    image[..., 2] *= 1.0 - crypt_mark * 0.52
    ruff_glow = pupillary_ruff * iris_mask * 0.035
    image[..., 0] = np.clip(image[..., 0] + ruff_glow, 0.0, 1.0)
    image[..., 1] = np.clip(image[..., 1] + ruff_glow * 0.24, 0.0, 1.0)

    # Dark outer rim around the iris.
    limbal_rim = np.clip((ir - 0.925) / 0.075, 0.0, 1.0) * iris_mask
    image[..., 0] = image[..., 0] * (1.0 - limbal_rim * 0.88) + 0.012 * limbal_rim
    image[..., 1] *= 1.0 - limbal_rim * 0.92
    image[..., 2] *= 1.0 - limbal_rim * 0.88

    # ----------------------------------------------------------
    # PUPIL — round in human mode, vertical slit in crocodile mode
    # ----------------------------------------------------------
    if eye.crocodile_mode:
        slit_breath = 1.0 + 0.025 * math.sin(t * 0.62) + 0.010 * math.sin(t * 1.17)
        # A true vertical slit with tapered tips and a subtly pinched waist.
        slit_x = math.sin(IRIS_ANGLE * 0.205) * slit_breath
        slit_y = math.sin(IRIS_ANGLE * 0.79) * (1.0 + 0.014 * math.sin(t * 0.62 + 0.5))
        norm_y = np.clip(np.abs(local_y / slit_y), 0.0, 1.0)
        tapered_width = slit_x * (0.56 + 0.44 * np.sqrt(np.clip(1.0 - norm_y ** 1.7, 0.0, 1.0)))
        pupil_shape = (
            (np.abs(local_x) / np.maximum(tapered_width, 1e-5)) ** 1.42
            + norm_y ** 1.42
        ) ** (1.0 / 1.42)
        pupil_edge = 1.0 + 0.008 * np.sin(angle * 3.0) + 0.004 * np.sin(angle * 7.0)
        pupil_mask = (pupil_shape < pupil_edge) & iris_mask
        pupil_depth = np.clip(1.0 - pupil_shape / pupil_edge, 0.0, 1.0)
        # Narrow dark-brown iris rim around the slit gives it a recessed look.
        slit_rim = np.exp(-((pupil_shape - 1.075) / 0.115) ** 2) * 0.42
        slit_rim *= iris_mask.astype(np.float32)
        image[..., 0] = image[..., 0] * (1.0 - slit_rim) + 0.045 * slit_rim
        image[..., 1] = image[..., 1] * (1.0 - slit_rim) + 0.018 * slit_rim
        image[..., 2] = image[..., 2] * (1.0 - slit_rim) + 0.004 * slit_rim
    else:
        pupil_dilation = 1.0 + 0.035 * math.sin(t * 0.56) + 0.016 * math.sin(t * 1.31 + 0.8)
        pupil_radius = IRIS_ANGLE * HUMAN_PUPIL_RATIO * pupil_dilation
        pupil_edge = 1.0 + 0.010 * np.sin(angle * 5.0 + 0.4)
        pupil_shape = iris_angle / (pupil_radius * pupil_edge)
        pupil_mask = (pupil_shape < 1.0) & iris_mask
        pupil_depth = np.clip(1.0 - pupil_shape, 0.0, 1.0)

    pupil_r = 0.0008 + 0.006 * (1.0 - pupil_depth) ** 6
    pupil_g = 0.0005 + 0.0008 * (1.0 - pupil_depth) ** 6
    pupil_b = 0.0010 + 0.0010 * (1.0 - pupil_depth) ** 6
    image[..., 0] = np.where(pupil_mask, pupil_r, image[..., 0])
    image[..., 1] = np.where(pupil_mask, pupil_g, image[..., 1])
    image[..., 2] = np.where(pupil_mask, pupil_b, image[..., 2])

    # ----------------------------------------------------------
    # CORNEAL DOME — physically oriented specular reflection
    # ----------------------------------------------------------
    # Model the cornea as a shallow convex cap over the iris.  Its normals
    # are first built in eye-local space, then rotated back to screen/world
    # space so the light reflection responds correctly while the eye turns.
    cornea_radius = math.sin(IRIS_ANGLE * 1.08)
    cornea_r2 = (local_x * local_x + local_y * local_y) / (cornea_radius * cornea_radius)
    cornea_mask = (cornea_r2 < 1.0) & inside & BALL_MASK

    dome_nx = (local_x / cornea_radius) * 0.58
    dome_ny = (local_y / cornea_radius) * 0.58
    dome_nz = np.sqrt(np.clip(1.0 - dome_nx * dome_nx - dome_ny * dome_ny, 0.0, 1.0))

    # Inverse of the eye's local rotation: local normal -> screen-space normal.
    normal_temp_y = cp * dome_ny + sp * dome_nz
    normal_temp_z = -sp * dome_ny + cp * dome_nz
    cornea_world_x = cy * dome_nx + sy * normal_temp_z
    cornea_world_y = normal_temp_y
    cornea_world_z = -sy * dome_nx + cy * normal_temp_z

    cornea_half_dot = np.clip(
        cornea_world_x * half_x
        + cornea_world_y * half_y
        + cornea_world_z * half_z,
        0.0,
        1.0,
    )
    # A tight reflection and a wider, much softer glow form a wet catchlight.
    cornea_specular = (
        np.power(cornea_half_dot, 104.0) * 1.10
        + np.power(cornea_half_dot, 30.0) * 0.12
    )
    cornea_specular *= cornea_mask.astype(np.float32)

    # A small offset catchlight and soft lens haze give the cornea a glassy dome.
    secondary_dot = np.clip(
        cornea_world_x * (half_x * 0.82 - 0.18)
        + cornea_world_y * (half_y * 0.82 - 0.08)
        + cornea_world_z * (half_z * 0.82 + 0.10),
        0.0,
        1.0,
    )
    secondary_glint = np.power(secondary_dot, 145.0) * 0.20
    secondary_glint *= cornea_mask.astype(np.float32)

    # Subtle Fresnel edge reflection reveals the convex lens without a bright ring.
    fresnel_rim = np.power(1.0 - dome_nz, 2.0) * 0.068
    fresnel_rim *= cornea_mask.astype(np.float32)
    broad_sheen = 0.024 * dome_nz * cornea_mask
    cornea_gloss = np.clip(cornea_specular + secondary_glint + fresnel_rim + broad_sheen, 0.0, 0.94)
    # The tear-film reflection may cross the pupil, but its energy is lower
    # there so the pupil remains a deep, readable black rather than a white disk.
    cornea_gloss *= np.where(pupil_mask, 0.34, 1.0).astype(np.float32)

    image[..., 0] = image[..., 0] * (1.0 - cornea_gloss) + 0.99 * cornea_gloss
    image[..., 1] = image[..., 1] * (1.0 - cornea_gloss) + 0.98 * cornea_gloss
    image[..., 2] = image[..., 2] * (1.0 - cornea_gloss) + 0.97 * cornea_gloss

    # ----------------------------------------------------------
    # Eyelid shading and thin edges
    # ----------------------------------------------------------
    upper_distance = upper_edge_dist
    lid_shadow = np.exp(-(
        upper_distance / (upper_aperture * 0.58 + 0.014)
    ) ** 2) * 0.52
    lid_shadow *= inside.astype(np.float32)
    image *= (1.0 - lid_shadow[..., None])

    # A soft crease just above the upper lid deepens the socket.
    if eye.crocodile_mode:
        crease_offset, crease_width, crease_strength = 0.050, 0.045, 0.19
    else:
        crease_offset, crease_width, crease_strength = 0.075, 0.060, 0.12
    upper_crease = np.exp(-((PY + upper_aperture + crease_offset) / crease_width) ** 2)
    upper_crease *= (np.abs(PX) < 0.94).astype(np.float32) * crease_strength
    image[..., 0] *= 1.0 - upper_crease * 0.55
    image[..., 1] *= 1.0 - upper_crease * 0.72
    image[..., 2] *= 1.0 - upper_crease * 0.68

    if not eye.crocodile_mode:
        # Human upper-lid fold with a soft secondary crease and a mild warm
        # skin transition. The very low contrast preserves the dark horror look.
        fold_curve = -upper_aperture - 0.115 - 0.012 * np.sin(PX * 3.2)
        fold_shadow = np.exp(-((PY - fold_curve) / 0.020) ** 2)
        fold_shadow *= (np.abs(PX) < 0.88).astype(np.float32) * 0.075
        fold_highlight = np.exp(-((PY - (fold_curve - 0.020)) / 0.018) ** 2)
        fold_highlight *= (np.abs(PX) < 0.82).astype(np.float32) * 0.018
        image[..., 0] *= 1.0 - fold_shadow * 0.40
        image[..., 1] *= 1.0 - fold_shadow * 0.50
        image[..., 2] *= 1.0 - fold_shadow * 0.46
        image[..., 0] = np.clip(image[..., 0] + fold_highlight, 0.0, 1.0)
        image[..., 1] = np.clip(image[..., 1] + fold_highlight * 0.54, 0.0, 1.0)
        image[..., 2] = np.clip(image[..., 2] + fold_highlight * 0.40, 0.0, 1.0)

    # Reptile-specific armored eyelids: small overlapping scutes, a raised
    # brow ridge and a finer lower scale band. These stay outside the eye slit.
    if eye.crocodile_mode:
        brow_skin = -PY - upper_aperture
        brow_band = (
            (brow_skin > 0.010)
            & (brow_skin < 0.485)
            & (np.abs(PX) < 0.96)
        )
        row_index = np.floor(np.maximum(brow_skin, 0.0) / 0.132)
        scute_u = PX * 14.5 + (np.mod(row_index, 2.0) * 0.5)
        scute_v = np.maximum(brow_skin, 0.0) / 0.132
        cell_x = np.abs(np.mod(scute_u + 0.5, 1.0) - 0.5)
        cell_y = np.abs(np.mod(scute_v + 0.5, 1.0) - 0.5)
        hex_distance = np.maximum(cell_y * 0.94, cell_x * 0.72 + cell_y * 0.34)
        scute_border = np.exp(-((hex_distance - 0.365) / 0.052) ** 2)
        scute_center = np.exp(-((cell_x / 0.40) ** 2 + (cell_y / 0.42) ** 2) * 1.7)
        scute_border *= brow_band.astype(np.float32)
        scute_center *= brow_band.astype(np.float32)

        # Give the reptilian brow its own dark olive-bronze skin tone, then
        # carve the individual scutes into it. This is confined to the skin
        # strip above the eyelid; the sclera and human mode are unchanged.
        brow_base_r = 0.050 + 0.018 * scute_center
        brow_base_g = 0.025 + 0.013 * scute_center
        brow_base_b = 0.006 + 0.003 * scute_center
        image[..., 0] = np.where(brow_band, np.maximum(image[..., 0], brow_base_r), image[..., 0])
        image[..., 1] = np.where(brow_band, np.maximum(image[..., 1], brow_base_g), image[..., 1])
        image[..., 2] = np.where(brow_band, np.maximum(image[..., 2], brow_base_b), image[..., 2])

        # Deep bronze grooves between overlapping scales.
        groove_strength = scute_border * 0.235
        image[..., 0] *= 1.0 - groove_strength * 0.82
        image[..., 1] *= 1.0 - groove_strength * 0.93
        image[..., 2] *= 1.0 - groove_strength * 0.94
        # Warm raised centers and upper edges make the scutes legible at ASCII size.
        scute_high = scute_center * np.exp(-((cell_y + 0.12) / 0.30) ** 2) * 0.105
        image[..., 0] = np.clip(image[..., 0] + scute_high, 0.0, 1.0)
        image[..., 1] = np.clip(image[..., 1] + scute_high * 0.57, 0.0, 1.0)
        image[..., 2] = np.clip(image[..., 2] + scute_high * 0.13, 0.0, 1.0)

        # Raised upper eyelid ridge, strongest toward the outer corner.
        outer_lift = -inner_sign * PX
        brow_ridge = np.exp(-((brow_skin - (0.030 + 0.018 * outer_lift)) / 0.040) ** 2)
        brow_ridge *= (np.abs(PX) < 0.98).astype(np.float32)
        image[..., 0] *= 1.0 - brow_ridge * 0.21
        image[..., 1] *= 1.0 - brow_ridge * 0.32
        image[..., 2] *= 1.0 - brow_ridge * 0.33
        ridge_glint = brow_ridge * 0.052
        image[..., 0] = np.clip(image[..., 0] + ridge_glint, 0.0, 1.0)
        image[..., 1] = np.clip(image[..., 1] + ridge_glint * 0.58, 0.0, 1.0)

        # Tiny plated scales along the lower lid, less contrast than the brow.
        lower_skin = PY - lower_aperture
        lower_band = (lower_skin > 0.012) & (lower_skin < 0.155) & (np.abs(PX) < 0.90)
        lower_pattern = np.power(
            np.clip(0.5 + 0.5 * np.sin(PX * 54.0 + np.sin(lower_skin * 62.0)), 0.0, 1.0),
            8.0,
        )
        lower_pattern *= lower_band.astype(np.float32) * 0.070
        image[..., 0] *= 1.0 - lower_pattern * 0.35
        image[..., 1] *= 1.0 - lower_pattern * 0.70
        image[..., 2] *= 1.0 - lower_pattern * 0.68

    lower_distance = lower_edge_dist
    lower_sheen = np.exp(-(
        lower_distance / (lower_aperture * 0.26 + 0.010)
    ) ** 2) * 0.095
    lower_sheen *= sclera_visible.astype(np.float32)
    image[..., 0] = np.clip(image[..., 0] + lower_sheen, 0.0, 1.0)
    image[..., 1] = np.clip(image[..., 1] + lower_sheen, 0.0, 1.0)
    image[..., 2] = np.clip(image[..., 2] + lower_sheen, 0.0, 1.0)

    # Thin tear meniscus along the lower lid: a dim wet line plus a narrow
    # highlight gives the sclera a more convincing contact with the eyelid.
    meniscus_center = lower_aperture - 0.018
    meniscus = np.exp(-((PY - meniscus_center) / 0.012) ** 2)
    meniscus *= (np.abs(PX) < 0.88).astype(np.float32) * sclera_visible
    meniscus *= 0.075 if not eye.crocodile_mode else 0.055
    image[..., 0] = np.clip(image[..., 0] + meniscus, 0.0, 1.0)
    image[..., 1] = np.clip(image[..., 1] + meniscus * 0.98, 0.0, 1.0)
    image[..., 2] = np.clip(image[..., 2] + meniscus * 0.96, 0.0, 1.0)

    # Small, softly shaded tear-duct and outer-canthus details. The inner
    # corner faces the bridge of the nose, so it is mirrored for each eye.
    inner_sign = 1.0 if yaw_offset > 0.0 else -1.0
    inner_corner = np.exp(-(
        ((PX - inner_sign * 0.925) / 0.075) ** 2
        + (PY / 0.145) ** 2
    )) * inside.astype(np.float32)
    outer_corner = np.exp(-(
        ((PX + inner_sign * 0.925) / 0.070) ** 2
        + (PY / 0.125) ** 2
    )) * inside.astype(np.float32)
    corner_tint = np.clip(inner_corner * 0.12 + outer_corner * 0.055, 0.0, 0.16)
    image[..., 0] = np.clip(image[..., 0] * (1.0 - corner_tint) + 0.26 * corner_tint, 0.0, 1.0)
    image[..., 1] *= 1.0 - corner_tint * 0.96
    image[..., 2] *= 1.0 - corner_tint * 0.84

    lid_line = inside & (edge_dist < 0.032)
    image[..., 0] = np.where(lid_line, 0.115, image[..., 0])
    image[..., 1] = np.where(lid_line, 0.004, image[..., 1])
    image[..., 2] = np.where(lid_line, 0.010, image[..., 2])

    # A few fine upper lashes in human mode. Their short tapered strokes follow
    # the curved lid contour and disappear naturally near the inner/outer tips.
    if not eye.crocodile_mode:
        for lash_x in (-0.78, -0.60, -0.40, -0.20, 0.04, 0.27, 0.49, 0.69, 0.82):
            root_y = -(math.sqrt(max(0.0, 1.0 - lash_x * lash_x)) ** 0.96) * (0.91 - 0.035 * lash_x)
            x1_l, y1_l = lash_x, root_y + 0.006
            x2_l = lash_x - 0.018
            y2_l = root_y - (0.045 + 0.018 * (1.0 - abs(lash_x)))
            vx_l, vy_l = x2_l - x1_l, y2_l - y1_l
            denom_l = max(vx_l * vx_l + vy_l * vy_l, 1e-8)
            proj_l = np.clip(((PX - x1_l) * vx_l + (PY - y1_l) * vy_l) / denom_l, 0.0, 1.0)
            dist_l = np.sqrt((PX - (x1_l + proj_l * vx_l)) ** 2 + (PY - (y1_l + proj_l * vy_l)) ** 2)
            lash_mask = (dist_l < 0.015) & (PX > -0.92) & (PX < 0.92)
            image[..., 0] = np.where(lash_mask, 0.075, image[..., 0])
            image[..., 1] = np.where(lash_mask, 0.003, image[..., 1])
            image[..., 2] = np.where(lash_mask, 0.008, image[..., 2])

    # A darker socket and vignette give the eye a threatening, enclosed look.
    vignette = np.clip(
        1.0 - 0.18 * np.maximum(PX * PX + PY * PY * 0.22 - 0.34, 0.0),
        0.70,
        1.0,
    )
    image *= vignette[..., None]

    # Ominous heartbeat glow: a dim crimson bloom around the iris and the
    # socket, synchronized with the eye's slow pulse rather than a Matrix effect.
    heartbeat = 0.5 + 0.5 * math.sin(t * 1.18 - 0.7)
    heartbeat = heartbeat * heartbeat
    iris_bloom = np.exp(-((iris_angle - IRIS_ANGLE * 1.19) / 0.115) ** 2)
    iris_bloom *= inside.astype(np.float32)
    socket_bloom = np.exp(-((radial - 0.98) / 0.18) ** 2)
    horror_bloom = (0.014 + 0.030 * heartbeat) * iris_bloom
    horror_bloom += (0.005 + 0.012 * heartbeat) * socket_bloom
    # Keep the crimson atmosphere around the eye, not painted over its white
    # sclera. A faint residual remains on the globe for a cinematic edge tint.
    horror_bloom *= np.where(sclera_visible, 0.12, 1.0).astype(np.float32)
    image[..., 0] = np.clip(image[..., 0] + horror_bloom, 0.0, 1.0)
    image[..., 1] *= 1.0 - horror_bloom * 0.30
    image[..., 2] *= 1.0 - horror_bloom * 0.18

    # A very short exposure dip, like a damaged horror-film frame. It is
    # global and subtle, so it never hides the pupils or destroys the whites.
    if eye.flicker_strength > 0.002:
        flicker = eye.flicker_strength
        image *= 1.0 - flicker * 0.34
        image[..., 0] = np.clip(image[..., 0] + flicker * 0.012, 0.0, 1.0)

    # Occasional single horizontal signal tear.  It lasts only a few frames,
    # shifts a narrow strip and adds a dark-red edge; the eye remains legible.
    if eye.glitch_timer > 0.0 and eye.glitch_strength > 0.0:
        band_y = int((t * 37.0 + 23.0) % max(1, RH - 4))
        detail_factor = 4.0 / RENDER_SCALE
        base_band_h = 2 if eye.glitch_strength < 0.55 else 3
        band_h = max(1, int(round(base_band_h * detail_factor)))
        shift = max(1, int(round(eye.glitch_strength * 4.0 * detail_factor)))
        image[band_y:band_y + band_h] = np.roll(
            image[band_y:band_y + band_h], shift, axis=1
        )
        band = image[band_y:band_y + band_h]
        band[..., 0] = np.clip(band[..., 0] + 0.045 * eye.glitch_strength, 0.0, 1.0)
        band[..., 1] *= 0.78
        band[..., 2] *= 0.82

    image *= 1.20
    np.clip(image, 0.0, 1.0, out=image)
    return image, (x0, y0)


def render(eye: Eye) -> np.ndarray:
    """Render a naturally paired set of eyes from one synchronized gaze."""
    frame = np.empty((RH, RW, 3), dtype=np.float32)
    frame[..., 0] = BG_RED
    frame[..., 1] = BG_GREEN
    frame[..., 2] = BG_BLUE

    # Human eye proportions: each eye is a little over 40% of the original
    # single-eye width. The centers leave a natural inter-eye gap and equal
    # margins at both sides of the face.
    eye_scale = 0.43
    center_y = RH * 0.465
    left_center_x = RW * 0.22
    right_center_x = RW * 0.78

    # A tiny inward convergence makes the pair feel like two eyes focused on
    # the same nearby point. Both otherwise follow the same gaze and blink.
    convergence = 0.014
    eye_specs = (
        (left_center_x, +convergence),
        (right_center_x, -convergence),
    )

    for center_x, yaw_offset in eye_specs:
        layer, (x0, y0) = render_single_eye(
            eye,
            center_x=center_x,
            center_y=center_y,
            eye_scale=eye_scale,
            yaw_offset=yaw_offset,
        )
        h, w = layer.shape[:2]
        # The two render crops are deliberately non-overlapping; assigning
        # the full crop also preserves the dark crimson halo around each eye.
        frame[y0:y0 + h, x0:x0 + w] = layer

    # Soft central bridge shadow subtly separates the eyes without drawing a
    # nose or changing the original minimalist horror presentation.
    bridge_x = RW * 0.50
    bridge = np.exp(-((np.arange(RW, dtype=np.float32)[None, :] - bridge_x) / 12.0) ** 2)
    bridge_y = np.exp(-((np.arange(RH, dtype=np.float32)[:, None] - RH * 0.465) / 34.0) ** 2)
    bridge_shadow = bridge * bridge_y * 0.10
    frame[..., 0] *= 1.0 - bridge_shadow * 0.82
    frame[..., 1] *= 1.0 - bridge_shadow * 0.95
    frame[..., 2] *= 1.0 - bridge_shadow * 0.92

    # The visual laugh is a drawn animated grin. No sound is generated.
    draw_creepy_grin(frame, eye)

    np.clip(frame, 0.0, 1.0, out=frame)
    return frame


def draw_creepy_grin(frame: np.ndarray, eye: Eye) -> None:
    """Draw the broad, swept-up devil grin from the supplied reference image."""
    if not eye.show_grin:
        return

    gx, gy = np.meshgrid(
        np.arange(RW, dtype=np.float32),
        np.arange(RH, dtype=np.float32),
    )
    cx = RW * 0.50
    detail_factor = 4.0 / RENDER_SCALE

    # The reference grin is broad, pointed at both ends and deepest at center.
    # Its geometry is deliberately identical in human and crocodile modes.
    half_width = RW * 0.305
    u = (gx - cx) / half_width
    abs_u = np.abs(u)
    shape = np.clip(1.0 - u * u, 0.0, 1.0)
    horizontal = abs_u < 1.0

    # Restrained jaw movement keeps the characteristic crescent silhouette.
    laugh_cycle = 0.5 + 0.5 * math.sin(eye.time * 1.52 + 0.35)
    jaw_motion = 0.955 + 0.045 * laugh_cycle
    jaw_asymmetry = 0.36 * math.sin(eye.time * 0.73 + 0.5)
    corner_tilt = 0.42 * math.sin(eye.time * 0.91 + 0.7)

    corner_y = RH * 0.715
    center_drop = 15.5 * detail_factor
    mouth_depth = 23.0 * detail_factor
    # The upper edge bows downward in the middle; the lower jaw makes a deeper
    # matching crescent, producing the exaggerated crescent grin in the ref.
    upper = (
        corner_y
        + center_drop * np.power(shape, 0.82)
        + jaw_asymmetry * detail_factor * shape
        + (gx - cx) / max(half_width, 1.0) * corner_tilt * detail_factor
    )
    opening = mouth_depth * jaw_motion * np.power(shape, 0.66)
    lower = upper + opening
    mouth = horizontal & (shape > 0.0) & (gy >= upper) & (gy <= lower)

    # Dark cheek hollow and a soft red-black halo around the corners.
    mouth_mid = 0.5 * (upper + lower)
    cheek_shadow = np.exp(-((abs_u / 1.035) ** 8) - ((gy - mouth_mid) / (18.0 * detail_factor)) ** 2)
    cheek_shadow *= 0.27
    frame[..., 0] *= 1.0 - cheek_shadow * 0.48
    frame[..., 1] *= 1.0 - cheek_shadow * 0.82
    frame[..., 2] *= 1.0 - cheek_shadow * 0.78

    corner_glow = np.exp(-((abs_u - 0.985) / 0.060) ** 2) * np.exp(-((gy - corner_y) / (8.5 * detail_factor)) ** 2)
    corner_glow *= horizontal * 0.050
    frame[..., 0] = np.clip(frame[..., 0] + corner_glow, 0.0, 1.0)

    # Near-black mouth cavity with a subtle wine-red gradient at the gum line.
    vertical = np.clip((gy - upper) / np.maximum(opening, 1e-3), 0.0, 1.0)
    top_gum = np.exp(-((vertical - 0.055) / 0.105) ** 2)
    bottom_gum = np.exp(-((vertical - 0.955) / 0.075) ** 2)
    cavity_glow = 0.010 * top_gum + 0.006 * bottom_gum
    cavity_r = 0.0015 + cavity_glow
    cavity_g = 0.00015 + cavity_glow * 0.025
    cavity_b = 0.00045 + cavity_glow * 0.06
    frame[..., 0] = np.where(mouth, cavity_r, frame[..., 0])
    frame[..., 1] = np.where(mouth, cavity_g, frame[..., 1])
    frame[..., 2] = np.where(mouth, cavity_b, frame[..., 2])

    # Two fine arcs create a raised upper lip and a narrow lower reflective edge.
    upper_outline = horizontal & (np.abs(gy - upper) < 1.55 * detail_factor) & (shape > 0.012)
    lower_outline = horizontal & (np.abs(gy - lower) < 1.45 * detail_factor) & (shape > 0.012)
    outline = upper_outline | lower_outline
    frame[..., 0] = np.where(outline, 0.105, frame[..., 0])
    frame[..., 1] = np.where(outline, 0.008, frame[..., 1])
    frame[..., 2] = np.where(outline, 0.012, frame[..., 2])

    # A dim ivory edge below the lower lip gives the crescent its 3D contour.
    lower_rim = horizontal & (np.abs(gy - (lower + 1.45 * detail_factor)) < 0.85 * detail_factor)
    lower_rim &= shape > 0.08
    rim_strength = 0.12 * np.power(shape, 0.55)
    frame[..., 0] = np.where(lower_rim, 0.12 + rim_strength, frame[..., 0])
    frame[..., 1] = np.where(lower_rim, 0.095 + rim_strength * 0.78, frame[..., 1])
    frame[..., 2] = np.where(lower_rim, 0.085 + rim_strength * 0.62, frame[..., 2])

    # Upper row: many individually tapered downward triangles. Their outlines
    # are dark, while the ivory faces carry a slight top-left highlight.
    upper_count = 17
    upper_pitch = (2.0 * half_width) / upper_count
    left_edge = cx - half_width
    phase = (gx - left_edge) / upper_pitch
    tooth_index = np.floor(phase)
    tooth_center = left_edge + (tooth_index + 0.5) * upper_pitch
    tooth_u = (tooth_center - cx) / half_width
    tooth_shape = np.clip(1.0 - tooth_u * tooth_u, 0.0, 1.0)
    tooth_top = (
        corner_y
        + center_drop * np.power(tooth_shape, 0.82)
        + jaw_asymmetry * detail_factor * tooth_shape
        + tooth_u * corner_tilt * detail_factor
    )
    tooth_variation = 0.88 + 0.12 * np.sin(tooth_index * 1.79 + 0.6)
    long_teeth = ((tooth_index == 4.0) | (tooth_index == 14.0))
    upper_height = (12.6 + 2.6 * np.power(tooth_shape, 0.40)) * detail_factor
    upper_height *= tooth_variation * np.where(long_teeth, 1.16, 1.0)
    upper_base = tooth_top + 1.0 * detail_factor
    upper_progress = (gy - upper_base) / np.maximum(upper_height, 1.0)
    upper_half_width = (upper_pitch * 0.365) * np.power(
        np.clip(1.0 - upper_progress, 0.0, 1.0), 0.90
    )
    upper_outer = (
        mouth & (upper_progress >= 0.0) & (upper_progress <= 1.0)
        & (np.abs(gx - tooth_center) < upper_half_width + 0.62 * detail_factor)
    )
    upper_teeth = (
        mouth & (upper_progress >= 0.0) & (upper_progress <= 1.0)
        & (np.abs(gx - tooth_center) < np.maximum(upper_half_width - 0.42 * detail_factor, 0.0))
    )
    frame[..., 0] = np.where(upper_outer, 0.045, frame[..., 0])
    frame[..., 1] = np.where(upper_outer, 0.035, frame[..., 1])
    frame[..., 2] = np.where(upper_outer, 0.038, frame[..., 2])
    upper_shade = 0.93 - 0.15 * np.clip(upper_progress, 0.0, 1.0)
    upper_shade *= 0.96 + 0.04 * np.clip((gx - tooth_center) / (upper_pitch * 0.5), -1.0, 1.0)
    frame[..., 0] = np.where(upper_teeth, upper_shade, frame[..., 0])
    frame[..., 1] = np.where(upper_teeth, upper_shade * 0.965, frame[..., 1])
    frame[..., 2] = np.where(upper_teeth, upper_shade * 0.87, frame[..., 2])

    # Lower row: shorter upward-facing triangles, offset between the upper teeth.
    lower_count = 15
    lower_pitch = (2.0 * half_width) / lower_count
    lower_phase = (gx - (left_edge + lower_pitch * 0.5)) / lower_pitch
    lower_index = np.floor(lower_phase)
    lower_center = left_edge + lower_pitch * (lower_index + 1.0)
    lower_u = (lower_center - cx) / half_width
    lower_shape = np.clip(1.0 - lower_u * lower_u, 0.0, 1.0)
    lower_top = (
        corner_y
        + center_drop * np.power(lower_shape, 0.82)
        + jaw_asymmetry * detail_factor * lower_shape
        + lower_u * corner_tilt * detail_factor
        + mouth_depth * jaw_motion * np.power(lower_shape, 0.66)
    )
    lower_variation = 0.78 + 0.22 * (0.5 + 0.5 * np.sin(lower_index * 1.43 + 0.2))
    lower_height = (6.0 + 3.0 * np.power(lower_shape, 0.45)) * detail_factor * lower_variation
    lower_base = lower_top - 0.9 * detail_factor
    lower_progress = (lower_base - gy) / np.maximum(lower_height, 1.0)
    lower_half_width = (lower_pitch * 0.345) * np.power(
        np.clip(1.0 - lower_progress, 0.0, 1.0), 0.88
    )
    lower_outer = (
        mouth & (lower_progress >= 0.0) & (lower_progress <= 1.0)
        & (np.abs(gx - lower_center) < lower_half_width + 0.54 * detail_factor)
    )
    lower_teeth = (
        mouth & (lower_progress >= 0.0) & (lower_progress <= 1.0)
        & (np.abs(gx - lower_center) < np.maximum(lower_half_width - 0.38 * detail_factor, 0.0))
    )
    frame[..., 0] = np.where(lower_outer, 0.040, frame[..., 0])
    frame[..., 1] = np.where(lower_outer, 0.030, frame[..., 1])
    frame[..., 2] = np.where(lower_outer, 0.034, frame[..., 2])
    lower_shade = 0.82 - 0.17 * np.clip(lower_progress, 0.0, 1.0)
    frame[..., 0] = np.where(lower_teeth, lower_shade, frame[..., 0])
    frame[..., 1] = np.where(lower_teeth, lower_shade * 0.955, frame[..., 1])
    frame[..., 2] = np.where(lower_teeth, lower_shade * 0.84, frame[..., 2])

    # Tiny corner hooks and smile creases make the ends taper into sharp points.
    for sign in (-1.0, 1.0):
        x1 = cx + sign * half_width * 0.965
        y1 = corner_y + sign * corner_tilt * detail_factor
        x2 = cx + sign * (half_width + 5.2 * detail_factor)
        y2 = corner_y - 5.2 * detail_factor + sign * corner_tilt * detail_factor
        vx, vy = x2 - x1, y2 - y1
        denom = max(vx * vx + vy * vy, 1e-6)
        proj = np.clip(((gx - x1) * vx + (gy - y1) * vy) / denom, 0.0, 1.0)
        distance = np.sqrt((gx - (x1 + proj * vx)) ** 2 + (gy - (y1 + proj * vy)) ** 2)
        crease = np.exp(-(distance / (0.90 * detail_factor)) ** 2) * 0.24
        frame[..., 0] *= 1.0 - crease * 0.34
        frame[..., 1] *= 1.0 - crease * 0.76
        frame[..., 2] *= 1.0 - crease * 0.72


# ============================================================
# ASCII CONVERTER
# ============================================================

def to_ascii(rgb: np.ndarray, crocodile_mode: bool = False) -> tuple[np.ndarray, np.ndarray]:
    # Area-average the source into one RGB sample per ASCII cell.  At render
    # scale 3, each cell spans a fractional 2.66 source columns, so use exact
    # horizontal pixel coverage instead of dropping the rightmost pixels.
    x_edges = np.linspace(0.0, rgb.shape[1], COLS + 1, dtype=np.float32)
    horizontal = np.empty((rgb.shape[0], COLS, 3), dtype=np.float32)
    for col in range(COLS):
        left = float(x_edges[col])
        right = float(x_edges[col + 1])
        first = int(math.floor(left))
        last = int(math.ceil(right))
        indices = np.arange(first, last, dtype=np.int32)
        weights = np.minimum(indices + 1.0, right) - np.maximum(indices, left)
        weights = np.clip(weights, 0.0, 1.0).astype(np.float32)
        horizontal[:, col, :] = np.sum(
            rgb[:, first:last, :] * weights[None, :, None], axis=1
        ) / max(right - left, 1e-6)

    blocks = horizontal.reshape(ROWS, BLOCK_H, COLS, 3).mean(axis=1)
    lum = 0.25 * blocks[..., 0] + 0.62 * blocks[..., 1] + 0.13 * blocks[..., 2]
    red = blocks[..., 0]
    intensity = np.clip(lum * 0.55 + red * 0.45, 0.0, 1.0)

    char_index = (intensity * (len(CHARS) - 1)).astype(np.uint8)
    char_index[intensity < 0.018] = 0

    red_level = np.clip((blocks[..., 0] * 4).astype(np.uint8), 0, 3)
    white_level = np.clip((blocks[..., 1] * 4).astype(np.uint8), 0, 3)

    # Soft sclera shadows can be warm, but they must remain in the neutral
    # palette at every gaze angle. Crimson iris, vessels and socket have much
    # lower green relative to red and therefore stay in the red palette.
    is_white = (
        (blocks[..., 1] > blocks[..., 0] * 0.60)
        & (blocks[..., 1] > blocks[..., 2] * 0.78)
        & (blocks[..., 1] > 0.055)
    )
    color_index = np.where(is_white, 4 + white_level, red_level).astype(np.uint8)
    return char_index, color_index


# ============================================================
# GLYPH ATLAS
# ============================================================

def make_glyph_atlas(font: pygame.font.Font) -> np.ndarray:
    atlas = np.zeros((len(CHARS), CELL_H, CELL_W), dtype=np.uint8)

    for index, char in enumerate(CHARS):
        cell = pygame.Surface((CELL_W, CELL_H), pygame.SRCALPHA)
        rendered = font.render(char, True, (255, 255, 255))
        cell.blit(rendered, (0, 0))
        alpha = pygame.surfarray.array_alpha(cell).T
        atlas[index] = (alpha > 24).astype(np.uint8)

    return atlas


# ============================================================
# FAST ASCII SURFACE COMPOSITOR
# ============================================================

def update_ascii_surface(
    surface: pygame.Surface,
    glyph_atlas: np.ndarray,
    char_index: np.ndarray,
    color_index: np.ndarray,
) -> None:
    glyph_cells = glyph_atlas[char_index]
    cell_colors = PALETTE[color_index]

    colored_cells = glyph_cells[..., None] * cell_colors[:, :, None, None, :]
    rgb = colored_cells.transpose(0, 2, 1, 3, 4).reshape(
        ASCII_HEIGHT, ASCII_WIDTH, 3
    )

    pixels = pygame.surfarray.pixels3d(surface)
    pixels[:] = rgb.transpose(1, 0, 2)
    del pixels


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    pygame.init()
    pygame.display.set_caption("CRIMSON // ANATOMICAL EYES // DEVIL GRIN")

    display_info = pygame.display.Info()
    max_width = max(320, display_info.current_w - 60)
    max_height = max(320, display_info.current_h - 100)

    fit = min(1.0, max_width / ASCII_WIDTH, max_height / ASCII_HEIGHT)
    window_size = (
        max(1, int(ASCII_WIDTH * fit)),
        max(1, int(ASCII_HEIGHT * fit)),
    )

    screen = pygame.display.set_mode(window_size)
    font = pygame.font.SysFont("DejaVu Sans Mono", 13, bold=True)
    glyph_atlas = make_glyph_atlas(font)

    ascii_surface = pygame.Surface((ASCII_WIDTH, ASCII_HEIGHT)).convert()
    clock = pygame.time.Clock()
    eye = Eye()

    running = True
    try:
        while running:
            dt = min(clock.tick(FPS) / 1000.0, 0.08)

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_g:
                        eye.show_grin = not eye.show_grin
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 3:
                    eye.crocodile_mode = not eye.crocodile_mode
                    pygame.display.set_caption(
                        "CRIMSON // REPTILE EYES"
                        if eye.crocodile_mode
                        else "CRIMSON // ANATOMICAL EYES // DEVIL GRIN"
                    )

            mouse_x, mouse_y = pygame.mouse.get_pos()
            virtual_mouse = (
                mouse_x * WIDTH / window_size[0],
                mouse_y * HEIGHT / window_size[1],
            )

            eye.update(dt, virtual_mouse)
            frame = render(eye)
            char_index, color_index = to_ascii(frame, eye.crocodile_mode)
            update_ascii_surface(ascii_surface, glyph_atlas, char_index, color_index)

            if fit < 1.0:
                pygame.transform.scale(ascii_surface, window_size, screen)
            else:
                screen.blit(ascii_surface, (0, 0))

            pygame.display.flip()

    finally:
        pygame.quit()


if __name__ == "__main__":
    main()
