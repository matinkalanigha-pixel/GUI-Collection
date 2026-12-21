#!/usr/bin/env python3
"""
CRIMSON ASCII EYE — DEEP 3D HORROR EDITION

Combines the user's original, more expressive sclera-vein paths with the
spherical surface mapping, eye rotation, iris depth and corneal reflections
from the later 3D renderer. The background remains dark crimson and minimal.

Dependencies: numpy, pygame
Run: python3 eye-color-v11.py

Controls:
  Move mouse: the eyeball follows the pointer with smooth 3D rotation
  Right click: toggle human / crocodile eye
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
RENDER_SCALE = 4
RW = WIDTH // RENDER_SCALE
RH = HEIGHT // RENDER_SCALE

CELL_W = 8
CELL_H = 12
COLS = WIDTH // CELL_W
ROWS = HEIGHT // CELL_H
BLOCK_W = CELL_W // RENDER_SCALE
BLOCK_H = CELL_H // RENDER_SCALE
ASCII_WIDTH = COLS * CELL_W
ASCII_HEIGHT = ROWS * CELL_H
FPS = 30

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
        self.yaw = 0.0
        self.pitch = 0.0
        self.blink = 1.0

        # Start in normal human-eye mode. Right-click enters crocodile mode.
        self.crocodile_mode = False

        self.rng = np.random.default_rng(42)
        self.next_blink = float(self.rng.uniform(3.2, 5.2))
        self.blinking = False
        self.blink_elapsed = 0.0
        self.blink_duration = 0.19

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

        # The eye follows horizontal mouse movement most strongly.
        # A small vertical component is retained for natural tracking.
        mx = np.clip((mouse[0] / WIDTH) * 2.0 - 1.0, -1.0, 1.0)
        my = np.clip((mouse[1] / HEIGHT) * 2.0 - 1.0, -1.0, 1.0)
        target_yaw = mx * 0.64       # about +/- 36.7 degrees
        target_pitch = -my * 0.235   # about +/- 13.5 degrees
        if twitch_envelope > 0.0:
            target_yaw += self.twitch_sign * self.twitch_strength * twitch_envelope
            target_pitch -= self.twitch_sign * self.twitch_strength * 0.24 * twitch_envelope

        follow = 1.0 - math.exp(-10.0 * dt)
        self.yaw += (target_yaw - self.yaw) * follow
        self.pitch += (target_pitch - self.pitch) * follow

        # Slightly irregular blink interval and a quick close/open motion.
        if not self.blinking and self.time >= self.next_blink:
            self.blinking = True
            self.blink_elapsed = 0.0

        if self.blinking:
            self.blink_elapsed += dt
            half = self.blink_duration * 0.42
            if self.blink_elapsed < half:
                self.blink = 1.0 - 0.97 * smoothstep(0.0, half, self.blink_elapsed)
            else:
                reopen = self.blink_duration - half
                self.blink = 0.03 + 0.97 * smoothstep(
                    half, half + reopen, self.blink_elapsed
                )

            if self.blink_elapsed >= self.blink_duration:
                self.blink = 1.0
                self.blinking = False
                self.next_blink = self.time + float(self.rng.uniform(3.2, 5.2))
        else:
            self.blink = 1.0


# ============================================================
# MAIN IMAGE RENDERER — ROTATING SPHERICAL EYEBALL
# ============================================================

def render(eye: Eye) -> np.ndarray:
    t = eye.time
    image = FRAME_BUFFER

    # Dark crimson atmosphere: a faint red halo and low-level film grain.
    radial = np.sqrt(PX * PX + (PY * 0.82) ** 2)
    eye_halo = np.exp(-((radial - 0.91) / 0.20) ** 2)
    slow_pulse = 0.94 + 0.06 * (0.5 + 0.5 * math.sin(t * 0.72))
    image[..., 0] = BG_RED + eye_halo * (0.012 * slow_pulse)
    image[..., 1] = BG_GREEN + eye_halo * 0.0008
    image[..., 2] = BG_BLUE + eye_halo * 0.0012

    # A slightly asymmetric upper/lower eyelid opening reads more like an eye.
    if eye.crocodile_mode:
        lid_shape = np.power(XEDGE, 0.84) * eye.blink
        upper_aperture = lid_shape * (0.465 - 0.012 * PX)
        lower_aperture = lid_shape * (0.405 + 0.010 * PX)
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
    yaw = eye.yaw + 0.0028 * math.sin(t * 1.7) + 0.0012 * math.sin(t * 3.9)
    pitch = eye.pitch + 0.0018 * math.sin(t * 1.35 + 0.7)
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

    fibers = (
        0.59
        + 0.22 * np.sin(angle * 36.0 + 0.35)
        + 0.12 * np.sin(angle * 63.0 - ir * 8.0)
    )
    fibers *= 0.86 + 0.14 * np.sin(ir * 39.0 + angle * 5.0)
    fibers = np.clip(fibers, 0.12, 1.0)

    iris_dome = np.clip(1.0 - ir * ir, 0.0, 1.0)
    iris_crypts = 0.5 + 0.5 * np.sin(angle * 12.0 + ir * 25.0)
    limbal = np.clip((ir - 0.79) / 0.21, 0.0, 1.0)
    collarette = np.exp(-((ir - 0.47) / 0.060) ** 2)
    radial_fibres = 0.5 + 0.5 * np.sin(angle * 53.0 + ir * 10.0)
    deep_grooves = np.power(np.clip(0.5 + 0.5 * np.sin(angle * 71.0 + ir * 13.0), 0.0, 1.0), 5.0)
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

    iris_shade = fibers * (0.24 + 0.76 * iris_dome)
    iris_shade *= 0.77 + 0.23 * iris_crypts
    iris_shade *= 0.73 + 0.27 * radial_fibres
    iris_shade *= 1.0 - 0.74 * limbal
    iris_shade *= 0.32 + 0.68 * iris_light
    iris_shade *= 0.80 + 0.20 * diffuse
    iris_shade *= 0.80 + 0.25 * collarette
    iris_shade *= 1.0 - 0.30 * deep_grooves

    # A dark collarette trough and raised radial ridges make the iris less flat.
    collarette_shadow = np.exp(-((ir - 0.49) / 0.030) ** 2)
    ridge_highlight = np.power(np.clip(radial_fibres, 0.0, 1.0), 7.0) * (0.18 + 0.20 * iris_light)
    iris_shade *= 1.0 - 0.16 * collarette_shadow
    iris_shade = np.clip(iris_shade + ridge_highlight * (1.0 - limbal), 0.0, 1.0)

    iris_pulse = 0.90 + 0.10 * (0.5 + 0.5 * math.sin(t * 1.15 + 0.25))
    iris_r = np.clip((0.19 + 0.73 * iris_shade) * iris_pulse, 0.0, 1.0)
    iris_g = 0.007 + iris_shade * 0.021
    iris_b = 0.014 + iris_shade * 0.027

    image[..., 0] = np.where(iris_mask, iris_r, image[..., 0])
    image[..., 1] = np.where(iris_mask, iris_g, image[..., 1])
    image[..., 2] = np.where(iris_mask, iris_b, image[..., 2])

    # Dark outer rim around the iris.
    limbal_rim = np.clip((ir - 0.925) / 0.075, 0.0, 1.0) * iris_mask
    image[..., 0] = image[..., 0] * (1.0 - limbal_rim * 0.88) + 0.012 * limbal_rim
    image[..., 1] *= 1.0 - limbal_rim * 0.92
    image[..., 2] *= 1.0 - limbal_rim * 0.88

    # ----------------------------------------------------------
    # PUPIL — round in human mode, vertical slit in crocodile mode
    # ----------------------------------------------------------
    if eye.crocodile_mode:
        slit_breath = 1.0 + 0.035 * math.sin(t * 0.62)
        slit_x = math.sin(IRIS_ANGLE * 0.115) * slit_breath
        slit_y = math.sin(IRIS_ANGLE * 0.72) * (1.0 + 0.018 * math.sin(t * 0.62 + 0.5))
        pupil_shape = np.sqrt(
            (local_x / slit_x) ** 2 + (local_y / slit_y) ** 2
        )
        pupil_edge = 1.0 + 0.012 * np.sin(angle * 5.0) + 0.006 * np.sin(angle * 9.0)
        pupil_mask = (pupil_shape < pupil_edge) & iris_mask
        pupil_depth = np.clip(1.0 - pupil_shape / pupil_edge, 0.0, 1.0)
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
    cornea_mask = (cornea_r2 < 1.0) & inside & BALL_MASK & (~pupil_mask)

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

    # A soft crease just above the upper lid deepens the socket without a graphic outline.
    upper_crease = np.exp(-((PY + upper_aperture + 0.075) / 0.060) ** 2)
    upper_crease *= (np.abs(PX) < 0.94).astype(np.float32) * 0.12
    image[..., 0] *= 1.0 - upper_crease * 0.55
    image[..., 1] *= 1.0 - upper_crease * 0.72
    image[..., 2] *= 1.0 - upper_crease * 0.68

    lower_distance = lower_edge_dist
    lower_sheen = np.exp(-(
        lower_distance / (lower_aperture * 0.26 + 0.010)
    ) ** 2) * 0.095
    lower_sheen *= sclera_visible.astype(np.float32)
    image[..., 0] = np.clip(image[..., 0] + lower_sheen, 0.0, 1.0)
    image[..., 1] = np.clip(image[..., 1] + lower_sheen, 0.0, 1.0)
    image[..., 2] = np.clip(image[..., 2] + lower_sheen, 0.0, 1.0)

    lid_line = inside & (edge_dist < 0.032)
    image[..., 0] = np.where(lid_line, 0.115, image[..., 0])
    image[..., 1] = np.where(lid_line, 0.004, image[..., 1])
    image[..., 2] = np.where(lid_line, 0.010, image[..., 2])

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

    # Occasional single horizontal signal tear.  It lasts only a few frames,
    # shifts a narrow strip and adds a dark-red edge; the eye remains legible.
    if eye.glitch_timer > 0.0 and eye.glitch_strength > 0.0:
        band_y = int((t * 37.0 + 23.0) % max(1, RH - 4))
        band_h = 2 if eye.glitch_strength < 0.55 else 3
        shift = max(1, int(round(eye.glitch_strength * 4.0)))
        image[band_y:band_y + band_h] = np.roll(
            image[band_y:band_y + band_h], shift, axis=1
        )
        band = image[band_y:band_y + band_h]
        band[..., 0] = np.clip(band[..., 0] + 0.045 * eye.glitch_strength, 0.0, 1.0)
        band[..., 1] *= 0.78
        band[..., 2] *= 0.82

    image *= 1.20
    np.clip(image, 0.0, 1.0, out=image)
    return image


# ============================================================
# ASCII CONVERTER
# ============================================================

def to_ascii(rgb: np.ndarray, crocodile_mode: bool = False) -> tuple[np.ndarray, np.ndarray]:
    small = rgb[:ROWS * BLOCK_H, :COLS * BLOCK_W]
    blocks = small.reshape(ROWS, BLOCK_H, COLS, BLOCK_W, 3).mean(axis=(1, 3))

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
    pygame.display.set_caption("CRIMSON // DEEP 3D HORROR EYE — NEUTRAL SCLERA")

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
            dt = min(clock.tick(FPS) / 1000.0, 0.05)

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    running = False
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 3:
                    eye.crocodile_mode = not eye.crocodile_mode
                    pygame.display.set_caption(
                        "CRIMSON // CROCODILE HORROR EYE"
                        if eye.crocodile_mode
                        else "CRIMSON // DEEP 3D HORROR EYE"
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
