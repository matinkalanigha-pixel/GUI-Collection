#!/usr/bin/env python3
"""
metro.py — ASCII subway platform in a pygame window.
Inspired by @ascii.terminal.dreams  |  epilogue: dismissal

A train arrives on the right track, stops, opens its doors, passengers board,
the doors close and the train leaves. The cycle then starts again.

Runs on old laptops:
  * time comes from the wall clock, so the animation speed does not depend on FPS
  * glyphs are rendered once and cached
  * only non-empty cells are blitted
"""

import sys
import time
import datetime
import numpy as np
import pygame

# ──────────────────────────────────────────────────────────────
# Settings
# ──────────────────────────────────────────────────────────────
COLS, ROWS = 110, 52              # scene grid (frame is ~1.13:1)
CW, CH = 8, 15                  # cell size in pixels
HUD_H = 34                       # header height
W = COLS * CW
H = HUD_H + ROWS * CH
FPS = 30
CYCLE = 17.0                     # full loop: arrive, stop, leave, empty platform                     # seconds for one full train visit
BPM = 136
BEAT = 60.0 / BPM

VX, VY = COLS * 0.66, ROWS * 0.44   # vanishing point, as in the reference frame
FOCAL = 60.0                       # cells per unit at depth 1

BG = (5, 8, 13)

# World layout (camera at origin)
FLOOR_Y = -1.6                   # track bed
PLATFORM_Y = -1.35               # platform top
CEILING_Y = 2.2
HALF_HALL = 3.6
CURB_X = -2.6                    # platform edge (yellow line)
TRAIN_X0, TRAIN_X1 = 0.6, 2.9    # train on the right-hand track
TRAIN_LEN = 26.0
DOOR_DZ = 8.0                    # door centre, relative to the train front
GATE_X = -HALF_HALL + 0.25      # platform door on the left wall
GATE_Z = 12.0
STOP_Z = 6.0                   # train stops close to the viewer
DOOR_Z = STOP_Z + DOOR_DZ      # fixed door position on the platform

PLATFORM, TRACK, CURB, CEILING, WALL_L, WALL_R, TRAIN_SIDE, TRAIN_FRONT = range(1, 9)


FONT_NAMES = "consolas,dejavusansmono,couriernew,monospace"


# ──────────────────────────────────────────────────────────────
# Timeline: everything that moves is a function of time in the cycle
# ──────────────────────────────────────────────────────────────
APPROACH_END = 4.6
ARRIVE_END = 5.6
DOORS_END = 6.4
BOARD_END = 12.0
CLOSE_END = 12.8
ALIGHT_START = 6.4           # passengers get off
BOARD_START = 7.6            # passengers get on
WAIT_X = -3.0               # platform, left of the curb
# (offset from the door, time they come through the platform door or None if already there)
PEOPLE = [(-4.5, None), (-2.0, None), (0.5, None), (3.0, None), (5.5, None),   # already waiting
          (-6.0, 1.0), (-3.5, 1.8), (7.0, 2.6), (-1.0, 3.4),                   # come in before the train
          (-5.0, 11.5), (-1.5, 12.3), (4.0, 13.1)]                             # come in after it left


def smooth(a, b, x):
    x = min(1.0, max(0.0, x))
    return a + (b - a) * x * x * (3 - 2 * x)


LAMP_Z = [4.0 + 8.0 * k for k in range(9)]   # fluorescent lamps along the ceiling
LAMP_Y = CEILING_Y - 0.1


def lamp_light(x, y, z):
    """Sum of the ceiling lamps' light at each surface point (3D distance falloff)."""
    light = np.full(x.shape, 0.15, dtype=np.float32)          # ambient
    for lz in LAMP_Z:
        d2 = x * x + (y - LAMP_Y) ** 2 + (z - lz) ** 2
        light += 1.9 / (1.0 + 0.30 * d2)
    return np.clip(light, 0.0, 1.9)


def train_state(t):
    """Return (train front z, door openness 0..1, sign text)."""
    if t < APPROACH_END:
        p = t / APPROACH_END
        zf = 62.0 - (62.0 - STOP_Z) * (1 - (1 - p) ** 2)
        return zf, 0.0, "NEXT TRAIN  2 BARS"
    if t < ARRIVE_END:
        return STOP_Z, 0.0, "NEXT TRAIN  1 BAR"
    if t < BOARD_END:
        door = smooth(0, 1, (t - ARRIVE_END) / (DOORS_END - ARRIVE_END))
        return STOP_Z, door, "DOORS OPEN"
    if t < CLOSE_END:
        door = 1.0 - smooth(0, 1, (t - BOARD_END) / (CLOSE_END - BOARD_END))
        return STOP_Z, door, "STAND CLEAR"
    # leave: the train slides past the viewer on the right, toward the camera
    dt = t - CLOSE_END
    zf = STOP_Z - 2.2 * dt * dt
    return zf, 0.0, "TRAIN DEPARTING"


def bar_beat(t):
    g = int(t / BEAT) + 4 * 30 + 1     # starts at bar 31, beat 2
    return g // 4 + 1, g % 4 + 1


# ──────────────────────────────────────────────────────────────
# Ray casting: nearest surface behind every character cell
# ──────────────────────────────────────────────────────────────
def cast(u, v, zf):
    t_best = np.full(u.shape, np.inf)
    sid = np.zeros(u.shape, dtype=np.int8)

    def take(ok, t, s):
        better = ok & (t > 0.05) & (t < t_best)
        t_best[better] = t[better]
        sid[better] = s

    with np.errstate(divide="ignore", invalid="ignore"):
        down = v < -1e-6
        up = v > 1e-6
        left = u < -1e-6
        right = u > 1e-6

        t_plat = (PLATFORM_Y) / v
        take(down & (t_plat * u < CURB_X), t_plat, PLATFORM)

        t_track = (FLOOR_Y) / v
        take(down & (t_track * u >= CURB_X), t_track, TRACK)

        t_curb = CURB_X / u
        y_curb = t_curb * v
        take(left & (y_curb >= FLOOR_Y) & (y_curb <= PLATFORM_Y), t_curb, CURB)

        take(up, CEILING_Y / v, CEILING)
        take(left, -HALF_HALL / u, WALL_L)
        take(right, HALF_HALL / u, WALL_R)

        t_side = TRAIN_X0 / u
        y_side = t_side * v
        take(
            right & (y_side >= FLOOR_Y) & (y_side <= CEILING_Y - 0.6)
            & (t_side >= zf) & (t_side <= zf + TRAIN_LEN),
            t_side, TRAIN_SIDE,
        )

        t_front = np.full(u.shape, zf)
        x_front = t_front * u
        y_front = t_front * v
        take(
            (x_front >= TRAIN_X0) & (x_front <= TRAIN_X1)
            & (y_front >= FLOOR_Y) & (y_front <= CEILING_Y - 0.6),
            t_front, TRAIN_FRONT,
        )

    return t_best, sid


# ──────────────────────────────────────────────────────────────
# Shading: surfaces → characters and colours
# ──────────────────────────────────────────────────────────────
def shade(u, v, t_hit, sid, zf, door):
    """Surfaces → characters and colours, textured like the reference frame."""
    x = t_hit * u
    y = t_hit * v
    z = t_hit

    ch = np.full(sid.shape, " ", dtype="<U1")
    col = np.zeros(sid.shape + (3,), dtype=np.float32)
    # Distant surfaces fade out; near ones stay bright.
    fog = np.clip(1.0 - (z - 2.0) / 45.0, 0.12, 1.0)

    def paint(mask, chars, rgb, k=1.0):
        if isinstance(chars, str):
            ch[mask] = chars
        else:
            ch[mask] = chars[mask]
        col[mask] = np.array(rgb, dtype=np.float32) * (fog[mask] * k)[:, None]

    # Platform: amber stripes near the camera, grey hatching further away
    m = sid == PLATFORM
    near = z < 14
    paint(m & near, np.where(np.floor(z * 1.2) % 2 == 0, "=", "%"), (230, 175, 45))
    paint(m & ~near, np.where((np.floor(x * 2) + np.floor(z)) % 2 == 0, "%", "&"),
          (115, 125, 150), 1.0)

    # Track bed: sparse dashes, steel rails
    m = sid == TRACK
    rail = (np.abs(x + 1.6) < 0.12) | (np.abs(x - 0.1) < 0.12)
    paint(m & rail, "#", (150, 160, 175))
    paint(m & ~rail, np.where(np.floor(z * 2.0) % 2 == 0, "-", " "), (60, 75, 105))

    # Platform edge: a bright yellow stripe running along the edge
    paint(sid == CURB, "=", (255, 210, 60), 1.4)
    edge_zone = (sid == PLATFORM) & (x > CURB_X - 0.45)
    paint(edge_zone, "/", (255, 200, 50), 1.3)

    # Ceiling: grey lamp bands (@) near the far end, dim dashes elsewhere
    m = sid == CEILING
    lamp = (np.mod(z, 8.0) < 1.0) | (z > 22)
    paint(m & lamp, "@", (190, 195, 205), 1.2)
    paint(m & ~lamp, np.where(np.floor(x * 3) % 2 == 0, "-", "'"), (60, 80, 120))

    # Left wall: blue diagonal dashes converging to the vanishing point
    paint(sid == WALL_L, np.where(np.floor((y + z) * 2) % 2 == 0, "/", "-"),
          (75, 115, 185))
    gate = (sid == WALL_L) & (np.abs(z - GATE_Z) < 0.9) & (y > PLATFORM_Y) & (y < 1.1)
    gate_frame = gate & ((np.abs(np.abs(z - GATE_Z) - 0.9) < 0.12) | (y > 1.05))
    paint(gate, "#", (95, 100, 118))
    paint(gate_frame, "|", (190, 200, 215), 1.3)

    # Right wall / far tunnel: blue slashes and verticals
    paint(sid == WALL_R, np.where(np.floor(z * 1.5) % 3 == 0, "|", "\\"),
          (60, 95, 165))

    # Train: grey body, blue windows, red and yellow stripes, sliding doors
    m = sid == TRAIN_SIDE
    dz = z - (zf + DOOR_DZ)
    in_door = np.abs(dz) <= 1.8
    gap = 1.8 * door
    panel = in_door & (np.abs(dz) >= gap)
    interior = in_door & (np.abs(dz) < gap)

    paint(m, "#", (120, 130, 150))
    windows = m & ~in_door & (y > -0.2) & (y < 0.7) & (np.mod(z - zf, 3.0) < 2.2)
    paint(windows, "0", (95, 160, 205))
    paint(m & (y < -1.25), "#", (55, 58, 66))                 # dark skirt
    paint(m & (np.abs(y + 1.0) < 0.07), "=", (210, 35, 35))  # red stripe
    paint(m & (np.abs(y + 0.8) < 0.05), "=", (245, 180, 30)) # yellow stripe
    paint(m & (y > 1.25), "=", (170, 180, 200))              # roof edge
    paint(m & (np.abs(y + 0.6) < 0.08), "=", (210, 35, 35))
    paint(m & (np.abs(y + 0.35) < 0.08), "=", (245, 180, 30))
    paint(m & panel & (y > -1.5) & (y < 0.9), "#", (150, 160, 175))
    shade_v = 0.6 + 0.5 * np.clip((y + 1.6) / 2.6, 0, 1)
    col[m] = col[m] * shade_v[m][:, None]
    frame = m & in_door & (np.abs(np.abs(dz) - 1.8) < 0.09)
    paint(frame, "|", (255, 220, 120), 1.3)
    paint(m & interior, "%", (255, 190, 90), 1.2)
    paint(m & (y > 0.92) & (y < 1.12) & (np.abs(dz) < 2.2), "=", (255, 200, 80), 1.5)

    # Ceiling lamps: warm fluorescent light, weaker in the distance
    L = lamp_light(x, y, z)
    warm = np.array([255, 246, 220], dtype=np.float32) / 255.0
    scene_lit = (sid > 0)
    factor = L[scene_lit][:, None] * (0.55 + 0.45 * warm)[None, :]
    col[scene_lit] = np.clip(col[scene_lit] * factor, 0, 255)

    # Headlight spill: light falls off with the real 3D distance to the train front
    hx, hy, hz = 1.75, -0.75, zf
    d2 = (x - hx) ** 2 + (y - hy) ** 2 + (z - hz) ** 2
    spill = 1.0 / (1.0 + 0.25 * d2)
    lit_mask = (sid == PLATFORM) | (sid == TRACK) | (sid == CURB) | (sid == CEILING)
    col[lit_mask] = np.clip(
        col[lit_mask] * (0.45 + 0.9 * spill[lit_mask])[:, None]
        + np.array([255, 190, 90], dtype=np.float32) * (0.5 * spill[lit_mask])[:, None],
        0, 255)

    # Train front: grey face with a bright headlight
    m = sid == TRAIN_FRONT
    paint(m, "#", (150, 160, 175))
    head = m & (np.abs(x - 1.75) < 0.35) & (y > -0.9) & (y < -0.6)
    paint(head, "@", (255, 245, 190), 1.8)
    halo = m & (np.abs(x - 1.75) < 0.9) & (y > -1.2) & (y < -0.3) & ~head
    paint(halo, "o", (255, 220, 140), 1.1)

    return ch, np.clip(col, 0, 255).astype(np.uint8)


# ──────────────────────────────────────────────────────────────
# Passengers
# ──────────────────────────────────────────────────────────────
def project(x, y, z):
    if z <= 0.2:
        return None
    return VX + FOCAL * x / z, VY - FOCAL * y / z


def person_points(t, zf):
    """(x, z) of every visible person at time t. People stand still on the
    platform, walk in through the platform door, board, and get off."""
    pts = []
    for i, (off, enter) in enumerate(PEOPLE):
        z_stand = DOOR_Z + off
        bs = BOARD_START + 0.3 * i                  # time this person boards
        sway = 0.04 * np.sin(t * 2.0 + i)
        if enter is not None and enter <= t < enter + 2.5:
            p = (t - enter) / 2.5
            pts.append((GATE_X + (WAIT_X - GATE_X) * p, GATE_Z + (z_stand - GATE_Z) * p))
            continue
        if enter is None:
            stands = t < bs
            standing_from = 0.0
        elif enter > bs:
            # arrived after the last train left: waits until the next train
            stands = (t >= enter + 2.5) or (t < bs)
        else:
            stands = (enter + 2.5 <= t < bs)
        if stands:
            pts.append((WAIT_X + sway, z_stand))
        elif bs <= t < bs + 2.2:
            p = (t - bs) / 2.2
            pts.append((WAIT_X + (TRAIN_X0 - WAIT_X) * p, z_stand + (DOOR_Z - z_stand) * p))
    # people getting off: out of the door, along the platform, out through the gate
    for j in range(2):
        start_t = ALIGHT_START + 0.5 * j
        if start_t <= t < start_t + 3.0:
            p = (t - start_t) / 3.0
            pts.append((TRAIN_X0 + (GATE_X - TRAIN_X0) * p,
                        DOOR_Z + 0.8 * j + (GATE_Z - DOOR_Z) * p))
    return pts


CLOTHES = [(90, 120, 170), (150, 150, 160), (60, 60, 70), (170, 120, 80), (110, 150, 120)]


def draw_person(ch, col, x, z, idx):
    """Draw a standing person: head, shoulders, arms, torso, legs."""
    head = project(x, PLATFORM_Y + 1.7, z)
    feet = project(x, PLATFORM_Y, z)
    if head is None or feet is None:
        return
    cx = int(round(head[0]))
    top = int(round(head[1]))
    bottom = int(round(feet[1]))
    h = bottom - top
    if h < 2:
        return
    w = max(1, int(round(FOCAL * 0.11 / z)))          # body width grows when close
    cloth = CLOTHES[idx % len(CLOTHES)]
    skin = (230, 205, 180)

    def put(row, dx, char, rgb):
        c = cx + dx
        if 0 <= c < COLS and 0 <= row < ROWS:
            ch[row, c] = char
            col[row, c] = rgb

    put(top, 0, "@" if h > 9 else "O", (40, 35, 30))   # hair
    for row in range(top + 1, top + max(2, int(h * 0.55))):                 # torso
        for dx in range(-w // 2, w // 2 + 1):
            put(row, dx, "#", cloth)
        put(row, -w // 2 - 1, "\\", cloth)                                  # arms
        put(row, w // 2 + 1, "/", cloth)
    for row in range(top + int(h * 0.55), bottom + 1):                      # legs
        put(row, -max(1, w // 4), "|", (70, 75, 90))
        put(row, max(1, w // 4), "|", (70, 75, 90))


def draw_passengers(ch, col, t, zf):
    for i, (x, z) in enumerate(person_points(t, zf)):
        draw_person(ch, col, x, z, i)


# ──────────────────────────────────────────────────────────────
# Scene
# ──────────────────────────────────────────────────────────────
_cols = np.arange(COLS) + 0.5
_rows = np.arange(ROWS) + 0.5
U, V = np.meshgrid((_cols - VX) / FOCAL, (VY - _rows) / FOCAL)   # constant rays


def write_text(ch, col, row, c0, text, rgb, opaque=False):
    """Write plain text into the character grid (it becomes part of the scene).
    opaque=True also clears the cells behind the spaces, so a sign has a solid background."""
    for i, letter in enumerate(text):
        c = c0 + i
        if 0 <= row < ROWS and 0 <= c < COLS:
            if letter != " ":
                ch[row, c] = letter
                col[row, c] = rgb
            elif opaque:
                ch[row, c] = " "
                col[row, c] = (6, 8, 12)


def write_at_world(ch, col, x, y, z, text, rgb, center=True):
    p = project(x, y, z)
    if p is None:
        return
    row = int(round(p[1]))
    c0 = int(round(p[0])) - (len(text) // 2 if center else 0)
    write_text(ch, col, row, c0, text, rgb)


def render_cctv(t, zf, door, clock_text, sign):
    """Top-down security-camera view of the whole platform, same character grid."""
    rows = np.arange(ROWS)
    cols = np.arange(COLS)
    C_, R_ = np.meshgrid(cols, rows)
    X = C_ / (COLS - 1) * (2 * HALF_HALL + 2.0) - (HALF_HALL + 1.0)
    Z = (1.0 - R_ / (ROWS - 1)) * 80.0 - 10.0

    ch = np.full((ROWS, COLS), ":", dtype="<U1")
    col = np.zeros((ROWS, COLS, 3), dtype=np.uint8)
    col[:] = (22, 30, 46)

    def paint(mask, c, rgb):
        ch[mask] = c if isinstance(c, str) else c[mask]
        col[mask] = rgb

    paint((X > -HALF_HALL) & (X < CURB_X), np.where((R_ + C_) % 2 == 0, "%", "&"), (165, 115, 40))
    paint(np.abs(X - CURB_X) < 0.14, "|", (255, 210, 60))
    paint((X > CURB_X) & (X < 1.2), "-", (50, 62, 90))
    paint((np.abs(X + 1.6) < 0.12) | (np.abs(X - 0.1) < 0.12), "#", (150, 160, 175))
    paint(np.abs(np.abs(X) - HALF_HALL) < 0.14, "|", (70, 100, 160))
    paint((np.abs(X + HALF_HALL - 0.25) < 0.3) & (np.abs(Z - GATE_Z) < 1.0), "D", (150, 155, 170))

    if zf < 72:
        train = (X >= TRAIN_X0) & (X <= TRAIN_X1) & (Z >= zf) & (Z <= zf + TRAIN_LEN)
        paint(train, "=", (120, 130, 150))
        paint(train & ((np.abs(X - TRAIN_X0) < 0.1) | (np.abs(X - TRAIN_X1) < 0.1)
                       | (np.abs(Z - zf) < 0.5) | (np.abs(Z - zf - TRAIN_LEN) < 0.5)), "#", (200, 210, 225))
        door_band = train & (np.abs(Z - (zf + DOOR_DZ)) < 1.8)
        paint(door_band, "D" if door > 0.3 else "#", (255, 190, 40) if door > 0.3 else (90, 95, 110))

    for x, z in person_points(t, zf):
        r = int(round((1.0 - (z + 10.0) / 80.0) * (ROWS - 1)))
        c = int(round((x + HALF_HALL + 1.0) / (2 * HALF_HALL + 2.0) * (COLS - 1)))
        if 1 <= r < ROWS - 1 and 0 <= c < COLS:
            ch[r, c] = "@"
            col[r, c] = (235, 235, 240)

    # frame and overlays, like a CCTV recording
    ch[0, :] = "-"; col[0, :] = (60, 70, 90)
    ch[-1, :] = "-"; col[-1, :] = (60, 70, 90)
    write_text(ch, col, 1, 2, "CAM 03  PLATFORM 1", (150, 200, 160), opaque=True)
    write_text(ch, col, 1, COLS - 9, "REC \u25cf", (230, 60, 60), opaque=True)
    write_text(ch, col, ROWS - 2, 2, clock_text, (110, 230, 140), opaque=True)
    write_text(ch, col, ROWS - 2, COLS - len(sign) - 3, sign, (255, 190, 40), opaque=True)
    if door > 0.3 and zf < 72:
        r_door = int(round((1.0 - (zf + DOOR_DZ + 10.0) / 80.0) * (ROWS - 1)))
        c_mid = int(round((TRAIN_X0 + TRAIN_X1) / 2 + HALF_HALL + 1.0) / (2 * HALF_HALL + 2.0) * (COLS - 1))
        write_text(ch, col, r_door, c_mid - 5, "DOOR OPEN", (255, 190, 40), opaque=True)
    return ch, col


def build_scene(t, clock_text="--:--:--"):
    zf, door, sign = train_state(t)
    t_hit, sid = cast(U, V, zf)
    t_hit = np.where(np.isfinite(t_hit), t_hit, 1e3)
    ch, col = shade(U, V, t_hit, sid, zf, door)
    draw_passengers(ch, col, t, zf)
    if t >= CLOSE_END:
        ch, col = render_cctv(t, zf, door, clock_text, sign)
        return ch, col, sign, zf, door

    # "DOOR OPEN" written on the train front, right where the door is
    if door > 0.3 and 0.5 < zf < 70:
        p = project(1.75, 1.35, zf)
        if p is not None:
            r0 = int(round(p[1]))
            c0 = int(round(p[0])) - 6
            box = ["+----------+", "| DOOR OPEN |", "+----------+"]
            for k, line in enumerate(box):
                write_text(ch, col, r0 - 1 + k, c0, line,
                           (255, 190, 40) if k == 1 else (140, 100, 30), opaque=True)

    # real-time clock written on the platform wall, same character grid
    write_at_world(ch, col, -HALF_HALL + 0.02, 0.55, 22.0, "[" + clock_text + "]", (110, 230, 140))
    return ch, col, sign, zf, door


# ──────────────────────────────────────────────────────────────
# Glyph cache
# ──────────────────────────────────────────────────────────────
class GlyphCache:
    """Each (character, colour) pair is rendered once. Colours are quantised
    to 32 levels per channel so the cache stays small."""

    def __init__(self, font):
        self.font = font
        self.cache = {}

    def get(self, char, r, g, b):
        key = (char, r >> 3, g >> 3, b >> 3)
        surf = self.cache.get(key)
        if surf is None:
            colour = ((key[1] << 3) | 4, (key[2] << 3) | 4, (key[3] << 3) | 4)
            surf = self.font.render(char, True, colour)
            self.cache[key] = surf
        return surf


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────
def main():
    pygame.init()
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("ASCII Terminal Dreams — Subway  |  epilogue: dismissal")
    clock = pygame.time.Clock()

    glyph_font = pygame.font.SysFont(FONT_NAMES, CH - 2)
    hud_font = pygame.font.SysFont(FONT_NAMES, 17, bold=True)
    sign_font = pygame.font.SysFont(FONT_NAMES, 17, bold=True)
    glyphs = GlyphCache(glyph_font)
    label_font = pygame.font.SysFont(FONT_NAMES, 14, bold=True)
    clock_font = pygame.font.SysFont(FONT_NAMES, 15, bold=True)

    start = time.perf_counter()
    running = True

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and event.key in (pygame.K_ESCAPE, pygame.K_q):
                running = False

        t = (time.perf_counter() - start) % CYCLE
        now = datetime.datetime.now().strftime("%H:%M:%S")
        ch, col, sign, zf, door = build_scene(t, now)

        screen.fill(BG)

        bar, beat = bar_beat(t)
        header = f"{BPM} bpm   bar {bar}   beat {beat}"
        screen.blit(hud_font.render(header, True, (190, 196, 208)), (14, 7))
        tag = hud_font.render("@ascii.terminal.dreams", True, (205, 210, 220))
        screen.blit(tag, (W - 12 - tag.get_width(), 8))

        rows, cols = np.nonzero(ch != " ")
        chars = ch[rows, cols]
        colours = col[rows, cols]
        blit = screen.blit
        get = glyphs.get
        for k in range(len(rows)):
            rr, gg, bb = colours[k]
            blit(get(chars[k], int(rr), int(gg), int(bb)),
                 (int(cols[k]) * CW + 1, HUD_H + int(rows[k]) * CH))

        # status text, plain, in the header
        st = sign_font.render(sign, True, (255, 190, 40))
        screen.blit(st, (W // 2 - st.get_width() // 2, 8))

        pygame.display.flip()
        clock.tick(FPS)

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()
