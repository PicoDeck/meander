"""The camera: one shot through the storyboard's stops, a pure function of the frame number.

Each stop is a set of numbers along the river (how far along, how far to its side, how high, what
it aims at), and those numbers are what is interpolated, so the shot follows the river's bends
rather than cutting across them. Coordinates are the mockup's, z along the valley; the yaw and
pitch returned are the C API's: positive yaw turns left, positive pitch looks up, and the world
is drawn with z negated (build_world.py)."""
import math

import numpy as np
from scipy.ndimage import gaussian_filter

from terrain import CELL, river_x, sample

FRAMES = 1800
SEGMENT_FRAMES = 15
SCREEN = 320  # pixels, square
FOV_Y = math.radians(64.0)
FOCAL = 160.0 / math.tan(FOV_Y / 2)

# name, first frame, last frame
SECTIONS = (
    ("overlook", 0, 239),
    ("descent", 240, 509),
    ("river", 510, 929),
    ("pines", 930, 1199),
    ("meadow", 1200, 1499),
    ("flowers", 1500, 1799),
)

# frame, z, side offset, height, aim z, aim side offset, horizon row
STOPS = (
    (0, -60.0, 0.0, 46.0, 260.0, 0.0, 92.0),
    (360, 70.0, -6.0, 10.0, 330.0, 0.0, 118.0),
    (720, 205.0, -3.0, 3.2, 420.0, 0.0, 124.0),
    (1065, 395.0, -62.0, 7.0, 600.0, -20.0, 122.0),
    (1350, 455.0, -34.0, 3.0, 560.0, -30.0, 128.0),
    (1700, 462.0, -36.0, 0.95, 560.0, -30.0, 140.0),
    # Where the ending settles: 15 cm on, a little lower. The camera stops dead here. Each metre it
    # moves on is a metre the nearest flowers must stand back at stop 6 (chunks.NEAREST_DEPTH).
    (1799, 462.15, -36.02, 0.93, 560.0, -30.0, 140.2),
)

# The ground the camera's height is measured from is smoothed by this much (metres), so that it
# glides over the rolling land instead of tracing every bump.
GLIDE_SIGMA_M = 6.0


def _tangents(t, v):
    """Catmull-Rom's tangents for knots at uneven times, limited as Fritsch and Carlson do so that
    nothing overshoots a stop: the stops crowd together at the end of the shot, where plain
    Catmull-Rom would run past the last one and come back. Zero at a turning point. The first
    knot takes its one-sided slope, and the last is zero: the shot starts moving, and ends still."""
    h = np.diff(t)
    secant = np.diff(v) / h
    m = np.zeros_like(v)
    m[0] = secant[0]
    m[1:-1] = (v[2:] - v[:-2]) / (t[2:] - t[:-2])
    m[-1] = 0.0
    for i in range(len(secant)):
        for j in (i, i + 1):
            s = secant[i]
            if s == 0.0 or m[j] * s < 0.0:
                m[j] = 0.0
            elif abs(m[j]) > 3.0 * abs(s):
                m[j] = 3.0 * s
    return m


def _spline(t, v, frames):
    """Cubic Hermite through (t, v) with _tangents, at the given frames."""
    t = np.asarray(t, dtype=float)
    v = np.asarray(v, dtype=float)
    m = _tangents(t, v)
    i = np.clip(np.searchsorted(t, frames, side="right") - 1, 0, len(t) - 2)
    h = t[i + 1] - t[i]
    u = (frames - t[i]) / h
    u2, u3 = u * u, u * u * u
    return ((2 * u3 - 3 * u2 + 1) * v[i] + (u3 - 2 * u2 + u) * h * m[i]
            + (-2 * u3 + 3 * u2) * v[i + 1] + (u3 - u2) * h * m[i + 1])


def camera_axes(yaw, pitch):
    """The camera's right, up and back in the world, the columns of Ry(yaw) * Rx(pitch) as the C
    API builds it: arrays of n x 3 for arrays of n angles. Depth is -(d . back)."""
    cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    zero = np.zeros_like(cy)
    return (np.column_stack((cy, zero, -sy)), np.column_stack((sy * sp, cp, cy * sp)),
            np.column_stack((sy * cp, -sp, cy * cp)))


def frame_axes(frame):
    """One frame record's camera (worldfile.FRAME_DT, as the app reads it): eye, right, up, back."""
    right, up, back = camera_axes(np.array([float(frame["yaw"])]), np.array([float(frame["pitch"])]))
    return np.asarray(frame["eye"], dtype=float), right[0], up[0], back[0]


def pixel_rays(frame, sx, sy):
    """Directions from the eye through screen points (sx, sy), at depth 1."""
    _, right, up, back = frame_axes(frame)
    return (-back + right * ((np.asarray(sx) - SCREEN / 2) / FOCAL)[..., None]
            + up * ((SCREEN / 2 - np.asarray(sy)) / FOCAL)[..., None])


def _clip_convex(poly, planes):
    """Sutherland-Hodgman: what of a convex polygon lies where every plane(p) >= 0."""
    for plane in planes:
        out = []
        for i in range(len(poly)):
            a, b = poly[i], poly[(i + 1) % len(poly)]
            fa, fb = plane(a), plane(b)
            if fa >= 0:
                out.append(a)
            if (fa >= 0) != (fb >= 0):
                out.append(a + (b - a) * (fa / (fa - fb)))
        poly = out
        if len(poly) < 3:
            return []
    return poly


def screen_extent(frame, tris, znear):
    """The screen y extent (top, bottom) of triangles (t x 3 x 3, API space) seen from one frame: each
    cut at the near plane and the view's four sides, then projected. None when none is on screen."""
    eye, right, up, back = frame_axes(frame)
    d = np.asarray(tris, dtype=float) - eye
    v = np.stack((d @ right, d @ up, -(d @ back)), axis=-1)
    k = (SCREEN / 2) / FOCAL
    planes = (lambda p: p[..., 2] - znear, lambda p: k * p[..., 2] - p[..., 0], lambda p: k * p[..., 2] + p[..., 0],
              lambda p: k * p[..., 2] - p[..., 1], lambda p: k * p[..., 2] + p[..., 1])
    inside = np.stack([plane(v) >= 0 for plane in planes])  # planes x t x 3
    beyond = (~inside).all(axis=2).any(axis=0)
    whole = inside.all(axis=(0, 2))
    ys = [SCREEN / 2 - FOCAL * v[whole, :, 1].ravel() / v[whole, :, 2].ravel()]
    for tri in v[~beyond & ~whole]:
        poly = _clip_convex(list(tri), planes)
        if poly:
            ys.append(np.array([SCREEN / 2 - FOCAL * p[1] / p[2] for p in poly]))
    ys = np.concatenate(ys)
    return (float(ys.min()), float(ys.max())) if len(ys) else None


def build_path(terrain):
    """Per frame, as float64 arrays: x, y, z, yaw and pitch, and the aim point's x and z."""
    frames = np.arange(FRAMES, dtype=float)
    stops = np.array(STOPS, dtype=float)
    knots = stops[:, 0]

    glide = gaussian_filter(terrain.ground_map, GLIDE_SIGMA_M / CELL)
    # Height over the smoothed ground, chosen at each stop so that the stop is exactly as high
    # over the real ground as the storyboard's.
    stop_x = river_x(stops[:, 1]) + stops[:, 2]
    stop_y = terrain.ground(stop_x, stops[:, 1]) + stops[:, 3]
    over_glide = stop_y - sample(glide, stop_x, stops[:, 1])

    z = _spline(knots, stops[:, 1], frames)
    x = river_x(z) + _spline(knots, stops[:, 2], frames)
    y = sample(glide, x, z) + _spline(knots, over_glide, frames)

    aim_z = _spline(knots, stops[:, 4], frames)
    aim_x = river_x(aim_z) + _spline(knots, stops[:, 5], frames)
    # z is negated in the file, so the mockup's yaw (towards +x from +z) changes sign.
    yaw = -np.arctan2(aim_x - x, aim_z - z)
    pitch = np.arctan((_spline(knots, stops[:, 6], frames) - 160.0) / FOCAL)
    return {"x": x, "y": y, "z": z, "yaw": yaw, "pitch": pitch, "aim_x": aim_x, "aim_z": aim_z}
