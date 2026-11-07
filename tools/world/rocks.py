"""Rocks: Tripo3D's models, baked by tools/assets/mesh_bake.py into levels of detail
(assets/rocks/*.npz, a model 1 m across at its widest, its base at y 0), placed along the river's
banks and in its shallows. Each placed rock and level is a mesh of its own in world space, kind 3
(MESH_ROCK): the app draws every mesh at the origin. Rocks are cut at the water's plane and at the
ground under them, so nothing below either is drawn over the water or the land in front, as the
land is cut at the waterline. visibility.py lists them; build_world.py makes their meshes.

Coordinates are the mockup's (z along the valley) until a mesh is made, in the API's space."""
import functools
from dataclasses import dataclass

import numpy as np

import art
from art import rgb565
from chunks import MeshData, shift_uv
from terrain import SKY_COL, SUN, SUN_COL, river_x, sample
from worldfile import MESH_ROCK, TEX_ROCK

ROCK_COUNT = {"rock": 52, "boulder": 8}
ROCK_Z = (20.0, 380.0)  # along the valley: where the shot is low over the river (descent, river)
ROCK_WIDTH = {"rock": (0.7, 2.0), "boulder": (2.6, 4.0)}  # metres across, at the widest
ROCK_FROM_RIVER = {"rock": (5.5, 10.5), "boulder": (8.5, 15.0)}  # metres from the river's line
ROCK_CLEARANCE = 4.0  # metres from a rock's bounding sphere to the camera, at every frame
ROCK_SPACING = 1.5  # metres between two rocks' bounding circles on the ground
ROCK_SINK = 0.12  # of its height: a rock's base sits this far under the ground at its centre
ROCK_SLOPE_SINK = 0.3  # of its width, times the ground's slope: further down, so no side floats
ROCK_MAX_SLOPE = 0.6  # rise over run: no rock on a steeper part of the bank
ROCK_AFLOAT = 0.55  # of its height, at least, stands above the water: deeper, its base is not the bed
ROCK_BIAS = 0.5  # of its width: a rock sorts that much nearer, over the land it stands on
ROCK_TILT = 0.15  # radians, at most, off upright
ROCK_UV_REPEAT = 1.0  # metres of rock to a tile: the land's 4 m would be blocks this near
ROCK_ALBEDO_LUMA = 0.42  # a model's mean colour is scaled to this, the land's rock (terrain.py)
ROCK_GROUND_GRID = 5  # samples a side over a rock's footprint, for the ground's plane


@dataclass(frozen=True)
class Rock:
    model: str
    kind: str  # "rock" or "boulder"
    x: float  # mockup coordinates, as everything here until a mesh is made
    z: float
    width: float  # metres across at the widest
    yaw: float
    tilt: np.ndarray  # a small rotation off upright: 3 x 3
    base: float  # world y of the model's y 0
    ground: tuple  # the ground's plane under it: y = a + b x + c z (mockup x, z)
    height: float  # metres, as placed

    def bounds(self):
        """x0, x1, y0, y1, z0, z1: a box round its bounding circle, from the ground to its top."""
        r = self.width * 0.75
        lo = max(min(self.base + self.height * ROCK_SINK, self.base + self.height), 0.0)
        return (self.x - r, self.x + r, lo - 0.1, self.base + self.height, self.z - r, self.z + r)


@functools.cache
def rock_models():
    """{name: (kind, the levels as dicts of arrays)} for every rock in the manifest, read when first
    asked for."""
    out = {}
    for entry in art.manifest()["rocks"]:
        with np.load(art.ROOT / entry["baked"]["file"]) as z:
            levels = [{k: z[f"{k}{i}"] for k in ("xyz", "normal", "albedo", "idx")} for i in range(int(z["lods"]))]
        out[entry["name"]] = (entry["kind"], levels)
    return out


def _turn(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _ground_plane(terrain, x, z, r):
    """The plane y = a + b x + c z through the land under a footprint (the river's bed under the
    water), least squares, and its height at the footprint's centre."""
    u = np.linspace(-r, r, ROCK_GROUND_GRID)
    gx, gz = np.meshgrid(x + u, z + u)
    gx, gz = gx.ravel(), gz.ravel()
    gy = terrain.height_at(gx, gz)
    a, b, c = np.linalg.lstsq(np.column_stack((np.ones_like(gx), gx, gz)), gy, rcond=None)[0]
    return (float(a), float(b), float(c)), float(a + b * x + c * z)


def place_rocks(terrain, path, seed=93):
    """The rocks along the river, boulders first: each kind its count, at random along ROCK_Z, on
    either bank at its distance from the river's line, none nearer the camera's path than
    ROCK_CLEARANCE and none on another. Seeded: the same rocks every build."""
    rng = np.random.default_rng(seed)
    names = {kind: sorted(n for n, (k, _) in rock_models().items() if k == kind) for kind in ROCK_COUNT}
    eyes = np.column_stack((path["x"], path["y"], path["z"]))
    placed = []
    for kind in ("boulder", "rock"):
        made, tries = 0, 0
        while made < ROCK_COUNT[kind]:
            tries += 1
            if tries > 200 * ROCK_COUNT[kind]:
                raise SystemExit(f"place_rocks: room for only {made} of {ROCK_COUNT[kind]} {kind}s")
            z = float(rng.uniform(*ROCK_Z))
            x = float(river_x(z) + rng.choice((-1.0, 1.0)) * rng.uniform(*ROCK_FROM_RIVER[kind]))
            width = float(rng.uniform(*ROCK_WIDTH[kind]))
            model = names[kind][int(rng.integers(0, len(names[kind])))]
            yaw = float(rng.uniform(0, 2 * np.pi))
            axis = rng.normal(size=3) * np.array([1.0, 0.0, 1.0])
            angle = float(rng.uniform(0, ROCK_TILT))
            levels = rock_models()[model][1]
            height = float(levels[0]["xyz"][:, 1].max()) * width
            r = width * 0.75
            if any(np.hypot(x - o.x, z - o.z) < r + o.width * 0.75 + ROCK_SPACING for o in placed):
                continue
            plane, centre_y = _ground_plane(terrain, x, z, width * 0.5)
            slope = float(np.hypot(plane[1], plane[2]))
            if slope > ROCK_MAX_SLOPE:
                continue
            base = max(centre_y - ROCK_SINK * height - ROCK_SLOPE_SINK * width * slope, -(1.0 - ROCK_AFLOAT) * height)
            centre = np.array([x, base + height / 2, z])
            if np.linalg.norm(eyes - centre, axis=1).min() < np.hypot(r, height / 2) + ROCK_CLEARANCE:
                continue
            n = np.linalg.norm(axis)
            k = axis / n if n > 0 else np.array([1.0, 0.0, 0.0])
            kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
            tilt = np.eye(3) + np.sin(angle) * kx + (1 - np.cos(angle)) * kx @ kx
            placed.append(Rock(model, kind, x, z, width, yaw, tilt, base, plane, height))
            made += 1
    return placed


def _clip_above(xyz, attrs, idx, f):
    """The triangles' parts where f(xyz) >= 0, f linear; attrs (n x k) interpolated along the cut."""
    d = f(xyz)
    xyz, attrs = list(xyz), list(attrs)
    cuts, out = {}, []

    def cut(p, q):
        edge = (min(p, q), max(p, q))
        if edge not in cuts:
            t = d[edge[0]] / (d[edge[0]] - d[edge[1]])
            cuts[edge] = len(xyz)
            xyz.append(xyz[edge[0]] + (xyz[edge[1]] - xyz[edge[0]]) * t)
            attrs.append(attrs[edge[0]] + (attrs[edge[1]] - attrs[edge[0]]) * t)
        return cuts[edge]

    for tri in idx.tolist():
        above = [d[v] >= 0.0 for v in tri]
        if all(above):
            out.append(tri)
        elif any(above):
            poly = []
            for k in range(3):
                p, q = tri[k], tri[(k + 1) % 3]
                if above[k]:
                    poly.append(p)
                if above[k] != above[(k + 1) % 3]:
                    poly.append(cut(p, q))
            out.extend([poly[0], poly[i], poly[i + 1]] for i in range(1, len(poly) - 1))
    return np.array(xyz), np.array(attrs), np.array(out, dtype=np.int64).reshape(-1, 3)


def rock_mesh(terrain, rock, lod):
    """A placed rock at a level of detail, as a mesh in the API's space: the model scaled, tilted,
    turned and set on the ground, cut at the ground's plane and the water's, lit as the land is
    (the sun, its shadow at the rock, and the sky), and mapped with the rock tile three ways."""
    m = rock_models()[rock.model][1][lod]
    rot = _turn(rock.yaw) @ rock.tilt
    # The model's frame is right-handed with y up, as the API's: no flip, so its winding holds.
    p = (m["xyz"].astype(float) * rock.width) @ rot.T + np.array([rock.x, rock.base, -rock.z])
    nrm = m["normal"].astype(float) @ rot.T
    albedo = m["albedo"].astype(float)
    luma = (albedo @ np.array([0.30, 0.59, 0.11])).mean()
    albedo = albedo * (ROCK_ALBEDO_LUMA / max(luma, 1e-3))
    a, b, c = rock.ground
    attrs = np.column_stack((nrm, albedo))
    p, attrs, idx = _clip_above(p, attrs, m["idx"].astype(np.int64), lambda q: q[:, 1] - (a + b * q[:, 0] - c * q[:, 2]))
    if len(idx):
        p, attrs, idx = _clip_above(p, attrs, idx, lambda q: q[:, 1])
    if len(idx) == 0:
        return None
    p[:, 1] = np.maximum(p[:, 1], 0.0)  # a cut at the water is at 0 exactly, not a rounding below it
    nrm = attrs[:, :3] / np.maximum(np.linalg.norm(attrs[:, :3], axis=1, keepdims=True), 1e-9)
    albedo = attrs[:, 3:]
    # A vertex carries one uv: each triangle is mapped along its normal's largest axis, and a
    # vertex on triangles of two axes becomes two.
    tri_n = np.cross(p[idx[:, 1]] - p[idx[:, 0]], p[idx[:, 2]] - p[idx[:, 0]])
    axis = np.abs(tri_n).argmax(axis=1)
    keys = idx * 3 + axis[:, None]
    unique, inverse = np.unique(keys, return_inverse=True)
    vid, vaxis = unique // 3, unique % 3
    q = p[vid] / ROCK_UV_REPEAT
    uv = np.where((vaxis == 0)[:, None], q[:, [2, 1]], np.where((vaxis == 1)[:, None], q[:, [0, 2]], q[:, [0, 1]]))
    sun_api = SUN * np.array([1.0, 1.0, -1.0])
    n = nrm[vid]
    shade = float(sample(terrain.shadow, rock.x, rock.z))
    ndl = np.clip(n @ sun_api, 0, 1)[:, None]
    ao = (0.55 + 0.45 * np.clip(n[:, 1:2] * 0.5 + 0.5, 0, 1))
    col = albedo[vid] * (ndl * shade * SUN_COL + ao * SKY_COL)
    return MeshData(
        xyz=p[vid].astype(np.float32),
        uv=shift_uv(uv),
        color=rgb565(col),
        idx=inverse.reshape(idx.shape).astype(np.uint16),
        tex=np.full(len(idx), TEX_ROCK, dtype=np.uint8),
        flags=np.zeros(len(idx), dtype=np.uint8),
        kind=MESH_ROCK,
        level=lod,
        bias=-ROCK_BIAS * rock.width,
    )
