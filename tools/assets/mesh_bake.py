#!/usr/bin/env python3
"""Bakes Tripo3D's rock models into what the world build places: each model reduced to a few
levels of detail, the first at most 300 triangles, its texture's colour baked into the vertices.

    mesh_bake.py [NAME ...]     (default: every rock in tools/assets/manifest.json)

For each rock in the manifest it reads the model (a GLB, untrusted data, read by trimesh as
geometry and a texture only), and writes assets/rocks/NAME.npz:
    lods            how many levels
    xyzK            n x 3 float32, metres of a model 1 m across at its widest (x or z), its base at
                    y 0 and centred on x, z 0; y is up
    normalK         n x 3 float32, unit vertex normals (area-weighted)
    albedoK         n x 3 float32, 0..1: the texture's colour around the vertex
    idxK            t x 3 uint16, counter-clockwise from outside
then updates the manifest's sha256 for the file. chunks.py scales, turns and lights the levels
where it places each rock, and gives them the rock tile (TEX_ROCK) as their texture.

Needs trimesh and fast-simplification (tools/requirements.txt). The world build does not: it reads
the .npz files, so a build needs neither this nor the models.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent.parent
MANIFEST = Path(__file__).resolve().parent / "manifest.json"
OUT = ROOT / "assets" / "rocks"
# Triangles per level: a rock's levels and a boulder's. The first is the brief's 300 at most.
LOD_TRIS = {"rock": (200, 64, 20), "boulder": (280, 90, 28)}
TEXTURE_SIDE = 256  # the texture is averaged down to this before it is sampled


def load_model(path):
    """The model's one mesh in its own frame, and its base colour texture as floats (or None)."""
    scene = trimesh.load(path, force="scene")
    meshes = []
    for node in scene.graph.nodes_geometry:
        transform, name = scene.graph[node]
        g = scene.geometry[name].copy()
        g.apply_transform(transform)
        meshes.append(g)
    if len(meshes) != 1:
        raise SystemExit(f"{path}: {len(meshes)} meshes, expected one")
    mesh = meshes[0]
    tex = None
    mat = getattr(mesh.visual, "material", None)
    img = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
    if img is not None:
        img = img.convert("RGB").resize((TEXTURE_SIDE, TEXTURE_SIDE), resample=4)  # box filter: an average
        tex = np.asarray(img, dtype=np.float32) / 255.0
    return mesh, tex


def vertex_albedo(mesh, tex):
    """Each dense vertex's colour: the averaged texture at its uv (glTF's v runs down the image)."""
    uv = getattr(mesh.visual, "uv", None)
    if tex is None or uv is None:
        raise SystemExit("the model has no base colour texture to bake")
    side = tex.shape[0]
    u = np.mod(uv[:, 0], 1.0) * side - 0.5
    v = np.mod(1.0 - uv[:, 1], 1.0) * side - 0.5
    x0, y0 = np.floor(u).astype(int), np.floor(v).astype(int)
    fx, fy = (u - x0)[:, None], (v - y0)[:, None]
    x1, y1 = (x0 + 1) % side, (y0 + 1) % side
    x0, y0 = x0 % side, y0 % side
    return ((tex[y0, x0] * (1 - fx) + tex[y0, x1] * fx) * (1 - fy) + (tex[y1, x0] * (1 - fx) + tex[y1, x1] * fx) * fy)


def normalise(mesh):
    """1 m across at its widest horizontally, base at y 0, centred on x and z."""
    v = mesh.vertices
    lo, hi = v.min(axis=0), v.max(axis=0)
    scale = 1.0 / max(hi[0] - lo[0], hi[2] - lo[2])
    centre = np.array([(lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2])
    mesh.vertices = (v - centre) * scale
    return mesh


def level(dense, albedo, tris):
    """One level of detail: the welded dense mesh reduced to `tris` triangles, each new vertex
    taking the mean colour of the dense vertices nearer to it than half its level's mean edge."""
    low = dense.simplify_quadric_decimation(face_count=tris)
    low.remove_unreferenced_vertices()
    low.fix_normals()  # one winding, outwards
    if len(low.faces) > tris:
        raise SystemExit(f"decimation gave {len(low.faces)} triangles for {tris}")
    edge = float(np.mean(low.edges_unique_length))
    tree = cKDTree(dense.vertices)
    near = tree.query_ball_point(low.vertices, r=0.5 * edge)
    nearest = tree.query(low.vertices)[1]
    col = np.array([albedo[n].mean(axis=0) if n else albedo[k] for n, k in zip(near, nearest)])
    xyz = low.vertices.copy()
    xyz[:, 1] -= xyz[:, 1].min()  # the base at y 0 again: decimation moves it
    return {
        "xyz": xyz.astype(np.float32),
        "normal": low.vertex_normals.astype(np.float32),
        "albedo": np.clip(col, 0, 1).astype(np.float32),
        "idx": low.faces.astype(np.uint16),
    }


def bake(rock):
    src = ROOT / rock["source"]["file"]
    mesh, tex = load_model(src)
    albedo = vertex_albedo(mesh, tex)
    # Weld the texture seams: the decimation needs one surface, and the colour stays per dense vertex.
    welded = trimesh.Trimesh(mesh.vertices, mesh.faces, process=False)
    welded.merge_vertices(merge_tex=True, merge_norm=True)
    inverse = welded.kdtree.query(mesh.vertices)[1]
    weld_albedo = np.zeros((len(welded.vertices), 3))
    np.add.at(weld_albedo, inverse, albedo)
    weld_albedo /= np.maximum(np.bincount(inverse, minlength=len(welded.vertices)), 1)[:, None]
    welded = normalise(welded)
    out = {"lods": np.int32(len(LOD_TRIS[rock["kind"]]))}
    for k, tris in enumerate(LOD_TRIS[rock["kind"]]):
        for key, arr in level(welded, weld_albedo, tris).items():
            out[f"{key}{k}"] = arr
    OUT.mkdir(parents=True, exist_ok=True)
    dst = OUT / f"{rock['name']}.npz"
    with open(dst, "wb") as f:
        np.savez(f, **out)
    counts = [int(out[f"idx{k}"].shape[0]) for k in range(int(out["lods"]))]
    hi = out["xyz0"].max(axis=0)
    print(f"{rock['name']}: {len(mesh.faces)} triangles -> {counts}, {hi[1]:.2f} m tall a metre across")
    return dst


def main():
    manifest = json.loads(MANIFEST.read_text())
    want = set(sys.argv[1:])
    for rock in manifest["rocks"]:
        if want and rock["name"] not in want:
            continue
        dst = bake(rock)
        rock["baked"] = {"file": str(dst.relative_to(ROOT)), "sha256": hashlib.sha256(dst.read_bytes()).hexdigest()}
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
