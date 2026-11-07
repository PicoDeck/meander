#!/usr/bin/env python3
"""Tripo3D's API (v3) for Meander's rocks: text to a textured model. Each call reads the balance
before and after, saves the model and its preview under assets/src/tripo/, and logs the call: a
JSON line in assets/src/tripo/log.jsonl and an entry in assets/prompts.md (prompt, settings,
files, credits). The world build never calls this: mesh_bake.py reads the saved models.

    tripo_gen.py balance
    tripo_gen.py model NAME --prompt TEXT [--negative TEXT] [--seed N] [--faces 10000]

A model is the downloaded GLB as Tripo sent it: untrusted data. mesh_bake.py reads it with
trimesh, as geometry and a texture, and nothing in it is ever run.

Needs TRIPO3D_API_KEY in the environment; it is sent only in the Authorization header, never
printed or written anywhere.
"""
import argparse
import datetime
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
API = "https://openapi.tripo3d.ai/v3"
OUT = ROOT / "assets" / "src" / "tripo"
LOG = OUT / "log.jsonl"
PROMPTS = ROOT / "assets" / "prompts.md"
MODEL = "v3.1-20260211"
# The v3.5 texture model reads `delight`: the colour without the lighting of the reference image,
# as the world bakes its own sun into the vertices.
TEXTURE_VERSION = "v3.5-20260815"
POLL_S = 8
TASK_TIMEOUT_S = 20 * 60


def _key():
    key = os.environ.get("TRIPO3D_API_KEY")
    if not key:
        raise SystemExit("TRIPO3D_API_KEY is not set")
    return key


def _call(method, path, body=None):
    req = urllib.request.Request(
        API + path, method=method, data=None if body is None else json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {_key()}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            doc = json.load(r)
    except urllib.error.HTTPError as e:
        raise SystemExit(f"tripo {method} {path}: HTTP {e.code}: {e.read().decode(errors='replace')[:800]}")
    if doc.get("code") != 0:
        raise SystemExit(f"tripo {method} {path}: {json.dumps(doc)[:800]}")
    return doc["data"]


def balance():
    return float(_call("GET", "/account/balance")["balance"])


def _download(url):
    """A file the task links to, as bytes: written out, never opened here."""
    with urllib.request.urlopen(url, timeout=300) as r:
        return r.read()


def _ext(data, default):
    """The file's own type, by its first bytes (a preview's URL may say .webp of a PNG)."""
    if data.startswith(b"\x89PNG"):
        return ".png"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return ".webp"
    if data.startswith(b"\xff\xd8"):
        return ".jpg"
    if data.startswith(b"glTF"):
        return ".glb"
    return default


def model(name, prompt, negative, seed, faces):
    OUT.mkdir(parents=True, exist_ok=True)
    if any(OUT.glob(f"{name}.*")):
        raise SystemExit(f"{name}: already generated; pick another name (assets/src is never overwritten)")
    body = {"prompt": prompt, "model": MODEL, "texture": True, "pbr": False, "texture_quality": "standard",
            "texture_version": TEXTURE_VERSION, "delight": True, "face_limit": faces}
    if negative:
        body["negative_prompt"] = negative
    if seed is not None:
        body["model_seed"] = seed
        body["texture_seed"] = seed
    before = balance()
    task = _call("POST", "/generation/text-to-model", body)["task_id"]
    t0 = time.time()
    while True:
        t = _call("GET", f"/tasks/{task}")
        if t["status"] == "success":
            break
        if t["status"] in ("failed", "cancelled", "banned", "expired"):
            raise SystemExit(f"tripo task {task}: {t['status']}: {t.get('error_message')}")
        if time.time() - t0 > TASK_TIMEOUT_S:
            raise SystemExit(f"tripo task {task}: still {t['status']} after {TASK_TIMEOUT_S} s")
        time.sleep(POLL_S)
    out = t.get("output") or {}
    files = []
    model_url = out.get("model_url")
    if not model_url:
        raise SystemExit(f"tripo task {task}: no model_url in {sorted(out)}")
    data = _download(model_url)
    dst = OUT / f"{name}{_ext(data, '.bin')}"
    dst.write_bytes(data)
    files.append(dst)
    if out.get("rendered_image_url"):
        data = _download(out["rendered_image_url"])
        dst = OUT / f"{name}_preview{_ext(data, '.bin')}"
        dst.write_bytes(data)
        files.append(dst)
    time.sleep(2)
    after = balance()
    entry = {
        "time": datetime.datetime.now().isoformat(timespec="seconds"), "name": name, "task_id": task,
        "request": body, "files": [str(p.relative_to(ROOT)) for p in files],
        "credits_consumed": t.get("credits_consumed"), "balance_before": before, "balance_after": after,
    }
    with LOG.open("a") as f:
        f.write(json.dumps(entry) + "\n")
    new = not PROMPTS.exists()
    with PROMPTS.open("a") as f:
        if new:
            f.write("# Prompts and paid calls\n\nEvery call to a paid service, as made: the tools append here "
                    "(tools/assets/pixellab_gen.py, tools/assets/tripo_gen.py).\n")
        settings = {k: v for k, v in body.items() if k != "prompt"}
        f.write(f"\n## Tripo3D text-to-model: {name} ({entry['time']})\n\n")
        f.write(f"- Prompt: \"{prompt}\"\n")
        f.write(f"- Settings: `{json.dumps(settings)}`\n")
        f.write(f"- Files: {', '.join('`' + p + '`' for p in entry['files'])}\n")
        f.write(f"- Cost: {before - after:.2f} credits ({before:.2f} -> {after:.2f}); the task reports "
                f"{t.get('credits_consumed')}\n")
    print(f"{name}: {before - after:.2f} credits, {after:.2f} left")
    for p in files:
        print("  ", p.relative_to(ROOT))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=("balance", "model"))
    ap.add_argument("name", nargs="?")
    ap.add_argument("--prompt")
    ap.add_argument("--negative")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--faces", type=int, default=10000)
    a = ap.parse_args()
    if a.kind == "balance":
        print(json.dumps({"credits": balance()}))
        return
    if not a.name or not a.prompt:
        ap.error("NAME and --prompt are needed")
    model(a.name, a.prompt, a.negative, a.seed, a.faces)


if __name__ == "__main__":
    sys.exit(main())
