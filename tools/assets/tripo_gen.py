#!/usr/bin/env python3
"""Tripo3D's API (v3) for Meander's rocks: text to a textured model. Each call reads the balance
before and after, saves the model and its preview under assets/src/tripo/ (https only, and capped),
and logs the call whatever came of it (a failure after the charge too): a JSON line in
assets/src/tripo/log.jsonl and an entry in assets/prompts.md (prompt, settings, files, credits).
The world build never calls this: mesh_bake.py reads the saved models.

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
import urllib.parse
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
# The most a download may be: the models fetched were 1.1-1.4 MB.
MAX_DOWNLOAD = 64 << 20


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
    """A file the task links to, as bytes: written out, never opened here. Only over https, and no
    larger than MAX_DOWNLOAD."""
    if urllib.parse.urlparse(url).scheme != "https":
        raise SystemExit(f"tripo: refusing a download that is not https: {url.split('?', 1)[0][:120]}")
    with urllib.request.urlopen(url, timeout=300) as r:
        data = r.read(MAX_DOWNLOAD + 1)
    if len(data) > MAX_DOWNLOAD:
        raise SystemExit(f"tripo: a download over {MAX_DOWNLOAD // (1 << 20)} MB, refused")
    return data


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


def _log(name, prompt, body, task, t, files, before, after, failure):
    """One attempt, whatever came of it: what was asked, the task, what was saved, and the cost as
    the task reports it and as the balance moved (or that it is unknown)."""
    entry = {
        "time": datetime.datetime.now().isoformat(timespec="seconds"), "name": name, "task_id": task,
        "status": (t or {}).get("status"), "request": body, "files": [str(p.relative_to(ROOT)) for p in files],
        "credits_consumed": (t or {}).get("credits_consumed"), "balance_before": before, "balance_after": after,
    }
    if failure:
        entry["failure"] = failure
    OUT.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as f:
        f.write(json.dumps(entry) + "\n")
    if after is None:
        cost = f"unknown: the balance could not be read after the call (it was {before:.2f}); the task reports " \
               f"{entry['credits_consumed']}"
    else:
        cost = f"{before - after:.2f} credits ({before:.2f} -> {after:.2f}); the task reports {entry['credits_consumed']}"
    new = not PROMPTS.exists()
    with PROMPTS.open("a") as f:
        if new:
            f.write("# Prompts and paid calls\n\nEvery call to a paid service, as made: the tools append here "
                    "(tools/assets/pixellab_gen.py, tools/assets/tripo_gen.py).\n")
        settings = {k: v for k, v in body.items() if k != "prompt"}
        f.write(f"\n## Tripo3D text-to-model: {name} ({entry['time']})\n\n")
        f.write(f"- Prompt: \"{prompt}\"\n")
        f.write(f"- Settings: `{json.dumps(settings)}`\n")
        f.write(f"- Files: {', '.join('`' + p + '`' for p in entry['files']) or 'none'}\n")
        f.write(f"- Cost: {cost}\n")
        if failure:
            f.write(f"- Failed, task {task} ({entry['status']}): {failure}\n")
    print(f"{name}: {cost}")
    for p in files:
        print("  ", p.relative_to(ROOT))


def model(name, prompt, negative, seed, faces):
    """One text-to-model call. Once the balance is read, the attempt is logged whatever happens
    (a failure after the charge included), before the error, if any, goes on."""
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
    task, t, files, failure = None, None, [], None
    try:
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
        model_url = out.get("model_url")
        if not model_url:
            raise SystemExit(f"tripo task {task}: no model_url in {sorted(out)}")
        data = _download(model_url)
        preview = _download(out["rendered_image_url"]) if out.get("rendered_image_url") else None
        for suffix, blob in (("", data), ("_preview", preview)):
            if blob is not None:
                dst = OUT / f"{name}{suffix}{_ext(blob, '.bin')}"
                dst.write_bytes(blob)
                files.append(dst)
    except BaseException as e:
        failure = f"{type(e).__name__}: {e}"[:400]
        raise
    finally:
        time.sleep(2)
        try:
            after = balance()
        except BaseException:
            after = None
        _log(name, prompt, body, task, t, files, before, after, failure)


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
