#!/usr/bin/env python3
"""PixelLab's API (v2) for Meander's sprites and tiles. Every paid call reads the balance before
and after, saves what came back under assets/src/pixellab/, and logs the call whatever came of it (a failure
after the charge too): a JSON line in assets/src/pixellab/log.jsonl and an entry in
assets/prompts.md (prompt, settings, files, cost). The world build never calls this: it reads the
saved PNGs.

    pixellab_gen.py balance
    pixellab_gen.py pixen NAME --desc TEXT --size WxH [--view side] [--outline lineless]
                    [--detail "highly detailed"] [--no-bg] [--seed N]
    pixellab_gen.py pro   NAME --desc TEXT --size WxH [--no-bg] [--seed N] [--style PNG]
    pixellab_gen.py resize NAME --src PNG --desc TEXT --size WxH [--view side] [--no-bg] [--seed N]

`pro` is generate-image-v2: one call returns a grid of candidates (16 at 51-64 px, 4 at
86-170 px), saved as NAME_00.png, NAME_01.png, ... Pitfalls from earlier use: say the view
("side" for anything seen standing; the default bakes a high top-down view), and ask for no
background on sprites. Not here: create-tiles-pro. Its results came back only as storage URLs
that refused this tool (HTTP 403), after the call was charged (assets/prompts.md); tiles are
made with `pro` instead.

Needs PIXELLAB_API_KEY in the environment; it is sent only in the Authorization header, never
printed or written anywhere.
"""
import argparse
import base64
import datetime
import io
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent.parent
API = "https://api.pixellab.ai/v2"
OUT = ROOT / "assets" / "src" / "pixellab"
LOG = OUT / "log.jsonl"
PROMPTS = ROOT / "assets" / "prompts.md"
POLL_S = 6
JOB_TIMEOUT_S = 15 * 60


def _key():
    key = os.environ.get("PIXELLAB_API_KEY")
    if not key:
        raise SystemExit("PIXELLAB_API_KEY is not set")
    return key


def _call(method, path, body=None, timeout=300):
    req = urllib.request.Request(
        API + path, method=method, data=None if body is None else json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {_key()}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise SystemExit(f"pixellab {method} {path}: HTTP {e.code}: {e.read().decode(errors='replace')[:800]}")


def balance():
    """Subscription generations left, and USD credits."""
    b = _call("GET", "/balance")
    return {"generations": b["subscription"]["generations"], "usd": b["credits"]["usd"],
            "plan": b["subscription"].get("plan")}


def _size(text):
    w, h = text.lower().split("x")
    return {"width": int(w), "height": int(h)}


def _b64_png(path):
    return {"type": "base64", "base64": base64.b64encode(Path(path).read_bytes()).decode(), "format": "png"}


def _save(name, blobs):
    """PNG bytes as NAME.png, or NAME_00.png ... when there are several. All checked as PNGs before
    any is written: only images go in assets/src, and a bad one leaves none."""
    OUT.mkdir(parents=True, exist_ok=True)
    for raw in blobs:
        Image.open(io.BytesIO(raw)).verify()
    paths = []
    for i, raw in enumerate(blobs):
        p = OUT / (f"{name}.png" if len(blobs) == 1 else f"{name}_{i:02d}.png")
        p.write_bytes(raw)
        paths.append(p)
    return paths


def _images_in(obj):
    """Every base64 image in a job's response, in order."""
    found = []
    if isinstance(obj, dict):
        if isinstance(obj.get("base64"), str) and len(obj["base64"]) > 100:
            found.append(base64.b64decode(obj["base64"]))
        else:
            for v in obj.values():
                found += _images_in(v)
    elif isinstance(obj, list):
        for v in obj:
            found += _images_in(v)
    return found


def _strip(obj):
    """A response with its image data left out, for the log."""
    if isinstance(obj, dict):
        return {k: ("<base64>" if k == "base64" else _strip(v)) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_strip(v) for v in obj]
    return obj


def _wait_job(job_id):
    t0 = time.time()
    while True:
        j = _call("GET", f"/background-jobs/{job_id}")
        status = j.get("status")
        if status == "completed":
            return j
        if status == "failed":
            raise SystemExit(f"job {job_id} failed: {json.dumps(_strip(j))[:800]}")
        if time.time() - t0 > JOB_TIMEOUT_S:
            raise SystemExit(f"job {job_id}: still {status} after {JOB_TIMEOUT_S} s")
        time.sleep(POLL_S)


def _log(kind, name, body, paths, usage, before, after, job=None, failure=None):
    """One attempt, whatever came of it: what was asked, what was saved, and the cost as PixelLab
    reports it, else as the balance moved, else unknown (the balance could not be read)."""
    entry = {
        "time": datetime.datetime.now().isoformat(timespec="seconds"),
        "endpoint": kind, "name": name,
        "request": _strip({k: v for k, v in body.items() if k not in ("style_image", "reference_image", "init_image")}),
        "files": [str(p.relative_to(ROOT)) for p in paths],
        "usage": usage, "generations_before": before["generations"],
        "generations_after": after["generations"] if after else None,
        "usd_before": before["usd"], "usd_after": after["usd"] if after else None,
    }
    if job:
        entry["job"] = job
    if failure:
        entry["failure"] = failure
    OUT.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as f:
        f.write(json.dumps(entry) + "\n")
    # The reported usage is the call's own; the balance can also move with another call's charge.
    spent = (usage or {}).get("generations")
    if spent is not None:
        cost = f"{spent:.2f} generations, as reported (`{json.dumps(usage)}`)"
    elif after:
        cost = f"{before['generations'] - after['generations']:.2f} generations by the balance (no usage reported)"
    else:
        cost = "charged or not, unknown: no usage reported and the balance could not be read after"
    if after:
        cost += (f"; balance {before['generations']:.2f} -> {after['generations']:.2f} generations, "
                 f"USD {before['usd']:.2f} -> {after['usd']:.2f}")
    PROMPTS.parent.mkdir(parents=True, exist_ok=True)
    new = not PROMPTS.exists()
    with PROMPTS.open("a") as f:
        if new:
            f.write("# Prompts and paid calls\n\nEvery call to a paid service, as made: the tools append here "
                    "(tools/assets/pixellab_gen.py, tools/assets/tripo_gen.py).\n")
        settings = {k: v for k, v in entry["request"].items() if k != "description"}
        f.write(f"\n## PixelLab {kind}: {name} ({entry['time']})\n\n")
        f.write(f"- Prompt: \"{body.get('description', '')}\"\n")
        f.write(f"- Settings: `{json.dumps(settings)}`\n")
        f.write(f"- Files: {', '.join('`' + p + '`' for p in entry['files']) or 'none'}\n")
        f.write(f"- Cost: {cost}\n")
        if failure:
            f.write(f"- Failed{f', job {job}' if job else ''}: {failure}\n")
    print(f"{name}: {len(paths)} image(s); {cost}")
    for p in paths:
        print("  ", p.relative_to(ROOT))


ENDPOINTS = {"pixen": "/create-image-pixen", "pixflux": "/create-image-pixflux", "resize": "/resize",
             "pro": "/generate-image-v2"}


def run(kind, name, body):
    """One paid call. Once the balance is read, the attempt is logged whatever happens (a failure
    after the charge included: a job that fails, a bad image), before the error, if any, goes on."""
    if kind not in ENDPOINTS:
        raise SystemExit(f"unknown kind {kind}")
    before = balance()
    paths, usage, job, failure = [], None, None, None
    try:
        r = _call("POST", ENDPOINTS[kind], body)
        usage = r.get("usage")
        if kind == "pro":
            job = r["background_job_id"]
            j = _wait_job(job)
            usage = j.get("usage") or usage
            blobs = _images_in(j.get("last_response"))
        else:
            blobs = _images_in(r.get("image"))
        if not blobs:
            raise SystemExit(f"{kind} {name}: no image in the response: {json.dumps(_strip(r))[:800]}")
        paths = _save(name, blobs)
    except BaseException as e:
        failure = f"{type(e).__name__}: {e}"[:400]
        raise
    finally:
        time.sleep(2)  # let the balance settle before reading what the call cost
        try:
            after = balance()
        except BaseException:
            after = None
        _log(kind, name, body, paths, usage, before, after, job, failure)
    return paths


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=("balance", "pixen", "pixflux", "pro", "resize"))
    ap.add_argument("name", nargs="?")
    ap.add_argument("--desc")
    ap.add_argument("--size")
    ap.add_argument("--view")
    ap.add_argument("--outline")
    ap.add_argument("--detail")
    ap.add_argument("--shading")
    ap.add_argument("--no-bg", action="store_true")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--style", help="pro: a style image (PNG)")
    ap.add_argument("--src", help="resize: the image to resize")
    a = ap.parse_args()
    if a.kind == "balance":
        print(json.dumps(balance()))
        return
    if not a.name or not a.desc or not a.size:
        ap.error("NAME, --desc and --size are needed")
    if (OUT / f"{a.name}.png").exists() or (OUT / f"{a.name}_00.png").exists():
        raise SystemExit(f"{a.name}: already generated; pick another name (assets/src is never overwritten)")
    size = _size(a.size) if "x" in a.size.lower() else None
    body = {"description": a.desc}
    if a.seed is not None:
        body["seed"] = a.seed
    if a.kind in ("pixen", "pixflux"):
        body["image_size"] = size
        for k in ("view", "outline", "detail") + (("shading",) if a.kind == "pixflux" else ()):
            if getattr(a, k):
                body[k] = getattr(a, k)
        body["no_background"] = a.no_bg
    elif a.kind == "pro":
        body["image_size"] = size
        body["no_background"] = a.no_bg
        if a.style:
            w, h = Image.open(a.style).size
            body["style_image"] = {"image": _b64_png(a.style), "size": {"width": w, "height": h}}
    elif a.kind == "resize":
        w, h = Image.open(a.src).size
        body.update(reference_image=_b64_png(a.src), reference_image_size={"width": w, "height": h},
                    target_size=size, no_background=a.no_bg)
        if a.view:
            body["view"] = a.view
    run(a.kind, a.name, body)


if __name__ == "__main__":
    sys.exit(main())
