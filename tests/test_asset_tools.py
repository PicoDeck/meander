"""The paid-call tools, offline: every attempt that may have been charged is logged, whatever went
wrong after it, and Tripo3D's downloads are https only and capped. No service is called: the HTTP
layer is replaced, and the logs and files go to a temporary directory."""
import io
import json
import pathlib
import sys

import pytest
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools" / "assets"))

import pixellab_gen  # noqa: E402
import tripo_gen  # noqa: E402


def _png():
    buf = io.BytesIO()
    Image.new("RGBA", (4, 4), (10, 200, 30, 255)).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def pixellab(tmp_path, monkeypatch):
    monkeypatch.setattr(pixellab_gen, "ROOT", tmp_path)
    monkeypatch.setattr(pixellab_gen, "OUT", tmp_path / "assets" / "src" / "pixellab")
    monkeypatch.setattr(pixellab_gen, "LOG", tmp_path / "assets" / "src" / "pixellab" / "log.jsonl")
    monkeypatch.setattr(pixellab_gen, "PROMPTS", tmp_path / "assets" / "prompts.md")
    monkeypatch.setattr(pixellab_gen.time, "sleep", lambda s: None)
    balances = iter([{"generations": 100.0, "usd": 0.0, "plan": "t"}, {"generations": 90.0, "usd": 0.0, "plan": "t"}])
    monkeypatch.setattr(pixellab_gen, "balance", lambda: next(balances))
    return pixellab_gen


@pytest.fixture
def tripo(tmp_path, monkeypatch):
    monkeypatch.setattr(tripo_gen, "ROOT", tmp_path)
    monkeypatch.setattr(tripo_gen, "OUT", tmp_path / "assets" / "src" / "tripo")
    monkeypatch.setattr(tripo_gen, "LOG", tmp_path / "assets" / "src" / "tripo" / "log.jsonl")
    monkeypatch.setattr(tripo_gen, "PROMPTS", tmp_path / "assets" / "prompts.md")
    monkeypatch.setattr(tripo_gen.time, "sleep", lambda s: None)
    balances = iter([100.0, 80.0])
    monkeypatch.setattr(tripo_gen, "balance", lambda: next(balances))
    return tripo_gen


def _entries(log):
    return [json.loads(line) for line in log.read_text().splitlines()]


def test_pixellab_logs_a_job_that_fails_after_the_charge(pixellab, monkeypatch):
    monkeypatch.setattr(pixellab, "_call", lambda method, path, body=None: {"background_job_id": "j1", "usage": None})

    def fail(job):
        raise SystemExit("job j1 failed")

    monkeypatch.setattr(pixellab, "_wait_job", fail)
    with pytest.raises(SystemExit):
        pixellab.run("pro", "x", {"description": "a flower", "image_size": {"width": 48, "height": 64}})
    [e] = _entries(pixellab.LOG)
    assert e["name"] == "x" and e["job"] == "j1" and "job j1 failed" in e["failure"] and e["files"] == []
    assert e["generations_before"] == 100.0 and e["generations_after"] == 90.0
    text = pixellab.PROMPTS.read_text()
    assert "a flower" in text and "10.00 generations by the balance" in text and "Failed, job j1" in text


def test_pixellab_logs_a_bad_image_and_saves_none(pixellab, monkeypatch):
    good = {"base64": __import__("base64").b64encode(_png()).decode()}
    bad = {"base64": __import__("base64").b64encode(b"not a png" * 20).decode()}
    usage = {"type": "generations", "generations": 10.0}
    monkeypatch.setattr(pixellab, "_call", lambda method, path, body=None: {"background_job_id": "j2", "usage": usage})
    monkeypatch.setattr(pixellab, "_wait_job", lambda job: {"usage": usage, "last_response": {"images": [good, bad]}})
    with pytest.raises(Exception):
        pixellab.run("pro", "y", {"description": "a pine", "image_size": {"width": 64, "height": 128}})
    [e] = _entries(pixellab.LOG)
    assert e["usage"] == usage and e["failure"] and e["files"] == []
    assert not list(pixellab.OUT.glob("y*.png")), "a bad image left files behind"
    assert "10.00 generations, as reported" in pixellab.PROMPTS.read_text()


def test_pixellab_logs_a_success(pixellab, monkeypatch):
    usage = {"type": "generations", "generations": 1.0}
    img = {"base64": __import__("base64").b64encode(_png()).decode()}
    monkeypatch.setattr(pixellab, "_call", lambda method, path, body=None: {"image": img, "usage": usage})
    paths = pixellab.run("pixen", "z", {"description": "a tuft", "image_size": {"width": 32, "height": 32}})
    [e] = _entries(pixellab.LOG)
    assert len(paths) == 1 and paths[0].is_file() and "failure" not in e and e["files"] == ["assets/src/pixellab/z.png"]


def test_pixellab_logs_when_the_balance_cannot_be_read_after(pixellab, monkeypatch):
    calls = iter([{"generations": 100.0, "usd": 0.0}])

    def balance():
        try:
            return next(calls)
        except StopIteration:
            raise SystemExit("balance: HTTP 500") from None

    monkeypatch.setattr(pixellab, "balance", balance)

    def boom(method, path, body=None):
        raise SystemExit("pixellab POST: connection reset")

    monkeypatch.setattr(pixellab, "_call", boom)
    with pytest.raises(SystemExit):
        pixellab.run("pixen", "w", {"description": "a rock", "image_size": {"width": 32, "height": 32}})
    [e] = _entries(pixellab.LOG)
    assert e["generations_after"] is None and "connection reset" in e["failure"]
    assert "unknown" in pixellab.PROMPTS.read_text()


def _tripo_calls(model_url, preview_url=None):
    def call(method, path, body=None):
        if method == "POST":
            return {"task_id": "t1"}
        out = {"model_url": model_url}
        if preview_url:
            out["rendered_image_url"] = preview_url
        return {"status": "success", "output": out, "credits_consumed": 20.0}
    return call


def test_tripo_refuses_a_download_that_is_not_https(tripo, monkeypatch):
    monkeypatch.setattr(tripo, "_call", _tripo_calls("http://example.invalid/m.glb"))
    with pytest.raises(SystemExit, match="not https"):
        tripo.model("r", "a stone", None, 1, 1000)
    [e] = _entries(tripo.LOG)
    assert e["task_id"] == "t1" and e["credits_consumed"] == 20.0 and e["files"] == [] and "not https" in e["failure"]
    assert e["balance_before"] == 100.0 and e["balance_after"] == 80.0
    assert "20.00 credits" in tripo.PROMPTS.read_text() and "Failed, task t1" in tripo.PROMPTS.read_text()


class _Response:
    def __init__(self, data):
        self.data = data

    def read(self, n=-1):
        return self.data if n < 0 else self.data[:n]

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_tripo_caps_a_download_and_logs_a_failed_preview(tripo, monkeypatch):
    monkeypatch.setattr(tripo, "MAX_DOWNLOAD", 64)
    files = {"https://h/m.glb": b"glTF" + bytes(40), "https://h/p.png": b"\x89PNG" + bytes(100)}
    monkeypatch.setattr(tripo.urllib.request, "urlopen", lambda url, timeout=None: _Response(files[url]))
    monkeypatch.setattr(tripo, "_call", _tripo_calls("https://h/m.glb", "https://h/p.png"))
    with pytest.raises(SystemExit, match="over"):
        tripo.model("s", "a boulder", None, 2, 1000)
    [e] = _entries(tripo.LOG)
    # The model downloaded, the preview did not: nothing is written until both are in.
    assert e["files"] == [] and "over" in e["failure"] and e["credits_consumed"] == 20.0
    assert not list(tripo.OUT.glob("s*"))


def test_tripo_logs_a_success(tripo, monkeypatch):
    files = {"https://h/m.glb": b"glTF" + bytes(40), "https://h/p.png": b"\x89PNG" + bytes(10)}
    monkeypatch.setattr(tripo.urllib.request, "urlopen", lambda url, timeout=None: _Response(files[url]))
    monkeypatch.setattr(tripo, "_call", _tripo_calls("https://h/m.glb", "https://h/p.png"))
    tripo.model("u", "a rock", "grass", 3, 1000)
    [e] = _entries(tripo.LOG)
    assert e["files"] == ["assets/src/tripo/u.glb", "assets/src/tripo/u_preview.png"] and "failure" not in e


# ---- the launcher icon (Task 21) ----

import subprocess  # noqa: E402

ICON = ROOT / "data" / "icon.png"
BG = (12, 16, 48)


def test_icon_is_24x24_and_opaque():
    im = Image.open(ICON)
    assert im.size == (24, 24)
    assert im.mode == "RGB" or (im.mode == "RGBA" and min(im.getchannel("A").getdata()) == 255)


def test_icon_corners_are_the_launcher_background():
    im = Image.open(ICON).convert("RGB")
    for xy in ((0, 0), (23, 0), (0, 23), (23, 23)):
        assert im.getpixel(xy) == BG


def test_make_icon_reproduces_the_committed_icon(tmp_path):
    out = tmp_path / "icon.png"
    subprocess.run([sys.executable, str(ROOT / "tools" / "assets" / "make_icon.py"), "--out", str(out)], check=True)
    made, committed = Image.open(out).convert("RGB"), Image.open(ICON).convert("RGB")
    assert made.size == committed.size and made.tobytes() == committed.tobytes()


def test_stage_puts_the_icon_beside_main_elf():
    subprocess.run(["make", "stage"], cwd=ROOT, check=True, capture_output=True)
    stage = ROOT / "build" / "stage" / "meander"
    assert (stage / "main.elf").exists()
    assert (stage / "icon.png").read_bytes() == ICON.read_bytes()
