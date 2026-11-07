"""Meander in PicoDeck's simulator: it loads world.bin and draws, and without it says so.

The app is staged as `make stage` builds it, on a card in a temp dir (never the simulator's
default card, which push-style staging can delete from). The simulator and its Python client
come from a PicoDeck firmware checkout: $PICODECK, by default the gfx3d worktree. The app runs
under Unicorn there, slowly, so a run here is three frames (dev.json's frames_limit).

The simulator proves the app's logic, never its colour or timing: those are the device's.
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PICODECK = Path(os.environ.get("PICODECK") or "/home/keith/Projects/PicoDeck/picodeck/.worktrees/gfx3d-tex")
E2E = PICODECK / "tests" / "e2e"
SIM = PICODECK / "build_sim" / "picodeck_simulator"
STAGE = ROOT / "build" / "stage" / "meander"
APP_ID = "net.picodeck.meander"

if not (E2E / "picodeck_simulator.py").is_file():
    pytest.skip(f"no PicoDeck checkout at {PICODECK}: set PICODECK to one", allow_module_level=True)
if not SIM.is_file():
    pytest.skip(f"no simulator at {SIM}: run make simulator in {PICODECK}", allow_module_level=True)

sys.path.insert(0, str(E2E))
from picodeck_simulator import PicodeckSimulator  # noqa: E402


@pytest.fixture(scope="session")
def staged():
    """The app as it is installed: main.elf, app.json and world.bin."""
    out = subprocess.run(["make", "-s", "stage"], cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
    return STAGE


def _card(tmp_path, staged, world=True, dev=None):
    """A card holding only Meander, and dev.json in its data folder if `dev` is given."""
    sd = tmp_path / "sd"
    for sub in ("apps", "data", "system/lib"):
        (sd / sub).mkdir(parents=True)
    shutil.copytree(staged, sd / "apps" / "meander")
    if not world:
        (sd / "apps" / "meander" / "world.bin").unlink()
    if dev is not None:
        (sd / "data" / APP_ID).mkdir()
        (sd / "data" / APP_ID / "dev.json").write_text(json.dumps(dev))
    return sd


@pytest.fixture
def start_sim(tmp_path):
    sims = []

    def start(sd):
        sim = PicodeckSimulator(binary_path=str(SIM), sd_card_path=str(sd), headless=True, test_mode=True,
                                crash_log_path=str(tmp_path / "crash.log"))
        sim.start()
        sims.append(sim)
        return sim

    yield start
    for sim in sims:
        sim.stop()
        assert not sim.health_problems(), sim.health_problems()


def _rows_mean(img, y0, y1):
    px = [img.getpixel((x, y)) for y in range(y0, y1) for x in range(0, img.width, 2)]
    return tuple(sum(p[i] for p in px) / len(px) for i in range(3))


def _no_app_error(sd):
    log = sd / "system" / "error.log"
    text = log.read_text(errors="replace") if log.exists() else ""
    assert "meander" not in text.lower(), text


def test_loads_and_draws(tmp_path, staged, start_sim):
    sd = _card(tmp_path, staged, dev={"frames_limit": 3})
    sim = start_sim(sd)
    sim.launch_app("meander")
    sim.wait_for_log(r"MEANDER end: 3 frames", timeout=60)
    # The last frame stays up until a key, so the screen is still the run's.
    time.sleep(1.0)
    assert sim.call("get_running_app")["running"], "the run did not hold its last frame"
    img = sim.screenshot_pil().convert("RGB")
    colours = img.getcolors(img.width * img.height)
    assert len(colours) > 200, "the screen is nearly one colour"
    r, g, b = _rows_mean(img, 0, 40)
    assert b > r and b > g, f"the top rows are not sky: {(r, g, b)}"
    r, g, b = _rows_mean(img, 280, 320)
    assert g > r and g > b, f"the bottom rows are not ground: {(r, g, b)}"

    sim.keypress("esc")
    out = sim.wait_for_exit(timeout=30)
    assert out["result"] == "returned", out
    _no_app_error(sd)


def test_missing_world_message(tmp_path, staged, start_sim):
    sd = _card(tmp_path, staged, world=False)
    sim = start_sim(sd)
    sim.launch_app("meander")
    text = sim.wait_for_log(r"MEANDER message: .*world\.bin", timeout=60)
    assert "/apps/meander/world.bin" in text, text

    img = sim.screenshot_pil().convert("RGB")
    count, _ = max(img.getcolors(img.width * img.height))
    assert count > 0.8 * img.width * img.height, "not a plain message screen"
    text_rows = [img.getpixel((x, y)) for y in range(100, 220) for x in range(img.width)]
    assert sum(1 for p in text_rows if min(p) > 200) > 100, "no light text on the message screen"

    time.sleep(1.0)  # it waits for a key, not a timer
    assert sim.call("get_running_app")["running"], "the app left without a key"
    sim.keypress("esc")
    out = sim.wait_for_exit(timeout=30)
    assert out["result"] == "returned", out
    _no_app_error(sd)
