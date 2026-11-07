"""What the simulator tests (test_smoke.py, test_results.py) share: the staged app, a card
holding it, and a simulator over that card.

The simulator and its Python client come from the PicoDeck firmware checkout named by
$PICODECK, which `make test-sim` sets to the Makefile's default. Without it, or without a
simulator there, those tests skip and say why. test_world.py uses none of this.

The app runs under Unicorn in the simulator, slowly, so a run there is a few frames
(dev.json's frames_limit). The simulator proves the app's logic, never its colour or timing:
those are the device's.
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
STAGE = ROOT / "build" / "stage" / "meander"
APP_ID = "net.picodeck.meander"


@pytest.fixture(scope="session")
def simulator():
    """PicoDeck's simulator client class and binary, from $PICODECK."""
    root = os.environ.get("PICODECK")
    if not root:
        pytest.skip("PICODECK is not set: run make test-sim, or set it to a PicoDeck checkout")
    e2e = Path(root) / "tests" / "e2e"
    binary = Path(root) / "build_sim" / "picodeck_simulator"
    if not (e2e / "picodeck_simulator.py").is_file():
        pytest.skip(f"no PicoDeck checkout at {root}: set PICODECK to one")
    if not binary.is_file():
        pytest.skip(f"no simulator at {binary}: run make simulator in {root}")
    sys.path.insert(0, str(e2e))
    from picodeck_simulator import PicodeckSimulator
    return PicodeckSimulator, binary


@pytest.fixture(scope="session")
def staged(simulator):
    """The app as it is installed: main.elf, app.json and world.bin. (Only with a simulator to
    run it in.)"""
    out = subprocess.run(["make", "-s", "stage"], cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
    return STAGE


@pytest.fixture
def card(tmp_path, staged):
    """card(world=True, dev=None, files=None): a card holding only Meander, in a temp dir (never
    the simulator's own card), with dev.json in the app's data folder when `dev` is given, and
    `files` ({path on the card: local file}) copied on. The staged app's own music.qoa is left
    off (make stage copies it only when data/music.qoa is there), so a test's music is only what
    it puts on the card."""

    def make(world=True, dev=None, files=None):
        sd = tmp_path / "sd"
        for sub in ("apps", "data", "system/lib"):
            (sd / sub).mkdir(parents=True)
        shutil.copytree(staged, sd / "apps" / "meander", ignore=shutil.ignore_patterns("music.qoa"))
        if not world:
            (sd / "apps" / "meander" / "world.bin").unlink()
        if dev is not None:
            (sd / "data" / APP_ID).mkdir()
            (sd / "data" / APP_ID / "dev.json").write_text(json.dumps(dev))
        for dest, src in (files or {}).items():
            (sd / dest).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, sd / dest)
        return sd

    return make


@pytest.fixture
def start_sim(tmp_path, simulator):
    """start_sim(sd): a --test-mode simulator over the card, stopped and health-checked at the
    end of the test."""
    cls, binary = simulator
    sims = []

    def start(sd):
        sim = cls(binary_path=str(binary), sd_card_path=str(sd), headless=True, test_mode=True,
                  crash_log_path=str(tmp_path / "crash.log"))
        sim.start()
        sims.append(sim)
        return sim

    yield start
    for sim in sims:
        sim.stop()
        assert not sim.health_problems(), sim.health_problems()


def no_app_error(sd):
    """Nothing about Meander in the card's error.log."""
    log = sd / "system" / "error.log"
    text = log.read_text(errors="replace") if log.exists() else ""
    assert "meander" not in text.lower(), text
