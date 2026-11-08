"""What the simulator tests (test_smoke.py, test_results.py) share: the staged app, a card
holding it, and a simulator over that card.

The simulator and its Python client come from the PicoDeck firmware checkout named by
$PICODECK, which `make test-sim` sets to the Makefile's default. Without it, or without a
simulator there, those tests skip and say why. test_world.py uses none of this.

The app runs under Unicorn in the simulator, slowly, so a run there is a few frames
(dev.json's frames_limit). The simulator proves the app's logic, never its colour or timing:
those are the device's.
"""
import fcntl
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


def _stage():
    """`make -s stage`: (exit status, what it printed)."""
    out = subprocess.run(["make", "-s", "stage"], cwd=ROOT, capture_output=True, text=True)
    return out.returncode, out.stdout + out.stderr


@pytest.fixture(scope="session")
def staged(simulator, request, tmp_path_factory):
    """The app as it is installed: main.elf, app.json and world.bin. (Only with a simulator to
    run it in.)

    Staged once per test session. `make stage` deletes build/stage/meander and builds it again,
    so under pytest-xdist (`pytest -n N`) a worker staging while another copies the stage onto
    its card would race. Each xdist worker is its own process with its own session fixtures, so
    the workers take an exclusive lock (fcntl) on a file in the session's shared temporary
    directory (the workers' base directories' parent, unique to the run); the first stages and
    records its result there, and the rest wait on the lock, read that result and never stage
    again, so build/stage/meander is never rebuilt while a test reads it. Without xdist this is
    simply one `make stage`."""
    if not hasattr(request.config, "workerinput"):  # not an xdist worker: one process
        rc, text = _stage()
    else:
        shared = tmp_path_factory.getbasetemp().parent
        with open(shared / "meander-stage.lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)  # released when the file closes
            done = shared / "meander-staged.json"
            if not done.exists():
                rc, text = _stage()
                done.write_text(json.dumps({"rc": rc, "out": text}))
            result = json.loads(done.read_text())
            rc, text = result["rc"], result["out"]
    assert rc == 0, text
    return STAGE


@pytest.fixture
def card(tmp_path, staged):
    """card(world=True, dev=None, files=None): a card holding only Meander, in a temp dir (never
    the simulator's own card), with dev.json in the app's data folder when `dev` is given, and
    `files` ({path on the card: local file}) copied on. The staged app's own music.qoa (make stage
    copies data/music.qoa in) is left off, so a test's music is only what it puts on the card."""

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
