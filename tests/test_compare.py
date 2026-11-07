"""tools/compare.py and run_bench.py's median, on the host: no device.

The fixture, tests/fixtures/results.json, is a real results.json from a full run on the device
(firmware b6d6f68, 300 MHz). Each test derives what it needs from it. compare.py runs as the
command it is, so its exit status is the one a script would see.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
FIXTURE = ROOT / "tests" / "fixtures" / "results.json"

sys.path.insert(0, str(TOOLS))


def run_bench():
    """tools/run_bench.py as a module (imported here, so compare.py's tests run without it)."""
    import run_bench as module
    return module


def base():
    return json.loads(FIXTURE.read_text())


def section(data, name):
    return next(s for s in data["sections"] if s["name"] == name)


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))
    return path


def compare(*args):
    """compare.py's exit status and everything it printed."""
    out = subprocess.run([sys.executable, str(TOOLS / "compare.py"), *map(str, args)],
                         capture_output=True, text=True)
    return out.returncode, out.stdout + out.stderr


def pair(tmp_path, change_b=None, change_a=None):
    """A and B as files: the fixture, with change_a / change_b applied to a copy."""
    a, b = base(), base()
    if change_a:
        change_a(a)
    if change_b:
        change_b(b)
    return write(tmp_path / "a.json", a), write(tmp_path / "b.json", b)


# --- compare.py -------------------------------------------------------------------------------

def test_identical_exit0(tmp_path):
    a, b = pair(tmp_path)
    rc, out = compare(a, b)
    assert rc == 0, out
    for name in ("overall", "overlook", "descent", "river", "pines", "meadow", "flowers"):
        assert name in out


def test_slowdown_exit1(tmp_path):
    def slower(d):
        section(d, "flowers")["avg_fps"] = 7.4 * 0.9

    a, b = pair(tmp_path, slower)
    rc, out = compare(a, b)
    assert rc == 1, out
    assert "flowers" in out and "slowdown" in out.lower()


def test_slowdown_in_98_low_exit1(tmp_path):
    def slower(d):
        section(d, "river")["low98_fps"] = 6.7 * 0.9

    a, b = pair(tmp_path, slower)
    rc, out = compare(a, b)
    assert rc == 1, out


def test_overall_slowdown_exit1(tmp_path):
    def slower(d):
        d["overall"]["avg_fps"] = 8.4 * 0.9

    a, b = pair(tmp_path, slower)
    rc, out = compare(a, b)
    assert rc == 1, out


def test_speedup_exit0(tmp_path):
    def faster(d):
        section(d, "flowers")["avg_fps"] = 7.4 * 1.1
        d["overall"]["low98_fps"] = 6.9 * 1.1

    a, b = pair(tmp_path, faster)
    rc, out = compare(a, b)
    assert rc == 0, out


def test_threshold_option(tmp_path):
    def slower(d):
        section(d, "flowers")["avg_fps"] = 7.4 * 0.95

    a, b = pair(tmp_path, slower)
    assert compare(a, b, "--threshold", "6")[0] == 0
    assert compare(a, b, "--threshold", "4")[0] == 1


def test_interrupted_exit2(tmp_path):
    for side in ("a", "b"):
        def interrupted(d):
            d["interrupted"] = True

        a, b = pair(tmp_path / side, **{f"change_{side}": interrupted})
        rc, out = compare(a, b)
        assert rc == 2, out
        assert "interrupted" in out


def test_overflow_exit2(tmp_path):
    def overflow(d):
        d["overflow"] = 12

    a, b = pair(tmp_path, overflow)
    rc, out = compare(a, b)
    assert rc == 2, out
    assert "overflow" in out


def test_clock_mismatch_exit2(tmp_path):
    def clock(d):
        d["firmware"]["clock_khz"] = 250000

    a, b = pair(tmp_path, clock)
    rc, out = compare(a, b)
    assert rc == 2, out
    assert "clock" in out


def test_ignore_clock_flags_slowdown(tmp_path):
    def slower_clock(d):
        d["firmware"]["clock_khz"] = 250000
        for fig in [d["overall"], *d["sections"]]:
            fig["avg_fps"] = round(fig["avg_fps"] * 0.83, 1)
            fig["low98_fps"] = round(fig["low98_fps"] * 0.83, 1)

    a, b = pair(tmp_path, slower_clock)
    assert compare(a, b)[0] == 2
    rc, out = compare(a, b, "--ignore-clock")
    assert rc == 1, out
    assert "slowdown" in out.lower()


def test_ignore_clock_same_speed_exit0(tmp_path):
    def clock(d):
        d["firmware"]["clock_khz"] = 250000

    a, b = pair(tmp_path, clock)
    assert compare(a, b, "--ignore-clock")[0] == 0


def test_dev_exit2(tmp_path):
    def dev(d):
        d["dev"] = True

    a, b = pair(tmp_path, dev)
    rc, out = compare(a, b)
    assert rc == 2, out
    assert "dev" in out


@pytest.mark.parametrize("change", [
    lambda d: d.update(app_version="1.0.1"),
    lambda d: d.update(frames=900),
    lambda d: d.update(music=True),
    lambda d: d.update(low_power=True),
    lambda d: d["sections"].pop(),
], ids=["app_version", "frames", "music", "low_power", "sections"])
def test_not_comparable_exit2(tmp_path, change):
    a, b = pair(tmp_path, change)
    rc, out = compare(a, b)
    assert rc == 2, out


def test_music_on_both_exit0(tmp_path):
    def music(d):
        d["music"] = True

    a, b = pair(tmp_path, music, music)
    assert compare(a, b)[0] == 0


def test_low_power_on_a_exit2(tmp_path):
    def low(d):
        d["low_power"] = True

    a, b = pair(tmp_path, change_a=low)
    assert compare(a, b)[0] == 2


def test_not_comparable_wins_over_slowdown(tmp_path):
    def both(d):
        d["interrupted"] = True
        section(d, "flowers")["avg_fps"] = 7.4 * 0.5

    a, b = pair(tmp_path, both)
    assert compare(a, b)[0] == 2


def test_fingerprint_change_exit1(tmp_path):
    def drawn(d):
        section(d, "river")["fingerprint"] = "deadbeef"

    a, b = pair(tmp_path, drawn)
    rc, out = compare(a, b)
    assert rc == 1, out
    assert "fingerprint" in out.lower() and "river" in out
    # The figures still print.
    assert "meadow" in out and "flowers" in out
    rc, out = compare(a, b, "--ignore-fingerprints")
    assert rc == 0, out


def test_null_battery(tmp_path):
    def unread(d):
        d["battery_pct"] = None

    a, b = pair(tmp_path, unread)
    rc, out = compare(a, b)
    assert rc == 0, out
    a, b = pair(tmp_path, unread, unread)
    rc, out = compare(a, b)
    assert rc == 0, out


def test_unreadable_exit2(tmp_path):
    a = write(tmp_path / "a.json", base())
    bad = tmp_path / "b.json"
    bad.write_text("{not json")
    assert compare(a, bad)[0] == 2
    assert compare(a, tmp_path / "missing.json")[0] == 2
    no_sections = base()
    del no_sections["sections"]
    assert compare(a, write(tmp_path / "c.json", no_sections))[0] == 2


def test_run_directory(tmp_path):
    """A directory means its median.json if it has one, else its results.json."""
    slow = base()
    section(slow, "flowers")["avg_fps"] = 7.4 * 0.8
    a = write(tmp_path / "a.json", base())
    run = tmp_path / "run-1"
    write(run / "results.json", slow)
    assert compare(a, run)[0] == 1
    bench = tmp_path / "bench"
    write(bench / "results.json", slow)
    write(bench / "median.json", dict(base(), median_of=5, trustworthy=True, problems=[]))
    assert compare(a, bench)[0] == 0


def test_untrustworthy_median_exit2(tmp_path):
    a = write(tmp_path / "a.json", base())
    m = write(tmp_path / "median.json",
              dict(base(), median_of=5, trustworthy=False,
                   problems=["runs disagree on sections[river].fingerprint"]))
    rc, out = compare(a, m)
    assert rc == 2, out
    assert "river" in out


# --- run_bench.py's median and its directory layout ------------------------------------------

def runs_with(changes):
    """One results dict per change, each the fixture with its change applied."""
    out = []
    for change in changes:
        d = base()
        change(d)
        out.append(d)
    return out


def test_median_of_every_figure():
    def fig(avg, run_ms, battery, overflow, tris):
        def change(d):
            section(d, "flowers")["avg_fps"] = avg
            d["run_ms"] = run_ms
            d["battery_pct"] = battery
            d["overflow"] = overflow
            section(d, "river")["tris_avg"] = tris
            d["stages_avg_ms"]["raster"] = avg * 10
        return change

    runs = runs_with([fig(7.3, 214300, 100, 0, 1875), fig(7.5, 214100, None, 0, 1876),
                      fig(7.4, 214200, 96, 0, 1875)])
    m, problems = run_bench().median_results(runs)
    assert problems == []
    assert section(m, "flowers")["avg_fps"] == 7.4
    assert m["run_ms"] == 214200
    assert m["battery_pct"] == 98            # the median of the runs that read it
    assert section(m, "river")["tris_avg"] == 1875
    assert m["stages_avg_ms"]["raster"] == 74.0
    assert m["overflow"] == 0
    # What the runs agree on is carried over.
    assert m["app_version"] == "1.0.0" and m["firmware"] == base()["firmware"]
    assert section(m, "river")["fingerprint"] == "7efbe4c0"
    assert section(m, "river")["first_frame"] == 510
    assert [s["name"] for s in m["sections"]] == [s["name"] for s in base()["sections"]]


def test_median_null_battery():
    def unread(d):
        d["battery_pct"] = None

    m, problems = run_bench().median_results(runs_with([unread, unread, unread]))
    assert m["battery_pct"] is None
    assert problems == []


def test_median_even_count():
    def avg(v):
        return lambda d: d["overall"].update(avg_fps=v)

    m, _ = run_bench().median_results(runs_with([avg(8.3), avg(8.4)]))
    assert m["overall"]["avg_fps"] == 8.35


def test_median_any_run_true():
    """interrupted, dev and low_power are true if any run's was; overflow is any run's most."""
    def bad(d):
        d["interrupted"] = True
        d["dev"] = True
        d["low_power"] = True
        d["overflow"] = 4

    m, problems = run_bench().median_results(runs_with([lambda d: None, bad, lambda d: None]))
    assert m["interrupted"] and m["dev"] and m["low_power"]
    assert m["overflow"] == 4
    assert any("interrupted" in p for p in problems)


def test_median_runs_disagree():
    def drawn(d):
        section(d, "river")["fingerprint"] = "deadbeef"

    def build(d):
        d["firmware"]["build"] = "1234567"

    m, problems = run_bench().median_results(runs_with([lambda d: None, drawn, lambda d: None]))
    assert any("river" in p and "fingerprint" in p for p in problems), problems
    m, problems = run_bench().median_results(runs_with([lambda d: None, build]))
    assert any("build" in p for p in problems), problems


def bench_dir(tmp_path, runs):
    """A run_bench.py output directory: runs is a list of (run.json, results dict or None)."""
    out = tmp_path / "bench"
    for n, (record, results) in enumerate(runs, 1):
        rdir = run_bench().run_dir(out, n)
        write(rdir / "run.json", dict({"run": n}, **record))
        if results is not None:
            write(rdir / "results.json", results)
    return out


DONE = {"outcome": "done", "clock_requested_khz": 300000, "underruns": 0}


def test_summarise_writes_median(tmp_path):
    out = bench_dir(tmp_path, [(DONE, base()), (DONE, base()), (dict(DONE, underruns=0), base())])
    m = run_bench().summarise(out)
    assert m == json.loads((out / "median.json").read_text())
    assert m["median_of"] == 3 and m["runs"] == ["run-1", "run-2", "run-3"]
    assert m["trustworthy"] and m["problems"] == [] and m["failed_runs"] == []
    assert m["underruns"] == 0
    assert m["clock_requested_khz"] == 300000
    a = write(tmp_path / "a.json", base())
    assert compare(a, out)[0] == 0


def test_summarise_failed_run_is_not_dropped_silently(tmp_path):
    failed = {"outcome": "timeout", "clock_requested_khz": 300000, "underruns": None}
    out = bench_dir(tmp_path, [(DONE, base()), (failed, None), (DONE, base())])
    m = run_bench().summarise(out)
    assert m["median_of"] == 2 and m["runs"] == ["run-1", "run-3"]
    assert m["failed_runs"] == [{"run": "run-2", "outcome": "timeout"}]
    assert not m["trustworthy"]
    assert any("run-2" in p for p in m["problems"])
    assert compare(write(tmp_path / "a.json", base()), out)[0] == 2


def test_summarise_no_complete_run(tmp_path):
    failed = {"outcome": "write failed", "clock_requested_khz": 300000, "underruns": 0}
    out = bench_dir(tmp_path, [(failed, None)])
    m = run_bench().summarise(out)
    assert m["median_of"] == 0 and not m["trustworthy"]


def test_summarise_clock_not_the_one_asked_for(tmp_path):
    asked = dict(DONE, clock_requested_khz=250000)
    out = bench_dir(tmp_path, [(asked, base()), (asked, base())])
    m = run_bench().summarise(out)
    assert not m["trustworthy"]
    assert any("250000" in p for p in m["problems"]), m["problems"]


def test_summarise_underruns(tmp_path):
    out = bench_dir(tmp_path, [(DONE, base()), (dict(DONE, underruns=3), base()), (DONE, base())])
    m = run_bench().summarise(out)
    assert m["underruns"] == 3            # any run's underruns show
    assert m["underruns_runs"] == [0, 3, 0]
    unknown = bench_dir(tmp_path / "u", [(DONE, base()), (dict(DONE, underruns=None), base())])
    assert run_bench().summarise(unknown)["underruns"] is None


def test_summarise_null_battery(tmp_path):
    unread = base()
    unread["battery_pct"] = None
    out = bench_dir(tmp_path, [(DONE, unread), (DONE, unread)])
    m = run_bench().summarise(out)
    assert m["battery_pct"] is None and m["trustworthy"]


def test_out_dir_in_use(tmp_path):
    out = bench_dir(tmp_path, [(DONE, base())])
    assert run_bench().out_dir_in_use(out)
    assert not run_bench().out_dir_in_use(tmp_path / "fresh")
    (tmp_path / "empty").mkdir()
    assert not run_bench().out_dir_in_use(tmp_path / "empty")


def test_app_json_with_clock():
    original = json.dumps({"id": "net.picodeck.meander", "system_clock_khz": 300000,
                           "requirements": ["audio"]}, indent=4).encode()
    changed = json.loads(run_bench().app_json_with_clock(original, 250000))
    assert changed == {"id": "net.picodeck.meander", "system_clock_khz": 250000,
                       "requirements": ["audio"]}


# --- run_bench.py's runs, against a fake device ------------------------------------------------

ORIGINAL_APP_JSON = (json.dumps({"id": "net.picodeck.meander", "requirements": ["audio"],
                                 "system_clock_khz": 300000}, indent=4) + "\n").encode()


class FakeDevice:
    """devserial.Device's methods over a dict of files. The run "ends" as `ending` says:
    "done" writes results.json and frames.csv at the clock app.json asks for; "timeout" returns
    nothing; "ctrl-c" raises KeyboardInterrupt, as a person stopping the script mid-run. `fail`
    may hold "first reboot" (the device doesn't come back) and "first put" (a write that dies
    half-way, leaving half a file)."""

    def __init__(self, path, sink=None, files=None, ending="done", fail=()):
        self.sink, self.ser = sink, None
        self.files = files
        self.ending = ending
        self.fail = set(fail)
        self.app = None
        self.sent = []

    def open(self):
        self.ser = object()

    def close(self):
        self.ser = None

    def reboot(self):
        self.sent.append("reboot")
        self.app = None
        if "first reboot" in self.fail:
            self.fail.discard("first reboot")
            raise run_bench_devserial().DeviceError("/dev/fake did not come back")

    def drain(self):
        pass

    def running_app(self):
        return self.app

    def wait_launcher(self):
        self.app = None

    def command(self, cmd, done, timeout=5.0):
        self.sent.append(cmd)
        if cmd.startswith("launch "):
            self.app = "Meander"
            return "[DEV] Launching app from /apps/.dev: meander (Meander)"
        if cmd == "audiostat":
            return "[DEV] Audio: window_ms=1 stream_underruns=0 mp3_underruns=0 voices=0 sys_khz=300000"
        if cmd == "exit":
            self.app = None
            return "[DEV] Exit requested: Meander"
        return None

    def listen(self, match, timeout):
        if self.app is None:
            return None  # the boot log
        if self.ending == "ctrl-c":
            raise KeyboardInterrupt
        if self.ending == "timeout":
            return None
        res = base()
        res["firmware"]["clock_khz"] = json.loads(self.files[run_bench().APP_JSON])["system_clock_khz"]
        self.files[f"{run_bench().DATA}/results.json"] = json.dumps(res).encode()
        self.files[f"{run_bench().DATA}/frames.csv"] = b"frame,us\n0,1\n"
        return "MEANDER done"

    def get_file(self, path):
        return self.files.get(path)

    def put_file(self, path, data):
        self.sent.append(f"put {path}")
        if "first put" in self.fail:
            self.fail.discard("first put")
            self.files[path] = data[:len(data) // 2]
            raise run_bench_devserial().DeviceError("putb64: no ACK")
        self.files[path] = data


def run_bench_devserial():
    import devserial
    return devserial


@pytest.fixture
def fake_device(monkeypatch):
    """bench(*args, ending=..., files=...): run_bench.main over a FakeDevice; returns (exit status,
    the device's files, what was sent)."""
    devserial = pytest.importorskip("devserial")
    made = []

    def bench(*args, ending="done", files=None, fail=()):
        files = {run_bench().APP_JSON: ORIGINAL_APP_JSON} if files is None else files

        def make(path, sink=None):
            made.append(FakeDevice(path, sink, files, ending, fail))
            return made[-1]

        monkeypatch.setattr(devserial, "Device", make)
        monkeypatch.setattr(devserial, "other_holders", lambda path: [])
        rc = run_bench().main(["--device", "/dev/fake", "--boot-wait", "0", *map(str, args)])
        return rc, files, (made[-1].sent if made else [])

    return bench


def test_bench_runs(tmp_path, fake_device):
    out = tmp_path / "bench"
    rc, files, sent = fake_device("--runs", 2, "--out", out)
    assert rc == 0
    for n in (1, 2):
        for name in ("serial.log", "run.json", "results.json", "frames.csv"):
            assert (out / f"run-{n}" / name).is_file(), name
        assert not (out / f"run-{n}" / "note.txt").exists()
    assert sent.count("reboot") == 2 and sent.count("audiostat") == 2
    assert not any(s.startswith("put ") for s in sent)    # no --clock: app.json untouched
    m = json.loads((out / "median.json").read_text())
    assert m["trustworthy"] and m["median_of"] == 2 and m["clock_requested_khz"] == 300000
    # Nothing is sent between the launch and the run's end.
    for i, cmd in enumerate(sent):
        if cmd.startswith("launch "):
            assert sent[i + 1] == "audiostat"


def test_bench_clock_override_is_put_back(tmp_path, fake_device):
    out = tmp_path / "bench"
    rc, files, sent = fake_device("--runs", 2, "--clock", 250000, "--out", out)
    assert rc == 0
    assert files[run_bench().APP_JSON] == ORIGINAL_APP_JSON
    assert (out / "app.json.orig").read_bytes() == ORIGINAL_APP_JSON
    for n in (1, 2):
        rec = json.loads((out / f"run-{n}" / "run.json").read_text())
        assert rec["clock_requested_khz"] == 250000 and rec["clock_reported_khz"] == 250000
    m = json.loads((out / "median.json").read_text())
    assert m["trustworthy"] and m["firmware"]["clock_khz"] == 250000


def test_bench_puts_app_json_back_after_ctrl_c(tmp_path, fake_device):
    out = tmp_path / "bench"
    rc, files, sent = fake_device("--runs", 3, "--clock", 250000, "--out", out, ending="ctrl-c")
    assert rc == 1
    assert files[run_bench().APP_JSON] == ORIGINAL_APP_JSON
    assert sent[-1] == f"put {run_bench().APP_JSON}"
    assert (out / "run-1" / "note.txt").is_file()
    assert not (out / "run-2").exists()
    assert not json.loads((out / "median.json").read_text())["trustworthy"]


def test_bench_timeout_is_noted(tmp_path, fake_device):
    out = tmp_path / "bench"
    rc, files, sent = fake_device("--runs", 2, "--clock", 250000, "--out", out, ending="timeout")
    assert rc == 1
    assert files[run_bench().APP_JSON] == ORIGINAL_APP_JSON
    rec = json.loads((out / "run-1" / "run.json").read_text())
    assert rec["outcome"] == "timeout"
    assert "timeout" in (out / "run-1" / "note.txt").read_text()
    m = json.loads((out / "median.json").read_text())
    assert m["median_of"] == 0 and [f["run"] for f in m["failed_runs"]] == ["run-1", "run-2"]


def test_bench_refuses_dev_json(tmp_path, fake_device):
    files = {run_bench().APP_JSON: ORIGINAL_APP_JSON, f"{run_bench().DATA}/dev.json": b"{}"}
    rc, files, sent = fake_device("--out", tmp_path / "bench", files=files)
    assert rc == 1
    assert not any(s.startswith("launch ") for s in sent)


def test_bench_refuses_used_out_dir(tmp_path, fake_device):
    out = bench_dir(tmp_path, [(DONE, base())])
    rc, files, sent = fake_device("--out", out)
    assert rc == 1 and sent == []


def test_bench_first_boot_fails(tmp_path, fake_device):
    """A run whose boot fails is noted; the next one still does the checks and the override."""
    out = tmp_path / "bench"
    rc, files, sent = fake_device("--runs", 2, "--clock", 250000, "--out", out, fail={"first reboot"})
    assert rc == 1
    assert json.loads((out / "run-1" / "run.json").read_text())["outcome"] == "device error"
    rec = json.loads((out / "run-2" / "run.json").read_text())
    assert rec["outcome"] == "done" and rec["clock_reported_khz"] == 250000
    assert files[run_bench().APP_JSON] == ORIGINAL_APP_JSON
    m = json.loads((out / "median.json").read_text())
    assert m["runs"] == ["run-2"] and not m["trustworthy"]


def test_bench_failed_override_write_is_put_back(tmp_path, fake_device):
    out = tmp_path / "bench"
    rc, files, sent = fake_device("--runs", 2, "--clock", 250000, "--out", out, fail={"first put"})
    assert rc == 1
    assert files[run_bench().APP_JSON] == ORIGINAL_APP_JSON
    assert not any(s.startswith("launch ") for s in sent)
