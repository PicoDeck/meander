"""The run and compare tools on the host, with no device and no pyserial: compare.py's exits,
secms.py's exact figures, run_bench.py's median, directory layout and runs (over a fake
device), and devserial.Device over a scripted port.

The fixture, tests/fixtures/results.json, is a real results.json from a full run on the device
(firmware b6d6f68, 300 MHz). Each test derives what it needs from it; the exact-figure tests
give it frame times and a frames.csv to match. tests/fixtures/t20-review3/ is a real bench (three
runs at 9d1f3c4, 300 MHz, with music: median.json, and each run's results.json and frames.csv,
66 KB), the one the final figures came from. compare.py and secms.py run as the commands they
are, so their exit status is the one a script would see.
"""
import base64
import json
import subprocess
import sys
import time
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


# --- compare.py on frames.csv's exact figures ---------------------------------------------------

BENCH = ROOT / "tests" / "fixtures" / "t20-review3"


def fps_tenths(us):
    """An fps in tenths as the app works it (src/stats.c's fps_tenths)."""
    return (10000000 + us // 2) // us


def frame_times(us=100000, **by_section):
    """Every frame's time in us: `us`, or by_section's for that section's frames."""
    times = [us] * base()["frames"]
    for s in base()["sections"]:
        if s["name"] in by_section:
            for f in range(s["first_frame"], s["last_frame"] + 1):
                times[f] = by_section[s["name"]]
    return times


def run_with(rdir, times):
    """A run directory: frames.csv with these frame times, and results.json, the fixture with
    every fps figure in tenths as the app works them from those times."""
    d = base()

    def put(fig, ts):
        s, n = sorted(ts), len(ts)
        fig["avg_fps"] = fps_tenths((sum(s) + n // 2) // n) / 10
        fig["low98_fps"] = fps_tenths(s[min(n * 98 // 100, n - 1)]) / 10
        fig["high_fps"] = fps_tenths(s[0]) / 10

    put(d["overall"], times)
    for s in d["sections"]:
        put(s, times[s["first_frame"]:s["last_frame"] + 1])
    write(rdir / "results.json", d)
    (rdir / "frames.csv").write_text("frame,us\n" + "".join(f"{f},{us}\n" for f, us in enumerate(times)))
    return rdir


def bare(rdir, path):
    """rdir's results.json alone, at path: no frames.csv beside it."""
    return write(path, json.loads((rdir / "results.json").read_text()))


def bench_of(out, descent_us):
    """A run_bench.py output directory: a run per entry of descent_us, and its median.json."""
    for n, us in enumerate(descent_us, 1):
        rdir = run_with(run_bench().run_dir(out, n), frame_times(descent=us))
        write(rdir / "run.json", dict({"run": n}, **DONE))
    run_bench().summarise(out)
    return out


def tenths_notes(out):
    """compare.py's note that it judged on results.json's tenths."""
    return [line for line in out.splitlines() if line.startswith("note:") and "tenths" in line]


# 10.210 fps against 9.965: a true -2.40%, which results.json's tenths show as 10.2 -> 10.0, -1.96%.
FAST, SLOW = 97943, 100351


def test_exact_slowdown_the_tenths_hide_exit1(tmp_path):
    a = run_with(tmp_path / "a", frame_times(descent=FAST))
    b = run_with(tmp_path / "b", frame_times(descent=SLOW))
    assert section(json.loads((b / "results.json").read_text()), "descent")["avg_fps"] == 10.0
    rc, out = compare(a, b)
    assert rc == 1, out
    assert "SLOWDOWN: descent avg fps -2.40%" in out, out
    assert "10.210" in out and "9.965" in out, out   # the exact figures, to the third decimal
    assert not tenths_notes(out), out
    # The same two results.json alone are judged on their tenths, and say so: -1.96%, no slowdown.
    rc, out = compare(bare(a, tmp_path / "a.json"), bare(b, tmp_path / "b.json"))
    assert rc == 0, out
    assert "-2.0%" in out and len(tenths_notes(out)) == 1, out


def test_exact_change_the_tenths_overstate_exit0(tmp_path):
    """10.260 fps against 10.096: a true -1.60%, which the tenths show as 10.3 -> 10.1, -1.94%."""
    a = run_with(tmp_path / "a", frame_times(descent=97466))
    b = run_with(tmp_path / "b", frame_times(descent=99049))
    rc, out = compare(a, b)
    assert rc == 0, out
    assert "-1.60%" in out, out
    # Under a 1.8% threshold the exact figure still passes, where the tenths alone would not.
    rc, out = compare(a, b, "--threshold", "1.8")
    assert rc == 0, out
    rc, out = compare(bare(a, tmp_path / "a.json"), bare(b, tmp_path / "b.json"), "--threshold", "1.8")
    assert rc == 1, out
    assert "SLOWDOWN: descent avg fps -1.9%" in out, out


def test_tenths_fallback_says_so(tmp_path):
    a, b = pair(tmp_path)
    rc, out = compare(a, b)
    assert rc == 0, out
    notes = tenths_notes(out)
    assert len(notes) == 1 and "frames.csv" in notes[0], out
    # One side with frames.csv is not enough: both are judged on their tenths, and the note
    # names the side without. (The fixture's run is slower than these frame times.)
    run = run_with(tmp_path / "run", frame_times(us=70000))
    rc, out = compare(a, run)
    assert rc == 0, out
    notes = tenths_notes(out)
    assert len(notes) == 1 and str(a) in notes[0] and str(run) not in notes[0], out


def test_tenths_fallback_still_flags_a_slowdown(tmp_path):
    def slower(d):
        section(d, "flowers")["avg_fps"] = 7.4 * 0.9

    a, b = pair(tmp_path, slower)
    rc, out = compare(a, b)
    assert rc == 1, out
    assert "SLOWDOWN: flowers avg fps -10.0%" in out and len(tenths_notes(out)) == 1, out


def test_exact_bench_takes_the_median_of_its_runs(tmp_path):
    a = bench_of(tmp_path / "a", [FAST, FAST, FAST])
    rc, out = compare(a, bench_of(tmp_path / "slow", [SLOW, FAST, SLOW]))
    assert rc == 1, out
    assert "SLOWDOWN: descent avg fps -2.40%" in out, out
    # One slow run of three: the median is the fast runs'.
    rc, out = compare(a, bench_of(tmp_path / "fast", [FAST, SLOW, FAST]))
    assert rc == 0, out
    assert not tenths_notes(out), out


def test_bench_run_without_frames_csv_falls_back(tmp_path):
    a = bench_of(tmp_path / "a", [FAST, FAST])
    b = bench_of(tmp_path / "b", [SLOW, SLOW])
    (b / "run-2" / "frames.csv").unlink()
    rc, out = compare(a, b)
    assert rc == 0, out             # the tenths: -1.96%
    notes = tenths_notes(out)
    assert len(notes) == 1 and "run-2" in notes[0], out


@pytest.mark.parametrize("damage", ["other times", "frame missing", "not numbers"])
def test_frames_csv_not_its_results_exit2(tmp_path, damage):
    """A frames.csv that is there but doesn't belong to its results.json is refused."""
    a = run_with(tmp_path / "a", frame_times(descent=FAST))
    b = run_with(tmp_path / "b", frame_times(descent=FAST))
    csv_path = b / "frames.csv"
    lines = csv_path.read_text().splitlines()
    if damage == "other times":
        run_with(tmp_path / "other", frame_times(descent=SLOW))
        csv_path.write_text((tmp_path / "other" / "frames.csv").read_text())
    elif damage == "frame missing":
        csv_path.write_text("\n".join(lines[:300] + lines[301:]) + "\n")
    else:
        csv_path.write_text("\n".join(lines[:5] + ["5,fast"] + lines[6:]) + "\n")
    rc, out = compare(a, b)
    assert rc == 2, out
    assert "NOT COMPARABLE" in out and str(csv_path) in out, out


def test_bench_run_results_broken_exit2(tmp_path):
    """A bench run's own results.json is read for its sections and checked against its
    frames.csv: a broken one is refused, never a crash (which would exit 1, a "slowdown")."""
    a = bench_of(tmp_path / "a", [FAST, FAST])
    b = bench_of(tmp_path / "b", [FAST, FAST])
    run = json.loads((b / "run-2" / "results.json").read_text())
    run["overall"]["high_fps"] = float("nan")
    write(b / "run-2" / "results.json", run)
    rc, out = compare(a, b)
    assert rc == 2 and "run-2" in out and "Traceback" not in out, out
    run["overall"]["high_fps"] = 10.2
    run["sections"].pop()
    write(b / "run-2" / "results.json", run)
    rc, out = compare(a, b)
    assert rc == 2 and "run-2" in out and "Traceback" not in out, out


def test_refusals_hold_with_frames_csv(tmp_path):
    """Exit 2 still wins when both sides have frames.csv."""
    a = run_with(tmp_path / "a", frame_times(descent=FAST))
    b = run_with(tmp_path / "b", frame_times(descent=SLOW))
    d = json.loads((b / "results.json").read_text())
    d["firmware"]["clock_khz"] = 200000
    write(b / "results.json", d)
    rc, out = compare(a, b)
    assert rc == 2, out
    rc, out = compare(a, b, "--ignore-clock")
    assert rc == 1, out


def test_real_bench_against_itself_exit0():
    rc, out = compare(BENCH, BENCH)
    assert rc == 0, out
    assert "10.214" in out and "+0.00%" in out and not tenths_notes(out), out


# --- secms.py ---------------------------------------------------------------------------------

def secms(*args):
    out = subprocess.run([sys.executable, str(TOOLS / "secms.py"), *map(str, args)],
                         capture_output=True, text=True)
    return out.returncode, out.stdout + out.stderr


def secms_rows(out):
    """{section: (avg fps, 98% low, high)} as secms.py printed them."""
    rows = {}
    for line in out.splitlines():
        cells = line.split()
        if len(cells) >= 6 and cells[0] in ("overall", *(s["name"] for s in base()["sections"])):
            rows[cells[0]] = tuple(cells[3:6])
    return rows


def test_secms_reproduces_the_recorded_figures():
    """The final bench's exact avg fps, as the ledger and task 20 recorded them (secms2.py, the
    runs' mean, which is their median to the third decimal here)."""
    rc, out = secms(BENCH)
    assert rc == 0, out
    rows = secms_rows(out)
    assert {k: v[0] for k, v in rows.items()} == {
        "overall": "10.300", "overlook": "11.915", "descent": "10.214", "river": "10.754",
        "pines": "10.796", "meadow": "9.795", "flowers": "8.959"}, out
    assert "10.215 / 10.214 / 10.214" in out, out    # descent, run by run
    # The 98% low and high agree with median.json's tenths.
    m = json.loads((BENCH / "median.json").read_text())
    for name, fig in [("overall", m["overall"]), *[(s["name"], s) for s in m["sections"]]]:
        assert abs(float(rows[name][1]) - fig["low98_fps"]) <= 0.05, (name, rows[name])
        assert abs(float(rows[name][2]) - fig["high_fps"]) <= 0.05, (name, rows[name])


def test_secms_one_run():
    rc, out = secms(BENCH / "run-2")
    assert rc == 0, out
    assert secms_rows(out)["descent"][0] == "10.214", out
    rc, out = secms(BENCH / "run-2" / "results.json")
    assert rc == 0 and secms_rows(out)["descent"][0] == "10.214", out


def test_secms_arithmetic():
    """avg is frames over time; the 98% low is the sorted frame at floor(0.98 n), clamped; high
    the fastest frame."""
    import secms as module
    times = list(range(100001, 100101))        # 100 frames, 100,001 to 100,100 us
    f = module.figures(times)
    assert f["avg_fps"] == pytest.approx(100 * 1e6 / sum(times))
    assert f["low98_fps"] == pytest.approx(1e6 / 100099)
    assert f["high_fps"] == pytest.approx(1e6 / 100001)
    assert module.figures([90000])["low98_fps"] == pytest.approx(1e6 / 90000)
    assert module.tenths([97943] * 3) == {"avg_fps": 102, "low98_fps": 102, "high_fps": 102}


def test_secms_refuses_what_is_not_a_run(tmp_path):
    assert secms(tmp_path)[0] == 2
    a = write(tmp_path / "a.json", base())
    rc, out = secms(a)
    assert rc == 2 and "frames.csv" in out, out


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
    "done" writes results.json and frames.csv at the clock app.json asks for; "done, no csv"
    writes only results.json, "done, no results" only frames.csv; "write failed" writes nothing and logs MEANDER write failed;
    "timeout" returns nothing; "ctrl-c" raises KeyboardInterrupt, as a person stopping the
    script mid-run. Files already in `files` stay unless the ending writes over them. `fail`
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
            return "[DEV] Launching app by ID: net.picodeck.meander (Meander)"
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
        if self.ending == "write failed":
            return "MEANDER write failed"
        res = base()
        res["firmware"]["clock_khz"] = json.loads(self.files[run_bench().APP_JSON])["system_clock_khz"]
        if self.ending != "done, no results":
            self.files[f"{run_bench().DATA}/results.json"] = json.dumps(res).encode()
        if self.ending == "done, no csv":
            self.files.pop(f"{run_bench().DATA}/frames.csv", None)
        else:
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
    devserial = run_bench_devserial()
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
    # A listed app is launched by its id: a directory or display name could be another app's.
    assert "launch net.picodeck.meander" in sent and not any(s.startswith("launch .") for s in sent)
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


STALE = base()
STALE["firmware"]["build"] = "0ldb1d0"  # an earlier build's run, left in the data folder


@pytest.mark.parametrize("ending", ["timeout", "write failed"])
def test_failed_run_never_keeps_a_results_file(tmp_path, fake_device, ending):
    """What the data folder holds after a run that did not end with MEANDER done may be an
    earlier run's: it is kept only under names compare.py never reads."""
    files = {run_bench().APP_JSON: ORIGINAL_APP_JSON,
             f"{run_bench().DATA}/results.json": json.dumps(STALE).encode(),
             f"{run_bench().DATA}/frames.csv": b"frame,us\n0,9\n"}
    out = tmp_path / "bench"
    rc, files, sent = fake_device("--runs", 1, "--out", out, ending=ending, files=files)
    assert rc == 1
    run = out / "run-1"
    assert not (run / "results.json").exists() and not (run / "frames.csv").exists()
    assert json.loads((run / "stale-results.json").read_text())["firmware"]["build"] == "0ldb1d0"
    assert (run / "stale-frames.csv").is_file()
    note = (run / "note.txt").read_text()
    assert "stale-results.json" in note and "stale-frames.csv" in note
    rc, out_text = compare(write(tmp_path / "a.json", base()), run)
    assert rc == 2, out_text


def test_done_without_results_json(tmp_path, fake_device):
    out = tmp_path / "bench"
    rc, files, sent = fake_device("--runs", 1, "--out", out, ending="done, no results")
    assert rc == 1
    run = out / "run-1"
    assert json.loads((run / "run.json").read_text())["outcome"] == "done, but results.json could not be pulled"
    assert (run / "frames.csv").is_file() and not (run / "stale-frames.csv").exists()
    note = (run / "note.txt").read_text()
    assert "Pulled: frames.csv." in note and "stale-" not in note


def test_done_without_frames_csv_is_noted(tmp_path, fake_device, capsys):
    out = tmp_path / "bench"
    rc, files, sent = fake_device("--runs", 1, "--out", out, ending="done, no csv")
    run = out / "run-1"
    assert json.loads((run / "run.json").read_text())["outcome"] == "done"
    assert (run / "results.json").is_file() and not (run / "frames.csv").exists()
    assert "frames.csv" in (run / "note.txt").read_text()
    printed = capsys.readouterr().out
    assert any("run 1/1: done" in line and "frames.csv" in line for line in printed.splitlines()), printed
    assert json.loads((out / "median.json").read_text())["median_of"] == 1


@pytest.mark.parametrize("value", [0, -8.4, float("nan"), float("inf")], ids=["zero", "negative", "nan", "inf"])
@pytest.mark.parametrize("where", ["flowers", "overall"])
def test_broken_fps_figure_exit2(tmp_path, value, where):
    d = base()
    fig = d["overall"] if where == "overall" else section(d, where)
    fig["low98_fps"] = value
    b = write(tmp_path / "b.json", d)
    rc, out = compare(write(tmp_path / "a.json", base()), b)
    assert rc == 2, out
    assert str(b) in out and where in out and "low98_fps" in out, out
    assert "n/a" not in out


def test_median_of_no_runs_reports_its_problems(tmp_path):
    failed = {"outcome": "timeout", "clock_requested_khz": 300000, "underruns": None}
    out = bench_dir(tmp_path, [(failed, None)])
    run_bench().summarise(out)
    rc, text = compare(write(tmp_path / "a.json", base()), out)
    assert rc == 2, text
    assert "no run completed" in text and "run-1 did not complete" in text
    assert "not a Meander results file" not in text


def test_imports_without_pyserial():
    """Only opening a real port needs pyserial."""
    code = ("import sys; sys.modules['serial'] = None; sys.path.insert(0, sys.argv[1]); "
            "import devserial, run_bench; d = devserial.Device('/dev/none')\n"
            "try:\n    d.open(timeout=0)\nexcept devserial.DeviceError as e:\n    print(e)")
    out = subprocess.run([sys.executable, "-c", code, str(TOOLS)], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert "pyserial" in out.stdout


# --- devserial.Device over a scripted port ------------------------------------------------------

class ScriptedPort:
    """What Device uses of a pyserial port: read (at most in_waiting bytes, or 1 when it is 0,
    b"" when there is nothing), in_waiting, write, flush, close. `chunks` are what the device
    has sent, one per read; `reply(line)` returns the chunks a command line answers with."""

    def __init__(self, chunks=(), reply=None):
        self.chunks = list(chunks)
        self.reply = reply
        self.written = b""

    @property
    def in_waiting(self):
        return len(self.chunks[0]) if self.chunks else 0

    def read(self, n):
        if not self.chunks:
            time.sleep(0.005)  # the real port waits out its timeout
            return b""
        chunk = self.chunks.pop(0)
        if len(chunk) > n:
            self.chunks.insert(0, chunk[n:])
            chunk = chunk[:n]
        return chunk

    def write(self, data):
        self.written += data
        while b"\n" in self.written and self.reply:
            line, self.written = self.written.split(b"\n", 1)
            self.chunks += self.reply(line.decode())
        return len(data)

    def flush(self):
        pass

    def close(self):
        pass


def device(chunks=(), reply=None):
    devserial = run_bench_devserial()
    seen = []
    d = devserial.Device("/dev/scripted", sink=seen.append)
    d.ser = ScriptedPort(chunks, reply)
    return d, seen


def test_line_split_across_reads():
    d, seen = device([b"[DEV] Sta", b"tus: app=laun", b"cher app_uptime_ms=0\r\n", b"next\n"])
    assert d.readline(time.monotonic() + 1) == "[DEV] Status: app=launcher app_uptime_ms=0"
    assert d.readline(time.monotonic() + 1) == "next"
    assert seen == ["[DEV] Status: app=launcher app_uptime_ms=0", "next"]


def test_meander_done_split_across_reads():
    d, _ = device([b"MEANDER end: 1800 frames\nMEAN", b"DER do", b"ne\r", b"\n"])
    line = d.listen(lambda l: run_bench().END.search(l) is not None, 1.0)
    assert line == "MEANDER done"


def test_listen_times_out():
    d, _ = device([b"boot line\n"])
    t = time.monotonic()
    assert d.listen(lambda l: "MEANDER done" in l, 0.3) is None
    assert 0.3 <= time.monotonic() - t < 1.0


def getb64_reply(data, size=None, fnv=None, corrupt=False):
    """The device's answer to getb64: header, ~lines of 48 bytes, footer."""
    devserial = run_bench_devserial()

    def reply(line):
        if not line.startswith("getb64 "):
            return []
        out = [f"[DEV] Command: {line}\n".encode(), f"[DEV] B64 size={len(data) if size is None else size}\n".encode()]
        for off in range(0, len(data), 48):
            out.append(b"~" + base64.b64encode(data[off:off + 48]) + b"\n")
        if corrupt:
            out[2] = b"~not*base64\n"
        h = devserial.fnv1a(data) if fnv is None else fnv
        out.append(f"[DEV] B64_END fnv1a={h:08x} path={line[7:]}\n".encode())
        return out
    return reply


DATA = bytes(range(256)) * 3


def test_get_file():
    d, seen = device(reply=getb64_reply(DATA))
    assert d.get_file("/data/x/frames.csv") == DATA
    assert not any(s.startswith("~") for s in seen)  # the base64 lines aren't logged


def test_get_file_no_such_file():
    d, _ = device(reply=lambda line: [f"[DEV] Failed to open file: {line[7:]}\n".encode()])
    assert d.get_file("/data/x/dev.json") is None


@pytest.mark.parametrize("bad", [{"fnv": 0x12345678}, {"size": 999}, {"corrupt": True}],
                         ids=["fnv", "size", "corrupt line"])
def test_get_file_fails_its_check(bad):
    d, _ = device(reply=getb64_reply(DATA, **bad))
    with pytest.raises(run_bench_devserial().DeviceError, match="transfer"):
        d.get_file("/data/x/frames.csv")
    assert d.ser.chunks == [] and d.buf == b""  # every attempt read to its footer
    sent = 0

    def count(line):
        nonlocal sent
        sent += 1
        return getb64_reply(DATA, **bad)(line)

    d, _ = device(reply=count)
    with pytest.raises(run_bench_devserial().DeviceError):
        d.get_file("/data/x/frames.csv")
    assert sent == 3  # retried


def test_get_file_retries_a_damaged_transfer():
    answers = [getb64_reply(DATA, fnv=1), getb64_reply(DATA)]
    d, _ = device(reply=lambda line: answers.pop(0)(line))
    assert d.get_file("/data/x/frames.csv") == DATA


def putb64_device(fnv_ok=True, open_ok=True):
    """A device answering putb64 as the firmware does; returns (device, the bytes it got)."""
    devserial = run_bench_devserial()
    got = {"data": b"", "expected": None}

    def reply(line):
        if line.startswith("putb64 "):
            if not open_ok:
                return [f"[DEV] Failed to open file for writing: {line.split()[1]}\n".encode()]
            got["path"], got["expected"] = line.split()[1], int(line.split()[2])
            return [b"[DEV] Ready B64 %d bytes for %s (chunk<=384 raw, newline-terminated, await ACK)\n"
                    % (got["expected"], got["path"].encode())]
        got["data"] += base64.b64decode(line)
        if len(got["data"]) < got["expected"]:
            return [b"[DEV] ACK %d\n" % len(got["data"])]
        h = devserial.fnv1a(got["data"]) if fnv_ok else 0
        return [b"[DEV] File received: %s (%d bytes) fnv1a=%08x\n" % (got["path"].encode(), len(got["data"]), h)]

    d, _ = device(reply=reply)
    return d, got


def test_put_file():
    d, got = putb64_device()
    d.put_file("/apps/meander/app.json", DATA)  # 768 bytes: three lines, two ACKs
    assert got["data"] == DATA and got["path"] == "/apps/meander/app.json"


@pytest.mark.parametrize("bad", [{"fnv_ok": False}, {"open_ok": False}], ids=["fnv", "open"])
def test_put_file_fails(bad):
    d, _ = putb64_device(**bad)
    with pytest.raises(run_bench_devserial().DeviceError):
        d.put_file("/apps/meander/app.json", DATA)
