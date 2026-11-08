#!/usr/bin/env python3
"""Runs Meander on a PicoDeck device, unattended, and takes the median of the runs.

    run_bench.py --device /dev/serial/by-id/<PicoDeck device> [--runs 3] [--out DIR] [--clock KHZ]

The app must be staged at /apps/meander (`make stage`, then the PicoDeck MCP's
push_app(build/stage/meander); the launcher lists it after a reboot), with no dev.json in its
data folder. This script must hold the serial port alone: stop anything else holding it first
(the MCP: stop_log_capture, and no MCP device calls while this runs). It refuses to start if
another program has it open.

Each run:
  1. `reboot` (a fresh heap), then read the boot log for --boot-wait seconds from the reboot and
     wait for the launcher (`status`).
  2. `launch net.picodeck.meander` (the app's id: the most specific name a listed app has), then
     listen, sending nothing (a dev command stalls a running app), until the app logs
     `MEANDER done` or `MEANDER write failed`, or 8 minutes pass.
  3. `audiostat` once (the audio underruns since boot), pull results.json and frames.csv, `exit`.

--clock KHZ is a test-only override, for checking that compare.py flags a slower run: before the
first run it writes a copy of the device's app.json with system_clock_khz set to KHZ, and puts
the original back afterwards, also when a run fails or the script is stopped. The clock asked
for and the clock each run's results report are both recorded.

DIR (default build/bench/<date-time>) gets:
  run-N/serial.log     every line the device sent during the run, its boot included
  run-N/results.json   what the app wrote, as pulled: only for a run that logged MEANDER done
  run-N/frames.csv
  run-N/stale-*        for any other run, what the data folder held (maybe an earlier run's):
                       compare.py and the median never read it
  run-N/run.json       this script's record: outcome, clocks, underruns, times
  run-N/note.txt       for a run that did not complete, or a complete one missing frames.csv
  median.json          the median over the complete runs (median_results, summarise)
  app.json.orig        with --clock: the device's own app.json, as put back

The exit status is 0 only if every run completed and median.json is trustworthy.
"""
import argparse
import datetime
import json
import re
import statistics
import sys
import time
from pathlib import Path

import devserial

ROOT = Path(__file__).resolve().parent.parent
# The app's directory name under /apps. `launch` takes the id (net.picodeck.meander, APP_ID), not
# APP: a directory or display name could be another app's.
APP = "meander"
APP_ID = "net.picodeck.meander"  # what `launch` is given: ids are matched first, before names and directories
APP_DIR = "/apps/meander"
APP_JSON = f"{APP_DIR}/app.json"
DATA = "/data/net.picodeck.meander"
FILES = ("results.json", "frames.csv")
RUN_TIMEOUT_S = 8 * 60
BOOT_WAIT_S = 25.0
CLOCKS = (125000, 150000, 200000, 250000, 300000)  # the clocks an app.json may ask for
END = re.compile(r"MEANDER (done|write failed)")
UNDERRUNS = re.compile(r"stream_underruns=(\d+) mp3_underruns=(\d+)")
SYS_KHZ = re.compile(r"sys_khz=(\d+)")


# --- The median (no device) ---------------------------------------------------------------

# Numbers that are identifiers, not measurements: every run must have the same.
AGREE_NUMBERS = {"format", "frames", "api_version", "clock_khz", "first_frame", "last_frame"}
# Any run's most: one run's dropped records must show in the median.
WORST = {"overflow"}


def _is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _combine(values, where, key, problems):
    """The median of one node of the results over the runs: `where` is its path, for problems,
    and `key` its name."""
    first = values[0]
    if isinstance(first, dict):
        if not all(isinstance(v, dict) for v in values):
            problems.append(f"runs disagree on {where}: {values}")
            return first
        out = {}
        for k in dict.fromkeys(k for v in values for k in v):
            path = f"{where}.{k}" if where else k
            if not all(k in v for v in values):
                problems.append(f"runs disagree on {path}: it is not in every run")
                out[k] = next(v[k] for v in values if k in v)
            else:
                out[k] = _combine([v[k] for v in values], path, k, problems)
        return out
    if isinstance(first, list):
        lengths = [len(v) if isinstance(v, list) else None for v in values]
        if len(set(lengths)) != 1:
            problems.append(f"runs disagree on {where}: {lengths} entries")
            return first
        out = []
        for i in range(len(first)):
            items = [v[i] for v in values]
            name = items[0].get("name", i) if isinstance(items[0], dict) else i
            out.append(_combine(items, f"{where}[{name}]", key, problems))
        return out
    if all(isinstance(v, bool) for v in values):
        if len(set(values)) > 1:
            problems.append(f"runs disagree on {where}: {values}")
        return any(values)
    if all(v is None or _is_number(v) for v in values) and key not in AGREE_NUMBERS:
        known = [v for v in values if v is not None]
        if not known:
            return None
        if key in WORST:
            return max(known)
        m = statistics.median(known)
        return round(m, 4) if isinstance(m, float) else m
    if any(v != first for v in values):
        problems.append(f"runs disagree on {where}: {values}")
    return first


def median_results(results):
    """(median, problems) over a list of results.json dicts. The median of every measured
    figure (null where no run had one: battery_pct when the battery was never read); `overflow`
    the most of any run; booleans true if any run's was; and what must be the same in every run
    (app_version, firmware, frames, sections, their frame ranges and fingerprints) carried over,
    with a problem for each thing the runs disagree on, booleans included."""
    problems = []
    median = _combine(list(results), "", "", problems)
    return median, problems


def run_dir(out, n):
    return Path(out) / f"run-{n}"


def _run_dirs(out):
    dirs = [d for d in Path(out).glob("run-*") if d.is_dir() and d.name[4:].isdigit()]
    return sorted(dirs, key=lambda d: int(d.name[4:]))


def out_dir_in_use(out):
    """True if out already holds a bench's runs or median: never write over them."""
    out = Path(out)
    return (out / "median.json").exists() or any(out.glob("run-*"))


def summarise(out):
    """Writes out/median.json from out/run-N/ and returns it. A run that did not complete is
    left out of the figures but listed, and makes the median untrustworthy, as does a run whose
    results report a clock other than the one asked for, or runs that disagree."""
    used, results, failed, problems, underruns, asked = [], [], [], [], [], None
    for rdir in _run_dirs(out):
        try:
            rec = json.loads((rdir / "run.json").read_text())
        except (OSError, ValueError) as e:
            rec = {"outcome": f"no readable run.json ({e})"}
        if asked is None:
            asked = rec.get("clock_requested_khz")
        res = None
        if rec.get("outcome") == "done":
            try:
                res = json.loads((rdir / "results.json").read_text())
            except (OSError, ValueError) as e:
                rec["outcome"] = f"done, but its results.json is unreadable ({e})"
        if res is None:
            failed.append({"run": rdir.name, "outcome": rec.get("outcome")})
            problems.append(f"{rdir.name} did not complete ({rec.get('outcome')}): see its note.txt")
            continue
        used.append(rdir.name)
        results.append(res)
        underruns.append(rec.get("underruns"))
        want, got = rec.get("clock_requested_khz"), res.get("firmware", {}).get("clock_khz")
        if want is not None and got != want:
            problems.append(f"{rdir.name} ran at {got} kHz, not the {want} kHz asked for")
    median = {}
    if results:
        median, disagree = median_results(results)
        problems += disagree
    else:
        problems.append("no run completed")
    m = {
        "median_of": len(results),
        "runs": used,
        "failed_runs": failed,
        "clock_requested_khz": asked,
        "trustworthy": not problems,
        "problems": problems,
        # Any run's underruns show: a median would hide one bad run. Unknown if any run's is.
        "underruns": None if not underruns or None in underruns else max(underruns),
        "underruns_runs": underruns,
        **median,
    }
    Path(out, "median.json").write_text(json.dumps(m, indent=2) + "\n")
    return m


def app_json_with_clock(original, khz):
    """The device's app.json (bytes), asking for another system clock."""
    app = json.loads(original)
    app["system_clock_khz"] = khz
    return (json.dumps(app, indent=4) + "\n").encode()


# --- The device ---------------------------------------------------------------------------

class Refused(Exception):
    """A reason not to run at all."""


def say(msg):
    print(msg, flush=True)


class RunLog:
    """run-N/serial.log: each line the device sends, with seconds since the run began. The
    app's own lines are echoed."""

    def __init__(self, path, tag):
        self.f = open(path, "w")
        self.t0 = time.monotonic()
        self.tag = tag

    def __call__(self, line):
        self.f.write(f"{time.monotonic() - self.t0:9.3f}  {line}\n")
        self.f.flush()
        if line.startswith("MEANDER"):
            say(f"{self.tag}: {line}")

    def close(self):
        self.f.close()


def boot(dev, boot_wait):
    """Reboots, reads the boot log until boot_wait seconds after the reboot, then waits for the
    launcher."""
    dev.close()
    dev.open()
    t = time.monotonic()
    dev.reboot()
    dev.listen(lambda line: False, max(0.0, boot_wait - (time.monotonic() - t)))
    dev.wait_launcher()


def setup(dev, out, clock, state):
    """At the launcher, before the first launch: the checks, what app.json asks for, and the
    clock override. Fills state: "original" (the device's app.json), "asked" (the clock asked
    for) and "changed" (set before app.json is written, so a write that fails part-way is still
    put back)."""
    if dev.get_file(f"{DATA}/dev.json") is not None:
        raise Refused(f"{DATA}/dev.json is on the device: every run would be a dev run, which "
                      "compare.py refuses. Remove it and run again.")
    original = dev.get_file(APP_JSON)
    if original is None:
        raise Refused(f"no {APP_JSON} on the device: stage the app (README)")
    state["original"] = original
    if clock is None:
        state["asked"] = json.loads(original).get("system_clock_khz")
        return
    (Path(out) / "app.json.orig").write_bytes(original)
    state["changed"] = True
    dev.put_file(APP_JSON, app_json_with_clock(original, clock))
    state["asked"] = clock


def restore(dev, original, out):
    """Puts the device's own app.json back, at the launcher. False (having said why) if it
    could not."""
    try:
        if dev.ser is None:
            dev.open()
        dev.drain()
        if dev.running_app() is not None:
            dev.command("exit", lambda l: "Exit requested" in l or "no app running" in l)
            dev.wait_launcher()
        dev.put_file(APP_JSON, original)
        if dev.get_file(APP_JSON) != original:
            raise RuntimeError("it reads back different")
        say(f"restored {APP_JSON}")
        return True
    except Exception as e:  # noqa: BLE001: whatever went wrong, the person must be told
        say(f"\n*** COULD NOT RESTORE {APP_JSON}: {e}\n*** The device's own copy is "
            f"{Path(out) / 'app.json.orig'}: put it back by hand (the MCP's put_file) before "
            "any other run.\n")
        return False


def timed_run(dev, rec, timeout):
    """Launches the app and listens until its last line. Returns how the run ended."""
    line = dev.command(f"launch {APP_ID}", lambda l: "Launching app" in l or "Error: app" in l, 10.0)
    if line is None or "Launching app" not in line:
        rec["detail"] = line or "no reply to launch"
        return "launch failed"
    t0 = time.monotonic()
    end = dev.listen(lambda l: END.search(l) is not None, timeout)
    rec["run_s"] = round(time.monotonic() - t0, 1)
    if end is None:
        rec["detail"] = f"no MEANDER done or write failed in {timeout:.0f} s"
        return "timeout"
    return END.search(end).group(1)


def collect(dev, rdir, rec):
    """audiostat, both files, then exit to the launcher. The files keep their names only for a
    run that logged MEANDER done: after anything else, what the data folder holds may be an
    earlier run's (the app writes them only at a complete run's end), so it is saved as
    stale-<name>, which compare.py and summarise never read."""
    line = dev.command("audiostat", lambda l: "Audio: window_ms" in l, 5.0)
    rec["audiostat"] = line
    if line and UNDERRUNS.search(line):
        stream, mp3 = (int(g) for g in UNDERRUNS.search(line).groups())
        rec["underruns"] = stream + mp3
        rec["stream_underruns"], rec["mp3_underruns"] = stream, mp3
    if line and SYS_KHZ.search(line):
        rec["audiostat_sys_khz"] = int(SYS_KHZ.search(line).group(1))
    done = rec["outcome"] == "done"
    for name in FILES:
        data = dev.get_file(f"{DATA}/{name}")
        rec["pulled"][name] = data is not None
        if data is not None:
            saved = name if done else f"stale-{name}"
            (rdir / saved).write_bytes(data)
            rec["saved"].append(saved)
    if done and rec["pulled"]["results.json"]:
        try:
            rec["clock_reported_khz"] = json.loads((rdir / "results.json").read_text())["firmware"]["clock_khz"]
        except (ValueError, KeyError, TypeError) as e:
            rec["results_unreadable"] = str(e)
    dev.command("exit", lambda l: "Exit requested" in l or "no app running" in l, 5.0)
    dev.wait_launcher()


def missing_files(rec):
    """A complete run's files that could not be pulled."""
    return [k for k, v in rec["pulled"].items() if not v] if rec["outcome"] == "done" else []


def write_record(rdir, rec):
    (rdir / "run.json").write_text(json.dumps(rec, indent=2) + "\n")
    if rec["outcome"] != "done":
        stale = [n for n in rec["saved"] if n.startswith("stale-")]
        own = [n for n in rec["saved"] if not n.startswith("stale-")]
        kept = (f"Pulled: {', '.join(own)}.\n" if own else "") + (
            f"What the data folder held is saved as {', '.join(stale)}: it may be an earlier "
            "run's, so compare.py never reads it.\n" if stale else "")
        kept = kept or "Nothing was pulled.\n"
        (rdir / "note.txt").write_text(
            f"Run {rec['run']} did not complete: {rec['outcome']}.\n"
            f"{rec.get('detail') or ''}\n"
            f"{kept}The device's log for the run is serial.log.\n"
            "It is left out of median.json's figures, which says so and is marked untrustworthy.\n")
    elif missing_files(rec):
        (rdir / "note.txt").write_text(
            f"Run {rec['run']} completed, but {', '.join(missing_files(rec))} could not be pulled.\n"
            f"{rec.get('detail') or ''}\n"
            "Its results.json counts in median.json. The device's log for the run is serial.log.\n")


def summary_line(rdir):
    try:
        r = json.loads((rdir / "results.json").read_text())
        o = r["overall"]
        return (f"overall {o['avg_fps']} avg / {o['low98_fps']} 98% low fps, run_ms {r['run_ms']}, "
                f"{r['firmware']['clock_khz']} kHz")
    except (OSError, ValueError, KeyError, TypeError):
        return "no results"


def print_median(m):
    n = m["median_of"]
    say(f"\nmedian of {n} run{'' if n == 1 else 's'} ({', '.join(m['runs']) or 'none'}), "
        f"underruns {m['underruns']}:")
    if m["median_of"]:
        figs = [("overall", m["overall"]), *[(s["name"], s) for s in m["sections"]]]
        for name, f in figs:
            fp = f.get("fingerprint", "")
            say(f"  {name:10} avg {f['avg_fps']:6.2f}  98% low {f['low98_fps']:6.2f}  {fp}")
    for p in m["problems"]:
        say(f"  *** {p}")
    say("  trustworthy" if m["trustworthy"] else "  *** UNTRUSTWORTHY: compare.py refuses it")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", required=True, help="the device's serial port, by id")
    p.add_argument("--runs", type=int, default=3, help="how many runs (default 3)")
    p.add_argument("--out", help="the output directory (default build/bench/<date-time>)")
    p.add_argument("--clock", type=int, choices=CLOCKS, metavar="KHZ",
                   help=f"test only: run at this clock instead ({', '.join(map(str, CLOCKS))})")
    p.add_argument("--boot-wait", type=float, default=BOOT_WAIT_S,
                   help=f"seconds from the reboot to the launch (default {BOOT_WAIT_S:g})")
    args = p.parse_args(argv)
    if args.runs < 1:
        p.error("--runs must be at least 1")

    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    out = Path(args.out) if args.out else ROOT / "build" / "bench" / stamp
    if out_dir_in_use(out):
        say(f"{out} already holds a bench's runs: give another --out")
        return 1
    holders = devserial.other_holders(args.device)
    if holders:
        for pid, cmd in holders:
            say(f"{args.device} is held by pid {pid}: {cmd}")
        say("Release it first (the PicoDeck MCP: stop_log_capture). This script must hold it alone.")
        return 1
    out.mkdir(parents=True, exist_ok=True)
    say(f"{args.runs} run(s) into {out}")

    dev = devserial.Device(args.device)
    dev.open()
    state = {"original": None, "asked": None, "changed": False, "ready": False}
    ok = True
    try:
        for n in range(1, args.runs + 1):
            tag = f"run {n}/{args.runs}"
            rdir = run_dir(out, n)
            rdir.mkdir()
            log = RunLog(rdir / "serial.log", tag)
            dev.sink = log
            rec = {"run": n, "started": datetime.datetime.now().isoformat(timespec="seconds"),
                   "outcome": None, "detail": None, "clock_override": args.clock is not None,
                   "clock_requested_khz": state["asked"], "clock_reported_khz": None,
                   "underruns": None,
                   "pulled": {name: False for name in FILES}, "saved": []}
            try:
                say(f"{tag}: rebooting")
                boot(dev, args.boot_wait)
                if not state["ready"]:  # until it has worked once: a failed first boot skips it
                    try:
                        setup(dev, out, args.clock, state)
                    except devserial.DeviceError as e:
                        raise Refused(f"the setup before the first launch failed: {e}") from None
                    state["ready"] = True
                    rec["clock_requested_khz"] = state["asked"]
                say(f"{tag}: launching at {state['asked']} kHz; listening only until the run ends")
                rec["outcome"] = timed_run(dev, rec, RUN_TIMEOUT_S)
                if rec["outcome"] != "launch failed":  # else the files are an older launch's
                    collect(dev, rdir, rec)
            except devserial.DeviceError as e:
                rec["outcome"] = rec["outcome"] or "device error"
                rec["detail"] = str(e)
            except Refused:
                rec["outcome"] = "refused"
                raise
            except KeyboardInterrupt:
                rec["outcome"] = "stopped (Ctrl-C)"
                raise
            finally:
                if rec["outcome"] == "done" and not rec["pulled"]["results.json"]:
                    rec["outcome"] = "done, but results.json could not be pulled"
                rec["ended"] = datetime.datetime.now().isoformat(timespec="seconds")
                write_record(rdir, rec)
                dev.sink = None
                log.close()
                missing = missing_files(rec)
                say(f"{tag}: {rec['outcome']}" + (f" ({rec['detail']})" if rec["detail"] else "")
                    + (f", but {', '.join(missing)} missing (note.txt)" if missing else "")
                    + f"; {summary_line(rdir)}")
    except Refused as e:
        say(f"refused: {e}")
        ok = False
    except KeyboardInterrupt:
        say("stopped")
        ok = False
    finally:
        if state["changed"] and not restore(dev, state["original"], out):
            ok = False
        dev.close()

    m = summarise(out)
    print_median(m)
    say(f"\n{out / 'median.json'}")
    return 0 if ok and m["trustworthy"] else 1


if __name__ == "__main__":
    sys.exit(main())
