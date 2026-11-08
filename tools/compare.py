#!/usr/bin/env python3
"""Compares two Meander results: is B slower than A?

    compare.py A B [--threshold PCT] [--ignore-clock] [--ignore-fingerprints]

A is the reference and B the build under test. Each is a results.json, or a directory: a
run_bench.py output directory (its median.json) or one run's directory (its results.json); a
directory with both means its median.json.

Prints the avg fps and 98% low fps of the whole run and of each section, A against B, with the
change in percent, and each section's fingerprint. Exits with the highest of:

  2  Not comparable, or not to be trusted: a different app_version, frames or clock_khz (unless
     --ignore-clock), music on one and not the other, different sections; or either side
     interrupted, overflowing, a dev run or on low power, a median that run_bench.py marked
     untrustworthy, a file that isn't a results file, or a frames.csv that doesn't belong to its
     results.json.
  1  A slowdown: B's avg or 98% low fps under A's by more than the threshold, in the whole run or
     any section. Or a changed fingerprint (the frames drawn differ, so the work differs), unless
     --ignore-fingerprints.
  0  No slowdown.

The figures judged are exact, from frames.csv (secms.py's arithmetic), when both sides have one:
a run's is beside its results.json; a bench's are its runs', each run's figures worked out and
then the median taken, as median.json takes it. results.json's figures are tenths of an fps,
display precision: about 1% at these frame rates, so a real 2.4% loss can show as 1.96% and a
1.6% one as 1.94%. When a side has no frames.csv (a results.json on its own, or a run without
one), both sides are judged on their tenths, and a note says so. Exact figures print to the
third decimal, tenths as before.

--ignore-clock is for checking that a slower run is flagged (run_bench.py --clock).
battery_pct may be null (the battery wasn't read): it is shown, never compared.

The default threshold is from same-build runs on the device: see DEFAULT_THRESHOLD.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import secms

# Set from five full runs of one build on the device (meander 4a9f7e6, firmware b6d6f68, 300 MHz,
# 2026-11-07), compared pairwise: every avg and 98% low figure, overall and in each section, was
# the same in all five, and the exact avg fps from frames.csv within 0.015%. On the exact figures
# 2% is far above that; on the tenths, the largest same-build difference is a figure on a rounding
# boundary stepping one tenth of an fps (descent's avg was 0.016% from one): at most 1.5% for these
# figures (river's 98% low, 6.7). 2% stays just above one tenth for every figure down to 5 fps;
# layout's 2-3% still shows.
DEFAULT_THRESHOLD = 2.0

FIGURES = (("avg_fps", "avg"), ("low98_fps", "98% low"))
NOT_COMPARABLE, SLOWER, SAME = 2, 1, 0


class NotResults(Exception):
    """A file that can't be read as Meander results."""


def load(arg):
    """(results, the file read) for a compare.py argument."""
    path = secms.results_path(arg)
    if path is None:
        raise NotResults(f"{arg}: no median.json or results.json in it")
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError) as e:
        raise NotResults(f"{path}: {e}") from None
    if isinstance(data, dict) and data.get("median_of") == 0:
        why = "; ".join(data.get("problems") or []) or "no reason given"
        raise NotResults(f"{path}: a median of no runs: {why}")
    try:
        for key in ("app_version", "frames", "interrupted", "overflow", "dev", "low_power", "music"):
            data[key]
        data["firmware"]["clock_khz"]
        figures = [("overall", data["overall"]), *[(s["name"], s) for s in data["sections"]]]
        for s in data["sections"]:
            s["first_frame"], s["last_frame"], s["fingerprint"]
        for name, fig in figures:
            for key, _ in FIGURES:
                value = float(fig[key])
                # Zero, negative, NaN or infinite: no run gives that, so the file is broken.
                if not (math.isfinite(value) and value > 0):
                    raise NotResults(f"{path}: {name} {key} is {fig[key]}, not a frame rate")
    except (KeyError, TypeError, ValueError) as e:
        raise NotResults(f"{path}: not a Meander results file ({type(e).__name__}: {e})") from None
    return data, path


def describe(data):
    fw = data["firmware"]
    battery = data.get("battery_pct")
    battery = "battery unknown" if battery is None else f"battery {battery}%"
    n = data.get("median_of")
    what = "one run" if n is None else f"median of {n} run{'' if n == 1 else 's'}"
    return (f"app {data['app_version']}, firmware {fw.get('build', '?')} at {fw['clock_khz']} kHz, "
            f"{data['frames']} frames, {battery}, {what}")


def not_comparable(a, b, ignore_clock):
    """Why A and B can't be compared, or can't be trusted; empty if they can."""
    problems, notes = [], []
    for side, d in (("A", a), ("B", b)):
        if d.get("trustworthy") is False:
            why = "; ".join(d.get("problems") or []) or "no reason given"
            problems.append(f"{side} is a median run_bench.py marked untrustworthy: {why}")
        if d["interrupted"]:
            problems.append(f"{side} was interrupted (a frame over 2 s, or the system menu)")
        if d["overflow"]:
            problems.append(f"{side} overflowed: {d['overflow']} records dropped, so it drew less")
        if d["dev"]:
            problems.append(f"{side} is a dev run (dev.json)")
        if d["low_power"]:
            problems.append(f"{side} ran on low power (battery under 15%)")
    for key in ("app_version", "frames"):
        if a[key] != b[key]:
            problems.append(f"{key} differs: {a[key]} against {b[key]}")
    if a["music"] != b["music"]:
        problems.append(f"music differs: {a['music']} against {b['music']}")
    ca, cb = a["firmware"]["clock_khz"], b["firmware"]["clock_khz"]
    if ca != cb:
        if ignore_clock:
            notes.append(f"clock differs ({ca} against {cb} kHz): allowed by --ignore-clock")
        else:
            problems.append(f"clock_khz differs: {ca} against {cb} (--ignore-clock allows it)")
    ranges_a = [(s["name"], s["first_frame"], s["last_frame"]) for s in a["sections"]]
    ranges_b = [(s["name"], s["first_frame"], s["last_frame"]) for s in b["sections"]]
    if ranges_a != ranges_b:
        problems.append(f"the sections differ: {ranges_a} against {ranges_b}")
    return problems, notes


def change(fa, fb):
    """B's change from A in percent (load has checked both are frame rates)."""
    fa, fb = float(fa), float(fb)
    return (fb - fa) / fa * 100.0


def exact_figures(a, path_a, b, path_b):
    """(A's, B's) exact figures by section name, from frames.csv (secms.exact), and None; or
    None and why not, when a side has no frames.csv. Raises NotResults for a frames.csv that is
    there but broken or not its results.json's."""
    out, why = [], []
    for side, data, path in (("A", a, path_a), ("B", b, path_b)):
        try:
            _, figs, reason = secms.exact(path, data)
        except secms.FramesError as e:
            raise NotResults(str(e)) from None
        out.append(figs)
        if reason:
            why.append(f"{side}: {reason}")
    return (None, "; ".join(why)) if why else (tuple(out), None)


def table(a, b, exact=None):
    """(rows to print, changed fingerprints). exact: (A's, B's) exact figures by section name,
    judged in place of the results' tenths; None for the tenths."""
    rows, figures = [], [("overall", a["overall"], b["overall"])]
    by_name = {s["name"]: s for s in b["sections"]}
    figures += [(s["name"], s, by_name[s["name"]]) for s in a["sections"] if s["name"] in by_name]
    changed = []
    for name, fa, fb in figures:
        row = [name]
        va, vb = (exact[0][name], exact[1][name]) if exact else (fa, fb)
        for key, _ in FIGURES:
            c = change(va[key], vb[key])
            row.append((float(va[key]), float(vb[key]), c))
        if "fingerprint" in fa:
            same = fa["fingerprint"] == fb["fingerprint"]
            row.append("same" if same else f"CHANGED {fa['fingerprint']} -> {fb['fingerprint']}")
            if not same:
                changed.append(name)
        else:
            row.append("")
        rows.append(row)
    return rows, changed


def slowdowns(rows, threshold, exact=False):
    out = []
    for name, *figs, _ in rows:
        for (key, label), (_, _, c) in zip(FIGURES, figs):
            if -c > threshold + 1e-9:
                pct = f"{c:+.2f}" if exact else f"{c:+.1f}"
                out.append(f"{name} {label} fps {pct}%")
    return out


def print_table(rows, exact=False):
    """The figures: exact ones to the third decimal and their change to the second; tenths as
    they always printed."""
    w, places, cp = (7, 3, 2) if exact else (6, 2, 1)

    def cell(f):
        fa, fb, c = f
        return f"{fa:{w}.{places}f} {fb:{w}.{places}f} {c:+{cp + 5}.{cp}f}%"

    span = 2 * w + cp + 9
    print(f"{'':10} {'avg fps':^{span}}   {'98% low fps':^{span}}   fingerprint")
    head = f"{'A':>{w}} {'B':>{w}} {'change':>{cp + 6}}"
    print(f"{'':10} {head}   {head}")
    for name, avg, low, fp in rows:
        print(f"{name:10} {cell(avg)}   {cell(low)}   {fp}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("a", help="the reference: results.json, median.json, or a directory")
    p.add_argument("b", help="the build under test, the same way")
    p.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                   help=f"percent drop in fps that counts as a slowdown (default {DEFAULT_THRESHOLD})")
    p.add_argument("--ignore-clock", action="store_true",
                   help="allow different clocks (to check that a slower run is flagged)")
    p.add_argument("--ignore-fingerprints", action="store_true",
                   help="a changed fingerprint is only a warning")
    args = p.parse_args(argv)

    try:
        a, path_a = load(args.a)
        b, path_b = load(args.b)
    except NotResults as e:
        print(f"NOT COMPARABLE: {e}")
        return NOT_COMPARABLE

    try:
        exact, no_exact = exact_figures(a, path_a, b, path_b)
    except NotResults as e:
        print(f"NOT COMPARABLE: {e}")
        return NOT_COMPARABLE

    print(f"A: {path_a}\n   {describe(a)}")
    print(f"B: {path_b}\n   {describe(b)}")
    problems, notes = not_comparable(a, b, args.ignore_clock)
    rows, changed = table(a, b, exact)
    print()
    if exact:
        print("Exact figures, from frames.csv (a bench's: the median of its runs').")
    print_table(rows, exact is not None)
    print()
    if no_exact:
        notes.insert(0, f"judged on results.json's tenths of an fps (display precision), not "
                        f"frames.csv's exact figures: {no_exact}")
    for n in notes:
        print(f"note: {n}")

    status = SAME
    slow = slowdowns(rows, args.threshold, exact is not None)
    for s in slow:
        print(f"SLOWDOWN: {s} (threshold {args.threshold:g}%)")
        status = SLOWER
    for name in changed:
        if args.ignore_fingerprints:
            print(f"warning: {name}'s fingerprint changed (ignored: --ignore-fingerprints)")
        else:
            print(f"WARNING: {name}'s fingerprint changed: the frames drawn differ, so the work "
                  "compared differs (--ignore-fingerprints to compare anyway)")
            status = SLOWER
    for prob in problems:
        print(f"NOT COMPARABLE: {prob}")
    if problems:
        status = NOT_COMPARABLE
    if status == SAME:
        print(f"OK: no slowdown over {args.threshold:g}%")
    return status


if __name__ == "__main__":
    sys.exit(main())
