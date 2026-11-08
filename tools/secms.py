#!/usr/bin/env python3
"""Exact fps from frames.csv: the avg, 98% low and high of the whole run and each section.

    secms.py PATH [PATH ...]

Each PATH is a run directory (results.json and frames.csv), a results.json (its frames.csv is
the one beside it), or a run_bench.py output directory or its median.json (each run the median
lists, from its own directory). A directory with both means its median.json, as compare.py has
it. Prints each figure to the third decimal; for a bench, each run's avg fps too, and the median
of the runs' figures.

results.json gives every fps in tenths: display precision. At 9-12 fps a tenth is about 1%, so
a real 2% change can show as one tenth or three. frames.csv has every frame's time in us, and
the figures here are the app's own (src/stats.c), unrounded:

  avg fps   the section's frames over their total time (the mean frame time's reciprocal)
  98% low   1e6 over the sorted frame time at floor(n * 0.98), clamped to the slowest frame:
            the slowest 2% are under it
  high      1e6 over the fastest frame time

Sections are results.json's (name, first_frame, last_frame); frames.csv's frame column is the
frame number, so a dev.json run that starts later reads right. A frames.csv that doesn't belong
to its results.json (another frame count, a frame missing, or a figure whose tenths, worked out
as the app works them, differ from the file's) is refused: FramesError, exit 2.

compare.py judges on these figures when both its sides have a frames.csv: one implementation.
"""
import csv
import json
import statistics
import sys
from pathlib import Path

# What a directory argument means, in order: a bench's median, then one run's results.
RESULTS_NAMES = ("median.json", "results.json")
# The figures, by results.json's names.
KEYS = ("avg_fps", "low98_fps", "high_fps")


class FramesError(ValueError):
    """A frames.csv (or a run's results.json) that can't be read, or doesn't match."""


def results_path(arg):
    """The results file a PATH argument means: a directory's median.json or results.json, or
    the file itself. None for a directory holding neither."""
    path = Path(arg)
    if path.is_dir():
        for name in RESULTS_NAMES:
            if (path / name).is_file():
                return path / name
        return None
    return path


def read_frames(path):
    """frames.csv as {frame number: us}, in file order. Every frame number follows the last,
    and every time is a whole number of us over 0."""
    times = {}
    try:
        with open(path, newline="") as f:
            rows = csv.reader(f)
            if next(rows, None) != ["frame", "us"]:
                raise FramesError(f"{path}: not a frames.csv (no frame,us header)")
            for line, row in enumerate(rows, 2):
                try:
                    frame, us = (int(v) for v in row)
                except ValueError:
                    raise FramesError(f"{path}:{line}: not two whole numbers: {row}") from None
                if times and frame != prev + 1:
                    raise FramesError(f"{path}:{line}: frame {frame} after frame {prev}")
                if us <= 0:
                    raise FramesError(f"{path}:{line}: frame {frame} took {us} us")
                times[frame] = us
                prev = frame
    except (OSError, csv.Error, UnicodeDecodeError) as e:
        raise FramesError(f"{path}: {e}") from None
    if not times:
        raise FramesError(f"{path}: no frames")
    return times


def figures(times):
    """The exact figures of a list of frame times in us."""
    s = sorted(times)
    n = len(s)
    ms = sum(s) / n / 1000.0
    return {"avg_ms": ms, "avg_fps": 1000.0 / ms, "low98_fps": 1e6 / s[min(n * 98 // 100, n - 1)],
            "high_fps": 1e6 / s[0]}


def tenths(times):
    """The same figures as the app writes them, in tenths of an fps: integers, as stats.c and
    fps_tenths() work them (the mean frame time rounded half up first)."""
    s = sorted(times)
    n = len(s)

    def fps(us):
        return (10000000 + us // 2) // us

    return {"avg_fps": fps((sum(s) + n // 2) // n), "low98_fps": fps(s[min(n * 98 // 100, n - 1)]),
            "high_fps": fps(s[0])}


def sections(results):
    """[(name, first frame, last frame, its figures in results)]: the whole run, then each
    section. The whole run is every frame in frames.csv (first and last None)."""
    out = [("overall", None, None, results["overall"])]
    out += [(s["name"], s["first_frame"], s["last_frame"], s) for s in results["sections"]]
    return out


def run_figures(results, frames, where="frames.csv"):
    """{name: exact figures} for one run: its results (a results.json dict) and its frames.csv
    (read_frames). Raises FramesError unless they belong together."""
    try:
        if len(frames) != results["frames"]:
            raise FramesError(f"{where}: {len(frames)} frames, its results.json says "
                              f"{results['frames']}")
        out = {}
        for name, first, last, fig in sections(results):
            if first is None:
                times = list(frames.values())
            else:
                # frames.csv's frames follow one another (read_frames), so both ends are enough.
                if first not in frames or last not in frames or first > last:
                    raise FramesError(f"{where}: no frames {first}-{last} for {name}")
                times = [frames[f] for f in range(first, last + 1)]
            want = tenths(times)
            for key in KEYS:
                if key in fig and round(float(fig[key]) * 10) != want[key]:
                    raise FramesError(f"{where}: {name} {key} from its frames is "
                                      f"{want[key] / 10:.1f}, its results.json says {fig[key]}")
            out[name] = figures(times)
        return out
    except FramesError:
        raise
    except (KeyError, TypeError, ValueError, OverflowError) as e:
        raise FramesError(f"{where}: its results.json is not a Meander results file "
                          f"({type(e).__name__}: {e})") from None


def median(runs):
    """{name: figures}: the median of each figure over runs (a list of run_figures)."""
    return {name: {key: statistics.median(r[name][key] for r in runs) for key in runs[0][name]}
            for name in runs[0]}


def runs_of(path, data):
    """[(run directory, its results.json dict)] for the results file read (path) and what it
    holds (data): a median's listed runs (none if it lists none), or the one run itself."""
    if "median_of" not in data:
        return [(path.parent, data)]
    names = data.get("runs")
    out = []
    if not isinstance(names, list):
        return out
    for name in names:
        rdir = path.parent / str(name)
        try:
            out.append((rdir, json.loads((rdir / "results.json").read_text())))
        except (OSError, ValueError) as e:
            raise FramesError(f"{rdir / 'results.json'}: {e}") from None
    return out


def exact(path, data):
    """(per-run figures, their median, None) from the frames.csv of every run in path (a results
    file, read into data); or (None, None, why not) when a run has no frames.csv or a median
    lists no runs. Raises FramesError for a frames.csv or a run's results.json that is there but
    broken, or doesn't match."""
    path = Path(path)
    runs = runs_of(path, data)
    if not runs:
        return None, None, f"{path} lists no runs"
    try:
        names = [name for name, _, _, _ in sections(data)]
    except (KeyError, TypeError):
        raise FramesError(f"{path}: not a Meander results file") from None
    per = []
    for rdir, results in runs:
        csv_path = rdir / "frames.csv"
        if not csv_path.is_file():
            return None, None, (f"no frames.csv beside {path}" if "median_of" not in data
                                else f"no frames.csv in {rdir}")
        per.append(run_figures(results, read_frames(csv_path), str(csv_path)))
        if list(per[-1]) != names:
            raise FramesError(f"{rdir / 'results.json'}: its sections, {list(per[-1])}, are not "
                              f"{path}'s, {names}")
    return per, median(per), None


def show(arg):
    path = results_path(arg)
    if path is None:
        raise FramesError(f"{arg}: no median.json or results.json in it")
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError) as e:
        raise FramesError(f"{path}: {e}") from None
    if not isinstance(data, dict):
        raise FramesError(f"{path}: not a Meander results file")
    per, med, why = exact(path, data)
    if why:
        raise FramesError(f"{path}: {why}")
    names = [str(r) for r in data["runs"]] if "median_of" in data else []
    if names:
        what = f"median of {len(per)} run{'s' * (len(per) != 1)} ({', '.join(names)})"
    else:
        what = "one run"
    print(f"{path}: {what}")
    head = f"{'':10} {'frames':>9} {'avg ms':>8} {'avg fps':>8} {'98% low':>8} {'high':>8}"
    print(head + ("   avg fps per run" if names else ""))
    for name, first, last, _ in sections(data):  # exact() has checked every run has these
        f = med[name]
        span = "all" if first is None else f"{first}-{last}"
        line = (f"{name:10} {span:>9} {f['avg_ms']:8.3f} {f['avg_fps']:8.3f} {f['low98_fps']:8.3f} "
                f"{f['high_fps']:8.3f}")
        if names:
            line += "   " + " / ".join(f"{r[name]['avg_fps']:.3f}" for r in per)
        print(line)


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if not args or args[0] in ("-h", "--help"):
        print(__doc__)
        return 0 if args else 2
    status = 0
    for i, arg in enumerate(args):
        if i:
            print()
        try:
            show(arg)
        except FramesError as e:
            print(f"secms.py: {e}", file=sys.stderr)
            status = 2
    return status


if __name__ == "__main__":
    sys.exit(main())
