"""Meander's results in PicoDeck's simulator: results.json and frames.csv after a complete run,
what an early exit and the system menu do to them, the fingerprints, a failed write, and the
music's flag.

A run here is 20 frames (dev.json's frames_limit), unless a test needs one long enough to act on
mid-run. The figures are checked against frames.csv and the app's own arithmetic, never as
times: the simulator proves the app's logic, never its timing.

tests/fixtures/tone.qoa is 3 s of a 440 Hz tone, 22.05 kHz mono, made with Python's wave module
(66,150 samples of int(8000 * sin(2 pi 440 i / 22050))) and `qoaconv tone.wav tone.qoa`. The
music tests cut it into the tracks they need (_blip, _broken).

The simulator's audio runs on the wall clock (simulator/CLAUDE.md: virtual time leaves Core 1
and the audio real-time), while the frames run as fast as the simulator draws them: about 16 ms
each here. A music test that needs the track to do something mid-run holds the run instead (the
system menu, or dev.json's hold), so it never depends on how fast the frames are.
"""
import csv
import json
import re
import time

from conftest import APP_ID, ROOT, STAGE, no_app_error

# The design's section 7, and the brief's additions at the top level.
TOP = {"format", "app_version", "firmware", "frames", "load_ms", "run_ms", "battery_pct", "overall",
       "stages_avg_ms", "sections", "interrupted", "music", "overflow", "dev", "low_power"}
FIRMWARE = {"api_version", "build", "clock_khz"}
STAGES = {"geometry", "raster", "present"}
SECTION = {"name", "first_frame", "last_frame", "avg_fps", "low98_fps", "high_fps", "tris_avg",
           "sprites_avg", "pixels_avg", "fingerprint"}

TONE = ROOT / "tests" / "fixtures" / "tone.qoa"
# A QOA file: an 8-byte header ("qoaf", samples), then frames of 5,120 samples, each a mono
# frame's 8-byte header (channels, rate, samples, size), 16 bytes of LMS state and 256 slices.
QOA_HEADER = 8
QOA_FRAME = 8 + 16 + 256 * 8
BLIP_MS = 5120 * 1000 // 22050  # one frame of tone: 232 ms

# The results screen's status line (src/screen.c): "Saved" in green, a failure in amber.
STATUS_ROWS = range(264, 288)
SAVED = (120, 200, 120)
WARN = (232, 168, 72)


def _data(sd):
    return sd / "data" / APP_ID


def _run(sim, timeout=120):
    """Launches the app and waits for the run's last log line; returns this launch's log."""
    sim.clear_log()
    sim.launch_app("meander")
    sim.wait_for_log(r"MEANDER (done|write failed)", timeout=timeout)
    return [e.get("text", "") for e in sim.get_log_lines()]


def _leave(sim):
    """The results screen waits for a key; Esc returns to the launcher."""
    time.sleep(0.5)
    assert sim.call("get_running_app")["running"], "the results screen did not wait for a key"
    sim.keypress("esc")
    out = sim.wait_for_exit(timeout=30)
    assert out["result"] == "returned", out


def _read(sd):
    res = json.loads((_data(sd) / "results.json").read_text())
    with open(_data(sd) / "frames.csv", newline="") as f:
        rows = list(csv.reader(f))
    return res, rows


# The app's arithmetic (src/stats.c), in Python.
def _fps(us):
    return ((10_000_000 + us // 2) // us) / 10


def _ms(us):
    return ((us + 50) // 100) / 10


def _figures(times):
    """avg (rounded half up), the 98% frame (sorted, at floor(n * 0.98)), min and max."""
    s = sorted(times)
    n = len(s)
    return (sum(s) + n // 2) // n, s[min(n * 98 // 100, n - 1)], s[0], s[-1]


def _near(img, rows, colour, tol=10):
    """How many pixels in `rows` are within `tol` of `colour` in every channel."""
    return sum(1 for y in rows for x in range(img.width)
               if all(abs(a - b) <= tol for a, b in zip(img.getpixel((x, y)), colour)))


def test_json_valid_and_complete(card, start_sim):
    # Frames 230-249: the last ten of overlook and the first ten of descent.
    sd = card(dev={"first_frame": 230, "frames_limit": 20})
    sim = start_sim(sd)
    log = _run(sim)
    assert sum("MEANDER done" in line for line in log) == 1, log
    assert not any("MEANDER write failed" in line for line in log), log

    res, rows = _read(sd)
    assert TOP <= res.keys(), TOP - res.keys()
    assert res["format"] == 1
    assert res["app_version"] == json.loads((STAGE / "app.json").read_text())["version"]
    assert FIRMWARE <= res["firmware"].keys()
    assert res["firmware"]["api_version"] >= 11  # gfx3d with textures; later APIs only add
    assert isinstance(res["firmware"]["build"], str) and res["firmware"]["build"]
    assert res["firmware"]["clock_khz"] > 0
    assert res["frames"] == 20
    assert (res["interrupted"], res["music"], res["dev"], res["low_power"], res["overflow"]) == \
        (False, False, True, False, 0)
    assert res["battery_pct"] == 100  # the simulator's
    assert isinstance(res["load_ms"], int) and res["load_ms"] > 0

    # frames.csv: a header, then a line per frame run, in order.
    assert rows[0] == ["frame", "us"]
    assert len(rows) == 1 + 20
    assert [int(r[0]) for r in rows[1:]] == list(range(230, 250))
    times = [int(r[1]) for r in rows[1:]]
    assert all(t > 0 for t in times)

    avg, p98, low, high = _figures(times)
    assert res["overall"] == {"avg_fps": _fps(avg), "low98_fps": _fps(p98), "high_fps": _fps(low),
                              "avg_ms": _ms(avg), "p98_ms": _ms(p98), "min_ms": _ms(low),
                              "max_ms": _ms(high)}
    assert res["run_ms"] == (sum(times) + 500) // 1000
    stages = res["stages_avg_ms"]
    assert STAGES <= stages.keys()
    assert all(v >= 0 for v in stages.values())
    assert sum(stages.values()) <= res["overall"]["avg_ms"] + 0.5, "the stages are parts of a frame"

    # Each section covers only the frames run in it; together they are the run.
    secs = res["sections"]
    assert [(s["name"], s["first_frame"], s["last_frame"]) for s in secs] == \
        [("overlook", 230, 239), ("descent", 240, 249)]
    assert sum(s["last_frame"] - s["first_frame"] + 1 for s in secs) == res["frames"]
    for s in secs:
        assert SECTION <= s.keys(), SECTION - s.keys()
        a, p, low, _ = _figures(times[s["first_frame"] - 230:s["last_frame"] - 230 + 1])
        assert (s["avg_fps"], s["low98_fps"], s["high_fps"]) == (_fps(a), _fps(p), _fps(low)), s
        assert re.fullmatch(r"[0-9a-f]{8}", s["fingerprint"]), s
        assert s["tris_avg"] > 0 and s["sprites_avg"] >= 0 and s["pixels_avg"] > 0, s

    img = sim.screenshot_pil().convert("RGB")
    assert _near(img, STATUS_ROWS, SAVED) > 30, "the results screen does not say Saved"
    assert _near(img, STATUS_ROWS, WARN) == 0
    _leave(sim)
    no_app_error(sd)


def test_old_results_deleted_on_abandon(card, start_sim):
    sd = card(dev={"frames_limit": 20})
    sim = start_sim(sd)
    _run(sim)
    assert (_data(sd) / "results.json").exists() and (_data(sd) / "frames.csv").exists()
    _leave(sim)

    (_data(sd) / "dev.json").write_text("{}")  # the whole run this time, too long to finish here
    sim.clear_log()
    sim.launch_app("meander")
    sim.wait_for_log(r"MEANDER loaded", timeout=60)
    sim.wait_frames(5, timeout=30)
    assert not (_data(sd) / "results.json").exists(), "the last run's results outlived its start"
    sim.exit_app()
    out = sim.wait_for_exit(timeout=30)
    assert out["result"] == "returned", out
    assert not (_data(sd) / "results.json").exists()
    assert not (_data(sd) / "frames.csv").exists()
    log = [e.get("text", "") for e in sim.get_log_lines()]
    assert not any(re.search(r"MEANDER (done|write failed|end)", line) for line in log), log
    no_app_error(sd)


def test_failed_launch_leaves_no_results(card, start_sim):
    """A launch that stops before the run (here: no world.bin) still deletes the last run's
    files, so a script never reads them as this launch's."""
    sd = card(world=False)
    _data(sd).mkdir()
    (_data(sd) / "results.json").write_text('{"format": 1}')
    (_data(sd) / "frames.csv").write_text("frame,us\n0,1\n")
    sim = start_sim(sd)
    sim.launch_app("meander")
    sim.wait_for_log(r"MEANDER message: .*world\.bin", timeout=60)
    assert not (_data(sd) / "results.json").exists(), "a failed launch left the last results.json"
    assert not (_data(sd) / "frames.csv").exists(), "a failed launch left the last frames.csv"
    sim.keypress("esc")
    out = sim.wait_for_exit(timeout=30)
    assert out["result"] == "returned", out
    no_app_error(sd)


def test_menu_marks_interrupted(card, start_sim):
    sd = card(dev={"frames_limit": 400})
    sim = start_sim(sd)
    sim.clear_log()
    sim.launch_app("meander")
    sim.wait_for_log(r"MEANDER loaded", timeout=60)
    sim.wait_frames(5, timeout=30)
    sim.keypress("menu")
    time.sleep(3.0)
    sim.keypress("esc")  # closes the menu; the run goes on
    sim.wait_for_log(r"MEANDER done", timeout=120)

    res, rows = _read(sd)
    assert res["interrupted"] is True
    assert res["frames"] == 400
    assert max(int(r[1]) for r in rows[1:]) >= 2_900_000, "no frame held the menu's 3 s"
    _leave(sim)
    no_app_error(sd)


def test_same_run_same_fingerprints(card, start_sim):
    sd = card(dev={"first_frame": 230, "frames_limit": 20})
    sim = start_sim(sd)
    prints = []
    for _ in range(2):
        _run(sim)
        res, _ = _read(sd)
        prints.append([s["fingerprint"] for s in res["sections"]])
        _leave(sim)
    assert prints[0] == prints[1]
    assert len(set(prints[0])) == 2, "two sections, two different pairs of frames"

    # A frame is a function of its number alone: starting at 231 changes overlook's first frame,
    # and leaves descent's (240 and 249) as they were.
    (_data(sd) / "dev.json").write_text(json.dumps({"first_frame": 231, "frames_limit": 19}))
    _run(sim)
    res, _ = _read(sd)
    assert res["sections"][0]["fingerprint"] != prints[0][0]
    assert res["sections"][1]["fingerprint"] == prints[0][1]
    _leave(sim)


def test_write_failure_shown(card, start_sim):
    sd = card(dev={"frames_limit": 5, "fail_write": True})
    sim = start_sim(sd)
    log = _run(sim)
    assert sum("MEANDER write failed" in line for line in log) == 1, log
    assert not any("MEANDER done" in line for line in log), log
    # frames.csv is written first: the failure at results.json takes it away again.
    assert not (_data(sd) / "results.json").exists()
    assert not (_data(sd) / "frames.csv").exists()

    img = sim.screenshot_pil().convert("RGB")
    assert _near(img, STATUS_ROWS, WARN) > 30, "the results screen does not say it was not saved"
    assert _near(img, STATUS_ROWS, SAVED) == 0
    _leave(sim)
    no_app_error(sd)


def test_missing_music_recorded(card, start_sim):
    """dev.json's music names a file the card doesn't have: the run goes on without it, completes,
    and says "music": false."""
    sd = card(dev={"frames_limit": 20, "music": f"/data/{APP_ID}/none.qoa"})
    sim = start_sim(sd)
    log = _run(sim)
    assert sum("MEANDER done" in line for line in log) == 1, log
    assert any(re.search(r"MEANDER music: /data/[^ ]+/none\.qoa, not playing", line) for line in log), log
    res, rows = _read(sd)
    assert res["music"] is False
    assert (res["frames"], res["interrupted"], res["dev"]) == (20, False, True)
    assert len(rows) == 1 + 20
    _leave(sim)
    no_app_error(sd)


def _frame_header(data, at):
    """(channels, rate, samples) of the QOA frame header at `at`."""
    return data[at], int.from_bytes(data[at + 1:at + 4], "big"), int.from_bytes(data[at + 4:at + 6], "big")


def _blip(tmp_path):
    """tone.qoa's first frame alone, as a whole file: 5,120 samples, BLIP_MS of tone."""
    data = TONE.read_bytes()
    assert data[:4] == b"qoaf" and _frame_header(data, QOA_HEADER) == (1, 22050, 5120), "not tone.qoa's layout"
    blip = tmp_path / "blip.qoa"
    blip.write_bytes(b"qoaf" + (5120).to_bytes(4, "big") + data[QOA_HEADER:QOA_HEADER + QOA_FRAME])
    return blip


def _broken(tmp_path):
    """tone.qoa with its second frame corrupt, where the player ends the stream (a frame it can't
    decode mid-file finishes it): the track stops BLIP_MS in."""
    data = bytearray(TONE.read_bytes())
    second = QOA_HEADER + QOA_FRAME
    assert _frame_header(data, second)[:2] == (1, 22050), "not the second frame's header: one channel at 22.05 kHz"
    data[second] = 2  # two channels: not this file's
    broken = tmp_path / "broken.qoa"
    broken.write_bytes(data)
    return broken


def _audiostat(sim, field):
    """One figure of the `audiostat` dev command (src/dev_ops.c), served by the app's poll."""
    out = sim.call("dev_command", {"cmd": "audiostat"})["output"]
    return int(re.search(rf"\b{field}=(-?\d+)", out).group(1))


def test_music_flag_true(card, start_sim):
    """dev.json's music names a QOA on the card: it plays from just before the first frame, is
    still playing after the last one (3 s of tone outlasts these 20 frames here), and results.json
    says "music": true. test_music_loops is the one whose track loops."""
    track = f"/data/{APP_ID}/tone.qoa"
    sd = card(dev={"frames_limit": 20, "music": track}, files={track.lstrip("/"): TONE})
    sim = start_sim(sd)
    log = _run(sim)
    assert any(f"MEANDER music: {track}, playing" in line for line in log), log
    res, _ = _read(sd)
    assert res["music"] is True
    _leave(sim)
    no_app_error(sd)


def test_music_loops(card, start_sim, tmp_path):
    """A track shorter than the run loops: BLIP_MS of tone under 240 frames. It is still playing
    after the last frame, so "music": true, only because it went round (a track played once would
    have ended long before), and the stream counts the loop points (audiostat's stream_loops)."""
    track = f"/data/{APP_ID}/blip.qoa"
    sd = card(dev={"frames_limit": 240, "music": track}, files={track.lstrip("/"): _blip(tmp_path)})
    sim = start_sim(sd)
    log = _run(sim)
    assert any(f"MEANDER music: {track}, playing" in line for line in log), log
    res, _ = _read(sd)
    assert res["run_ms"] > 4 * BLIP_MS, \
        f"a {res['run_ms']} ms run is too short to show a {BLIP_MS} ms track looping: raise frames_limit"
    assert res["music"] is True
    assert _audiostat(sim, "stream_loops") >= 1
    _leave(sim)
    no_app_error(sd)


def test_music_fades_out_and_stops(card, start_sim):
    """On the results screen the music fades out over 3 s and then is stopped: the stream is on at
    the last frame (dev.json's hold keeps it there, playing, until a key) and off once the fade has
    ended, while the screen still waits for a key. The fade's volume steps, 100 down to 0, are
    tests/test_screen.c's: the simulator can't read a player's volume."""
    track = f"/data/{APP_ID}/tone.qoa"
    sd = card(dev={"frames_limit": 20, "music": track, "hold": True}, files={track.lstrip("/"): TONE})
    sim = start_sim(sd)
    sim.clear_log()
    sim.launch_app("meander")
    sim.wait_for_log(r"MEANDER hold", timeout=120)
    assert sim.call("get_audio_state")["stream_active"] is True, "no music playing at the last frame"
    sim.keypress("up")  # on to the results screen
    sim.wait_for_log(r"MEANDER done", timeout=30)
    sim.wait_for_log(r"MEANDER music: faded out", timeout=20)
    assert sim.call("get_running_app")["running"], "the results screen did not wait for a key"
    assert sim.call("get_audio_state")["stream_active"] is False, "the fade ended with the music still on"
    res, _ = _read(sd)
    assert res["music"] is True
    _leave(sim)
    no_app_error(sd)


def test_music_stopping_mid_run_is_not_music(card, start_sim, tmp_path):
    """A track that stops during the run makes no music run: playing at the first frame, but not
    after the last, so "music": false. Here it stops BLIP_MS in (_broken).

    The run is held mid-run, the system menu open for 2 s with no frame drawn, so the track stops
    between the first frame and the last however fast the simulator draws them: its audio runs on
    the wall clock, and 2 s is over eight times what it plays. The hold marks the run interrupted,
    which is what shows it came mid-run."""
    track = f"/data/{APP_ID}/broken.qoa"
    sd = card(dev={"frames_limit": 120, "music": track}, files={track.lstrip("/"): _broken(tmp_path)})
    sim = start_sim(sd)
    sim.clear_log()
    sim.launch_app("meander")
    sim.wait_for_log(re.escape(f"MEANDER music: {track}, playing"), timeout=60)
    sim.wait_frames(3, timeout=30)
    sim.keypress("menu")
    time.sleep(2.0)
    sim.keypress("esc")  # closes the menu; the run goes on
    sim.wait_for_log(r"MEANDER done", timeout=120)
    res, _ = _read(sd)
    assert res["frames"] == 120
    assert res["interrupted"] is True, "the menu did not hold the run"
    assert res["music"] is False
    _leave(sim)
    no_app_error(sd)


def test_own_track_plays(card, start_sim):
    """With no music in dev.json, the app plays its own track, music.qoa in its directory. A key
    during the fade leaves at once: the music stops with the app, never having faded out."""
    sd = card(dev={"frames_limit": 20}, files={"apps/meander/music.qoa": TONE})
    sim = start_sim(sd)
    log = _run(sim)
    assert any(re.search(r"MEANDER music: /apps/meander/music\.qoa, playing", line) for line in log), log
    res, _ = _read(sd)
    assert res["music"] is True
    _leave(sim)  # half a second into the 3 s fade
    log = [e.get("text", "") for e in sim.get_log_lines()]
    assert not any("MEANDER music: faded out" in line for line in log), log
    no_app_error(sd)
