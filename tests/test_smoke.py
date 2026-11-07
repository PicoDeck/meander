"""Meander in PicoDeck's simulator: it loads world.bin and draws, and without it says so.

The fixtures (conftest.py) stage the app as `make stage` builds it, on a card in a temp dir,
and start the simulator from $PICODECK: these tests skip, saying why, without it.

The simulator proves the app's logic, never its colour or timing: those are the device's.
"""
import time

from conftest import no_app_error


def _rows_mean(img, y0, y1):
    px = [img.getpixel((x, y)) for y in range(y0, y1) for x in range(0, img.width, 2)]
    return tuple(sum(p[i] for p in px) / len(px) for i in range(3))


def test_loads_and_draws(card, start_sim):
    """A frame of the run as the screen shows it: sky above, ground below. The run is long
    enough to catch one before the results screen; Exit then leaves at once."""
    sd = card(dev={"frames_limit": 600})
    sim = start_sim(sd)
    sim.launch_app("meander")
    sim.wait_for_log(r"MEANDER loaded", timeout=60)
    sim.wait_frames(5, timeout=30)
    img = sim.screenshot_pil().convert("RGB")
    assert sim.call("get_running_app")["running"]
    colours = img.getcolors(img.width * img.height)
    assert len(colours) > 200, "the screen is nearly one colour"
    r, g, b = _rows_mean(img, 0, 40)
    assert b > r and b > g, f"the top rows are not sky: {(r, g, b)}"
    r, g, b = _rows_mean(img, 280, 320)
    assert g > r and g > b, f"the bottom rows are not ground: {(r, g, b)}"
    sim.exit_app()
    out = sim.wait_for_exit(timeout=30)
    assert out["result"] == "returned", out
    no_app_error(sd)


def test_missing_world_message(card, start_sim):
    sd = card(world=False)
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
    no_app_error(sd)
