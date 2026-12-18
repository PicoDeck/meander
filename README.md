# Meander

A 3D benchmark and tech demo for PicoDeck: one continuous camera shot along a river through a
valley, ending low among flowers, drawn with the SDK's `gfx3d` on the handheld's 320 x 320 screen.
The same frames every run, so two firmware builds can be compared.

This repository holds the offline world build and the native app that plays it. It needs PicoDeck
firmware with native API 11. `PICODECK` names a PicoDeck firmware checkout for the targets that
read one (its SDK, renderer and simulator). It defaults to the firmware's gfx3d worktree,
`/home/keith/Projects/PicoDeck/picodeck/.worktrees/gfx3d-tex`, while that exists, and to the main
checkout, `/home/keith/Projects/PicoDeck/picodeck`, once it is gone (after the branch merges). Set
it to use another: `make check-render PICODECK=/path/to/picodeck`, or in the environment.

## The world

`make world` bakes everything the run draws into one file, `data/world.bin`: terrain chunks at five
levels of detail, skirts, river water, sprites, textures, the sky, the camera for every frame, what
each 15-frame segment draws, and for the reflection what it mirrors and which screen rows each frame's
water covers. The build is seeded, so it comes out byte-identical every time, which is why the file
itself isn't committed. The art is generated (below, "The art"); the build reads it from the
repository and calls no paid service.

The river reflects the sky, mountains and forest wherever its near water can be seen, from the first
frame: the land and trees standing over 5 m are drawn reflected into the water's rows, and the near
water is blended over them. Far off, where the river is seen at a shallow angle, it is drawn as
opaque ribbons instead: near water there would show the pale sky low down and look much the same
(`tools/world/visibility.py` says which water and why).

| File | What it does |
|---|---|
| `tools/world/terrain.py` | The land: height, material, light, shadow |
| `tools/world/art.py` | Tile modulators and sprite levels from the generated PNGs, the sky panorama |
| `tools/world/chunks.py` | Terrain, skirt and water meshes; where the props stand |
| `tools/world/rocks.py` | Where the rocks stand, and their meshes |
| `tools/world/path.py` | The camera, a function of the frame number |
| `tools/world/visibility.py` | What each segment lists, how thin its sprites are, and what it reflects |
| `tools/world/build_world.py` | Bakes it all, writes the file, prints the budget table |
| `tools/world/worldfile.py` | The file's format, and a reader for it |
| `tools/world/preview.py` | Draws baked frames in software, to check the look away from the device |
| `tools/hostcheck/check.c` | Runs the file through PicoDeck's real renderer on the host |
| `tools/run_bench.py`, `tools/devserial.py` | Runs the app on the device, unattended, and takes the median |
| `tools/assets/make_icon.py` | `data/icon.png`, the launcher icon: the PixelLab cosmos (`flower_pink_07`), 24x24, on the launcher's icon background; `--source` takes another flower |
| `tools/compare.py` | Compares two results: did a build get slower? |
| `tools/secms.py` | A run's or a bench's exact fps, overall and by section, from `frames.csv` |

```
pip install -r tools/requirements.txt
make world
make test
python3 tools/world/preview.py data/world.bin --frames 0,720,1700 --out /tmp/frames
make check-render
```

`make check-render` builds the firmware's `src/os/gfx3d.c` for the host into `build/hostcheck` (the
checkout is only read), with the app's own `src/world.c` and `src/run.c` over a shim of the API, and
draws all 1,800 frames as the app does, the reflection's scene included. It fails on any record
dropped for capacity, any hole in the land, any row under a reflecting frame's water top that the
land and water leave to the reflection, or any near water outside its frame's rows; and prints what
each section draws, the reflection alone, and the most records a scene needs. Add `-o DIR FRAME...`
to the program to write frames as PPM files. Without a checkout at `PICODECK` it is skipped.

`preview.py` follows the C API's rules but it isn't the renderer: colour and timing count only on
the device.

### The art

PixelLab made the sprites and the tile textures, and Tripo3D the rocks. What they made is kept in
`assets/src/` (PixelLab's PNGs in `pixellab/`, Tripo3D's models and previews in `tripo/`, each with
a `log.jsonl` of its calls), and `assets/prompts.md` holds every paid call as made: the prompt, the
settings, the files and the cost. `tools/assets/manifest.json` names the files the build reads, each
with its sha256, so a changed source fails `tests/test_assets.py`.

- **Sprites** (`art.py`): each PNG is cut to what it draws (so the sprite's box holds no more than
  it must: a sprite's every pixel costs) and made at its levels: that image, half of it, and for
  pines a quarter, for flowers about 8 x 12. Each segment draws a batch at the finest level whose
  image is at most twice as tall as its sprites show where the batch is nearest (a tree's levels,
  1.5 times: `visibility.LEVEL_MINIFY`); flowers and tufts choose by quarter of their 8 m cell,
  splitting the cell's first N, so the thinning is the same. After those come two smaller levels
  that no batch names (flowers and tufts about 6 and 3 pixels tall, pines 12 and 6), each pixel
  the colour that covers most of what it stands for, so a far flower stays a dot of its own colour
  rather than a blend. The app draws each sprite from the finest level of its variant at most
  `RUN_SPRITE_MINIFY` (3) times as tall as the sprite shows (`run.c`, from the images' `coarser`
  counts), so an image is never sampled a pixel in many, which twinkled as the sprite moved.
- **Tiles** (`art.py`): each 64 x 64 PNG is made to repeat (blended with itself moved half a tile),
  its contrast set by the manifest, and divided by its mean: a modulator, as before.
- **Rocks** (`tools/assets/mesh_bake.py`, with `trimesh`): each model is reduced to three levels of
  detail, the first at most 300 triangles, its texture's colour baked into the vertices, written to
  `assets/rocks/NAME.npz`. `rocks.py` places 60 along the river (52 rocks, 8 boulders), cuts each at
  the water and the ground under it, lights it as the land is lit, maps the rock tile on it, and
  makes a mesh per rock and level (kind 3 in the file). A segment lists a rock in view over land
  fine enough to have a shoreline, at level 0 nearer than 12 m and 1 nearer than 30 m.

To make more (keys in `PIXELLAB_API_KEY` and `TRIPO3D_API_KEY`; each call is logged and costs):

```
python3 -m venv tools/.venv && tools/.venv/bin/pip install -r tools/requirements.txt
tools/.venv/bin/python tools/assets/pixellab_gen.py balance
tools/.venv/bin/python tools/assets/pixellab_gen.py pro NAME --size 48x64 --no-bg --desc "..."
tools/.venv/bin/python tools/assets/tripo_gen.py model NAME --prompt "..."
tools/.venv/bin/python tools/assets/mesh_bake.py      # after naming a model in the manifest
```

### The music

Comfy Cloud made six candidates from one calm-orchestral prompt (210 s): three by ACE-Step 1.5 XL
Turbo (free GPU time) and three by Sonilo (paid, 427.71 credits). The app plays `music-6`, the
owner's pick by ear; it is the only one in the tree (`assets/src/music-6.mp3`). The other five were
removed at Review 3 (2026-11-08), from the tree and from the history, before the repository's first push.
`tools/assets/music.md` holds the prompts, the settings, the seeds, what each run used, the
objective checks made on the first three, and the choice. `tools/assets/prep_music.sh` makes each
into what the app plays, `assets/src/music-N.qoa`: mixed to mono, loudness-normalised to -16 LUFS
(true peak at most -1.5 dBTP), resampled to 22.05 kHz and encoded as QOA (needs ffmpeg and
`qoaconv`); it copies the default's to `data/music.qoa`, which is committed and which `make stage`
puts beside `main.elf`. The same sources give the same files, byte for byte, with the same ffmpeg,
soxr and `qoaconv` (`music.md` names the versions that made the committed file; others may differ
in bytes). To play another candidate, make it again from the settings in `music.md` (the Sonilo
ones are paid) and put its `.mp3` in `assets/src/`, then:

```
tools/assets/prep_music.sh 3    # data/music.qoa from music-3 (with no number: music-6, DEFAULT)
make stage                      # then push_app(build/stage/meander) as below
```

## The app

A native C app (`net.picodeck.meander`), built like PicoDeck's other native apps: softfp on the
single-precision FPU, `-ffp-contract=off`, `-O2`. It checks the firmware's API version, loads
`world.bin` behind a loading screen, draws the first frame once untimed (so the renderer has its
memory before the clock starts), then plays the frames: each one a function of its number, drawn,
presented and the OS polled, with the idle timer reset so the screen stays lit. A frame that reflects
is two scenes: what it mirrors, reflected and clipped to the water's rows, then the frame itself with
the near water blended over that. The water's texture scrolls 0.004 repeats a frame. The music,
`music.qoa` beside `main.elf` (above, "The music"), starts just before the first frame and loops;
nothing touches it while the frames are timed, and the app notes whether it played the whole run.
After the last frame the app writes the results and shows them until a key, and the music fades
out there, its volume from 100 to 0 in ten steps over 3 s, and stops. Without the file, with one
the player can't play, or with a path too long to hold (over 159 characters, which PicoDeck's
127-character app directories never reach), the run goes on silent. The system menu's Exit leaves
at once, while loading or during the run, and a run that does not finish writes nothing.

| File | What it does |
|---|---|
| `src/main.c` | Startup checks, the loading screen's progress, the music, the run and its results |
| `src/dev.c` | Reads `dev.json`; the track's path (`dev.json`'s music or the app's own, never one cut short) |
| `src/world.c` | Reads `world.bin` into the renderer and checks every index a frame follows |
| `src/run.c` | A frame (its reflection's scene first); the timed loop: times, stage timers, CRCs |
| `src/stats.c` | Frame-time figures, CRC-32, and the one number format the screen and files use |
| `src/results.c` | `results.json` and `frames.csv` |
| `src/screen.c` | The message and loading screens, the results screen and the music's fade on it |
| `sdk/native/` | PicoDeck's native SDK files, copied by `make sync-sdk` |

```
make            # build/main.elf
make stage      # build/stage/meander: main.elf, app.json, world.bin, music.qoa and icon.png when there
make package    # build/picodeck-meander-v<version>.zip: the staged app, for the store
make main.wasm  # build/main.wasm: the browser build, for PicoDeck/web-sim (needs Emscripten, EMSDK)
make web-stage  # build/web/meander: the staged app plus main.wasm, for a local web-sim test build
make test-host  # tests/test_stats.c, tests/test_load.c and tests/test_screen.c on the host
make test-sim   # tests/test_smoke.py and tests/test_results.py: the app in PicoDeck's simulator
make sync-sdk   # copy the SDK from PICODECK; commit the result
```

`make stage` adds two fields to the staged `app.json`: `version`, from `MEANDER_APP_VERSION` in
`src/results.h` (so `results.json` and the launcher always agree; the repository's `app.json` says
the same version for the store, and stage stops if the two differ),
and `min_psram_kb`, `world.bin`'s size plus 1.25 MB, so it follows the art (on the device the app
held the world plus 1,136 KB of the launcher's largest block at its first frame). It copies
`data/music.qoa` in as `music.qoa` when that file is there, and stages without music otherwise (the
runs then record `"music": false`). It also copies `data/icon.png` in as `icon.png`, the launcher's icon (opaque 24x24, made by `tools/assets/make_icon.py` from the PixelLab cosmos, on (12, 16, 48)). Stage on a device with the PicoDeck MCP's
`push_app(build/stage/meander, ...)`.

`make test-host` builds with `HOSTCC` (gcc by default, which has no sanitizer runtimes here); for
the sanitizers, `make test-host HOSTCC=clang HOST_SAN=-fsanitize=address,undefined`. The simulator
tests read the checkout only from `PICODECK`, which `make test-sim` sets; run directly without it,
they skip and say why.

### Results

A complete run writes two files to `/data/net.picodeck.meander/`, after the last frame (nothing
touches the card while it is timed). Every launch deletes both first, before anything that can
stop it, so a launch that does not complete leaves none:

- `results.json`: the design's format (section 7), plus `interrupted`, `music` (true when the track
  was playing just before the first frame and still playing after the last: one that stops mid-run,
  or never starts, makes it false), `overflow` (records the renderer dropped over the run), `dev`
  and `low_power` (the battery under 15%). A frame's time runs from its start to the next frame's,
  the present and `sys->poll()` included; `run_ms` is their sum. `stages_avg_ms` comes from the
  app's own timers, as `getStats` has no times: `geometry` the camera and draw calls, `raster`
  `end`, `present` the time `flush` blocks and `poll` the poll. On the device `present` reads about
  0, and that is right: the transfer to the panel (about 16 ms, 100 MHz SPI at 300 MHz) runs in the
  background. A reflecting frame's two scenes count together, in the stages and in `tris_avg`,
  `sprites_avg` and `pixels_avg`. A section covers only the frames run in it, and its `fingerprint`
  is the CRC-32 of its first and last frame's back-buffer CRCs, taken before the present and off the
  clock. `battery_pct` is `null` when the battery has not been read yet. Its fps and ms figures
  are in tenths: display precision, what the screen shows. At 9-12 fps a tenth is about 1%, so a
  real 2.4% loss can show as 1.96%; `frames.csv` holds the exact figures (below).
- `frames.csv`: `frame,us`, then a line per frame: the frame number and its time in us, which
  every figure in `results.json` comes from. `tools/secms.py` works out the exact ones, and
  `tools/compare.py` judges on those.

A frame over 2 s, or a `sys->poll()` over 500 ms (the system menu opens inside it), marks the run
`"interrupted": true`; it still finishes and writes. The app logs `MEANDER done` once the files are
written, or `MEANDER write failed`; either comes once, and only for a run that reached its last
frame.

### dev.json

`/data/net.picodeck.meander/dev.json` is for tests and reviews. Without it the run is the full,
normal one. It may set `first_frame` and `frames_limit` (integers), `music` (a path: the track to
play in place of the app's own `music.qoa`), `fail_write` (true: writing `results.json` fails as a
full card would, so the screen says it was not saved) and `hold` (true: the last frame stays on
screen until a key, before the results screen, to be looked at or screenshotted with the timing
over); any field that is missing or not of its type is ignored, so a malformed file gives the full
run. Any `dev.json` at all marks the results `"dev": true`. A `first_frame` past the last frame
starts at 0. The app logs what it read (`MEANDER dev.json: ...`).

The app logs `MEANDER loaded in N ms ...` (with the firmware, clock and PSRAM figures) and then
`MEANDER music: PATH, playing` (or `not playing`, or `MEANDER music: its path is over 159
characters, not playing`) before the first frame, `MEANDER end: N frames
...` after the last, then `MEANDER hold: frame N, until a key` when it holds, and `MEANDER music:
faded out` when the fade on the results screen ends. On the device a native app's log line has no
`[APP]` prefix.

## Running it on the device and comparing builds

```
pip install -r tools/requirements.txt
make stage    # then the PicoDeck MCP's push_app(build/stage/meander), below
python3 tools/run_bench.py --device /dev/serial/by-id/<PicoDeck device> --runs 3 --out build/bench/a
python3 tools/compare.py build/bench/a build/bench/b
python3 tools/secms.py build/bench/a          # the exact fps, run by run and the median
python3 -m pytest tests/test_compare.py       # the three scripts' logic, no device
```

`push_app(build/stage/meander)` installs `/apps/meander`, and the launcher lists it: it reads
`app.json` at boot or at an app's exit, so a first install shows after a reboot. Meander is not in
the store.

`tools/run_bench.py` runs the app installed at `/apps/meander` unattended, launched by its id,
`net.picodeck.meander`. Each run reboots the device (a fresh heap), reads the boot log for 25 s,
checks it is at the launcher, launches, and then only listens until `MEANDER done` or `MEANDER
write failed` (or 8 minutes), because a dev command stalls a running app. Then one `audiostat` for
the underruns, both files pulled, and `exit`. It must hold the serial port alone, and refuses to
start while another program has it open (for the PicoDeck MCP, call `stop_log_capture` first and
make no MCP device calls meanwhile). It also refuses a device with a `dev.json` in the app's data
folder.

The output directory has a `run-N/` per run (`results.json`, `frames.csv`, `serial.log` with the
whole device log of that run, boot included, and `run.json`, the script's record), and
`median.json`: results.json's shape with the median of every measured figure; `overflow` the most
of any run; `interrupted`, `dev` and `low_power` true if any run's was; `underruns` the most of
any run (null if one could not be read); and what must match in every run (app version, firmware,
clock, frames, sections, fingerprints) carried over. A run that did not complete gets a
`note.txt`, and what the data folder held after it is kept only as `stale-results.json` and
`stale-frames.csv` (it may be an earlier run's), which `compare.py` never reads; a complete run
whose `frames.csv` could not be pulled gets a `note.txt` too. A failed run is left out of the
figures but listed in `failed_runs`; that, runs that disagree on
what must match, or a clock other than the one asked for make `median.json` say `"trustworthy":
false` with its `problems`, and the script exit non-zero.

`--clock KHZ` (test only) runs at another clock, to check that a slower run is flagged: it writes a
copy of the device's `app.json` with that `system_clock_khz` for the runs and puts the original back
afterwards, also when a run fails or the script is stopped.

`tools/compare.py A B` takes two results files or directories (a bench's `median.json`, or one
run's `results.json`) and prints the avg and 98% low fps of the whole run and each section, B's
change from A, and each section's fingerprint. Exit 0: no slowdown. Exit 1: B slower than A by more
than the threshold in either figure, overall or in any section, or a changed fingerprint (unless
`--ignore-fingerprints`). Exit 2, which wins: not comparable or not to be trusted (a different app
version, frame count or clock, music on one side only, either side interrupted, overflowing, a dev
run, on low power, an untrustworthy median, or a `frames.csv` that doesn't belong to its
`results.json`). `--ignore-clock` allows the clock to differ.

compare.py judges on the exact figures from `frames.csv` when both sides have one: a run's is
beside its `results.json`; for a bench, each run's figures are worked out from its own `frames.csv`
and then the median of the runs taken, as `median.json` takes it. It prints them to the third
decimal. When a side has only a `results.json` (no `frames.csv` beside it, or a bench run without
one), both sides are judged on `results.json`'s tenths, as before, and a `note:` line says so; at
these frame rates the tenths can pass a real 2.4% loss (shown as 1.96%) or show a 1.6% one as
1.94%.

`tools/secms.py PATH...` prints those exact figures for a run or a bench (the same arguments as
compare.py): each section's frames, avg ms, avg fps, 98% low and high, to the third decimal, and
for a bench each run's avg fps and the median. The arithmetic is the app's (`src/stats.c`),
unrounded: avg fps is the frames over their total time; the 98% low is 1e6 over the sorted frame
time at floor(0.98 n), clamped to the slowest; high is 1e6 over the fastest. compare.py uses its
functions, so there is one implementation. A `frames.csv` whose frame count or tenths, worked out
as the app works them, differ from its `results.json` is refused (exit 2).

## Releases

Meander is in the PicoDeck store (it needs firmware 0.7.0: `min_firmware` in `app.json`) and on
picodeck.net/try. To release, set the version in `src/results.h` and `app.json` and push a
`v<version>` tag: CI (`.github/workflows/build.yml`) builds the world, runs `make test` and
`make test-host`, and publishes `picodeck-meander-v<version>.zip` and `main.wasm`. The store picks
the release up from the repository's `picodeck-app` topic; web-sim pins the zip and `main.wasm` by
SHA-256 in its `apps.json`.
