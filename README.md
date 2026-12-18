# Meander

A short flight down a river valley, drawn in real 3D on the PicoDeck's 320 x 320 screen. The
camera starts high above the valley, follows the river past mountains, pine forest and rocks, with
the sky and trees reflected in the water, and comes to rest low among the wildflowers. Calm
orchestral music plays along.

Meander is also a benchmark. Every run draws exactly the same frames, so running it on two firmware
builds shows which one is faster.

## Watching it

Install Meander from the PicoDeck store (it needs firmware 0.7.0 or later), or try it in a browser
at picodeck.net/try. The flight takes two to three minutes. At the end, a results screen shows
how smoothly it ran, overall and for each part of the route: the overlook, the descent, the river,
the pines, the meadow and the flowers. Press any key to leave. You can also leave at any time from
the system menu.

Each finished run saves its results to `/data/net.picodeck.meander/`.

## How it's made

- **The world** is built ahead of time on a computer, by the Python tools in `tools/world/`, and
  baked into a single file, `data/world.bin`: the landscape, the river, the trees and flowers, the
  sky, and the camera's path. The build always gives the same file.
- **The art** was generated: the trees, flowers and ground textures by PixelLab, the rocks by
  Tripo3D, and the music by Comfy Cloud. The originals and the prompts that made them are in
  `assets/`.
- **The app** is written in C (`src/`) and draws with PicoDeck's built-in 3D renderer.

## Building it

You need Python 3 and the Arm GCC toolchain (`arm-none-eabi-gcc`). The PicoDeck SDK files the app
needs are already in `sdk/native/`.

```
pip install -r tools/requirements.txt
make world      # build data/world.bin
make test       # check the world and the art
make stage      # put the app together in build/stage/meander
```

A few extra checks, such as running every frame through the real renderer on your computer
(`make check-render`), also need a PicoDeck firmware checkout; set `PICODECK` to its folder.

Copy `build/stage/meander` to `/apps/meander` on the device, for example with the PicoDeck MCP's
`push_app`. The launcher shows a newly installed app after a reboot.

## Comparing two firmware builds

With the app installed and the device on USB:

```
python3 tools/run_bench.py --device /dev/serial/by-id/<your PicoDeck> --runs 3 --out build/bench/a
# flash the other firmware, then run it again into build/bench/b
python3 tools/compare.py build/bench/a build/bench/b
```

`run_bench.py` plays the flight three times and keeps the middle result. `compare.py` says whether
the second build is slower than the first, overall or in any part of the route.

## More detail

[docs/technical.md](docs/technical.md) covers the rest: how the world file is built and checked,
the art and music pipelines, the results files, test settings, the benchmark scripts in depth, and
how to make a release.
