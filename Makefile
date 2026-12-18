# Meander: the world build and the native app that plays it.
PYTHON ?= python3
HOSTCC ?= cc
# A PicoDeck firmware checkout: its SDK (sync-sdk), renderer (check-render) and simulator
# (test-sim). Only ever read. The gfx3d worktree while it exists, else the main checkout (after
# the branch merges and the worktree goes); set PICODECK, on the command line or in the
# environment, for another.
PICODECK_MAIN     = /home/keith/Projects/PicoDeck/picodeck
PICODECK_WORKTREE = $(PICODECK_MAIN)/.worktrees/gfx3d-tex
PICODECK ?= $(if $(wildcard $(PICODECK_WORKTREE)/.),$(PICODECK_WORKTREE),$(PICODECK_MAIN))

# The app, built as PicoDeck's native apps are: softfp on the single-precision FPU (never
# -mfloat-abi=hard), and no FMA contraction, as gfx3d.c is built, so frames stay identical.
CC      = arm-none-eabi-gcc
STRIP   = arm-none-eabi-strip
CFLAGS  = -mcpu=cortex-m33 -mthumb -std=gnu11 \
          -mfloat-abi=softfp -mfpu=fpv5-sp-d16 -ffp-contract=off \
          -fpie -fno-plt -ffunction-sections -fdata-sections \
          -O2 -g -Wall -Wextra \
          -Isrc -Isdk/native
# malloc is only there for newlib's snprintf: everything else is psram->qmiAlloc.
CFLAGS_STUBS = -DPICODECK_C_HEAP_SIZE=16384
LDFLAGS = -T sdk/native/linker.ld \
          -Wl,--entry=picodeck_main \
          -Wl,-pie \
          -Wl,--gc-sections \
          -Wl,--no-warn-rwx-segments \
          -nostartfiles -nodefaultlibs -lc -lm -lgcc

SRCS    = src/main.c src/world.c src/run.c src/screen.c src/dev.c src/stats.c src/results.c
HDRS    = $(wildcard src/*.h) sdk/native/os.h sdk/native/app_abi.h sdk/native/terminal.h
ELF     = build/main.elf
STAGE   = build/stage/meander
# What the app's build takes from the SDK.
SDK_FILES = os.h app_abi.h terminal.h linker.ld stubs.c
# The app's version, defined once in src/results.h: results.json says it, and make stage puts
# it in the staged app.json.
APP_VERSION := $(shell sed -n 's/^\#define MEANDER_APP_VERSION "\(.*\)"$$/\1/p' src/results.h)

# The host tests: gcc by default. With clang, the sanitizers too:
#   make test-host HOSTCC=clang HOST_SAN=-fsanitize=address,undefined
HOST_SAN ?=
HOST_CFLAGS = -std=gnu11 -O1 -g -Wall -Wextra -Werror -ffp-contract=off $(HOST_SAN) -Isrc -Isdk/native

.PHONY: all world test test-host test-sim check-render stage sync-sdk clean main.wasm package web-stage

all: $(ELF)

world:
	$(PYTHON) tools/world/build_world.py

# Built only when missing: `make world` rebuilds it.
data/world.bin:
	$(PYTHON) tools/world/build_world.py

test:
	$(PYTHON) -m pytest tests/test_world.py tests/test_assets.py tests/test_asset_tools.py

# The app's pure parts and loaders on the host: stats and formatting, dev.json's parser and the
# track's path, world_load over a fake API (with data/world.bin as well, when it is there), and the
# results screen's music fade over a fake clock.
test-host:
	@mkdir -p build/host
	$(HOSTCC) $(HOST_CFLAGS) tests/test_stats.c src/stats.c -o build/host/test_stats
	$(HOSTCC) $(HOST_CFLAGS) tests/test_load.c src/world.c src/dev.c -o build/host/test_load
	$(HOSTCC) $(HOST_CFLAGS) tests/test_screen.c src/screen.c src/stats.c -o build/host/test_screen
	build/host/test_stats
	build/host/test_load data/world.bin
	build/host/test_screen

# The app in PicoDeck's simulator: the tests stage it themselves.
test-sim:
	PICODECK=$(PICODECK) $(PYTHON) -m pytest tests/test_smoke.py tests/test_results.py

$(ELF): $(SRCS) $(HDRS) sdk/native/stubs.c sdk/native/linker.ld Makefile
	@mkdir -p build
	$(CC) $(CFLAGS) $(SRCS) $(CFLAGS_STUBS) sdk/native/stubs.c $(LDFLAGS) -o $@
	arm-none-eabi-size $@

# The app as installed at /apps/meander/, ready for push_app. app.json gains the version from
# src/results.h, and min_psram_kb: world.bin's size plus 1.25 MB, so it follows the art. Measured on
# the device with the generated art's 2,416 KB world: of a 5,891 KB largest block at launch, 2,339 KB
# was left at the first frame, so the app took the world plus 1,136 KB (1 MB was short). The music,
# data/music.qoa (committed; tools/assets/prep_music.sh makes it), goes in when it is there; staged
# without it, the app runs silent and its results say "music": false. data/icon.png (the launcher's
# icon, tools/assets/make_icon.py) goes in as icon.png the same way.
stage: $(ELF) app.json data/world.bin
	@test -n "$(APP_VERSION)" || { echo "stage: no MEANDER_APP_VERSION in src/results.h"; exit 1; }
	rm -rf $(STAGE)
	mkdir -p $(STAGE)
	$(STRIP) -o $(STAGE)/main.elf $(ELF)
	cp data/world.bin $(STAGE)/world.bin
	if [ -f data/music.qoa ]; then cp data/music.qoa $(STAGE)/music.qoa; \
	else echo "stage: no data/music.qoa, staged without music"; fi
	if [ -f data/icon.png ]; then cp data/icon.png $(STAGE)/icon.png; fi
	$(PYTHON) -c 'import json, os, sys; a = json.load(open("app.json")); \
		a.get("version", sys.argv[2]) == sys.argv[2] or sys.exit("stage: app.json version " + a["version"] + " is not src/results.h " + sys.argv[2]); \
		a["version"] = sys.argv[2]; \
		a["min_psram_kb"] = (os.path.getsize("data/world.bin") + 1023) // 1024 + 1280; \
		json.dump(a, open(sys.argv[1], "w"), indent=4)' $(STAGE)/app.json "$(APP_VERSION)"

# The browser build (PicoDeck/web-sim runs it on picodeck.net/try): the same sources as a
# WebAssembly side module, with Emscripten's C library in place of sdk/native/stubs.c. No FMA
# contraction, as on the device. Needs Emscripten (EMSDK; the version PicoDeck/web-sim pins).
EMSDK  ?= $(HOME)/emsdk
EMCC    = $(EMSDK)/upstream/emscripten/emcc
WASM    = build/main.wasm
WASM_CFLAGS  = -O2 -std=gnu11 -Wall -Wextra -ffp-contract=off -Isrc -Isdk/native
WASM_LDFLAGS = -sSIDE_MODULE=2 -sASYNCIFY -sEXPORTED_FUNCTIONS=_picodeck_main

main.wasm: $(WASM)
$(WASM): $(SRCS) $(HDRS) Makefile
	@mkdir -p build
	$(EMCC) $(WASM_CFLAGS) $(SRCS) $(WASM_LDFLAGS) -o $@

# The release zip: what make stage puts in /apps/meander/, at the zip's root.
package: stage
	rm -f build/picodeck-meander-*.zip
	cd $(STAGE) && zip -9 -r ../../picodeck-meander-v$(APP_VERSION).zip .

# Copies the SDK files the build uses from $(PICODECK)/sdk/native. Commit the result.
sync-sdk:
	@test -d $(PICODECK)/sdk/native || { echo "sync-sdk: no $(PICODECK)/sdk/native"; exit 1; }
	mkdir -p sdk/native
	cp $(addprefix $(PICODECK)/sdk/native/,$(SDK_FILES)) sdk/native/

# data/world.bin through the firmware's real renderer on the host, loaded and drawn by the app's
# own world_load and run_frame: fails on an overflow, a hole, or a reflection showing where it
# must not. (-Isrc -Isdk/native first: "os.h" is the SDK's, not the firmware's.)
check-render:
ifeq ($(wildcard $(PICODECK)/src/os/gfx3d.c),)
	@echo "check-render: skipped, no PicoDeck checkout at '$(PICODECK)' (set PICODECK)"
else
	@test -f data/world.bin || { echo "check-render: no data/world.bin, run make world"; exit 1; }
	@mkdir -p build/hostcheck
	$(HOSTCC) -O2 -std=gnu11 -Wall -Wextra -ffp-contract=off -DGFX3D_MALLOC=malloc -DGFX3D_FREE=free \
		-Isrc -Isdk/native -I$(PICODECK)/src/os -I$(PICODECK)/src/drivers \
		tools/hostcheck/check.c src/world.c src/run.c src/stats.c $(PICODECK)/src/os/gfx3d.c -lm \
		-o build/hostcheck/check
	build/hostcheck/check data/world.bin
endif

clean:
	rm -rf build/main.elf build/main.wasm build/stage build/host build/picodeck-meander-*.zip

# What web-sim's test build bundles (WEB_SIM_EXTRA_APPS=<this checkout>/build/web/meander): the
# release zip's files plus main.wasm.
web-stage: stage $(WASM)
	rm -rf build/web/meander
	mkdir -p build/web
	cp -r $(STAGE) build/web/meander
	cp $(WASM) build/web/meander/main.wasm
