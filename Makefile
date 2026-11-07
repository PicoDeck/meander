# Meander: the world build. The app's own build arrives with it.
PYTHON ?= python3
HOSTCC ?= cc
# A PicoDeck firmware worktree, for check-render. Only read: the build goes in build/hostcheck.
PICODECK ?=

.PHONY: world test check-render

world:
	$(PYTHON) tools/world/build_world.py

test:
	$(PYTHON) -m pytest tests/test_world.py

# data/world.bin through the firmware's real renderer on the host: fails on a hole or an overflow.
check-render:
ifeq ($(PICODECK),)
	@echo "check-render: skipped, set PICODECK=<firmware worktree>"
else
	@test -f data/world.bin || { echo "check-render: no data/world.bin, run make world"; exit 1; }
	@mkdir -p build/hostcheck
	$(HOSTCC) -O2 -std=gnu11 -Wall -Wextra -ffp-contract=off -DGFX3D_MALLOC=malloc -DGFX3D_FREE=free \
		-I$(PICODECK)/src/os -I$(PICODECK)/src/drivers \
		tools/hostcheck/check.c $(PICODECK)/src/os/gfx3d.c -lm -o build/hostcheck/check
	build/hostcheck/check data/world.bin
endif
