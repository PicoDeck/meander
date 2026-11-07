# Meander: the world build. The app's own build arrives with it.
PYTHON ?= python3

.PHONY: world test

world:
	$(PYTHON) tools/world/build_world.py

test:
	$(PYTHON) -m pytest tests/test_world.py
