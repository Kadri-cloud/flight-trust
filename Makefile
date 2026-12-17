# One target per job. Uses the project venv if it exists, else whatever `python` is on PATH.
PY := $(firstword $(wildcard .venv/Scripts/python.exe .venv/bin/python) python)

.PHONY: test data train figs demo track

test:
	$(PY) -m pytest -q

# Step 1.4: fly 5,000 flights into data/flights.pt (seeds in configs/data.toml),
# then print the data ranges per split and draw figs/step14_flights.png
data:
	$(PY) -m sim.data
	$(PY) -m sim.data_report

# Filled in by Steps 1.5-1.6 (train) and Steps 1.7-1.8 (figs).
train figs:
	@echo make $@: not built yet, see PLAN.md && exit 1

# Animation of four open-loop flights: figs/sim_demo.gif
demo:
	$(PY) -m sim.demo

# Step 1.3: both controllers on hover, circle and figure-of-eight: RMS table and figs/step13_tracking.png
track:
	$(PY) -m control.plot_tracking
