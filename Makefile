# One target per job. Uses the project venv if it exists, else whatever `python` is on PATH.
PY := $(firstword $(wildcard .venv/Scripts/python.exe .venv/bin/python) python)

.PHONY: test data train train-U-long train-U-short figs demo track

test:
	$(PY) -m pytest -q

# Step 1.4: fly 5,000 flights into data/flights.pt (seeds in configs/data.toml),
# then print the data ranges per split and draw figs/step14_flights.png
data:
	$(PY) -m sim.data
	$(PY) -m sim.data_report

# Step 1.5: train model U on the full train split (seed 0) at the long and the short budget of
# configs/train.toml, into runs/U_n4000_s0_u<updates>/ (finished runs are skipped), then draw
# figs/step15_training_curve.png and figs/step15_rollout.png and print the plateau check.
# One training process at a time: two side by side were no faster on the 6 GB laptop GPU.
train: train-U-long train-U-short
	$(PY) -m models.figs step15

train-U-long train-U-short:
	$(PY) -m models.train --model U --seed 0 --flights 4000 --budget $(subst train-U-,,$@)

# Filled in by Steps 1.7-1.8.
figs:
	@echo make $@: not built yet, see PLAN.md && exit 1

# Animation of four open-loop flights: figs/sim_demo.gif
demo:
	$(PY) -m sim.demo

# Step 1.3: both controllers on hover, circle and figure-of-eight: RMS table and figs/step13_tracking.png
track:
	$(PY) -m control.plot_tracking
