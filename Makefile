# One target per job. Uses the project venv if it exists, else whatever `python` is on PATH.
PY := $(firstword $(wildcard .venv/Scripts/python.exe .venv/bin/python) python)

.PHONY: test data train train-U-long train-U-short train-P-short train-P-check_2s fig-pred sweep-pred fig-pred-smoke timing figs demo track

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
# Step 1.6: then model P at the short budget, and P's 2 s check (200-step training rollouts,
# configs/train.toml [check_2s]); then figs/step16_training_curve.png and figs/step16_rollout.png.
train: train-U-long train-U-short train-P-short train-P-check_2s
	$(PY) -m models.figs step15
	$(PY) -m models.figs step16

train-U-long train-U-short train-P-short train-P-check_2s:
	$(PY) -m models.train --model $(word 2,$(subst -, ,$@)) --seed 0 --flights 4000 --budget $(word 3,$(subst -, ,$@))

# Step 1.7, the prediction test (models/pred.py, configs/train.toml [sweep]).
# fig-pred: the error table and both figures from saved evaluations in runs/eval_test/; it lists the
# runs it needs and stops if any is missing.
fig-pred:
	$(PY) -m models.pred figs

# The real sweep (U and P x 5 data sizes x 5 seeds, plus the nominal equations), evaluated on the test
# flights. Run it only after the user has chosen [sweep] budget and set [sweep] use_test_flights = true.
sweep-pred:
	$(PY) -m models.pred sweep

# Plumbing check of the whole pipeline: [smoke] budget, 2 data sizes x 2 seeds, validation flights,
# runs_smoke/ and figs/step17_smoke_*. Not results.
fig-pred-smoke:
	$(PY) -m models.pred sweep --smoke
	$(PY) -m models.pred figs --smoke

# Speed check for a rented GPU pod (docs/runpod.md), about 15 to 25 minutes, validation only: U in 1
# process, then P in 1, 2 and 4 processes at once; writes runs_timing/<time>/timing.md.
timing:
	$(PY) -m models.timing

# Filled in by Step 1.8.
figs:
	@echo make $@: not built yet, see PLAN.md && exit 1

# Animation of four open-loop flights: figs/sim_demo.gif
demo:
	$(PY) -m sim.demo

# Step 1.3: both controllers on hover, circle and figure-of-eight: RMS table and figs/step13_tracking.png
track:
	$(PY) -m control.plot_tracking
