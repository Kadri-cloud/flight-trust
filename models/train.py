"""One training script for the learned models (PLAN.md Steps 1.5 to 1.7).

    python -m models.train --model U --seed 0 --flights 4000

Settings: configs/train.toml. Data: data/flights.pt (make data).
Writes runs/<model>_n<flights>_s<seed>/: model.pt (the checkpoint of the last counted
improvement, loadable with models.nets.load) and curve.csv (one row per epoch).

(1) Data. The run uses the first n flights of the shuffled train list, and fits the
    normaliser on them only (models/nets.py equation 1). Validation uses all 500
    validation flights; test flights are never read here.
(2) Windows. Each update draws `batch` windows: a flight uniformly from the run's n
    flights, a start s uniformly from 0 .. 1001 - (history + horizon), then states
    s .. s + 59 and actions s .. s + 58. The sampler is seeded by --seed, and so is the
    model's initialisation.
(3) Update. Loss = nets.rollout_loss (equation 4: a 50-step rollout on the model's own
    predictions, error summed over the rollout). Adam at a constant rate, gradient norm
    clipped.
(4) Epoch and stopping rule: configs/train.toml [stop]. An epoch is a fixed number of
    updates. After each, the same loss on fixed validation windows (drawn once with a
    constant seed, independent of --seed). The curve row also logs the mean position
    error (m) and rotation angle error (deg) at the last rollout step on those windows.
"""
import math
import pathlib
import tomllib

import torch

from models import nets

CONFIG = pathlib.Path(__file__).resolve().parent.parent / "configs" / "train.toml"


def load_config(path=CONFIG):
    with open(path, "rb") as fh:
        return tomllib.load(fh)


def normaliser_for(data, n):
    """Equation (1) of nets on the first n train flights of data (data/flights.pt's dict)."""
    raise NotImplementedError


def stop_check(val_losses, patience, min_rel, max_epochs):
    """The stopping rule on the validation losses so far (one per epoch).
    Returns (best, reason): best is the index of the last counted improvement; reason is
    None to go on, or "diverged", "patience" or "max_epochs" to stop."""
    raise NotImplementedError
