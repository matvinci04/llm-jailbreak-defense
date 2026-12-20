"""Project-wide reproducibility settings."""

import random

import numpy as np

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
