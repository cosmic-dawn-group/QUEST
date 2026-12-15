# combination of several sources, most recent of which:
#  https://stackoverflow.com/a/68978292
#  https://stackoverflow.com/a/28743317

import os
from pathlib import Path

import torch
from cuda_selector import auto_cuda

from .config import (
    set_numpy_seed,
    set_torch_debug,
    set_torch_num_threads,
    set_torch_seed,
    setup_local_path,
)
from .logging_config import configure_logging

# =========================================================================== #
# =========================== Convenience imports =========================== #
# =========================================================================== #

# =========================================================================== #
# =========================================================================== #
# =========================================================================== #

# Explicit exports
__all__ = [
    "setup_local_path",
    "configure_logging",
    "set_numpy_seed",
    "set_torch_seed",
    "set_torch_num_threads",
    "set_torch_debug",
]

# =========================================================================== #
# ============= Minimum required parameters for model identifier ============ #
# ====================== and default dataset name =========================== #
# =========================================================================== #

EPOCHS = 500
REGULARIZATION_WEIGHT = 1e-1
LATENT_DIMENSIONS = 8
DEFAULT_DATASET_PARENT_DIR = "SDSS_DR16Q"
DEFAULT_DATASET = "SDSS_DR16Q_3650_9800_2300_2600_dv140_extended.npz"

# =========================================================================== #
# ==================== Setup local path once and for all ==================== #
# =========================================================================== #

LOCAL_PATH = os.getenv("QUEST_LOCALPATH")

if LOCAL_PATH is not None:
    LOCAL_PATH = Path(LOCAL_PATH)
else:
    LOCAL_PATH = Path.home() / ".QUEST_LOCAL_PATH"


# =========================================================================== #
# ====================== Be nice to other users as well ===================== #
# =========================================================================== #

if os.getenv("QUEST_AM_I_ON_SHARED_SERVER", False) in [True, "True", "true", "1"]:
    set_torch_num_threads()


# =========================================================================== #
# ========================== Be nice to myself too  ========================= #
# =========================================================================== #

# set device at init time, to avoid issues deriving from different parts of the
# code using different devices by accident


def get_device():
    if torch.cuda.is_available():
        return auto_cuda()
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


DEVICE = get_device()

# =========================================================================== #
# =========================================================================== #
# =========================================================================== #
