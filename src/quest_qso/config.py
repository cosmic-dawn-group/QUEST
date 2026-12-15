import logging
import os
from pathlib import Path

import numpy as np
import torch

DEFAULT_MAX_N_CPU = int(os.getenv("QUEST_DEFAULT_MAX_N_CPU", 8))
DEFAULT_SEED = 42

# =========================================================================== #
# ================================= Logging ================================= #
# =========================================================================== #

logger = logging.getLogger(__name__)

# =========================================================================== #
# ==================== Setup local path once and for all ==================== #
# =========================================================================== #


def setup_local_path() -> Path:
    """
    Setup the LOCAL_PATH directory for quest_qso.
    If the QUEST_LOCALPATH environment variable is set, use that path.
    Otherwise, default to ~/.QUEST_LOCAL_PATH.
    Create the directory if it does not exist.
    """
    local_path_env = os.getenv("QUEST_LOCALPATH")
    if local_path_env is not None:
        local_path = Path(local_path_env)
    else:
        local_path = Path.home() / ".QUEST_LOCAL_PATH"

    if not local_path.exists():
        logger.info(f"{local_path} does not exist, creating it.")
        local_path.mkdir(parents=True, exist_ok=True)
    else:
        logger.info(f"Using existing local path at {local_path}.")

    return local_path


# =========================================================================== #
# ===================== Fix the seed for reproducibility ==================== #
# =========================================================================== #


def set_numpy_seed(numpy_seed: int = 42) -> np.random.Generator:
    # https://numpy.org/doc/stable/reference/random/generator.html
    if os.getenv("QUEST_SEED", None):
        numpy_seed = int(os.environ.get("QUEST_SEED"))
        logger.warning(
            f"Using the seed ({numpy_seed}) from the QUEST_SEED env. var. as numpy seed."
        )
    else:
        logger.warning(f"Setting numpy rng seed to {numpy_seed} for reproducibility.")

    # Deal with legacy code that might still be using np.random.seed, to avoid issues with the new Generator API
    np.random.seed(0)

    # If I need to generate random numbers, then use this generator
    RNG = np.random.default_rng(numpy_seed)
    return RNG


# =========================================================================== #


def set_torch_seed(torch_seed: int = 42) -> None:
    # https://pytorch.org/docs/stable/notes/randomness.html
    if os.getenv("QUEST_SEED", None):
        torch_seed = int(os.environ.get("QUEST_SEED"))
        logger.warning(
            f"Using the seed ({torch_seed}) from the QUEST_SEED env. var. as torch seed."
        )
    else:
        logger.warning(f"Setting torch seed to {torch_seed} for reproducibility.")

    torch.manual_seed(torch_seed)
    return None


# =========================================================================== #


def set_torch_debug() -> None:
    logger.warning(
        "Setting torch.autograd.set_detect_anomaly(True). "
        "This will greatly slow down the code, enable this only if needed!."
    )
    torch.autograd.set_detect_anomaly(True)


# =========================================================================== #
# =========================================================================== #
# =========================================================================== #


def set_torch_num_threads() -> None:
    max_n_cpu = min(len(os.sched_getaffinity(0)) // 3, DEFAULT_MAX_N_CPU)
    torch.set_num_threads(max_n_cpu)
    logger.warning(
        f"Running on shared server, limiting the number of CPU cores to {max_n_cpu}."
    )

    # optionally also set a niceness level
    if os.getenv("QUEST_NICENESS_LVL", None):
        nice_lvl = int(os.getenv("QUEST_NICENESS_LVL"))
        if nice_lvl <= 0:
            logger.warning(
                f"Niceness level must be greater than zero, received {nice_lvl}."
            )
        else:
            os.nice(nice_lvl)
            logger.warning(f"Set the niceness level to {nice_lvl}.")


# =========================================================================== #
# =========================================================================== #
# =========================================================================== #

if __name__ == "__main__":
    # Test the setup_local_path function
    local_path = setup_local_path()
    print(f"Local path is set to: {local_path}")

    print(
        "To set a custom seed you can either (in order of priority):\n"
        "\t- set the EQS_SEED environment variable to a positive integer and then call `set_numpy_seed()`\n"
        "\t- pass a positive integer to the `set_numpy_seed` function\n"
        f"\t- call `set_numpy_seed()` without arguments to use the default seed of {DEFAULT_SEED}.\n"
    )
