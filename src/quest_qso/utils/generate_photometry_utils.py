import argparse

import matplotlib.pyplot as plt

from quest_qso import LOCAL_PATH

# =========================================================================== #
# =========================================================================== #
# =========================================================================== #


def plot_example_spectra(
    inds,
    spectra,
    dispersion,
    fname,
    ylabel="Flux Density",  # better to always specify!
    dir=None,
    make_qa=True,
):
    """
    Plot a few example spectra from the VAE model.
    """
    if not make_qa:
        return

    fig, axs = plt.subplots(
        len(inds) // 2,
        2,
        figsize=(12, len(inds) / 1.61),
        layout="compressed",
        sharex=True,
    )
    for n, ax in enumerate(axs.flatten()):
        ax.step(dispersion, spectra[inds[n]])

    for ax in axs.flatten():
        ax.label_outer()

    fig.supxlabel(r"Wavelength [$\AA$]")
    fig.supylabel(ylabel)

    if dir is None:
        dir = LOCAL_PATH / "QA"

    dir.mkdir(parents=True, exist_ok=True)

    plt.savefig(dir / fname, bbox_inches="tight")
    plt.close()


# =========================================================================== #


# get bands for output name
def get_bands(e):
    if "SVO" in e:
        _ = e.split("_")[1].split("SVO-")
        return e.split("_")[0] + "_" + _[1]
    else:
        return e.replace("-", "_")


# =========================================================================== #


def merge_bands(cols):
    e = sorted({get_bands(i) for i in cols})

    out = {}
    for _ in e:
        facility, band = _.split("_")
        if facility not in out:
            out[facility] = []
        out[facility].append(band)

    for k, v in out.items():
        out[k] = sorted(v)

    return "_".join([k + "_" + "".join(v) for k, v in out.items()])


# =========================================================================== #


def parse_config():
    parser = argparse.ArgumentParser(description="Generate photometry configuration")

    parser.add_argument(
        "-p",
        "--model-path",
        type=str,
        required=True,
        help="Path to the trained VAE model",
    )

    parser.add_argument(
        "--clear-memory",
        action="store_true",
        help="Clear intermediate products (helpful if running on laptop or a machine with limited memory)",
    )

    parser.add_argument(
        "--make-qa-plots",
        action="store_true",
        help="Make (very basic) QA plots of the generated spectra",
    )

    parser.add_argument(
        "--n-examples",
        type=int,
        default=12,
        help="Number of spectra to plot in QA examples, defaults to 12",
    )

    parser.add_argument(
        "--n-per-bin",
        type=int,
        default=1,
        help="Number of object in each `M_1450`-`z` grid bin",
    )

    parser.add_argument(
        "--n-z",
        type=int,
        default=60,
        help="Number of redshift bins in generating the grid, defaults to 60",
    )

    parser.add_argument(
        "--low-z-lim",
        type=float,
        default=6.0,
        help="Lower redshift limit in generating the grid, defaults to 6",
    )

    parser.add_argument(
        "--high-z-lim",
        type=float,
        default=9.0,
        help="Upper redshift limit in generating the grid, defaults to 9",
    )

    parser.add_argument(
        "--n-m1450",
        type=int,
        default=120,
        help="Number of `M_1450` bins in generating the grid, defaults to 120",
    )
    parser.add_argument(
        "--faint-m1450-lim",
        type=float,
        default=-21.0,
        help="Lower `M_1450` limit in generating the grid, defaults to -21",
    )
    parser.add_argument(
        "--bright-m1450-lim",
        type=float,
        default=-28.0,
        help="Upper `M_1450` limit in generating the grid, defaults to -28",
    )
    parser.add_argument(
        "--sample-mode",
        type=str,
        default="uniform",
        help="Sampling mode, either `uniform` or `lf`, defaults to `uniform`",
    )
    parser.add_argument(
        "--luminosity-function",
        type=str,
        default=None,
        help="Luminosity function from `qsopop.lumfun`, defaults to None (i.e., uniform sampling)",
    )
    parser.add_argument(
        "--sky-area",
        type=float,
        default=14500,
        help="Sky area to sample for the Luminosity Function sampling, defaults to 14500 (i.e., Euclid wide survey)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility, defaults to 42",
    )
    parser.add_argument(
        "--n-workers-igm",
        type=int,
        default=1,
        help="Processes for the IGM transmission (one task per sightline), defaults to 1",
    )
    parser.add_argument(
        "--damping-wing",
        action="store_true",
        help="Add the neutral-IGM damping wing to the IGM transmission "
        "(parameters: igm_simqso_v2.DEFAULT_DAMPING_WING)",
    )

    args = parser.parse_args()

    return args
