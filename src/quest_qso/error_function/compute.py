# Computed the error function and saves it to a file
# NB: this assumes a way (any way) to open the data. I am not making any assumption on how someone does that,
#  for the purpose of this I will just assume that the user can read the data needed for this, one way or
#  another

import logging
from random import choices

import numpy as np
from csaps import csaps
from tqdm.auto import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm

from quest_qso.utils import utilities

## ============================================================================= ##
## ============================================================================= ##
## ============================================================================= ##

logger = logging.getLogger(__name__)

## ============================================================================= ##
## =====  Functions from V2, suggested method to compute and sample errors ===== ##
## ============================================================================= ##


class ErrorFunction:
    """
    Precompute, save, load, and sample from 2D flux-error histograms.

    Usage:
        # Build from scratch
        eh = ErrorHistograms(tbl, flux_columns, nbins=50)
        eh.precompute()
        eh.save("histograms.npz")

        # Load from file
        eh = ErrorHistograms.from_file("histograms.npz")

        # Sample
        samples = eh.sample("FLUX_VIS", x_val=my_flux_values, n_samples=1000)
    """

    def __init__(self, tbl=None, flux_unit="microJansky", flux_columns=None, nbins=30):
        self.tbl = tbl
        self.flux_unit = flux_unit
        self.flux_columns = flux_columns
        self.nbins = nbins
        self.err_hists = {}

        # above is:
        #  flux_cname -> {
        #   bins : bins,
        #   err_hists : (x_edges, y_edges, y_bin_centers, conditional_dist_dict)
        #   flux_unit : flux_unit,
        #  }

    # ------------------------------------------------------------------ #

    @classmethod
    def from_file(cls, fname):
        """Load precomputed histograms from a .npz file."""
        instance = cls()
        instance.load(fname)
        return instance

    # ------------------------------------------------------------------ #

    def get_safe_flux_errs(self, fname, no_neg_flux=True):
        if self.tbl is None:
            raise ValueError("tbl must be set to get flux and error values. Use `set_tbl()` or provide tbl in constructor.")
        ename = self._gen_err_name(fname)
        flux = self._get_values(self.tbl, fname)
        errs = self._get_values(self.tbl, ename)
        err_thresh = 1e-5 if "VIS" in fname else None
        mask = self._gen_safe_mask(
            flux, errs, err_thresh=err_thresh, no_neg_flux=no_neg_flux
        )
        return flux[mask], errs[mask]

    # ------------------------------------------------------------------ #

    def set_tbl(self, tbl):
        """Set the table to use for getting flux and error values."""
        self.tbl = tbl

    # ------------------------------------------------------------------ #

    def precompute(self):
        """Precompute 2D histograms for all flux columns."""
        if self.tbl is None or self.flux_columns is None:
            raise ValueError("tbl and flux_columns must be set before precomputing.")

        logger.info(
            f"Precomputing histograms for {len(self.flux_columns)} flux columns..."
        )
        with logging_redirect_tqdm():
            for flux_cname in tqdm(self.flux_columns, desc="Precomputing histograms"):
                logger.debug(f"Precomputing histogram for {flux_cname}...")
                flux, errs = self.get_safe_flux_errs(flux_cname)
                logger.debug(f"  {flux_cname}: {len(flux)} valid points")

                bins = self._gen_log_xy_bins(
                    np.nanpercentile(flux, 0.001),
                    np.nanpercentile(flux, 99.999),
                    np.nanpercentile(errs, 0.001),
                    np.nanpercentile(errs, 99.999),
                    self.nbins,
                )

                x_edges, y_edges, y_bin_centers, conditional_dist_dict = (
                    self._precompute_single(flux_cname, flux, errs, bins=bins)
                )

                n_valid = len(conditional_dist_dict)
                n_total = len(x_edges) - 1
                logger.debug(
                    f"  {flux_cname}: {n_valid}/{n_total} X bins have valid data"
                )

                # store err_hists and bins in the appropriate dictionaries
                # bins can be computed also from x_edges and y_edges, but given I am working with log bins
                #  I am also saving them separately
                self.err_hists[flux_cname] = {
                    "bins": bins,
                    "err_hist": (
                        x_edges,
                        y_edges,
                        y_bin_centers,
                        conditional_dist_dict,
                    ),
                    "flux_unit": self.flux_unit,
                    # ^ this is stored as a string
                }

        logger.info("Done precomputing histograms.")

    # ------------------------------------------------------------------ #

    def _precompute_single(self, flux_cname, X_data, Y_data, bins=30):
        """Precompute 2D histogram and conditional distributions for one flux column."""
        hist, x_edges, y_edges = np.histogram2d(X_data, Y_data, bins=bins)

        # Warn against suspiciously full bins - this is not meant to be exhaustive
        # but a simple case to flag obvious cases
        valid = hist > 0
        if valid.any():
            p999 = np.nanpercentile(hist[valid], 99.0)
            p9999 = np.nanpercentile(hist[valid], 99.999)
            if p999 > 0 and p9999 / p999 > 2.5:
                logger.warning(
                    f"Some bins for {flux_cname} have a suspiciously high count!"
                )
                logger.warning(
                    f"  99.0th percentile: {p999:.3f}, "
                    f"99.999th percentile: {p9999:.3f}, "
                    f"Ratio: {p9999 / p999:.3f}"
                )

        y_bin_centers = (y_edges[:-1] + y_edges[1:]) / 2

        # Build dictionary: x_bin_idx -> normalized conditional distribution
        conditional_dist_dict = {}
        for x_idx in range(len(x_edges) - 1):
            conditional_probs = hist[x_idx, :].astype(float)
            total = conditional_probs.sum()
            finite_frac = np.isfinite(conditional_probs).sum() / len(conditional_probs)
            if total > 0 and finite_frac > 0.05:
                conditional_dist_dict[x_idx] = conditional_probs / total
            else:
                logger.debug(
                    f"  Skipping bin {x_idx} for {flux_cname}: "
                    f"total={total:.3f}, finite_frac={finite_frac:.3f}"
                )

        return x_edges, y_edges, y_bin_centers, conditional_dist_dict

    # ------------------------------------------------------------------ #

    def get_bins(self, flux_cname):
        if flux_cname not in self.err_hists:
            raise KeyError(
                f"No histogram found for '{flux_cname}'. Run precompute() or load() first."
            )
        return self.err_hists[flux_cname]["bins"]

    # ------------------------------------------------------------------ #

    def get_unit(self, flux_cname):
        if flux_cname not in self.err_hists:
            raise KeyError(
                f"No histogram found for '{flux_cname}'. Run precompute() or load() first."
            )
        return self.err_hists[flux_cname]["flux_unit"]

    # ------------------------------------------------------------------ #

    def get_min_flux(self, flux_cname):
        return self.err_hists[flux_cname]["err_hist"][0][0]

    # ------------------------------------------------------------------ #

    def get_flux_colnames(self):
        return list(self.err_hists.keys())

    # ------------------------------------------------------------------ #

    def sample(self, flux_cname, x_val, n_samples_for_x_val=1000):
        """
        Sample Y (errors) given X (flux) from the precomputed histogram.

        Args:
            flux_cname: Flux column name
            x_val: Single X value or array of X values
            n_samples_for_x_val: Number of samples per X value

        Returns:
            If x_val is scalar: 1D array of shape (n_samples,)
            If x_val is array:  2D array of shape (len(x_val), n_samples)
        """
        if flux_cname not in self.err_hists:
            raise KeyError(
                f"No histogram found for '{flux_cname}'. Run precompute() or load() first."
            )

        x_edges, _, y_bin_centers, conditional_dist_dict = self.err_hists[flux_cname][
            "err_hist"
        ]

        x_val = np.atleast_1d(x_val)
        is_scalar = x_val.shape == (1,)

        valid_bins = sorted(conditional_dist_dict.keys())
        if not valid_bins:
            raise ValueError(f"No valid data in any X bin for '{flux_cname}'!")

        logger.debug(
            f"Sampling {n_samples_for_x_val} samples for {len(x_val)} X values "
            f"from '{flux_cname}'..."
        )

        n_fallback = 0
        samples_list = []
        for x in x_val:
            x_bin_idx = np.clip(np.searchsorted(x_edges, x) - 1, 0, len(x_edges) - 2)

            # Fall back to nearest valid bin if needed
            if x_bin_idx not in conditional_dist_dict:
                x_bin_idx = min(valid_bins, key=lambda b: abs(b - x_bin_idx))
                n_fallback += 1

            samples = np.random.choice(
                y_bin_centers,
                size=n_samples_for_x_val,
                p=conditional_dist_dict[x_bin_idx],
            )
            samples_list.append(samples)

        if n_fallback > 0:
            logger.warning(
                f"{n_fallback}/{len(x_val)} X values for '{flux_cname}' fell outside "
                f"valid bins and used the nearest valid bin instead."
            )

        result = np.array(samples_list)
        if is_scalar:
            return result[0]
        elif n_samples_for_x_val == 1:
            return result.flatten()
        else:
            return result

    # ------------------------------------------------------------------ #

    def save(self, fname, overwrite=False):
        """Save precomputed histograms to a .npz file."""
        logger.info(f"Saving histograms to {fname}...")
        if fname.exists() and not overwrite:
            input(
                f"File {fname} already exists and will be overwritten!"
                " Press Enter to continue or Ctrl+C to abort."
            )

        np.savez(fname, err_hists=self.err_hists)
        logger.info(f"Saved {len(self.err_hists)} histograms to {fname}.")

    def load(self, fname):
        """Load precomputed histograms from a .npz file."""
        logger.info(f"Loading precomputed histograms from {fname}...")
        data = np.load(fname, allow_pickle=True)
        self.err_hists = data["err_hists"].item()
        logger.info(f"Loaded {len(self.err_hists)} histograms from {fname}.")

    # ------------------------------------------------------------------ #
    # Private helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _gen_log_xy_bins(x_min, x_max, y_min, y_max, nbins):
        log_bins_x = np.logspace(np.log10(x_min), np.log10(x_max), nbins)
        log_bins_y = np.logspace(np.log10(y_min), np.log10(y_max), nbins)
        return log_bins_x, log_bins_y

    @staticmethod
    def _gen_err_name(str_):
        return str_.replace("FLUX", "FLUXERR")

    @staticmethod
    def _get_values(tbl, col):
        """Return column as float array with masked/invalid values as nan."""
        return np.ma.filled(np.ma.asarray(tbl[col], dtype=float), fill_value=np.nan)

    @classmethod
    def _gen_safe_mask(cls, flux, errs, err_thresh=None, no_neg_flux=True):
        mask = np.isfinite(flux) & np.isfinite(errs) & (errs > 0)
        if no_neg_flux:
            mask &= flux > 0
        if err_thresh is not None:
            mask &= errs > err_thresh
        return mask


## ============================================================================= ##
## =====  Functions from V1, left for compatibility but should not be used ===== ##
## ============================================================================= ##


# generate confidence interval based on binned data
def get_binned_conf_int_idx(column, n=10**6, lp=16, up=84):
    """Computes the indices that allow to recover the confidence interval,
    given binned data. Uses the median as centre.

    :param column: _description_
    :type column: _type_
    :param n: _description_, defaults to 10**6
    :type n: _type_, optional
    :param lp: _description_, defaults to 16
    :type lp: int, optional
    :param up: _description_, defaults to 84
    :type up: int, optional
    :return: _description_
    :rtype: _type_
    """
    # lower percentile -> lp
    # upper percentile -> up
    column = column / np.nansum(column)
    column[np.isnan(column)] = 0
    # TODO: check if this is required
    # for now simple warning
    if np.sum(column) == 0:
        # print("[WARN] All zero weights, this should not happen!")
        return (np.nan, np.nan, np.nan)

    x_num = np.arange(len(column))
    data = choices(x_num, column, k=n)
    return (
        int(np.nanpercentile(data, lp)),
        # median instead of argmax, better!
        int(np.nanpercentile(data, 50)),
        int(np.nanpercentile(data, up)),
    )


## ============================================================================= ##


def get_values(arr_1, arr_2, i, idx):
    """Given arr_2 and arr_2, returns arr_1[i] and arr_2[idx], where idx are
    the indexes related to a given confidence interval (defaults to 16, 50
    and 84, or median pm roughly one sigma)

    :param arr_1: _description_
    :type arr_1: _type_
    :param arr_2: _description_
    :type arr_2: _type_
    :param i: _description_
    :type i: _type_
    :param idx: _description_
    :type idx: _type_
    :return: _description_
    :rtype: _type_
    """
    if np.isfinite(idx[1]):
        return np.array([arr_1[i], arr_2[idx[1]], arr_2[idx[0]], arr_2[idx[2]]])
    else:
        return np.array([arr_1[i], np.nan, np.nan, np.nan])


## ============================================================================= ##


def get_data_to_spline(
    data_x,
    data_y,
    cmin=None,
    bins=200,
    binned=True,
    cut_threshold=False,
    **kwargs,
):
    """Generates the data that will then be splined to obtain the error
    function.


    :param data_x: _description_
    :type data_x: _type_
    :param data_y: _description_
    :type data_y: _type_
    :param cmin: _description_, defaults to None
    :type cmin: _type_, optional
    :param bins: _description_, defaults to 200
    :type bins: int, optional
    :param binned: _description_, defaults to True
    :type binned: bool, optional
    :param sigma_clip: _description_, defaults to False
    :type sigma_clip: bool, optional
    :return: _description_
    :rtype: _type_
    """
    safe = np.isfinite(data_x) & np.isfinite(data_y)
    data_x, data_y = data_x[safe], data_y[safe]

    mat = np.histogram2d(data_x, data_y, bins=bins)
    if cmin:
        mat[0][mat[0] < cmin] = np.nan

    bin_size_x, bin_size_y = np.diff(mat[1]), np.diff(mat[2])

    # out
    out = np.zeros((mat[0].shape[0], 4))

    for i in tqdm(range(mat[0].shape[0])):
        if np.all(np.isnan(mat[0][i, :])):
            out[i] = [(mat[1][:-1] + bin_size_x / 2)[i], np.nan, np.nan, np.nan]

        # nth confidence
        # TODO: Try to use se data for this, the current implementation is possibly iffy!
        #  or at least add a switch
        if binned:
            inds = get_binned_conf_int_idx(mat[0][i, :], n=50000)
            out[i] = get_values(
                mat[1][:-1] + bin_size_x / 2, mat[2][:-1] + bin_size_y / 2, i, inds
            )

    if cut_threshold:
        # very manual
        out = out.T
        for row in out[1:]:
            row[row > kwargs.get("manual_th", np.inf)] = np.nan
        return out.T

    return out


## ============================================================================= ##


def gen_log_xy_bins(min_x, max_x, min_y, max_y, nbin, loglim=False):
    """Generate bins in logspace for both the x and y axis. By default
    limits are computed as `np.logspace(np.log10(min_x), np.log10(max_x), nbin)`.

    :param min_x: _description_
    :type min_x: _type_
    :param max_x: _description_
    :type max_x: _type_
    :param min_y: _description_
    :type min_y: _type_
    :param max_y: _description_
    :type max_y: _type_
    :param nbin: _description_
    :type nbin: _type_
    :param loglim: _description_, defaults to False
    :type loglim: bool, optional
    :return: _description_
    :rtype: _type_
    """
    if not loglim:
        log_bins_x = np.logspace(np.log10(min_x), np.log10(max_x), nbin)
        log_bins_y = np.logspace(np.log10(min_y), np.log10(max_y), nbin)
    else:
        log_bins_x = np.logspace(min_x, max_x, nbin)
        log_bins_y = np.logspace(min_y, max_y, nbin)

    return log_bins_x, log_bins_y


## ============================================================================= ##


def gen_log_x_bins(min_x, max_x, min_y, max_y, nbin, loglim=False):
    """Generate bins in logspace only for the x axis. By default
    limits are computed as `np.logspace(np.log10(min_x), np.log10(max_x), nbin)`.

    :param min_x: _description_
    :type min_x: _type_
    :param max_x: _description_
    :type max_x: _type_
    :param min_y: _description_
    :type min_y: _type_
    :param max_y: _description_
    :type max_y: _type_
    :param nbin: _description_
    :type nbin: _type_
    :param loglim: _description_, defaults to False
    :type loglim: bool, optional
    :return: _description_
    :rtype: _type_
    """
    if not loglim:
        log_bins_x = np.logspace(np.log10(min_x), np.log10(max_x), nbin)
        log_bins_y = np.linspace(min_y, max_y, nbin)
    else:
        log_bins_x = np.logspace(min_x, max_x, nbin)
        log_bins_y = np.linspace(min_y, max_y, nbin)

    return log_bins_x, log_bins_y


## ============================================================================= ##


def gen_log_y_bins(min_x, max_x, min_y, max_y, nbin, loglim=False):
    """Generate bins in logspace only for the y axis. By default
    limits are computed as `np.logspace(np.log10(min_y), np.log10(max_y), nbin)`.

    :param min_x: _description_
    :type min_x: _type_
    :param max_x: _description_
    :type max_x: _type_
    :param min_y: _description_
    :type min_y: _type_
    :param max_y: _description_
    :type max_y: _type_
    :param nbin: _description_
    :type nbin: _type_
    :param loglim: _description_, defaults to False
    :type loglim: bool, optional
    :return: _description_
    :rtype: _type_
    """
    if not loglim:
        log_bins_x = np.linspace(min_x, max_x, nbin)
        log_bins_y = np.logspace(np.log10(min_y), np.log10(max_y), nbin)
    else:
        log_bins_x = np.linspace(min_x, max_x, nbin)
        log_bins_y = np.logspace(min_y, max_y, nbin)

    return log_bins_x, log_bins_y


## ============================================================================= ##


def get_error_function_spline(
    data,
    i,
    x_grid=None,
    smooth=None,
):
    safe = np.where(np.isfinite(data[:, 0]) & np.isfinite(data[:, 1]))[0]

    if x_grid is None:
        x_grid = data[safe, 0]

    if smooth is not None:
        return (
            x_grid,
            csaps(data[:, 0][safe], data[:, i][safe], x_grid, smooth=smooth),
            smooth,
        )
    else:
        out = csaps(data[:, 0][safe], data[:, i][safe], x_grid)
        return x_grid, out.values, out.smooth


## ============================================================================= ##


def get_mu_sigma(data, x_grid=None, smooth=None, N=10000):
    """_summary_

    :param data: _description_
    :type data: _type_
    :param spline_evaluation_points: _description_
    :type spline_evaluation_points: _type_
    :param smooth: _description_, defaults to 0.95
    :type smooth: float, optional
    :return: _description_
    :rtype: _type_
    """
    if utilities.is_number(smooth) or smooth is None:
        smooth = (smooth, smooth, smooth)

    if x_grid is None:
        safe = np.isfinite(data[:, 0]) & np.isfinite(data[:, 1])
        x_grid = np.logspace(np.log10(data[safe, 0][0]), np.log10(data[safe, 0][-1]), N)

    # return get_error_function_spline(data, 1, x_grid=x_grid, smooth=smooth[0])
    x_grid, mu, _ = get_error_function_spline(data, 1, x_grid=x_grid, smooth=smooth[0])
    sigma = (
        get_error_function_spline(data, 3, x_grid=x_grid, smooth=smooth[2])[1]
        - get_error_function_spline(data, 2, x_grid=x_grid, smooth=smooth[1])[1]
    ) / 2
    return x_grid, mu, sigma


## ============================================================================= ##
