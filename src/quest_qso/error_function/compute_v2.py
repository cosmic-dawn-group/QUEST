# Computes the error function (2D flux-error histograms) and saves it to a file.
# NB: this assumes a way (any way) to open the data. I am not making any assumption on how someone does that,
#  for the purpose of this I will just assume that the user can read the data needed for this, one way or
#  another

import logging
from pathlib import Path

import numpy as np
from tqdm.auto import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm

logger = logging.getLogger(__name__)

## ============================================================================= ##


class ErrorFunction:
    """
    Precompute, save, load, and sample from 2D flux-error histograms.

    Error columns are found by replacing "FLUX" with "FLUXERR" in the flux column
    name. Flux and error bins are log-spaced; `nbins` is the number of bin edges,
    so each axis has `nbins - 1` bins.

    NB: the histograms are built from *observed* fluxes, while `sample()` is
    normally called with noise-free model fluxes. At the faint end, where the
    observed flux scatters away from the true one (Eddington bias), the sampled
    errors are therefore an approximation.

    Usage:
        # Build from scratch
        ef = ErrorFunction(tbl, flux_unit="microJansky", flux_columns=["SDSS_Z"], nbins=200)
        ef.precompute()
        ef.save("histograms.npz")

        # Load from file
        ef = ErrorFunction.from_file("histograms.npz")

        # Sample one error per flux value
        errs = ef.sample("SDSS_Z", x_val=my_flux_values, n_samples_for_x_val=1, rng=rng)
    """

    def __init__(
        self,
        tbl=None,
        flux_unit="microJansky",
        flux_columns=None,
        nbins=30,
        min_count=20,
        vis_err_thresh=1e-5,
        include_nonpositive=False,
    ):
        self.tbl = tbl
        self.flux_unit = flux_unit
        self.flux_columns = flux_columns
        self.nbins = nbins
        # X bins with fewer objects than this are not used for sampling, samples
        #  falling in them use the nearest X bin with enough objects
        self.min_count = min_count
        # Errors at or below this value (in flux_unit) are dropped for columns
        #  with "VIS" in the name
        self.vis_err_thresh = vis_err_thresh
        # If True, objects with flux <= 0 (and any flux below the first bin edge) are
        #  counted in the faintest flux bin instead of being dropped. Errors there
        #  are background dominated, so they do not depend on the flux
        self.include_nonpositive = include_nonpositive
        self.err_hists = {}
        # Free-form provenance (input file, seed, ...), saved alongside the histograms
        self.metadata = {}

        # above is:
        #  flux_cname -> {
        #   bins : bins,
        #   err_hist : (x_edges, y_edges, y_bin_centers, conditional_dist_dict)
        #   flux_unit : flux_unit,
        #   counts : raw 2D histogram counts (not in files saved by compute.py),
        #   min_count : min_count (not in files saved by compute.py),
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
            raise ValueError(
                "tbl must be set to get flux and error values. Use `set_tbl()` or provide tbl in constructor."
            )
        ename = self._gen_err_name(fname)
        flux = self._get_values(self.tbl, fname)
        errs = self._get_values(self.tbl, ename)
        err_thresh = self.vis_err_thresh if "VIS" in fname else None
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
                flux, errs = self.get_safe_flux_errs(
                    flux_cname, no_neg_flux=not self.include_nonpositive
                )
                logger.debug(f"  {flux_cname}: {len(flux)} valid points")

                # Flux bins always come from the positive fluxes (log bins)
                pos_flux = flux[flux > 0]
                bins = self._gen_log_xy_bins(
                    np.nanpercentile(pos_flux, 0.001),
                    np.nanpercentile(pos_flux, 99.999),
                    np.nanpercentile(errs, 0.001),
                    np.nanpercentile(errs, 99.999),
                    self.nbins,
                )

                if self.include_nonpositive:
                    n_low = int(np.sum(flux < bins[0][0]))
                    flux = np.maximum(flux, bins[0][0])
                    logger.info(
                        f"  {flux_cname}: {n_low} objects with flux below "
                        f"{bins[0][0]:.3g} (incl. <= 0) put in the faintest bin"
                    )

                hist, x_edges, y_edges, y_bin_centers, conditional_dist_dict = (
                    self._precompute_single(flux_cname, flux, errs, bins=bins)
                )

                n_valid = len(conditional_dist_dict)
                n_total = len(x_edges) - 1
                logger.info(
                    f"  {flux_cname}: {n_valid}/{n_total} X bins have at least "
                    f"{self.min_count} objects"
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
                    "counts": hist,
                    "min_count": self.min_count,
                    "include_nonpositive": self.include_nonpositive,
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
            p99 = np.nanpercentile(hist[valid], 99.0)
            p9999 = np.nanpercentile(hist[valid], 99.999)
            if p99 > 0 and p9999 / p99 > 2.5:
                logger.warning(
                    f"Some bins for {flux_cname} have a suspiciously high count!"
                )
                logger.warning(
                    f"  99.0th percentile: {p99:.3f}, "
                    f"99.999th percentile: {p9999:.3f}, "
                    f"Ratio: {p9999 / p99:.3f}"
                )

        y_bin_centers = (y_edges[:-1] + y_edges[1:]) / 2

        # Build dictionary: x_bin_idx -> normalized conditional distribution
        conditional_dist_dict = {}
        for x_idx in range(len(x_edges) - 1):
            conditional_probs = hist[x_idx, :].astype(float)
            total = conditional_probs.sum()
            if total >= max(self.min_count, 1):
                conditional_dist_dict[x_idx] = conditional_probs / total
            else:
                logger.debug(
                    f"  Skipping bin {x_idx} for {flux_cname}: "
                    f"{total:.0f} < {self.min_count} objects"
                )

        return hist, x_edges, y_edges, y_bin_centers, conditional_dist_dict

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

    def sample(self, flux_cname, x_val, n_samples_for_x_val=1000, rng=None):
        """
        Sample Y (errors) given X (flux) from the precomputed histogram.

        Args:
            flux_cname: Flux column name
            x_val: Single X value or array of X values
            n_samples_for_x_val: Number of samples per X value
            rng: Seed or np.random.Generator. If None, the global np.random
                state is used (same behaviour as the original compute module).

        Returns:
            If x_val is a scalar or has length 1: shape (n_samples_for_x_val,)
            Else, if n_samples_for_x_val == 1:      shape (len(x_val),)
            Else:                                  shape (len(x_val), n_samples_for_x_val)
            Non-finite (NaN, ±inf) X values give NaN samples. X values outside the histogram range
            use the first/last X bin.
        """
        if flux_cname not in self.err_hists:
            raise KeyError(
                f"No histogram found for '{flux_cname}'. Run precompute() or load() first."
            )

        x_edges, y_edges, _, conditional_dist_dict = self.err_hists[flux_cname][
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

        # Out-of-range values are clamped to the edge bins below; just report them
        finite = np.isfinite(x_val)
        n_below = np.sum(finite & (x_val < x_edges[0]))
        n_above = np.sum(finite & (x_val > x_edges[-1]))
        if n_below > 0 or n_above > 0:
            logger.info(
                f"'{flux_cname}': {n_below}/{len(x_val)} X values below "
                f"{x_edges[0]:.3g} and {n_above}/{len(x_val)} above "
                f"{x_edges[-1]:.3g} {self.get_unit(flux_cname)}; "
                f"using the first/last X bin for them."
            )

        rng = np.random if rng is None else np.random.default_rng(rng)
        n_x, n_y = len(x_edges) - 1, len(y_edges) - 1

        # Map every X bin to itself if valid, otherwise to the nearest valid bin
        #  (ties go to the fainter bin)
        valid_arr = np.array(valid_bins)
        is_valid = np.zeros(n_x, dtype=bool)
        is_valid[valid_arr] = True
        bin_map = valid_arr[
            np.argmin(np.abs(np.arange(n_x)[:, None] - valid_arr[None, :]), axis=1)
        ]

        # Cumulative distribution of Y for every X bin, shifted by the row index
        #  so all rows can be searched in one go
        cdf = np.zeros((n_x, n_y))
        for x_idx in valid_bins:
            cdf[x_idx] = np.cumsum(conditional_dist_dict[x_idx])
        cdf[:, -1] = 1.0
        cdf_flat = (cdf + np.arange(n_x)[:, None]).ravel()

        # searchsorted puts NaN and +inf after the last edge (-inf before the
        #  first), which would silently pick an edge bin
        n_nonfinite = np.sum(~finite)
        # NB: a value exactly on an edge goes to the lower bin here, while
        #  histogram2d puts it in the upper one; irrelevant for real fluxes
        x_idx = np.clip(np.searchsorted(x_edges, x_val[finite]) - 1, 0, n_x - 1)
        n_fallback = np.sum(~is_valid[x_idx])
        x_idx = bin_map[x_idx][:, None]

        # Pick an error bin by inverse CDF, then draw uniformly in log within it
        #  (the error bins are log-spaced), so samples are not quantised to bin
        #  centres
        size = (len(x_idx), n_samples_for_x_val)
        y_idx = (
            np.searchsorted(cdf_flat, rng.random(size) + x_idx, side="right")
            - x_idx * n_y
        )
        log_y_edges = np.log10(y_edges)
        samples = 10 ** (
            log_y_edges[y_idx]
            + rng.random(size) * (log_y_edges[y_idx + 1] - log_y_edges[y_idx])
        )

        result = np.full((len(x_val), n_samples_for_x_val), np.nan)
        result[finite] = samples

        if n_nonfinite > 0:
            logger.warning(
                f"{n_nonfinite}/{len(x_val)} X values for '{flux_cname}' are not finite, "
                f"returning NaN errors for them."
            )
        if n_fallback > 0:
            logger.warning(
                f"{n_fallback}/{len(x_val)} X values for '{flux_cname}' fell outside "
                f"valid bins and used the nearest valid bin instead."
            )

        if is_scalar:
            return result[0]
        elif n_samples_for_x_val == 1:
            return result.flatten()
        else:
            return result

    # ------------------------------------------------------------------ #

    def save(self, fname, overwrite=False, metadata=None):
        """Save precomputed histograms to a .npz file.

        `metadata` (dict) is merged into self.metadata and saved with the
        histograms; the original compute module ignores it when loading.
        Returns the path actually written.
        """
        # np.savez appends .npz when missing, check the name it will actually write
        fname = Path(fname)
        if fname.suffix != ".npz":
            fname = fname.with_name(fname.name + ".npz")

        logger.info(f"Saving histograms to {fname}...")
        if fname.exists() and not overwrite:
            input(
                f"File {fname} already exists and will be overwritten!"
                " Press Enter to continue or Ctrl+C to abort."
            )

        if metadata is not None:
            self.metadata.update(metadata)

        np.savez(fname, err_hists=self.err_hists, metadata=self.metadata)
        logger.info(f"Saved {len(self.err_hists)} histograms to {fname}.")
        return fname

    def load(self, fname):
        """Load precomputed histograms from a .npz file."""
        logger.info(f"Loading precomputed histograms from {fname}...")
        data = np.load(fname, allow_pickle=True)
        self.err_hists = data["err_hists"].item()
        self.metadata = data["metadata"].item() if "metadata" in data else {}
        logger.info(f"Loaded {len(self.err_hists)} histograms from {fname}.")

        # Restore the settings used to build the histograms. Files saved by the
        #  original compute module have no min_count, which is then left as None
        entries = list(self.err_hists.values())
        self.flux_columns = list(self.err_hists.keys())
        for attr, values in (
            ("flux_unit", [e["flux_unit"] for e in entries]),
            ("nbins", [len(e["bins"][0]) for e in entries]),
            ("min_count", [e.get("min_count") for e in entries]),
        ):
            if len(set(values)) == 1:
                setattr(self, attr, values[0])
            else:
                setattr(self, attr, None)
                logger.warning(
                    f"Histograms in {fname} use different {attr} values ({values}); "
                    f"use get_unit()/get_bins() per column instead of self.{attr}."
                )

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
