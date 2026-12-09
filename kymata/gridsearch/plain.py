import gc
from logging import getLogger
from pathlib import Path
from typing import Optional

import numpy as np
from numpy.typing import NDArray
from scipy import stats

from kymata.entities.datatypes import Channel, Latency
from kymata.entities.contours import PredictedContour
from kymata.math.combinatorics import generate_derangement
from kymata.io.layouts import SensorLayout
from kymata.math.vector import normalize, window_stds_unnorm
from kymata.entities.expression import ExpressionSet, SensorExpressionSet, HexelExpressionSet
from kymata.math.probability import LOGP_BASE, p_to_logp
from kymata.plot.gridsearch import plot_top_five_channels_of_gridsearch

_logger = getLogger(__name__)


def do_gridsearch(
    emeg_values: NDArray,  # chans x reps x time
    contour: PredictedContour,
    channel_names: list,
    channel_space: str,
    start_latency: float,  # seconds
    emeg_t_start: float,  # seconds
    stimulus_shift_correction: float,  # seconds/second
    stimulus_delivery_latency: float,  # seconds
    emeg_sample_rate: float,  # Hertz
    emeg_layout: SensorLayout,
    plot_location: Optional[Path] = None,
    n_derangements: int = 1,
    seconds_per_split: float = 1,
    n_splits: int = 400,
    n_reps: int = 1,
    plot_top_five_channels: bool = False,
    overwrite: bool = True,
    selected_hemi: Optional[str] = None,
    selected_chan: Optional[int] = None,
    selected_lat_ms: Optional[Latency] = None,
    save_selected_distribution_to: Optional[Path] = None,
    seed: int | None = None,
) -> ExpressionSet:
    """
    Perform a grid search over all hexels for all latencies using EMEG data and a given transform.

    This function processes EMEG data to compute the correlation between sensor or source signals
    and a specified transform across multiple latencies. The results include statistical significance
    testing and optional plotting.

    Args:
        emeg_values (NDArray): A 2D array of EMEG values with shape (channels, reps, time).
        contour (PredictedContour): The transform against which the EMEG data will be correlated. It should
            have a `values` attribute representing the transform's values and a `sample_rate`
            attribute indicating its sample rate.
        channel_names (list): List of channel names corresponding to the EMEG data. For 'sensor' space,
            it is a flat list of sensor names. For 'source' space, it is a list containing two lists:
            left hemisphere and right hemisphere hexel names.
        channel_space (str): The type of channel space used, either 'sensor' or 'source'.
        start_latency (float): The starting latency for the grid search in seconds.
        emeg_t_start (float): The starting time of the EMEG data in seconds.
        stimulus_shift_correction (float): Correction factor for stimulus shift in seconds per second.
        stimulus_delivery_latency (float): Correction offset for stimulus delivery in seconds.
        plot_location (Optional[Path], optional): Path to save the plot of the top five channels of the
            grid search. If None, plotting is skipped. Default is None.
        emeg_sample_rate (float, optional): The sample rate of the EMEG data in Hertz.
        n_derangements (int, optional): Number of derangements (random permutations) used to create the
            null distribution. Default is 1.
        seconds_per_split (float, optional): Duration of each split in seconds. Default is 0.5 seconds.
        n_splits (int, optional): Number of splits used for analysis. Default is 800.
        n_reps (int, optional): Number of repetitions for each split. Default is 1.
        plot_top_five_channels (bool, optional): Plots the p-values and correlation values of the top
            five channels in the gridsearch. Default is False.
        overwrite (bool, optional): Whether to overwrite existing plot files. Default is True.
        selected_hemi (str, optional): If provided and not None: look for channel on this hemisphere.
        selected_chan (int, optional): If provided and not None: extract the distribution of z-transformed r values
            at the selected channel
        selected_lat_ms (Latency, optional): If provided and not None: extract the distribution of z-transformed r values
            at the selected latench. If None (the default), use the best latency.
        save_selected_distribution_to (Path, optional): If provided and not None: save the distribution to the specified
            file or directory. If None (the default), don't save.
        seed: (int, optional): Use this random seed in the gridsearch. If None (the default), a random seed will not
            be set.

    Returns:
        ExpressionSet: An ExpressionSet object (either SensorExpressionSet or HexelExpressionSet)
        containing the log p-values for each channel/hexel and latency.

    Notes:
        - The function down-samples the EMEG data to match the transform's sample rate.
        - The EMEG data is reshaped into segments of the specified duration (`seconds_per_split`).
        - Cross-correlations between the EMEG data and the transform are computed using FFT.
        - Statistical significance is assessed using a vectorized Welch's t-test.
        - If specified, the results are plotted and saved to the given location.
    """

    # Set random seed to keep derangement orderings
    # deterministic between runs
    if seed is not None:
        np.random.seed(seed)

    channel_space = channel_space.lower()
    if channel_space not in {"sensor", "source"}:
        raise NotImplementedError(channel_space)

    # We'll need to downsample the EMEG to match the transform's sample rate
    if emeg_sample_rate != contour.sample_rate_hz:
        _logger.warning(f"Data sample rate ({emeg_sample_rate} Hz) and "
                        f"transform sample rate ({contour.sample_rate_hz} Hz) differ. "
                        f"Data will be down-sampled.")
    downsample_ratio = emeg_sample_rate / contour.sample_rate_hz
    if downsample_ratio.is_integer():
        downsample_rate: int = int(emeg_sample_rate / contour.sample_rate_hz)
    else:
        raise ValueError(f"Data sample rate ({emeg_sample_rate} Hz) and "
                         f"transform sample rate ({contour.sample_rate_hz} Hz) are incompatible.")

    n_samples_per_split = int(seconds_per_split * emeg_sample_rate * 2 // downsample_rate)

    # the number of samples in the transform 'trial' which is half that needed for the EMEG
    n_trans_samples_per_split = n_samples_per_split // 2

    _logger.info(f"Total EMEG length is {emeg_values.shape[2] / emeg_sample_rate:.2f} s"
                 f" @ {emeg_sample_rate} Hz")
    _logger.info(f"Total transform length is {contour.values.shape[0] / contour.sample_rate_hz:.2f} s"
                 f" @ {contour.sample_rate_hz} Hz")

    trans_length = n_splits * n_trans_samples_per_split
    if trans_length < contour.values.shape[0]:
        _logger.warning(f"WARNING: not using full length of the file (only using {n_splits * seconds_per_split:.2f}s)")
        trans = contour.values[:trans_length].reshape(n_splits, n_trans_samples_per_split)
    else:
        trans = contour.values.reshape(n_splits, n_trans_samples_per_split)

    # In case trans contains a fully constant split, normalize will involve a divide by zero error, resulting in a nan
    # which will infect everything downstream. Rather than try and catch and fix that, we instead kick it back to the
    # invoker to say, just ensure that this can't happen.
    try:
        trans = normalize(trans)
    except (ZeroDivisionError, FloatingPointError) as ex:
        _logger.error("Could not normalize transform.")
        _logger.error(
            f"It's possible that the {contour.name} transform contains a constant {seconds_per_split}-second "
            "segment, which is invalid for gridsearch. Try increasing the seconds-per-split to greater than "
            f"{seconds_per_split} seconds, and adjust `n_splits` accordingly"
        )
        raise ex

    n_channels = emeg_values.shape[0]

    # Reshape EMEG into splits of `seconds_per_split` s
    split_initial_timesteps = [
        int(
            (start_latency * emeg_sample_rate)
            - (emeg_t_start * emeg_sample_rate)
            + round(
                i
                * emeg_sample_rate
                * seconds_per_split #seconds
                * (1 + stimulus_shift_correction) #seconds
            )  # splits, stretched by the shift correction
            + round(stimulus_delivery_latency * emeg_sample_rate)  # correct for stimulus delivery latency delay
        )
        for i in range(n_splits)
    ]

    emeg_reshaped = np.zeros((n_channels, n_splits * n_reps, n_samples_per_split), dtype=np.float32)
    for j in range(n_reps):
        for split_i in range(n_splits):
            split_start = split_initial_timesteps[split_i]
            split_stop = split_start + int(2 * emeg_sample_rate * seconds_per_split)
            emeg_reshaped[:, split_i + (j * n_splits), :] = emeg_values[
                :, j, split_start:split_stop:downsample_rate
            ]

    del emeg_values

    # Derangements for null distribution
    derangements = np.zeros((n_derangements, n_splits * n_reps), dtype=int)
    for der_i in range(n_derangements):
        derangements[der_i, :] = generate_derangement(n_splits * n_reps, n_splits)
    derangements = np.vstack(
        (np.arange(n_splits * n_reps), derangements)
    )  # Include the identity on top

    # Fast cross-correlation using FFT
    normalize(emeg_reshaped, inplace=True)
    emeg_stds = window_stds_unnorm(emeg_reshaped, n_trans_samples_per_split)
    emeg_reshaped = np.fft.rfft(emeg_reshaped, n=n_samples_per_split, axis=-1)
    F_trans = np.conj(np.fft.rfft(trans, n=n_samples_per_split, axis=-1))
    if n_reps > 1:
        F_trans = np.tile(F_trans, (n_reps, 1))
    corrs = np.zeros(
        (n_channels, n_derangements + 1, n_splits * n_reps, n_trans_samples_per_split), dtype=np.float32
    )
    for der_i, derangement in enumerate(derangements):
        deranged_emeg = emeg_reshaped[:, derangement, :]
        corrs[:, der_i] = (
            np.fft.irfft(deranged_emeg * F_trans)[:, :, :n_trans_samples_per_split]
            / emeg_stds[:, derangement]
        )

    del deranged_emeg, emeg_reshaped

    # In case there was a large part of the transform which was constant, the corr will be undefined (nan).
    # We want p-vals here to be 1.

    # derive pvalues
    log_pvalues = _ttest(corrs)

    latencies_ms = np.linspace(
        (start_latency * emeg_sample_rate),
        (start_latency * emeg_sample_rate) + (seconds_per_split * 1000),
        n_trans_samples_per_split + 1,
    )[:-1]

    if selected_chan is not None:
        # Use z-transformed Rs to compare specified transforms at specified channels
        corrs_z = 0.5 * np.log((1 + corrs) / (1 - corrs))

        # Get the distribution over splits of the corr of the peak value
        # Assuming source space
        hexels_l, hexels_r = channel_names
        hexels = hexels_l if selected_hemi == "L" else hexels_r
        chan_idx = hexels.index(selected_chan)
        # Get the best lat or the specified lat
        if selected_lat_ms is None:
            selected_lat_idx = np.argmin(log_pvalues[chan_idx, :])
            _logger.info(f"No latency selected. Using best latency {latencies_ms[selected_lat_idx]}ms"
                         f" ({selected_lat_idx=})")
        else:
            # Get idx by comparing strings up to 2sf
            selected_lat_idx = [f"{ms:.2f}" for ms in latencies_ms].index(f"{selected_lat_ms:.2f}")
            _logger.info(f"Selected latency {selected_lat_ms}"
                         f" ({selected_lat_idx} → {latencies_ms[selected_lat_idx]})")
        distribution = corrs_z[chan_idx, 0, :, selected_lat_idx].flatten()

        _logger.info(f"Peak Z(R) distribution for {transform.name}"
                     f" at channel {selected_chan}"
                     f" and latency {latencies_ms[selected_lat_idx]}ms ({selected_lat_idx=})")
        if save_selected_distribution_to is not None:
            if save_selected_distribution_to.is_dir() or not save_selected_distribution_to.suffix:
                # It's a directory
                save_selected_distribution_to.mkdir(exist_ok=True)
                loc = save_selected_distribution_to / f"peak_zr_dist_{transform.name}_c{selected_hemi}{selected_chan}_t{latencies_ms[selected_lat_idx]}.csv"
            else:
                # It's a file
                loc = save_selected_distribution_to
            if loc.exists() and not overwrite:
                raise FileExistsError(loc)
            with open(loc, "w") as f:
                f.writelines([
                    f"{val}\n"
                    for val in distribution
                ])

    if plot_top_five_channels:
        # work out autocorrelation for channel-by-channel plots
        noise = normalize(np.random.randn(trans.shape[0], trans.shape[1])) * 0
        noisy_trans = trans + noise
        normalize(noisy_trans, inplace=True)

        F_noisy_trans = np.fft.rfft(noisy_trans, n=n_trans_samples_per_split, axis=-1)
        F_trans = np.conj(np.fft.rfft(trans, n=n_trans_samples_per_split, axis=-1))

        auto_corrs = np.fft.irfft(F_noisy_trans * F_trans)

        del F_trans

        plot_top_five_channels_of_gridsearch(
            latencies=latencies_ms,
            corrs=corrs,
            transform_name=contour.name,
            auto_corr=auto_corrs,
            save_to=plot_location,
            logp_values=log_pvalues,
            overwrite=overwrite,
            error_band_scaling_factor=0.1,  # @neukym: For visualisation only
        )
        del auto_corrs

    if channel_space == "sensor":
        es = SensorExpressionSet(
            transforms=contour.name,
            latencies=latencies_ms / 1000,  # seconds
            sensors=channel_names,
            data=log_pvalues,
            sensor_layout=emeg_layout,
        )
    elif channel_space == "source":
        es = HexelExpressionSet(
            transforms=contour.name,
            latencies=latencies_ms / 1000,  # seconds
            hexels_lh=channel_names[0],
            hexels_rh=channel_names[1],
            # Unstack the data
            data_lh=log_pvalues[: len(channel_names[0]), :],
            data_rh=log_pvalues[len(channel_names[0]) :, :],
        )
    else:
        raise NotImplementedError(channel_space)
    
    del corrs, log_pvalues
    gc.collect()

    return es


def _ttest(corrs: NDArray, use_all_lats: bool = True) -> NDArray:
    """
    Perform a vectorized Welch's t-test on correlation matrices.

    This function calculates the two-sample Welch's t-test statistics and their corresponding
    log p-values for given correlation matrices. The test compares true correlation values against
    null (random) correlation values after applying Fisher's Z-transformation.

    Parameters:
    -----------
    corrs : NDArray
        A 4D array of correlation values with shape (n_channels, n_derangements, n_splits, t_steps).
        - n_channels: Number of channels.
        - n_derangements: Number of derangements (random permutations).
        - n_splits: Number of splits or repetitions.
        - t_steps: Number of time steps.

    use_all_lats : bool, optional
        If True, use all latencies for computing the mean and variance of null correlations.
        If False, compute mean and variance per time step. Default is True.

    Returns:
    --------
    NDArray
        A 2D array of log p-values with shape (n_channels, t_steps), representing the log p-values
        of the t-tests for each channel and time step.

    Notes:
    ------
    - The correlation values are first transformed using Fisher's Z-transformation.
    - The function computes the mean and variance of the transformed true and null correlations.
    - Welch's t-test is then performed in a vectorized manner to obtain the t-statistics.
    - Depending on the degrees of freedom, either the t-distribution or normal distribution is used
      to compute the log p-values.
    - The function ensures numerical stability and precision by applying log transformations where necessary.

    """
    n_channels, n_derangements, n_splits, t_steps = corrs.shape

    # Fisher Z-Transformation
    corrs_z = 0.5 * np.log((1 + corrs) / (1 - corrs))

    # Non-deranged values are on top
    true_mean = np.mean(corrs_z[:, 0, :, :], axis=1)
    true_var = np.var(corrs_z[:, 0, :, :], axis=1, ddof=1)
    true_n = n_splits

    # Recompute mean and var for null correlations
    if use_all_lats:
        rand_mean = np.mean(
            corrs_z[:, 1:, :, :].reshape(n_channels, -1), axis=1
        ).reshape(n_channels, 1)
        rand_var = np.var(
            corrs_z[:, 1:, :, :].reshape(n_channels, -1), axis=1, ddof=1
        ).reshape(n_channels, 1)
        rand_n = n_splits * n_derangements * t_steps
    else:
        rand_mean = np.mean(
            corrs_z[:, 1:, :, :].reshape(n_channels, -1, t_steps), axis=1
        )
        rand_var = np.var(
            corrs_z[:, 1:, :, :].reshape(n_channels, -1, t_steps), axis=1, ddof=1
        )
        rand_n = n_splits * n_derangements

    # Vectorized two-sample t-tests for all channels and time steps
    numerator = true_mean - rand_mean
    denominator = np.sqrt(true_var / true_n + rand_var / rand_n)
    df = (true_var / true_n + rand_var / rand_n) ** 2 / (
        (true_var / true_n) ** 2 / (true_n - 1)
        + (rand_var / rand_n) ** 2 / (rand_n - 1)
    )

    t_stat = numerator / denominator

    if np.min(df) <= 300:
        p = stats.t.sf(np.abs(t_stat), df) * 2  # two-tailed p-value
        log_p = p_to_logp(p)
    else:
        # norm v good approx for this, (logsf for t not implemented in logspace)
        log_p = stats.norm.logsf(np.abs(t_stat)) + np.log(2)
        log_p /= np.log(LOGP_BASE)  # log base correction

    return log_p
