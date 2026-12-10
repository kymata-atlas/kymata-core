from logging import getLogger, basicConfig, INFO
from pathlib import Path
import time
import gc
from inspect import signature
import re
from typing import Optional, Literal, Annotated as A

from cyclopts import App, Parameter as Param

import numpy as np

from kymata.datasets.data_root import data_root_path
from kymata.entities.contours import PredictedContour
from kymata.gridsearch.plain import do_gridsearch
from kymata.io.config import load_config
from kymata.io.contours import load_contours
from kymata.io.logging import log_message, date_format
from kymata.io.nkg import save_expression_set
from kymata.io.layouts import SensorLayout, MEGLayout, EEGLayout
from kymata.preproc.source import load_emeg_pack
from kymata.plot.expression import expression_plot
from kymata.system.reflection import kymata_installed_as_dependency


_default_output_dir = Path(data_root_path(), "output")
_logger = getLogger(__file__)
_app = App()


def get_config_value_with_fallback(config: dict, config_key: str, fallback):
    """
    Get a value from the config, with a default fallback, and a notification explaining this.
    """
    try:
        return config[config_key]
    except KeyError:
        _logger.error(f'Config did not contain any value for "{config_key}", falling back to default value {fallback}')
        return fallback


@_app.default
def main(
        config: A[str, Param("--config")],
        # Transforms
        transform_names:       A[list[str],                                Param("--transform-name", consume_multiple=True)],
        input_stream:          A[Literal["auditory", "visual", "tactile"], Param("--input-stream")],
        transform_path:        A[str,                                      Param("--transform-path")] = "predicted_function_contours/GMSloudness/stimulisig",
        transform_sample_rate: A[float,                                    Param(name=("--transform-sample-rate", "--transform_sample_rate"))] = 1000,
        replace_nans:          A[Literal["zero", "mean"] | None,           Param(name=("--replace-nans", "--replace_nans"))] = None,
        # Paths
        emeg_dir:                     A[str,            Param("--emeg-dir")] = "interim_preprocessing_files/3_trialwise_sensorspace/evoked_data/",
        data_root:                    A[Path,           Param("--data-root")] = Path("/imaging/projects/cbu/kymata/data/"),
        save_name:                    A[Optional[str],  Param("--save-name")] = None,
        save_expression_set_location: A[Optional[Path], Param("--save-expression-set-location")] = None,
        save_plot_location:           A[Optional[Path], Param("--save-plot-location")] = None,
        # Participants
        single_participant_override: A[str | None,                    Param("--single-participant-override")] = None,
        ave_mode:                    A[Literal["ave", "concatenate"], Param("--ave-mode")] = "ave",
        # Data
        resample:          A[float, Param("--resample")] = 200,
        seconds_per_split: A[float, Param("--seconds-per-split")] = 1,
        n_splits:          A[int,   Param("--n-splits")] = 400,
        n_derangements:    A[int,   Param("--n-derangements")] = 6,
        start_latency:     A[float, Param("--start-latency")] = -0.2,
        emeg_t_start:      A[float, Param("--emeg-t-start")] = -0.2,
        # For source space
        use_inverse_operator:    A[bool,  Param("--use-inverse-operator")] = False,
        inverse_operator_suffix: A[str,   Param("--inverse-operator-suffix")] = "_ico5-3L-loose02-cps-nodepth-fusion-inv.fif",
        morph:                   A[bool,  Param("--morph")] = False,
        snr:                     A[float, Param("--snr")] = 3,
        # Output options
        plot_top_channels:       A[bool,  Param("--plot-top-channels")] = False,
        selected_chan: A[str | None, Param("--selected-chan")] = None,
        selected_lat_ms: A[float | None, Param("--selected-lat-ms")] = None,
        # Analysis specific
        overwrite:               A[bool,  Param("--overwrite")] = False,
) -> None:
    """
    Run the plain gridsearch.
    
    Args:
        config: Either the path to the config file to be used, or the name of the config file to be used if included
            with kymata-core.
        transform_names: "transform names in stimulisig".
        input_stream: The input stream for the transforms being tested.
        transform_path: Location of transform stimulisig. Either supply relative to the data dir, or as an absolute
            path. Supports `.ctr`, `.npz`, and legacy stimulisig `.mat` files.
        transform_sample_rate: The original sample rate of the transform contour.
        replace_nans: If the transform contour contains NaN values, this will replace them with the specified values.
        emeg_dir: EMEG directory, relative to base dir
        data_root: Root directory of kymata data
        save_name: Specify the name of the saved .nkg file.
        save_expression_set_location: Save the results of the gridsearch into an ExpressionSet .nkg file.
        save_plot_location: Save an expression plots, and other plots, in this location.
        single_participant_override: Supply to run only on one participant
        ave_mode: `ave`: average over the list of repetitions. `concatenate`: treat them as extra data.
        resample: Resample rate for both transform and EMEG data, in Hz. (E.g. if the transform sample rate is 1000Hz,
            this can be 100, 200, 250, 500, 1000.
        seconds_per_split: Seconds in each split of the recording, also maximum range of latencies being checked
        n_splits: Number of splits to split the recording into, (set to stimulus_length/seconds_per_split for full file).
        n_derangements: Number of deragements for the null distribution.
        start_latency: Earliest latency to check in cross correlation.
        emeg_t_start: Start of the emeg evoked files relative to the start of the transform.
        use_inverse_operator: Use inverse operator to conduct gridsearch in source space.
        inverse_operator_suffix: Inverse solution suffix.
        morph: Morph hexel data to fs-average space prior to running gridsearch. Only has an effect if an inverse
            operator is specified.
        snr: Inverse solution SNR.
        plot_top_channels: Plots the p-values and correlations of the top channels in the gridsearch.
        selected_chan: Optional source hexel for distribution diagnostics (requires backend support).
        selected_lat_ms: Optional latency in milliseconds for distribution diagnostics.
        overwrite: Silently overwrite existing files.
    """

    start = time.time()
    if not transform_names or len(set(transform_names)) != len(transform_names):
        raise ValueError("Specify a non-empty list of distinct transform names.")

    # Preserve main's dependency-mode requirements.
    if save_expression_set_location is None:
        if kymata_installed_as_dependency():
            raise ValueError("Must specify expression set save location when running kymata as a dependency")
        save_expression_set_location = _default_output_dir
    if save_plot_location is None:
        if kymata_installed_as_dependency():
            raise ValueError("Must specify plot save location when running kymata as a dependency")
        save_plot_location = _default_output_dir

    specified_config_file = Path(config)
    if not specified_config_file.exists():
        specified_config_file = Path(__file__).parent.parent / "dataset_config" / config
    _logger.info(f"Loading config file from {specified_config_file}")
    dataset_config = load_config(str(specified_config_file))

    participants = ([single_participant_override] if single_participant_override is not None
                    else dataset_config.get("participants"))
    if not participants:
        raise ValueError("No participants specified in config or CLI.")
    base_dir = Path(data_root, dataset_config.get("dataset_directory_name", "dataset_4-english-narratives"))
    stream_prefix = {"auditory": "audio", "visual": "visual", "tactile": "tactile"}[input_stream]
    stimulus_shift_correction = dataset_config[f"{stream_prefix}_delivery_drift_correction"]
    stimulus_delivery_latency = dataset_config[f"{stream_prefix}_delivery_latency"]
    emeg_sample_rate = float(dataset_config.get("sample_rate", 1000))
    target_rate = resample if resample is not None else emeg_sample_rate
    sensor_layout = SensorLayout(
        meg=MEGLayout(dataset_config["meg_sensor_layout"]),
        eeg=EEGLayout(dataset_config["eeg_sensor_layout"]),
    )

    channel_space = "source" if use_inverse_operator else "sensor"
    if use_inverse_operator and not morph and len(set(participants)) > 1:
        raise ValueError("Combining source-space data across participants requires morphing to a common space.")
    emeg_path = base_dir / emeg_dir
    reconstruction_dir = base_dir / "interim_preprocessing_files" / "4_hexel_current_reconstruction"
    morph_dir = reconstruction_dir / "morph_maps"
    invsol_npy_dir = reconstruction_dir / "npy_invsol"
    inverse_operator_dir = (base_dir / dataset_config["inverse_operator"] if use_inverse_operator else None)

    # The branch-specific diagnostic API must also be merged into plain.py.
    diagnostic_kwargs = _diagnostic_kwargs(selected_chan, selected_lat_ms, save_expression_set_location)
    save_expression_set_location.mkdir(parents=True, exist_ok=True)
    save_plot_location.mkdir(parents=True, exist_ok=True)

    contour_path = _resolve_contour_path(transform_path, base_dir)
    _logger.info(f"Loading transforms from {contour_path}")
    read_contour = _make_contour_reader(contour_path, transform_sample_rate)
    _logger.info(f"Dataset: {dataset_config.get('dataset_directory_name')}")
    _logger.info(f"Transforms to be tested: {transform_names}")
    _logger.info(f"Gridsearch will be applied in {channel_space} space")

    # The only modality-specific differences are the data files, contour names,
    # legacy padding, and output naming. Everything else uses the same pipeline.
    if input_stream == "tactile":
        run_count = int(dataset_config.get("number_of_runs", 5))
        num_reps = int(dataset_config.get("repetitions_per_runs", 1))
        if run_count < 1 or num_reps < 1:
            raise ValueError("number_of_runs and repetitions_per_runs must be positive.")
        runs = range(1, run_count + 1)
    else:
        runs = (None,)

    combined_expression_set = None
    for run in runs:
        if run is None:
            if single_participant_override is not None and ave_mode == "concatenate":
                emeg_filenames = [f"{single_participant_override}_rep{i}" for i in range(8)]
            else:
                emeg_filenames = [f"{p}-ave" for p in participants]
            run_transform_names = transform_names
        else:
            # The unsuffixed diagnostic 'test' contour is evaluated on run 1 only.
            # Explicitly numbered transforms already identify their tactile run.
            run_transform_names = []
            for name in transform_names:
                if name == "test":
                    if run == 1:
                        run_transform_names.append(name)
                    continue
                run_match = re.search(r"(?:^|_)D?(\d+)(?:_|$)", name, re.IGNORECASE)
                if run_match:
                    if int(run_match.group(1)) == run:
                        run_transform_names.append(name)
                else:
                    run_transform_names.append(f"{name}_{run}")
            if not run_transform_names:
                continue
            emeg_filenames = _tactile_filenames(participants, run, num_reps)

        if not emeg_filenames:
            raise ValueError(f"No EMEG files selected for run {run}.")
        _logger.info(f"Run {run}: loading {len(emeg_filenames)} EMEG file(s)")
        t0 = time.time()
        emeg_values, ch_names, n_reps = load_emeg_pack(
            emeg_filenames,
            emeg_dir=emeg_path,
            morph_dir=morph_dir if morph and use_inverse_operator else None,
            ave_mode=ave_mode,
            inverse_operator_dir=inverse_operator_dir,
            inverse_operator_suffix=inverse_operator_suffix,
            snr=snr,
            old_morph=use_inverse_operator and not morph,
            invsol_npy_dir=invsol_npy_dir,
            ch_names_path=invsol_npy_dir / "ch_names.npy",
        )
        _logger.info(f"Time to load EMEG: {time.time() - t0:.4f}s")

        for contour_name in run_transform_names:
            _logger.info(f"Running gridsearch on {contour_name}")
            contour = read_contour(contour_name)
            if run is None:
                # Preserve the non-tactile main branch's 200-sample legacy padding,
                # without accidentally resetting the contour's sample rate to 1000 Hz.
                contour = PredictedContour(
                    name=contour.name,
                    values=np.concatenate([np.zeros(200, dtype=contour.values.dtype), contour.values]),
                    sample_rate_hz=contour.sample_rate_hz,
                )
            contour = _do_replace_nans(contour, replace_nans)
            if contour.sample_rate_hz != target_rate:
                _logger.info(f"Resampling {contour.name}: {contour.sample_rate_hz} → {target_rate} Hz")
                contour = contour.resampled(target_rate)

            es = do_gridsearch(
                emeg_values=emeg_values,
                channel_names=ch_names,
                channel_space=channel_space,
                contour=contour,
                seconds_per_split=seconds_per_split,
                n_derangements=n_derangements,
                n_splits=n_splits,
                n_reps=n_reps,
                emeg_sample_rate=emeg_sample_rate,
                start_latency=start_latency,
                plot_location=save_plot_location,
                emeg_t_start=emeg_t_start,
                stimulus_shift_correction=stimulus_shift_correction,
                stimulus_delivery_latency=stimulus_delivery_latency,
                plot_top_five_channels=plot_top_channels,
                overwrite=overwrite,
                emeg_layout=sensor_layout,
                seed=dataset_config.get("random_seed_gridsearch"),
                **diagnostic_kwargs,
            )
            if combined_expression_set is None:
                combined_expression_set = es
            else:
                combined_expression_set += es
            del es, contour

        # Do not keep the previous run's large arrays while loading the next run.
        del emeg_values, ch_names, n_reps
        gc.collect()

    if combined_expression_set is None:
        raise RuntimeError("No expression sets were generated.")

    if save_name:
        combined_names = save_name
    elif input_stream == "tactile":
        combined_names = "all_tactile"
    elif len(transform_names) > 2:
        combined_names = f"{len(transform_names)}_transforms_gridsearch"
    else:
        combined_names = "_+_".join(transform_names) + "_gridsearch"

    es_save_path = (save_expression_set_location / combined_names).with_suffix(".nkg")
    _logger.info(f"Saving expression set to {es_save_path}")
    save_expression_set(combined_expression_set, to_path_or_file=es_save_path, overwrite=overwrite)

    plot_name = combined_names
    if input_stream != "tactile" and single_participant_override is not None:
        plot_name += f"_{single_participant_override}"
    fig_save_path = (save_plot_location / plot_name).with_suffix(".png")
    _logger.info(f"Saving expression plot to {fig_save_path}")
    plot_kwargs = {}
    if input_stream != "tactile":
        plot_kwargs["color"] = {"IL": "#b11e34", **{f"IL{i}": "#a201e9" for i in range(1, 10)}, "STL": "#d388b5"}
    expression_plot(
        combined_expression_set,
        paired_axes=channel_space == "source",
        save_to=fig_save_path,
        overwrite=overwrite,
        **plot_kwargs,
    )
    elapsed = time.time() - start
    _logger.info(f'Time taken: {time.strftime("%H:%M:%S", time.gmtime(elapsed))} ({elapsed:.4f}s)')


def _tactile_filenames(participants: list[str], run: int, num_reps: int) -> list[str]:
    """Retain the tactile branch's dataset-specific filename/exclusion rules."""
    if num_reps == 1:
        return [f"{p}_run{run}" for p in participants]
    filenames = []
    for p in participants:
        if run == 1 and "11" in p and len(participants) >= 3:
            continue  # Original dataset-specific run exclusion.
        if p.startswith("participant_") and int(p.split("_")[1].rstrip("b")) > 10:
            filenames.extend(f"{p}_run{run}_rep{j}" for j in range(1, num_reps + 1))
        else:
            filenames.append(f"{p}_run{run}")
    return filenames


def _resolve_contour_path(transform_path: str, base_dir: Path) -> Path:
    """Accept explicit files and legacy suffixless paths, relative or absolute."""
    path = Path(transform_path)
    candidates = (path, base_dir / path) if not path.is_absolute() else (path,)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
        if not candidate.suffix:
            for suffix in (".ctr", ".npz", ".mat"):
                with_suffix = candidate.with_suffix(suffix)
                if with_suffix.is_file():
                    return with_suffix
    raise FileNotFoundError(f"Could not find contour file {transform_path!r} (also checked {base_dir}).")


def _make_contour_reader(path: Path, sample_rate: float):
    """Use modern contours, with a per-vector reader for legacy stimulisig archives."""
    if path.suffix in (".ctr", ".npz"):
        try:
            contours = load_contours(path, replace_sample_rate=sample_rate)
        except ValueError:
            if path.suffix != ".npz":
                raise
            # Old archives can have differently sized vectors or BRUCE matrices,
            # which cannot be stored together in a modern PredictedContourSet.
            with np.load(path) as data:
                if any(key.startswith("_kymata-") for key in data.files):
                    raise  # Do not silently reinterpret malformed native contours.
            _logger.warning("Reading legacy NPZ contours individually: %s", path)
        else:
            return lambda name: contours[name]

        def read_npz(name):
            with np.load(path) as data:
                return _legacy_contour(name, data[name], sample_rate)
        return read_npz

    if path.suffix == ".mat":
        from scipy.io import loadmat
        mat = loadmat(str(path))
        if "stimulisig" not in mat:
            raise ValueError("Only legacy stimulisig MAT files are supported; convert BRUCE/neurogram MAT files to NPZ first.")
        data = mat["stimulisig"]
        return lambda name: _legacy_contour(name, data[name][0, 0], sample_rate)

    raise ValueError(f"Unsupported contour file extension: {path.suffix}")


def _legacy_contour(name: str, values: np.ndarray, sample_rate: float) -> PredictedContour:
    values = np.asarray(values)
    if "neurogram" in name and values.ndim == 2 and values.shape[0] >= 10:
        values = np.mean(values[5:10], axis=0)  # Original BRUCE neuron selection.
    values = np.squeeze(values)
    if values.ndim != 1:
        raise ValueError(f"Contour {name!r} must be a vector, got shape {values.shape}.")
    return PredictedContour(name=name, values=values, sample_rate_hz=sample_rate)


def _diagnostic_kwargs(selected_chan, selected_lat_ms, output_dir: Path) -> dict:
    if selected_chan is None and selected_lat_ms is None:
        return {}
    if selected_chan is not None and not re.fullmatch(r"[A-Za-z]\d+", selected_chan):
        raise ValueError("--selected-chan must be a hemisphere letter followed by a hexel number.")
    kwargs = dict(
        selected_hemi=selected_chan[0] if selected_chan is not None else None,
        selected_chan=int(selected_chan[1:]) if selected_chan is not None else None,
        selected_lat_ms=selected_lat_ms,
        save_selected_distribution_to=output_dir,
    )
    missing = kwargs.keys() - signature(do_gridsearch).parameters.keys()
    if missing:
        raise NotImplementedError(
            "Selected-channel diagnostics require the tactile branch's changes to "
            "kymata/gridsearch/plain.py to be ported to the contour API. "
            f"Missing do_gridsearch parameters: {', '.join(sorted(missing))}"
        )
    return kwargs


def _do_replace_nans(contour: PredictedContour, replace_nans: str | None) -> PredictedContour:
    values = contour.values.copy()
    mask = np.isnan(values)
    n_nan = np.count_nonzero(mask)
    if n_nan:
        message = f"Contour {contour.name!r} contained {n_nan:,} NaNs ({100 * n_nan / values.size:.2f}%)"
        if replace_nans is None:
            raise ValueError(f"{message}. Consider --replace-nans zero or mean.")
        if replace_nans == "zero":
            values[mask] = 0
        elif replace_nans == "mean":
            if mask.all():
                raise ValueError(f"{message}; cannot calculate a mean of an entirely NaN contour.")
            values[mask] = np.nanmean(values)
        else:
            raise ValueError(f"Unknown NaN replacement policy: {replace_nans}")
        _logger.warning(f"{message}; replaced using {replace_nans}.")
        return PredictedContour(name=contour.name, values=values, sample_rate_hz=contour.sample_rate_hz)
    return contour


if __name__ == "__main__":
    basicConfig(format=log_message, datefmt=date_format, level=INFO)
    _app()
