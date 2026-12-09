import os.path
from logging import getLogger
from typing import Optional

from colorama import Fore, Style
import mne
import numpy as np
from numpy.typing import NDArray
from pandas import DataFrame, Index
from pathlib import Path
from matplotlib import pyplot as plt
import seaborn as sns

from kymata.io.audio import load_wav_as_floats
from kymata.io.cli import print_with_color, input_with_color
from kymata.io.config import load_config, modify_param_config
from kymata.io.file import PathType
from kymata.io.logging import describe_higher_lower_than
from kymata.preproc.sensor import fit_drift_delay


_logger = getLogger(__name__)

CHANNEL_TRIGGER = "STI101"
CHANNEL_AUDIO_MISC_RECORDING = 'MISC006'  # MISC006 is local recording of audio stimulus presentation
TRIGGER_REP_ONSET = 3


def run_first_pass_cleansing_and_maxwell_filtering(
    list_of_participants: list[str],
    data_root_dir: str,
    dataset_directory_name: str,
    n_runs: int,
    n_reps: int,
    tactile: bool,
    empty_room_estimate_year: str,
    skip_maxfilter_if_previous_runs_exist: bool,
    automatic_bad_channel_detection_requested: bool,
    supress_excessive_plots_and_prompts: bool,
    raw_emeg_path: Optional[Path] = None,
    processed_path: Optional[Path] = None,
    meg_only: bool = False,
) -> None:
    if raw_emeg_path is None:
        raw_emeg_path = Path(data_root_dir, dataset_directory_name, "raw_emeg")
    if processed_path is None:
        processed_path = Path(
            data_root_dir,
            dataset_directory_name,
            "interim_preprocessing_files",
            "1_maxfiltered",
        )
        processed_path.mkdir(exist_ok=True)

    for participant in list_of_participants:
        config_path = Path(
            raw_emeg_path, participant, f"{participant}_recording_config.yaml"
        )
        for run in range(1, n_runs + 1):
            # set filename. (Use .fif.gz extension to use gzip to compress)
            if tactile and n_reps > 1:
                saved_maxfiltered_path = Path(
                    processed_path, f"{participant}_run{run!s}_rep{n_reps!s}_raw_sss.fif"
                )
                
            else:
                saved_maxfiltered_path = Path(
                    processed_path, f"{participant}_run{run!s}_raw_sss.fif"
                )

            if (
                skip_maxfilter_if_previous_runs_exist
                and saved_maxfiltered_path.exists()
            ):
                print_with_color(
                    f"Skipping first pass filtering and Maxfiltering for {participant} [Run {str(run)}]...",
                    Fore.GREEN,
                )

            else:
                # Preprocessing Participant and run info
                print_with_color(
                    f"Loading participant {participant} [Run {str(run)}]...", Fore.GREEN
                )

                # Load data
                print_with_color("   Loading Raw data...", Fore.GREEN)

                if tactile and n_reps > 1:

                    for rep in range(1, n_reps + 1):
                        saved_maxfiltered_path = Path(
                            processed_path, f"{participant}_run{run!s}_rep{rep!s}_raw_sss.fif"
                        )                        
                        raw_fif_data = mne.io.Raw(
                            Path(
                                raw_emeg_path,
                                participant,
                                f"{participant}_run{run!s}_rep{rep!s}_raw.fif",
                            ),
                            preload=True,
                        )
                        # Rename any channels that require it, and their type
                        recording_config = load_config(config_path)
                        ecg_and_eog_channel_name_and_type_overwrites = recording_config[
                            "ECG_and_EOG_channel_name_and_type_overwrites"
                        ]

                        # Set EOG and ECG types for clarity (normally shouldn't change anything, but we do it anyway)
                        ecg_and_eog_channel_type_overwrites = {}
                        for key, value in ecg_and_eog_channel_name_and_type_overwrites.items():
                            ecg_and_eog_channel_type_overwrites[key] = value["new_type"]
                        raw_fif_data.set_channel_types(
                            ecg_and_eog_channel_type_overwrites, verbose=None
                        )

                        # Set EOG and ECG names for clarity
                        ecg_and_eog_channel_name_overwrites = {}
                        for key, value in ecg_and_eog_channel_name_and_type_overwrites.items():
                            ecg_and_eog_channel_name_overwrites[key] = value["new_name"]
                        raw_fif_data.rename_channels(
                            ecg_and_eog_channel_name_overwrites, allow_duplicates=False
                        )

                        # Set bad channels (manually)
                        print_with_color("   Setting bad channels...", Fore.GREEN)
                        print_with_color("   ...manual", Fore.GREEN)

                        raw_fif_data.info["bads"] = recording_config["bad_channels"]

                        response = input_with_color(
                            "Would you like to see the raw data? Recommended if you want to confirm"
                            + " ECG, HEOG, VEOG are correct, and to mark further EEG bads (they will be saved directly) "
                            + " (y/n)",
                            Fore.MAGENTA,
                        )
                        if response == "y":
                            print("...Plotting Raw data.")
                            mne.viz.plot_raw(raw_fif_data, scalings="auto", block=True)
                        else:
                            print("...assuming you want to continue without looking at the raw data.")

                        # Write back selected bad channels back to participant's config .yaml file
                        modify_param_config(
                            config_path,
                            "bad_channels",
                            [str(item) for item in sorted(raw_fif_data.info["bads"])],
                        )

                        # Get the head positions
                        chpi_amplitudes = mne.chpi.compute_chpi_amplitudes(raw_fif_data)
                        chpi_locs = mne.chpi.compute_chpi_locs(raw_fif_data.info, chpi_amplitudes)
                        head_pos_data = mne.chpi.compute_head_pos(raw_fif_data.info, chpi_locs, verbose=True)

                        print_with_color("   Removing CHPI ...", Fore.GREEN)

                        # Remove hpi & line
                        raw_fif_data = mne.chpi.filter_chpi(raw_fif_data, include_line=False)

                        print_with_color("   Removing mains component (50Hz and harmonics) from MEG & EEG...", Fore.GREEN)

                        raw_fif_data.compute_psd(tmax=1000000, fmax=500, average="mean").plot()

                        # note that EEG and MEG do not have the same frequencies, so we remove them seperately
                        meg_picks = mne.pick_types(raw_fif_data.info, meg=True)
                        meg_freqs = (50, 100, 120, 150, 200, 240, 250, 360, 400, 450)
                        raw_fif_data = raw_fif_data.notch_filter(freqs=meg_freqs, picks=meg_picks)

                        if not meg_only:

                            eeg_picks = mne.pick_types(raw_fif_data.info, eeg=True)
                            eeg_freqs = (50, 150, 250, 300, 350, 400, 450)
                            raw_fif_data = raw_fif_data.notch_filter(freqs=eeg_freqs, picks=eeg_picks)

                        fig = raw_fif_data.compute_psd(tmax=1000000, fmax=500, average="mean").plot()
                        psd_checks_dir = Path(processed_path, "power_spectral_density_checks")
                        psd_checks_dir.mkdir(exist_ok=True)
                        fig.savefig(Path(psd_checks_dir,f"{participant}_run{run!s}_power_spectral_density_after_notch_filters.png"))

                        if automatic_bad_channel_detection_requested:
                            print_with_color("   ...automatic", Fore.GREEN)
                            raw_fif_data = apply_automatic_bad_channel_detection(raw_fif_data, empty_room_estimate_year)

                        # Apply SSS and movement compensation
                        print_with_color("   Applying SSS and movement compensation...", Fore.GREEN)

                        fine_cal_file = str(Path(Path(__file__).parent.parent,
                                "data",
                                "cbu_specific_files/SSS/sss_cal_"
                                + empty_room_estimate_year
                                + ".dat",))
                        crosstalk_file = str(Path(Path(__file__).parent.parent,
                                "data",
                                "cbu_specific_files/SSS/ct_sparse_"
                                + empty_room_estimate_year
                                + ".fif"))

                        if not supress_excessive_plots_and_prompts:
                            mne.viz.plot_head_positions(
                                head_pos_data,
                                mode="field",
                                destination=raw_fif_data.info["dev_head_t"],
                                info=raw_fif_data.info,
                            )

                        raw_fif_data_sss_movecomp_tr = mne.preprocessing.maxwell_filter(
                            raw_fif_data,
                            cross_talk=crosstalk_file,
                            calibration=fine_cal_file,
                            head_pos=head_pos_data,
                            coord_frame="head",
                            st_correlation=0.980,
                            st_duration=10,
                            destination=(0, 0, 0.04),
                            # note that using extended_proj/eSSS makes no difference
                            verbose=True,
                        )

                        fig = raw_fif_data_sss_movecomp_tr.compute_psd(tmax=1000000, fmax=500, average="mean").plot()
                        fig.savefig(Path(psd_checks_dir, f"{participant}_run{run!s}_power_spectral_density_aftermaxfilter.png"))

                        raw_fif_data_sss_movecomp_tr.save(saved_maxfiltered_path, fmt="short")


                else:
                    raw_fif_data = mne.io.Raw(
                        Path(
                            raw_emeg_path, participant, f"{participant}_run{run!s}_raw.fif"
                        ),
                        preload=True,
                    )

                    # Rename any channels that require it, and their type
                    recording_config = load_config(config_path)
                    ecg_and_eog_channel_name_and_type_overwrites = recording_config[
                        "ECG_and_EOG_channel_name_and_type_overwrites"
                    ]

                    # Set EOG and ECG types for clarity (normally shouldn't change anything, but we do it anyway)
                    ecg_and_eog_channel_type_overwrites = {}
                    for key, value in ecg_and_eog_channel_name_and_type_overwrites.items():
                        ecg_and_eog_channel_type_overwrites[key] = value["new_type"]
                    raw_fif_data.set_channel_types(
                        ecg_and_eog_channel_type_overwrites, verbose=None
                    )

                    # Set EOG and ECG names for clarity
                    ecg_and_eog_channel_name_overwrites = {}
                    for key, value in ecg_and_eog_channel_name_and_type_overwrites.items():
                        ecg_and_eog_channel_name_overwrites[key] = value["new_name"]
                    raw_fif_data.rename_channels(
                        ecg_and_eog_channel_name_overwrites, allow_duplicates=False
                    )

                    # Set bad channels (manually)
                    print_with_color("   Setting bad channels...", Fore.GREEN)
                    print_with_color("   ...manual", Fore.GREEN)

                    raw_fif_data.info["bads"] = recording_config["bad_channels"]

                    response = input_with_color(
                        "Would you like to see the raw data? Recommended if you want to confirm"
                        + " ECG, HEOG, VEOG are correct, and to mark further EEG bads (they will be saved directly) "
                        + " (y/n)",
                        Fore.MAGENTA,
                    )
                    if response == "y":
                        print("...Plotting Raw data.")
                        mne.viz.plot_raw(raw_fif_data, scalings="auto", block=True)
                    else:
                        print("...assuming you want to continue without looking at the raw data.")

                    # Write back selected bad channels back to participant's config .yaml file
                    modify_param_config(
                        config_path,
                        "bad_channels",
                        [str(item) for item in sorted(raw_fif_data.info["bads"])],
                    )

                    # Get the head positions
                    chpi_amplitudes = mne.chpi.compute_chpi_amplitudes(raw_fif_data)
                    chpi_locs = mne.chpi.compute_chpi_locs(raw_fif_data.info, chpi_amplitudes)
                    head_pos_data = mne.chpi.compute_head_pos(raw_fif_data.info, chpi_locs, verbose=True)

                    print_with_color("   Removing CHPI ...", Fore.GREEN)

                    # Remove hpi & line
                    raw_fif_data = mne.chpi.filter_chpi(raw_fif_data, include_line=False)

                    print_with_color("   Removing mains component (50Hz and harmonics) from MEG & EEG...", Fore.GREEN)

                    raw_fif_data.compute_psd(tmax=1000000, fmax=500, average="mean").plot()

                    # note that EEG and MEG do not have the same frequencies, so we remove them seperately
                    meg_picks = mne.pick_types(raw_fif_data.info, meg=True)
                    meg_freqs = (50, 100, 120, 150, 200, 240, 250, 360, 400, 450)
                    raw_fif_data = raw_fif_data.notch_filter(freqs=meg_freqs, picks=meg_picks)

                    if not meg_only:

                        eeg_picks = mne.pick_types(raw_fif_data.info, eeg=True)
                        eeg_freqs = (50, 150, 250, 300, 350, 400, 450)
                        raw_fif_data = raw_fif_data.notch_filter(freqs=eeg_freqs, picks=eeg_picks)

                    fig = raw_fif_data.compute_psd(tmax=1000000, fmax=500, average="mean").plot()
                    psd_checks_dir = Path(processed_path, "power_spectral_density_checks")
                    psd_checks_dir.mkdir(exist_ok=True)
                    fig.savefig(Path(psd_checks_dir,f"{participant}_run{run!s}_power_spectral_density_after_notch_filters.png"))

                    if automatic_bad_channel_detection_requested:
                        print_with_color("   ...automatic", Fore.GREEN)
                        raw_fif_data = apply_automatic_bad_channel_detection(raw_fif_data, empty_room_estimate_year)

                    # Apply SSS and movement compensation
                    print_with_color("   Applying SSS and movement compensation...", Fore.GREEN)

                    fine_cal_file = str(Path(Path(__file__).parent.parent,
                            "data",
                            "cbu_specific_files/SSS/sss_cal_"
                            + empty_room_estimate_year
                            + ".dat",))
                    crosstalk_file = str(Path(Path(__file__).parent.parent,
                            "data",
                            "cbu_specific_files/SSS/ct_sparse_"
                            + empty_room_estimate_year
                            + ".fif"))

                    if not supress_excessive_plots_and_prompts:
                        mne.viz.plot_head_positions(
                            head_pos_data,
                            mode="field",
                            destination=raw_fif_data.info["dev_head_t"],
                            info=raw_fif_data.info,
                        )

                    raw_fif_data_sss_movecomp_tr = mne.preprocessing.maxwell_filter(
                        raw_fif_data,
                        cross_talk=crosstalk_file,
                        calibration=fine_cal_file,
                        head_pos=head_pos_data,
                        coord_frame="head",
                        st_correlation=0.980,
                        st_duration=10,
                        destination=(0, 0, 0.04),
                        # note that using extended_proj/eSSS makes no difference
                        verbose=True,
                    )

                    fig = raw_fif_data_sss_movecomp_tr.compute_psd(tmax=1000000, fmax=500, average="mean").plot()
                    fig.savefig(Path(psd_checks_dir, f"{participant}_run{run!s}_power_spectral_density_aftermaxfilter.png"))

                    raw_fif_data_sss_movecomp_tr.save(saved_maxfiltered_path, fmt="short")


def run_second_pass_cleansing_and_eog_removal(
    list_of_participants: list[str],
    data_root_dir: str,
    dataset_directory_name: str,
    n_runs: int,
    n_reps: int,
    tactile: bool,
    remove_ecg: bool,
    remove_veoh_and_heog: bool,
    skip_ica_if_previous_runs_exist: bool,
    supress_excessive_plots_and_prompts: bool,
    meg_only: bool = False,
):
    cleaned_dir = Path(
        data_root_dir,
        dataset_directory_name,
        "interim_preprocessing_files",
        "2_cleaned",
    )
    cleaned_dir.mkdir(exist_ok=True)

    for participant in list_of_participants:
        for run in range(1, n_runs + 1):
            if tactile and n_reps > 1:
                for rep in range(1, n_reps + 1):
                    saved_cleaned_path = Path(
                        cleaned_dir, participant, "_run", str(run), "_rep", str(rep), "_cleaned_raw.fif.gz"
                    )

                    if skip_ica_if_previous_runs_exist and os.path.isfile(saved_cleaned_path):
                        print_with_color(
                            f"Skipping second pass cleaning (ICA) for {participant} [Run {str(run)}]...",
                            Fore.GREEN,
                        )

                    else:
                        # Preprocessing Participant and run info
                        print_with_color(
                            f"Loading participant {participant} [Run {str(run)}]...", Fore.GREEN
                        )

                        # set filename. (Use .fif.gz extension to use gzip to compress)
                        saved_maxfiltered_filename = (
                            data_root_dir
                            + dataset_directory_name
                            + "/interim_preprocessing_files/1_maxfiltered/"
                            + participant
                            + "_run"
                            + str(run)
                            + "_rep"
                            + str(rep)
                            + "_raw_sss.fif"
                        )

                        # Load data
                        print_with_color("   Loading Raw data...", Fore.GREEN)

                        raw_fif_data_sss_movecomp_tr = mne.io.Raw(
                            saved_maxfiltered_filename, preload=True
                        )

                        if not supress_excessive_plots_and_prompts:
                            response = input_with_color(
                                "Would you like to see the SSS, movement compensated, raw data data? (y/n)",
                                Fore.MAGENTA,
                            )
                            if response == "y":
                                print("...Plotting Raw data.")
                                mne.viz.plot_raw(raw_fif_data_sss_movecomp_tr, block=True)
                            else:
                                print(
                                    "[y] not pressed. Assuming you want to continue without looking at the raw data."
                                )

                        # EEG channel interpolation
                        print_with_color("   Interpolating EEG...", Fore.GREEN)

                        print(
                            "Bads channels: " + str(raw_fif_data_sss_movecomp_tr.info["bads"])
                        )

                        # Channels marked as “bad” have been effectively repaired by SSS,
                        # eliminating the need to perform MEG interpolation.

                        raw_fif_data_sss_movecomp_tr = (
                            raw_fif_data_sss_movecomp_tr.interpolate_bads(
                                reset_bads=True, mode="accurate"
                            )
                        )

                        # Use common average reference, not the nose reference.
                        print_with_color("   Use common average EEG reference...", Fore.GREEN)

                        if not meg_only:

                            raw_fif_data_sss_movecomp_tr = (raw_fif_data_sss_movecomp_tr.set_eeg_reference(ref_channels="average"))

                        # remove very slow drift
                        print_with_color("   Removing slow drift...", Fore.GREEN)
                        raw_fif_data_sss_movecomp_tr = raw_fif_data_sss_movecomp_tr.filter(
                            l_freq=0.1, h_freq=None, picks=None
                        )

                        # Remove ECG, VEOH and HEOG

                        if remove_ecg or remove_veoh_and_heog:
                            # remove both frequencies faster than 40Hz and slow drift less than 1hz
                            filt_raw = raw_fif_data_sss_movecomp_tr.copy().filter(
                                l_freq=1.0, h_freq=40
                            )

                            ica = mne.preprocessing.ICA(
                                n_components=30,
                                method="fastica",
                                max_iter="auto",
                                random_state=97,
                            )
                            ica.fit(filt_raw)

                            explained_var_ratio = ica.get_explained_variance_ratio(filt_raw)
                            for channel_type, ratio in explained_var_ratio.items():
                                print(
                                    f"   Fraction of {channel_type} variance explained by all components: "
                                    f"   {ratio}"
                                )

                            ica.exclude = []

                            if supress_excessive_plots_and_prompts:
                                _remove_ecg_eog(filt_raw, ica)

                            else:
                                if remove_ecg:
                                    _remove_ecg(filt_raw, ica)

                                if remove_veoh_and_heog:
                                    _remove_veoh_and_heog(filt_raw, ica)

                            ica.apply(raw_fif_data_sss_movecomp_tr)

                            if not supress_excessive_plots_and_prompts:
                                mne.viz.plot_raw(raw_fif_data_sss_movecomp_tr)

                        raw_fif_data_sss_movecomp_tr.save(
                            Path(
                                cleaned_dir,
                                participant + "_run" + str(run) + "_rep" + str(rep) + "_cleaned_raw.fif.gz",
                            ),
                            overwrite=True,
                        )

            else:
                saved_cleaned_path = Path(
                    cleaned_dir, participant, "_run", str(run), "_cleaned_raw.fif.gz"
                )

                if skip_ica_if_previous_runs_exist and os.path.isfile(saved_cleaned_path):
                    print_with_color(
                        f"Skipping second pass cleaning (ICA) for {participant} [Run {str(run)}]...",
                        Fore.GREEN,
                    )

                else:
                    # Preprocessing Participant and run info
                    print_with_color(
                        f"Loading participant {participant} [Run {str(run)}]...", Fore.GREEN
                    )

                    # set filename. (Use .fif.gz extension to use gzip to compress)
                    saved_maxfiltered_filename = (
                        data_root_dir
                        + dataset_directory_name
                        + "/interim_preprocessing_files/1_maxfiltered/"
                        + participant
                        + "_run"
                        + str(run)
                        + "_raw_sss.fif"
                    )

                    # Load data
                    print_with_color("   Loading Raw data...", Fore.GREEN)

                    raw_fif_data_sss_movecomp_tr = mne.io.Raw(
                        saved_maxfiltered_filename, preload=True
                    )

                    if not supress_excessive_plots_and_prompts:
                        response = input_with_color(
                            "Would you like to see the SSS, movement compensated, raw data data? (y/n)",
                            Fore.MAGENTA,
                        )
                        if response == "y":
                            print("...Plotting Raw data.")
                            mne.viz.plot_raw(raw_fif_data_sss_movecomp_tr, block=True)
                        else:
                            print(
                                "[y] not pressed. Assuming you want to continue without looking at the raw data."
                            )

                    # EEG channel interpolation
                    print_with_color("   Interpolating EEG...", Fore.GREEN)

                    print(
                        "Bads channels: " + str(raw_fif_data_sss_movecomp_tr.info["bads"])
                    )

                    # Channels marked as “bad” have been effectively repaired by SSS,
                    # eliminating the need to perform MEG interpolation.

                    raw_fif_data_sss_movecomp_tr = (
                        raw_fif_data_sss_movecomp_tr.interpolate_bads(
                            reset_bads=True, mode="accurate"
                        )
                    )

                    # Use common average reference, not the nose reference.
                    print_with_color("   Use common average EEG reference...", Fore.GREEN)

                    if not meg_only:

                        raw_fif_data_sss_movecomp_tr = (raw_fif_data_sss_movecomp_tr.set_eeg_reference(ref_channels="average"))

                    # remove very slow drift
                    print_with_color("   Removing slow drift...", Fore.GREEN)
                    raw_fif_data_sss_movecomp_tr = raw_fif_data_sss_movecomp_tr.filter(
                        l_freq=0.1, h_freq=None, picks=None
                    )

                    # Remove ECG, VEOH and HEOG

                    if remove_ecg or remove_veoh_and_heog:
                        # remove both frequencies faster than 40Hz and slow drift less than 1hz
                        filt_raw = raw_fif_data_sss_movecomp_tr.copy().filter(
                            l_freq=1.0, h_freq=40
                        )

                        ica = mne.preprocessing.ICA(
                            n_components=30,
                            method="fastica",
                            max_iter="auto",
                            random_state=97,
                        )
                        ica.fit(filt_raw)

                        explained_var_ratio = ica.get_explained_variance_ratio(filt_raw)
                        for channel_type, ratio in explained_var_ratio.items():
                            print(
                                f"   Fraction of {channel_type} variance explained by all components: "
                                f"   {ratio}"
                            )

                        ica.exclude = []

                        if supress_excessive_plots_and_prompts:
                            _remove_ecg_eog(filt_raw, ica)

                        else:
                            if remove_ecg:
                                _remove_ecg(filt_raw, ica)

                            if remove_veoh_and_heog:
                                _remove_veoh_and_heog(filt_raw, ica)

                        ica.apply(raw_fif_data_sss_movecomp_tr)

                        if not supress_excessive_plots_and_prompts:
                            mne.viz.plot_raw(raw_fif_data_sss_movecomp_tr)

                    raw_fif_data_sss_movecomp_tr.save(
                        Path(
                            cleaned_dir,
                            participant + "_run" + str(run) + "_cleaned_raw.fif.gz",
                        ),
                        overwrite=True,
                    )       


def _remove_veoh_and_heog(filt_raw, ica):
    """
    Note: mutates `ica`.
    """
    print("   ...Starting EOG removal.")
    eog_evoked = mne.preprocessing.create_eog_epochs(filt_raw).average()
    eog_evoked.apply_baseline(baseline=(None, -0.2))
    eog_evoked.plot_joint()
    # find which ICs match the EOG pattern
    eog_indices, eog_scores = ica.find_bads_eog(filt_raw)
    ica.exclude += eog_indices
    # plot ICs applied to raw data, with EOG matches highlighted
    ica.plot_sources(filt_raw, show_scrollbars=True)
    # barplot of ICA component "EOG match" scores
    ica.plot_scores(eog_scores)
    # plot diagnostics
    ica.plot_properties(filt_raw, picks=eog_indices)
    # plot ICs applied to the averaged EOG epochs, with EOG matches highlighted
    ica.plot_sources(eog_evoked)
    # blinks
    ica.plot_overlay(filt_raw, exclude=eog_indices, picks="meg")


def _remove_ecg(filt_raw, ica):
    """
    Note: mutates `ica`.
    """
    print_with_color("   Starting ECG removal...", Fore.GREEN)
    ecg_evoked = mne.preprocessing.create_ecg_epochs(filt_raw).average()
    ecg_evoked.apply_baseline(baseline=(None, -0.2))
    ecg_evoked.plot_joint()
    # find which ICs match the ECG pattern
    ecg_indices, ecg_scores = ica.find_bads_ecg(filt_raw)
    ica.exclude = ecg_indices
    # plot ICs applied to raw data, with ECG matches highlighted
    ica.plot_sources(filt_raw, show_scrollbars=True)
    # barplot of ICA component "ECG match" scores
    ica.plot_scores(ecg_scores)
    # plot diagnostics
    ica.plot_properties(filt_raw, picks=ecg_indices)
    # plot ICs applied to the averaged ECG epochs, with ECG matches highlighted
    ica.plot_sources(ecg_evoked)
    # heartbeats
    ica.plot_overlay(filt_raw, exclude=ica.exclude, picks="mag")


def _remove_ecg_eog(filt_raw, ica):
    """
    Note: mutates `ica`.
    """
    print_with_color("   Starting ECG and EOG removal...", Fore.GREEN)
    ecg_indices, ecg_scores = ica.find_bads_ecg(filt_raw)
    eog_indices, eog_scores = ica.find_bads_eog(filt_raw)
    ica.exclude = ecg_indices
    ica.exclude += eog_indices
    eog_scores.append(ecg_scores)
    ica.plot_sources(filt_raw, show_scrollbars=True)
    ica.plot_scores(eog_scores)


def estimate_noise_cov(
    data_root_dir: str,
    empty_room_estimate_year: str,
    list_of_participants: list[str],
    dataset_directory_name: str,
    n_runs: int,
    cov_method: str,
    duration_emp,
    reg_method,
    tmax: int = 800,
    n_reps: int = 1,
):
    emeg_dir = Path(data_root_dir, dataset_directory_name, "raw_emeg")

    cleaned_dir = Path(
        data_root_dir,
        dataset_directory_name,
        "interim_preprocessing_files",
        "2_cleaned",
    )
    cleaned_dir.mkdir(exist_ok=True)

    sensor_data_dir = Path(
        data_root_dir,
        dataset_directory_name,
        "interim_preprocessing_files",
        "4_hexel_current_reconstruction",
    )
    sensor_data_dir.mkdir(exist_ok=True)

    cov_dir = Path(sensor_data_dir, "noise_covariance_files")
    cov_dir.mkdir(exist_ok=True)

    for p in list_of_participants:
        if cov_method == "grandave":
            cleaned_raws = []
            for run in range(1, n_runs + 1):
                try:
                    raw_fname = Path(
                        cleaned_dir, p + "_run" + str(run) + "_cleaned_raw.fif.gz"
                    )
                    raw = mne.io.Raw(raw_fname, preload=True)
                    raw_cropped = raw.crop(tmin=0, tmax=tmax)
                    cleaned_raws.append(raw_cropped)
                except:
                    for rep in range(1, n_reps + 1):
                        raw_fname = Path(
                            cleaned_dir, p + "_run" + str(run) + "_rep" + str(rep) + "_cleaned_raw.fif.gz"
                        )
                        raw = mne.io.Raw(raw_fname, preload=True)
                        raw_cropped = raw.crop(tmin=0, tmax=tmax)
                        cleaned_raws.append(raw_cropped)                  
            raw_combined = mne.concatenate_raws(raws=cleaned_raws, preload=True)
            raw_epoch = mne.make_fixed_length_epochs(
                raw_combined, duration=tmax, preload=True, reject_by_annotation=False
            )
            cov = mne.compute_covariance(
                raw_epoch, tmin=0, tmax=None, method=reg_method, return_estimators=True
            )
            mne.write_cov(Path(cov_dir, p + "-grandave-cov.fif"), cov)

        elif cov_method == "emptyroom":
            try:
                raw_fname = Path(cleaned_dir, p + "_run1" + "_cleaned_raw.fif.gz")
                raw = mne.io.Raw(raw_fname, preload=True)
            except:
                if '_emeg' in p:
                    raw_fname = Path(cleaned_dir, p.replace('_emeg', '') + "_run1" + "_cleaned_raw.fif.gz")
                    raw = mne.io.Raw(raw_fname, preload=True)
                else:
                    raw_fname = Path(cleaned_dir, p + "_run1" + "_rep1" + "_cleaned_raw.fif.gz")
                    raw = mne.io.Raw(raw_fname, preload=True)
            if '_emeg' in p:     
                emptyroom_fname = (
                data_root_dir
                + dataset_directory_name
                + "/raw_emeg/"
                + p.replace('_emeg', '')  # Remove '_emeg' from participant name
                + "/"
                + p.replace('_emeg', '')  # Remove '_emeg' from participant name
                + "_empty_room_raw.fif"
                )    
            else:    
                emptyroom_fname = (
                    data_root_dir
                    + dataset_directory_name
                    + "/raw_emeg/"
                    + p
                    + "/"
                    + p
                    + "_empty_room_raw.fif"
                )
            emptyroom_raw = mne.io.Raw(emptyroom_fname, preload=True)
            emptyroom_raw = mne.preprocessing.maxwell_filter_prepare_emptyroom(
                emptyroom_raw, raw=raw
            )

            fine_cal_file = str(
                Path(
                    Path(__file__).parent.parent,
                    "data",
                    "cbu_specific_files/SSS/sss_cal_"
                    + empty_room_estimate_year
                    + ".dat",
                )
            )
            crosstalk_file = str(
                Path(
                    Path(__file__).parent.parent,
                    "data",
                    "cbu_specific_files/SSS/ct_sparse_"
                    + empty_room_estimate_year
                    + ".fif",
                )
            )

            raw_fif_data_sss = mne.preprocessing.maxwell_filter(
                emptyroom_raw,
                cross_talk=crosstalk_file,
                calibration=fine_cal_file,
                st_correlation=0.980,
                st_duration=10,
                # note that using extended_proj/eSSS makes no difference
                verbose=True,
            )

            cov = mne.compute_raw_covariance(
                raw_fif_data_sss,
                tmin=0,
                tmax=duration_emp,
                method=reg_method,
                return_estimators=True,
            )
            if duration_emp is None:
                mne.write_cov(Path(cov_dir, p + "-emptyroom-cov.fif"), cov)
            else:
                mne.write_cov(
                    Path(cov_dir, p + "-emptyroom" + str(duration_emp) + "-cov.fif"),
                    cov,
                )

        elif cov_method == "runstart":
            cleaned_raws = []
            for run in range(1, n_runs + 1):
                raw_fname = Path(
                    cleaned_dir, p + "_run" + str(run) + "_cleaned_raw.fif.gz"
                )
                raw = mne.io.Raw(raw_fname, preload=True)
                raw_cropped = raw.crop(tmin=0, tmax=20)
                cleaned_raws.append(raw_cropped)
            raw_combined = mne.concatenate_raws(raws=cleaned_raws, preload=True)
            raw_epoch = mne.make_fixed_length_epochs(
                raw_combined, duration=20, preload=True, reject_by_annotation=False
            )
            cov = mne.compute_covariance(
                raw_epoch, tmin=0, tmax=None, method=reg_method, return_estimators=True
            )
            mne.write_cov(
                data_root_dir
                + dataset_directory_name
                + "/interim_preprocessing_files/3_evoked_sensor_data/covariance_grand_average/"
                + p
                + "-runstart-cov.fif",
                cov,
            )

        elif cov_method == "fusion":
            # First calculate the covariance for EEG using grandave
            cleaned_raws = []
            for run in range(1, n_runs + 1):
                if '_emeg' in p:
                    raw_fname = Path(
                        cleaned_dir, p.replace('_emeg', '') + "_run" + str(run) + '_rep1' + "_cleaned_raw.fif.gz"
                    )
                else:
                    raw_fname = Path(
                        cleaned_dir, p + "_run" + str(run) + "_cleaned_raw.fif.gz"
                    )
                raw = mne.io.Raw(raw_fname, preload=True)
                raw_cropped = raw.crop(tmin=0, tmax=tmax)
                cleaned_raws.append(raw_cropped)
            raw_combined = mne.concatenate_raws(raws=cleaned_raws, preload=True)
            raw_epoch = mne.make_fixed_length_epochs(
                raw_combined, duration=tmax, preload=True, reject_by_annotation=False
            )
            cov_eeg = mne.compute_covariance(
                raw_epoch, tmin=0, tmax=None, method=reg_method, return_estimators=True
            )
            del cleaned_raws, raw_combined, raw_epoch

            # Now calcualte the covariance for MEG using emptyroom
            if '_emeg' in p:
                emptyroom_fname = Path(emeg_dir, p.replace('_emeg', ''), p.replace('_emeg', '') + "_empty_room_raw.fif")
            else:
                emptyroom_fname = Path(emeg_dir, p, p + "_empty_room_raw.fif")
            emptyroom_raw = mne.io.Raw(emptyroom_fname, preload=True)
            emptyroom_raw = mne.preprocessing.maxwell_filter_prepare_emptyroom(
                emptyroom_raw, raw=raw
            )

            fine_cal_file = str(
                Path(
                    Path(__file__).parent.parent,
                    "data",
                    "cbu_specific_files/SSS/sss_cal_"
                    + empty_room_estimate_year
                    + ".dat",
                )
            )
            crosstalk_file = str(
                Path(
                    Path(__file__).parent.parent,
                    "data",
                    "cbu_specific_files/SSS/ct_sparse_"
                    + empty_room_estimate_year
                    + ".fif",
                )
            )

            raw_fif_data_sss = mne.preprocessing.maxwell_filter(
                emptyroom_raw,
                cross_talk=crosstalk_file,
                calibration=fine_cal_file,
                st_correlation=0.980,
                st_duration=10,
                # note that using extended_proj/eSSS makes no difference
                verbose=True,
            )

            cov_meg = mne.compute_raw_covariance(
                raw_fif_data_sss,
                tmin=0,
                tmax=1,
                method=reg_method,
                return_estimators=True,
            )
            del raw, emptyroom_raw, raw_fif_data_sss

            # Now combine the two covariance matrices
            cov_data = cov_eeg.data
            meg_indices_ave = [
                index
                for index, channel in enumerate(cov_eeg.ch_names)
                if "EEG" not in channel
            ]
            meg_indices_emp = [
                index
                for index, channel in enumerate(cov_meg.ch_names)
                if "EEG" not in channel
            ]
            cov_data[np.ix_(meg_indices_ave, meg_indices_ave)] = cov_meg.data[
                np.ix_(meg_indices_emp, meg_indices_emp)
            ]
            cov = mne.Covariance(
                cov_data,
                names=cov_eeg.ch_names,
                bads=cov_eeg["bads"],
                projs=cov_eeg["projs"],
                nfree=cov_eeg.nfree,
            )

            mne.write_cov(Path(cov_dir, p + "-fusion-cov.fif"), cov)


def create_trialwise_data(
    data_root_dir: PathType,
    dataset_directory_name: str,
    list_of_participants: list[str],
    repetitions_per_runs: int,
    stimulus_length: int,  # seconds
    number_of_runs: int,
    latency_range: tuple[float, float],  # seconds
    data_sample_rate: float,  # Hz
    reference_drift: Optional[float] = None,
    reference_delay: Optional[float] = None,
    check_drift_with_audio_stim: Optional[str] = None,
    meg_only: bool = False,
    tactile: bool = False,
):
    """Create trials objects from the raw data files (still in sensor space)"""

    cleaned_dir = Path(
        data_root_dir,
        dataset_directory_name,
        "interim_preprocessing_files",
        "2_cleaned",
    )

    trialwise_sensorspace_dir = Path(
        data_root_dir,
        dataset_directory_name,
        "interim_preprocessing_files",
        "3_trialwise_sensorspace",
    )
    trialwise_sensorspace_dir.mkdir(exist_ok=True)

    if check_drift_with_audio_stim is None:
        evoked_path = Path(trialwise_sensorspace_dir, "evoked_data")
    else:
        evoked_path = Path(trialwise_sensorspace_dir, "evoked_data_with_delay_correction")
    evoked_path.mkdir(exist_ok=True)

    logs_path = Path(trialwise_sensorspace_dir, "logs")
    logs_path.mkdir(exist_ok=True)

    print(f"{Fore.GREEN}{Style.BRIGHT}Starting trials and {Style.RESET_ALL}")

    for p in list_of_participants:

        if tactile:

            print("Processing tactile data...")

            if p == 'participant_11b_emeg':

                p = 'participant_11b'

            for run in range(1, number_of_runs + 1):
                    
                if repetitions_per_runs == 1:
                    
                    raw_path = Path(cleaned_dir, f"{p}_run{run}_cleaned_raw.fif.gz")
                    if Path(evoked_path, f"{p}_run{run}.fif").exists() and meg_only:
                        print(f"Skipping {raw_path} as it already exists.")
                        continue
                    print(f"Loading {raw_path}...")
                    raw = mne.io.Raw(raw_path, preload=True)
                    raw_events = mne.find_events(
                        raw, stim_channel=CHANNEL_TRIGGER, shortest_event=1
                    )
                    while raw_events[1][0] - raw_events[0][0] > 1002:
                        raw_events = np.delete(raw_events, 0, axis=0)
                    assert len(raw_events) == stimulus_length + 3, f"Expected {stimulus_length + 3} events, but found {len(raw_events)}"
                    # if run == 0:
                    #     repetition_events = raw_events[1].reshape(1, 3)
                    # else:
                    #     repetition_events = raw_events[0].reshape(1, 3)
                    repetition_events = raw_events[1].reshape(1, 3)
                    # Denote picks
                    include = []  # ['MISC006']  # MISC05, trigger channels etc, if needed
                    if not meg_only:
                        picks: NDArray = mne.pick_types(
                            raw.info, meg=True, eeg=True, stim=False, exclude="bads", include=include
                        )
                    else:
                        picks: NDArray = mne.pick_types(
                            raw.info, meg=True, eeg=False, stim=False, exclude="bads", include=include
                        )
                    _logger.info(
                        f"Picked {picks.shape} channels out of {len(raw.info['ch_names'])}"
                    )

                    print(
                        f"{Fore.GREEN}{Style.BRIGHT}... extract and save evoked data{Style.RESET_ALL}"
                    )

                    # Extract trial instances ('epochs')
                    _tmin = latency_range[0]
                    _tmax = (
                        stimulus_length
                        # extra padding at the end to accommodate range of latencies
                        + latency_range[1]
                        # Extra space to account for audio latency drift
                        + 2
                    )

                    epochs = mne.Epochs(
                        raw,
                        repetition_events,
                        None,
                        _tmin,
                        _tmax,
                        picks=picks,
                        baseline=(None, None),
                        preload=True,
                    )
                    _logger.info(f"Created epochs with {len(epochs.ch_names)} channels")

                    # Log which channels are worst
                    dropfig = epochs.plot_drop_log(subject=p)
                    dropfig.savefig(Path(logs_path, f"drop-log_{p}.jpg"))

                    evoked = epochs[0].average()
                    _logger.info(
                        f"Individual evokeds created with {len(evoked.ch_names)} channels (i.e. {evoked.data.shape=})"
                    )
                    if meg_only:
                        evoked.save(Path(evoked_path, f"{p}_run{run}.fif"), overwrite=True)
                    else:
                        evoked.save(Path(evoked_path, f"{p}_emeg_run{run}.fif"), overwrite=True)

                else:

                    for rep in range(1, repetitions_per_runs + 1):

                        raw_path = Path(cleaned_dir, f"{p}_run{run}_rep{rep}_cleaned_raw.fif.gz")
                        if Path(evoked_path, f"{p}_run{run}.fif").exists() and meg_only:
                            print(f"Skipping {raw_path} as it already exists.")
                            continue
                        print(f"Loading {raw_path}...")
                        raw = mne.io.Raw(raw_path, preload=True)
                        raw_events = mne.find_events(
                            raw, stim_channel='STI010', shortest_event=1
                        )
                        while raw_events[1][0] - raw_events[0][0] > 1002:
                            raw_events = np.delete(raw_events, 0, axis=0)
                        assert len(raw_events) == stimulus_length + 3, f"Expected {stimulus_length + 3} events, but found {len(raw_events)}"
                        # if run == 0:
                        #     repetition_events = raw_events[1].reshape(1, 3)
                        # else:
                        #     repetition_events = raw_events[0].reshape(1, 3)
                        repetition_events = raw_events[1].reshape(1, 3)
                        # Denote picks
                        include = []  # ['MISC006']  # MISC05, trigger channels etc, if needed
                        if not meg_only:
                            picks: NDArray = mne.pick_types(
                                raw.info, meg=True, eeg=True, stim=False, exclude="bads", include=include
                            )
                        else:
                            picks: NDArray = mne.pick_types(
                                raw.info, meg=True, eeg=False, stim=False, exclude="bads", include=include
                            )
                        _logger.info(
                            f"Picked {picks.shape} channels out of {len(raw.info['ch_names'])}"
                        )

                        print(
                            f"{Fore.GREEN}{Style.BRIGHT}... extract and save evoked data{Style.RESET_ALL}"
                        )

                        # Extract trial instances ('epochs')
                        _tmin = latency_range[0]
                        _tmax = (
                            stimulus_length
                            # extra padding at the end to accommodate range of latencies
                            + latency_range[1]
                            # Extra space to account for audio latency drift
                            + 2
                        )

                        epochs = mne.Epochs(
                            raw,
                            repetition_events,
                            None,
                            _tmin,
                            _tmax,
                            picks=picks,
                            baseline=(None, None),
                            preload=True,
                        )
                        _logger.info(f"Created epochs with {len(epochs.ch_names)} channels")

                        # Log which channels are worst
                        dropfig = epochs.plot_drop_log(subject=p)
                        dropfig.savefig(Path(logs_path, f"drop-log_{p}.jpg"))

                        evoked = epochs[0].average()
                        _logger.info(
                            f"Individual evokeds created with {len(evoked.ch_names)} channels (i.e. {evoked.data.shape=})"
                        )
                        if meg_only:
                            evoked.save(Path(evoked_path, f"{p}_run{run}_rep{rep}.fif"), overwrite=True)
                        else:
                            evoked.save(Path(evoked_path, f"{p}_emeg_run{run}_rep{rep}.fif"), overwrite=True)

        else:

            print(f"{Fore.GREEN}{Style.BRIGHT}...Concatenating trials{Style.RESET_ALL}")

            cleaned_raws = []

            for run in range(1, number_of_runs + 1):
                raw_path = Path(cleaned_dir, f"{p}_run{run}_cleaned_raw.fif.gz")
                print(f"Loading {raw_path}...")
                if os.path.isfile(raw_path):
                    raw = mne.io.Raw(raw_path, preload=True)
                    mne.viz.plot_raw(raw, scalings="auto", block=True)
                    raw_events = mne.find_events(
                        raw, stim_channel=CHANNEL_TRIGGER, shortest_event=1
                    )
                    import ipdb;ipdb.set_trace()
                    cleaned_raws.append(raw)

            raw: mne.io.Raw = mne.io.concatenate_raws(raws=cleaned_raws, preload=True)

            raw_events = mne.find_events(
                raw, stim_channel=CHANNEL_TRIGGER, shortest_event=1
            )
            repetition_events = mne.pick_events(raw_events, include=TRIGGER_REP_ONSET)
            # name repetitions
            for i in range(len(repetition_events)):
                repetition_events[i][2] = str(i)

            # Validate repetition events
            assert (
                len(repetition_events) == number_of_runs * repetitions_per_runs
            ), f"{len(repetition_events)=} but {number_of_runs * repetitions_per_runs=}"

            # Denote picks
            include = []  # ['MISC006']  # MISC05, trigger channels etc, if needed
            if not meg_only:
                picks: NDArray = mne.pick_types(
                    raw.info, meg=True, eeg=True, stim=False, exclude="bads", include=include
                )
            else:
                picks: NDArray = mne.pick_types(
                    raw.info, meg=True, eeg=False, stim=False, exclude="bads", include=include
                )
            _logger.info(
                f"Picked {picks.shape} channels out of {len(raw.info['ch_names'])}"
            )

        print(f"{Fore.GREEN}{Style.BRIGHT}... extract and save evoked data{Style.RESET_ALL}")

        # Extract trial instances ('epochs')
        tmin = latency_range[0]
        tmax = (
            stimulus_length
            # extra padding at the end to accommodate range of latencies
            + latency_range[1]
            # Extra space to account for audio latency drift
            + 2
        )
        epochs = mne.Epochs(raw, repetition_events, event_id=None,
                            tmin=tmin, tmax=tmax, baseline=(None, None), preload=True,
                            picks=picks)
        _logger.info(f"Created epochs with {len(epochs.ch_names)} channels")

        # Log which channels are worst
        dropfig = epochs.plot_drop_log(subject=p)
        dropfig.savefig(logs_path / f"drop-log_{p}.jpg")

        # check_audio_drift_and_delay
        if check_drift_with_audio_stim is not None:
            check_drift_with_audio_stim = Path(data_root_dir, dataset_directory_name, check_drift_with_audio_stim)
            _logger.info(f"Checking drift versus stimulus {check_drift_with_audio_stim!s}")

            assert reference_drift is not None, "reference drift required"
            assert reference_delay is not None, "reference delay required"

            picks_audio_misc = np.array(mne.pick_types(raw.info, include=[CHANNEL_AUDIO_MISC_RECORDING]))
            epochs_misc = mne.Epochs(raw, repetition_events, event_id=None, baseline=(None, None), preload=True,
                                     tmin=0, tmax=stimulus_length, picks=picks_audio_misc)

            _logger.info(f"Loading stimulus file from {check_drift_with_audio_stim.name}")
            if check_drift_with_audio_stim.suffix == ".wav":
                stimulus, stim_sr = load_wav_as_floats(check_drift_with_audio_stim, mix_to_mono=True)
            else:
                raise NotImplementedError()

            difference_vals = []
            for i in range(len(repetition_events)):
    
                audio_chan_recording: NDArray = epochs_misc[str(i)].get_data().squeeze()
    
                drift_diff, delay_diff = fit_drift_delay(
                    stim_actual=stimulus,
                    stim_misc_recording=audio_chan_recording,
                    stim_sr=stim_sr,
                    misc_sr=data_sample_rate,
                    reference_drift=reference_drift,
                    reference_delay=reference_delay,
                )
    
                difference_vals.append((p, i, drift_diff, delay_diff))
    
                _logger.info(f"Detected drift for participant {p} repetition {i}/{len(repetition_events)} was {drift_diff} "
                             f"{describe_higher_lower_than(drift_diff)} the reference value of {reference_drift}")
                _logger.info(f"Detected delay for participant {p} repetition {i}/{len(repetition_events)} was {delay_diff} "
                             f"{describe_higher_lower_than(delay_diff)} the reference value of {reference_delay}")
    
            # Save drift and delay vals to csv
            diffs_df = DataFrame.from_records(
                difference_vals, columns=["Participant", "Repetition", "Drift difference", "Delay difference"]
            )
            diffs_path = logs_path / f"drift_delay_diffs_{p}.csv"
            diffs_df.to_csv(diffs_path, index=False)

            # Check any drifts are wrong.
            # If they are, this is treated as a serious problem. Either all the diffs are nonzero and identical, in
            # which case the config is wrong (for this participant); or they are not all the same and we don't yet have
            # a way to apply individualised stretches to the emeg data before averaging.
            if (diffs_df["Drift difference"].abs() > 5e-3 * stimulus_length).any(): # I'm changing this to be consistent with the latency interval
                raise RuntimeError(f"The differences on some drifts for participant {p} were too large. "
                                   f"Does the drift value in the config need changing? "
                                   f"Check the output in {diffs_path.name} to ensure constant drifts repetitions.")

            # Check if individualised delays are approximately symmetric about zero.
            # If they are, this is treated as a serious problem. A systematic bias in delays could mean the config may
            # be set wrong.
            if abs(diffs_df["Delay difference"].mean()) > 5e-3:  # I'm changing this to be consistent with the latency interval
                raise RuntimeError(f"There seems to be a systematic error in the delays for participant {p}. "
                                   f"Does the delay value in the config need changing? "
                                   f"Check the output in {diffs_path.name}.")

            # Apply delay_diffs to individual repetitions before saving and averaging, so that the config delay can now
            # be used without error. We'll do this by editing the repetition events and recomputing the epochs
            _logger.info("Applying individualised delays to EMEG data")
            repetition_events = _apply_delays(repetition_events, data_sr=data_sample_rate, delays=diffs_df["Delay difference"].tolist())
            epochs = mne.Epochs(raw, repetition_events, event_id=None,
                                tmin=tmin, tmax=tmax, baseline=(None, None), preload=True,
                                picks=picks)

        # Save individual repetitions
        for i in range(len(repetition_events)):
            evoked = epochs[str(i)].average()
            _logger.info(f"Individual evokeds created with {len(evoked.ch_names)} channels (i.e. {evoked.data.shape=})")
            evoked.save(Path(evoked_path, f"{p}_rep{i}.fif"), overwrite=True)

        # Average over repetitions
        evoked = epochs.average()
        _logger.info(f"Average evokeds created with {len(evoked.ch_names)} channels (i.e. {evoked.data.shape=})")

            evoked.save(Path(evoked_path, f"{p}-ave.fif"), overwrite=True)


def _apply_delays(events: NDArray, data_sr: float, delays: list[float]) -> NDArray:
    sample_shifts = np.round(np.array(delays) * data_sr).astype(int)  # seconds * samples-per-second
    events[:, 0] += sample_shifts
    return events


def apply_automatic_bad_channel_detection(
    raw_fif_data: mne.io.Raw, machine_used: str, plot: bool = True
):
    """Apply Automatic Bad Channel Detection"""
    raw_check = raw_fif_data.copy()

    fine_cal_file = Path(
        Path(__file__).parent,
        "data",
        "cbu_specific_files",
        "sss_cal" + machine_used + ".dat",
    )
    crosstalk_file = Path(
        Path(__file__).parent,
        "data",
        "cbu_specific_files",
        "ct_sparse" + machine_used + ".fif",
    )

    auto_noisy_chs, auto_flat_chs, auto_scores = (
        mne.preprocessing.find_bad_channels_maxwell(
            raw_check,
            cross_talk=crosstalk_file,
            calibration=fine_cal_file,
            return_scores=True,
            verbose=True,
        )
    )
    print(auto_noisy_chs)
    print(auto_flat_chs)

    bads = raw_fif_data.info["bads"] + auto_noisy_chs + auto_flat_chs
    raw_fif_data.info["bads"] = bads

    if plot:
        _plot_bad_chans(auto_scores)

    return raw_fif_data


def _plot_bad_chans(auto_scores):
    # Only select the data for gradiometer channels.
    ch_type = "grad"
    ch_subset = auto_scores["ch_types"] == ch_type
    ch_names = auto_scores["ch_names"][ch_subset]
    scores = auto_scores["scores_noisy"][ch_subset]
    limits = auto_scores["limits_noisy"][ch_subset]
    bins = auto_scores["bins"]  # The windows that were evaluated.

    # We will label each segment by its start and stop time, with up to 3
    # digits before and 3 digits after the decimal place (1 ms precision).
    bin_labels = [f"{start:3.3f} – {stop:3.3f}" for start, stop in bins]

    # We store the data in a Pandas DataFrame. The seaborn heatmap function
    # we will call below will then be able to automatically assign the correct
    # labels to all axes.
    data_to_plot = DataFrame(
        data=scores,
        columns=Index(bin_labels, name="Time (s)"),
        index=Index(ch_names, name="Channel"),
    )

    # First, plot the "raw" scores.
    fig, ax = plt.subplots(1, 2, figsize=(12, 8))
    fig.suptitle(
        f"Automated noisy channel detection: {ch_type}", fontsize=16, fontweight="bold"
    )
    sns.heatmap(data=data_to_plot, cmap="Reds", cbar_kws=dict(label="Score"), ax=ax[0])
    [
        ax[0].axvline(x, ls="dashed", lw=0.25, dashes=(25, 15), color="gray")
        for x in range(1, len(bins))
    ]
    ax[0].set_title("All Scores", fontweight="bold")

    # Now, adjust the color range to highlight segments that exceeded the limit.
    sns.heatmap(
        data=data_to_plot,
        vmin=np.nanmin(limits),  # bads in input data have NaN limits
        cmap="Reds",
        cbar_kws=dict(label="Score"),
        ax=ax[1],
    )
    [
        ax[1].axvline(x, ls="dashed", lw=0.25, dashes=(25, 15), color="gray")
        for x in range(1, len(bins))
    ]
    ax[1].set_title("Scores > Limit", fontweight="bold")

    # The figure title should not overlap with the subplots.
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])

    # Replace the word “noisy” with “flat”, and replace
    # vmin=nanmin(limits) with vmax=nanmax(limits) to print flat channels
