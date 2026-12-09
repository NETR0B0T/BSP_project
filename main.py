
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import welch, butter, sosfiltfilt, find_peaks

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "raw"

SUBJECT_FILES = {
    "S01": "Elso_kor_David.zip",
    "S02": "Masodik_kor_Tamia.zip"
}

# Manual annotations from visual signal inspection
artifacts = pd.read_csv(BASE_DIR / "artifact_annotations.csv")
sounds = pd.read_csv(BASE_DIR / "sound_metadata.csv")

def load_measurements():

    measurements = {}

    for subject, filename in SUBJECT_FILES.items():

        measurements[subject] = {}
        sound_id = 0

        with ZipFile(DATA_DIR / filename) as archive:

            for name in sorted(archive.namelist()):

                if not name.lower().endswith(".csv"):
                    continue

                with archive.open(name) as file:
                    df = pd.read_csv(
                        file,
                        sep=";",
                        decimal=","
                    )

                time = df["Temps_s"].to_numpy()
                duration = time[-1] - time[0]

                if duration < 60:
                    print(f"Skipped: {name} ({duration:.2f} s)")
                    continue

                sound_id += 1

                fs = 1 / np.median(np.diff(time))

                measurements[subject][sound_id] = df

                print(
                    f"{subject} | Sound {sound_id:02d} | "
                    f"{duration:.2f} s | "
                    f"{fs:.0f} Hz | "
                    f"{len(df)} samples"
                )
    for subject, recordings in measurements.items():
        if len(recordings) != 10:
            raise ValueError(f"{subject}: Expected 10 recordings")
    return measurements


def plot_ecg(measurements, subject, sound_id):

    df = measurements[subject][sound_id]

    time = df["Temps_s"].to_numpy()
    raw_ecg = df["ECG_Brut_mV"].to_numpy()
    filtered_ecg = df["ECG_Filtre_mV"].to_numpy()

    fig, axes = plt.subplots(2, 2, figsize=(15, 8))

    # Raw ECG - full recording
    axes[0, 0].plot(time, raw_ecg, linewidth=0.8)
    axes[0, 0].set_title("Raw ECG - full recording")
    axes[0, 0].set_xlim(0, 60)

    # Filtered ECG - full recording
    axes[1, 0].plot(time, filtered_ecg, linewidth=0.8)
    axes[1, 0].set_title("Filtered ECG - full recording")
    axes[1, 0].set_xlim(0, 60)

    # Raw ECG - 5-second segment
    axes[0, 1].plot(time, raw_ecg, linewidth=0.8)
    axes[0, 1].set_title("Raw ECG - zoom")
    axes[0, 1].set_xlim(15, 20)

    # Filtered ECG - 5-second segment
    axes[1, 1].plot(time, filtered_ecg, linewidth=0.8)
    axes[1, 1].set_title("Filtered ECG - zoom")
    axes[1, 1].set_xlim(15, 20)

    duration = sounds.loc[
        sounds["sound_id"] == sound_id, "duration_s"
    ].iloc[0]

    sound_end = 10 + duration

    # Measurement phases
    for ax in axes[:, 0]:
        ax.axvspan(0, 10, color="blue", alpha=0.08)
        ax.axvspan(10, sound_end, color="orange", alpha=0.08)
        ax.axvspan(sound_end, 60, color="green", alpha=0.08)

    for ax in axes.flat:
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("ECG [mV]")
        ax.grid(True, alpha=0.3)

    fig.suptitle(f"{subject} - Sound {sound_id:02d}")

    plt.tight_layout()


def plot_spectrum(measurements, subject, sound_id):

    df = measurements[subject][sound_id]

    time = df["Temps_s"].to_numpy()
    raw_ecg = df["ECG_Brut_mV"].to_numpy()
    filtered_ecg = df["ECG_Filtre_mV"].to_numpy()

    fs = 1 / np.median(np.diff(time))

    # Exclude initial transient
    mask = (time >= 5) & (time < 60)

    # Power spectral density
    f_raw, psd_raw = welch(
        raw_ecg[mask],
        fs=fs,
        nperseg=4000
    )

    f_filtered, psd_filtered = welch(
        filtered_ecg[mask],
        fs=fs,
        nperseg=4000
    )

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.semilogy(f_raw, psd_raw, label="Raw ECG")
    ax.semilogy(f_filtered, psd_filtered,
                label="Filtered ECG")

    ax.axvline(50, color="red",
               linestyle="--", label="50 Hz")

    ax.set_xlim(0, 250)
    ax.set_xlabel("Frequency [Hz]")
    ax.set_ylabel("Power spectral density [mV²/Hz]")
    ax.set_title(f"{subject} - Sound {sound_id:02d}")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()


def filter_ecg(ecg, fs):

    # Butterworth bandpass filter
    sos = butter(4, [5, 30], btype="bandpass",
                 fs=fs, output="sos")

    filtered_ecg = sosfiltfilt(sos, ecg)

    return filtered_ecg


def plot_filter_comparison(measurements, subject, sound_id):

    df = measurements[subject][sound_id]

    time = df["Temps_s"].to_numpy()
    ecg = df["ECG_Filtre_mV"].to_numpy()

    fs = 1 / np.median(np.diff(time))

    filtered_ecg = filter_ecg(ecg, fs)

    # Select a 5-second segment
    mask = (time >= 15) & (time < 20)

    plt.figure(figsize=(12, 6))

    plt.plot(time[mask], ecg[mask],
             label="Original filtered ECG", alpha=0.6)

    plt.plot(time[mask], filtered_ecg[mask],
             label="Butterworth filtered ECG")

    plt.xlabel("Time [s]")
    plt.ylabel("ECG [mV]")
    plt.title(f"{subject} - Sound {sound_id:02d}")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()



def detect_r_peaks(ecg, fs):

    # Calculate a signal-dependent threshold
    threshold = np.percentile(np.abs(ecg), 95)

    peaks, _ = find_peaks(
        ecg,
        distance=round(0.45 * fs),
        height=0,
        prominence=threshold
    )

    return peaks



def plot_r_peaks(measurements, subject, sound_id, start=0, end=60):

    df = measurements[subject][sound_id]

    time = df["Temps_s"].to_numpy()
    ecg = df["ECG_Filtre_mV"].to_numpy()

    fs = 1 / np.median(np.diff(time))

    filtered_ecg = filter_ecg(ecg, fs)
    peaks = detect_r_peaks(filtered_ecg, fs)

    # Exclude the initial transient
    peaks = peaks[(time[peaks] >= 3) & (time[peaks] < 60)]

    plt.figure(figsize=(12, 6))

    plt.plot(time, filtered_ecg, label="Filtered ECG")

    plt.plot(time[peaks], filtered_ecg[peaks],
             "ro", label="R-peaks")

    plt.xlim(start, end)
    plt.xlabel("Time [s]")
    plt.ylabel("ECG [mV]")
    plt.title(f"{subject} - Sound {sound_id:02d} - R-peaks")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    print(f"Detected R-peaks: {len(peaks)}")


def check_rr_intervals(measurements):

    print("\nRR interval summary:")

    for subject, recordings in measurements.items():
        for sound_id, df in recordings.items():

            time = df["Temps_s"].to_numpy()
            ecg = df["ECG_Filtre_mV"].to_numpy()

            fs = 1 / np.median(np.diff(time))

            filtered_ecg = filter_ecg(ecg, fs)
            peaks = detect_r_peaks(filtered_ecg, fs)

            peaks = peaks[(time[peaks] >= 3) & (time[peaks] < 60)]

            # RR intervals in milliseconds
            rr = np.diff(time[peaks]) * 1000

            if len(rr) == 0:
                print(f"{subject} | Sound {sound_id:02d} | No RR intervals")
                continue

            mean_hr = 60000 / np.mean(rr)

            # Compare RR intervals with the local median
            local_median = pd.Series(rr).rolling(
                7, center=True, min_periods=3
            ).median().to_numpy()

            suspicious = (rr < 400) | (rr > 1500)
            suspicious |= np.abs(rr - local_median) > 0.25 * local_median

            print(
                f"{subject} | Sound {sound_id:02d} | "
                f"Peaks: {len(peaks)} | "
                f"HR: {mean_hr:.1f} bpm | "
                f"Min RR: {np.min(rr):.0f} ms | "
                f"Max RR: {np.max(rr):.0f} ms | "
                f"Suspicious RR: {np.sum(suspicious)}"
            )
            for i in np.where(suspicious)[0]:
                print(
                    f"  Check: {time[peaks[i]]:.3f} - "
                    f"{time[peaks[i + 1]]:.3f} s | "
                    f"RR: {rr[i]:.0f} ms"
                )


def plot_quality_review(measurements, subject, sound_id):

    df = measurements[subject][sound_id]

    time = df["Temps_s"].to_numpy()
    ecg = df["ECG_Filtre_mV"].to_numpy()

    fs = 1 / np.median(np.diff(time))

    filtered_ecg = filter_ecg(ecg, fs)
    peaks = detect_r_peaks(filtered_ecg, fs)

    peaks = peaks[(time[peaks] >= 3) & (time[peaks] < 60)]

    fig, axes = plt.subplots(3, 2, figsize=(15, 9))

    for i, ax in enumerate(axes.flat):

        start = i * 10
        end = start + 10

        ax.plot(time, filtered_ecg)
        ax.plot(time[peaks], filtered_ecg[peaks], "ro")

        ax.set_xlim(start, end)
        ax.set_title(f"{start}-{end} s")
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("ECG amplitude")
        ax.grid(True, alpha=0.3)

    fig.suptitle(f"{subject} - Sound {sound_id:02d}")
    plt.tight_layout()
    output_dir = BASE_DIR / "quality_review"
    output_dir.mkdir(exist_ok=True)

    fig.savefig(
        output_dir / f"{subject}_Sound_{sound_id:02d}.png",
        dpi=150
    )

    plt.close(fig)




def get_rr_intervals(measurements, subject, sound_id,
                     exclude_artifacts=True):

    df = measurements[subject][sound_id]

    time = df["Temps_s"].to_numpy()
    ecg = df["ECG_Filtre_mV"].to_numpy()

    fs = 1 / np.median(np.diff(time))

    filtered_ecg = filter_ecg(ecg, fs)
    peaks = detect_r_peaks(filtered_ecg, fs)

    peaks = peaks[(time[peaks] >= 3) & (time[peaks] < 60)]

    rr_start = time[peaks[:-1]]
    rr_end = time[peaks[1:]]

    rr = (rr_end - rr_start) * 1000

    valid = np.ones(len(rr), dtype=bool)

    if exclude_artifacts:

        segments = artifacts[
            (artifacts["subject"] == subject) &
            (artifacts["sound_id"] == sound_id)
        ]

        for segment in segments.itertuples(index=False):
            valid &= ~(
                (rr_start < segment.end_s) &
                (rr_end > segment.start_s)
            )

    return rr_start, rr_end, rr, valid


def calculate_phase_results(measurements, exclude_artifacts=True,
                            equal_windows=False):

    results = []

    for subject, recordings in measurements.items():
        for sound_id in recordings:

            rr_start, rr_end, rr, valid = get_rr_intervals(
                measurements, subject, sound_id, exclude_artifacts
            )

            duration = sounds.loc[
                sounds["sound_id"] == sound_id, "duration_s"
            ].iloc[0]

            sound_end = 10 + duration

            phases = {
                "Baseline": (3, 10),
                "Stimulation": (10, sound_end),
                "Recovery": (sound_end, 60)
            }

            # Optional comparison using equal time windows
            if equal_windows:
                phases = {
                    "Baseline": (3, 10),
                    "Stimulation": (10, 17),
                    "Recovery": (sound_end, sound_end + 7)
                }

            for phase, (start, end) in phases.items():

                # Select RR intervals within the current phase
                mask = (
                    (rr_start >= start) &
                    (rr_end <= end) &
                    valid
                )

                phase_rr = rr[mask]

                coverage = 100 * np.sum(phase_rr) / (
                    (end - start) * 1000
                )

                if len(phase_rr) >= 5:
                    mean_rr = np.mean(phase_rr)
                    mean_hr = 60000 / mean_rr
                    sdnn = np.std(phase_rr, ddof=1)
                else:
                    mean_rr = np.nan
                    mean_hr = np.nan
                    sdnn = np.nan

                # Use only consecutive valid RR intervals
                rr_diff = np.diff(rr)
                valid_pairs = mask[:-1] & mask[1:]
                phase_diff = rr_diff[valid_pairs]

                if len(phase_diff) >= 4:
                    rmssd = np.sqrt(np.mean(phase_diff ** 2))
                else:
                    rmssd = np.nan

                results.append({
                    "Subject": subject,
                    "Sound": sound_id,
                    "Phase": phase,
                    "RR_count": len(phase_rr),
                    "Coverage_pct": coverage,
                    "Mean_RR_ms": mean_rr,
                    "Mean_HR_bpm": mean_hr,
                    "SDNN_ms": sdnn,
                    "RMSSD_ms": rmssd,
                    "RR_pairs": len(phase_diff)
                })

    return pd.DataFrame(results)


def calculate_changes(results):

    # Reshape phase results
    hr = results.pivot(
        index=["Subject", "Sound"],
        columns="Phase",
        values="Mean_HR_bpm"
    )

    rmssd = results.pivot(
        index=["Subject", "Sound"],
        columns="Phase",
        values="RMSSD_ms"
    )

    # Calculate changes relative to baseline
    changes = pd.DataFrame({
        "Delta_HR_stim": hr["Stimulation"] - hr["Baseline"],
        "Delta_HR_rec": hr["Recovery"] - hr["Baseline"],
        "Delta_RMSSD_stim": rmssd["Stimulation"] - rmssd["Baseline"],
        "Delta_RMSSD_rec": rmssd["Recovery"] - rmssd["Baseline"]
    })

    return changes.reset_index()


def plot_sound_results(data, columns, ylabel, output_path,
                       show_zero=False):

    fig, axes = plt.subplots(
        2, 1, figsize=(11, 7), sharex=True, sharey=True
    )

    width = 0.8 / len(columns)

    labels = {
        "Delta_HR_stim": "Stimulation",
        "Delta_HR_rec": "Recovery",
        "Delta_RMSSD_stim": "Stimulation",
        "Delta_RMSSD_rec": "Recovery"
    }

    for ax, (subject, group) in zip(axes, data.groupby("Subject")):

        x = group["Sound"].to_numpy()

        for i, column in enumerate(columns):
            offset = (i - (len(columns) - 1) / 2) * width

            ax.bar(x + offset, group[column], width,
                   label=labels.get(column, column))

        if show_zero:
            ax.axhline(0, color="black", linewidth=0.8)

        ax.set_title(subject)
        ax.set_ylabel(ylabel)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.3)

    axes[-1].set_xlabel("Sound ID")
    axes[-1].set_xticks(sorted(data["Sound"].unique()))

    handles, legend_labels = axes[0].get_legend_handles_labels()

    fig.legend(
        handles, legend_labels,
        loc="upper center",
        ncol=len(columns)
    )

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_comparison(first, second, keys, metric,
                    xlabel, ylabel, output_path):

    # Match corresponding measurements
    paired = first[keys + [metric]].merge(
        second[keys + [metric]],
        on=keys,
        suffixes=("_x", "_y"),
        validate="one_to_one"
    ).dropna()

    x_col = metric + "_x"
    y_col = metric + "_y"

    low = paired[[x_col, y_col]].min().min()
    high = paired[[x_col, y_col]].max().max()

    fig, ax = plt.subplots(figsize=(7, 7))

    for subject, group in paired.groupby("Subject"):
        ax.scatter(
            group[x_col], group[y_col],
            alpha=0.7,
            label=f"{subject} (n={len(group)})"
        )

    # Reference line for identical results
    ax.plot([low, high], [low, high], "k--", label="Identity")

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


if __name__ == "__main__":

    measurements = load_measurements()


    # Calculate results with and without artifact exclusion
    results_clean = calculate_phase_results(
        measurements, exclude_artifacts=True
    )

    results_all = calculate_phase_results(
        measurements, exclude_artifacts=False
    )

    print("\nPhase results:")
    print(results_clean.round(2).to_string(index=False))

    # Save results
    results_dir = BASE_DIR / "results"
    results_dir.mkdir(exist_ok=True)

    results_clean.to_csv(
        results_dir / "phase_results_clean.csv", index=False
    )

    results_all.to_csv(
        results_dir / "phase_results_all.csv", index=False
    )

    results_equal = calculate_phase_results(
        measurements,
        exclude_artifacts=True,
        equal_windows=True
    )

    results_equal.to_csv(
        results_dir / "phase_results_equal_windows.csv",
        index=False
    )


    # Calculate changes for all analysis variants
    changes_clean = calculate_changes(results_clean)
    changes_all = calculate_changes(results_all)
    changes_equal = calculate_changes(results_equal)

    changes_clean.to_csv(
        results_dir / "changes_clean.csv", index=False
    )

    changes_all.to_csv(
        results_dir / "changes_all.csv", index=False
    )

    changes_equal.to_csv(
        results_dir / "changes_equal_windows.csv", index=False
    )

    print("\nChanges relative to baseline:")
    print(changes_clean.round(2).to_string(index=False))


    # Descriptive statistics for each subject
    summary = changes_clean.groupby("Subject")[
        [
            "Delta_HR_stim",
            "Delta_HR_rec",
            "Delta_RMSSD_stim",
            "Delta_RMSSD_rec"
        ]
    ].agg(["count", "mean", "median"])

    print("\nDescriptive statistics:")
    print(summary.round(2).to_string())

    summary.to_csv(results_dir / "descriptive_statistics.csv")


    # Heart rate in the three measurement phases
    hr_by_sound = results_clean.pivot(
        index=["Subject", "Sound"],
        columns="Phase",
        values="Mean_HR_bpm"
    ).reset_index()

    plot_sound_results(
        hr_by_sound,
        ["Baseline", "Stimulation", "Recovery"],
        "Mean HR [bpm]",
        results_dir / "01_heart_rate_response.png"
    )

    # Heart rate changes
    plot_sound_results(
        changes_clean,
        ["Delta_HR_stim", "Delta_HR_rec"],
        "HR change [bpm]",
        results_dir / "02_heart_rate_changes.png",
        show_zero=True
    )

    # RMSSD changes
    plot_sound_results(
        changes_clean,
        ["Delta_RMSSD_stim", "Delta_RMSSD_rec"],
        "RMSSD change [ms]",
        results_dir / "03_rmssd_changes.png",
        show_zero=True
    )

    # Sensitivity to artifact exclusion
    plot_comparison(
        results_all, results_clean,
        ["Subject", "Sound", "Phase"],
        "RMSSD_ms",
        "RMSSD without exclusions [ms]",
        "RMSSD with exclusions [ms]",
        results_dir / "04_artifact_sensitivity.png"
    )

    # Sensitivity to analysis window selection
    plot_comparison(
        changes_clean, changes_equal,
        ["Subject", "Sound"],
        "Delta_RMSSD_stim",
        "Full stimulation: RMSSD change [ms]",
        "First 7 s: RMSSD change [ms]",
        results_dir / "05_window_sensitivity.png"
    )

    print("\nResult plots saved.")






