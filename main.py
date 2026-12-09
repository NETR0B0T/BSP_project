
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import welch, butter, sosfiltfilt, find_peaks

DATA_DIR = Path(__file__).resolve().parent / "data" / "raw"

SUBJECT_FILES = {
    "S01": "Elso_kor_David.zip",
    "S02": "Masodik_kor_Tamia.zip"
}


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

    # Measurement phases
    for ax in axes[:, 0]:
        ax.axvspan(0, 10, color="blue", alpha=0.08)
        ax.axvspan(10, 40, color="orange", alpha=0.08)
        ax.axvspan(40, 60, color="green", alpha=0.08)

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



def plot_r_peaks(measurements, subject, sound_id):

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

    #plt.xlim(15, 20)
    plt.xlim(45, 55) #ideiglenes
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

            # Flag suspicious RR intervals
            suspicious = (rr < 400) | (rr > 1500)

            print(
                f"{subject} | Sound {sound_id:02d} | "
                f"Peaks: {len(peaks)} | "
                f"HR: {mean_hr:.1f} bpm | "
                f"Min RR: {np.min(rr):.0f} ms | "
                f"Max RR: {np.max(rr):.0f} ms | "
                f"Suspicious RR: {np.sum(suspicious)}"
            )



if __name__ == "__main__":

    measurements = load_measurements()

    print("\nMeasurement summary:")

    for subject, recordings in measurements.items():
        print(f"{subject}: {len(recordings)} recordings")

    # plot_ecg(measurements, "S01", 1)
    # plot_spectrum(measurements, "S01", 1)
    # plot_filter_comparison(measurements, "S01", 1)

    plot_r_peaks(measurements, "S01", 1)
    plot_r_peaks(measurements, "S02", 1)

    check_rr_intervals(measurements)

    plt.show()





