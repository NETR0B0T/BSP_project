
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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
    plt.show()


if __name__ == "__main__":

    measurements = load_measurements()

    print("\nMeasurement summary:")

    for subject, recordings in measurements.items():
        print(f"{subject}: {len(recordings)} recordings")

    plot_ecg(measurements, "S01", 1)
