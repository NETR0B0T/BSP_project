
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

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


if __name__ == "__main__":

    measurements = load_measurements()

    print("\nMeasurement summary:")

    for subject, recordings in measurements.items():
        print(f"{subject}: {len(recordings)} recordings")
