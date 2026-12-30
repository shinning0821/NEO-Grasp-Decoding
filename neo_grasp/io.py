"""Read user-supplied session and contact tables without exporting identifiers."""
import csv
from pathlib import Path

import numpy as np

from .signals import CHANNELS, Recording, prepare


def rows(path, columns):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not set(columns).issubset(reader.fieldnames or ()):
            raise ValueError(f"Expected CSV columns {columns}")
        yield from reader


def coordinates(path, keys):
    columns = [f"A_{c}_mm" for c in "xyz"]
    locations = {k: {} for k in keys}
    for row in rows(path, ["subject_id", "channel", *columns]):
        key = row["subject_id"]
        if key not in locations:
            continue
        index = row["channel"]
        if index not in [f"CH{i}" for i in range(1, 9)] or index in locations[key]:
            raise ValueError("Expected a single coordinate per channel CH1 through CH8")
        locations[key][index] = [float(row[c]) for c in columns]
    if any(len(v) != 8 for v in locations.values()):
        raise ValueError("Missing contact coordinates")
    result = {k: np.array([v[f"CH{i}"] for i in range(1, 9)]) for k, v in locations.items()}
    if not all(np.isfinite(v).all() for v in result.values()):
        raise ValueError("Coordinates must be finite")
    return result


def read_record(path):
    import mne

    with mne.io.read_raw_bdf(path, preload=False, verbose="ERROR") as raw:
        marks = raw.annotations
        idx = np.flatnonzero(marks.description == "flex")
        if not len(idx):
            return None
        if raw.ch_names != CHANNELS or raw.info["sfreq"] != 1000:
            raise ValueError("Expected CH001 to CH008 at 1000 Hz")
        use = np.isin(marks.description, ["flex", "rest"])
        if list(marks.description[use]) != ["flex", "rest"] * len(idx):
            raise ValueError("Each flex cue must be followed by a rest cue")
        ms = np.rint((marks.onset[use] - raw.first_time) * 1000).astype(int)
        stamp = raw.info["meas_date"]
        if stamp is None:
            raise ValueError("A recording start time is required to order calibration files")
        return stamp, Recording(raw.get_data(), ms)


def load_subjects(root, budgets):
    root = Path(root).resolve(strict=True)
    groups = {}
    for row in rows(root / "subjects_train_sample.csv", ["username", "id", "paradigm"]):
        task = row["paradigm"]
        if task not in ("CALIBRATION", "DAILY"):
            continue
        key, session = row["username"], row["id"]
        if any(not s or s in (".", "..") or Path(s).name != s for s in (key, session)):
            raise ValueError("Expected single directory names in session table")
        folder = (root / key / session).resolve(strict=True)
        if not folder.is_relative_to(root):
            raise ValueError("Session directory outside dataset")
        group = groups.setdefault(key, {})
        if task in group:
            raise ValueError("Duplicate task for a participant")
        group[task] = sorted(folder.glob("*.bdf"))

    def recordings(paths):
        found = []
        for path in paths:
            if not path.resolve().is_relative_to(root):
                raise ValueError("BDF file outside dataset")
            item = read_record(path)
            if item is not None:
                found.append(item)
        return [rec for _, rec in sorted(found, key=lambda pair: pair[0])]

    subjects = {}
    for key, group in sorted(groups.items()):
        if set(group) != {"CALIBRATION", "DAILY"}:
            raise ValueError("Both calibration and daily sessions are required")
        daily = recordings(group["DAILY"])
        if len(daily) != 1:
            raise ValueError("Expected exactly one daily flex/rest file")
        subjects[key] = prepare(recordings(group["CALIBRATION"]), daily[0], budgets)
    return subjects
