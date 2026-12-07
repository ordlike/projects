"""Evaluate four EEG conditions with whole-block splits from segments.csv."""

from argparse import ArgumentParser
import csv
import json
from pathlib import Path

import numpy as np
from scipy import signal
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


CHANNELS = ("Fz", "C3", "Cz", "C4", "Pz", "PO7", "Oz", "PO8")
LABELS = {"A": "Rest", "B": "2-back", "C": "Determinant", "D": "Listen and select"}
MODELS = ("Fz/PO8 LDA", "Band-power LDA", "Relative-power logistic",
          "Band+covariance logistic", "Band-power RBF SVM")
CONTROL = "Raw range/60 Hz control"


def read_session(folder):
    meta = json.loads((folder / "session.json").read_text(encoding="utf-8-sig"))
    fs = int(meta["sampling_hz"])
    if fs != 250:
        raise ValueError("Expected 250 Hz EEG recordings.")
    with (folder / "segments.csv").open(encoding="utf-8-sig", newline="") as f:
        intervals = list(csv.DictReader(f))
    with (folder / "eeg.csv").open(encoding="utf-8-sig") as f:
        names = next(csv.reader(f))
    columns = [names.index(ch) for ch in (*CHANNELS, "bad", "sample")]
    raw = np.loadtxt(folder / "eeg.csv", delimiter=",", skiprows=1, usecols=columns)
    if not np.array_equal(raw[:, -1], np.arange(len(raw))):
        raise ValueError("The EEG sample clock has gaps or duplicate indices.")
    epochs, labels, groups, test, slots, bins = [], [], [], [], [], []
    split_by_block = {}
    for slot, row in enumerate(intervals):
        if row["cond"] not in LABELS or row["complete"] != "1" or row["split"] not in {"train", "test"}:
            raise ValueError("This benchmark requires complete four-condition blocks and declared splits.")
        anchor, stop = int(row["start_sample"]), int(row["end_sample"])
        if not 0 <= anchor < stop <= len(raw):
            raise ValueError("A condition interval is outside the recording.")
        block, split = int(row["block"]), row["split"]
        if split_by_block.setdefault(block, split) != split:
            raise ValueError("A block appears in both splits.")
        # Identical offsets for all conditions. Within each 12 s bin, 4 s windows do not overlap.
        for ordinal, offset in enumerate(range(8, 56, 4)):
            begin, end = anchor + offset*fs, anchor + (offset+4)*fs
            if end > stop:
                raise ValueError("A condition is shorter than the benchmark window grid.")
            epochs.append(raw[begin:end, :-1])
            labels.append(row["cond"])
            groups.append(block)
            test.append(split == "test")
            slots.append(slot)
            bins.append(ordinal//3)
    return np.stack(epochs), *(np.asarray(x) for x in (labels, groups, test, slots, bins)), fs


def preprocess(epochs, fs):
    raw = epochs[..., :8]
    valid = np.all((epochs[..., 8] == 0) & np.isfinite(raw).all(axis=2), axis=1)
    safe = np.where(np.isfinite(raw), raw, 0)
    sos = signal.butter(4, (1, 30), btype="bandpass", fs=fs, output="sos")
    wave = signal.sosfiltfilt(sos, safe - safe.mean(axis=1, keepdims=True), axis=1, padlen=fs)
    amplitude = np.ptp(wave, axis=1)
    channel_good = (amplitude >= .5) & (amplitude <= 200) & (np.ptp(safe, axis=1) >= .5)
    f, psd = signal.welch(wave, fs=fs, nperseg=2*fs, noverlap=fs, axis=1)
    power = np.stack([psd[:, (f >= a) & (f < b)].sum(axis=1) * (f[1] - f[0])
                      for a, b in [(4, 8), (8, 13), (13, 30)]], axis=2)
    _, raw_psd = signal.welch(safe, fs=fs, nperseg=2*fs, noverlap=fs, axis=1, detrend="linear")
    line = raw_psd[:, (f >= 59.5) & (f <= 60.5)].sum(axis=1)
    control = np.stack((np.log10(np.maximum(np.ptp(safe, axis=1), 1e-12)),
                        np.log10(np.maximum(line, 1e-12))), axis=2)
    return wave, np.log10(np.maximum(power, 1e-12)), control, valid, channel_good


def feature_sets(wave, log_power, control, channels):
    absolute = log_power[:, channels].reshape(len(wave), -1)
    total = np.log10(np.power(10, log_power[:, channels]).sum(axis=2, keepdims=True))
    relative = (log_power[:, channels] - total).reshape(len(wave), -1)
    spectrum = wave[..., channels]
    cov = np.einsum("wsi,wsj->wij", spectrum, spectrum) / spectrum.shape[1]
    cov /= np.maximum(np.trace(cov, axis1=1, axis2=2)[:, None, None], 1e-12)
    cov = .9*cov + .1*np.eye(len(channels))/len(channels)
    eig, eigvec = np.linalg.eigh(cov)
    matrix_log = (eigvec * np.log(eig)[:, None, :]) @ np.swapaxes(eigvec, 1, 2)
    upper = np.triu_indices(len(channels))
    result = {
        "Band-power LDA": absolute,
        "Relative-power logistic": relative,
        "Band+covariance logistic": np.c_[relative, matrix_log[:, upper[0], upper[1]]],
        "Band-power RBF SVM": absolute,
        CONTROL: control[:, channels].reshape(len(wave), -1),
    }
    if 0 in channels and 7 in channels:
        result["Fz/PO8 LDA"] = np.c_[log_power[:, 0, 0], log_power[:, 7, 1]]
    return result


def model(name):
    if name.endswith("LDA"):
        clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto", priors=[.5, .5])
    elif name == "Band-power RBF SVM":
        clf = SVC(C=1, gamma="scale", class_weight="balanced")
    else:
        clf = LogisticRegression(C=.1, class_weight="balanced", max_iter=1000)
    return make_pipeline(StandardScaler(), clf)


def scores(rows):
    if not rows:
        return {"windows": 0, "counts": [0, 0], "balanced_accuracy": None}
    y, predicted = map(np.asarray, zip(*[(row[0], row[1] > 0) for row in rows]))
    cm = confusion_matrix(y, predicted, labels=[0, 1])
    count = cm.sum(axis=1)
    return {"windows": len(y), "counts": count.tolist(), "confusion": cm.tolist(),
            "correct": int(np.trace(cm)),
            "balanced_accuracy": float(np.mean(cm.diagonal()/count)) if count.all() else None}


def grouped_scores(rows, group_ids):
    return {str(g): scores([row for row in rows if row[2] == g]) for g in group_ids}


def aggregate(rows):
    buckets = {}
    for label, margin, block, slot, bin_id in rows:
        buckets.setdefault((label, block, slot, bin_id), []).append(margin)
    return [(label, float(np.mean(values)), block, slot, bin_id)
            for (label, block, slot, bin_id), values in buckets.items() if len(values) >= 2]


def benchmark(folder):
    epochs, labels, blocks, test, slots, bins, fs = read_session(folder)
    wave, power, control, valid, channel_good = preprocess(epochs, fs)
    train_groups, test_groups = np.unique(blocks[~test]), np.unique(blocks[test])
    if min(len(train_groups), len(test_groups)) < 2:
        raise ValueError("At least two planned training and two evaluation blocks are required by this benchmark.")
    report = {"task_codes": LABELS, "train_blocks": train_groups.tolist(), "test_blocks": test_groups.tolist(),
              "planned_windows": len(epochs), "device_valid_windows": int(valid.sum()),
              "all_channel_qc_windows": int(np.sum(valid & channel_good.all(axis=1))),
              "model_candidates": list(MODELS), "pairs": {}}
    for task in "BCD":
        pair = (labels == "A") | (labels == task)
        cv, evaluations = {}, {}
        pair_report = {"cv": {}, "test": {}}
        splits = [((~test) & (blocks != held), (~test) & (blocks == held), cv) for held in train_groups]
        splits.append((~test, test, evaluations))
        for fit, evaluate, result in splits:
            calib = fit & valid
            channels = np.flatnonzero(channel_good[calib].mean(axis=0) >= .95)
            if len(channels) < 2:
                raise ValueError("Insufficient usable EEG channels in the training blocks.")
            good = valid & channel_good[:, channels].all(axis=1) & pair
            train, check = good & fit, good & evaluate
            if min(np.sum(train & (labels == "A")), np.sum(train & (labels == task))) < 2 or not check.any():
                continue
            if result is evaluations:
                pair_report["channels"] = [CHANNELS[i] for i in channels]
                pair_report["coverage"] = {
                    str(g): {c: [int(np.sum(good & (blocks == g) & (labels == c))),
                                 int(np.sum((blocks == g) & (labels == c)))] for c in ("A", task)}
                    for g in np.unique(blocks)}
            for name, features in feature_sets(wave, power, control, channels).items():
                margins = model(name).fit(features[train], labels[train] == task).decision_function(features[check])
                rows = list(zip((labels[check] == task).tolist(), margins.tolist(), blocks[check].tolist(),
                                slots[check].tolist(), bins[check].tolist()))
                result.setdefault(name, []).extend(rows)
        for name, rows in cv.items():
            per_block = grouped_scores(rows, train_groups)
            values = [row["balanced_accuracy"] for row in per_block.values()]
            pair_report["cv"][name] = {"pooled": scores(rows), "by_block": per_block,
                                      "selection_score": float(np.mean(values)) if all(v is not None for v in values) else None}
        eligible = [name for name in MODELS if name in pair_report["cv"] and
                    pair_report["cv"][name]["selection_score"] is not None and name in evaluations]
        pair_report["chosen"] = max(eligible, key=lambda n: pair_report["cv"][n]["selection_score"]) if eligible else None
        for name, rows in evaluations.items():
            pooled = aggregate(rows)
            pair_report["test"][name] = {"4s": scores(rows), "4s_by_block": grouped_scores(rows, test_groups),
                                        "12s": scores(pooled), "12s_by_block": grouped_scores(pooled, test_groups)}
        report["pairs"]["A-"+task] = pair_report
    return report


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    value = json.dumps(benchmark(args.session), indent=2, ensure_ascii=False)
    if args.output:
        args.output.write_text(value + "\n", encoding="utf-8")
    else:
        print(value)
