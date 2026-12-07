"""Block-held-out spatial covariance benchmarks for one four-condition EEG session."""

import csv
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from scipy import linalg, signal
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


FS = 250
CH = ("Fz", "C3", "Cz", "C4", "Pz", "PO7", "Oz", "PO8")
MARKS = {
    "A-B": (("A", "A–B"), ("B", "A–B")),
    "A-C": (("A", "A–C"), ("C", "C–D")),
    "A-D": (("A", "A–C"), ("D", "C–D")),
}
BANDS = {"quality": (1, 30), "broad": (4, 30), "theta": (4, 8), "alpha": (8, 12), "beta": (13, 28)}
BANK = ("theta", "alpha", "beta")


def read_csv(folder, name):
    with (folder / name).open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def continuous_filters(samples, bad, segments):
    b, a = signal.iirnotch(60, 30, fs=FS)
    output = {}
    for band, cutoffs in BANDS.items():
        filtered = np.full_like(samples, np.nan)
        sos = np.vstack((signal.tf2sos(b, a), signal.butter(
            4, cutoffs, btype="bandpass", fs=FS, output="sos")))
        zi = signal.sosfilt_zi(sos)[:, :, None]
        for row in segments:
            first, stop = int(row["cue_sample"]), int(row["end_sample"])
            edges = np.flatnonzero(np.diff(bad[first:stop], prepend=True, append=True))
            for left, right in zip(edges[::2], edges[1::2]):
                window = samples[first+left:first+right]
                filtered[first+left:first+right], _ = signal.sosfilt(
                    sos, window, axis=0, zi=zi * window[0])
        output[band] = filtered
    return output


def make_cohort(pair, rows, events, segments, samples, bad, filtered):
    out = []
    skipped = Counter()
    for label, (cond, comparison) in enumerate(MARKS[pair]):
        for row in rows:
            if (row["cond"], row["comparison"]) != (cond, comparison):
                continue
            if row["valid"] != "1":
                skipped[row["reason"] or "manifest_exclusion"] += 1
                continue
            first, stop = int(row["start_sample"]), int(row["end_sample"])
            segment = segments[int(row["segment"])]
            assert row["split"] == segment["split"]
            assert stop-first == 4*FS and int(segment["start_sample"]) <= first < stop <= int(segment["end_sample"])
            if cond in ("C", "D"):
                stops = [int(event["sample"]) for event in events if
                         event["event"] in ("choice", "audio_start") and event["segment"] == row["segment"]
                         and event["trial"] == row["trial"] and event["sample"]]
                if not stops or stop > min(stops):
                    skipped["pre_answer_boundary"] += 1
                    continue
            if bad[first:stop].any() or not np.isfinite(filtered["quality"][first:stop]).all():
                skipped["invalid_sample"] += 1
                continue
            excerpt = samples[first:stop]
            pxx_freq, pxx = signal.welch(excerpt, fs=FS, nperseg=500, noverlap=250,
                                         detrend="linear", axis=0)
            sixty = pxx[(pxx_freq >= 59.5) & (pxx_freq <= 60.5)].sum(axis=0)
            out.append({
                "label": label, "block": int(row["block"]), "split": row["split"],
                "trial": int(row["trial"]), "segment": int(row["segment"]), "start_sample": first,
                "ptp": np.ptp(filtered["quality"][first:stop], axis=0),
                "quality_features": np.r_[np.log10(np.maximum(np.ptp(excerpt, axis=0), 1e-8)),
                                           np.log10(np.maximum(sixty, 1e-12))],
                "data": {band: filtered[band][first:stop] for band in ("broad", *BANK)},
            })
    return sorted(out, key=lambda row: row["start_sample"]), skipped


def transform_spd(cov, transform):
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    values = transform(np.maximum(eigenvalues, 1e-12))
    return (eigenvectors * values[..., None, :]) @ eigenvectors.swapaxes(-1, -2)


def covariance(rows, channels, band):
    x = np.stack([row["data"][band][:, channels] for row in rows])
    x -= x.mean(axis=1, keepdims=True)
    cov = x.transpose(0, 2, 1) @ x
    normalized = cov / np.trace(cov, axis1=1, axis2=2)[:, None, None]
    return .9*normalized + .1*np.eye(cov.shape[-1])/cov.shape[-1]


def vectorize(cov):
    rows, cols = np.triu_indices(cov.shape[-1])
    return cov[..., rows, cols] * np.where(rows == cols, 1, np.sqrt(2))


def class_counts(y):
    return np.bincount(y, minlength=2).tolist()


def logistic(train, test, labels):
    model = make_pipeline(StandardScaler(), LogisticRegression(
        C=.1, class_weight="balanced", solver="liblinear", random_state=0))
    return model.fit(train, labels).predict(test)


def predict_models(train, test, channels):
    y = np.array([row["label"] for row in train])
    covs = {band: (covariance(train, channels, band), covariance(test, channels, band))
            for band in ("broad", *BANK)}
    tangent, csp, euclidean = {}, {}, {}
    for band, (a, b) in covs.items():
        logs = transform_spd(a, np.log)
        d, v = np.linalg.eigh(np.mean(logs, axis=0))
        ref = (v*np.exp(-.5*d)) @ v.T
        tangent[band] = (vectorize(transform_spd(ref @ a @ ref, np.log)),
                         vectorize(transform_spd(ref @ b @ ref, np.log)))
        if band in BANK:
            euclidean[band] = (vectorize(logs), vectorize(transform_spd(b, np.log)))
            class_cov = [np.mean(a[y == label], axis=0) for label in (0, 1)]
            _, w = linalg.eigh(class_cov[0], class_cov[0]+class_cov[1])
            w = w[:, [0, -1]]
            csp[band] = tuple(np.log(np.diagonal(w.T @ c @ w, axis1=-2, axis2=-1)) for c in (a, b))
    def bank(transforms, split):
        return np.concatenate([transforms[band][split] for band in BANK], axis=1)
    centers = np.stack([bank(euclidean, 0)[y == label].mean(axis=0) for label in (0, 1)])
    spatial_distance = ((bank(euclidean, 1)[:, None] - centers[None])**2).sum(axis=-1)
    return {
        "broad_tangent_logistic": logistic(*tangent["broad"], y),
        "bank_tangent_logistic": logistic(bank(tangent, 0), bank(tangent, 1), y),
        "bank_logeuclidean_centroid": spatial_distance.argmin(axis=1),
        "bank_csp_logistic": logistic(bank(csp, 0), bank(csp, 1), y),
        "quality_only_logistic": logistic(
            np.stack([row["quality_features"] for row in train]),
            np.stack([row["quality_features"] for row in test]), y),
        "time_only_logistic": logistic(
            np.array([[row["start_sample"]] for row in train]),
            np.array([[row["start_sample"]] for row in test]), y),
    }


def score(y, p):
    matrix = confusion_matrix(y, p, labels=(0, 1))
    count = matrix.sum(axis=1)
    return {"n": int(count.sum()), "confusion": matrix.tolist(),
            "balanced_accuracy": float((matrix.diagonal()/count).mean()) if count.min() else None}


def fit_split(train, test, strategy):
    train_good = np.stack([(row["ptp"] >= .5) & (row["ptp"] <= 200) for row in train])
    if strategy == "train_montage":
        channels = (train_good.mean(axis=0) >= .90)
    else:
        channels = np.ones(len(CH), dtype=bool)
    if channels.sum() < 2:
        return {"issue": "fewer than two suitable channels"}
    def clean(rows):
        return [row for row in rows if np.all((row["ptp"][channels] >= .5) & (row["ptp"][channels] <= 200))]
    a, b = clean(train), clean(test)
    y, actual = (np.array([row["label"] for row in rows], dtype=int) for rows in (a, b))
    details = {
        "channels": list(np.asarray(CH)[channels]), "training": class_counts(y),
        "test": class_counts(actual), "test_blocks": [row["block"] for row in b],
        "test_actual": actual.tolist(), "test_samples": [row["start_sample"] for row in b],
    }
    if np.min(np.bincount(y, minlength=2)) < 2 or not len(b):
        return {**details, "issue": "insufficient windows"}
    predictions = predict_models(a, b, channels)
    blocks = np.asarray(details["test_blocks"])
    tables = {}
    for name, pred in predictions.items():
        tables[name] = {
            **score(actual, pred),
            "by_block": {str(block): score(actual[blocks == block], pred[blocks == block])
                         for block in np.unique(blocks)},
            "predicted": pred.tolist(),
        }
    return {**details, "models": tables}


def summarize(result):
    for pair, row in result.items():
        print(pair, "manifest removals", row["exclusions"])
        for key, details in row["strategies"].items():
            print(key, "channels", details["held_out"].get("channels"), "train/test",
                  details["held_out"].get("training"), details["held_out"].get("test"))
            for model, info in details["held_out"].get("models", {}).items():
                print(" ", model, "TRAIN-CV",
                      [fold.get("models", {}).get(model, {}).get("balanced_accuracy") for fold in details["train_lobo"]],
                      "HELD", info["balanced_accuracy"], info["confusion"],
                      "PER BLOCK", {block: values["balanced_accuracy"] for block, values in info["by_block"].items()})


def main(folder, output):
    segments = read_csv(folder, "segments.csv")
    by_segment = {int(row["segment"]): row for row in segments}
    assert {int(row["block"]) for row in segments if row["split"] == "train"} == {1, 2}
    assert {int(row["block"]) for row in segments if row["split"] == "test"} == {3, 4}
    samples = np.loadtxt(folder/"eeg.csv", delimiter=",", skiprows=1)
    bad = (samples[:, 8] != 0) | ~np.isfinite(samples[:, :8]).all(axis=1)
    bad[1:] |= np.diff(samples[:, 12]) % (1<<32) != 1
    raw = samples[:, :8]
    filtered = continuous_filters(raw, bad, segments)
    rows = read_csv(folder, "windows_manifest.csv")
    events = read_csv(folder, "events.csv")
    result = {}
    for pair in MARKS:
        cohort, skipped = make_cohort(pair, rows, events, by_segment, raw, bad, filtered)
        train = [row for row in cohort if row["split"] == "train"]
        test = [row for row in cohort if row["split"] == "test"]
        strategies = {}
        for strategy in ("train_montage", "strict_8ch"):
            lobo = [fit_split([row for row in train if row["block"] != block],
                              [row for row in train if row["block"] == block], strategy)
                    for block in (1, 2)]
            strategies[strategy] = {"train_lobo": lobo, "held_out": fit_split(train, test, strategy)}
        result[pair] = {"exclusions": dict(skipped), "strategies": strategies}
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    summarize(result)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
