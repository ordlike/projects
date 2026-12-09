"""Evaluate two fixed C–D EEG classifiers on pre-answer windows."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np
from scipy import signal
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from benchmark_preanswer import CHANNELS, TEST, TRAIN, metric, read_recording, rows


@dataclass(frozen=True)
class ModelSpec:
    name: str
    start_s: int
    end_s: int
    channels: tuple[str, ...]
    welch_s: float
    bands_hz: tuple[tuple[int, int], ...]
    relative_power: bool = False


MODELS = {
    'early-car-relative-power-lda': ModelSpec(
        '0–2 s CAR relative-power LDA', 0, 2, CHANNELS, 0.5, ((4, 8), (8, 12)),
        relative_power=True,
    ),
    'late-fz-po8-band-power-lda': ModelSpec(
        '2–4 s Fz/PO8 band-power LDA', 2, 4, ('Fz', 'PO8'), 1.0,
        ((1, 4), (4, 8), (8, 12), (12, 18), (18, 30)),
    ),
}


def filter_eeg(samples, marked, segments, fs):
    b, a = signal.iirnotch(60, 30, fs=fs)
    sos = np.vstack((signal.tf2sos(b, a),
                     signal.butter(4, (0.5, 30), btype='bandpass', fs=fs, output='sos')))
    initial = signal.sosfilt_zi(sos)[:, :, None]
    filtered = np.full_like(samples, np.nan)
    for segment in segments.values():
        if segment['cond'] not in ('C', 'D'):
            continue
        cue, stop = (int(segment[key]) for key in ('cue_sample', 'end_sample'))
        edges = np.flatnonzero(np.diff(~marked[cue:stop], prepend=False, append=False))
        for left, right in zip(edges[::2], edges[1::2]):
            start, end = cue + left, cue + right
            section = samples[start:end]
            filtered[start:end], _ = signal.sosfilt(sos, section, axis=0, zi=initial * section[0])
    return filtered


def preanswer_windows(folder, samples, filtered, marked, segments, manifest, fs):
    endpoints = {}
    for row in rows(folder / 'events.csv'):
        if row['event'] in ('choice', 'audio_start') and row['segment'] and row['trial'] and row['sample']:
            key = int(row['segment']), int(row['trial'])
            endpoints.setdefault(key, {})[row['event']] = int(row['sample'])

    epochs, labels, blocks = [], [], []
    excluded = Counter()
    for row in manifest:
        if row['comparison'] != 'C–D':
            continue
        if row['valid'] != '1':
            excluded[row['reason'] or 'manifest_exclusion'] += 1
            continue
        slot, trial = int(row['segment']), int(row['trial'])
        start = int(row['start_sample'])
        stop = start + 4 * fs
        segment = segments[slot]
        timing = endpoints.get((slot, trial), {})
        limits = [int(row['end_sample']), int(segment['end_sample']), timing.get('choice', -1)]
        if row['cond'] == 'D':
            limits.append(timing.get('audio_start', -1))
        if not int(segment['start_sample']) <= start < stop <= min(limits):
            excluded['pre_answer_boundary'] += 1
            continue
        if marked[start:stop].any():
            excluded['invalid_sample'] += 1
            continue
        if (np.ptp(samples[start:stop], axis=0) < 0.5).any():
            excluded['flat_channel'] += 1
            continue
        epochs.append(filtered[start:stop])
        labels.append(int(row['cond'] == 'D'))
        blocks.append(int(row['block']))
    if not epochs:
        raise ValueError('No usable C–D pre-answer windows.')
    return np.stack(epochs), np.asarray(labels), np.asarray(blocks), dict(excluded)


def features(epochs, fs, spec):
    data = epochs[:, spec.start_s * fs:spec.end_s * fs]
    if spec.relative_power:
        data = data - data.mean(axis=-1, keepdims=True)
    data = data[:, :, [CHANNELS.index(name) for name in spec.channels]]
    size = round(spec.welch_s * fs)
    frequency, psd = signal.welch(data, fs=fs, window='hamming', nperseg=size,
                                  noverlap=size // 2, axis=1)
    df = frequency[1] - frequency[0]
    power = np.stack([psd[:, (frequency >= lo) & (frequency < hi)].sum(axis=1) * df
                      for lo, hi in spec.bands_hz], axis=-1)
    if spec.relative_power:
        total = psd[:, (frequency >= 1) & (frequency < 30)].sum(axis=1) * df
        power /= np.maximum(total[..., None], np.finfo(float).tiny)
    return np.log10(np.maximum(power, np.finfo(float).tiny)).reshape(len(data), -1)


def evaluate(epochs, y, blocks, fs, spec):
    for block in (*TRAIN, *TEST):
        if len(np.unique(y[blocks == block])) != 2:
            raise ValueError(f'Block {block} needs at least one usable window from C and D.')
    x = features(epochs, fs, spec)
    train, test = np.isin(blocks, TRAIN), np.isin(blocks, TEST)
    model = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto'))
    cv = cross_val_predict(model, x[train], y[train], groups=blocks[train], cv=LeaveOneGroupOut())
    predicted = model.fit(x[train], y[train]).predict(x[test])
    return {**asdict(spec), 'training_cross_validation': metric(y[train], cv),
            'evaluation': metric(y[test], predicted)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', type=Path, help='Directory with the recorded Four-condition session CSVs')
    parser.add_argument('output', type=Path, help='Output JSON path')
    parser.add_argument('--model', choices=MODELS, help='Evaluate one fixed recipe (default: both recipes)')
    args = parser.parse_args()

    source, segments, manifest, fs, _ = read_recording(args.session)
    samples = source[:, :len(CHANNELS)]
    marked = (source[:, 8] != 0) | ~np.isfinite(samples).all(axis=1)
    filtered = filter_eeg(samples, marked, segments, fs)
    epochs, y, blocks, excluded = preanswer_windows(args.session, samples, filtered, marked, segments, manifest, fs)
    selected = (args.model,) if args.model else MODELS
    result = {'labels': ['C', 'D'], 'training_blocks': TRAIN, 'evaluation_blocks': TEST,
              'peak_to_peak_upper_limit_uv': None, 'exclusions': excluded,
              'models': {name: evaluate(epochs, y, blocks, fs, MODELS[name]) for name in selected}}
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
