"""Local paired spectral EEG benchmark. No writes to the source session."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np
from scipy import signal
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


CHANNELS = ('Fz', 'C3', 'Cz', 'C4', 'Pz', 'PO7', 'Oz', 'PO8')
BANDS = ((2, 4), (4, 8), (8, 13), (13, 20), (20, 30))
TRAIN, TEST = (1, 2), (3, 4)


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def read_recording(folder):
    source = np.loadtxt(folder / 'eeg.csv', delimiter=',', skiprows=1)
    metadata = json.loads((folder / 'session.json').read_text(encoding='utf-8-sig'))
    fs = int(metadata['sampling_hz'])
    size = round(metadata['L'] * fs)
    assert len(source) == metadata['samples']
    assert np.array_equal(source[:, 9], np.arange(len(source)))
    segments = {int(row['segment']): row for row in rows(folder / 'segments.csv')}
    manifest = rows(folder / 'windows_manifest.csv')
    assert set(source[:, 8]) <= {0, 1}
    assert all((int(row['block']) in TRAIN) == (row['split'] == 'train') for row in segments.values())
    return source, segments, manifest, fs, size


def filter_sections(source, segments, fs):
    # No filtering across conditions or dropout intervals. Cue is available before task onset.
    b, a = signal.iirnotch(60, 30, fs=fs)
    sos = np.vstack((signal.tf2sos(b, a), signal.butter(4, (1, 30), fs=fs, btype='bandpass', output='sos')))
    counter_jump = np.r_[False, (np.diff(source[:, 12]) % (1 << 32)) != 1]
    flagged = (source[:, 8] != 0) | ~np.isfinite(source[:, :8]).all(axis=1) | counter_jump
    filtered = np.full((len(source), 8), np.nan)
    for row in segments.values():
        start, end = (int(row[key]) for key in ('cue_sample', 'end_sample'))
        valid = ~flagged[start:end]
        edges = np.flatnonzero(np.diff(np.r_[False, valid, False]))
        for begin, finish in zip(edges[::2], edges[1::2]):
            samples = source[start+begin:start+finish, :8]
            filtered[start+begin:start+finish] = signal.sosfilt(sos, samples-samples[:1], axis=0)
    return filtered, flagged


def cohort(manifest, target):
    keys = ('A–B', 'A–B') if target == 'B' else ('A–C', 'C–D')
    selected = [
        row for row in manifest
        if (row['cond'] == 'A' and row['comparison'] == keys[0]) or
           (row['cond'] == target and row['comparison'] == keys[1])
    ]
    keys = [(int(row['block']), row['cond'], int(row['trial'])) for row in selected]
    assert len(selected) == len(set(keys)) == 32
    return [{**row, 'block': int(row['block']), 'trial': int(row['trial']),
             'first': int(row['start_sample']) if row['start_sample'] else None}
            for row in selected]


def dense_2back_cohort(segments, fs, size):
    selected = []
    for block in range(1, 5):
        pair = [row for row in segments.values()
                if int(row['block']) == block and row['cond'] in ('A', 'B')]
        assert sorted(row['cond'] for row in pair) == ['A', 'B']
        length = min(int(r['end_sample']) - int(r['start_sample']) for r in pair)
        for trial, offset in enumerate(range(4 * fs, length - size + 1, size), 1):
            for row in pair:
                start = int(row['start_sample']) + offset
                selected.append({**row, 'block': block, 'trial': trial, 'first': start,
                                 'end_sample': start + size, 'valid': '1', 'reason': ''})
    return selected


def bandpowers(window, fs):
    hz, density = signal.welch(window, fs=fs, window='hamming', nperseg=2*fs, noverlap=fs, axis=0)
    values = []
    for low, high in BANDS:
        values.append(density[(hz >= low) & (hz < high)].sum(axis=0) * (hz[1] - hz[0]))
    po8_alpha = density[(hz >= 8) & (hz < 12), 7].sum() * (hz[1] - hz[0])
    return np.array(values).T, po8_alpha


def extract(source, filt, flagged, windows, fs, size):
    keep, x, rel, topo, roi, prior, quality, good_channels = [], [], [], [], [], [], [], []
    exclusions = []
    for row in windows:
        first = row['first']
        if row['valid'] != '1' or first is None or int(row['end_sample']) != first + size:
            exclusions.append((row, row['reason'] or 'manifest'))
            continue
        past = first + size
        if first < 0 or past > len(source) or np.any(flagged[first:past]) or not np.isfinite(filt[first:past]).all():
            exclusions.append((row, 'flag_or_gap'))
            continue
        raw = source[first:past, :8]
        window = filt[first:past]
        ptp = np.ptp(window, axis=0)
        good = (ptp <= 200) & (ptp >= .5) & (np.ptp(raw, axis=0) >= .5)
        if sum(good) < 6:
            exclusions.append((row, 'fewer_than_6_good_channels'))
            continue
        power, po8_alpha = bandpowers(window, fs)
        power[~good] = np.nan
        log = np.log10(np.maximum(power, 1e-16))
        relative = log - np.log10(np.maximum(np.nansum(power, axis=1, keepdims=True), 1e-16))
        center = log - np.nanmedian(log, axis=0, keepdims=True)
        theta, alpha = 1, 2
        frontal, posterior = [0, 2], [4, 5, 6, 7]
        focal = [np.median(a[np.isfinite(a)]) if np.isfinite(a).any() else np.nan
                 for a in (log[frontal, theta], log[posterior, alpha])]
        hz, pxx = signal.welch(raw, fs=fs, nperseg=2*fs, noverlap=fs, detrend='linear', axis=0)
        mains = pxx[(hz >= 59.5) & (hz < 61)].sum(axis=0)
        keep.append(row)
        x.append(log.ravel())
        rel.append(relative.ravel())
        topo.append(center.ravel())
        roi.append(focal)
        prior.append([log[0, theta], np.log10(max(po8_alpha, 1e-16)) if good[7] else np.nan])
        quality.append(np.r_[np.log10(np.maximum(np.ptp(raw, axis=0), .01)),
                             np.log10(np.maximum(mains, 1e-16))])
        good_channels.append(good.tolist())
    arrays = {name: np.asarray(values) for name, values
              in [('absolute', x), ('relative', rel), ('topography', topo),
                  ('frontal_posterior', roi), ('prior_fz_po8', prior), ('artifact_proxy', quality)]}
    arrays['prior_fz_theta'] = arrays['prior_fz_po8'].reshape(-1, 2)[:, :1]
    return keep, exclusions, arrays, np.asarray(good_channels, dtype=bool).reshape(-1, len(CHANNELS))


def estimator(name):
    if name == 'LDA':
        model = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto', priors=[.5, .5])
    elif name == 'Logistic':
        model = LogisticRegression(C=1, class_weight='balanced', max_iter=1500)
    elif name == 'SVM':
        model = SVC(C=1, kernel='rbf', class_weight='balanced')
    else:
        model = DummyClassifier(strategy='most_frequent')
    return make_pipeline(SimpleImputer(strategy='median', keep_empty_features=True), StandardScaler(), model)


def metric(y, predicted):
    cm = confusion_matrix(y, predicted, labels=[0, 1])
    totals = cm.sum(axis=1)
    return {'balanced_accuracy': float(np.mean(cm.diagonal() / totals)) if min(totals) else None,
            'correct': int(np.trace(cm)), 'n': int(sum(totals)), 'matrix': cm.tolist(),
            'recall': [float(cm[i, i] / n) if n else None for i, n in enumerate(totals)]}


def evaluate(values, y, blocks, model):
    train = np.isin(blocks, TRAIN)
    test = np.isin(blocks, TEST)
    folds = {}
    for block in TRAIN:
        train_fold = train & (blocks != block)
        val_fold = blocks == block
        if min(np.bincount(y[train_fold], minlength=2)) >= 2 and min(np.bincount(y[val_fold], minlength=2)):
            clf = estimator(model).fit(values[train_fold], y[train_fold])
            folds[str(block)] = metric(y[val_fold], clf.predict(values[val_fold]))
    result = {'train_folds': folds, 'train_lobo_ba': None, 'evaluation': None, 'evaluation_blocks': {}}
    if len(folds) == len(TRAIN):
        result['train_lobo_ba'] = float(np.mean([row['balanced_accuracy'] for row in folds.values()]))
    if min(np.bincount(y[train], minlength=2)) >= 2 and min(np.bincount(y[test], minlength=2)):
        clf = estimator(model).fit(values[train], y[train])
        predicted = clf.predict(values[test])
        result['evaluation'] = metric(y[test], predicted)
        for block in TEST:
            mask = blocks[test] == block
            if mask.any():
                result['evaluation_blocks'][str(block)] = metric(y[test][mask], predicted[mask])
        result['evaluation_predictions'] = [
            {'block': int(block), 'actual': int(actual), 'prediction': int(estimate)}
            for block, actual, estimate in zip(blocks[test], y[test], predicted, strict=True)
        ]
    return result


def by_block(source, arrays, good_channels, target):
    block = np.array([row['block'] for row in source])
    y = np.array([int(row['cond'] == target) for row in source])
    notes = {}
    for b in range(1, 5):
        a, z = ((block == b) & (y == i) for i in (0, 1))
        if a.any() and z.any():
            delta = 10 * (np.nanmedian(arrays['frontal_posterior'][z], axis=0) -
                          np.nanmedian(arrays['frontal_posterior'][a], axis=0))
            notes[str(b)] = [round(float(x), 3) if np.isfinite(x) else None for x in delta]
    fits = {}
    for key, methods in [('frontal_posterior', ['LDA', 'Logistic']),
                         ('absolute', ['LDA', 'Logistic', 'SVM']),
                         ('relative', ['LDA', 'Logistic', 'SVM']),
                         ('topography', ['LDA', 'Logistic']),
                         ('artifact_proxy', ['LDA']), ('absolute', ['Majority']),
                         ('prior_fz_po8', ['LDA']), ('prior_fz_theta', ['LDA'])]:
        for method in methods:
            fits[f'{key}_{method}'] = evaluate(arrays[key], y, block, method)
    eligible = [
        (name, value['train_lobo_ba']) for name, value in fits.items()
        if not name.startswith(('artifact_proxy', 'prior_')) and not name.endswith('_Majority')
        and value['train_lobo_ba'] is not None
    ]
    selected = max(eligible, key=lambda row: row[1])[0] if eligible else None
    counts = {str(b): {
        'kept': np.bincount(y[block == b], minlength=2).tolist(),
        'strict_8ch': np.bincount(y[(block == b) & good_channels.all(axis=1)], minlength=2).tolist(),
        'good_by_channel': good_channels[block == b].sum(axis=0).tolist()
    } for b in range(1, 5)}
    return {'coverage': counts, 'per_block_delta_db_focal': notes,
            'selected_using_train_only': selected, 'fits': fits}


def run(folder, output, *, dense_2back=False):
    source, segments, manifest, fs, size = read_recording(folder)
    filt, flagged = filter_sections(source, segments, fs)
    report = {}
    for target in ('B' if dense_2back else 'BCD'):
        windows = dense_2back_cohort(segments, fs, size) if dense_2back else cohort(manifest, target)
        observed, excluded, arrays, good = extract(source, filt, flagged, windows, fs, size)
        result = by_block(observed, arrays, good, target)
        reasons = defaultdict(Counter)
        for row, reason in excluded:
            reasons[f"{row['block']}_{row['cond']}"][reason] += 1
        result['excluded'] = dict(reasons)
        report[target] = result
        print('A vs', target, 'coverage', {k: v['kept'] for k, v in result['coverage'].items()},
              'strict', {k: v['strict_8ch'] for k, v in result['coverage'].items()})
        print('Training-selected', result['selected_using_train_only'])
        for name, value in result['fits'].items():
            ev = value['evaluation']
            print(name, 'cv', value['train_lobo_ba'], 'eval',
                  (ev['balanced_accuracy'], ev['correct'], ev['n'], ev['matrix']) if ev else None,
                  'per-block', {k: (v['balanced_accuracy'], v['n']) for k, v in value['evaluation_blocks'].items()})
        print('Focal differences', result['per_block_delta_db_focal'])
        print('Excluded', result['excluded'])
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--dense-2back', action='store_true')
    args = parser.parse_args()
    run(args.session, args.output, dense_2back=args.dense_2back)

