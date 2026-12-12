"""Build the demo's real-recording session: 2026-12-09, block 4, segments C and D.

Writes demo/session/, which is gitignored because it holds the participant's camera video:

    1209_b4_C.mp4, 1209_b4_D.mp4   camera video with the task audio track, one clip per segment
    1209_b4.js                     window.SESSION: display EEG, trial timeline and verdicts

The verdicts come from the C/D candidate classifier in cd_final_candidate.zip (imported from the
zip as is), refit on blocks 1-3 of both recorded sessions as in the evaluation example of its
guide, so block 4 is data the model has not seen. The bundled cd_compact_model.json was trained
on every block, block 4 included, and is not used.

Everything is placed on the host clock, as the app's own review export does: camera frames
(participant_frames.csv), task events (events.csv host_unix_s), the task audio track (time zero
at the session clock origin) and EEG samples (a straight-line fit of their host receive times).

    python3 demo/tools/build_session.py

Needs NumPy, SciPy and ffmpeg. The app's .venv already has NumPy, SciPy and scikit-learn, and
imageio-ffmpeg supplies ffmpeg when it is not on PATH. When scikit-learn is installed the refit
uses the classifier's own fit_parameters; otherwise SciPy minimises the same objective.
"""

import argparse
import base64
from collections import Counter
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
import wave

import numpy as np
from scipy import optimize, signal


ROOT = Path(__file__).resolve().parents[2]
BLOCK = 4
CLIPS = (('C', 14), ('D', 16))          # condition, segment number in the 2026-12-09 session
LEAD_S = 1.0                            # the clip starts this long before the first problem
TAIL_S = .3                             # and ends this long after the segment
HISTORY_S = 6.0                         # EEG kept before the clip so the strip is full at once
PAD_S = 10.0                            # extra EEG on both sides for the display filter
FS = 250
STEP = 2                                # 250 Hz -> 125 Hz for display
UNIT = .1                               # stored EEG resolution, µV
MISSING = -32768


def shown(path):
    """Path relative to the repository when it is inside it, for progress messages."""
    try:
        return path.resolve().relative_to(ROOT)
    except ValueError:
        return path


def read_rows(path):
    with path.open(newline='', encoding='utf-8-sig') as file:
        return list(csv.DictReader(file))


def load_classifier(path):
    sys.path.insert(0, str(path))
    import cd_compact_classifier
    return cd_compact_classifier


def scipy_fit(recipe, rows, labels, groups):
    """L2 logistic regression with the settings of fit_parameters, for machines without scikit-learn."""
    x = np.asarray(rows, dtype=float)
    y = np.asarray(labels)
    impute = np.array([np.nanmedian(column) if np.isfinite(column).any() else 0. for column in x.T])
    x = np.where(np.isfinite(x), x, impute)
    center, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale == 0] = 1.
    z = (x - center) / scale
    totals = Counter(groups)
    weights = np.array([1. / totals[group] for group in groups])
    weights /= weights.mean()
    weights *= (len(y) / (2 * np.bincount(y, minlength=2)))[y]         # class_weight='balanced'
    sign = 2 * y - 1
    c = recipe['regularization_c']

    def objective(p):
        margin = -sign * (z @ p[:-1] + p[-1])
        g = -weights * sign / (1 + np.exp(-margin))
        value = c * (weights * np.logaddexp(0, margin)).sum() + .5 * p[:-1] @ p[:-1]
        return value, np.r_[c * (z.T @ g) + p[:-1], c * g.sum()]

    result = optimize.minimize(objective, np.zeros(z.shape[1] + 1), jac=True, method='L-BFGS-B',
                               options={'gtol': 1e-12, 'ftol': 1e-15, 'maxiter': 5000})
    if not result.success:
        raise RuntimeError(f'Logistic regression did not converge: {result.message}')
    return {'recipe': recipe, 'impute': impute.tolist(), 'center': center.tolist(), 'scale': scale.tolist(),
            'weights': result.x[:-1].tolist(), 'intercept': float(result.x[-1])}


def refit(cdc, scored):
    rows, labels, groups = [], [], []
    for index, (trials, features) in enumerate(scored):
        for trial, x in zip(trials, features, strict=True):
            if x is not None and trial.block != BLOCK:
                rows.append(x)
                labels.append(int(trial.condition == 'D'))
                groups.append((index, trial.segment))
    try:
        payload, how = cdc.fit_parameters(rows, labels, groups), 'scikit-learn'
    except ImportError:
        payload, how = scipy_fit(cdc.RECIPE, rows, labels, groups), 'SciPy, same objective as scikit-learn'
    return cdc.CompactModel(payload), how, len(labels)


def predict_block(cdc, model, trials, features):
    out = {}
    for trial, x in zip(trials, features, strict=True):
        if trial.block == BLOCK:
            decision = model.predict(x, trial.choice + cdc.POST[1])
            out[trial.segment, trial.number] = (trial, x, decision)
    return out


def load_eeg(folder):
    with (folder / 'eeg.csv').open(newline='', encoding='utf-8-sig') as file:
        header = next(csv.reader(file))
        names = ('Fz', 'C3', 'Cz', 'C4', 'Pz', 'PO7', 'Oz', 'PO8', 'bad', 'sample', 'host_unix_s', 'counter')
        data = np.loadtxt(file, delimiter=',', usecols=[header.index(name) for name in names], ndmin=2)
    if not np.array_equal(data[:, 9], np.arange(len(data))):
        raise ValueError('eeg.csv sample numbers must be contiguous and zero based.')
    counter = data[:, 11]
    previous = np.r_[counter[0] - 1, counter[:-1]]
    bad = (data[:, 8] != 0) | ((counter - previous) % (1 << 32) != 1)
    return data[:, :8], bad, np.maximum.accumulate(data[:, 10])


def display_eeg(samples, bad, host, first, last):
    """Filtered EEG between host times first and last, plus its straight-line host clock."""
    approx = np.searchsorted(host, (first, last))
    lo, hi = max(0, approx[0] - int(PAD_S * FS)), min(len(host), approx[1] + int(PAD_S * FS))
    index = np.arange(lo, hi)
    slope, intercept = np.polyfit(index, host[lo:hi], 1)
    start = int(np.ceil((first - intercept) / slope))
    stop = int(np.floor((last - intercept) / slope)) + 1
    raw = samples[lo:hi].copy()
    mask = bad[lo:hi] | ~np.isfinite(raw).all(axis=1)
    good = np.flatnonzero(~mask)
    for channel in range(raw.shape[1]):                  # bridge flagged samples so the filter runs
        raw[mask, channel] = np.interp(np.flatnonzero(mask), good, raw[good, channel])
    raw -= np.median(raw, axis=0)
    notch = signal.tf2sos(*signal.iirnotch(60, 30, fs=FS))
    sos = np.vstack((notch, signal.butter(4, (1, 30), fs=FS, btype='bandpass', output='sos')))
    filtered = signal.sosfiltfilt(sos, raw, axis=0)
    filtered[mask] = np.nan
    keep = slice(start - lo, stop - lo, STEP)
    return filtered[keep], start, slope, intercept


def encode(values):
    stored = np.where(np.isfinite(values), np.clip(np.rint(values / UNIT), MISSING + 1, 32767), MISSING)
    return base64.b64encode(stored.astype('<i2').tobytes()).decode('ascii')


def voice_onsets(path, times):
    """Measured start of the answer voice near each expected time, from the task audio track."""
    with wave.open(str(path)) as track:
        rate = track.getframerate()
        audio = np.frombuffer(track.readframes(track.getnframes()), dtype='<i2').astype(float)
    level = .05 * np.abs(audio).max()
    found = []
    for at in times:
        lo = max(0, int((at - .3) * rate))
        loud = np.flatnonzero(np.abs(audio[lo:int((at + .7) * rate)]) > level)
        found.append(None if not len(loud) else (lo + loud[0]) / rate)
    return found


def find_ffmpeg():
    found = shutil.which('ffmpeg')
    if found:
        return found
    try:
        import imageio_ffmpeg           # in the app's requirements; ships its own ffmpeg binary
        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        return None


def cut_clip(ffmpeg, destination, video, video_start, audio, audio_start, duration):
    subprocess.run([
        ffmpeg, '-hide_banner', '-loglevel', 'error', '-y',
        '-ss', f'{video_start:.3f}', '-i', str(video),
        '-ss', f'{audio_start:.3f}', '-i', str(audio),
        '-t', f'{duration:.3f}', '-map', '0:v:0', '-map', '1:a:0',
        '-c:v', 'libx264', '-preset', 'slow', '-crf', '20', '-pix_fmt', 'yuv420p',
        '-c:a', 'aac', '-b:a', '64k', '-movflags', '+faststart', str(destination),
    ], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--old', type=Path, default=ROOT / 'data' / 'DATA_1207', help='2026-12-07 session folder')
    parser.add_argument('--session', type=Path, default=ROOT / 'data' / 'DATA_1209', help='2026-12-09 session folder')
    parser.add_argument('--media', type=Path, default=ROOT / 'data' / 'EEG_20261209_174753_hnji7s6q',
                        help='2026-12-09 folder with participant.mp4 and task_audio.wav')
    parser.add_argument('--classifier', type=Path, default=ROOT / 'cd_final_candidate.zip')
    parser.add_argument('--out', type=Path, default=ROOT / 'demo' / 'session')
    args = parser.parse_args()
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        sys.exit('ffmpeg is required: put it on PATH, or run this script with the app\'s .venv Python (imageio-ffmpeg).')

    cdc = load_classifier(args.classifier)
    print('Scoring C/D trials of both sessions ...')
    scored = [cdc.session_features(args.old), cdc.session_features(args.session)]
    model, how, used = refit(cdc, scored)
    results = {}
    for name, (trials, features) in zip(('1207', '1209'), scored, strict=True):
        block = predict_block(cdc, model, trials, features)
        right = sum(d.label == t.condition for t, _, d in block.values())
        decided = sum(d.label is not None for _, _, d in block.values())
        results[name] = (block, right, decided)
        print(f'  {name} block {BLOCK}: {right}/{decided} correct (held out; refit on {used} trials with {how})')
    verdicts = results['1209'][0]

    meta = json.loads((args.session / 'session.json').read_text(encoding='utf-8-sig'))
    origin = float(meta['clock_origin_host_unix_s'])
    events = read_rows(args.session / 'events.csv')
    frames = read_rows(args.session / 'participant_frames.csv')
    frame_host = np.array([float(row['host_unix_s']) for row in frames])
    frame_pts = np.array([float(row['video_pts_s']) for row in frames])
    print('Reading EEG ...')
    samples, bad, host = load_eeg(args.session)

    args.out.mkdir(parents=True, exist_ok=True)
    clips, spans = {}, []
    for condition, segment in CLIPS:
        rows = [row for row in events if row['segment'] == str(segment)]
        when = {}
        for row in rows:
            if row['trial']:
                when.setdefault(int(row['trial']), {}).setdefault(row['event'], row)
        end_row = next(row for row in rows if row['event'] == 'condition_end')
        first_matrix = float(when[1]['matrix']['host_unix_s'])
        start = first_matrix - LEAD_S
        stop = float(end_row['host_unix_s']) + TAIL_S
        duration = stop - start

        eeg, first_sample, slope, intercept = display_eeg(samples, bad, host, start - HISTORY_S, stop)
        clock = lambda sample: intercept + slope * sample - start          # EEG sample -> clip seconds
        spans.append(eeg)

        trials = []
        numbers = sorted(when)
        for number in numbers:
            phase = when[number]
            at = lambda event: None if event not in phase else round(float(phase[event]['host_unix_s']) - start, 3)
            trial, features, decision = verdicts[segment, number]
            problem = phase['matrix']
            trials.append({
                'n': number,
                'matrix': at('matrix'), 'choice': at('choice'), 'voice': at('audio_start'), 'fixation': at('matrix_fixation'),
                'verdict': round(clock(decision.end_sample), 3),
                'label': decision.label, 'score': None if decision.score is None else round(decision.score, 3),
                'features': None if features is None else [None if not np.isfinite(v) else round(float(v), 4) for v in features],
                'problem': {key: int(problem[key]) for key in ('a', 'b', 'c', 'd', 'det', 'opt1', 'opt2', 'correct_key')},
                'truth': trial.condition,
            })
        for current, following in zip(trials, trials[1:] + [None]):
            current['end'] = following['matrix'] if following else round(stop - start - TAIL_S, 3)

        name = f'1209_b{BLOCK}_{condition}'
        video_start = float(np.interp(start, frame_host, frame_pts))
        print(f'Cutting {name}.mp4: {duration:.2f} s from camera {video_start:.3f} s, audio {start - origin:.3f} s')
        cut_clip(ffmpeg, args.out / f'{name}.mp4', args.media / 'participant.mp4', video_start,
                 args.media / 'task_audio.wav', start - origin, duration)
        if condition == 'D':
            expected = [float(when[n]['audio_start']['host_unix_s']) - origin for n in numbers]
            for n, (want, got) in enumerate(zip(expected, voice_onsets(args.media / 'task_audio.wav', expected)), 1):
                note = 'not found' if got is None else f'{(got - want) * 1000:+.0f} ms'
                print(f'  voice {n}: logged {want:.3f} s, heard {note}')

        clips[condition] = {
            'video': f'session/{name}.mp4',
            'duration': round(duration, 3),
            'eeg': {'t0': round(clock(first_sample), 4), 'dt': round(slope * STEP, 7), 'unit': UNIT,
                    'data': [encode(eeg[:, channel]) for channel in range(eeg.shape[1])]},
            'trials': trials,
        }

    both = np.concatenate(spans)
    for clip in clips.values():         # one display scale per channel, shared by C and D
        clip['eeg']['span'] = [round(float(np.nanpercentile(np.abs(both[:, channel]), 98) * 1.15), 1)
                               for channel in range(both.shape[1])]

    payload = {
        'meta': {
            'date': '2026-12-09', 'block': BLOCK, 'channels': list(cdc.CHANNELS),
            'model': 'C/D 분류 후보 (cd_final_candidate): 선택지 전후 Fz 델타·알파, PO7 고베타 변화 → 로지스틱 회귀',
            'training': f'두 날짜의 1–3블록 {used}시행으로 학습, 4번 블록은 학습에 쓰지 않음',
            'fit': how,
            'heldout': {name: [right, decided] for name, (_, right, decided) in results.items()},
            'window': {'pre': [cdc.PRE[0] / FS, cdc.PRE[1] / FS], 'post': [cdc.POST[0] / FS, cdc.POST[1] / FS]},
        },
        'clips': clips,
    }
    script = args.out / f'1209_b{BLOCK}.js'
    script.write_text('/* Generated by demo/tools/build_session.py. Do not edit; do not commit. */\n'
                      'window.SESSION = ' + json.dumps(payload, ensure_ascii=False, separators=(',', ':')) + ';\n',
                      encoding='utf-8')
    for condition, clip in clips.items():
        print(f'{condition}: ' + '  '.join(f"{t['n']}:{t['label'] or '-'}({t['score']:+.2f}) at {t['verdict']:.2f}s"
                                           if t['score'] is not None else f"{t['n']}:-" for t in clip['trials']))
    print(f'Wrote {shown(script)} ({script.stat().st_size // 1024} KB) and two clips in {shown(args.out)}/')


if __name__ == '__main__':
    main()
