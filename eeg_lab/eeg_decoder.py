"""Offline EEG decoding GUI for Unicorn CSV and Shin Dataset A recordings."""

import csv
import json
import math
from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
from itertools import permutations
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np
from PySide6 import QtCore, QtWidgets
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from scipy import io, signal
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .eeg_experiment import CONDITIONS, FS, UNICORN_CHANNELS, condition_names, read_timeline
from . import four_condition as four

SHIN_CHANNELS = ('AFz', 'C3', 'Cz', 'C4', 'Pz', 'O1', 'POz', 'O2')
BACKGROUND = '#0f1821'
PANEL = '#14212c'
FIELD = '#1c2c39'
BORDER = '#2b3b49'
INK = '#e5edf4'
MUTED = '#9dafbf'
REST_COLOR = '#54dfca'
TASK_COLOR = '#ffc38b'
CONFUSION_COLORS = LinearSegmentedColormap.from_list('unicorn_teal', (FIELD, '#315d68', '#63dfc7'))
FIELDS = (
    ('low', 'Band-pass low (Hz)', '0.5'),
    ('high', 'Band-pass high (Hz)', '30'),
    ('notch', 'Notch (Hz, 0 off)', '60'),
    ('window', 'Window length (s)', '4'),
    ('welch', 'Welch segment (s)', '2'),
    ('overlap', 'Welch overlap (%)', '50'),
    ('theta_low', 'Theta low (Hz)', '4'),
    ('theta_high', 'Theta high (Hz)', '8'),
    ('alpha_low', 'Alpha low (Hz)', '8'),
    ('alpha_high', 'Alpha high (Hz)', '12'),
    ('peak', 'Max. peak-to-peak (µV)', '200'),
    ('flat', 'Min. peak-to-peak (µV)', '0.5'),
)


def style_plot(axis):
    axis.set_facecolor(PANEL)
    axis.tick_params(axis='both', which='both', colors=MUTED)
    axis.xaxis.label.set_color(MUTED)
    axis.yaxis.label.set_color(MUTED)
    axis.title.set_color(INK)
    for spine in axis.spines.values():
        spine.set_color(BORDER)


def style_legend(axis):
    axis.legend(loc='upper right', fontsize=8, facecolor=PANEL, edgecolor=BORDER, labelcolor=INK)


@dataclass(frozen=True)
class Interval:
    block: int
    label: int
    start: int
    end: int
    trim_start: float
    trim_end: float
    cue_start: int | None = None


@dataclass(frozen=True)
class Recording:
    samples: np.ndarray
    bad: np.ndarray
    fs: int
    intervals: list[Interval]
    test_block: int
    channels: tuple[str, ...]
    source: str
    labels: tuple[str, ...] = CONDITIONS
    partial: bool = False
    four_session: 'FourSession | None' = None
    comparison: str | None = None
    standalone_window: float | None = None


@dataclass(frozen=True)
class FourSegment:
    id: int
    block: int
    cond: str
    start: int
    end: int
    cue: int
    complete: bool


@dataclass(frozen=True)
class FourWindow:
    start: int | None
    end: int | None
    reason: str


@dataclass(frozen=True)
class FourSession:
    folder: Path
    window: float
    trial_seconds: int
    orders: tuple[str, ...]
    segments: dict[int, FourSegment]
    manifest: dict[tuple[str, int, int], FourWindow]

    @property
    def blocks_per_split(self):
        return len(self.orders) // 2

    @property
    def permutation_count(self):
        return math.perm(len(four.ORDERS), self.blocks_per_split)

    def test_slots(self, comparison=None):
        first = self.blocks_per_split * len(four.LABELS) + 1
        return tuple(slot for slot, cond in enumerate(''.join(self.orders[self.blocks_per_split:]), first)
                     if comparison is None or cond in comparison)

    def covers_test(self, comparison=None):
        return all(slot in self.segments and self.segments[slot].complete for slot in self.test_slots(comparison))


def select_comparison(recording, comparison):
    classes = comparison.split('–')
    intervals = [Interval(segment.block, classes.index(segment.cond), segment.start, segment.end, 0, 0, segment.cue)
                 for segment in recording.four_session.segments.values() if segment.cond in classes]
    return replace(recording, intervals=intervals, comparison=comparison,
                   labels=tuple(f'{code} · {four.LABELS[code]}' for code in classes))


def load_four_recording(eeg_path, interval_path, samples, bad, metadata):
    window, trial_seconds = float(metadata['L']), int(metadata['T'])
    four.check_timing(window, trial_seconds)
    orders = tuple(metadata['block_orders'])
    blocks_per_split = len(orders) // 2
    if (len(orders) not in four.RECORDED_BLOCK_COUNTS or any(order not in four.ORDERS for order in orders)
            or len(set(orders[:blocks_per_split])) != blocks_per_split
            or len(set(orders[blocks_per_split:])) != blocks_per_split):
        raise ValueError('Invalid four-condition block assignment.')
    fs = int(metadata.get('sampling_hz', FS))
    if fs != FS:
        raise ValueError('Four-condition sessions must be recorded at 250 Hz.')
    segments = {}
    slots = ''.join(orders)
    if interval_path.is_file():
        with interval_path.open(encoding='utf-8-sig', newline='') as file:
            for row in csv.DictReader(file):
                segment = FourSegment(int(row['segment']), int(row['block']), row['cond'], int(row['start_sample']),
                                      int(row['end_sample']), int(row['cue_sample']), row['complete'] == '1')
                if (segment.id in segments or not 1 <= segment.id <= len(slots) or segment.cond != slots[segment.id - 1]
                        or segment.block != (segment.id - 1) // 4 + 1
                        or four.split_for(segment.block, blocks_per_split) != row['split']
                        or not 0 <= segment.cue <= segment.start < segment.end <= len(samples)):
                    raise ValueError('Invalid four-condition EEG segment or split.')
                segments[segment.id] = segment
    segments = dict(sorted(segments.items()))
    ordered = list(segments.values())
    if any(left.end > right.start or left.end > right.cue
           for left, right in zip(ordered, ordered[1:])):
        raise ValueError('Four-condition segments or their cue intervals overlap.')

    manifest_path = eeg_path.with_name('windows_manifest.csv')
    manifest = {}
    with manifest_path.open(encoding='utf-8-sig', newline='') as file:
        for row in csv.DictReader(file):
            comparison, slot, trial = row['comparison'], int(row['segment']), int(row['trial'])
            key = comparison, slot, trial
            if (key in manifest or comparison not in four.COMPARISONS or not 1 <= slot <= len(slots)
                    or row['cond'] != slots[slot - 1] or row['cond'] not in comparison
                    or int(row['block']) != (slot - 1) // 4 + 1
                    or row['split'] != four.split_for(int(row['block']), blocks_per_split)
                    or float(row['L']) != window):
                raise ValueError('Invalid four-condition window manifest.')
            offsets = four.window_offsets(comparison, trial_seconds)
            if not 1 <= trial <= len(offsets) or float(row['onset_s']) != offsets[trial - 1]:
                raise ValueError('Invalid trial or onset in the window manifest.')
            start, end = (int(row[field]) if row[field] else None for field in ('start_sample', 'end_sample'))
            declared_good = row['valid'] == '1'
            reason = '' if declared_good else row['reason'] or 'not_recorded'
            segment = segments.get(slot)
            if declared_good and (segment is None or start is None or end is None
                                  or not segment.start <= start < end <= segment.end
                                  or end - start != round(window * fs)):
                raise ValueError('A valid manifest window falls outside its recording or has the wrong length.')
            manifest[key] = FourWindow(start, end, reason)
    expected = len(orders) * len(four.COMPARISONS) * 2 * (four.CONDITION_SECONDS // trial_seconds)
    if len(manifest) != expected:
        raise ValueError('The four-condition window manifest is missing planned rows.')
    session = FourSession(eeg_path.parent, window, trial_seconds, orders, segments, manifest)
    base = Recording(samples, bad, fs, [], 0, UNICORN_CHANNELS, eeg_path.parent.name,
                     partial=metadata.get('complete') is not True, four_session=session)
    return select_comparison(base, four.COMPARISONS[0])


def normalize(name):
    name = ''.join(name.casefold().split()).replace('_', '')
    return name.removesuffix('(uv)').removesuffix('(μv)')


def read_eeg_csv(path):
    channel_names = tuple(map(normalize, UNICORN_CHANNELS))
    numbered_names = tuple(f'eeg{i}' for i in range(1, 9))
    with path.open(encoding='utf-8-sig', newline='') as file:
        reader = csv.reader(file)
        for _, row in zip(range(32), reader):
            names = list(map(normalize, row))
            if set(channel_names).issubset(names):
                indices = [names.index(name) for name in channel_names]
                break
            if set(numbered_names).issubset(names):
                indices = [names.index(name) for name in numbered_names]
                break
        else:
            raise ValueError('EEG CSV에서 8채널 이름 또는 EEG 1~EEG 8 헤더를 찾을 수 없습니다.')

        bad_index = names.index('bad') if 'bad' in names else None
        valid_index = names.index('valid') if 'valid' in names else None
        rows, marked = [], []
        for row in reader:
            if not row:
                continue
            try:
                values = [float(row[i]) if row[i].strip() else np.nan for i in indices]
                flag = int(row[bad_index]) if bad_index is not None else 0
                if flag not in (0, 1):
                    raise ValueError
                if valid_index is not None:
                    flag = flag or not row[valid_index].strip() or float(row[valid_index]) != 1
            except (IndexError, ValueError) as exc:
                raise ValueError(f'EEG CSV {reader.line_num}행의 값 또는 bad 표시를 확인하세요.') from exc
            rows.append(values)
            marked.append(flag)

    if not rows:
        raise ValueError('EEG CSV에 샘플이 없습니다.')
    samples = np.asarray(rows)
    bad = np.asarray(marked, dtype=bool) | ~np.isfinite(samples).all(axis=1)
    return samples, bad


def validate_intervals(intervals, sample_count):
    ordered = sorted(intervals, key=lambda interval: interval.start)
    previous_end = 0
    for interval in ordered:
        if not 0 <= interval.start < interval.end <= sample_count:
            raise ValueError(f'블록 {interval.block}의 구간이 EEG 기록 범위를 벗어납니다.')
        if interval.start < previous_end:
            raise ValueError(f'블록 {interval.block}의 구간이 다른 구간과 겹칩니다.')
        previous_end = interval.end
    return ordered


def load_csv_recording(eeg_path, interval_path):
    fs = FS
    samples, bad = read_eeg_csv(eeg_path)
    metadata = eeg_path.with_name('session.json')
    partial = None
    if eeg_path.name == 'eeg.csv' and interval_path == eeg_path.with_name('segments.csv') and metadata.is_file():
        session = json.loads(metadata.read_text(encoding='utf-8'))
        if isinstance(session, dict) and session.get('preset') == 'four_condition':
            return load_four_recording(eeg_path, interval_path, samples, bad, session)
        if isinstance(session, dict) and session.get('preset') == 'standalone_condition':
            return load_standalone_recording(eeg_path, interval_path, samples, bad, session)
        if isinstance(session, dict) and session.get('complete') is False:
            partial = session
    if partial is None:
        timeline, test_block = read_timeline(interval_path)
        labels = condition_names(item.condition for item in timeline)
    else:
        test_block, names = partial.get('test_block'), partial.get('conditions')
        if type(test_block) is not int or test_block < 1 or not isinstance(names, list) or len(names) != 2:
            raise ValueError('The partial session is missing its planned conditions or evaluation block.')
        if not all(isinstance(name, str) and name.strip() for name in names) or names[0] == names[1]:
            raise ValueError('The partial session contains invalid condition names.')
        labels = tuple(names)
        timeline, _ = read_timeline(interval_path, session_test_block=test_block) if interval_path.is_file() else ([], test_block)
    intervals = []
    for item in timeline:
        if item.end > (len(samples) + 0.5) / fs:
            raise ValueError(f'Block {item.block} ends after the EEG recording.')
        intervals.append(Interval(item.block, labels.index(item.condition), round(item.start * fs),
                                  round(item.end * fs), *item.trims))
    intervals = validate_intervals(intervals, len(samples))
    return Recording(samples, bad, fs, intervals, test_block, UNICORN_CHANNELS, eeg_path.name, labels,
                     partial is not None)


def load_standalone_recording(eeg_path, interval_path, samples, bad, session):
    cond = session['cond']
    window = float(session['L'])
    if cond not in four.LABELS or not np.isfinite(window) or window < 2:
        raise ValueError('Invalid standalone condition or EEG window.')
    fs = int(session.get('sampling_hz', FS))
    if fs != FS:
        raise ValueError('Standalone sessions must be recorded at 250 Hz.')
    intervals = []
    with interval_path.open(encoding='utf-8-sig', newline='') as file:
        for row in csv.DictReader(file):
            start, end, cue = (int(row[field]) for field in ('start_sample', 'end_sample', 'cue_sample'))
            if row['cond'] != cond or row['split'] != 'recording' or not 0 <= cue <= start:
                raise ValueError('Invalid standalone EEG interval.')
            intervals.append(Interval(int(row['block']), 0, start, end, 0, 0, cue))
    intervals = validate_intervals(intervals, len(samples))
    return Recording(samples, bad, fs, intervals, 0, UNICORN_CHANNELS, eeg_path.parent.name,
                     (f'{cond} · {four.LABELS[cond]}',), partial=session.get('complete') is not True,
                     standalone_window=window)


def load_shin_recording(eeg_path):
    """Load one participant's Dataset A from the authors' MATLAB release."""
    with ExitStack() as stack:
        source = eeg_path.parent.name
        eeg_file, markers_file = eeg_path, eeg_path.with_name('mrk_nback.mat')
        if eeg_path.suffix.lower() == '.zip':
            source = eeg_path.stem
            archive = stack.enter_context(ZipFile(eeg_path))
            members = {Path(name).name: name for name in archive.namelist()}
            if not {'cnt_nback.mat', 'mrk_nback.mat'} <= members.keys():
                raise ValueError('Shin EEG ZIP에 cnt_nback.mat과 mrk_nback.mat이 필요합니다.')
            eeg_file = stack.enter_context(archive.open(members['cnt_nback.mat']))
            markers_file = stack.enter_context(archive.open(members['mrk_nback.mat']))
        eeg = io.loadmat(eeg_file, simplify_cells=True, variable_names=['cnt_nback'])['cnt_nback']
        markers = io.loadmat(markers_file, simplify_cells=True, variable_names=['mrk_nback'])['mrk_nback']
    channels = [str(name).strip().casefold() for name in eeg['clab']]
    indices = [channels.index(name.casefold()) for name in SHIN_CHANNELS]
    samples = np.asarray(eeg['x'], dtype=float)[:, indices]
    fs = int(eeg['fs'])
    times = np.asarray(markers['time']).ravel() / 1000
    codes = np.asarray(markers['event']['desc']).ravel()
    if times.size != codes.size:
        raise ValueError('Shin 마커의 시각과 이벤트 코드 개수가 일치하지 않습니다.')
    order = np.argsort(times, kind='stable')
    times, codes = times[order], codes[order]
    series = np.flatnonzero(np.isin(codes, (112, 128, 144)))
    if len(series) != 27:
        raise ValueError(f'Shin Dataset A에서 과제 시작 마커 27개가 필요합니다. 찾은 마커 {len(series)}개.')
    series_codes = codes[series].reshape(3, 9)
    if not np.all(np.stack([(series_codes == code).sum(axis=1) for code in (112, 128, 144)]) == 3):
        raise ValueError('Shin Dataset A의 각 세션에 0-back, 2-back, 3-back 시리즈가 세 개씩 필요합니다.')

    intervals = []
    for ordinal, marker in enumerate(series):
        if codes[marker] != 144:
            continue
        block = ordinal // 9 + 1
        following = series[ordinal + 1] if ordinal + 1 < len(series) else len(times)
        trial_rows = slice(marker + 1, following)
        stimuli = times[trial_rows][np.isin(codes[trial_rows], (80, 96))]
        if len(stimuli) != 20:
            raise ValueError(f'Shin 시리즈 {ordinal + 1}의 3-back 자극 마커는 20개여야 합니다.')
        # Use recorded stimulus times. VP001's actual cadence is around 2.22 s.
        task_end = stimuli[-1] + np.median(np.diff(stimuli))
        midpoint = (stimuli[0] + task_end) / 2
        rest_start = task_end + 1  # One-second STOP display.
        rest_limit = times[following] - 2 if following < len(times) else len(samples) / fs
        rest_end = min(rest_start + 20, rest_limit, len(samples) / fs)
        for label, start, end in ((1, midpoint - 10, midpoint + 10), (0, rest_start, rest_end)):
            intervals.append(Interval(block, label, round(start * fs), round(end * fs), 4, 4))

    intervals = validate_intervals(intervals, len(samples))
    bad = ~np.isfinite(samples).all(axis=1)
    return Recording(samples, bad, fs, intervals, 3, SHIN_CHANNELS, f'Shin · {source}')


def make_demo_recording():
    """Generate one labeled 250 Hz session with deliberately injected artifacts."""
    fs = 250
    rng = np.random.default_rng(177)
    intervals = []
    for block in range(1, 5):
        for label in ((0, 1) if block % 2 else (1, 0)):
            start = len(intervals) * 60 * fs
            intervals.append(Interval(block, label, start, start + 60 * fs, 8, 4))
    labels = rng.permutation([0, 0, 0, 0, 1, 1, 1, 1])
    for index, label in enumerate(labels):
        start = (480 + 30 * index) * fs
        intervals.append(Interval(5, int(label), start, start + 30 * fs, 8, 6))

    samples = np.empty((intervals[-1].end, len(UNICORN_CHANNELS)))
    for interval in intervals:
        time = np.arange(interval.end - interval.start)[:, None] / fs
        phases = rng.uniform(0, 2 * np.pi, size=(2, samples.shape[1]))
        theta = rng.uniform(2, 5, samples.shape[1]) + 3 * interval.label
        alpha = rng.uniform(3, 7, samples.shape[1]) + 4 * (1 - interval.label)
        samples[interval.start:interval.end] = (
            theta * np.sin(2 * np.pi * 6 * time + phases[0])
            + alpha * np.sin(2 * np.pi * 10 * time + phases[1])
            + 4 * np.sin(2 * np.pi * 60 * time)
            + rng.normal(0, 3, (time.size, samples.shape[1]))
        )
    samples[18 * fs, 0] = 600
    samples[111 * fs:117 * fs, 2] = 0
    bad = np.zeros(len(samples), dtype=bool)
    bad[501 * fs:502 * fs] = True
    return Recording(samples, bad, fs, intervals, 5, UNICORN_CHANNELS, 'Synthetic EEG demo')


@dataclass(frozen=True)
class Settings:
    low: float
    high: float
    notch: float
    window: float
    welch: float
    overlap: float
    theta_low: float
    theta_high: float
    alpha_low: float
    alpha_high: float
    peak: float
    flat: float
    shrinkage: str | float


def eeg_filter(low, high, notch, fs):
    if not 0 < low < high < fs / 2 or not 0 <= notch < fs / 2:
        raise ValueError(f'필터 주파수 범위를 확인하세요. 나이퀴스트 주파수는 {fs / 2:g} Hz입니다.')
    sos = signal.butter(4, (low, high), fs=fs, btype='bandpass', output='sos')
    if notch:
        b, a = signal.iirnotch(notch, Q=30, fs=fs)
        sos = np.vstack((signal.tf2sos(b, a), sos))
    return sos, 3 * (2 * len(sos) + 1)


def welch_psd(samples, fs, size, overlap):
    return signal.welch(samples, fs=fs, window='hamming', nperseg=size, noverlap=overlap,
                        nfft=size, detrend='constant', axis=-1, scaling='density', average='mean')


def analysis_parameters(settings, fs, max_duration):
    if not all(np.isfinite(getattr(settings, key)) for key, _, _ in FIELDS):
        raise ValueError('설정값은 유한한 숫자여야 합니다.')
    sos, padlen = eeg_filter(settings.low, settings.high, settings.notch, fs)
    if not (settings.low <= settings.theta_low < settings.theta_high
            <= settings.alpha_low < settings.alpha_high <= settings.high):
        raise ValueError('Theta와 alpha의 주파수 범위는 겹치지 않고 대역통과 범위 안에 있어야 합니다.')
    if not 0 < settings.welch <= settings.window or not 0 <= settings.overlap < 100:
        raise ValueError('Welch 구간은 분석 구간 이하여야 하며 중첩은 0% 이상 100% 미만입니다.')
    if settings.window > max_duration:
        raise ValueError(f'앞뒤를 잘라낸 뒤 사용할 수 있는 가장 긴 구간은 {max(0, max_duration):g}초입니다.')
    if not (0 <= settings.flat and (settings.peak == 0 or settings.peak > settings.flat)):
        raise ValueError('진폭 한계를 확인하세요. 0으로 설정하면 해당 한계를 끕니다.')
    if settings.shrinkage != 'auto' and not 0 <= settings.shrinkage <= 1:
        raise ValueError('LDA shrinkage는 auto 또는 0~1이어야 합니다.')

    window = round(settings.window * fs)
    welch_size = round(settings.welch * fs)
    if welch_size < 2:
        raise ValueError('Welch 구간에는 샘플이 최소 2개 필요합니다.')
    overlap = int(welch_size * settings.overlap / 100)
    frequencies = np.fft.rfftfreq(welch_size, 1 / fs)
    theta = (settings.theta_low <= frequencies) & (frequencies < settings.theta_high)
    alpha = (settings.alpha_low <= frequencies) & (frequencies < settings.alpha_high)
    if not theta.any() or not alpha.any():
        raise ValueError('각 대역에 주파수 빈이 있도록 Welch 구간을 늘리거나 대역을 조정하세요.')

    if window <= padlen:
        raise ValueError('필터를 적용할 수 있도록 분석 구간을 늘리세요.')
    return window, welch_size, overlap, theta, alpha, sos, padlen


@dataclass(frozen=True)
class Windows:
    features: np.ndarray
    labels: np.ndarray
    blocks: np.ndarray
    starts: np.ndarray
    rejected: np.ndarray
    duration: float
    frequencies: np.ndarray
    spectra: np.ndarray
    segments: np.ndarray | None = None
    exclusions: tuple[dict, ...] = ()


def spectral_features(chunks, fs, welch_size, overlap, theta, alpha):
    frequencies, spectra = welch_psd(chunks, fs, welch_size, overlap)
    power = np.stack((spectra[..., theta].sum(axis=-1), spectra[..., alpha].sum(axis=-1)), axis=-1)
    power *= frequencies[1] - frequencies[0]
    features = np.log10(np.maximum(power, np.finfo(float).tiny)).reshape(len(chunks), -1)
    return frequencies, spectra, features


def window_quality(settings, raw, bad):
    if bad.any():
        return 'marked_samples'
    amplitude = np.ptp(raw, axis=0)
    if settings.peak > 0 and np.any(amplitude > settings.peak):
        return 'peak_to_peak_high'
    if settings.flat > 0 and np.any(amplitude < settings.flat):
        return 'peak_to_peak_low'
    return ''


def causal_eeg(sos, series):
    first = np.asarray(series[0]).reshape(1, 1, -1)
    initial = signal.sosfilt_zi(sos)[:, :, None] * first
    return signal.sosfilt(sos, series, axis=0, zi=initial)[0]


def extract_four_windows(recording, settings, *, final=False, all_slots=False):
    session, fs = recording.four_session, recording.fs
    comparison = recording.comparison
    classes = comparison.split('–')
    if settings.window != session.window:
        raise ValueError('The window length is fixed by the recorded four-condition protocol.')
    window, size, overlap, theta, alpha, sos, _ = analysis_parameters(settings, fs, session.window)
    offsets = four.window_offsets(comparison, session.trial_seconds)
    features, labels, blocks, starts, spectra, slots, exclusions = [], [], [], [], [], [], []
    rejects = np.zeros(2, dtype=int)
    test_slots = set(session.test_slots())
    for slot, cond in enumerate(''.join(session.orders), 1):
        block = (slot - 1) // 4 + 1
        chosen = cond in classes
        if (slot in test_slots) != final or not (chosen or all_slots):
            continue
        label = classes.index(cond) if chosen else -1
        segment = session.segments.get(slot)
        if segment is not None:
            raw = recording.samples[segment.cue:segment.end]
            bad = recording.bad[segment.cue:segment.end].copy()
        kept = []
        for trial, offset in enumerate(offsets, 1):
            saved = session.manifest.get((comparison, slot, trial))
            if saved is None and all_slots:
                # Alternative schedules use the same within-segment grid on all four slots.
                # The matched manifest, when present, preserves timing and procedural QC.
                for other in four.COMPARISONS:
                    if four.window_offsets(other, session.trial_seconds) == offsets:
                        saved = session.manifest.get((other, slot, trial))
                        if saved is not None:
                            break
            if saved is not None:
                start, end, reason = saved.start, saved.end, saved.reason
            elif segment is not None:
                start = segment.start + round(offset * fs)
                end, reason = start + window, ''
            else:
                start, end, reason = None, None, 'not_recorded'
            bounded = segment is not None and start is not None and end is not None and segment.start <= start < end <= segment.end
            if not reason:
                if bounded:
                    left, right = start - segment.cue, end - segment.cue
                    reason = window_quality(settings, raw[left:right], bad[left:right])
                    if reason in ('peak_to_peak_high', 'peak_to_peak_low'):
                        bad[left:right] = True
                else:
                    reason = 'incomplete_or_short_window'
            if reason:
                if chosen:
                    rejects[label] += 1
                    exclusions.append(dict(block=block, segment=slot, cond=cond, trial=trial, reason=reason))
            else:
                kept.append(start)
        if not kept:
            continue
        # Trim after filtering, so each window can see the cue and earlier clean samples.
        # Reset after a gap. No samples after a window influence its feature values.
        edges = np.flatnonzero(np.diff(bad, prepend=True, append=True))
        for left, right in zip(edges[::2], edges[1::2]):
            first = segment.cue + left
            local = [start - first for start in kept if first <= start and start + window <= segment.cue + right]
            if not local:
                continue
            filtered = causal_eeg(sos, raw[left:right])
            chunks = np.stack([filtered[start:start + window].T for start in local])
            frequencies, psd, values = spectral_features(chunks, fs, size, overlap, theta, alpha)
            features.extend(values)
            spectra.extend(psd)
            labels.extend([label] * len(local))
            blocks.extend([block] * len(local))
            starts.extend((first + start) / fs for start in local)
            slots.extend([slot] * len(local))
    if not features:
        split = 'evaluation' if final else 'training'
        raise ValueError(f'No usable {split} windows · {rejects.sum()} excluded.')
    return Windows(np.asarray(features), np.asarray(labels), np.asarray(blocks), np.asarray(starts), rejects,
                   window / fs, frequencies, np.asarray(spectra), np.asarray(slots), tuple(exclusions))


def final_pair(all_windows):
    selected = all_windows.labels >= 0
    if np.unique(all_windows.labels[selected]).size != 2:
        raise ValueError('Final evaluation needs usable windows from both conditions.')
    return replace(all_windows, features=all_windows.features[selected], labels=all_windows.labels[selected],
                   blocks=all_windows.blocks[selected], starts=all_windows.starts[selected],
                   spectra=all_windows.spectra[selected], segments=all_windows.segments[selected])


def test_randomization(recording, windows, predicted, observed):
    session = recording.four_session
    test_slots = session.test_slots()
    if not session.covers_test() or set(windows.segments.tolist()) != set(test_slots):
        return None
    classes = recording.comparison.split('–')
    scores = []
    for alternative in permutations(four.ORDERS, session.blocks_per_split):
        conds = ''.join(alternative)
        mapping = {slot: classes.index(cond) if cond in classes else -1 for slot, cond in zip(test_slots, conds)}
        labels = np.asarray([mapping[slot] for slot in windows.segments])
        use = labels >= 0
        cm = confusion_matrix(labels[use], predicted[use], labels=[0, 1])
        scores.append(np.mean(cm.diagonal() / cm.sum(axis=1)))
    return sum(score >= observed - 1e-12 for score in scores) / len(scores)


def extract_windows(recording, settings, *, final=False):
    if recording.four_session:
        return extract_four_windows(recording, settings, final=final)
    fs = recording.fs
    intervals = [interval for interval in recording.intervals if (interval.block == recording.test_block) == final]
    if not intervals:
        raise ValueError('No evaluation intervals were recorded.' if final else 'No labeled training intervals were recorded.')
    max_duration = max((interval.end - interval.start - round(interval.trim_start * fs)
                        - round(interval.trim_end * fs)) / fs for interval in intervals)
    window, welch_size, overlap, theta, alpha, sos, padlen = analysis_parameters(settings, fs, max_duration)
    features, labels, blocks, starts, spectra = [], [], [], [], []
    rejected = np.zeros(2, dtype=int)
    for interval in intervals:
        raw = recording.samples[interval.start:interval.end]
        bad = recording.bad[interval.start:interval.end].copy()
        first = round(interval.trim_start * fs)
        last = len(raw) - round(interval.trim_end * fs)
        kept = []
        for start in range(first, last - window + 1, window):
            end = start + window
            reason = window_quality(settings, raw[start:end], bad[start:end])
            if reason:
                if reason != 'marked_samples':
                    bad[start:end] = True
                rejected[interval.label] += 1
            else:
                kept.append(start)

        # Filter each clean stretch independently, including its usable margins.
        # The window grid stays anchored to the beginning of the condition.
        edges = np.flatnonzero(np.diff(bad, prepend=True, append=True))
        for left, right in zip(edges[::2], edges[1::2]):
            local = [start - left for start in kept if left <= start and start + window <= right]
            if not local:
                continue
            filtered = signal.sosfiltfilt(sos, raw[left:right], axis=0, padlen=padlen)
            chunks = np.stack([filtered[start:start + window].T for start in local])
            freqs, psd, values = spectral_features(chunks, fs, welch_size, overlap, theta, alpha)
            features.extend(values)
            spectra.extend(psd)
            labels.extend([interval.label] * len(local))
            blocks.extend([interval.block] * len(local))
            starts.extend((interval.start + left + start) / fs for start in local)

    if not features:
        kind = '최종 평가' if final else '학습'
        raise ValueError(f'{kind}에 사용할 구간이 없습니다. 잘라내기 후 길이와 잡음 한계를 확인하세요. 제외 {rejected.sum()}개.')
    return Windows(np.asarray(features), np.asarray(labels), np.asarray(blocks),
                   np.asarray(starts), rejected, window / fs, freqs, np.asarray(spectra))


def decoder(settings):
    return make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver='lsqr', shrinkage=settings.shrinkage))


def validate_model(recording, settings, training):
    if recording.four_session:
        expected = set(range(1, recording.four_session.blocks_per_split + 1))
        if any(np.unique(training.labels[training.blocks == block]).size != 2 for block in expected):
            raise ValueError(f'Each of the {len(expected)} training blocks needs a usable window from both conditions.')
    else:
        expected = {interval.block for interval in recording.intervals} - {recording.test_block}
    if len(expected) < 2:
        raise ValueError('Cross-validation needs at least two recorded training blocks.')
    if set(training.blocks) != expected:
        raise ValueError('유효한 분석 구간이 하나도 없는 학습 블록이 있습니다.')
    for block in expected:
        labels = training.labels[training.blocks != block]
        if len(labels) < 3 or np.unique(labels).size != 2:
            raise ValueError(f'블록 {block}을 뺀 학습 데이터에 두 조건의 유효한 구간이 충분하지 않습니다.')
    return cross_val_predict(decoder(settings), training.features, training.labels,
                             groups=training.blocks, cv=LeaveOneGroupOut())


def result_summary(windows, predicted, conditions=CONDITIONS):
    matrix = confusion_matrix(windows.labels, predicted, labels=[0, 1])
    counts = matrix.sum(axis=1)
    correct = np.trace(matrix)
    accuracy = correct / len(windows.labels)
    balanced = f'{np.mean(matrix.diagonal() / counts):.1%}' if counts.all() else 'needs both classes'
    summary = (
        f'Accuracy {accuracy:.1%} ({correct}/{len(windows.labels)})   ·   Balanced accuracy {balanced}\n'
        f'{conditions[0]}: {counts[0]} kept, {windows.rejected[0]} excluded   ·   '
        f'{conditions[1]}: {counts[1]} kept, {windows.rejected[1]} excluded'
    )
    if windows.segments is not None:
        summary += '   ·   Recall ' + ' / '.join(f'{matrix[i, i] / count:.1%}' if count else 'n/a'
                                                  for i, count in enumerate(counts))
        causes = Counter(row['reason'] for row in windows.exclusions)
        if causes:
            summary += '\nExcluded · ' + ', '.join(f'{count} {reason.replace("_", " ")}'
                                                    for reason, count in sorted(causes.items()))
    return summary


def write_four_result(recording, settings, model, training, test, predicted, scores, p_value):
    cm = confusion_matrix(test.labels, predicted, labels=[0, 1])
    counts = cm.sum(axis=1)
    recall = cm.diagonal() / counts
    lda = model.named_steps['lineardiscriminantanalysis']
    scaler = model.named_steps['standardscaler']

    def ids(windows):
        return [dict(block=int(block), segment=int(segment), start_sample=round(start * recording.fs),
                     condition=recording.labels[label])
                for block, segment, start, label in zip(windows.blocks, windows.segments, windows.starts, windows.labels)]

    prediction_rows = ids(test)
    for row, label, score in zip(prediction_rows, predicted, scores):
        row.update(prediction=recording.labels[label], lda_score=float(score))
    output = dict(comparison=recording.comparison, settings=asdict(settings), labels=recording.labels,
                  training_windows=ids(training), test_windows=prediction_rows,
                  exclusions={'train': training.exclusions, 'test': test.exclusions},
                  accuracy=float(np.trace(cm) / cm.sum()), balanced_accuracy=float(recall.mean()),
                  recall=recall.tolist(), confusion_matrix=cm.tolist(), kept_by_condition=counts.tolist(),
                  permutation_p=p_value,
                  permutation_design=(f'{recording.four_session.permutation_count} complete test schedule '
                                      'assignments under a global sharp null'),
                  feature_order=[f'{channel} {band}' for channel in recording.channels for band in ('theta', 'alpha')],
                  lda_weights=lda.coef_[0].tolist(), lda_intercept=float(lda.intercept_[0]),
                  training_mean=scaler.mean_.tolist(), training_scale=scaler.scale_.tolist())
    path = recording.four_session.folder / f'decoding_{recording.comparison.replace("–", "-")}.json'
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


class DecoderPanel(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.recording = None
        self.signal_intervals = []
        self.training = None
        self.spectra_by_start = {}
        self.legacy_settings = None
        self.frozen_settings = None
        self.recording_defaults = {'notch': '60', 'peak': '200'}
        self.validation_timer = QtCore.QTimer(self, singleShot=True, interval=300)
        self.validation_timer.timeout.connect(self.run_validation)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)

        files = QtWidgets.QHBoxLayout()
        for text, handler in (
            ('Load demo', self.open_demo), ('Open EEG CSV', self.open_csv),
            ('Open Shin EEG', self.open_shin),
        ):
            button = QtWidgets.QPushButton(text)
            button.clicked.connect(handler)
            files.addWidget(button)
        files.addStretch()
        format_button = QtWidgets.QPushButton('File format')
        format_button.clicked.connect(self.show_input_format)
        files.addWidget(format_button)
        layout.addLayout(files)

        self.source = QtWidgets.QLabel('Select a recording to inspect or decode.')
        self.source.setObjectName('muted')
        self.source.setWordWrap(True)
        layout.addWidget(self.source)

        settings = QtWidgets.QGroupBox('Analysis settings')
        settings_layout = QtWidgets.QGridLayout(settings)
        self.fields = {}
        for index, (name, label, default) in enumerate(FIELDS):
            row, column = divmod(index, 4)
            entry = QtWidgets.QLineEdit(default)
            entry.setMaximumWidth(82)
            entry.textChanged.connect(self.schedule_validation)
            self.fields[name] = entry
            settings_layout.addWidget(QtWidgets.QLabel(label), row, 2 * column)
            settings_layout.addWidget(entry, row, 2 * column + 1)
        self.shrinkage = QtWidgets.QComboBox()
        self.shrinkage.setEditable(True)
        self.shrinkage.addItems(('auto', '0', '0.1', '0.25', '0.5', '1'))
        self.shrinkage.currentTextChanged.connect(self.schedule_validation)
        settings_layout.addWidget(QtWidgets.QLabel('LDA shrinkage (auto or 0–1)'), 3, 0, 1, 2)
        settings_layout.addWidget(self.shrinkage, 3, 2, 1, 2)
        self.reset = QtWidgets.QPushButton('Reset defaults')
        self.reset.clicked.connect(self.reset_settings)
        settings_layout.addWidget(self.reset, 3, 6, 1, 2, QtCore.Qt.AlignmentFlag.AlignRight)
        self.comparison = QtWidgets.QComboBox()
        for pair in four.COMPARISONS:
            names = ' vs '.join(four.LABELS[cond] for cond in pair.split('–'))
            self.comparison.addItem(f'{pair} · {names}', pair)
        self.comparison.currentIndexChanged.connect(self.change_comparison)
        self.comparison.hide()
        settings_layout.addWidget(self.comparison, 4, 0, 1, 4)
        layout.addWidget(settings)

        self.validation = QtWidgets.QLabel('Leave-one-block-out validation')
        self.final = QtWidgets.QLabel('Run after choosing the analysis settings.')
        scores = QtWidgets.QHBoxLayout()
        for title, value in (('Cross-validation', self.validation), ('Final evaluation', self.final)):
            section = QtWidgets.QGroupBox(title)
            section_layout = QtWidgets.QVBoxLayout(section)
            value.setWordWrap(True)
            value.setMinimumHeight(2 * value.fontMetrics().lineSpacing() + 3)
            section_layout.addWidget(value)
            if value is self.final:
                self.final_button = QtWidgets.QPushButton('Run final evaluation')
                self.final_button.setEnabled(False)
                self.final_button.clicked.connect(self.run_final)
                section_layout.addWidget(self.final_button, alignment=QtCore.Qt.AlignmentFlag.AlignLeft)
            section_layout.addStretch()
            scores.addWidget(section, 1)
        layout.addLayout(scores)

        self.tabs = QtWidgets.QTabWidget()
        self.signal_tab = QtWidgets.QWidget()
        self.results_tab = QtWidgets.QWidget()
        model_tab = QtWidgets.QWidget()
        self.tabs.addTab(self.signal_tab, 'Signal && PSD')
        self.tabs.addTab(self.results_tab, 'Predictions')
        self.tabs.addTab(model_tab, 'LDA weights')
        self.setup_signal_tab()
        layout.addWidget(self.tabs, 1)

        results_layout = QtWidgets.QVBoxLayout(self.results_tab)
        self.details = QtWidgets.QLabel('Window predictions')
        results_layout.addWidget(self.details)
        headings = ('Block', 'Start (s)', 'End (s)', 'Actual', 'Predicted', 'LDA score', 'Match')
        self.table = QtWidgets.QTableWidget(0, len(headings))
        self.table.setHorizontalHeaderLabels(headings)
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().hide()
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.cellDoubleClicked.connect(self.open_selected_window)
        results_layout.addWidget(self.table)

        model_layout = QtWidgets.QVBoxLayout(model_tab)
        self.model_status = QtWidgets.QLabel()
        self.model_status.setWordWrap(True)
        model_layout.addWidget(self.model_status)
        self.model_figure = Figure(layout='constrained', facecolor=PANEL)
        self.model_canvas = FigureCanvasQTAgg(self.model_figure)
        model_layout.addWidget(self.model_canvas, 1)
        self.clear_model_plot()

    def setup_signal_tab(self):
        layout = QtWidgets.QVBoxLayout(self.signal_tab)
        controls = QtWidgets.QHBoxLayout()
        self.interval_choice = QtWidgets.QComboBox()
        self.interval_choice.setMinimumWidth(235)
        self.interval_choice.currentIndexChanged.connect(self.select_signal_interval)
        controls.addWidget(self.interval_choice)
        self.channel_choice = QtWidgets.QComboBox()
        self.channel_choice.currentIndexChanged.connect(self.draw_signal)
        controls.addWidget(self.channel_choice)
        self.offset = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.offset.setRange(0, 0)
        self.offset.valueChanged.connect(self.draw_signal)
        controls.addWidget(self.offset, 1)
        self.psd_mode = QtWidgets.QComboBox()
        self.psd_mode.addItem('Filtered PSD', True)
        self.psd_mode.addItem('Raw PSD', False)
        self.psd_mode.currentIndexChanged.connect(self.draw_signal)
        controls.addWidget(self.psd_mode)
        layout.addLayout(controls)

        self.signal_figure = Figure(layout='constrained', facecolor=PANEL)
        self.signal_axis, self.psd_axis = self.signal_figure.subplots(2, 1)
        self.signal_axis.set(ylabel='EEG (µV)')
        self.psd_axis.set(xlabel='Frequency (Hz)', ylabel='PSD (µV²/Hz)')
        for axis in (self.signal_axis, self.psd_axis):
            style_plot(axis)
        self.signal_canvas = FigureCanvasQTAgg(self.signal_figure)
        layout.addWidget(self.signal_canvas, 1)

    def preview_window(self, interval):
        try:
            seconds = float(self.fields['window'].text())
        except ValueError:
            seconds = 4
        if not np.isfinite(seconds) or seconds <= 0:
            seconds = 4
        fs = self.recording.fs
        return max(1, round(min(seconds, (interval.end - interval.start) / fs) * fs))

    def select_signal_interval(self, _index=None, *, sample=None):
        index = self.interval_choice.currentIndex()
        if self.recording is None or index < 0:
            return
        interval = self.signal_intervals[index]
        fs = self.recording.fs
        first = interval.start + round(interval.trim_start * fs) if sample is None else sample
        with QtCore.QSignalBlocker(self.offset):
            self.offset.setMaximum(interval.end - interval.start - self.preview_window(interval))
            self.offset.setValue(first - interval.start)
        self.draw_signal()

    def draw_signal(self, *_):
        interval_index = self.interval_choice.currentIndex()
        channel = self.channel_choice.currentIndex()
        if self.recording is None or interval_index < 0 or channel < 0:
            return
        recording = self.recording
        fs = recording.fs
        interval = self.signal_intervals[interval_index]
        start = interval.start + self.offset.value()
        stop = min(start + self.preview_window(interval), interval.end)
        trace = recording.samples[start:stop, channel]
        bad = recording.bad[start:stop]
        times = np.arange(start, stop) / fs

        self.signal_axis.clear()
        self.signal_axis.plot(times, np.where(np.isfinite(trace), trace, np.nan), color=REST_COLOR, linewidth=0.8)
        marked = bad & np.isfinite(trace)
        if marked.any():
            self.signal_axis.scatter(times[marked], trace[marked], color=TASK_COLOR, s=9, label='Marked samples')
            style_legend(self.signal_axis)
        self.signal_axis.set(title=f'{recording.channels[channel]} · Raw EEG', xlabel='Recording time (s)', ylabel='µV')
        style_plot(self.signal_axis)
        self.signal_axis.grid(color=BORDER, linewidth=0.7)

        self.psd_axis.clear()
        try:
            frequencies, spectrum, title = self.preview_spectrum(interval, channel, start, stop, trace)
        except ValueError as exc:
            title = str(exc)
        else:
            self.psd_axis.semilogy(frequencies, np.maximum(spectrum, np.finfo(float).tiny),
                                   color=REST_COLOR, linewidth=1.2)
        settings = self.training[0] if self.training else None
        bands = ((settings.theta_low, settings.theta_high), (settings.alpha_low, settings.alpha_high)) if settings else ((4, 8), (8, 12))
        for bounds, color, label in zip(bands, (TASK_COLOR, REST_COLOR), ('Theta', 'Alpha')):
            self.psd_axis.axvspan(*bounds, color=color, alpha=0.13, label=label)
        x_max = min(fs / 2, max(65, 1.1 * settings.high, settings.notch + 5)) if settings else min(fs / 2, 65)
        self.psd_axis.set(title=title, xlim=(0, x_max), xlabel='Frequency (Hz)', ylabel='µV²/Hz')
        style_plot(self.psd_axis)
        style_legend(self.psd_axis)
        self.psd_axis.grid(color=BORDER, linewidth=0.7)
        self.signal_canvas.draw_idle()

    def preview_spectrum(self, interval, channel, start, stop, trace):
        fs = self.recording.fs
        filtered = self.psd_mode.currentData()
        title = 'Raw Welch PSD preview'
        if filtered:
            try:
                low, high, notch = (float(self.fields[key].text()) for key in ('low', 'high', 'notch'))
                sos, padlen = eeg_filter(low, high, notch, fs)
            except ValueError:
                raise ValueError('Filtered PSD unavailable · Check the filter settings') from None
            suffix = f' · Notch {notch:g} Hz' if notch else ' · Notch off'
            if start in self.spectra_by_start:
                frequencies, spectra = self.spectra_by_start[start]
                return frequencies, spectra[channel], 'Filtered Welch PSD used for decoding' + suffix
            title = 'Filtered Welch PSD preview' + suffix
            bad = self.recording.bad
            if bad[start:stop].any():
                raise ValueError('Filtered PSD unavailable · Window contains marked samples')
            # Use the surrounding clean samples to limit filter transients at the preview edges.
            context = interval.start if interval.cue_start is None else interval.cue_start
            before = np.flatnonzero(bad[context:start])
            after = np.flatnonzero(bad[stop:interval.end])
            left = context + before[-1] + 1 if before.size else context
            causal = self.recording.four_session is not None or self.recording.standalone_window is not None
            right = stop if causal else stop + after[0] if after.size else interval.end
            if right - left <= padlen:
                raise ValueError('Filtered PSD unavailable · Too few clean samples')
            series = self.recording.samples[left:right, channel]
            if causal:
                trace = causal_eeg(sos, series[:, None])[start - left:stop - left, 0]
            else:
                trace = signal.sosfiltfilt(sos, series, padlen=padlen)[start - left:stop - left]
        if trace.size < 2 or not np.isfinite(trace).all():
            raise ValueError('PSD unavailable · Too few finite samples')
        try:
            welch = float(self.fields['welch'].text())
            overlap = float(self.fields['overlap'].text())
        except ValueError:
            raise ValueError('PSD unavailable · Check the Welch settings') from None
        if not np.isfinite(welch) or not 0 <= overlap < 100:
            raise ValueError('PSD unavailable · Check the Welch settings')
        size = round(min(welch, trace.size / fs) * fs)
        if size < 2:
            raise ValueError('PSD unavailable · Check the Welch settings')
        frequencies, spectrum = welch_psd(trace, fs, size, int(size * overlap / 100))
        return frequencies, spectrum, title

    def open_selected_window(self, row, _column):
        sample = self.table.item(row, 1).data(QtCore.Qt.ItemDataRole.UserRole)
        for index, interval in enumerate(self.signal_intervals):
            if interval.label >= 0 and interval.start <= sample < interval.end:
                with QtCore.QSignalBlocker(self.interval_choice):
                    self.interval_choice.setCurrentIndex(index)
                self.select_signal_interval(sample=sample)
                self.tabs.setCurrentWidget(self.signal_tab)
                return

    def clear_model_plot(self):
        self.model_status.setText('Run final evaluation to see the fitted weights, intercept and confusion matrix.')
        self.model_figure.clear()
        self.model_canvas.draw_idle()

    def draw_model_plot(self, model, test, predicted):
        lda = model.named_steps['lineardiscriminantanalysis']
        channels = self.recording.channels
        weights = lda.coef_.reshape(len(channels), 2).T.ravel()
        bias = float(lda.intercept_[0])
        class_zero, class_one = self.recording.labels
        self.model_status.setText(f'Score = weighted standardized features + intercept ({bias:+.4f})'
                              f'   ·   > 0: {class_one}, ≤ 0: {class_zero}')
        self.model_figure.clear()
        bar_axis, matrix_axis = self.model_figure.subplots(1, 2, width_ratios=(3, 2))
        features = [f'{channel} {band}' for band in ('Theta', 'Alpha') for channel in channels]
        values = np.append(weights, bias)
        colors = [TASK_COLOR if weight > 0 else REST_COLOR for weight in weights] + [MUTED]
        bars = bar_axis.barh(features + ['Bias'], values, color=colors)
        bar_axis.bar_label(bars, fmt='%+.3f', padding=3, fontsize=8, color=INK)
        bar_axis.axvline(0, color=MUTED, linewidth=0.8)
        bar_axis.axhline(len(channels) - 0.5, color=BORDER, linewidth=0.8)
        bar_axis.axhline(2 * len(channels) - 0.5, color=BORDER, linewidth=0.8)
        bar_axis.invert_yaxis()
        bar_axis.margins(x=0.18)
        bar_axis.set(title='LDA coefficients', xlabel='Weight per standardized feature')
        bar_axis.tick_params(axis='y', labelsize=8)
        bar_axis.set_axisbelow(True)
        bar_axis.grid(axis='x', color=BORDER, linewidth=0.7)

        matrix = confusion_matrix(test.labels, predicted, labels=[0, 1])
        matrix_max = max(1, matrix.max())
        matrix_axis.imshow(matrix, cmap=CONFUSION_COLORS, vmin=0, vmax=matrix_max)
        for row, column in np.ndindex(matrix.shape):
            value = matrix[row, column]
            color = BACKGROUND if value >= 0.75 * matrix_max else INK
            matrix_axis.text(column, row, str(value), ha='center', va='center', color=color, fontsize=14)
        matrix_axis.set(xticks=[0, 1], xticklabels=self.recording.labels, yticks=[0, 1], yticklabels=self.recording.labels,
                        title='Held-out confusion matrix', xlabel='Predicted', ylabel='Actual')
        for axis in (bar_axis, matrix_axis):
            style_plot(axis)
        self.model_canvas.draw_idle()

    def show_input_format(self):
        QtWidgets.QMessageBox.information(self, 'File format',
            'EEG CSV contains continuous 250 Hz data in µV. Use Fz,C3,Cz,C4,Pz,PO7,Oz,PO8 '
            'or EEG 1 through EEG 8 as headers. The optional bad column takes 1 for a marked sample and 0 otherwise.\n\n'
            'The segment CSV contains one row per condition interval. Times are measured from the first EEG sample.\n'
            'block,condition,start_s,end_s\n1,Rest,0,60\n1,3-back,60,120\n\n'
            'Use any two condition names and at least three blocks. The optional split column takes train or test. '
            'The highest block ID is held out if split is omitted. Optional trim_start_s and trim_end_s control the window margins.\n\n'
            'For sessions recorded by the app with one or four conditions, open the matching EEG and segment CSVs '
            'with session.json in the same folder.\n\n'
            'For Shin Dataset A, select the EEG ZIP or cnt_nback.mat with mrk_nback.mat in the same folder. '
            'Shin presets use a 50 Hz notch and a 500 µV peak-to-peak limit.')

    def open_demo(self):
        self.load_recording(make_demo_recording)

    def open_experiment_recording(self, folder, window_seconds):
        opened = self.load_recording(load_csv_recording, folder / 'eeg.csv', folder / 'segments.csv')
        if opened and not self.recording.four_session and self.recording.standalone_window is None:
            self.fields['window'].setText(f'{window_seconds:g}')

    def reset_settings(self):
        for name, _, default in FIELDS:
            field = self.fields[name]
            value = self.recording_defaults.get(name, default)
            with QtCore.QSignalBlocker(field):
                field.setText(value)
        with QtCore.QSignalBlocker(self.shrinkage):
            self.shrinkage.setCurrentText('auto')
        self.schedule_validation()

    def open_csv(self):
        eeg, _ = QtWidgets.QFileDialog.getOpenFileName(self, 'Select raw EEG CSV', '', 'CSV (*.csv)')
        if eeg:
            intervals, _ = QtWidgets.QFileDialog.getOpenFileName(self, 'Select segment CSV', str(Path(eeg).parent), 'CSV (*.csv)')
            if intervals:
                self.load_recording(load_csv_recording, Path(eeg), Path(intervals))

    def open_shin(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, 'Shin Dataset A | EEG ZIP or cnt_nback.mat',
                                                        '', 'Shin EEG (*.zip *.mat)')
        if path:
            self.load_recording(load_shin_recording, Path(path))

    def load_recording(self, loader, *paths):
        try:
            recording = loader(*paths)
            settings = None
            if recording.four_session:
                lock = recording.four_session.folder / 'four_analysis_settings.json'
                if lock.is_file():
                    settings = Settings(**json.loads(lock.read_text(encoding='utf-8')))
                    if settings.window != recording.four_session.window or settings.shrinkage != 'auto':
                        raise ValueError('The saved analysis settings do not match the recorded protocol.')
                    analysis_parameters(settings, recording.fs, recording.four_session.window)
        except (OSError, ValueError, KeyError, TypeError, NotImplementedError, csv.Error, BadZipFile) as exc:
            QtWidgets.QMessageBox.critical(self, 'Could not open recording', str(exc))
            return
        self.recording = None
        condition_protocol = recording.four_session is not None or recording.standalone_window is not None
        if condition_protocol and self.legacy_settings is None:
            self.legacy_settings = ({name: field.text() for name, field in self.fields.items()},
                                    self.shrinkage.currentText(), self.recording_defaults)
        elif not condition_protocol and self.legacy_settings is not None:
            fields, shrinkage, self.recording_defaults = self.legacy_settings
            for name, value in fields.items():
                self.fields[name].setText(value)
            self.shrinkage.setCurrentText(shrinkage)
            self.legacy_settings = None
        defaults = {'notch': '50', 'peak': '500'} if recording.channels == SHIN_CHANNELS else {'notch': '60', 'peak': '200'}
        for name, value in defaults.items():
            if self.fields[name].text() == self.recording_defaults[name]:
                self.fields[name].setText(value)
        self.recording_defaults = defaults
        self.frozen_settings = settings
        self.comparison.setVisible(recording.four_session is not None)
        if recording.four_session:
            self.recording_defaults['window'] = str(recording.four_session.window)
            self.reset_settings()
            if settings is not None:
                for name, field in self.fields.items():
                    field.setText(str(getattr(settings, name)))
            with QtCore.QSignalBlocker(self.comparison):
                self.comparison.setCurrentIndex(0)
        self.set_settings_editable(recording.four_session is not None)
        if recording.standalone_window is not None:
            self.recording_defaults['window'] = str(recording.standalone_window)
            self.reset_settings()
        self.show_recording(recording)
        return True

    def set_settings_editable(self, four_session):
        for name, field in self.fields.items():
            field.setReadOnly(self.frozen_settings is not None or four_session and name == 'window')
        self.shrinkage.setEnabled(not four_session)
        self.reset.setEnabled(self.frozen_settings is None)

    def change_comparison(self):
        if self.recording and self.recording.four_session:
            self.show_recording(select_comparison(self.recording, self.comparison.currentData()))

    def show_recording(self, recording):
        self.recording = recording
        labels = ' vs '.join(recording.labels)
        source = 'Partial session  ·  ' if recording.partial else ''
        self.source.setText(f'{source}{labels}  ·  {recording.source}  ·  {recording.fs} Hz  ·  {", ".join(recording.channels)}')
        self.signal_intervals = recording.intervals
        show_full = recording.partial or recording.four_session is not None or recording.standalone_window is not None
        if show_full:
            self.signal_intervals = [Interval(0, -1, 0, len(recording.samples), 0, 0), *recording.intervals]
        self.schedule_validation()
        names = [f'{i + 1:02}  ·  Block {it.block}  ·  {recording.labels[it.label]}  ·  {it.start / recording.fs:.1f}s'
                 for i, it in enumerate(recording.intervals)]
        if show_full:
            names.insert(0, 'Full recording')
        with QtCore.QSignalBlocker(self.interval_choice), QtCore.QSignalBlocker(self.channel_choice):
            self.interval_choice.clear()
            self.interval_choice.addItems(names)
            self.channel_choice.clear()
            self.channel_choice.addItems(recording.channels)
        self.select_signal_interval()
        self.tabs.setCurrentWidget(self.signal_tab)

    def schedule_validation(self, *_):
        if self.recording is None:
            return
        self.training = None
        self.spectra_by_start.clear()
        self.final_button.setEnabled(False)
        self.validation.setText('Calculating…')
        self.final.setText('Analysis settings locked for this session.' if self.frozen_settings else
                           'Run after choosing the analysis settings.')
        self.details.setText('Window predictions')
        self.table.setRowCount(0)
        self.clear_model_plot()
        if self.recording.standalone_window is not None:
            self.validation_timer.stop()
            self.validation.setText('Single-condition recording · Signal & PSD')
            self.final.setText('Classifying conditions requires a recording with two or more conditions.')
            if 0 <= self.interval_choice.currentIndex() < len(self.signal_intervals):
                interval = self.signal_intervals[self.interval_choice.currentIndex()]
                self.select_signal_interval(sample=interval.start + self.offset.value())
            return
        self.validation_timer.start()

    def run_validation(self):
        if self.recording is None or self.recording.standalone_window is not None:
            return
        try:
            values = {key: float(field.text()) for key, field in self.fields.items()}
            shrinkage = self.shrinkage.currentText().strip().lower()
            settings = Settings(**values, shrinkage=shrinkage if shrinkage == 'auto' else float(shrinkage))
            training = extract_windows(self.recording, settings)
            predicted = validate_model(self.recording, settings, training)
        except ValueError as exc:
            self.validation.setText(str(exc))
            if self.recording.partial:
                self.final.setText('Final evaluation needs usable training blocks and recorded evaluation windows.')
        else:
            self.training = (settings, training)
            self.validation.setText(result_summary(training, predicted, self.recording.labels))
            self.show_results('Cross-validation', training, predicted)
            if self.recording.four_session:
                if self.recording.four_session.covers_test(self.recording.comparison):
                    self.final_button.setEnabled(True)
                else:
                    self.final.setText('Final evaluation needs all scheduled test intervals for this comparison.')
            elif self.recording.partial:
                try:
                    test = extract_windows(self.recording, settings, final=True)
                    if np.unique(test.labels).size < 2:
                        raise ValueError('Final evaluation needs a usable window from each condition.')
                except ValueError as exc:
                    self.final.setText(str(exc))
                else:
                    self.final_button.setEnabled(True)
            else:
                self.final_button.setEnabled(True)
        interval = self.signal_intervals[self.interval_choice.currentIndex()]
        start = interval.start + self.offset.value()
        self.select_signal_interval(sample=start)

    def run_final(self):
        if self.training is None:
            return
        settings, training = self.training
        recording = self.recording
        p_value = None
        session = recording.four_session
        try:
            if session:
                self.freeze_four_settings(settings)
                evaluation = extract_four_windows(recording, settings, final=True, all_slots=True)
                test = final_pair(evaluation)
                required = len(session.test_slots(recording.comparison))
                if np.unique(test.segments).size != required:
                    raise ValueError(f'Final evaluation needs at least one usable window in each of the {required} test intervals.')
            else:
                test = extract_windows(recording, settings, final=True)
            model = decoder(settings).fit(training.features, training.labels)
            predicted = model.predict(test.features)
            scores = model.decision_function(test.features)
            if session:
                cm = confusion_matrix(test.labels, predicted, labels=[0, 1])
                balanced = np.mean(cm.diagonal() / cm.sum(axis=1))
                p_value = test_randomization(recording, evaluation, model.predict(evaluation.features), balanced)
        except (OSError, ValueError) as exc:
            self.final.setText(str(exc))
            return
        summary = result_summary(test, predicted, recording.labels)
        if session:
            summary += (f'\nSchedule randomization p = {p_value:.4f} · global null ({session.permutation_count} assignments)'
                        if p_value is not None else
                        f'\nSchedule randomization needs usable windows in all {len(session.test_slots())} test intervals.')
            try:
                write_four_result(recording, settings, model, training, test, predicted, scores, p_value)
            except OSError as exc:
                summary += f'\nCould not save the decoding report · {exc}'
        self.final.setText(summary)
        self.show_results('Final evaluation', test, predicted, scores)
        self.draw_model_plot(model, test, predicted)
        self.tabs.setCurrentWidget(self.results_tab)

    def freeze_four_settings(self, settings):
        if self.frozen_settings is not None:
            return
        path = self.recording.four_session.folder / 'four_analysis_settings.json'
        values = json.dumps(asdict(settings), indent=2)
        try:
            with path.open('x', encoding='utf-8') as file:
                file.write(values)
        except FileExistsError:
            if json.loads(path.read_text(encoding='utf-8')) != asdict(settings):
                raise ValueError('Another analysis locked this session with different settings. Reopen the recording.')
        self.frozen_settings = settings
        self.set_settings_editable(True)

    def show_results(self, title, windows, predicted, scores=None):
        self.details.setText(f'{title}   ·   Double-click a row to inspect the signal and PSD.')
        self.table.setRowCount(0)
        self.table.setRowCount(len(predicted))
        rows = zip(windows.blocks, windows.starts, windows.labels, predicted, windows.spectra)
        for index, (block, start, label, prediction, spectrum) in enumerate(rows):
            self.spectra_by_start[round(start * self.recording.fs)] = (windows.frequencies, spectrum)
            score = f'{scores[index]:+.4f}' if scores is not None else ''
            values = (str(block), f'{start:.3f}', f'{start + windows.duration:.3f}',
                      self.recording.labels[label], self.recording.labels[prediction], score,
                      'Yes' if label == prediction else 'No')
            for column, value in enumerate(values):
                item = QtWidgets.QTableWidgetItem(value)
                item.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
                if column == 1:
                    item.setData(QtCore.Qt.ItemDataRole.UserRole, round(start * self.recording.fs))
                self.table.setItem(index, column, item)
