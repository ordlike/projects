"""Offline EEG decoding GUI for Unicorn CSV and Shin Dataset A recordings."""

import csv
import tkinter as tk
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from tkinter import filedialog, font, messagebox, ttk
from zipfile import BadZipFile, ZipFile

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from scipy import io, signal
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from eeg_experiment import CONDITIONS, FS, UNICORN_CHANNELS, ExperimentDialog, condition_names, read_timeline

SHIN_CHANNELS = ('AFz', 'C3', 'Cz', 'C4', 'Pz', 'O1', 'POz', 'O2')
BACKGROUND = '#0f1821'
PANEL = '#14212c'
FIELD = '#1c2c39'
BORDER = '#2b3b49'
INK = '#e5edf4'
MUTED = '#9dafbf'
ACCENT = '#63dfc7'
ACTIVE = '#294657'
SELECTED = '#315465'
REST_COLOR = '#54dfca'
TASK_COLOR = '#ffc38b'
CONFUSION_COLORS = LinearSegmentedColormap.from_list('unicorn_teal', (FIELD, '#315d68', ACCENT))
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


def configure_theme(root):
    style = ttk.Style(root)
    style.theme_use('clam')
    default = font.nametofont('TkDefaultFont', root=root)
    families = font.families(root)
    family = next((name for name in ('Malgun Gothic', 'Segoe UI') if name in families), default.actual('family'))
    default.configure(family=family, size=10)
    root.configure(background=BACKGROUND)
    style.configure('.', font=(family, 10), foreground=INK, background=BACKGROUND, focuscolor=ACCENT)
    style.configure('TFrame', background=BACKGROUND)
    style.configure('Card.TFrame', background=PANEL)
    style.configure('TLabel', background=BACKGROUND)
    style.configure('Muted.TLabel', foreground=MUTED)
    style.configure('Card.TLabel', background=PANEL)
    style.configure('Title.TLabel', font=(family, 23, 'bold'))
    style.configure('Section.TLabel', font=(family, 14, 'bold'))
    style.configure('TLabelframe', background=PANEL, bordercolor=BORDER, relief='solid', borderwidth=1)
    style.configure('TLabelframe.Label', background=BACKGROUND, foreground=MUTED, font=(family, 10, 'bold'))

    style.configure('TButton', padding=(10, 6), background=FIELD, bordercolor='#3a4e5e',
                    lightcolor=FIELD, darkcolor=FIELD, relief='flat', borderwidth=1)
    style.map('TButton', background=[('disabled', PANEL), ('active', ACTIVE)],
              foreground=[('disabled', '#8293a3')], bordercolor=[('focus', ACCENT)])
    style.configure('Accent.TButton', background=ACCENT, foreground='#09241f', bordercolor=ACCENT,
                    lightcolor=ACCENT, darkcolor=ACCENT, font=(family, 10, 'bold'))
    style.map('Accent.TButton', background=[('disabled', PANEL), ('pressed', '#54cbb4'), ('active', '#8ae9d7')])

    for widget in ('TEntry', 'TCombobox'):
        style.configure(widget, padding=4, fieldbackground=FIELD, background=FIELD, bordercolor='#3a4e5e',
                        lightcolor=FIELD, darkcolor=FIELD, insertcolor=INK, selectbackground=SELECTED,
                        selectforeground=INK)
        style.map(widget, fieldbackground=[('disabled', PANEL), ('readonly', FIELD)],
                  foreground=[('disabled', '#8293a3')], bordercolor=[('focus', ACCENT)])
    style.configure('TCombobox', arrowcolor=MUTED)
    style.configure('TRadiobutton', indicatorbackground=FIELD, indicatorforeground=ACCENT)
    style.map('TRadiobutton', background=[('active', BACKGROUND)])
    for name, color in (('background', FIELD), ('foreground', INK), ('selectBackground', SELECTED), ('selectForeground', INK)):
        root.option_add(f'*TCombobox*Listbox.{name}', color)

    style.configure('TNotebook', background=BACKGROUND, bordercolor=BORDER, lightcolor=BORDER, darkcolor=BORDER,
                    borderwidth=1)
    style.configure('TNotebook.Tab', padding=(13, 8), background='#172530', foreground=MUTED, bordercolor=BORDER,
                    lightcolor=BORDER, darkcolor=BORDER)
    style.map('TNotebook.Tab', background=[('selected', '#213841'), ('active', ACTIVE)],
              foreground=[('selected', '#82ead6')], bordercolor=[('selected', '#476a70')])
    style.configure('Treeview', background=PANEL, fieldbackground=PANEL, foreground=INK, rowheight=25, bordercolor=BORDER)
    style.configure('Treeview.Heading', background=FIELD, foreground='#b9ccd9', bordercolor=BORDER,
                    lightcolor=FIELD, darkcolor=FIELD, font=(family, 10, 'bold'))
    style.map('Treeview', background=[('selected', SELECTED)], foreground=[('selected', INK)])
    for widget in ('Horizontal.TScale', 'Vertical.TScrollbar'):
        style.configure(widget, background=FIELD, troughcolor=BACKGROUND, bordercolor=BORDER, arrowcolor=MUTED,
                        lightcolor=FIELD, darkcolor=FIELD)
        style.map(widget, background=[('active', ACTIVE)])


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
    timeline, test_block = read_timeline(interval_path)
    labels = condition_names(item.condition for item in timeline)
    intervals = []
    for item in timeline:
        if item.end > (len(samples) + 0.5) / fs:
            raise ValueError(f'Block {item.block} ends after the EEG recording.')
        intervals.append(Interval(item.block, labels.index(item.condition), round(item.start * fs),
                                  round(item.end * fs), *item.trims))
    intervals = validate_intervals(intervals, len(samples))
    return Recording(samples, bad, fs, intervals, test_block, UNICORN_CHANNELS, eeg_path.name, labels)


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


def analysis_parameters(settings, fs, max_duration):
    if not all(np.isfinite(getattr(settings, key)) for key, _, _ in FIELDS):
        raise ValueError('설정값은 유한한 숫자여야 합니다.')
    if not 0 < settings.low < settings.high < fs / 2 or not 0 <= settings.notch < fs / 2:
        raise ValueError(f'필터 주파수 범위를 확인하세요. 나이퀴스트 주파수는 {fs / 2:g} Hz입니다.')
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

    sos = signal.butter(4, (settings.low, settings.high), fs=fs, btype='bandpass', output='sos')
    if settings.notch:
        b, a = signal.iirnotch(settings.notch, Q=30, fs=fs)
        sos = np.vstack((signal.tf2sos(b, a), sos))
    padlen = 3 * (2 * len(sos) + 1)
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


def extract_windows(recording, settings, *, final=False):
    fs = recording.fs
    intervals = [interval for interval in recording.intervals if (interval.block == recording.test_block) == final]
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
            if bad[start:end].any():
                rejected[interval.label] += 1
                continue
            amplitude = np.ptp(raw[start:end], axis=0)
            too_large = settings.peak > 0 and np.any(amplitude > settings.peak)
            too_flat = settings.flat > 0 and np.any(amplitude < settings.flat)
            if too_large or too_flat:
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
            freqs, psd = signal.welch(
                chunks, fs=fs, window='hamming', nperseg=welch_size,
                noverlap=overlap, nfft=welch_size, detrend='constant', axis=-1,
                scaling='density', average='mean',
            )
            power = np.stack((psd[..., theta].sum(axis=-1), psd[..., alpha].sum(axis=-1)), axis=-1)
            power *= freqs[1] - freqs[0]
            features.extend(np.log10(np.maximum(power, np.finfo(float).tiny)).reshape(len(local), -1))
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
    expected = {interval.block for interval in recording.intervals} - {recording.test_block}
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
    return (
        f'Accuracy {accuracy:.1%} ({correct}/{len(windows.labels)})   ·   Balanced accuracy {balanced}\n'
        f'{conditions[0]}: {counts[0]} kept, {windows.rejected[0]} excluded   ·   '
        f'{conditions[1]}: {counts[1]} kept, {windows.rejected[1]} excluded'
    )


class DecoderApp:
    def __init__(self, root):
        self.root = root
        self.recording = None
        self.pending = None
        self.training = None
        self.spectra_by_start = {}
        self.recording_defaults = {'notch': '60', 'peak': '200'}
        configure_theme(root)
        root.title('EEG Lab | Experiment and decoding')
        root.minsize(930, 680)
        root.geometry('1110x830')
        frame = ttk.Frame(root, padding=(22, 15))
        frame.pack(fill='both', expand=True)

        header = ttk.Frame(frame)
        header.pack(fill='x', pady=(0, 9))
        ttk.Label(header, text='EEG Lab', style='Title.TLabel').pack(side='left')
        self.caption = tk.StringVar(master=root, value='Experiment and decoding')
        ttk.Label(header, textvariable=self.caption, style='Muted.TLabel').pack(side='left', padx=13, pady=(7, 0))

        files = ttk.Frame(frame)
        files.pack(fill='x', pady=(0, 6))
        ttk.Button(files, text='Run experiment', command=self.open_experiment, style='Accent.TButton').pack(side='left', padx=(0, 10))
        ttk.Button(files, text='Load demo', command=self.open_demo).pack(side='left')
        ttk.Button(files, text='Open EEG CSV', command=self.open_csv).pack(side='left', padx=6)
        ttk.Button(files, text='Open Shin EEG', command=self.open_shin).pack(side='left')
        ttk.Button(files, text='File format', command=self.show_input_format).pack(side='right')
        self.source = tk.StringVar(master=root, value='Select a recording to inspect or decode.')
        ttk.Label(frame, textvariable=self.source, wraplength=850, style='Muted.TLabel').pack(anchor='w', pady=(0, 8))

        panel = ttk.LabelFrame(frame, text='Analysis settings', padding=(13, 8))
        panel.pack(fill='x', pady=(0, 10))
        self.fields = {}
        for index, (name, label, default) in enumerate(FIELDS):
            row, column = divmod(index, 3)
            field = tk.StringVar(master=root, value=default)
            field.trace_add('write', self.schedule_validation)
            self.fields[name] = field
            ttk.Label(panel, text=label, style='Card.TLabel').grid(row=row, column=2 * column, sticky='w', pady=3)
            ttk.Entry(panel, textvariable=field, width=8).grid(row=row, column=2 * column + 1, padx=(8, 20), sticky='w')
        self.shrinkage = tk.StringVar(master=root, value='auto')
        self.shrinkage.trace_add('write', self.schedule_validation)
        ttk.Label(panel, text='LDA shrinkage (auto or 0–1)', style='Card.TLabel').grid(row=4, column=0, columnspan=3, sticky='w', pady=3)
        ttk.Combobox(panel, textvariable=self.shrinkage, width=7, values=('auto', '0', '0.1', '0.25', '0.5', '1')).grid(
            row=4, column=3, padx=(5, 12), sticky='w',
        )
        panel.columnconfigure(5, weight=1)
        ttk.Button(panel, text='Reset defaults', command=self.reset_settings).grid(
            row=4, column=4, columnspan=2, sticky='e',
        )

        self.validation = tk.StringVar(master=root, value='Leave-one-block-out validation')
        self.final = tk.StringVar(master=root, value='Run after choosing the analysis settings.')
        scores = ttk.Frame(frame)
        scores.pack(fill='x', pady=(0, 12))
        scores.columnconfigure((0, 1), weight=1, uniform='scores')
        for column, (title, value) in enumerate((('Cross-validation', self.validation), ('Final evaluation', self.final))):
            section = ttk.LabelFrame(scores, text=title, padding=(12, 6))
            section.grid(row=0, column=column, sticky='nsew', padx=(0, 9) if column == 0 else 0)
            ttk.Label(section, textvariable=value, wraplength=420, style='Card.TLabel').pack(anchor='w')
            if value is self.final:
                self.final_button = ttk.Button(section, text='Run final evaluation', command=self.run_final, state='disabled')
                self.final_button.pack(anchor='w', pady=(4, 0))

        self.tabs = ttk.Notebook(frame)
        self.tabs.pack(fill='both', expand=True)
        self.signal_tab = ttk.Frame(self.tabs, padding=10, style='Card.TFrame')
        self.results_tab = ttk.Frame(self.tabs, padding=10, style='Card.TFrame')
        model_tab = ttk.Frame(self.tabs, padding=10, style='Card.TFrame')
        self.tabs.add(self.signal_tab, text='Signal & PSD')
        self.tabs.add(self.results_tab, text='Predictions')
        self.tabs.add(model_tab, text='LDA weights')
        self.setup_signal_tab()

        self.details = tk.StringVar(master=root, value='Window predictions')
        ttk.Label(self.results_tab, textvariable=self.details, style='Card.TLabel').pack(anchor='w')
        table = ttk.Frame(self.results_tab, style='Card.TFrame')
        table.pack(fill='both', expand=True, pady=(4, 0))
        columns = ('block', 'start', 'end', 'label', 'prediction', 'score', 'correct')
        self.table = ttk.Treeview(table, columns=columns, show='headings', height=7)
        headings = ('Block', 'Start (s)', 'End (s)', 'Actual', 'Predicted', 'LDA score', 'Match')
        for column, heading in zip(columns, headings):
            self.table.heading(column, text=heading)
            self.table.column(column, width=92, anchor='center')
        self.table.bind('<Double-1>', self.open_selected_window)
        scroll = ttk.Scrollbar(table, orient='vertical', command=self.table.yview)
        self.table.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right', fill='y')
        self.table.pack(fill='both', expand=True)

        self.model_status = tk.StringVar(master=root)
        ttk.Label(model_tab, textvariable=self.model_status, style='Card.TLabel').pack(anchor='w')
        self.model_figure = Figure(layout='constrained', facecolor=PANEL)
        self.model_canvas = FigureCanvasTkAgg(self.model_figure, master=model_tab)
        self.model_canvas.get_tk_widget().pack(fill='both', expand=True)
        self.clear_model_plot()

    def setup_signal_tab(self):
        controls = ttk.Frame(self.signal_tab, style='Card.TFrame')
        controls.pack(fill='x', pady=(0, 6))
        self.interval_choice = ttk.Combobox(controls, width=31, state='readonly')
        self.interval_choice.pack(side='left')
        self.interval_choice.bind('<<ComboboxSelected>>', self.select_signal_interval)
        self.channel_choice = ttk.Combobox(controls, width=6, state='readonly')
        self.channel_choice.pack(side='left', padx=8)
        self.channel_choice.bind('<<ComboboxSelected>>', self.draw_signal)
        self.offset = ttk.Scale(controls, from_=0, to=0, command=self.draw_signal)
        self.offset.pack(side='left', fill='x', expand=True)
        self.signal_figure = Figure(layout='constrained', facecolor=PANEL)
        self.signal_axis, self.psd_axis = self.signal_figure.subplots(2, 1)
        self.signal_axis.set(ylabel='EEG (µV)')
        self.psd_axis.set(xlabel='Frequency (Hz)', ylabel='PSD (µV²/Hz)')
        for axis in (self.signal_axis, self.psd_axis):
            style_plot(axis)
        self.signal_canvas = FigureCanvasTkAgg(self.signal_figure, master=self.signal_tab)
        self.signal_canvas.get_tk_widget().pack(fill='both', expand=True)

    def select_signal_interval(self, _event=None, *, sample=None):
        interval = self.recording.intervals[self.interval_choice.current()]
        duration = self.training[1].duration if self.training else 4
        self.offset.configure(to=max(0, (interval.end - interval.start) / self.recording.fs - duration))
        first = interval.start + round(interval.trim_start * self.recording.fs) if sample is None else sample
        self.offset.set((first - interval.start) / self.recording.fs)
        self.draw_signal()

    def draw_signal(self, *_):
        interval_index = self.interval_choice.current()
        channel = self.channel_choice.current()
        if self.recording is None or interval_index < 0 or channel < 0:
            return
        recording = self.recording
        fs = recording.fs
        interval = recording.intervals[interval_index]
        settings, windows = self.training if self.training else (None, None)
        duration = windows.duration if windows is not None else 4
        start = interval.start + round(self.offset.get() * fs)
        stop = min(start + round(duration * fs), interval.end)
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
        if start in self.spectra_by_start:
            frequencies, spectra = self.spectra_by_start[start]
            spectrum = spectra[channel]
            title = 'Filtered Welch PSD used for decoding'
        elif trace.size > 1 and np.isfinite(trace).all():
            size = min(trace.size, round(settings.welch * fs) if settings else 2 * fs)
            overlap = int(size * (settings.overlap / 100 if settings else 0.5))
            frequencies, spectrum = signal.welch(trace, fs=fs, window='hamming', nperseg=size, noverlap=overlap)
            title = 'Raw Welch PSD preview'
        else:
            frequencies, spectrum = [], []
            title = 'PSD unavailable for this preview'
        self.psd_axis.semilogy(frequencies, np.maximum(spectrum, np.finfo(float).tiny), color=REST_COLOR, linewidth=1.2)
        bands = ((settings.theta_low, settings.theta_high), (settings.alpha_low, settings.alpha_high)) if settings else ((4, 8), (8, 12))
        for bounds, color, label in zip(bands, (TASK_COLOR, REST_COLOR), ('Theta', 'Alpha')):
            self.psd_axis.axvspan(*bounds, color=color, alpha=0.13, label=label)
        x_max = min(fs / 2, max(65, 1.1 * settings.high, settings.notch + 5)) if settings else min(fs / 2, 65)
        self.psd_axis.set(title=title, xlim=(0, x_max), xlabel='Frequency (Hz)', ylabel='µV²/Hz')
        style_plot(self.psd_axis)
        style_legend(self.psd_axis)
        self.psd_axis.grid(color=BORDER, linewidth=0.7)
        self.signal_canvas.draw_idle()

    def open_selected_window(self, event):
        item = self.table.identify_row(event.y)
        if not item:
            return
        sample = round(float(self.table.item(item, 'values')[1]) * self.recording.fs)
        for index, interval in enumerate(self.recording.intervals):
            if interval.start <= sample < interval.end:
                self.interval_choice.current(index)
                self.select_signal_interval(sample=sample)
                self.tabs.select(self.signal_tab)
                return

    def clear_model_plot(self):
        self.model_status.set('Run final evaluation to see the fitted weights, intercept and confusion matrix.')
        self.model_figure.clear()
        self.model_canvas.draw_idle()

    def draw_model_plot(self, model, test, predicted):
        lda = model.named_steps['lineardiscriminantanalysis']
        channels = self.recording.channels
        weights = lda.coef_.reshape(len(channels), 2).T.ravel()
        bias = float(lda.intercept_[0])
        class_zero, class_one = self.recording.labels
        self.model_status.set(f'Score = weighted standardized features + intercept ({bias:+.4f})'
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
        messagebox.showinfo('File format',
            'EEG CSV contains continuous 250 Hz data in µV. Use Fz,C3,Cz,C4,Pz,PO7,Oz,PO8 '
            'or EEG 1 through EEG 8 as headers. The optional bad column takes 1 for a marked sample and 0 otherwise.\n\n'
            'The segment CSV contains one row per condition interval. Times are measured from the first EEG sample.\n'
            'block,condition,start_s,end_s\n1,Rest,0,60\n1,3-back,60,120\n\n'
            'Use any two condition names and at least three blocks. The optional split column takes train or test. '
            'The highest block ID is held out if split is omitted. Optional trim_start_s and trim_end_s control the window margins.\n\n'
            'For Shin Dataset A, select the EEG ZIP or cnt_nback.mat with mrk_nback.mat in the same folder. '
            'Shin presets use a 50 Hz notch and a 500 µV peak-to-peak limit.', parent=self.root)

    def open_demo(self):
        self.load_recording(make_demo_recording)

    def open_experiment(self):
        ExperimentDialog(self.root, self.open_experiment_recording)

    def open_experiment_recording(self, folder, window_seconds):
        self.fields['window'].set(f'{window_seconds:g}')
        self.load_recording(load_csv_recording, folder / 'eeg.csv', folder / 'segments.csv')

    def reset_settings(self):
        for name, _, default in FIELDS:
            field = self.fields[name]
            value = self.recording_defaults.get(name, default)
            if field.get() != value:
                field.set(value)
        if self.shrinkage.get() != 'auto':
            self.shrinkage.set('auto')

    def open_csv(self):
        eeg = filedialog.askopenfilename(title='Select raw EEG CSV', filetypes=[('CSV', '*.csv')])
        if eeg:
            intervals = filedialog.askopenfilename(title='Select segment CSV', filetypes=[('CSV', '*.csv')])
            if intervals:
                self.load_recording(load_csv_recording, Path(eeg), Path(intervals))

    def open_shin(self):
        path = filedialog.askopenfilename(title='Shin Dataset A | EEG ZIP or cnt_nback.mat',
                                          filetypes=[('Shin EEG', ('*.zip', '*.mat'))])
        if path:
            self.load_recording(load_shin_recording, Path(path))

    def load_recording(self, loader, *paths):
        try:
            recording = loader(*paths)
        except (OSError, ValueError, KeyError, NotImplementedError, csv.Error, BadZipFile) as exc:
            messagebox.showerror('Could not open recording', str(exc), parent=self.root)
            return
        self.recording = None
        defaults = {'notch': '50', 'peak': '500'} if recording.channels == SHIN_CHANNELS else {'notch': '60', 'peak': '200'}
        for name, value in defaults.items():
            if self.fields[name].get() == self.recording_defaults[name]:
                self.fields[name].set(value)
        self.recording_defaults = defaults
        self.recording = recording
        self.caption.set(' vs '.join(recording.labels))
        self.source.set(f'{recording.source}  ·  {recording.fs} Hz  ·  {", ".join(recording.channels)}')
        self.schedule_validation()
        names = [f'{i + 1:02}  ·  Block {it.block}  ·  {recording.labels[it.label]}  ·  {it.start / recording.fs:.1f}s'
                 for i, it in enumerate(recording.intervals)]
        self.interval_choice.configure(values=names)
        self.channel_choice.configure(values=recording.channels)
        self.interval_choice.current(0)
        self.channel_choice.current(0)
        self.select_signal_interval()
        self.tabs.select(self.signal_tab)

    def schedule_validation(self, *_):
        if self.recording is None:
            return
        if self.pending is not None:
            self.root.after_cancel(self.pending)
        self.training = None
        self.spectra_by_start.clear()
        self.final_button.configure(state='disabled')
        self.validation.set('Calculating…')
        self.final.set('Run after choosing the analysis settings.')
        self.details.set('Window predictions')
        self.table.delete(*self.table.get_children())
        self.clear_model_plot()
        self.pending = self.root.after(300, self.run_validation)

    def run_validation(self):
        self.pending = None
        try:
            values = {key: float(field.get()) for key, field in self.fields.items()}
            shrinkage = self.shrinkage.get().strip().lower()
            settings = Settings(**values, shrinkage=shrinkage if shrinkage == 'auto' else float(shrinkage))
            training = extract_windows(self.recording, settings)
            predicted = validate_model(self.recording, settings, training)
        except ValueError as exc:
            self.validation.set(str(exc))
            self.draw_signal()
            return
        self.training = (settings, training)
        self.validation.set(result_summary(training, predicted, self.recording.labels))
        self.show_results('Cross-validation', training, predicted)
        interval = self.recording.intervals[self.interval_choice.current()]
        start = interval.start + round(self.offset.get() * self.recording.fs)
        self.select_signal_interval(sample=start)
        self.final_button.configure(state='normal')

    def run_final(self):
        settings, training = self.training
        try:
            test = extract_windows(self.recording, settings, final=True)
            model = decoder(settings).fit(training.features, training.labels)
            predicted = model.predict(test.features)
            scores = model.decision_function(test.features)
        except ValueError as exc:
            self.final.set(str(exc))
            return
        self.final.set(result_summary(test, predicted, self.recording.labels))
        self.show_results('Final evaluation', test, predicted, scores)
        self.draw_model_plot(model, test, predicted)
        self.tabs.select(self.results_tab)

    def show_results(self, title, windows, predicted, scores=None):
        self.details.set(f'{title}   ·   Double-click a row to inspect the signal and PSD.')
        self.table.delete(*self.table.get_children())
        rows = zip(windows.blocks, windows.starts, windows.labels, predicted, windows.spectra)
        for index, (block, start, label, prediction, spectrum) in enumerate(rows):
            self.spectra_by_start[round(start * self.recording.fs)] = (windows.frequencies, spectrum)
            score = f'{scores[index]:+.4f}' if scores is not None else ''
            self.table.insert('', 'end', values=(block, f'{start:.3f}', f'{start + windows.duration:.3f}',
                              self.recording.labels[label], self.recording.labels[prediction],
                              score, 'Yes' if label == prediction else 'No'))


def main():
    root = tk.Tk()
    DecoderApp(root)
    root.mainloop()


if __name__ == '__main__':
    main()
