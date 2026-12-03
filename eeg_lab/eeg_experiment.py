"""Full-screen n-back protocol, Unicorn acquisition, and session export."""

import csv
import json
import math
import random
import tempfile
import threading
import time
import tkinter as tk
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from queue import Empty, SimpleQueue
from tkinter import filedialog, messagebox, ttk

import numpy as np
from PIL import Image, ImageTk


FS = 250
UNICORN_CHANNELS = ('Fz', 'C3', 'Cz', 'C4', 'Pz', 'PO7', 'Oz', 'PO8')
CONDITIONS = ('Rest', '3-back')
INTERACTIVE, SINGLE_VIDEO, BLOCK_VIDEOS, CUSTOM = TASK_MODES = (
    'Interactive 3-back', 'Single timeline video', 'Videos by block', 'Custom task',
)
TIMELINE_FIELDS = ('block', 'condition', 'start_s', 'end_s', 'split', 'trim_start_s', 'trim_end_s')
EVENT_FIELDS = ('event', 'block', 'condition', 'trial', 'number', 'target', 'key', 'correct',
                'rt_ms', 'planned_s', 'video_file', 'video_time_s', 'host_unix_s',
                'sample', 'marker_sample', 'marker')
SAMPLE_FIELDS = (*UNICORN_CHANNELS, 'bad', 'sample', 'time_s', 'host_unix_s', 'counter', 'marker')


def condition_trims(block, test_block=5):
    return 8, 6 if block == test_block else 4


@dataclass(frozen=True)
class Stage:
    kind: str
    duration: float
    block: int = 0
    condition: str = ''
    trial: int = 0
    number: int | None = None
    target: bool | None = None
    starts_condition: bool = False
    ends_condition: bool = False
    clip: int | None = None
    cue: str = ''
    trims: tuple[float, float] | None = None


@dataclass(frozen=True)
class ConditionInterval:
    block: int
    condition: str
    start: float
    end: float
    trims: tuple[float, float]
    cue: str


def condition_names(names):
    return tuple(sorted(dict.fromkeys(names), key=lambda name: (name.casefold() != 'rest', name.casefold())))


def read_timeline(path):
    with path.open(encoding='utf-8-sig', newline='') as file:
        reader = csv.DictReader(file)
        if not set(TIMELINE_FIELDS[:4]).issubset(reader.fieldnames or ()):
            raise ValueError('The timeline requires block, condition, start_s and end_s.')
        entries, names, splits = [], {}, {}
        for row in reader:
            try:
                block = int(row['block'])
                name = row['condition'].strip()
                start, end = float(row['start_s']), float(row['end_s'])
                split = (row.get('split') or '').strip().casefold()
                if block < 1 or not name or not math.isfinite(end) or not 0 <= start < end:
                    raise ValueError
                if split not in ('', 'train', 'test') or splits.get(block, split) != split:
                    raise ValueError
                trims = tuple(float(row[key]) if (row.get(key) or '').strip() else None for key in TIMELINE_FIELDS[-2:])
                if any(x is not None and (not math.isfinite(x) or x < 0) for x in trims):
                    raise ValueError
            except (AttributeError, TypeError, ValueError) as exc:
                raise ValueError(f'Check block, condition, times, split or trims on timeline row {reader.line_num}.') from exc
            name = {'0': 'Rest', '1': '3-back', 'rest': 'Rest', '3-back': '3-back'}.get(name.casefold(), name)
            name = names.setdefault(name.casefold(), name)
            splits[block] = split
            entries.append((block, name, start, end, trims, (row.get('cue') or '').strip()))

    if len(names) != 2 or len(splits) < 3:
        raise ValueError('Use two condition names, at least two training blocks and one test block.')
    if any(splits.values()):
        test = [block for block, split in splits.items() if split == 'test']
        if len(test) != 1 or any(not split for split in splits.values()):
            raise ValueError('Mark each block as train or test. Use exactly one test block.')
        test_block = test[0]
    else:
        test_block = max(splits)
    intervals = [ConditionInterval(block, name, start, end,
                                   tuple(default if trim is None else trim
                                         for trim, default in zip(trims, condition_trims(block, test_block))), cue)
                 for block, name, start, end, trims, cue in entries]
    return intervals, test_block


def task_stages(rng, block, duration):
    count = int(duration // 2)
    targets = set(rng.sample(range(3, count), round(0.3 * (count - 3))))
    digits = []
    for i in range(count):
        previous = digits[i - 3] if i >= 3 else None
        digit = previous if i in targets else rng.choice([n for n in range(1, 10) if n != previous])
        digits.append(digit)
        target = i in targets if i >= 3 else None
        yield Stage('digit', 0.5, block, '3-back', i + 1, digit, target,
                    starts_condition=bool(block and i == 0))
        yield Stage('fixation', 1.5, block, '3-back', i + 1, digit, target,
                    ends_condition=bool(block and i == count - 1))


def make_protocol(seed, video_seconds):
    rng = random.Random(seed)
    stages = [Stage('instructions', 8)]
    if video_seconds:
        stages.append(Stage('video_placeholder', video_seconds))
    stages.extend(task_stages(rng, 0, 24))
    stages.append(Stage('prepare', 5))

    evaluation = ['Rest'] * 4 + ['3-back'] * 4
    rng.shuffle(evaluation)
    for block in range(1, 6):
        if block > 1:
            stages.append(Stage('transition', 15, block))
        if block == 5:
            order, seconds = evaluation, 30
        else:
            order = CONDITIONS if block % 2 else CONDITIONS[::-1]
            seconds = 60
        for condition in order:
            if condition == 'Rest':
                stages.append(Stage('rest', seconds, block, condition, starts_condition=True, ends_condition=True))
            else:
                stages.extend(task_stages(rng, block, seconds))
    return stages


def default_video_intervals(mode):
    offset = 0
    for block in range(1, 6):
        if mode == BLOCK_VIDEOS:
            offset = 0
        elif block > 1:
            offset += 15
        labels = CONDITIONS * 4 if block == 5 else CONDITIONS if block % 2 else CONDITIONS[::-1]
        seconds = 30 if block == 5 else 60
        for condition in labels:
            if mode == CUSTOM and condition != 'Rest':
                condition = 'Task'
            yield ConditionInterval(block, condition, offset, offset + seconds, condition_trims(block), '')
            offset += seconds


def csv_records(path, fields):
    with path.open(encoding='utf-8-sig', newline='') as file:
        reader = csv.DictReader(file)
        if not set(fields).issubset(reader.fieldnames or ()):
            raise ValueError(f'{path.name} requires columns {", ".join(fields)}.')
        for row in reader:
            yield [row[key] for key in fields]


def timeline_protocol(mode, timeline_path=None, stimulus_path=None):
    separate = mode == BLOCK_VIDEOS
    intervals, test_block = (list(default_video_intervals(mode)), 5) if timeline_path is None else read_timeline(timeline_path)
    labels = condition_names(interval.condition for interval in intervals)
    if separate and any(interval.block not in range(1, 6) for interval in intervals):
        raise ValueError('Videos by block supports video slots 1–5. Use the same IDs in the timeline.')
    intervals.sort(key=lambda row: (row.block if separate else 0, row.start))
    stimuli = [] if stimulus_path is None else [
        (int(block), float(onset), int(number))
        for block, onset, number in csv_records(stimulus_path, ('block', 'onset_s', 'number'))
    ]
    if any(not math.isfinite(onset) or not 0 <= number <= 9 for _, onset, number in stimuli):
        raise ValueError('Stimulus onsets must be finite and numbers must be single digits.')
    stages = []
    last_block, last_end = intervals[0].block, 0.0
    matched = 0
    for interval in intervals:
        block, condition, start, end = interval.block, interval.condition, interval.start, interval.end
        clip = block if separate else 0 if mode == SINGLE_VIDEO else None
        kind = 'custom' if mode == CUSTOM else 'video'
        if block < last_block:
            raise ValueError('Place blocks in order on the timeline.')
        if separate and block != last_block:
            stages.append(Stage('transition', 15, block))
            last_end = 0.0
        if start < last_end:
            raise ValueError('Condition intervals cannot overlap on the same timeline.')
        if start > last_end:
            stages.append(Stage('transition' if mode == CUSTOM else 'video', start - last_end, block, clip=clip))
        items = sorted((onset, number) for owner, onset, number in stimuli
                       if owner == block and start <= onset < end and condition == '3-back')
        if any(left[0] == right[0] for left, right in zip(items, items[1:])):
            raise ValueError('Each stimulus within a condition needs a unique onset.')
        matched += len(items)
        marks = [onset for onset, _ in items]
        if not items or start < marks[0]:
            stages.append(Stage(kind, (marks[0] if marks else end) - start, block, condition,
                                starts_condition=True, ends_condition=not items, clip=clip,
                                cue=interval.cue, trims=interval.trims))
        for i, (onset, number) in enumerate(items):
            following = marks[i + 1] if i + 1 < len(marks) else end
            target = number == items[i - 3][1] if i >= 3 else None
            stages.append(Stage(kind, following - onset, block, condition, i + 1, number, target,
                                starts_condition=i == 0 and onset == start,
                                ends_condition=i == len(items) - 1, clip=clip, trims=interval.trims))
        last_block, last_end = block, end
    if matched != len(stimuli):
        raise ValueError('Every stimulus onset must fall inside its block’s 3-back interval.')
    return stages, labels, test_block


@dataclass(frozen=True)
class Batch:
    samples: np.ndarray
    valid: np.ndarray
    timestamps: np.ndarray
    counters: np.ndarray
    markers: np.ndarray


class UnicornSource:
    def __init__(self, serial):
        from brainflow.board_shim import BoardIds, BoardShim, BrainFlowInputParams

        device = BoardIds.UNICORN_BOARD.value
        info = BoardShim.get_board_descr(device)
        self.eeg = info['eeg_channels']
        self.valid = info['other_channels'][0]
        self.timestamp = info['timestamp_channel']
        self.counter = info['package_num_channel']
        self.marker_row = info['marker_channel']
        if info['sampling_rate'] != FS or len(self.eeg) != len(UNICORN_CHANNELS):
            raise ValueError('Unicorn의 채널 수와 샘플링 주파수를 확인하세요.')
        params = BrainFlowInputParams()
        params.serial_number = serial
        params.timeout = 10
        self.board = BoardShim(device, params)
        self.started = False

    def start(self):
        self.board.prepare_session()
        self.board.start_stream(30 * FS)
        self.started = True

    def read(self):
        data = self.board.get_board_data()
        return Batch(data[self.eeg].T, data[self.valid] == 1, data[self.timestamp],
                     data[self.counter].astype(np.int64), data[self.marker_row].astype(np.int64))

    def marker(self, value):
        self.board.insert_marker(value)

    def close(self):
        try:
            if self.started:
                self.board.stop_stream()
        finally:
            if self.board.is_prepared():
                self.board.release_session()


class LslSource:
    """Read the same all-signals stream used by the Unicorn EEG Plotter."""

    def __init__(self, name, now):
        self.name = name
        self.now = now
        self.inlet = None

    def start(self):
        from pylsl import StreamInlet, local_clock, proc_clocksync, resolve_byprop

        matching = resolve_byprop('name', self.name, minimum=1, timeout=5.0)
        if not matching:
            raise RuntimeError(f'LSL stream {self.name!r} was not found. Start Unicorn LSL and check its stream name.')
        if len(matching) != 1:
            raise RuntimeError('More than one LSL stream has that name. Give the headset stream a unique name.')
        stream = matching[0]
        if stream.channel_count() != 17 or not math.isclose(stream.nominal_srate(), FS):
            raise ValueError('In Unicorn LSL, enable all signals in one 17-channel, 250 Hz stream.')
        self.inlet = StreamInlet(stream, max_buflen=5, processing_flags=proc_clocksync)
        self.inlet.open_stream(timeout=3.0)
        clock_pairs = [(local_clock(), self.now(), local_clock()) for _ in range(5)]
        before, wall, after = min(clock_pairs, key=lambda pair: pair[2] - pair[0])
        self.offset = wall - (before + after) / 2

    def read(self):
        rows, timestamps = self.inlet.pull_chunk(timeout=0.0, max_samples=512)
        data = np.asarray(rows, dtype=float).reshape(-1, 17)
        counters = data[:, 15]
        if not np.isfinite(counters).all() or np.any(counters != np.rint(counters)):
            raise RuntimeError('Unicorn LSL sent invalid sample counters.')
        return Batch(data[:, :8], data[:, 16] == 1, np.asarray(timestamps) + self.offset,
                     counters.astype(np.int64), np.zeros(len(data), dtype=int))

    def marker(self, value):
        # The exported event is matched to the EEG timestamp after acquisition.
        pass

    def close(self):
        if self.inlet is not None:
            self.inlet.close_stream()


class SyntheticSource:
    def __init__(self, now):
        self.now = now
        self.rng = np.random.default_rng(84)
        self.next_sample = 0
        self.pending = []

    def start(self):
        self.origin = self.now()

    def read(self):
        end = max(self.next_sample, int((self.now() - self.origin) * FS))
        counters = np.arange(self.next_sample, end)
        self.next_sample = end
        seconds = counters / FS
        phase = seconds[:, None] + np.arange(len(UNICORN_CHANNELS)) * 0.017
        values = 4 * np.sin(2 * np.pi * 6 * phase) + 7 * np.sin(2 * np.pi * 10 * phase)
        values += self.rng.normal(0, 2, values.shape)
        markers = np.zeros(len(counters), dtype=int)
        count = min(len(markers), len(self.pending))
        markers[:count], self.pending = self.pending[:count], self.pending[count:]
        return Batch(values, np.ones(len(counters), dtype=bool), self.origin + seconds, counters, markers)

    def marker(self, value):
        self.pending.append(value)

    def close(self):
        pass


class VideoPlayer:
    def __init__(self, path):
        from ffpyplayer.player import MediaPlayer

        self.player = MediaPlayer(str(path), ff_opts={'out_fmt': 'rgb24', 'sync': 'video', 'sn': True, 'framedrop': False})
        self.first_pts = None
        self.first_host = None
        self.presented_pts = 0.0
        self.pending = None
        self.eof = False
        self.last_frame_at = time.perf_counter()

    def read(self):
        if self.pending is None and not self.eof:
            frame, state = self.player.get_frame()
            self.eof = state == 'eof'
            if frame is not None:
                image, pts = frame
                if self.first_pts is None:
                    self.first_pts, self.first_host = pts, time.perf_counter()
                self.pending = image, max(0.0, pts - self.first_pts)
        if self.pending is None or self.pending[1] > self.elapsed():
            return None
        image, self.presented_pts = self.pending
        self.pending = None
        self.last_frame_at = time.perf_counter()
        return Image.frombytes('RGB', image.get_size(), bytes(image.to_bytearray()[0]))

    def elapsed(self):
        return time.perf_counter() - self.first_host if self.first_host is not None else 0.0

    def duration(self):
        return max(self.presented_pts, self.player.get_metadata().get('duration') or 0.0)

    def position(self):
        if self.eof:
            available = self.duration()
        else:
            available = self.pending[1] if self.pending is not None else self.presented_pts
        return min(self.elapsed(), available)

    def finished(self):
        return self.eof and self.elapsed() >= self.duration()

    def close(self):
        self.player.close_player()


class Capture:
    def __init__(self, path, source_factory):
        self.path = path
        self.source_factory = source_factory
        self.ready = threading.Event()
        self.stop = threading.Event()
        self.done = threading.Event()
        self.markers = SimpleQueue()
        self.failure = ''
        self.parts = []
        self.count = 0
        self.last_counter = None
        self.last_timestamp = None

    def run(self):
        source = None
        try:
            with self.path.open('w', newline='', encoding='utf-8') as file:
                writer = csv.writer(file)
                writer.writerow(SAMPLE_FIELDS)
                file.flush()
                source = self.source_factory()
                source.start()
                latest = time.perf_counter()
                valid = 0
                while not self.stop.wait(0.025):
                    while True:
                        try:
                            marker = self.markers.get_nowait()
                        except Empty:
                            break
                        source.marker(marker)
                    batch = source.read()
                    if len(batch.samples):
                        latest = time.perf_counter()
                        valid += self.write_batch(writer, batch)
                        file.flush()
                        if valid >= 20:
                            self.ready.set()
                    if time.perf_counter() - latest > 5:
                        raise RuntimeError('5초 동안 EEG 샘플을 받지 못했습니다. 동글과 헤드셋 연결을 확인하세요.')
                self.write_batch(writer, source.read())
        except Exception as exc:
            self.failure = str(exc) or type(exc).__name__
        finally:
            if source is not None:
                try:
                    source.close()
                except Exception as exc:
                    if not self.failure:
                        self.failure = str(exc) or type(exc).__name__
            self.done.set()

    def write_batch(self, writer, batch):
        bad = ~batch.valid | ~np.isfinite(batch.samples).all(axis=1)
        rows = []
        good_count = 0
        for i, (sample, timestamp, counter, marker) in enumerate(
            zip(batch.samples, batch.timestamps, batch.counters, batch.markers, strict=True)
        ):
            if self.last_counter is not None:
                gap = (int(counter) - self.last_counter) % (1 << 32) - 1
                if gap < 0 or gap > 5 * FS:
                    self.write_rows(writer, rows)
                    raise RuntimeError('EEG 샘플 번호가 끊겼습니다. 재연결 전까지의 기록을 보존합니다.')
                for j in range(gap):
                    missing_time = self.last_timestamp + (timestamp - self.last_timestamp) * (j + 1) / (gap + 1)
                    rows.append((*([np.nan] * len(UNICORN_CHANNELS)), 1, missing_time,
                                 (self.last_counter + j + 1) % (1 << 32), 0))
            self.last_counter, self.last_timestamp = int(counter), float(timestamp)
            rows.append((*sample, int(bad[i]), timestamp, counter, marker))
            good_count += not bad[i]
        self.write_rows(writer, rows)
        return good_count

    def write_rows(self, writer, rows):
        if rows:
            self.parts.append(np.asarray(rows, dtype=float))
        for sample in rows:
            writer.writerow((*sample[:9], self.count, self.count / FS, *sample[9:]))
            self.count += 1


def write_csv(path, fields, rows):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', newline='', encoding='utf-8', dir=path.parent,
                                         prefix=f'.{path.name}-', suffix='.tmp', delete=False) as file:
            temporary = Path(file.name)
            writer = csv.writer(file)
            writer.writerow(fields)
            writer.writerows(rows)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def export_session(folder, capture, events, origin, window_samples, info):
    data = np.concatenate(capture.parts) if capture.parts else np.empty((0, 12))
    times = np.maximum.accumulate(data[:, 9])
    indices = {int(marker): index for index, marker in enumerate(data[:, 11]) if marker}

    def sample_at(timestamp):
        if not len(times) or timestamp < times[0] or timestamp > times[-1]:
            return None
        return int(np.searchsorted(times, timestamp))

    for event in events:
        event['sample'] = sample_at(event['host_unix_s'])
        event['marker_sample'] = indices.get(event.get('marker'))
        if info['mode'] == 'lsl' and event.get('marker') is not None:
            event['marker_sample'] = event['sample']
    write_csv(folder / 'events.csv', EVENT_FIELDS, ([event.get(key) for key in EVENT_FIELDS] for event in events))

    segments = []
    clock_sample = sample_at(origin) if origin is not None else None
    if clock_sample is not None:
        start = None
        for event in events:
            if event['event'] == 'condition_start':
                start = event
            if event['event'] == 'condition_end' and start is not None:
                first = clock_sample + round(start['planned_s'] * FS)
                last = clock_sample + round(event['planned_s'] * FS)
                if info['video_playback']:
                    first, last = start['sample'], event['sample']
                    if first is not None and last is not None:
                        if segments:
                            first = max(first, segments[-1][3])
                        planned_length = round((event['planned_s'] - start['planned_s']) * FS)
                        # Snap frame/poll rounding to the nominal length inside the trailing trim.
                        if 0 < planned_length - (last - first) <= round(0.05 * FS):
                            last = min(first + planned_length, len(data))
                if first is not None and last is not None and 0 <= first < last <= len(data):
                    block = start['block']
                    trims = start.get('trims', condition_trims(block, info['test_block']))
                    segments.append((block, start['condition'], first, last, trims))
                start = None
    write_csv(folder / 'segments.csv', TIMELINE_FIELDS,
              ((block, condition, first / FS, last / FS, 'test' if block == info['test_block'] else 'train', *trims)
               for block, condition, first, last, trims in segments))

    windows = []
    if segments:
        (folder / 'windows').mkdir()
    for block, condition, first, last, (head, tail) in segments:
        for start in range(first + round(head * FS), last - round(tail * FS) - window_samples + 1, window_samples):
            end = start + window_samples
            section = data[start:end]
            valid = section[section[:, 8] == 0, :8]
            amplitude = np.ptp(valid, axis=0) if len(valid) else None
            suffix = f'_{condition}' if condition in CONDITIONS else ''
            name = f'windows/{len(windows) + 1:03d}_B{block}{suffix}.csv'
            write_csv(folder / name, (*UNICORN_CHANNELS, 'bad', 'sample', 'time_s'),
                      ((*raw[:8], int(raw[8]), i, i / FS) for i, raw in enumerate(section, start)))
            windows.append((name, block, condition, start, end, start / FS, end / FS,
                            int(section[:, 8].sum()), None if amplitude is None else amplitude.max(),
                            None if amplitude is None else amplitude.min()))
    write_csv(folder / 'windows.csv', ('file', 'block', 'condition', 'start_sample', 'end_sample',
              'start_s', 'end_s', 'bad_samples', 'max_peak_to_peak_uv', 'min_peak_to_peak_uv'), windows)
    info.update(sampling_hz=FS, clock_sample=clock_sample, samples=len(data), segments=len(segments),
                windows=len(windows), window_samples=window_samples,
                timing=('Video sessions use observed presentation times on the EEG sample clock.'
                        if info['video_playback'] else 'Window boundaries use the planned schedule on the EEG sample clock.')
                       + ' events.csv includes software display-command times and stream marker samples.')
    (folder / 'session.json').write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding='utf-8')
    return len(segments), len(windows)


class ExperimentDialog:
    def __init__(self, parent, open_recording):
        self.open_recording = open_recording
        self.window = tk.Toplevel(parent)
        self.window.title('EEG Lab | Run experiment')
        self.window.transient(parent)
        self.window.protocol('WM_DELETE_WINDOW', self.close)
        self.window.grab_set()
        self.screen = None
        self.capture = None
        self.timer = None
        self.video_after = None
        self.player = None
        self.clip_id = None
        self.state = 'idle'
        self.result = None
        self.variables = {}
        frame = ttk.Frame(self.window, padding=(20, 16))
        frame.pack(fill='both', expand=True)
        frame.columnconfigure(1, weight=1)
        ttk.Label(frame, text='Run experiment', style='Section.TLabel').grid(row=0, column=0, columnspan=3, sticky='w', pady=(0, 10))
        self.task_mode = tk.StringVar(master=self.window, value=INTERACTIVE)
        ttk.Label(frame, text='Task source').grid(row=1, column=0, sticky='w')
        mode = ttk.Combobox(frame, textvariable=self.task_mode, values=TASK_MODES, state='readonly', width=33)
        mode.grid(row=1, column=1, sticky='ew', pady=(0, 4))
        mode.bind('<<ComboboxSelected>>', self.update_video_form)
        fields = (('subject', 'Participant code', 'P001'), ('serial', 'Unicorn serial (optional)', ''),
                  ('stream', 'LSL stream name', 'Unicorn'), ('video', 'Intro placeholder (s)', '8'),
                  ('chunk', 'EEG window length (s)', '4'), ('folder', 'Output folder', str(Path.home() / 'EEG-sessions')))
        for row, (name, label, value) in enumerate(fields, start=2):
            variable = tk.StringVar(master=self.window, value=value)
            self.variables[name] = variable
            ttk.Label(frame, text=label).grid(row=row, column=0, sticky='w', pady=4, padx=(0, 10))
            entry = ttk.Entry(frame, textvariable=variable, width=41)
            entry.grid(row=row, column=1, sticky='ew')
            if name == 'video':
                self.intro_entry = entry
        ttk.Button(frame, text='Browse', command=self.choose_folder).grid(row=7, column=2, padx=(6, 0))
        self.mode = tk.StringVar(master=self.window, value='unicorn')
        ttk.Label(frame, text='EEG source').grid(row=8, column=0, sticky='w')
        acquisition = ttk.Frame(frame)
        acquisition.grid(row=8, column=1, columnspan=2, sticky='w', pady=6)
        for label, value in (('Direct Unicorn', 'unicorn'), ('Unicorn LSL', 'lsl'), ('Synthetic rehearsal', 'synthetic')):
            ttk.Radiobutton(acquisition, text=label, variable=self.mode, value=value).pack(side='left', padx=(0, 8))
        self.video_form = ttk.LabelFrame(frame, text='Video files & timing', padding=(10, 7))
        self.video_form.grid(row=9, column=0, columnspan=3, sticky='ew', pady=(0, 7))
        self.video_form.columnconfigure(1, weight=1)
        self.clip_variables, self.clip_widgets = {}, {}
        for clip in range(6):
            text = 'Full session video' if clip == 0 else f'Block {clip} video'
            variable, widgets = self.file_row(clip, text, [('Video', ('*.mp4', '*.mov', '*.mkv', '*.avi', '*.webm'))])
            self.clip_variables[clip], self.clip_widgets[clip] = variable, widgets
        self.timeline, _ = self.file_row(6, 'Condition timeline CSV', [('CSV', '*.csv')])
        self.stimulus, self.stimulus_widgets = self.file_row(7, '3-back stimulus CSV (optional)', [('CSV', '*.csv')])
        ttk.Button(self.video_form, text='Save timeline template', command=self.timeline_template).grid(row=8, column=0, columnspan=2, sticky='w', pady=(6, 3))
        self.video_help = tk.StringVar(master=self.window)
        ttk.Label(self.video_form, textvariable=self.video_help, wraplength=540, style='Card.TLabel').grid(
            row=9, column=0, columnspan=3, sticky='w')
        self.update_video_form()

        self.status = tk.StringVar(master=self.window, value='Pair the headset before starting. Press Esc to stop and save.')
        ttk.Label(frame, textvariable=self.status, wraplength=540, style='Muted.TLabel').grid(row=10, column=0, columnspan=3, sticky='w', pady=8)
        actions = ttk.Frame(frame)
        actions.grid(row=11, column=0, columnspan=3, sticky='w')
        self.start_button = ttk.Button(actions, text='Start experiment', command=self.start, style='Accent.TButton')
        self.start_button.pack(side='left')
        ttk.Button(actions, text='Close / Stop', command=self.close).pack(side='left', padx=6)
        self.analysis_button = ttk.Button(actions, text='Analyze session', state='disabled', command=self.analyze)
        self.analysis_button.pack(side='left')

    def file_row(self, row, label, types):
        variable = tk.StringVar(master=self.window)

        def browse():
            path = filedialog.askopenfilename(parent=self.window, title=label, filetypes=types + [('All files', '*')])
            if path:
                variable.set(path)

        widgets = (ttk.Label(self.video_form, text=label, style='Card.TLabel'),
                   ttk.Entry(self.video_form, textvariable=variable, width=37),
                   ttk.Button(self.video_form, text='Browse', command=browse))
        for column, widget in enumerate(widgets):
            widget.grid(row=row, column=column, sticky='ew', padx=(0, 6), pady=2)
        return variable, widgets

    def update_video_form(self, _event=None):
        selected = self.task_mode.get()
        native = selected == INTERACTIVE
        self.intro_entry.configure(state='normal' if native else 'disabled')
        if native:
            self.video_form.grid_remove()
            return
        self.video_form.grid()
        custom = selected == CUSTOM
        self.video_form.configure(text='Task schedule' if custom else 'Video files & timing')
        for widget in self.stimulus_widgets:
            if custom:
                widget.grid_remove()
            else:
                widget.grid()
        for clip, widgets in self.clip_widgets.items():
            for widget in widgets:
                if not custom and (clip == 0) == (selected == SINGLE_VIDEO):
                    widget.grid()
                else:
                    widget.grid_remove()
        if custom:
            self.video_help.set('Save a template to edit the two labels, cue text, timings and held-out block. '
                                'A blank cue displays the condition name, or a fixation cross for Rest.')
        else:
            timing = ('Times are relative to the start of the video.' if selected == SINGLE_VIDEO else
                      'Times restart at zero for each clip. The app adds a 15 s break between clips.')
            self.video_help.set(timing + ' Leave a video blank for a placeholder. A stimulus CSV uses block,onset_s,number.')

    def timeline_template(self):
        path = filedialog.asksaveasfilename(parent=self.window, title='Save timeline CSV', initialfile='video-timeline.csv',
                                            defaultextension='.csv', filetypes=[('CSV', '*.csv')], confirmoverwrite=True)
        if not path:
            return
        try:
            intervals = default_video_intervals(self.task_mode.get())
            write_csv(Path(path), (*TIMELINE_FIELDS, 'cue'),
                      ((item.block, item.condition, item.start, item.end, 'test' if item.block == 5 else 'train',
                        *item.trims, item.cue) for item in intervals))
        except OSError as exc:
            messagebox.showerror('Could not save timeline', str(exc), parent=self.window)

    def choose_folder(self):
        path = filedialog.askdirectory(parent=self.window, title='Select output folder')
        if path:
            self.variables['folder'].set(path)

    def start(self):
        values = {key: var.get().strip() for key, var in self.variables.items()}
        task = self.task_mode.get()
        seed = random.SystemRandom().randrange(2**32)
        try:
            video = float(values['video']) if task == INTERACTIVE else 0
            chunk = float(values['chunk'])
            if not 0 <= video <= 3600 or not 2 <= chunk <= 16:
                raise ValueError('Use 0–3600 s for the intro and 2–16 s for EEG windows.')
            if not values['folder']:
                raise ValueError('Select an output folder.')
            if self.mode.get() == 'lsl' and not values['stream']:
                raise ValueError('Enter the stream name shown in Unicorn LSL.')
            clips = {}
            if task == INTERACTIVE:
                stages, labels, test_block = make_protocol(seed, video), CONDITIONS, 5
            else:
                timeline = self.optional_file(self.timeline)
                stimuli = self.optional_file(self.stimulus) if task != CUSTOM else None
                stages, labels, test_block = timeline_protocol(task, timeline, stimuli)
                relevant = set(stage.clip for stage in stages if stage.clip is not None)
                clips = {i: self.optional_file(self.clip_variables[i]) for i in relevant}
                if any(clips.values()) and timeline is None:
                    raise ValueError('Select a condition timeline CSV for video playback. Save a template to get started.')
            base = Path(values['folder']).expanduser()
            base.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime('EEG_%Y%m%d_%H%M%S_')
            folder = Path(tempfile.mkdtemp(prefix=stamp, dir=base))
            journal = (folder / 'events.csv').open('w', newline='', encoding='utf-8')
        except (OSError, TypeError, AttributeError, ValueError, csv.Error) as exc:
            messagebox.showerror('Experiment settings', str(exc), parent=self.window)
            return

        self.folder, self.journal = folder, journal
        self.event_writer = csv.DictWriter(journal, fieldnames=EVENT_FIELDS)
        self.event_writer.writeheader()
        self.journal.flush()
        self.mode_name = self.mode.get()
        self.labels = labels
        self.clips = clips
        self.has_video = any(clips.values())
        self.rate = 10 if self.mode_name == 'synthetic' and not self.has_video else 1
        self.perf_origin = time.perf_counter()
        self.unix_origin = time.time()
        self.clock_origin = None
        self.events, self.marker_code, self.offset = [], 0, 0.0
        self.current = None
        self.digit_onset = None
        self.answered = False
        self.result = None
        self.window_samples = round(chunk * FS)
        self.stages = iter(stages)
        self.expected_segments = sum(stage.starts_condition for stage in stages)
        self.info = {'subject': values['subject'], 'mode': self.mode_name, 'seed': seed,
                     'serial': values['serial'], 'intro_placeholder_s': video, 'speed': self.rate,
                     'task_source': task, 'video_playback': self.has_video,
                     'conditions': list(labels), 'test_block': test_block,
                     'lsl_stream': values['stream'] if self.mode_name == 'lsl' else None,
                     'clips': {clip: path.name if path else None for clip, path in clips.items()}}
        factories = {'synthetic': lambda: SyntheticSource(self.now), 'unicorn': lambda: UnicornSource(values['serial']),
                     'lsl': lambda: LslSource(values['stream'], self.now)}
        factory = factories[self.mode_name]
        self.capture = Capture(folder / 'eeg.csv', factory)
        self.state = 'connecting'
        self.status.set('Waiting for EEG samples…')
        self.start_button.configure(state='disabled')
        self.analysis_button.configure(state='disabled')
        threading.Thread(target=self.capture.run, daemon=True).start()
        self.ready_deadline = time.perf_counter() + 30
        self.window.after(50, self.wait_ready)

    @staticmethod
    def optional_file(variable):
        name = variable.get().strip()
        if not name:
            return None
        path = Path(name).expanduser()
        if not path.is_file():
            raise ValueError(f'File not found: {path}')
        return path

    def now(self):
        return self.unix_origin + (time.perf_counter() - self.perf_origin) * self.rate

    def wait_ready(self):
        if self.state != 'connecting':
            return
        if self.capture.done.is_set() or time.perf_counter() > self.ready_deadline:
            self.finish(False, self.capture.failure or 'Timed out while waiting for valid EEG samples.')
        elif self.capture.ready.is_set():
            self.show_screen()
        else:
            self.window.after(50, self.wait_ready)

    def show_screen(self):
        self.state = 'running'
        self.screen = tk.Toplevel(self.window)
        self.screen.configure(background='#10151d')
        self.screen.attributes('-fullscreen', True)
        self.screen.protocol('WM_DELETE_WINDOW', self.abort)
        self.screen.bind('<Escape>', lambda event: self.abort())
        self.screen.bind('<KeyPress>', self.on_key, add='+')
        self.screen.grab_set()
        self.screen.focus_force()
        self.display = tk.Label(self.screen, bg='#10151d', fg='#f7f7f7', justify='center',
                                wraplength=int(self.screen.winfo_screenwidth() * 0.84))
        self.display.place(relx=0.5, rely=0.48, anchor='center')
        self.hint = tk.Label(self.screen, bg='#10151d', fg='#c2d0e0', font=('TkDefaultFont', 24))
        self.hint.place(relx=0.5, rely=0.75, anchor='center')
        self.clock_origin = self.now()
        self.advance()

    def record(self, event, stage=None, *, when=None, planned=None, pulse=False, **extra):
        if when is None:
            when = self.now()
        row = {'event': event, 'host_unix_s': when, 'planned_s': planned, **extra}
        if stage is not None:
            row.update(block=stage.block, condition=stage.condition, trial=stage.trial or None,
                       number=stage.number, target=None if stage.target is None else int(stage.target))
            if stage.trims is not None and event == 'condition_start':
                row['trims'] = stage.trims
            if stage.clip is not None:
                path = self.clips[stage.clip]
                row['video_file'] = path.name if path else 'placeholder'
                row['video_time_s'] = self.player.position() if self.player else max(0.0, when - self.clip_started)
        if pulse:
            self.marker_code += 1
            row['marker'] = self.marker_code
            self.capture.markers.put(self.marker_code)
        self.events.append(row)
        self.event_writer.writerow({key: row.get(key) for key in EVENT_FIELDS})
        self.journal.flush()

    def advance(self):
        self.timer = None
        if self.state != 'running':
            return
        if self.capture.done.is_set():
            self.finish(False, self.capture.failure or 'The EEG stream stopped.')
            return
        previous = self.current
        if self.player is not None and self.player.position() < self.offset - self.clip_offset:
            remaining = self.offset - self.clip_offset - self.player.position()
            if not self.player.finished():
                self.timer = self.window.after(8, self.advance)
                return
            if remaining > 0.05:
                self.finish(False, 'The video ended before the next timeline boundary.')
                return
        when = self.now()
        if previous is not None:
            if previous.kind in ('fixation', 'video') and previous.target is not None and not self.answered:
                self.record('no_response', previous, when=when)
            if previous.ends_condition:
                self.record('condition_end', previous, when=when, planned=self.offset, pulse=True)
            if previous.kind == 'video_placeholder':
                self.record('video_placeholder_end', when=when, planned=self.offset, pulse=True)
        stage = next(self.stages, None)
        self.current = None
        clip = stage.clip if stage else None
        if self.clip_id != clip:
            if previous is not None and previous.clip is not None:
                self.record('video_end', previous, when=when, planned=self.offset, pulse=True)
            self.close_player()
            if clip is not None:
                self.clip_id, self.clip_offset = clip, self.offset
                self.clip_started = when
                if self.clips[clip]:
                    try:
                        self.player = VideoPlayer(self.clips[clip])
                    except Exception as exc:
                        self.finish(False, f'Could not open video: {exc}')
                        return
                    self.render('Loading video…', 42)
                    self.poll_video(stage)
                    return
                self.record('video_start', stage, when=when, planned=self.offset, pulse=True)
        self.activate_stage(stage)

    def poll_video(self, initial=None):
        self.video_after = None
        if self.state != 'running' or self.player is None:
            return
        try:
            frame = self.player.read()
            if frame is not None:
                frame.thumbnail((self.screen.winfo_screenwidth(), self.screen.winfo_screenheight()), Image.Resampling.BILINEAR)
                self.video_image = ImageTk.PhotoImage(frame, master=self.screen)
                self.display.configure(image=self.video_image, text='')
                self.display.place_configure(rely=0.5)
                self.hint.configure(text='')
                if initial is not None:
                    self.screen.update_idletasks()
                    self.clip_started = self.now()
                    self.record('video_start', initial, when=self.clip_started, planned=self.offset, pulse=True)
                    self.activate_stage(initial)
                    initial = None
            if initial is not None and (self.player.eof or time.perf_counter() - self.player.last_frame_at > 10):
                raise RuntimeError('The video did not produce a frame.')
            if self.capture.done.is_set():
                self.finish(False, self.capture.failure or 'The EEG stream stopped.')
                return
        except Exception as exc:
            self.finish(False, f'Video playback stopped: {exc}')
            return
        if not self.player.eof:
            self.video_after = self.window.after(10, lambda: self.poll_video(initial))

    def close_player(self):
        if self.video_after is not None:
            self.window.after_cancel(self.video_after)
            self.video_after = None
        if self.player is not None:
            self.player.close()
            self.player = None
        self.clip_id = None

    def activate_stage(self, stage):
        self.current = stage
        if stage is None:
            self.render('Experiment complete', 54)
        elif stage.kind in ('rest', 'fixation'):
            self.render('+', 116, self.task_hint(stage))
        elif stage.kind == 'digit':
            self.render(str(stage.number), 116, self.task_hint(stage))
        elif stage.kind == 'instructions':
            self.render('3-back instructions\n\nSame as three numbers ago: O\nDifferent: X\nWatch the first three numbers.', 43)
        elif stage.kind == 'video_placeholder':
            self.render('▶\nVideo placeholder', 52, f'Practice starts in {stage.duration:g} s')
        elif stage.kind == 'video' and self.player is None:
            context = f'Block {stage.block}' if stage.clip else 'Full session'
            self.render('▶\nVideo placeholder', 52, f'{context}  ·  {stage.condition or "Interlude"}')
        elif stage.kind == 'custom':
            self.render(stage.cue or ('+' if stage.condition == 'Rest' else stage.condition),
                        116 if stage.condition == 'Rest' and not stage.cue else 49)
        elif stage.kind == 'prepare':
            self.render('Main experiment starting', 52)
        elif stage.kind == 'transition':
            self.render('Take a short break', 52)
        when = self.now()
        if stage is None:
            self.record('experiment_end', when=when, planned=self.offset, pulse=True)
            self.timer = self.window.after(550, lambda: self.finish(True))
            return
        if stage.starts_condition:
            self.record('condition_start', stage, when=when, planned=self.offset, pulse=True)
        if stage.kind == 'digit' or stage.kind == 'video' and stage.trial:
            self.digit_onset, self.answered = when, False
        event = 'video_digit' if stage.kind == 'video' and stage.trial else stage.kind
        self.record(event, stage, when=when, planned=self.offset,
                    pulse=event in ('digit', 'video_digit', 'video_placeholder'))
        self.offset += stage.duration
        if self.player is not None:
            pending = 8
        else:
            deadline = when + stage.duration if self.has_video else self.clock_origin + self.offset
            pending = max(0, math.ceil((deadline - self.now()) / self.rate * 1000))
        self.timer = self.window.after(pending, self.advance)

    def render(self, title, size, hint=''):
        self.display.configure(text=title, image='', font=('TkDefaultFont', size))
        self.display.place_configure(rely=0.48)
        self.hint.configure(text=hint)
        self.screen.update_idletasks()

    @staticmethod
    def task_hint(stage):
        if stage.condition != '3-back':
            return ''
        prefix = 'Practice  ·  ' if stage.block == 0 else ''
        return prefix + ('Watch the first three numbers' if stage.trial <= 3 else 'Same: O     Different: X')

    def on_key(self, event):
        stage = self.current
        key = event.keysym.lower()
        if self.state != 'running' or stage is None or key not in ('o', 'x'):
            return
        if stage.kind in ('video', 'custom') and stage.condition == self.labels[1] and not stage.trial:
            self.record('response', stage, pulse=True, key=key.upper())
            return
        if stage.target is None or self.answered:
            return
        when = self.now()
        self.answered = True
        self.record('response', stage, when=when, pulse=True, key=key.upper(),
                    correct=int((key == 'o') == stage.target), rt_ms=round((when - self.digit_onset) * 1000, 3))

    def abort(self):
        if self.state in ('connecting', 'running'):
            self.record('experiment_aborted', pulse=self.state == 'running')
            self.finish(False, 'Stopped by operator.')

    def finish(self, complete, reason=''):
        if self.state not in ('connecting', 'running'):
            return
        self.state = 'saving'
        if self.timer is not None:
            self.window.after_cancel(self.timer)
            self.timer = None
        self.close_player()
        if self.screen is not None:
            self.screen.destroy()
            self.screen = None
        self.window.grab_set()
        self.status.set('Saving recording and EEG windows…')
        self.journal.close()
        self.capture.stop.set()
        self.saved = SimpleQueue()

        def finalize():
            self.capture.done.wait()
            success = complete and not self.capture.failure
            error = self.capture.failure or reason
            self.info.update(complete=success, reason=error)
            try:
                segments, windows = export_session(self.folder, self.capture, self.events,
                                                    self.clock_origin, self.window_samples, self.info)
                if success and segments != self.expected_segments:
                    success = False
                    error = 'Some intervals did not have enough EEG samples.'
                    self.info.update(complete=False, reason=error)
                    (self.folder / 'session.json').write_text(json.dumps(self.info, ensure_ascii=False, indent=2), encoding='utf-8')
                self.saved.put((success, error, windows))
            except Exception as exc:
                self.saved.put((False, str(exc), None))

        threading.Thread(target=finalize, daemon=True).start()
        self.window.after(100, self.check_save)

    def check_save(self):
        try:
            complete, reason, windows = self.saved.get_nowait()
        except Empty:
            self.window.after(100, self.check_save)
            return
        self.state = 'idle'
        self.start_button.configure(state='normal')
        if complete:
            self.status.set(f'Saved {windows} EEG windows\n{self.folder}')
            self.result = (self.folder, self.window_samples / FS)
            self.analysis_button.configure(state='normal')
        else:
            summary = f'Partial recording · {windows} EEG windows' if windows is not None else 'Window export failed'
            self.status.set(f'{summary}\n{reason}\n{self.folder}')

    def analyze(self):
        folder, seconds = self.result
        self.window.destroy()
        self.open_recording(folder, seconds)

    def close(self):
        if self.state == 'idle':
            self.window.destroy()
        else:
            self.abort()
