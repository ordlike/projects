"""Full-screen n-back protocol, Unicorn acquisition, and session export."""

import csv
import json
import math
import random
import tempfile
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from queue import Empty, Full, Queue, SimpleQueue

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets


FS = 250
UNICORN_CHANNELS = ('Fz', 'C3', 'Cz', 'C4', 'Pz', 'PO7', 'Oz', 'PO8')
CONDITIONS = ('Rest', '3-back')
INTERACTIVE, TWO_BACK, TWO_DIGIT_MULTIPLICATION, MULTIPLICATION, ADDITION, SINGLE_VIDEO, BLOCK_VIDEOS, CUSTOM = TASK_MODES = (
    'Interactive 3-back', 'Interactive 2-back', '2-digit multiplication', '3-digit multiplication', '3-digit addition',
    'Single timeline video', 'Videos by block', 'Custom task',
)
N_BACK_DEPTH = {INTERACTIVE: 3, TWO_BACK: 2}
ARITHMETIC = {TWO_DIGIT_MULTIPLICATION: (10, 99, '×'), MULTIPLICATION: (100, 999, '×'), ADDITION: (100, 999, '+')}
BUILTIN_LABELS = {
    INTERACTIVE: '3-back', TWO_BACK: '2-back', TWO_DIGIT_MULTIPLICATION: '2-digit multiplication',
    MULTIPLICATION: 'Multiplication', ADDITION: '3-digit addition',
}
TIMELINE_FIELDS = ('block', 'condition', 'start_s', 'end_s', 'split', 'trim_start_s', 'trim_end_s')
EVENT_FIELDS = ('event', 'block', 'condition', 'trial', 'number', 'target', 'key', 'correct',
                'rt_ms', 'planned_s', 'video_file', 'video_time_s', 'host_unix_s',
                'sample', 'marker_sample', 'marker', 'problem', 'answer', 'expected_answer')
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
    operands: tuple[int, int] | None = None
    operator: str = ''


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


def read_timeline(path, *, session_test_block=None):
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

    if session_test_block is not None:
        test_block = session_test_block
        if len(names) > 2 or any(split != ('test' if block == test_block else 'train')
                                 for block, split in splits.items()):
            raise ValueError('The saved segment labels or train/test assignments are invalid.')
    elif len(names) != 2 or len(splits) < 3:
        raise ValueError('Use two condition names, at least two training blocks and one test block.')
    elif any(splits.values()):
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


@dataclass(frozen=True)
class ProtocolTiming:
    instructions: float = 8
    practice: float = 24
    prepare: float = 5
    block_break: float = 15
    train_blocks: int = 4
    train_rest: float = 60
    train_task: float = 60
    test_pairs: int = 4
    test_rest: float = 30
    test_task: float = 30
    train_head: float = 8
    train_tail: float = 4
    test_head: float = 8
    test_tail: float = 6
    digit: float = .5
    fixation: float = 1.5
    problem: float = 30
    problem_gap: float = 0

    def trims(self, final):
        return (self.test_head, self.test_tail) if final else (self.train_head, self.train_tail)


@dataclass(frozen=True)
class ExperimentPlan:
    stages: list[Stage]
    labels: tuple[str, str]
    test_block: int
    clips: dict[int, Path | None]
    timing: ProtocolTiming
    intro: float = 0


def task_stages(rng, block, duration, *, task=INTERACTIVE, timing=ProtocolTiming(), trims=None):
    label = BUILTIN_LABELS[task]
    duration_ms = round(duration * 1000)
    if task in ARITHMETIC:
        minimum, maximum, operator = ARITHMETIC[task]
        step = round(timing.problem * 1000)
        gap = round(timing.problem_gap * 1000)
        for trial, onset in enumerate(range(0, duration_ms, step + gap), 1):
            shown = min(step, duration_ms - onset)
            pause = min(gap, duration_ms - onset - shown)
            last = onset + shown + pause == duration_ms
            operands = (rng.randint(minimum, maximum), rng.randint(minimum, maximum))
            yield Stage('problem', shown / 1000, block, label, trial, operands=operands,
                        starts_condition=bool(block and trial == 1), ends_condition=bool(block and last and not pause),
                        trims=trims, operator=operator)
            if pause:
                yield Stage('task_pause', pause / 1000, block, label, ends_condition=bool(block and last))
        return

    depth = N_BACK_DEPTH[task]
    digit_ms, fixation_ms = round(timing.digit * 1000), round(timing.fixation * 1000)
    count, remainder = divmod(duration_ms, digit_ms + fixation_ms)
    if count <= depth:
        raise ValueError(f'{label} needs at least {depth + 1} complete trials in each task or practice period.')
    targets = set(rng.sample(range(depth, count), round(.3 * (count - depth))))
    digits = []
    for i in range(count):
        previous = digits[i - depth] if i >= depth else None
        digit = previous if i in targets else rng.choice([n for n in range(1, 10) if n != previous])
        digits.append(digit)
        target = i in targets if i >= depth else None
        last = bool(block and i == count - 1 and not remainder)
        yield Stage('digit', digit_ms / 1000, block, label, i + 1, digit, target,
                    starts_condition=bool(block and i == 0), ends_condition=last and not fixation_ms, trims=trims)
        if fixation_ms:
            yield Stage('fixation', fixation_ms / 1000, block, label, i + 1, digit, target, ends_condition=last)
    if remainder:
        yield Stage('task_pause', remainder / 1000, block, label, ends_condition=bool(block))


def make_protocol(seed, video_seconds, *, task=INTERACTIVE, timing=ProtocolTiming()):
    rng = random.Random(seed)
    label = BUILTIN_LABELS[task]
    stages = []
    if timing.instructions:
        stages.append(Stage('instructions', timing.instructions))
    if video_seconds:
        stages.append(Stage('video_placeholder', video_seconds))
    if timing.practice:
        stages.extend(task_stages(rng, 0, timing.practice, task=task, timing=timing))
    if timing.prepare:
        stages.append(Stage('prepare', timing.prepare))

    evaluation = ['Rest'] * timing.test_pairs + [label] * timing.test_pairs
    rng.shuffle(evaluation)
    test_block = timing.train_blocks + 1
    for block in range(1, test_block + 1):
        if block > 1 and timing.block_break:
            stages.append(Stage('transition', timing.block_break, block))
        final = block == test_block
        order = evaluation if final else ('Rest', label) if block % 2 else (label, 'Rest')
        trims = timing.trims(final)
        for condition in order:
            if condition == 'Rest':
                seconds = timing.test_rest if final else timing.train_rest
                stages.append(Stage('rest', seconds, block, condition, starts_condition=True, ends_condition=True,
                                    trims=trims))
            else:
                seconds = timing.test_task if final else timing.train_task
                stages.extend(task_stages(rng, block, seconds, task=task, timing=timing, trims=trims))
    return stages


def preview_rows(stages, test_block):
    time_s = 0.0
    rows = []
    inside_condition = False
    names = {'instructions': 'Instructions', 'video_placeholder': 'Intro placeholder',
             'prepare': 'Get ready', 'transition': 'Break', 'video': 'Video interlude'}
    for stage in stages:
        end = time_s + stage.duration
        phase = f'Block {stage.block} · ' + ('Final evaluation' if stage.block == test_block else 'Training')
        if stage.starts_condition:
            rows.append((time_s, end, phase, stage.condition))
            inside_condition = True
        elif inside_condition or (not stage.block and stage.condition and rows and rows[-1][2] == 'Practice'):
            first, _, phase, name = rows[-1]
            rows[-1] = (first, end, phase, name)
        elif not stage.block and stage.condition:
            rows.append((time_s, end, 'Practice', stage.condition))
        else:
            rows.append((time_s, end, 'Setup' if not stage.block else phase, names[stage.kind]))
        if stage.ends_condition:
            inside_condition = False
        time_s = end
    return rows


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


def timeline_protocol(mode, timeline_path=None, stimulus_path=None, *, block_break=15):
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
            if block_break:
                stages.append(Stage('transition', block_break, block))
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


class SharedLslSource:
    """Subscribe to unfiltered batches from the plotter's existing LSL inlet."""

    def __init__(self, receiver):
        self.receiver = receiver
        self.batches = Queue(maxsize=512)
        self.overflow = threading.Event()

    def start(self):
        from pylsl import local_clock

        clock_pairs = [(local_clock(), time.time(), local_clock()) for _ in range(5)]
        before, wall, after = min(clock_pairs, key=lambda pair: pair[2] - pair[0])
        self.offset = wall - (before + after) / 2
        self.receiver.subscribe(self.receive)

    def receive(self, samples, timestamps):
        try:
            self.batches.put_nowait((samples, timestamps))
        except Full:
            self.overflow.set()

    def read(self):
        if self.overflow.is_set():
            raise RuntimeError('The EEG capture fell behind the live stream.')
        batches = []
        while True:
            try:
                batches.append(self.batches.get_nowait())
            except Empty:
                break
        if batches:
            samples, timestamps = zip(*batches)
            data = np.concatenate(samples)
            times = np.concatenate(timestamps) + self.offset
        else:
            data = np.empty((0, 17))
            times = np.empty(0)
        counters = data[:, 15]
        if not np.isfinite(counters).all() or np.any(counters != np.rint(counters)):
            raise RuntimeError('Unicorn LSL sent invalid sample counters.')
        return Batch(data[:, :8], data[:, 16] == 1, times,
                     counters.astype(np.int64), np.zeros(len(data), dtype=int))

    def marker(self, value):
        # The exported event is matched to the EEG timestamp after acquisition.
        pass

    def close(self):
        self.receiver.unsubscribe(self.receive)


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
        width, height = image.get_size()
        stride = image.get_linesizes()[0]
        return QtGui.QImage(bytes(image.to_bytearray()[0]), width, height, stride,
                            QtGui.QImage.Format.Format_RGB888).copy()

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


def export_session(folder, capture, events, origin, window_samples, info, *, ended=None):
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
        if start is not None and ended is not None and not info['complete']:
            first = start['sample'] if info['video_playback'] else clock_sample + round(start['planned_s'] * FS)
            last = int(np.searchsorted(times, ended))
            if first is not None:
                first = max(first, segments[-1][3]) if segments else first
                if 0 <= first < last:
                    block = start['block']
                    trims = start.get('trims', condition_trims(block, info['test_block']))
                    segments.append((block, start['condition'], first, last, trims))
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


class StimulusScreen(QtWidgets.QDialog):
    def __init__(self, experiment):
        super().__init__(experiment)
        self.experiment = experiment
        self.setWindowTitle('EEG stimulus')
        self.setWindowModality(QtCore.Qt.WindowModality.ApplicationModal)
        self.setStyleSheet('QDialog { background: #10151d; } QLabel { color: #f7f7f7; }')
        self.pages = QtWidgets.QStackedLayout(self)
        self.pages.setContentsMargins(0, 0, 0, 0)
        cues = QtWidgets.QWidget()
        layout = QtWidgets.QGridLayout(cues)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        for row, stretch in enumerate((22, 52, 2, 12, 12)):
            layout.setRowStretch(row, stretch)
        for column, stretch in enumerate((8, 84, 8)):
            layout.setColumnStretch(column, stretch)
        self.display = QtWidgets.QLabel(alignment=QtCore.Qt.AlignmentFlag.AlignCenter, wordWrap=True,
                                        textFormat=QtCore.Qt.TextFormat.PlainText)
        self.display.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Ignored)
        self.hint = QtWidgets.QLabel(alignment=QtCore.Qt.AlignmentFlag.AlignCenter)
        self.hint.setStyleSheet('color: #c2d0e0; font-size: 24pt;')
        layout.addWidget(self.display, 1, 1)
        layout.addWidget(self.hint, 3, 1)
        self.pages.addWidget(cues)
        self.video = QtWidgets.QLabel(alignment=QtCore.Qt.AlignmentFlag.AlignCenter)
        self.video.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Ignored)
        self.pages.addWidget(self.video)
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)

    def render(self, title, size, hint):
        self.display.setStyleSheet(f'font-size: {size}pt;')
        self.display.setText(title)
        self.hint.setText(hint)
        self.pages.setCurrentIndex(0)
        self.display.repaint()
        self.hint.repaint()

    def show_frame(self, frame):
        pixmap = QtGui.QPixmap.fromImage(frame)
        self.pages.setCurrentWidget(self.video)
        self.video.setPixmap(pixmap.scaled(self.size(), QtCore.Qt.AspectRatioMode.KeepAspectRatio,
                                          QtCore.Qt.TransformationMode.SmoothTransformation))
        self.video.repaint()

    def keyPressEvent(self, event):
        if not event.isAutoRepeat() and self.experiment.on_key(event.text().lower()):
            event.accept()
        else:
            super().keyPressEvent(event)

    def reject(self):
        self.experiment.abort()


class ExperimentDialog(QtWidgets.QDialog):
    def __init__(self, parent, open_recording, live_source):
        super().__init__(parent)
        self.open_recording = open_recording
        self.live_source = live_source
        self.setWindowTitle('Run experiment')
        self.setWindowModality(QtCore.Qt.WindowModality.WindowModal)
        self.resize(830, 820)
        self.screen = None
        self.capture = None
        self.session_video = None
        self.player = None
        self.clip_id = None
        self.state = 'idle'
        self.result = None
        self.mode_name = None
        self.stage_timer = QtCore.QTimer(self, singleShot=True, timerType=QtCore.Qt.TimerType.PreciseTimer)
        self.stage_timer.timeout.connect(self.advance)
        self.completion_timer = QtCore.QTimer(self, singleShot=True, interval=550)
        self.completion_timer.timeout.connect(lambda: self.finish(True))
        self.video_timer = QtCore.QTimer(self, interval=10, timerType=QtCore.Qt.TimerType.PreciseTimer)
        self.video_timer.timeout.connect(self.poll_video)
        self.ready_timer = QtCore.QTimer(self, interval=50)
        self.ready_timer.timeout.connect(self.wait_ready)
        self.save_timer = QtCore.QTimer(self, interval=100)
        self.save_timer.timeout.connect(self.check_save)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 16)
        self.preview_timer = QtCore.QTimer(self, singleShot=True, interval=120)
        self.preview_timer.timeout.connect(self.refresh_preview)
        settings_scroll = QtWidgets.QScrollArea(widgetResizable=True)
        settings_scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.settings = QtWidgets.QWidget()
        settings_scroll.setWidget(self.settings)
        layout.addWidget(settings_scroll, 1)
        setup = QtWidgets.QVBoxLayout(self.settings)
        setup.setContentsMargins(0, 0, 8, 0)
        form = QtWidgets.QGridLayout()
        form.setColumnStretch(1, 1)
        setup.addLayout(form)
        self.task_mode = QtWidgets.QComboBox()
        self.task_mode.addItems(TASK_MODES)
        form.addWidget(QtWidgets.QLabel('Task source'), 0, 0)
        form.addWidget(self.task_mode, 0, 1)
        self.mode = QtWidgets.QComboBox()
        for label, value in (('Current Unicorn LSL connection', 'lsl'), ('Direct Unicorn', 'unicorn'),
                             ('Synthetic rehearsal', 'synthetic')):
            self.mode.addItem(label, value)
        form.addWidget(QtWidgets.QLabel('EEG source'), 1, 0)
        form.addWidget(self.mode, 1, 1)
        fields = (('subject', 'Participant code', 'P001'), ('serial', 'Unicorn serial (optional)', ''),
                  ('video', 'Intro placeholder (s)', '8'), ('chunk', 'EEG window length (s)', '4'),
                  ('folder', 'Output folder', str(Path.home() / 'EEG-sessions')))
        self.fields = {}
        for row, (name, label, value) in enumerate(fields, start=2):
            entry = QtWidgets.QLineEdit(value)
            self.fields[name] = entry
            form.addWidget(QtWidgets.QLabel(label), row, 0)
            form.addWidget(entry, row, 1)
        folder = QtWidgets.QPushButton('Browse')
        folder.clicked.connect(self.choose_folder)
        form.addWidget(folder, 6, 2)

        self.speed_label = QtWidgets.QLabel('Rehearsal speed')
        self.rehearsal_speed = QtWidgets.QComboBox()
        for speed in (1, 2, 5, 10):
            self.rehearsal_speed.addItem('1× (real time)' if speed == 1 else f'{speed}×', speed)
        self.rehearsal_speed.setToolTip('Applies to synthetic rehearsals. Video files always play at 1×.')
        form.addWidget(self.speed_label, 7, 0)
        form.addWidget(self.rehearsal_speed, 7, 1)

        self.record_camera = QtWidgets.QCheckBox('Record participant camera')
        self.camera_index = QtWidgets.QSpinBox()
        self.camera_index.setRange(0, 15)
        self.camera_index.setPrefix('Camera ')
        self.camera_index.setToolTip('Camera 0 is the default. Change the index to select another device.')
        self.record_camera.toggled.connect(self.update_source)
        form.addWidget(self.record_camera, 8, 0, 1, 2)
        form.addWidget(self.camera_index, 8, 2)

        self.seed_label = QtWidgets.QLabel('Random seed (optional)')
        self.seed = QtWidgets.QLineEdit(placeholderText='Blank uses a new seed each run')
        self.seed.setMaxLength(10)
        form.addWidget(self.seed_label, 9, 0)
        form.addWidget(self.seed, 9, 1)
        self.response_label = QtWidgets.QLabel('Participant response')
        self.response_mode = QtWidgets.QComboBox()
        self.response_mode.addItem('Mental only', 'mental')
        self.response_mode.addItem('O/X keys', 'ox')
        self.response_mode.currentIndexChanged.connect(lambda _: self.preview_timer.start())
        form.addWidget(self.response_label, 10, 0)
        form.addWidget(self.response_mode, 10, 1)
        self.timing_box = self.timing_editor()
        setup.addWidget(self.timing_box)

        self.video_form = QtWidgets.QGroupBox('Video files & timing')
        self.video_grid = QtWidgets.QGridLayout(self.video_form)
        self.video_grid.setColumnStretch(1, 1)
        setup.addWidget(self.video_form)
        self.clips_inputs = {}
        for clip in range(6):
            label = 'Full session video' if clip == 0 else f'Block {clip} video'
            self.clips_inputs[clip] = self.file_row(clip, label, 'Video (*.mp4 *.mov *.mkv *.avi *.webm)')
        self.timeline, _ = self.file_row(6, 'Condition timeline CSV', 'CSV (*.csv)')
        self.stimulus, self.stimulus_widgets = self.file_row(7, '3-back stimulus CSV (optional)', 'CSV (*.csv)')
        template = QtWidgets.QPushButton('Save timeline template')
        template.clicked.connect(self.timeline_template)
        self.video_grid.addWidget(template, 8, 0, 1, 2, QtCore.Qt.AlignmentFlag.AlignLeft)
        self.video_help = QtWidgets.QLabel(wordWrap=True)
        self.video_grid.addWidget(self.video_help, 9, 0, 1, 3)

        setup.addStretch()
        preview = QtWidgets.QGroupBox('Timeline preview')
        preview_layout = QtWidgets.QVBoxLayout(preview)
        self.preview_note = QtWidgets.QLabel(wordWrap=True)
        preview_layout.addWidget(self.preview_note)
        self.preview = QtWidgets.QTableWidget(0, 4)
        self.preview.setHorizontalHeaderLabels(('Start (s)', 'End (s)', 'Phase', 'Participant screen'))
        self.preview.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.preview.verticalHeader().hide()
        self.preview.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.Stretch)
        self.preview.setMinimumHeight(173)
        self.preview.setMaximumHeight(205)
        preview_layout.addWidget(self.preview)
        layout.addWidget(preview)

        self.status = QtWidgets.QLabel(wordWrap=True)
        self.status.setObjectName('muted')
        layout.addWidget(self.status)
        actions = QtWidgets.QHBoxLayout()
        self.start_button = QtWidgets.QPushButton('Start experiment', clicked=self.start)
        self.start_button.setObjectName('primary')
        actions.addWidget(self.start_button)
        actions.addWidget(QtWidgets.QPushButton('Close / Stop', clicked=self.reject))
        self.analysis_button = QtWidgets.QPushButton('Analyze session', clicked=self.analyze)
        self.analysis_button.setEnabled(False)
        actions.addWidget(self.analysis_button)
        self.output_button = QtWidgets.QPushButton('Open session folder', clicked=self.open_output)
        self.output_button.setEnabled(False)
        actions.addWidget(self.output_button)
        actions.addStretch()
        layout.addLayout(actions)
        self.task_mode.currentTextChanged.connect(self.update_video_form)
        self.mode.currentIndexChanged.connect(self.update_source)
        for field in (self.seed, self.fields['video'], self.fields['chunk'], self.timeline, self.stimulus,
                      *(entry for entry, _ in self.clips_inputs.values())):
            field.textChanged.connect(lambda _: self.preview_timer.start())
        self.update_video_form()
        self.update_source()
        self.preview_timer.stop()
        self.refresh_preview()

    def timing_editor(self):
        box = QtWidgets.QGroupBox('Protocol timing')
        grid = QtWidgets.QGridLayout(box)
        defaults = ProtocolTiming()
        self.timing_fields = {}
        specs = (
            ('instructions', 'Instructions (s)', 0, 600), ('practice', 'Practice (s)', 0, 600),
            ('prepare', 'Get ready (s)', 0, 600), ('block_break', 'Between blocks (s)', 0, 600),
            ('train_blocks', 'Training blocks', 2, 20), ('test_pairs', 'Evaluation pairs', 1, 20),
            ('train_rest', 'Training Rest (s)', .1, 1800), ('train_task', 'Training task (s)', .1, 1800),
            ('train_head', 'Training trim start (s)', 0, 600), ('train_tail', 'Training trim end (s)', 0, 600),
            ('test_rest', 'Evaluation Rest (s)', .1, 1800), ('test_task', 'Evaluation task (s)', .1, 1800),
            ('test_head', 'Evaluation trim start (s)', 0, 600), ('test_tail', 'Evaluation trim end (s)', 0, 600),
            ('digit', 'Digit display (s)', .05, 60), ('fixation', 'Cross display (s)', 0, 60),
            ('problem', 'Problem display (s)', .1, 600), ('problem_gap', 'Problem gap (s)', 0, 600),
        )
        for i, (name, text, minimum, maximum) in enumerate(specs):
            row, col = divmod(i, 2)
            label = QtWidgets.QLabel(text)
            if name in ('train_blocks', 'test_pairs'):
                field = QtWidgets.QSpinBox()
            else:
                field = QtWidgets.QDoubleSpinBox()
                field.setDecimals(2)
                field.setSingleStep(.1 if name in ('digit', 'fixation') else 1)
            field.setRange(minimum, maximum)
            field.setValue(getattr(defaults, name))
            field.setMinimumWidth(80)
            field.valueChanged.connect(lambda _: self.preview_timer.start())
            self.timing_fields[name] = (label, field)
            grid.addWidget(label, row, col*2)
            grid.addWidget(field, row, 1 + col*2)
        return box

    def build_plan(self, seed):
        mode = self.task_mode.currentText()
        timing = ProtocolTiming(**{key: field.value() for key, (_, field) in self.timing_fields.items()})
        if mode in BUILTIN_LABELS:
            intro = float(self.fields['video'].text())
            if not 0 <= intro <= 3600:
                raise ValueError('Use 0–3600 s for the intro placeholder.')
            stages = make_protocol(seed, intro, task=mode, timing=timing)
            return ExperimentPlan(stages, ('Rest', BUILTIN_LABELS[mode]), timing.train_blocks + 1, {}, timing, intro)
        timeline = self.optional_file(self.timeline)
        stimuli = self.optional_file(self.stimulus) if mode != CUSTOM else None
        stages, labels, test_block = timeline_protocol(mode, timeline, stimuli, block_break=timing.block_break)
        relevant = {stage.clip for stage in stages if stage.clip is not None}
        clips = {i: self.optional_file(self.clips_inputs[i][0]) for i in relevant}
        if any(clips.values()) and timeline is None:
            raise ValueError('Select a condition timeline CSV for video playback. Save a template to get started.')
        return ExperimentPlan(stages, labels, test_block, clips, timing)

    def read_seed(self, fallback):
        text = self.seed.text().strip() if self.task_mode.currentText() in BUILTIN_LABELS else ''
        if not text:
            return fallback
        if not text.isascii() or not text.isdecimal() or len(text) > 10 or int(text) >= 2**32:
            raise ValueError('Enter a seed from 0 to 4294967295, or leave it blank.')
        return int(text)

    def refresh_preview(self):
        self.preview.setRowCount(0)
        try:
            plan = self.build_plan(self.read_seed(0))
            chunk = float(self.fields['chunk'].text())
            if not 2 <= chunk <= 16:
                raise ValueError('Use 2–16 s for EEG windows.')
        except (OSError, ValueError, csv.Error) as exc:
            self.preview_note.setText(str(exc))
            return
        rows = preview_rows(plan.stages, plan.test_block)
        self.preview.setRowCount(len(rows))
        for row, (start, end, phase, condition) in enumerate(rows):
            for col, value in enumerate((f'{start:.2f}', f'{end:.2f}', phase, condition)):
                self.preview.setItem(row, col, QtWidgets.QTableWidgetItem(value))
        task = self.task_mode.currentText()
        if task in N_BACK_DEPTH:
            detail = (f'Digit {plan.timing.digit:g} s → cross {plan.timing.fixation:g} s per trial. '
                      f'{self.response_mode.currentText()}.')
        elif task in ARITHMETIC:
            detail = f'Problem up to {plan.timing.problem:g} s · gap {plan.timing.problem_gap:g} s. Solve mentally.'
        else:
            detail = ('Condition timing follows the selected CSV or the placeholder schedule. '
                      f'{self.response_mode.currentText()}.')
        if task in BUILTIN_LABELS:
            detail += (f' Fixed seed {self.read_seed(0)}.' if self.seed.text().strip()
                       else ' Example final order · a new seed is drawn at Start.')
            timing = plan.timing
            usable = min(min(timing.train_rest, timing.train_task) - sum(timing.trims(False)),
                         min(timing.test_rest, timing.test_task) - sum(timing.trims(True)))
            if usable < chunk:
                detail += ' Some condition periods are shorter than one EEG window after trimming.'
        total = rows[-1][1] if rows else 0
        self.preview_note.setText(f'Total {total:g} s. {detail}')


    def file_row(self, row, label, file_filter):
        entry = QtWidgets.QLineEdit()

        def browse():
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, label, entry.text(), f'{file_filter};;All files (*)')
            if path:
                entry.setText(path)

        widgets = (QtWidgets.QLabel(label), entry, QtWidgets.QPushButton('Browse', clicked=browse))
        for column, widget in enumerate(widgets):
            self.video_grid.addWidget(widget, row, column)
        return entry, widgets

    def update_source(self):
        mode = self.mode.currentData()
        self.fields['serial'].setEnabled(mode == 'unicorn')
        self.speed_label.setVisible(mode == 'synthetic')
        self.rehearsal_speed.setVisible(mode == 'synthetic')
        camera_enabled = self.record_camera.isChecked()
        self.camera_index.setEnabled(camera_enabled)
        self.rehearsal_speed.setEnabled(not camera_enabled)
        if self.state != 'idle' or self.result is not None:
            return
        hints = {
            'lsl': 'Connect the 17-channel, 250 Hz Unicorn LSL stream on the Live EEG tab before starting.',
            'unicorn': 'Pair the headset before starting. Press Esc during the experiment to stop and save.',
            'synthetic': 'No headset is required. Video files always play at 1×.',
        }
        hint = hints[mode]
        if camera_enabled:
            hint += '\nCamera recording runs at 1× and saves a synchronized review.'
        self.status.setText(hint)

    def update_video_form(self):
        selected = self.task_mode.currentText()
        native = selected in BUILTIN_LABELS
        self.fields['video'].setEnabled(native)
        self.seed_label.setVisible(native)
        self.seed.setVisible(native)
        self.response_label.setVisible(selected not in ARITHMETIC)
        self.response_mode.setVisible(selected not in ARITHMETIC)
        self.timing_box.setVisible(native or selected == BLOCK_VIDEOS)
        for name, (label, field) in self.timing_fields.items():
            if name in ('digit', 'fixation'):
                show = selected in N_BACK_DEPTH
            elif name in ('problem', 'problem_gap'):
                show = selected in ARITHMETIC
            else:
                show = native or name == 'block_break' and selected == BLOCK_VIDEOS
            label.setVisible(show)
            field.setVisible(show)
        self.video_form.setVisible(not native)
        self.preview_timer.start()
        custom = selected == CUSTOM
        self.video_form.setTitle('Task schedule' if custom else 'Video files & timing')
        for widget in self.stimulus_widgets:
            widget.setVisible(not custom)
        for clip, (_, widgets) in self.clips_inputs.items():
            for widget in widgets:
                widget.setVisible(not custom and (clip == 0) == (selected == SINGLE_VIDEO))
        if custom:
            text = ('Edit the template to change the two labels, cue text, timings and held-out block. '
                    'A blank cue displays the condition name or a fixation cross for Rest.')
        else:
            timing = ('Times are relative to the start of the video.' if selected == SINGLE_VIDEO else
                      'Times restart at zero for each clip. Between blocks controls the break between clips.')
            text = timing + ' Leave a video blank for a placeholder. A stimulus CSV uses block,onset_s,number.'
        self.video_help.setText(text)

    def timeline_template(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, 'Save timeline CSV', 'video-timeline.csv', 'CSV (*.csv)')
        if not path:
            return
        try:
            path = Path(path)
            if not path.suffix:
                path = path.with_suffix('.csv')
            intervals = default_video_intervals(self.task_mode.currentText())
            write_csv(path, (*TIMELINE_FIELDS, 'cue'),
                      ((item.block, item.condition, item.start, item.end, 'test' if item.block == 5 else 'train',
                        *item.trims, item.cue) for item in intervals))
        except OSError as exc:
            QtWidgets.QMessageBox.critical(self, 'Could not save timeline', str(exc))

    def choose_folder(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, 'Select output folder', self.fields['folder'].text())
        if path:
            self.fields['folder'].setText(path)

    def start(self):
        if self.state != 'idle':
            return
        values = {key: field.text().strip() for key, field in self.fields.items()}
        task = self.task_mode.currentText()
        mode = self.mode.currentData()
        camera_enabled = self.record_camera.isChecked()
        try:
            seed = self.read_seed(random.SystemRandom().randrange(2**32))
            chunk = float(values['chunk'])
            if not 2 <= chunk <= 16:
                raise ValueError('Use 2–16 s for EEG windows.')
            if not values['folder']:
                raise ValueError('Select an output folder.')
            stream, shared_factory = self.live_source() if mode == 'lsl' else (None, None)
            plan = self.build_plan(seed)
            from .session_video import SessionVideo
            base = Path(values['folder']).expanduser()
            base.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime('EEG_%Y%m%d_%H%M%S_')
            folder = Path(tempfile.mkdtemp(prefix=stamp, dir=base))
            journal = (folder / 'events.csv').open('w', newline='', encoding='utf-8')
        except (OSError, TypeError, AttributeError, ValueError, ImportError, csv.Error) as exc:
            QtWidgets.QMessageBox.critical(self, 'Experiment settings', str(exc))
            return

        self.folder, self.journal = folder, journal
        self.event_writer = csv.DictWriter(journal, fieldnames=EVENT_FIELDS)
        self.event_writer.writeheader()
        self.journal.flush()
        self.mode_name = mode
        self.labels = plan.labels
        self.clips = plan.clips
        self.has_video = any(plan.clips.values())
        self.task = task
        response_mode = 'mental' if task in ARITHMETIC else self.response_mode.currentData()
        self.collect_responses = response_mode != 'mental'
        self.rate = self.rehearsal_speed.currentData() if mode == 'synthetic' and not self.has_video and not camera_enabled else 1
        self.perf_origin = time.perf_counter()
        self.unix_origin = time.time()
        self.clock_origin = None
        self.review_start_sample = None
        self.events, self.marker_code, self.offset = [], 0, 0.0
        self.current = None
        self.stimulus_onset = None
        self.answered = False
        self.result = None
        self.window_samples = round(chunk * FS)
        self.stages = iter(plan.stages)
        self.expected_segments = sum(stage.starts_condition for stage in plan.stages)
        self.info = {'subject': values['subject'], 'mode': self.mode_name, 'seed': seed,
                     'serial': values['serial'], 'intro_placeholder_s': plan.intro, 'speed': self.rate,
                     'task_source': task, 'response_mode': response_mode, 'video_playback': self.has_video,
                     'conditions': list(plan.labels), 'test_block': plan.test_block,
                     'protocol_timing': asdict(plan.timing), 'lsl_stream': stream,
                     'clips': {clip: path.name if path else None for clip, path in plan.clips.items()}}
        factories = {'synthetic': lambda: SyntheticSource(self.now), 'unicorn': lambda: UnicornSource(values['serial']),
                     'lsl': shared_factory}
        factory = factories[self.mode_name]
        self.capture = Capture(folder / 'eeg.csv', factory)
        self.session_video = SessionVideo(folder, self.camera_index.value() if camera_enabled else None, self.now)
        self.state = 'connecting'
        self.status.setText('Waiting for EEG and camera…' if camera_enabled else 'Waiting for EEG samples…')
        self.start_button.setEnabled(False)
        self.settings.setEnabled(False)
        self.analysis_button.setEnabled(False)
        self.output_button.setEnabled(False)
        self.session_video.start()
        threading.Thread(target=self.capture.run, daemon=True).start()
        self.ready_deadline = time.perf_counter() + 30
        self.ready_timer.start()

    @staticmethod
    def optional_file(variable):
        name = variable.text().strip()
        if not name:
            return None
        path = Path(name).expanduser()
        if not path.is_file():
            raise ValueError(f'File not found: {path}')
        return path

    def now(self):
        return self.unix_origin + (time.perf_counter() - self.perf_origin) * self.rate

    def wait_ready(self):
        video = self.session_video
        if video.camera_index is not None and video.camera_done.is_set():
            self.finish(False, video.camera_error or 'The camera stopped before the experiment began.')
        elif self.capture.done.is_set():
            self.finish(False, self.capture.failure or 'The EEG stream stopped.')
        elif self.capture.ready.is_set() and video.ready.is_set():
            self.ready_timer.stop()
            self.show_screen()
        elif time.perf_counter() > self.ready_deadline:
            waiting_for = 'the participant camera' if self.capture.ready.is_set() else 'valid EEG samples'
            self.finish(False, f'Timed out while waiting for {waiting_for}.')

    def show_screen(self):
        self.state = 'running'
        self.screen = StimulusScreen(self)
        self.screen.showFullScreen()
        self.screen.activateWindow()
        self.screen.raise_()
        self.screen.setFocus()
        self.clock_origin = self.now()
        self.review_start_sample = self.capture.count
        self.advance()

    def record(self, event, stage=None, *, when=None, planned=None, pulse=False, **extra):
        if when is None:
            when = self.now()
        row = {'event': event, 'host_unix_s': when, 'planned_s': planned, **extra}
        if stage is not None:
            row.update(block=stage.block, condition=stage.condition, trial=stage.trial or None,
                       number=stage.number, target=None if stage.target is None else int(stage.target))
            if stage.operands:
                left, right = stage.operands
                row.update(problem=f'{left} {stage.operator} {right}',
                           expected_answer=left + right if stage.operator == '+' else left * right)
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
        if self.state != 'running':
            return
        if self.capture.done.is_set():
            self.finish(False, self.capture.failure or 'The EEG stream stopped.')
            return
        previous = self.current
        if self.player is not None and self.player.position() < self.offset - self.clip_offset:
            remaining = self.offset - self.clip_offset - self.player.position()
            if not self.player.finished():
                self.stage_timer.start(8)
                return
            if remaining > 0.05:
                self.finish(False, 'The video ended before the next timeline boundary.')
                return
        when = self.now()
        stage = next(self.stages, None)
        if previous is not None:
            digit_ended = previous.kind == 'digit' and (stage is None or stage.kind != 'fixation')
            n_back_ended = previous.target is not None and (digit_ended or previous.kind in ('fixation', 'video'))
            if self.collect_responses and n_back_ended and not self.answered:
                self.record('no_response', previous, when=when)
            if previous.ends_condition:
                self.record('condition_end', previous, when=when, planned=self.offset, pulse=True)
            if previous.kind == 'video_placeholder':
                self.record('video_placeholder_end', when=when, planned=self.offset, pulse=True)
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
                    self.pending_video_stage = stage
                    self.poll_video()
                    if self.player is not None and not self.player.eof:
                        self.video_timer.start()
                    return
                self.record('video_start', stage, when=when, planned=self.offset, pulse=True)
        self.activate_stage(stage)

    def poll_video(self):
        if self.state != 'running' or self.player is None:
            return
        try:
            frame = self.player.read()
            initial = self.pending_video_stage
            if frame is not None:
                self.screen.show_frame(frame)
                presented = self.now()
                self.session_video.submit_task(frame, presented)
                if initial is not None:
                    self.clip_started = presented
                    self.record('video_start', initial, when=self.clip_started, planned=self.offset, pulse=True)
                    self.pending_video_stage = None
                    self.activate_stage(initial)
            elif initial is not None and (self.player.eof or time.perf_counter() - self.player.last_frame_at > 10):
                raise RuntimeError('The video did not produce a frame.')
            if self.capture.done.is_set():
                self.finish(False, self.capture.failure or 'The EEG stream stopped.')
                return
        except Exception as exc:
            self.finish(False, f'Video playback stopped: {exc}')
            return
        if self.player.eof:
            self.video_timer.stop()

    def close_player(self):
        self.video_timer.stop()
        if self.player is not None:
            self.player.close()
            self.player = None
        self.clip_id = None

    def activate_stage(self, stage):
        self.current = stage
        if stage is None:
            self.render('Experiment complete', 54)
        elif stage.kind in ('rest', 'fixation', 'task_pause'):
            self.render('+', 116, self.task_hint(stage))
        elif stage.kind == 'digit':
            self.render(str(stage.number), 116, self.task_hint(stage))
        elif stage.kind == 'problem':
            left, right = stage.operands
            hint = 'Solve in your head'
            if stage.block == 0:
                hint = 'Practice  ·  ' + hint
            self.render(f'{left} {stage.operator} {right} = ?', 77, hint)
        elif stage.kind == 'instructions':
            if self.task in ARITHMETIC:
                verb = 'Add' if self.task == ADDITION else 'Multiply'
                self.render(f'{self.task}\n\n{verb} the two numbers in your head.\n'
                            'The next problem appears automatically.', 43)
            else:
                depth = N_BACK_DEPTH[self.task]
                prompt = (f'Same as {depth} numbers ago: O\nDifferent: X' if self.collect_responses else
                          f'Decide silently whether the number matches {depth} numbers ago.')
                self.render(f'{depth}-back instructions\n\n{prompt}\nWatch the first {depth} numbers.', 43)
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
            self.completion_timer.start()
            return
        if stage.starts_condition:
            self.record('condition_start', stage, when=when, planned=self.offset, pulse=True)
        if self.collect_responses and (stage.kind == 'digit' or stage.kind == 'video' and stage.trial):
            self.stimulus_onset, self.answered = when, False
        event = 'video_digit' if stage.kind == 'video' and stage.trial else stage.kind
        self.record(event, stage, when=when, planned=self.offset,
                    pulse=event in ('digit', 'problem', 'video_digit', 'video_placeholder'))
        self.offset += stage.duration
        if self.player is not None:
            pending = 8
        else:
            deadline = when + stage.duration if self.has_video else self.clock_origin + self.offset
            pending = max(0, math.ceil((deadline - self.now()) / self.rate * 1000))
        self.stage_timer.start(pending)

    def render(self, title, size, hint=''):
        self.screen.render(title, size, hint)
        presented = self.now()
        self.session_video.submit_task(self.screen.grab().toImage(), presented)

    def task_hint(self, stage):
        if stage.kind not in ('digit', 'fixation'):
            return ''
        depth = int(stage.condition[0])
        prefix = 'Practice  ·  ' if stage.block == 0 else ''
        if stage.trial <= depth:
            return prefix + f'Watch the first {depth} numbers'
        return prefix + ('Same: O     Different: X' if self.collect_responses else 'Decide silently')

    def on_key(self, key):
        stage = self.current
        if self.state != 'running' or stage is None or not self.collect_responses or key not in ('o', 'x'):
            return False
        if stage.kind in ('video', 'custom') and stage.condition == self.labels[1] and not stage.trial:
            self.record('response', stage, pulse=True, key=key.upper())
            return True
        if stage.target is None or self.answered:
            return False
        when = self.now()
        self.answered = True
        self.record('response', stage, when=when, pulse=True, key=key.upper(),
                    correct=int((key == 'o') == stage.target), rt_ms=round((when - self.stimulus_onset) * 1000, 3))
        return True

    def abort(self):
        if self.state in ('connecting', 'running'):
            self.record('experiment_aborted', pulse=self.state == 'running')
            self.finish(False, 'Stopped by operator.')

    def finish(self, complete, reason=''):
        if self.state not in ('connecting', 'running'):
            return
        self.state = 'saving'
        ended = self.now()
        self.session_video.finish(ended)
        self.ready_timer.stop()
        self.stage_timer.stop()
        self.completion_timer.stop()
        self.close_player()
        if self.screen is not None:
            self.screen.hide()
            self.screen.deleteLater()
            self.screen = None
        self.activateWindow()
        self.status.setText('Saving EEG and synchronized review…')
        self.journal.close()
        self.capture.stop.set()
        self.saved = SimpleQueue()

        def finalize():
            self.capture.done.wait()
            success = complete and not self.capture.failure
            error = self.capture.failure or reason
            windows = None
            trials = [event for event in self.events if event['event'] in ('digit', 'problem', 'video_digit')]
            main_trials = sum(bool(event['block']) for event in trials)
            self.info.update(complete=success, reason=error, samples=self.capture.count,
                             task_trials=main_trials, practice_trials=len(trials) - main_trials)
            try:
                segments, windows = export_session(self.folder, self.capture, self.events,
                                                    self.clock_origin, self.window_samples, self.info, ended=ended)
                if success and segments != self.expected_segments:
                    success = False
                    error = 'Some intervals did not have enough EEG samples.'
            except Exception as exc:
                success, error = False, str(exc)
            try:
                video = self.session_video.export(self.capture.parts, self.events, self.clock_origin,
                                                  ended, UNICORN_CHANNELS,
                                                  eeg_start_sample=self.review_start_sample, sample_rate=FS)
            except Exception as exc:
                video = {'review': None, 'warnings': [f'Video export failed. {exc}']}
            self.info.update(complete=success, reason=error, video=video)
            try:
                (self.folder / 'session.json').write_text(json.dumps(self.info, ensure_ascii=False, indent=2),
                                                         encoding='utf-8')
            except OSError as exc:
                success, error = False, str(exc)
            self.saved.put((success, error, windows, video))

        threading.Thread(target=finalize, daemon=True).start()
        self.save_timer.start()

    def check_save(self):
        try:
            complete, reason, windows, video = self.saved.get_nowait()
        except Empty:
            if self.session_video and self.session_video.review_progress is not None:
                self.status.setText(f'Creating synchronized review… {self.session_video.review_progress}%')
            return
        self.save_timer.stop()
        self.state = 'idle'
        self.start_button.setEnabled(True)
        self.settings.setEnabled(True)
        self.output_button.setEnabled(True)
        if self.capture.count > 0:
            self.result = (self.folder, self.window_samples / FS)
            self.analysis_button.setEnabled(True)
        summary = 'Recording saved' if complete else f'Partial recording · {reason}'
        trials = f'{self.info["task_trials"]} task trials logged'
        if self.info['practice_trials']:
            trials += f' + {self.info["practice_trials"]} practice'
        window_count = f'{windows} EEG windows' if windows is not None else 'EEG window export failed'
        summary += f'\n{trials} · {window_count} · {self.capture.count} EEG samples'
        if video:
            if video['review']:
                summary += '\nSaved review.mp4'
            if video['warnings']:
                summary += '\n' + '\n'.join(video['warnings'])
        self.status.setText(f'{summary}\n{self.folder}')

    def open_output(self):
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(self.folder.resolve())))

    def analyze(self):
        if self.result is not None:
            self.accept()
            self.open_recording(*self.result)

    def reject(self):
        if self.state == 'idle':
            super().reject()
        else:
            self.abort()
