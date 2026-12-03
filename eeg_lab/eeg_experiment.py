"""Full-screen n-back protocol, Unicorn acquisition, and session export."""

import csv
import json
import math
import random
import tempfile
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from queue import Empty, Full, Queue, SimpleQueue

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets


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
        self.resize(720, 360)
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
        form = QtWidgets.QGridLayout()
        form.setColumnStretch(1, 1)
        layout.addLayout(form)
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

        self.video_form = QtWidgets.QGroupBox('Video files & timing')
        self.video_grid = QtWidgets.QGridLayout(self.video_form)
        self.video_grid.setColumnStretch(1, 1)
        layout.addWidget(self.video_form)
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
        layout.addStretch()
        self.task_mode.currentTextChanged.connect(self.update_video_form)
        self.mode.currentIndexChanged.connect(self.update_source)
        self.update_video_form()
        self.update_source()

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
        native = selected == INTERACTIVE
        self.fields['video'].setEnabled(native)
        self.video_form.setVisible(not native)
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
                      'Times restart at zero for each clip. The app adds a 15 s break between clips.')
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
        seed = random.SystemRandom().randrange(2**32)
        try:
            video = float(values['video']) if task == INTERACTIVE else 0
            chunk = float(values['chunk'])
            if not 0 <= video <= 3600 or not 2 <= chunk <= 16:
                raise ValueError('Use 0–3600 s for the intro and 2–16 s for EEG windows.')
            if not values['folder']:
                raise ValueError('Select an output folder.')
            stream, shared_factory = self.live_source() if mode == 'lsl' else (None, None)
            clips = {}
            if task == INTERACTIVE:
                stages, labels, test_block = make_protocol(seed, video), CONDITIONS, 5
            else:
                timeline = self.optional_file(self.timeline)
                stimuli = self.optional_file(self.stimulus) if task != CUSTOM else None
                stages, labels, test_block = timeline_protocol(task, timeline, stimuli)
                relevant = set(stage.clip for stage in stages if stage.clip is not None)
                clips = {i: self.optional_file(self.clips_inputs[i][0]) for i in relevant}
                if any(clips.values()) and timeline is None:
                    raise ValueError('Select a condition timeline CSV for video playback. Save a template to get started.')
            if camera_enabled:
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
        self.labels = labels
        self.clips = clips
        self.has_video = any(clips.values())
        self.rate = self.rehearsal_speed.currentData() if mode == 'synthetic' and not self.has_video and not camera_enabled else 1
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
                     'lsl_stream': stream,
                     'clips': {clip: path.name if path else None for clip, path in clips.items()}}
        factories = {'synthetic': lambda: SyntheticSource(self.now), 'unicorn': lambda: UnicornSource(values['serial']),
                     'lsl': shared_factory}
        factory = factories[self.mode_name]
        self.capture = Capture(folder / 'eeg.csv', factory)
        self.session_video = SessionVideo(folder, self.camera_index.value(), self.now) if camera_enabled else None
        self.state = 'connecting'
        self.status.setText('Waiting for EEG and camera…' if self.session_video else 'Waiting for EEG samples…')
        self.start_button.setEnabled(False)
        self.analysis_button.setEnabled(False)
        self.output_button.setEnabled(False)
        if self.session_video:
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
        if video and video.camera_done.is_set():
            self.finish(False, video.camera_error or 'The camera stopped before the experiment began.')
        elif self.capture.done.is_set():
            self.finish(False, self.capture.failure or 'The EEG stream stopped.')
        elif self.capture.ready.is_set() and (video is None or video.ready.is_set()):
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
                if self.session_video:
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
            self.completion_timer.start()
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
        self.stage_timer.start(pending)

    def render(self, title, size, hint=''):
        self.screen.render(title, size, hint)
        if self.session_video:
            presented = self.now()
            self.session_video.submit_task(self.screen.grab().toImage(), presented)

    @staticmethod
    def task_hint(stage):
        if stage.condition != '3-back':
            return ''
        prefix = 'Practice  ·  ' if stage.block == 0 else ''
        return prefix + ('Watch the first three numbers' if stage.trial <= 3 else 'Same: O     Different: X')

    def on_key(self, key):
        stage = self.current
        if self.state != 'running' or stage is None or key not in ('o', 'x'):
            return False
        if stage.kind in ('video', 'custom') and stage.condition == self.labels[1] and not stage.trial:
            self.record('response', stage, pulse=True, key=key.upper())
            return True
        if stage.target is None or self.answered:
            return False
        when = self.now()
        self.answered = True
        self.record('response', stage, when=when, pulse=True, key=key.upper(),
                    correct=int((key == 'o') == stage.target), rt_ms=round((when - self.digit_onset) * 1000, 3))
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
        if self.session_video:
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
        self.status.setText('Saving EEG, video and synchronized review…' if self.session_video else
                            'Saving recording and EEG windows…')
        self.journal.close()
        self.capture.stop.set()
        self.saved = SimpleQueue()

        def finalize():
            self.capture.done.wait()
            success = complete and not self.capture.failure
            error = self.capture.failure or reason
            windows = None
            self.info.update(complete=success, reason=error)
            try:
                segments, windows = export_session(self.folder, self.capture, self.events,
                                                    self.clock_origin, self.window_samples, self.info)
                if success and segments != self.expected_segments:
                    success = False
                    error = 'Some intervals did not have enough EEG samples.'
            except Exception as exc:
                success, error = False, str(exc)
            video = None
            if self.session_video:
                try:
                    video = self.session_video.export(self.capture.parts, self.events, self.clock_origin,
                                                      ended, UNICORN_CHANNELS)
                except Exception as exc:
                    video = {'review': None, 'warnings': [f'Video export failed. {exc}']}
                self.info['video'] = video
            if video is not None or not success:
                self.info.update(complete=success, reason=error)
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
        self.output_button.setEnabled(True)
        if complete:
            summary = f'Saved {windows} EEG windows'
            self.result = (self.folder, self.window_samples / FS)
            self.analysis_button.setEnabled(True)
        else:
            summary = f'Partial recording · {windows} EEG windows' if windows is not None else 'Window export failed'
            summary += f'\n{reason}'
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
