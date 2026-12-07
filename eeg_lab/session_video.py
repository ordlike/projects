"""Record camera and stimulus frames on the EEG clock and render a session review."""

import csv
import math
import sys
import threading
from dataclasses import dataclass
from queue import Empty, Full, Queue

import cv2
import numpy as np
from ffpyplayer.pic import Image
from ffpyplayer.writer import MediaWriter
from PIL.Image import Resampling, fromarray
from PySide6 import QtCore, QtGui

TASK_SIZE = (640, 360)
REVIEW_SIZE = (1280, 720)
REVIEW_FPS = 25
TIMESTAMP_HZ = 120
BG = (33, 24, 15)
PANEL = (44, 33, 20)
GRID = (73, 59, 43)
INK = (244, 237, 229)
MUTED = (191, 175, 157)
TRACE = (199, 223, 99)
ALERT = (96, 163, 255)


class VideoEncoder:
    def __init__(self, path, size, fps):
        self.size = size
        self.media = MediaWriter(
            str(path), [{
                'width_in': size[0], 'height_in': size[1],
                'width_out': size[0] // 2 * 2, 'height_out': size[1] // 2 * 2,
                'pix_fmt_in': 'bgr24', 'pix_fmt_out': 'yuv420p',
                'codec': 'libx264', 'frame_rate': (fps, 1),
            }],
            lib_opts={'preset': 'veryfast', 'crf': '20', 'threads': '2', 'tune': 'zerolatency'},
        )

    def write(self, frame, seconds):
        img = Image(plane_buffers=[frame.tobytes()], pix_fmt='bgr24', size=self.size)
        self.media.write_frame(img, seconds)

    def close(self):
        self.media.close()


class FrameTrack:
    """Store source frames separately, with a timestamp for each encoded frame."""

    def __init__(self, folder, name):
        self.path = folder / f'{name}.mp4'
        self.timeline = folder / f'{name}_frames.csv'
        self.file = None
        self.encoder = None
        self.count = 0
        self.origin = None
        self.tick = -1

    def append(self, frame, at):
        if self.encoder is None:
            self.encoder = VideoEncoder(self.path, (frame.shape[1], frame.shape[0]), TIMESTAMP_HZ)
            self.file = self.timeline.open('w', newline='', encoding='utf-8')
            self.csv = csv.writer(self.file)
            self.csv.writerow(('frame', 'host_unix_s', 'video_pts_s'))
            self.origin = at
        # Keep one unique PTS per frame. Replay uses the measured clock values in the CSV.
        self.tick = max(self.tick + 1, round((at - self.origin) * TIMESTAMP_HZ))
        pts = self.tick / TIMESTAMP_HZ
        self.encoder.write(frame, pts)
        self.csv.writerow((self.count, f'{at:.6f}', f'{pts:.6f}'))
        self.count += 1

    def close(self):
        try:
            if self.encoder is not None:
                self.encoder.close()
        finally:
            if self.file is not None:
                self.file.close()


def open_camera(index):
    backends = (cv2.CAP_DSHOW, cv2.CAP_MSMF) if sys.platform == 'win32' else (cv2.CAP_ANY,)
    for backend in backends:
        camera = cv2.VideoCapture(index, backend)
        if camera.isOpened():
            camera.set(cv2.CAP_PROP_FPS, 30)
            return camera
        camera.release()
    raise RuntimeError(f'Camera {index} could not be opened. Check its index and camera access.')


def fitted(frame, size):
    width, height = size
    src_height, src_width = frame.shape[:2]
    scale = min(width / src_width, height / src_height)
    w, h = max(1, round(src_width * scale)), max(1, round(src_height * scale))
    image = np.full((height, width, 3), PANEL, dtype=np.uint8)
    x, y = (width - w) // 2, (height - h) // 2
    if (w, h) != (src_width, src_height):
        frame = np.asarray(fromarray(frame).resize((w, h), Resampling.BILINEAR))
    image[y:y+h, x:x+w] = frame
    return image


def task_pixels(image):
    image = image.scaled(*TASK_SIZE, QtCore.Qt.AspectRatioMode.KeepAspectRatio,
                         QtCore.Qt.TransformationMode.SmoothTransformation)
    image = image.convertToFormat(QtGui.QImage.Format.Format_BGR888)
    return np.frombuffer(image.constBits(), dtype=np.uint8).reshape(image.height(), image.bytesPerLine())[
        :, :3 * image.width()].reshape(image.height(), image.width(), 3).copy()


class SessionVideo:
    def __init__(self, folder, camera_index, now):
        self.folder = folder
        self.camera_index = camera_index
        self.now = now
        self.participant = FrameTrack(folder, 'participant')
        self.task = FrameTrack(folder, 'task_screen')
        self.stop = threading.Event()
        self.ready = threading.Event()
        self.camera_done = threading.Event()
        self.task_done = threading.Event()
        self.camera_error = ''
        self.task_error = ''
        self.dropped = 0
        self.review_progress = None
        self.review_cancel = threading.Event()
        self.ended = None
        self.task_frames = Queue(maxsize=45)

    def start(self):
        if self.camera_index is None:
            self.ready.set()
            self.camera_done.set()
        else:
            threading.Thread(target=self.capture_camera, daemon=True).start()
        threading.Thread(target=self.capture_task, daemon=True).start()

    def finish(self, at):
        self.ended = at
        self.stop.set()

    def capture_camera(self):
        camera = None
        try:
            camera = open_camera(self.camera_index)
            while not self.stop.is_set():
                ok, frame = camera.read()
                when = self.now()
                if self.stop.is_set():
                    break
                if not ok or frame is None:
                    raise RuntimeError(f'Camera {self.camera_index} stopped delivering frames.')
                self.participant.append(frame, when)
                self.ready.set()
        except Exception as exc:
            self.camera_error = str(exc)
        finally:
            if camera is not None:
                camera.release()
            self.close_track(self.participant, self.camera_done, 'camera_error')

    def submit_task(self, image, when):
        if image.isNull() or self.task_done.is_set():
            return
        try:
            self.task_frames.put_nowait((image, when))
        except Full:
            self.dropped += 1

    def capture_task(self):
        last = None
        try:
            while not self.stop.is_set() or not self.task_frames.empty():
                try:
                    image, when = self.task_frames.get(timeout=0.1)
                except Empty:
                    continue
                last = fitted(task_pixels(image), TASK_SIZE)
                self.task.append(last, when)
            if last is not None and self.ended > when:
                self.task.append(last, self.ended)
        except Exception as exc:
            self.task_error = str(exc)
        finally:
            self.close_track(self.task, self.task_done, 'task_error')

    def close_track(self, track, done, error):
        try:
            track.close()
        except Exception as exc:
            setattr(self, error, getattr(self, error) or str(exc))
        finally:
            done.set()

    def export(self, parts, events, origin, end, channels, *, eeg_start_sample=None, sample_rate=250, audio_track=None):
        camera_done = self.camera_done.wait(8)
        task_done = self.task_done.wait(8)
        warnings = [message for message in (self.camera_error, self.task_error) if message]
        if not camera_done or not task_done:
            warnings.append('A video recorder did not stop in time.')
        if self.dropped:
            warnings.append(f'{self.dropped} task frames were dropped during recording.')
        participant_ok = camera_done and self.participant.count > 0
        task_ok = task_done and self.task.count > 0
        result = {
            'camera_index': self.camera_index,
            'participant': self.participant.path.name if participant_ok else None,
            'participant_timestamps': self.participant.timeline.name if participant_ok else None,
            'task_screen': self.task.path.name if task_ok else None,
            'task_timestamps': self.task.timeline.name if task_ok else None,
            'review': None,
            'warnings': warnings,
        }
        if not self.review_cancel.is_set() and origin is not None and end > origin and (participant_ok or task_ok):
            temporary = self.folder / '.review.tmp.mp4'
            try:
                timing = render_review(
                    temporary, self.participant if participant_ok else None, self.task if task_ok else None,
                    parts, events, origin, end, channels, self.set_progress,
                    cancel=self.review_cancel,
                    camera_enabled=self.camera_index is not None, eeg_start_sample=eeg_start_sample, sample_rate=sample_rate,
                )
                review_audio = False
                if timing is not None and audio_track is not None and not self.review_cancel.is_set():
                    from .answer_audio import add_review_audio

                    try:
                        review_audio = add_review_audio(temporary, audio_track, cancel=self.review_cancel)
                    except (OSError, RuntimeError) as exc:
                        warnings.append(f'Could not add the answer audio to review.mp4. {exc}')
                if timing is not None and not self.review_cancel.is_set():
                    temporary.replace(self.folder / 'review.mp4')
                    result.update(review='review.mp4', eeg_timing=timing)
                    if review_audio:
                        result['review_audio'] = True
            except Exception as exc:
                warnings.append(f'Could not create review.mp4. {exc}')
            finally:
                temporary.unlink(missing_ok=True)
        if result['review'] is None and self.review_cancel.is_set():
            result['review_cancelled'] = True
        return result

    def set_progress(self, percent):
        self.review_progress = percent


class TimedReader:
    def __init__(self, track):
        self.reader = None
        self.next_frame = None
        self.frame = None
        if track is not None:
            with track.timeline.open(newline='', encoding='utf-8') as rows:
                self.times = [float(row['host_unix_s']) for row in csv.DictReader(rows)]
            self.reader = cv2.VideoCapture(str(track.path))
            if not self.reader.isOpened():
                self.reader.release()
                raise RuntimeError(f'Could not open {track.path.name} for review.')
            self.position = 0
            self.read_next()

    def read_next(self):
        if self.position == len(self.times):
            self.next_frame = None
            return
        ok, frame = self.reader.read()
        if not ok:
            raise RuntimeError('A saved video ended before its frame timestamp index.')
        self.next_frame = (self.times[self.position], frame)
        self.position += 1

    def at(self, when, size, max_age=None):
        while self.next_frame is not None and self.next_frame[0] <= when:
            at, frame = self.next_frame
            self.frame = (at, fitted(frame, size))
            self.read_next()
        if self.frame is None or (max_age is not None and when - self.frame[0] > max_age):
            image = np.full((size[1], size[0], 3), PANEL, dtype=np.uint8)
            cv2.putText(image, 'Frame unavailable', (18, 34), cv2.FONT_HERSHEY_SIMPLEX, .6, MUTED, 1, cv2.LINE_AA)
            return image
        return self.frame[1]

    def close(self):
        if self.reader is not None:
            self.reader.release()


@dataclass(frozen=True)
class ReviewEEG:
    samples: np.ndarray
    times: np.ndarray
    marked: np.ndarray
    centers: np.ndarray
    scales: np.ndarray
    timing: str

    @classmethod
    def from_capture(cls, parts, channels, origin, duration, start_sample, sample_rate):
        count = len(channels)
        data = np.concatenate(parts) if parts else np.empty((0, 12))
        relative = data[:, 9] - origin
        in_review = np.isfinite(relative) & (relative >= -4) & (relative <= duration)
        observed = relative[in_review]
        has_clock = len(observed) >= 2 and np.ptp(observed) > 0
        if has_clock:
            data = data[in_review]
            times = np.maximum.accumulate(observed)
            timing = 'host_timestamps'
        elif len(data) and start_sample is not None:
            times = (np.arange(len(data)) - min(start_sample, len(data) - 1)) / sample_rate
            timing = 'estimated_sample_clock'
        else:
            data = data[:0]
            times = np.empty(0)
            timing = 'unavailable'

        samples = data[:, :count]
        marked = data[:, 8] != 0
        centers, scales = np.zeros(count), np.ones(count)
        for channel, values in enumerate(samples.T):
            finite = np.isfinite(values)
            reference = values[finite & ~marked]
            if len(reference) < min(250, finite.sum()):
                reference = values[finite]
            if not len(reference):
                continue
            centers[channel] = np.median(reference)
            magnitude = np.abs(reference - centers[channel])
            span = np.percentile(magnitude, 98) * 1.15
            scales[channel] = span or magnitude.max() or 1.0
        return cls(samples, times, marked, centers, scales, timing)


def draw_eeg(frame, eeg, at, channels):
    x_left, x_right, y_top, y_bottom = 132, 1257, 422, 696
    frame[y_top:y_bottom + 1, 20:x_right + 1] = PANEL
    begin = at - 4
    start, stop = np.searchsorted(eeg.times, (begin, at), side='right')
    samples = eeg.samples[start:stop]
    marked = eeg.marked[start:stop]
    timestamps = eeg.times[start:stop]
    x = np.rint(x_left + (timestamps - begin) * (x_right - x_left) / 4).astype(np.int32)
    gaps = np.flatnonzero(np.diff(timestamps) > .1) + 1
    for second in range(5):
        tick_x = x_left + (x_right - x_left) * second // 4
        cv2.line(frame, (tick_x, y_top), (tick_x, y_bottom), GRID)
    channel_height = (y_bottom - y_top) / len(channels)
    for channel, name in enumerate(channels):
        mid = round(y_top + (channel + .5) * channel_height)
        cv2.putText(frame, name, (28, mid), cv2.FONT_HERSHEY_SIMPLEX, .42, INK, 1, cv2.LINE_AA)
        cv2.putText(frame, f'+/-{eeg.scales[channel]:.2g} uV', (28, mid + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, .32, MUTED, 1, cv2.LINE_AA)
        cv2.line(frame, (x_left, mid), (x_right, mid), GRID)
        values = samples[:, channel]
        finite = np.isfinite(values)
        quality = np.where(finite, 1 + marked, 0)
        edges = np.union1d(np.flatnonzero(np.diff(quality, prepend=0, append=0)), gaps)
        scaled = (np.where(finite, values, eeg.centers[channel]) - eeg.centers[channel]) / eeg.scales[channel]
        y = np.rint(mid - np.clip(scaled, -1, 1) * channel_height * .43).astype(np.int32)
        points = np.column_stack((x, y))
        runs = tuple(zip(edges, edges[1:]))
        for state, color in ((1, TRACE), (2, ALERT)):
            strokes = [points[left:right] for left, right in runs if quality[left] == state and right - left > 1]
            if strokes:
                cv2.polylines(frame, strokes, False, color, 2, cv2.LINE_AA)
            singles = [left for left, right in runs if quality[left] == state and right - left == 1]
            if singles:
                frame[y[singles], x[singles]] = color
    bad_x = np.unique(x[marked])
    frame[y_top:y_top + 3, bad_x] = ALERT
    cv2.line(frame, (x_right, y_top), (x_right, y_bottom), INK)
    if not np.isfinite(samples).any():
        cv2.putText(frame, 'No EEG samples in this window', (480, 568),
                    cv2.FONT_HERSHEY_SIMPLEX, .64, MUTED, 1, cv2.LINE_AA)


def draw_condition(frame, text):
    # Qt renders custom condition labels using the same font fallback as the experiment.
    area = frame[0:32, 165:1270]
    image = QtGui.QImage(area.shape[1], area.shape[0], QtGui.QImage.Format.Format_BGR888)
    image.fill(QtGui.QColor('#0f1821'))
    painter = QtGui.QPainter(image)
    painter.setPen(QtGui.QColor('#e5edf4'))
    painter.setFont(QtGui.QFont('Segoe UI', 11))
    painter.drawText(0, 23, text)
    painter.end()
    area[:] = np.frombuffer(image.constBits(), dtype=np.uint8).reshape(image.height(), image.bytesPerLine())[
        :, :3 * image.width()].reshape(area.shape)


def render_review(destination, participant, task, parts, events, origin, end, channels, progress, *,
                  cancel, camera_enabled=True, eeg_start_sample=None, sample_rate=250):
    eeg = ReviewEEG.from_capture(parts, channels, origin, end - origin, eeg_start_sample, sample_rate)
    changes = [e for e in events if e['event'] in ('condition_start', 'condition_end')]
    change_index = 0
    subject = stimulus = writer = None
    try:
        subject = TimedReader(participant)
        stimulus = TimedReader(task)
        if cancel.is_set():
            return None
        writer = VideoEncoder(destination, REVIEW_SIZE, REVIEW_FPS)
        condition = 'Between conditions'
        camera_label = 'Participant camera' if camera_enabled else 'Camera off'
        header = np.full((32, REVIEW_SIZE[0], 3), BG, dtype=np.uint8)
        draw_condition(header, condition)
        total_frames = max(1, math.ceil((end - origin) * REVIEW_FPS))
        for index in range(total_frames):
            if cancel.is_set():
                return None
            seconds = index / REVIEW_FPS
            when = origin + seconds
            while change_index < len(changes) and changes[change_index]['host_unix_s'] <= when:
                event = changes[change_index]
                condition = f"Block {event['block']}  |  {event['condition']}" if event['event'] == 'condition_start' else 'Between conditions'
                draw_condition(header, condition)
                change_index += 1
            frame = np.full((REVIEW_SIZE[1], REVIEW_SIZE[0], 3), BG, dtype=np.uint8)
            frame[:32] = header
            frame[60:370, 20:628] = stimulus.at(when, (608, 310))
            frame[60:370, 650:1258] = subject.at(when, (608, 310), max_age=.5) if camera_enabled else 0
            minutes, remainder = divmod(seconds, 60)
            cv2.putText(frame, f'{int(minutes):02d}:{remainder:06.3f}', (20, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, .68, INK, 1, cv2.LINE_AA)
            alignment = ' | Estimated timing' if eeg.timing == 'estimated_sample_clock' else ''
            for label, x, y in (('Task screen', 20, 52), (camera_label, 650, 52),
                                (f'EEG | 4 s history | channel median as baseline{alignment}', 20, 404),
                                ('-4 s', 132, 713), ('Now', 1222, 713)):
                cv2.putText(frame, label, (x,y), cv2.FONT_HERSHEY_SIMPLEX, .49, MUTED, 1, cv2.LINE_AA)
            cv2.putText(frame, 'Marked samples', (1090, 404), cv2.FONT_HERSHEY_SIMPLEX, .49, ALERT, 1, cv2.LINE_AA)
            draw_eeg(frame, eeg, seconds, channels)
            writer.write(frame, seconds)
            progress((index + 1) * 100 // total_frames)
        return eeg.timing
    finally:
        if writer is not None:
            writer.close()
        if stimulus is not None:
            stimulus.close()
        if subject is not None:
            subject.close()
