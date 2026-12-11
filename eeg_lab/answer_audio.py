"""Preload and play the answer cues, and export the synchronized stimulus track."""

import math
import subprocess
import wave
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly
from PySide6 import QtCore

from .four_condition import ANSWER_VALUE, OPTION_NUMBER

RATE = 24000


def answer_name(value, cue=ANSWER_VALUE):
    if cue == OPTION_NUMBER:
        return f'option_{value}.wav'
    return f'det_{value:+d}.wav'


def answer_bank(values, folder, response_seconds, *, cue=ANSWER_VALUE):
    if folder is None:
        asset = 'voice_options_en.npz' if cue == OPTION_NUMBER else 'voice_ko.npz'
        with np.load(Path(__file__).with_name('assets') / asset) as data:
            words = dict(data)
    bank = {}
    for value in sorted(set(values)):
        if folder is None:
            if cue == OPTION_NUMBER:
                clip = words[str(value)]
            else:
                h, t, u = str(abs(value))
                tokens = [*(['minus'] if value < 0 else []), *([h] if h != '1' else []), 'hundred']
                if t != '0':
                    tokens.extend([*([t] if t != '1' else []), 'ten'])
                if u != '0':
                    tokens.append(u)
                padding = np.zeros(round(.035 * RATE), dtype='<i2')
                clip = np.concatenate([piece for token in tokens for piece in (words[token], padding)])
        else:
            path = folder / answer_name(value, cue)
            try:
                with wave.open(str(path), 'rb') as wav:
                    rate, channels, width = wav.getframerate(), wav.getnchannels(), wav.getsampwidth()
                    if width != 2 or channels not in (1, 2) or wav.getnframes() / rate > response_seconds:
                        raise ValueError('Use 16-bit PCM mono/stereo WAV within the response period.')
                    samples = wav.readframes(wav.getnframes())
                clip = np.frombuffer(samples, dtype='<i2').reshape(-1, channels).mean(axis=1)
                if rate != RATE:
                    factor = math.gcd(rate, RATE)
                    clip = resample_poly(clip, RATE // factor, rate // factor)
            except (OSError, wave.Error, ValueError) as exc:
                raise ValueError(f'{path.name}: {exc}') from exc
        if not len(clip) or not np.any(clip) or len(clip) / RATE > response_seconds:
            raise ValueError(f'{answer_name(value, cue)} is silent or exceeds the response period.')
        peak = np.max(np.abs(clip.astype(float)))
        bank[value] = np.rint(clip * (14000 / peak)).astype('<i2')
    return bank


class AnswerPlayer(QtCore.QObject):
    """Keep the speaker open before trials so playback never has to start the device."""

    def __init__(self, bank, parent):
        from PySide6.QtMultimedia import QAudioFormat, QAudioSink, QMediaDevices, QtAudio

        super().__init__(parent)
        device = QMediaDevices.defaultAudioOutput()
        if device.isNull():
            raise ValueError('No audio output was found. Connect a speaker or headphones and select them as the default output.')
        audio_format = device.preferredFormat()
        audio_format.setSampleFormat(QAudioFormat.SampleFormat.Int16)
        if not device.isFormatSupported(audio_format):
            raise ValueError('The speaker does not provide a supported 16-bit PCM audio format.')
        self.rate = audio_format.sampleRate()
        self.frame_bytes = audio_format.bytesPerFrame()
        factor = math.gcd(self.rate, RATE)
        self.buffers = {}
        for value, clip in bank.items():
            samples = resample_poly(clip.astype(float), self.rate // factor, RATE // factor)
            samples = np.clip(np.rint(samples), -32768, 32767)
            self.buffers[value] = np.repeat(samples, audio_format.channelCount()).astype('<i2').tobytes()

        self.errors = QtAudio.Error
        self.sink = QAudioSink(device, audio_format, self)
        self.buffer_target = round(self.rate * .085)
        self.silence = bytes(self.buffer_target * self.frame_bytes)
        self.sink.setBufferSize(len(self.silence))
        self.callback = None
        self.clip = b''
        self.clip_position = 0
        self.first_frame = None
        self.last_frame = None
        self.reported_start = False
        self.total_written = 0
        self.output = None
        self.open_failed = False
        self.pump_timer = QtCore.QTimer(self, interval=8, timerType=QtCore.Qt.TimerType.PreciseTimer)
        self.pump_timer.timeout.connect(self.pump)
        QtCore.QTimer.singleShot(0, self, self.open_sink)

    def open_sink(self):
        self.output = self.sink.start()
        if self.output is None or self.failed:
            self.open_failed = True
            self.sink.stop()
            self.output = None
            return
        self.pump()
        self.pump_timer.start()

    @property
    def ready(self):
        return self.sink.processedUSecs() > 0 and not self.failed

    @property
    def failed(self):
        return self.open_failed or self.sink.error() not in (self.errors.NoError, self.errors.UnderrunError)

    def play(self, value, callback):
        self.stop()
        self.callback = callback
        self.clip = self.buffers[value]
        self.pump()

    def pump(self):
        if self.output is None:
            return
        played = round(self.sink.processedUSecs() * self.rate / 1_000_000)
        if self.callback:
            if self.failed:
                callback = self.callback
                self.stop()
                callback('error', 0)
            elif self.first_frame is not None and not self.reported_start and played >= self.first_frame:
                self.reported_start = True
                self.callback('start', (played - self.first_frame) / self.rate)
            if self.last_frame is not None and self.callback and played >= self.last_frame:
                callback, lag = self.callback, (played - self.last_frame) / self.rate
                self.stop()
                callback('end', lag)
        if self.failed:
            return
        frames = min(self.sink.bytesFree() // self.frame_bytes,
                     max(0, self.buffer_target - (self.total_written - played)))
        if not frames:
            return
        limit = frames * self.frame_bytes
        if self.clip and self.clip_position < len(self.clip):
            payload = self.clip[self.clip_position:self.clip_position + limit]
            written = self.output.write(payload)
            if written > 0:
                if self.first_frame is None:
                    self.first_frame = self.total_written
                self.clip_position += written
                self.total_written += written // self.frame_bytes
                if self.clip_position == len(self.clip):
                    self.last_frame = self.total_written
        else:
            written = self.output.write(self.silence[:limit])
            self.total_written += max(0, written) // self.frame_bytes

    def stop(self):
        self.callback = None
        self.clip = b''
        self.clip_position = 0
        self.first_frame = self.last_frame = None
        self.reported_start = False

    def close(self):
        self.pump_timer.stop()
        self.stop()
        self.sink.reset()


def export_audio(folder, clips, origin, end, bank):
    if origin is None or end <= origin or not clips:
        return None
    path = folder / 'task_audio.wav'
    length = round((end - origin) * RATE)
    silence = b'\0' * (RATE * 2)

    def gap(writer, count):
        while count > 0:
            size = min(count, RATE)
            writer.writeframesraw(silence[:size * 2])
            count -= size

    offset = 0
    with wave.open(str(path), 'wb') as wav:
        wav.setparams((1, 2, RATE, 0, 'NONE', 'not compressed'))
        for at, stopped, value in clips:
            index = min(length, max(offset, round((at - origin) * RATE)))
            gap(wav, index - offset)
            count = min(length - index, round(max(0, stopped - at) * RATE))
            samples = bank[value][:count]
            wav.writeframesraw(samples.tobytes())
            offset = index + len(samples)
        gap(wav, length - offset)
    return path


def add_review_audio(video_path, audio_path, *, cancel):
    from imageio_ffmpeg import get_ffmpeg_exe

    temporary = video_path.with_name('.review-audio.mp4')
    command = [get_ffmpeg_exe(), '-nostdin', '-hide_banner', '-loglevel', 'error', '-y',
               '-i', str(video_path), '-i', str(audio_path), '-map', '0:v:0', '-map', '1:a:0',
               '-c:v', 'copy', '-c:a', 'aac', '-movflags', 'faststart', str(temporary)]
    try:
        if cancel.is_set():
            return False
        with subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                              creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)) as process:
            while not cancel.is_set():
                try:
                    _, error = process.communicate(timeout=.1)
                    break
                except subprocess.TimeoutExpired:
                    continue
            if cancel.is_set():
                process.terminate()
                try:
                    process.communicate(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.communicate()
                return False
            if process.returncode:
                raise RuntimeError(error.decode(errors='replace').strip() or f'FFmpeg exited with code {process.returncode}.')
        temporary.replace(video_path)
        return True
    finally:
        temporary.unlink(missing_ok=True)
