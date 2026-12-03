"""View and record Unicorn EEG with live spectral and band-power analysis."""

from argparse import ArgumentParser
from collections import deque
import csv
from dataclasses import dataclass
from datetime import datetime
from fractions import Fraction
from math import ceil
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from threading import Lock
from time import monotonic

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
import pyqtgraph as pg
from pylsl import StreamInlet, local_clock, proc_clocksync, resolve_byprop
from scipy import signal

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.unicorn_workload import (
    AUX_CHANNELS, CHANNEL_LABELS, CHANNELS, CONDITIONS, RECORDING_CATALOG, WINDOW_SECONDS,
    WorkloadPanel, log_power, welch_bands,
)
from eeg_lab.eeg_decoder import DecoderPanel
from eeg_lab.eeg_experiment import ExperimentDialog, SharedLslSource


DEFAULT_STREAM = "Unicorn"
UNICORN_RATE = 250.0
CHANNEL_COLORS = (
    "#54dfca", "#74c9ff", "#a3b6ff", "#c6a7f4",
    "#f1b78a", "#f2d07d", "#a7dd9d", "#81d3d9",
)
BANDS = (
    ("델타", 1, 4), ("세타", 4, 8), ("알파", 8, 13), ("저베타", 13, 20),
)
TRACE_SECONDS = 8
FFT_SECONDS = WINDOW_SECONDS
HISTORY_SECONDS = 28
ANALYSIS_HISTORY_SECONDS = 60
PANEL_BG = "#14212c"
MUTED = "#9dafbf"
ACCENT = "#63dfc7"
ALERT = "#ffc38b"
RECORD_COLOR = "#ff9b99"

STYLE = """
QMainWindow, QTabWidget::pane, QScrollArea { background: #0f1821; }
QTabWidget::pane { border: 1px solid #2b3b49; }
QGroupBox { border: 1px solid #2b3b49; border-radius: 6px; margin-top: 11px; padding-top: 6px; }
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; color: #9dafbf; }
QWidget { color: #e5edf4; font-family: "Malgun Gothic"; font-size: 12px; }
QFrame#card { background: #14212c; border: 1px solid #2b3b49; border-radius: 9px; }
QLabel#title { font-size: 26px; font-weight: 700; }
QLabel#section { font-size: 15px; font-weight: 700; }
QLabel#muted { color: #9dafbf; }
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPushButton {
    background: #1c2c39; border: 1px solid #3a4e5e; border-radius: 5px;
    min-height: 30px; padding: 0 9px;
}
QComboBox { padding-right: 23px; }
QComboBox QAbstractItemView { background: #1c2c39; selection-background-color: #294e58; }
QDoubleSpinBox { padding-right: 18px; }
QLineEdit:focus, QComboBox:focus, QDoubleSpinBox:focus { border-color: #63dfc7; }
QPushButton { font-weight: 700; }
QPushButton:hover { background: #294657; }
QPushButton#primary { color: #09241f; background: #63dfc7; border-color: #63dfc7; }
QPushButton#primary:hover { background: #8ae9d7; }
QPushButton#record { color: #ffd3d1; background: #352630; border-color: #754c58; }
QPushButton#record:hover { background: #4a2e3a; }
QPushButton#record:disabled { color: #877883; border-color: #453442; }
QPushButton:disabled, QLineEdit:disabled { color: #8293a3; border-color: #2b3b49; }
QTabBar::tab {
    color: #afbfcc; background: #172530; border: 1px solid #2b3b49; border-radius: 5px;
    padding: 6px 11px; margin-left: 4px;
}
QTabBar::tab:selected { color: #82ead6; background: #213841; border-color: #476a70; }
QTabBar::tab:focus { border-color: #63dfc7; }
QTableWidget {
    background: #14212c; border: none; gridline-color: #2b3b49;
    selection-background-color: #315465; selection-color: #e5edf4;
}
QHeaderView::section { background: #1c2c39; color: #b9ccd9; border: none; padding: 5px; }
QDialog { background: #14212c; }
"""


class SignalProcessor:
    def __init__(self, input_rate, analysis_rate, highpass, lowpass, notch):
        nyquist = input_rate / 2
        if not 0 < analysis_rate <= input_rate:
            raise ValueError("분석 속도는 입력 샘플링 속도 이하여야 합니다.")
        if not all(0 <= cutoff < nyquist for cutoff in (highpass, lowpass, notch)):
            raise ValueError(f"필터 주파수는 입력 나이퀴스트({nyquist:g} Hz)보다 낮아야 합니다.")
        if highpass and lowpass and highpass >= lowpass:
            raise ValueError("고역 통과 주파수를 저역 통과 주파수보다 낮게 설정하세요.")

        sections = []
        if notch:
            b, a = signal.iirnotch(notch, Q=30.0, fs=input_rate)
            sections.append(signal.tf2sos(b, a))
        if highpass:
            sections.append(signal.butter(4, highpass, "highpass", fs=input_rate, output="sos"))
        if lowpass:
            sections.append(signal.butter(4, lowpass, "lowpass", fs=input_rate, output="sos"))

        self.sos = np.concatenate(sections) if sections else None
        self.initial_state = signal.sosfilt_zi(self.sos) if self.sos is not None else None
        self.ratio = Fraction(analysis_rate / input_rate).limit_denominator(1000)
        self.rate = input_rate * self.ratio.numerator / self.ratio.denominator
        count = max(3, round(FFT_SECONDS * self.rate))
        self.window = signal.windows.hann(count, sym=False)
        self.frequencies = np.fft.rfftfreq(count, d=1 / self.rate)

    def process(self, raw):
        data = raw
        if self.sos is not None:
            # Start in steady state at the oldest retained sample.
            state = self.initial_state[:, :, None] * raw[0]
            data, _ = signal.sosfilt(self.sos, raw, axis=0, zi=state)
        if self.ratio != 1 and len(data) > 1:
            data = signal.resample_poly(
                data, self.ratio.numerator, self.ratio.denominator, axis=0, padtype="line"
            )
        return data

    def spectrum(self, data):
        count = len(self.window)
        if len(data) < count:
            return None
        segment = data[-count:]
        centered = segment - segment.mean(axis=0)
        amplitude = np.abs(np.fft.rfft(centered * self.window[:, None], axis=0))
        amplitude /= self.window.sum()
        if count % 2 == 0:
            amplitude[1:-1] *= 2
        else:
            amplitude[1:] *= 2
        return amplitude


class LslReceiver(QtCore.QThread):
    opened = QtCore.Signal(float, int)
    batch_received = QtCore.Signal(object, object)
    failed = QtCore.Signal(str)

    def __init__(self, stream_name, parent=None):
        super().__init__(parent)
        self.stream_name = stream_name
        self.listener_lock = Lock()
        self.listener = None

    def subscribe(self, listener):
        with self.listener_lock:
            if self.listener is not None:
                raise RuntimeError("An experiment is already using the live EEG stream.")
            self.listener = listener

    def unsubscribe(self, listener):
        with self.listener_lock:
            if self.listener == listener:
                self.listener = None

    def run(self):
        inlet = None
        try:
            matches = resolve_byprop("name", self.stream_name, timeout=5.0)
            if self.isInterruptionRequested():
                return
            if not matches:
                raise RuntimeError("스트림을 찾지 못했습니다. Unicorn LSL의 Streamname과 Start를 확인하세요.")

            stream = matches[0]
            rate = stream.nominal_srate()
            count = stream.channel_count()
            if count < len(CHANNELS) or not np.isfinite(rate) or rate <= 0:
                raise RuntimeError("샘플링 속도가 있는 8채널 이상의 EEG 스트림이 필요합니다.")

            inlet = StreamInlet(stream, max_buflen=5, processing_flags=proc_clocksync)
            inlet.open_stream(timeout=3.0)
            if self.isInterruptionRequested():
                return
            self.opened.emit(rate, count)
            while not self.isInterruptionRequested():
                samples, timestamps = inlet.pull_chunk(timeout=0.10, max_samples=512)
                if samples:
                    data = np.asarray(samples, dtype=np.float64)
                    times = np.asarray(timestamps, dtype=np.float64)
                    with self.listener_lock:
                        if self.listener is not None:
                            self.listener(data, times)
                    self.batch_received.emit(data, times)
        except (RuntimeError, OSError, ValueError) as error:
            if not self.isInterruptionRequested():
                self.failed.emit(str(error))
        finally:
            if inlet is not None:
                inlet.close_stream()


class ChartCard(QtWidgets.QFrame):
    def __init__(self, title, caption):
        super().__init__()
        self.setObjectName("card")
        self.body = QtWidgets.QVBoxLayout(self)
        self.body.setContentsMargins(13, 10, 12, 7)
        self.body.setSpacing(5)
        heading = QtWidgets.QHBoxLayout()
        name = QtWidgets.QLabel(title)
        name.setObjectName("section")
        self.caption = QtWidgets.QLabel(caption)
        self.caption.setObjectName("muted")
        heading.addWidget(name)
        heading.addStretch()
        heading.addWidget(self.caption)
        self.body.addLayout(heading)

    def add_plot(self):
        graph = pg.GraphicsLayoutWidget()
        graph.setBackground(PANEL_BG)
        self.body.addWidget(graph, 1)
        plot = graph.addPlot()
        plot.setMenuEnabled(False)
        plot.hideButtons()
        plot.setMouseEnabled(x=False, y=False)
        plot.showGrid(x=True, y=True, alpha=0.20)
        plot.setLabel("bottom", "최근 시간 (s)", color=MUTED)
        for name in ("bottom", "left"):
            plot.getAxis(name).enableAutoSIPrefix(False)
        return plot


class PlotPanel(ChartCard):
    def __init__(self, title, caption, x_label, spectrum=False):
        super().__init__(title, caption)

        graph = pg.GraphicsLayoutWidget()
        graph.setBackground(PANEL_BG)
        graph.ci.layout.setContentsMargins(0, 0, 0, 0)
        graph.ci.layout.setHorizontalSpacing(4)
        graph.ci.layout.setVerticalSpacing(2)
        graph.ci.layout.setColumnFixedWidth(0, 84)
        self.body.addWidget(graph, 1)

        self.axes = []
        self.curves = []
        tick_font = QtGui.QFont("Segoe UI", 9)
        for row, (channel, color) in enumerate(zip(CHANNEL_LABELS, CHANNEL_COLORS)):
            tag = pg.LabelItem(channel, color=color, size="10pt", bold=True, justify="left")
            graph.addItem(tag, row=row, col=0)
            plot = graph.addPlot(row=row, col=1)
            graph.ci.layout.setRowStretchFactor(row, 1)
            plot.setMenuEnabled(False)
            plot.hideButtons()
            plot.setMouseEnabled(x=False, y=False)
            plot.enableAutoRange(x=False, y=True)
            plot.showGrid(y=True, alpha=0.23)

            left = plot.getAxis("left")
            bottom = plot.getAxis("bottom")
            for axis in (left, bottom):
                axis.setPen(pg.mkPen("#3e5363"))
                axis.setTextPen(pg.mkPen(MUTED))
                axis.setStyle(tickFont=tick_font)
                axis.enableAutoSIPrefix(False)
            left.setWidth(65)
            if row == len(CHANNELS) - 1:
                plot.setLabel("bottom", x_label, color=MUTED)
            else:
                plot.hideAxis("bottom")

            pen = pg.mkPen(color, width=1.4)
            if spectrum:
                fill = QtGui.QColor(color)
                fill.setAlpha(34)
                curve = plot.plot(pen=pen, fillLevel=0, brush=pg.mkBrush(fill))
                plot.setLimits(yMin=0)
            else:
                curve = plot.plot(pen=pen)
            self.axes.append(plot)
            self.curves.append(curve)

    def set_x_range(self, minimum, maximum):
        for plot in self.axes:
            plot.setXRange(minimum, maximum, padding=0)

    def draw(self, x, y):
        for index, curve in enumerate(self.curves):
            curve.setData(x, y[:, index])

    def clear(self):
        for curve in self.curves:
            curve.clear()


@dataclass
class PowerSnapshot:
    second: int
    bands_percent: np.ndarray
    features_db: np.ndarray
    frequencies: np.ndarray
    density_db: np.ndarray


def power_snapshot(data, rate, timestamp):
    samples = data[-round(FFT_SECONDS * rate):]
    frequencies, density, power = welch_bands(samples, rate, BANDS)
    total = power.sum(axis=1, keepdims=True)
    percentages = np.divide(
        100 * power, total, out=np.full_like(power, np.nan), where=total > 0
    )
    # The indices are Fz / theta and Pz, PO7, Oz, PO8 / alpha.
    features = np.array([power[0, 1], power[4:, 2].mean()])
    features_db = log_power(features)
    visible = (frequencies >= 1) & (frequencies <= 30)
    density_db = log_power(density[visible])
    return PowerSnapshot(int(timestamp), percentages, features_db, frequencies[visible], density_db)


class BandPanel(ChartCard):
    def __init__(self):
        super().__init__("채널별 상대 밴드 파워", "최근 4초 · 1–20 Hz 대비")
        table = QtWidgets.QTableWidget(len(CHANNELS), len(BANDS))
        table.setHorizontalHeaderLabels([f"{name}\n{low}–{high} Hz" for name, low, high in BANDS])
        table.setVerticalHeaderLabels(CHANNEL_LABELS)
        table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.Stretch)
        table.horizontalHeader().setMinimumHeight(42)
        table.verticalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.Stretch)
        table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.NoSelection)
        table.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self.body.addWidget(table, 1)
        self.cells = []
        for row in range(len(CHANNELS)):
            cell_row = []
            for column in range(len(BANDS)):
                cell = QtWidgets.QTableWidgetItem()
                cell.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
                table.setItem(row, column, cell)
                cell_row.append(cell)
            self.cells.append(cell_row)
        self.draw()

    def draw(self, percentages=None):
        for row, cells in enumerate(self.cells):
            for column, cell in enumerate(cells):
                value = np.nan if percentages is None else percentages[row, column]
                if not np.isfinite(value):
                    cell.setText("—")
                    cell.setBackground(QtGui.QColor(PANEL_BG))
                else:
                    level = min(1.0, max(0.0, value / 100))
                    cell.setText(f"{value:.1f}%")
                    cell.setBackground(QtGui.QColor(
                        25 + round(24 * level), 41 + round(78 * level), 53 + round(61 * level)
                    ))


class TrendPanel(ChartCard):
    def __init__(self):
        super().__init__("세타·알파 파워 추세", "최근 60초 · 1초 갱신")
        plot = self.add_plot()
        plot.setLabel("left", "밴드 파워 (dB re 1 µV²)", color=MUTED)
        plot.setXRange(-ANALYSIS_HISTORY_SECONDS, 0, padding=0)
        plot.enableAutoRange(x=False, y=True)
        plot.addLegend(offset=(10, 10), labelTextColor="#dae6ee", brush="#0f1821")
        self.curves = []
        for name, color in (
            (f"{CHANNEL_LABELS[0]} 세타 · 4–8 Hz", CHANNEL_COLORS[0]),
            ("후방 4채널 알파 평균 · 8–13 Hz", CHANNEL_COLORS[6]),
        ):
            self.curves.append(plot.plot(
                name=name, pen=pg.mkPen(color, width=2), symbol="o", symbolSize=4,
                symbolBrush=color, symbolPen=None, connect="finite",
            ))

    def draw(self, history):
        if not history:
            for curve in self.curves:
                curve.clear()
            return
        end = history[-1].second
        times = np.arange(1 - ANALYSIS_HISTORY_SECONDS, 1)
        values = np.full((len(times), len(self.curves)), np.nan)
        for entry in history:
            values[entry.second - end - times[0]] = entry.features_db
        for index, curve in enumerate(self.curves):
            curve.setData(times, values[:, index])


class SpectrogramPanel(ChartCard):
    def __init__(self):
        super().__init__("시간–주파수 파워", "최근 60초 · 1초 갱신")
        controls = QtWidgets.QHBoxLayout()
        channels = QtWidgets.QLabel("EEG 채널")
        channels.setObjectName("muted")
        controls.addWidget(channels)
        self.channel = QtWidgets.QComboBox()
        self.channel.addItems(CHANNEL_LABELS)
        controls.addWidget(self.channel)
        controls.addStretch()
        self.body.addLayout(controls)
        self.plot = self.add_plot()
        self.plot.setLabel("left", "주파수 (Hz)", color=MUTED)
        self.plot.setXRange(-ANALYSIS_HISTORY_SECONDS, 0, padding=0)
        self.plot.setYRange(1, 30, padding=0)
        self.image = pg.ImageItem(axisOrder="row-major")
        self.plot.addItem(self.image)
        self.colorbar = pg.ColorBarItem(
            values=(-20, 30), colorMap=pg.colormap.get("viridis"),
            label="dB re 1 µV²/Hz", interactive=False,
        )
        self.colorbar.setImageItem(self.image, insert_in=self.plot)

    def draw(self, history):
        self.image.setVisible(bool(history))
        if not history:
            return
        last = history[-1]
        frequencies = last.frequencies
        if len(frequencies) < 2:
            self.image.hide()
            return
        channel = self.channel.currentIndex()
        image = np.full((len(frequencies), ANALYSIS_HISTORY_SECONDS), np.nan)
        start = last.second - ANALYSIS_HISTORY_SECONDS + 1
        for entry in history:
            image[:, entry.second - start] = entry.density_db[:, channel]

        low, high = np.nanpercentile(image, [5, 98])
        low = min(low, high - 20)
        width = frequencies[1] - frequencies[0]
        self.image.setImage(image, autoLevels=False, levels=(low, high))
        self.image.setRect(QtCore.QRectF(
            -ANALYSIS_HISTORY_SECONDS, frequencies[0] - width / 2,
            ANALYSIS_HISTORY_SECONDS, len(frequencies) * width,
        ))
        self.colorbar.setLevels((low, high))
        self.plot.setYRange(frequencies[0], frequencies[-1], padding=0)


class AnalysisViews(QtWidgets.QStackedWidget):
    def __init__(self, fft_panel, workload_panel):
        super().__init__()
        self.history = deque()
        self.band = BandPanel()
        self.trend = TrendPanel()
        self.spectrogram = SpectrogramPanel()
        for panel in (fft_panel, self.band, self.trend, self.spectrogram, workload_panel):
            self.addWidget(panel)
        self.currentChanged.connect(self.refresh)
        self.spectrogram.channel.currentIndexChanged.connect(self.refresh)

    def reset(self):
        self.history.clear()
        self.refresh()

    def update_power(self, data, rate, timestamp):
        second = int(timestamp)
        if self.history and second == self.history[-1].second:
            return
        if self.history and second < self.history[-1].second:
            self.history.clear()
        self.history.append(power_snapshot(data, rate, timestamp))
        while second - self.history[0].second >= ANALYSIS_HISTORY_SECONDS:
            self.history.popleft()
        self.refresh()

    def refresh(self):
        panel = self.currentWidget()
        if panel is self.band:
            self.band.draw(self.history[-1].bands_percent if self.history else None)
        elif panel is self.trend:
            self.trend.draw(self.history)
        elif panel is self.spectrogram:
            self.spectrogram.draw(self.history)


class CsvRecording:
    def __init__(self, channel_count, started, condition="", duration_seconds=0):
        self.started = started
        self.deadline = started + duration_seconds if duration_seconds else None
        self.stopped = None
        self.rows = 0
        self.condition = condition
        condition_prefix = f"{condition}_" if condition else ""
        self.filename = f"unicorn_eeg_{condition_prefix}{datetime.now():%Y%m%d_%H%M%S}.csv"
        self.file = NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", prefix="unicorn_eeg_", suffix=".csv", delete=False
        )
        self.path = Path(self.file.name)
        self.writer = csv.writer(self.file)
        if channel_count == len(CHANNELS) + len(AUX_CHANNELS):
            names = (*CHANNELS, *AUX_CHANNELS)
        else:
            names = (*CHANNELS, *(f"signal_{i + 1}" for i in range(len(CHANNELS), channel_count)))
        try:
            label_column = ("condition",) if condition else ()
            self.writer.writerow(("lsl_time_s", "elapsed_s", *names, *label_column))
        except OSError:
            self.file.close()
            self.path.unlink(missing_ok=True)
            raise

    def append(self, samples, timestamps):
        selected = np.isfinite(timestamps) & (timestamps >= self.started)
        cutoff = self.stopped if self.stopped is not None else self.deadline
        if cutoff is not None:
            selected &= timestamps < cutoff
        label = (self.condition,) if self.condition else ()
        self.writer.writerows(
            (f"{stamp:.9f}", f"{stamp - self.started:.9f}", *row, *label)
            for row, stamp in zip(samples[selected], timestamps[selected])
        )
        self.rows += int(selected.sum())


class CsvSaveWorker(QtCore.QThread):
    saved = QtCore.Signal(str)
    failed = QtCore.Signal(str)

    def __init__(self, source, destination, parent=None):
        super().__init__(parent)
        self.source = source
        self.destination = destination

    def run(self):
        output = QtCore.QSaveFile(self.destination)
        try:
            if not output.open(QtCore.QIODevice.OpenModeFlag.WriteOnly):
                raise OSError(output.errorString())
            with self.source.open("rb") as source:
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    if output.write(block) != len(block):
                        raise OSError(output.errorString())
            if not output.commit():
                raise OSError(output.errorString())
        except OSError as error:
            if output.isOpen():
                output.cancelWriting()
            self.failed.emit(str(error))
        else:
            self.saved.emit(self.destination)


class RecordedSamplesReader(QtCore.QThread):
    samples_ready = QtCore.Signal(object)
    failed = QtCore.Signal(str)

    def __init__(self, path, parent):
        super().__init__(parent)
        self.path = path

    def run(self):
        try:
            with self.path.open(encoding="utf-8-sig", newline="") as file:
                reader = csv.DictReader(file)
                columns = ("elapsed_s", *CHANNELS)
                if not set(columns).issubset(reader.fieldnames or ()):
                    raise ValueError("elapsed_s와 8개 EEG 열이 있는 기록이 필요합니다.")

                def values():
                    for row in reader:
                        if self.isInterruptionRequested():
                            return
                        yield from (float(row[column]) if row[column] else np.nan for column in columns)

                samples = np.fromiter(values(), dtype=np.float64).reshape(-1, len(columns))
            if self.isInterruptionRequested():
                return
            samples = samples[np.isfinite(samples[:, 0]) & (samples[:, 0] >= 0)]
            if len(samples) == 0:
                raise ValueError("표시할 샘플이 없습니다.")
            self.samples_ready.emit(samples)
        except (OSError, ValueError, MemoryError, csv.Error) as error:
            self.failed.emit(str(error))


class RecordingPreview(QtWidgets.QDialog):
    def __init__(self, path, parent):
        super().__init__(parent)
        self.setWindowTitle("저장된 EEG 파형")
        self.resize(940, 680)
        self.data = None
        self.close_when_loaded = False
        layout = QtWidgets.QVBoxLayout(self)
        file_name = QtWidgets.QLabel(path.name)
        file_name.setObjectName("section")
        file_name.setWordWrap(True)
        layout.addWidget(file_name)

        controls = QtWidgets.QHBoxLayout()
        controls.addWidget(QtWidgets.QLabel(f"{WINDOW_SECONDS}초 구간"))
        self.segment = QtWidgets.QSpinBox()
        self.segment.setRange(1, 1)
        self.segment.setEnabled(False)
        self.segment.valueChanged.connect(self.show_segment)
        controls.addWidget(self.segment)
        self.status = QtWidgets.QLabel("CSV 읽는 중")
        self.status.setObjectName("muted")
        self.status.setWordWrap(True)
        controls.addWidget(self.status, 1)
        layout.addLayout(controls)

        self.waveforms = PlotPanel("저장된 원본 파형", "µV", "기록 시작 기준 시간 (s)")
        self.waveforms.set_x_range(0, WINDOW_SECONDS)
        layout.addWidget(self.waveforms, 1)
        buttons = QtWidgets.QDialogButtonBox()
        buttons.addButton("닫기", QtWidgets.QDialogButtonBox.ButtonRole.RejectRole)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self.reader = RecordedSamplesReader(path, self)
        self.reader.samples_ready.connect(self.on_samples)
        self.reader.failed.connect(self.status.setText)
        self.reader.finished.connect(self.on_reader_finished)
        self.reader.start()

    def on_samples(self, samples):
        self.data = samples
        segments = int(np.max(samples[:, 0]) // WINDOW_SECONDS) + 1
        self.segment.setMaximum(segments)
        self.segment.setSuffix(f" / {segments}")
        self.segment.setEnabled(True)
        self.show_segment()

    def show_segment(self):
        if self.data is None:
            return
        start = (self.segment.value() - 1) * WINDOW_SECONDS
        end = start + WINDOW_SECONDS
        times = self.data[:, 0]
        selected = self.data[(times >= start) & (times < end)]
        self.waveforms.set_x_range(start, end)
        self.waveforms.draw(selected[:, 0], selected[:, 1:])
        self.status.setText(f"{start}–{end}초 · {len(selected):,} 샘플")

    def on_reader_finished(self):
        reader = self.reader
        self.reader = None
        reader.deleteLater()
        if self.close_when_loaded:
            super().reject()

    def reject(self):
        if self.reader is not None:
            self.close_when_loaded = True
            self.reader.requestInterruption()
            return
        super().reject()


def field(label, control):
    layout = QtWidgets.QVBoxLayout()
    layout.setSpacing(4)
    name = QtWidgets.QLabel(label)
    name.setObjectName("muted")
    layout.addWidget(name)
    layout.addWidget(control)
    return layout


class PlotterWindow(QtWidgets.QMainWindow):
    def __init__(self, stream_name, catalog_path=RECORDING_CATALOG, *, auto_connect=True):
        super().__init__()
        self.setWindowTitle("Unicorn EEG Lab")
        self.resize(1370, 890)
        self.setMinimumSize(980, 660)

        self.receiver = None
        self.experiment = None
        self.recording_preview = None
        self.close_after_preview = False
        self.connected = False
        self.connection_error = False
        self.closing = False
        self.input_rate = UNICORN_RATE
        self.input_channels = 0
        self.raw = np.empty((0, len(CHANNELS)))
        self.last_timestamp = None
        self.last_received = None
        self.dirty = True
        self.recording = None
        self.pending_recording = None
        self.save_dialog = None
        self.save_worker = None
        self.close_after_save = False
        self.save_folder = QtCore.QStandardPaths.writableLocation(
            QtCore.QStandardPaths.StandardLocation.DocumentsLocation
        )
        self.record_stop_timer = QtCore.QTimer(self)
        self.record_stop_timer.setSingleShot(True)
        self.record_stop_timer.timeout.connect(self.finish_recording)
        self.record_deadline_timer = QtCore.QTimer(self)
        self.record_deadline_timer.setSingleShot(True)
        self.record_deadline_timer.setTimerType(QtCore.Qt.TimerType.PreciseTimer)
        self.record_deadline_timer.timeout.connect(self.schedule_record_deadline)

        self.pages = QtWidgets.QTabWidget()
        self.setCentralWidget(self.pages)
        center = QtWidgets.QWidget()
        self.pages.addTab(center, "Live EEG")
        self.decoding = DecoderPanel()
        self.pages.addTab(self.decoding, "Decoding")
        run = QtWidgets.QPushButton("Run experiment")
        run.setObjectName("primary")
        run.clicked.connect(self.open_experiment)
        self.pages.setCornerWidget(run)
        body = QtWidgets.QVBoxLayout(center)
        body.setContentsMargins(18, 14, 18, 16)
        body.setSpacing(10)

        header = QtWidgets.QHBoxLayout()
        title = QtWidgets.QLabel("Unicorn EEG")
        title.setObjectName("title")
        header.addWidget(title)
        header.addStretch()
        self.rate_info = QtWidgets.QLabel()
        self.rate_info.setObjectName("muted")
        header.addWidget(self.rate_info)
        self.status = QtWidgets.QLabel()
        self.status.setMinimumWidth(100)
        self.status.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter)
        header.addWidget(self.status)
        body.addLayout(header)
        self.set_status("연결 대기", MUTED)

        controls = QtWidgets.QFrame()
        controls.setObjectName("card")
        control_row = QtWidgets.QHBoxLayout(controls)
        control_row.setContentsMargins(12, 8, 12, 10)
        control_row.setSpacing(10)
        align_bottom = QtCore.Qt.AlignmentFlag.AlignBottom

        self.stream_name = QtWidgets.QLineEdit(stream_name)
        self.stream_name.setMinimumWidth(135)
        self.stream_name.returnPressed.connect(self.toggle_receiver)
        control_row.addLayout(field("LSL 스트림", self.stream_name), 1)
        self.connection_button = QtWidgets.QPushButton("연결")
        self.connection_button.clicked.connect(self.toggle_receiver)
        control_row.addWidget(self.connection_button, alignment=align_bottom)

        self.rate_control = QtWidgets.QComboBox()
        self.rate_control.setToolTip("장치 입력을 유지하며 분석·표시에 쓸 샘플링 속도를 조정합니다.")
        control_row.addLayout(field("분석 속도", self.rate_control))
        self.highpass = QtWidgets.QDoubleSpinBox()
        self.lowpass = QtWidgets.QDoubleSpinBox()
        for control, label, value in (
            (self.highpass, "고역 통과", 0.5),
            (self.lowpass, "저역 통과", 45.0),
        ):
            control.setDecimals(1)
            control.setRange(0.0, UNICORN_RATE / 2 - 0.1)
            control.setSingleStep(0.5)
            control.setSuffix(" Hz")
            control.setSpecialValueText("끔")
            control.setValue(value)
            control.setMinimumWidth(102)
            control_row.addLayout(field(label, control))

        self.notch = QtWidgets.QComboBox()
        for label, value in (("끔", 0), ("50 Hz", 50), ("60 Hz", 60)):
            self.notch.addItem(label, value)
        control_row.addLayout(field("노치", self.notch))
        self.apply_button = QtWidgets.QPushButton("적용")
        self.apply_button.setObjectName("primary")
        self.apply_button.clicked.connect(self.apply_settings)
        control_row.addWidget(self.apply_button, alignment=align_bottom)
        body.addWidget(controls)

        actions = QtWidgets.QHBoxLayout()
        actions.setSpacing(9)
        self.record_condition = QtWidgets.QComboBox()
        self.record_condition.addItem("클래스 미지정", "")
        for code, label in CONDITIONS.items():
            self.record_condition.addItem(label, code)
        self.record_condition.setToolTip("녹음 블록에 기록할 클래스를 선택하세요.")
        actions.addWidget(self.record_condition)
        duration_label = QtWidgets.QLabel("공통 녹음 시간")
        duration_label.setObjectName("muted")
        actions.addWidget(duration_label)
        self.record_duration = QtWidgets.QSpinBox()
        self.record_duration.setRange(0, 86_400)
        self.record_duration.setValue(60)
        self.record_duration.setSuffix("초")
        self.record_duration.setSpecialValueText("수동")
        self.record_duration.setToolTip("Class1~4에 적용할 녹음 시간을 초 단위로 설정합니다. 0은 수동 종료입니다.")
        actions.addWidget(self.record_duration)
        self.record_button = QtWidgets.QPushButton("기록 시작")
        self.record_button.setObjectName("record")
        self.record_button.setToolTip("버튼을 누른 시점부터 원본 신호를 모으고, 종료할 때 CSV 저장 위치를 선택합니다.")
        self.record_button.setEnabled(False)
        self.record_button.clicked.connect(self.toggle_recording)
        actions.addWidget(self.record_button)
        self.record_status = QtWidgets.QLabel()
        self.record_status.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Preferred
        )
        actions.addWidget(self.record_status, 1)
        self.analysis_tabs = QtWidgets.QTabBar()
        self.analysis_tabs.setExpanding(False)
        self.analysis_tabs.setDrawBase(False)
        for label in ("FFT", "밴드 파워", "특징 추세", "스펙트로그램", "클래스 비교"):
            self.analysis_tabs.addTab(label)
        actions.addWidget(self.analysis_tabs)
        body.addLayout(actions)

        self.message = QtWidgets.QLabel()
        self.message.setStyleSheet(f"color: {ALERT};")
        self.message.setWordWrap(True)
        self.message.hide()
        body.addWidget(self.message)

        charts = QtWidgets.QHBoxLayout()
        charts.setSpacing(10)
        self.waveforms = PlotPanel("시간 파형", f"최근 {TRACE_SECONDS}초 · µV", "현재 기준 시간 (s)")
        self.spectra = PlotPanel("FFT 스펙트럼", f"최근 {FFT_SECONDS}초 · 진폭 (µV)", "주파수 (Hz)", spectrum=True)
        self.spectra.caption.setToolTip("최근 4초의 평균을 제거한 뒤 Hann 창을 적용한 단측 FFT 진폭입니다.")
        self.workload = WorkloadPanel(catalog_path)
        self.workload.idle.connect(self.close_after_workload)
        self.workload.preview_requested.connect(self.show_recording_preview)
        self.analysis = AnalysisViews(self.spectra, self.workload)
        self.analysis_tabs.currentChanged.connect(self.analysis.setCurrentIndex)
        charts.addWidget(self.waveforms, 3)
        charts.addWidget(self.analysis, 2)
        body.addLayout(charts, 1)
        self.waveforms.set_x_range(-TRACE_SECONDS, 0)

        self.update_controls()
        self.apply_settings()
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.render_frame)
        self.timer.start(120)
        if auto_connect:
            QtCore.QTimer.singleShot(0, self.toggle_receiver)

    def open_experiment(self):
        if self.experiment is not None:
            self.experiment.raise_()
            return
        dialog = ExperimentDialog(self, self.open_experiment_recording, self.session_source)
        self.experiment = dialog
        dialog.finished.connect(self.experiment_closed)
        dialog.open()

    def experiment_closed(self):
        self.experiment.deleteLater()
        self.experiment = None

    def session_source(self):
        receiver = self.receiver
        if receiver is None or not self.connected or not self.connection_button.isEnabled():
            raise ValueError("Connect Unicorn LSL on the Live EEG tab first, or choose another EEG source.")
        if self.input_channels != len(CHANNELS) + len(AUX_CHANNELS) or self.input_rate != UNICORN_RATE:
            raise ValueError("In Unicorn LSL, enable all signals in one 17-channel, 250 Hz stream.")
        return receiver.stream_name, lambda: SharedLslSource(receiver)

    def open_experiment_recording(self, folder, window_seconds):
        self.pages.setCurrentWidget(self.decoding)
        self.decoding.open_experiment_recording(folder, window_seconds)

    def set_status(self, text, color):
        if self.status.text() != text:
            self.status.setText(text)
            self.status.setStyleSheet(f"font-weight: 700; color: {color};")

    def show_message(self, message):
        self.message.setText(message)
        self.message.setVisible(bool(message))

    def update_controls(self):
        previous = self.rate_control.currentData()
        self.rate_control.clear()
        rates = [self.input_rate] + [rate for rate in (125.0, 100.0, 50.0) if rate < self.input_rate]
        for rate in rates:
            self.rate_control.addItem(f"{rate:g} Hz", rate)
        saved_index = self.rate_control.findData(previous) if previous is not None else -1
        self.rate_control.setCurrentIndex(max(0, saved_index))
        nyquist = self.input_rate / 2
        self.highpass.setMaximum(max(0.0, nyquist - 0.1))
        self.lowpass.setMaximum(max(0.0, nyquist - 0.1))
        for index in range(1, self.notch.count()):
            self.notch.model().item(index).setEnabled(self.notch.itemData(index) < nyquist)
        if self.notch.currentData() >= nyquist:
            self.notch.setCurrentIndex(0)

    def apply_settings(self):
        try:
            processor = SignalProcessor(
                self.input_rate, self.rate_control.currentData(),
                self.highpass.value(), self.lowpass.value(), self.notch.currentData(),
            )
        except ValueError as error:
            self.show_message(str(error))
            return

        self.processor = processor
        self.rate_info.setText(f"입력 {self.input_rate:g} Hz   ·   분석 {processor.rate:g} Hz")
        self.spectra.set_x_range(0, processor.rate / 2)
        self.analysis.reset()
        self.show_message("")
        self.dirty = True

    def toggle_receiver(self):
        if self.receiver is not None:
            if self.recording is not None:
                self.stop_recording()
            self.connection_button.setEnabled(False)
            self.set_status("연결 종료 중", MUTED)
            self.receiver.requestInterruption()
            return

        name = self.stream_name.text().strip()
        if not name:
            self.show_message("Unicorn LSL에 표시된 Streamname을 입력하세요.")
            return
        self.connection_error = False
        self.connected = False
        self.clear_history()
        self.analysis.reset()
        self.workload.reset_live()
        self.show_message("")
        self.set_status("연결 중", MUTED)
        self.stream_name.setEnabled(False)
        self.connection_button.setText("취소")
        self.receiver = LslReceiver(name, self)
        self.receiver.opened.connect(self.on_open)
        self.receiver.batch_received.connect(self.on_batch)
        self.receiver.failed.connect(self.on_error)
        self.receiver.finished.connect(self.on_finished)
        self.receiver.start()

    def clear_history(self):
        self.raw = np.empty((0, len(CHANNELS)))
        self.last_timestamp = None
        self.last_received = None
        self.dirty = True

    def on_open(self, rate, count):
        if not self.connection_button.isEnabled():
            return
        self.connected = True
        self.input_rate = rate
        self.input_channels = count
        self.update_controls()
        self.apply_settings()
        self.connection_button.setText("연결 해제")
        self.set_status("샘플 대기", ALERT)
        self.update_record_button()

    def on_batch(self, samples, timestamps):
        if self.recording is not None:
            try:
                self.recording.append(samples, timestamps)
            except OSError as error:
                self.finish_recording(f"기록 중 쓰기 오류가 발생했습니다. {error}")
        if not self.connected or not self.connection_button.isEnabled():
            return
        self.workload.observe(samples, timestamps, self.input_rate)
        eeg = samples[:, :len(CHANNELS)]
        now = monotonic()
        if self.last_received is not None and now - self.last_received > 2.0:
            self.clear_history()

        invalid = np.flatnonzero(~np.isfinite(eeg).all(axis=1) | ~np.isfinite(timestamps))
        if len(invalid):
            self.clear_history()
            start = invalid[-1] + 1
            eeg, timestamps = eeg[start:], timestamps[start:]
            if not len(timestamps):
                return

        previous_timestamp = timestamps[0] if self.last_timestamp is None else self.last_timestamp
        gaps = np.flatnonzero(np.abs(np.diff(timestamps, prepend=previous_timestamp)) > 0.25)
        if len(gaps):
            self.clear_history()
            eeg, timestamps = eeg[gaps[-1]:], timestamps[gaps[-1]:]

        keep = max(3, round(self.input_rate * HISTORY_SECONDS))
        self.raw = np.concatenate((self.raw, eeg), axis=0)[-keep:]
        self.last_received = now
        self.last_timestamp = timestamps[-1]
        self.dirty = True

    def on_error(self, message):
        self.connection_error = True
        self.connected = False
        self.set_status("연결 확인", ALERT)
        self.show_message(message)
        self.update_record_button()

    def on_finished(self):
        receiver = self.receiver
        self.receiver = None
        self.connected = False
        self.workload.reset_live()
        receiver.deleteLater()
        self.stream_name.setEnabled(True)
        self.connection_button.setEnabled(True)
        self.connection_button.setText("연결")
        if self.recording is not None:
            self.finish_recording()
        self.update_record_button()
        if not self.connection_error:
            self.set_status("연결 대기", MUTED)
        if self.closing:
            self.close()

    def set_record_status(self, message, color=MUTED, detail=""):
        self.record_status.setText(message)
        self.record_status.setStyleSheet(f"color: {color};")
        self.record_status.setToolTip(detail)

    def update_record_button(self):
        busy = self.save_dialog is not None or self.save_worker is not None
        self.record_condition.setEnabled(self.recording is None)
        self.record_duration.setEnabled(self.recording is None)
        if self.recording is not None:
            stopping = self.recording.stopped is not None
            self.record_button.setText("기록 종료 중" if stopping else "기록 종료")
            self.record_button.setEnabled(not stopping)
        elif self.pending_recording is not None:
            self.record_button.setText("CSV 저장")
            self.record_button.setEnabled(not busy)
        else:
            self.record_button.setText("기록 시작")
            self.record_button.setEnabled(self.connected and not busy)

    def toggle_recording(self):
        if self.recording is not None:
            self.stop_recording()
        elif self.pending_recording is not None:
            self.choose_csv_path()
        elif self.connected:
            started = local_clock()
            try:
                self.recording = CsvRecording(
                    self.input_channels, started, self.record_condition.currentData(), self.record_duration.value()
                )
            except OSError as error:
                self.set_record_status("기록 시작 실패", ALERT, str(error))
                return
            self.set_record_status("기록 중 · 0 샘플", RECORD_COLOR)
            self.update_record_button()
            self.schedule_record_deadline()

    def schedule_record_deadline(self):
        recording = self.recording
        if recording is None or recording.stopped is not None or recording.deadline is None:
            return
        remaining = recording.deadline - local_clock()
        if remaining > 0:
            self.record_deadline_timer.start(ceil(remaining * 1000))
        else:
            self.stop_recording()

    def stop_recording(self):
        if self.recording.stopped is None:
            stopped = local_clock()
            if self.recording.deadline is not None:
                stopped = min(stopped, self.recording.deadline)
            self.recording.stopped = stopped
            self.record_deadline_timer.stop()
            # Allow the LSL batch containing the stop time to reach the GUI.
            self.record_stop_timer.start(500)
            self.update_record_button()

    def finish_recording(self, error=""):
        self.record_stop_timer.stop()
        self.record_deadline_timer.stop()
        recording = self.recording
        if recording is None:
            return
        self.recording = None
        try:
            recording.file.close()
        except OSError as close_error:
            error = f"기록 파일을 닫는 중 오류가 발생했습니다. {close_error}"
        if recording.rows or error:
            self.pending_recording = recording
            self.set_record_status(
                f"저장 대기 · {recording.rows:,} 샘플", ALERT if error else MUTED, error
            )
            self.choose_csv_path()
        else:
            recording.path.unlink(missing_ok=True)
            self.set_record_status("기록 구간에 수신된 샘플이 없습니다.", ALERT)
            if self.close_after_save:
                self.close_after_save = False
                self.close()
        self.update_record_button()

    def choose_csv_path(self):
        if self.save_dialog is not None or self.save_worker is not None:
            return
        folder = self.save_folder
        if not Path(folder).is_dir():
            folder = QtCore.QStandardPaths.writableLocation(QtCore.QStandardPaths.StandardLocation.DocumentsLocation)
        dialog = QtWidgets.QFileDialog(self, "EEG 기록 저장", folder, "CSV (*.csv)")
        dialog.setOption(QtWidgets.QFileDialog.Option.DontUseNativeDialog)
        dialog.setAcceptMode(QtWidgets.QFileDialog.AcceptMode.AcceptSave)
        dialog.setFileMode(QtWidgets.QFileDialog.FileMode.AnyFile)
        dialog.setDefaultSuffix("csv")
        dialog.selectFile(self.pending_recording.filename)
        dialog.finished.connect(self.on_save_path_chosen)
        self.save_dialog = dialog
        self.update_record_button()
        dialog.open()

    def on_save_path_chosen(self, result):
        dialog = self.save_dialog
        self.save_dialog = None
        files = dialog.selectedFiles() if result == QtWidgets.QDialog.DialogCode.Accepted else []
        dialog.deleteLater()
        if not files:
            self.close_after_save = False
            self.update_record_button()
            return

        destination = files[0]
        self.set_record_status("CSV 저장 중")
        self.save_worker = CsvSaveWorker(self.pending_recording.path, destination, self)
        self.save_worker.saved.connect(self.on_csv_saved)
        self.save_worker.failed.connect(self.on_csv_failed)
        self.save_worker.finished.connect(self.on_csv_save_finished)
        self.update_record_button()
        self.save_worker.start()

    def on_csv_saved(self, destination):
        recording = self.pending_recording
        self.pending_recording = None
        saved_path = Path(destination)
        self.save_folder = str(saved_path.parent)
        try:
            if recording.path.resolve() != saved_path.resolve():
                recording.path.unlink(missing_ok=True)
        except OSError:
            pass
        self.set_record_status(
            f"저장 완료 · {recording.rows:,} 샘플 · {saved_path.name}", ACCENT, destination
        )
        if recording.condition:
            self.workload.add_recording(saved_path, recording.condition, analyze=not self.close_after_save)

    def on_csv_failed(self, error):
        self.close_after_save = False
        self.set_record_status("저장 실패 · CSV 저장으로 다시 시도", ALERT, error)

    def on_csv_save_finished(self):
        worker = self.save_worker
        self.save_worker = None
        worker.deleteLater()
        self.update_record_button()
        if self.close_after_save and self.pending_recording is None:
            self.close_after_save = False
            self.close()

    def render_frame(self):
        if self.recording is not None and self.recording.stopped is None:
            now = local_clock()
            if self.recording.deadline is None:
                minutes, seconds = divmod(max(0, int(now - self.recording.started)), 60)
                clock = f"{minutes:02d}:{seconds:02d} 경과"
            else:
                minutes, seconds = divmod(max(0, ceil(self.recording.deadline - now)), 60)
                clock = f"{minutes:02d}:{seconds:02d} 남음"
            self.record_status.setText(f"기록 중 · {clock} · {self.recording.rows:,} 샘플")
        if self.connected and self.connection_button.isEnabled():
            receiving = self.last_received is not None and monotonic() - self.last_received < 2.0
            self.set_status("수신 중" if receiving else "샘플 대기", ACCENT if receiving else ALERT)
            if not receiving and self.workload.live_window is not None:
                self.workload.reset_live()
        if not self.dirty:
            return
        self.dirty = False
        if len(self.raw) < 2:
            self.waveforms.clear()
            self.spectra.clear()
            self.spectra.caption.setText(f"최근 {FFT_SECONDS}초 · 진폭 (µV)")
            return

        data = self.processor.process(self.raw)
        shown = data[-max(2, round(TRACE_SECONDS * self.processor.rate)):]
        relative_time = np.arange(1 - len(shown), 1) / self.processor.rate
        self.waveforms.draw(relative_time, shown)

        amplitude = self.processor.spectrum(data)
        if amplitude is None:
            filled = len(data) / self.processor.rate
            self.spectra.caption.setText(f"FFT 준비 중 · {filled:.1f}/{FFT_SECONDS}초")
            self.spectra.clear()
        else:
            self.spectra.caption.setText(f"최근 {FFT_SECONDS}초 · 진폭 (µV)")
            self.spectra.draw(self.processor.frequencies, amplitude)
            self.analysis.update_power(data, self.processor.rate, self.last_timestamp)

    def close_after_workload(self):
        if self.closing:
            self.close()

    def show_recording_preview(self, path):
        if self.recording_preview is not None:
            return
        dialog = RecordingPreview(path, self.workload.dialog or self)
        self.recording_preview = dialog
        dialog.finished.connect(self.on_recording_preview_closed)
        dialog.open()

    def on_recording_preview_closed(self):
        dialog = self.recording_preview
        self.recording_preview = None
        dialog.deleteLater()
        if self.close_after_preview:
            self.close_after_preview = False
            QtCore.QTimer.singleShot(0, self.close)

    def closeEvent(self, event):
        if self.experiment is not None:
            self.experiment.reject()
            event.ignore()
            return
        if self.recording_preview is not None:
            self.close_after_preview = True
            event.ignore()
            self.recording_preview.reject()
            return
        if self.recording is not None:
            self.close_after_save = True
            self.stop_recording()
            event.ignore()
            return
        if self.save_dialog is not None or self.save_worker is not None:
            self.close_after_save = True
            event.ignore()
            return
        if self.pending_recording is not None:
            buttons = QtWidgets.QMessageBox.StandardButton
            answer = QtWidgets.QMessageBox.question(
                self, "EEG 기록", "저장 대기 중인 기록을 저장할까요?",
                buttons.Save | buttons.Discard | buttons.Cancel, buttons.Save,
            )
            if answer == buttons.Save:
                self.close_after_save = True
                self.choose_csv_path()
                event.ignore()
                return
            if answer != buttons.Discard:
                event.ignore()
                return
            self.pending_recording.path.unlink(missing_ok=True)
            self.pending_recording = None
        if self.workload.worker is not None:
            self.closing = True
            event.ignore()
            return
        if self.receiver is not None and self.receiver.isRunning():
            self.closing = True
            self.receiver.requestInterruption()
            event.ignore()
            return
        super().closeEvent(event)


def create_application():
    app = QtWidgets.QApplication([])
    app.setOrganizationName("Unicorn EEG Lab")
    app.setApplicationName("Unicorn EEG Lab")
    app.setStyle("Fusion")
    palette = app.palette()
    for role in (
        QtGui.QPalette.ColorRole.WindowText,
        QtGui.QPalette.ColorRole.Text,
        QtGui.QPalette.ColorRole.ButtonText,
    ):
        palette.setColor(role, QtGui.QColor("#e5edf4"))
    palette.setColor(QtGui.QPalette.ColorRole.Window, QtGui.QColor("#0f1821"))
    palette.setColor(QtGui.QPalette.ColorRole.Base, QtGui.QColor("#1c2c39"))
    palette.setColor(QtGui.QPalette.ColorRole.Button, QtGui.QColor("#1c2c39"))
    app.setPalette(palette)
    app.setStyleSheet(STYLE)
    pg.setConfigOptions(antialias=True, foreground=MUTED, background=PANEL_BG)
    return app


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--stream", default=DEFAULT_STREAM, help="Unicorn LSL Streamname")
    parser.add_argument("--no-connect", action="store_true", help="Wait for a manual connection")
    args = parser.parse_args()

    app = create_application()
    catalog = RECORDING_CATALOG
    if getattr(sys, "frozen", False):
        data = QtCore.QStandardPaths.writableLocation(QtCore.QStandardPaths.StandardLocation.AppLocalDataLocation)
        catalog = Path(data) / "unicorn_recordings.sqlite3"
    window = PlotterWindow(args.stream, catalog, auto_connect=not args.no_connect)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
