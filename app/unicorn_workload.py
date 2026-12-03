"""Signal quality, spectral features, and block-wise workload comparison."""

from collections import Counter
from contextlib import closing
import csv
from dataclasses import dataclass
from hashlib import sha256
from io import StringIO
from itertools import combinations, groupby
from pathlib import Path
import re
import sqlite3

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from scipy import optimize, signal, special


CHANNELS = ("Fz", "C3", "Cz", "C4", "Pz", "PO7", "Oz", "PO8")
CHANNEL_LABELS = tuple(f"CH{index} ({site})" for index, site in enumerate(CHANNELS, 1))
CHANNEL_LABEL_BY_SITE = dict(zip(CHANNELS, CHANNEL_LABELS))
AUX_CHANNELS = (
    "ACC_X_g", "ACC_Y_g", "ACC_Z_g", "GYR_X_deg_s", "GYR_Y_deg_s", "GYR_Z_deg_s",
    "BAT_pct", "CNT", "VALID",
)
CONDITIONS = {f"Class{index}": f"Class{index}" for index in range(1, 5)}
RATE = 250.0
WINDOW_SECONDS = 4
ONSET_SECONDS = 4
RECORDING_CATALOG = Path(__file__).resolve().parent.parent / "work" / "unicorn_recordings.sqlite3"
FEATURE_BANDS = (("delta", 1, 4), ("theta", 4, 8), ("alpha", 8, 13), ("beta", 13, 30))
FEATURE_CHANNEL_BANDS = tuple(
    (channel, band, low, high)
    for channel in CHANNELS
    for band, low, high in FEATURE_BANDS
    if (channel, band) != ("Fz", "theta")
)
FEATURE_NAMES = ("Fz_theta_dB", "posterior_alpha_dB") + tuple(
    f"{channel}_{band}_dB" for channel, band, _, _ in FEATURE_CHANNEL_BANDS
)
BAND_LABELS = {"delta": "델타", "theta": "세타", "alpha": "알파", "beta": "베타"}
FEATURE_LABELS = (f"{CHANNEL_LABELS[0]} 세타 · 4–8 Hz", "후방 평균 알파 · 8–13 Hz") + tuple(
    f"{CHANNEL_LABEL_BY_SITE[channel]} {BAND_LABELS[band]} · {low}–{high} Hz"
    for channel, band, low, high in FEATURE_CHANNEL_BANDS
)
QUALITY = {
    "ok": "사용 가능",
    "short": "짧거나 샘플이 부족한 구간",
    "clock": "시각 불연속",
    "loss": "전송 누락 또는 유효하지 않은 샘플",
    "drift": "큰 공통 신호 이동",
    "amplitude": "큰 진폭 또는 포화",
    "flat": "평탄한 채널",
    "motion": "머리 움직임",
}
FILTER = signal.butter(4, (1, 40), btype="bandpass", fs=RATE, output="sos")


@dataclass
class Window:
    start: float
    quality: str
    features: np.ndarray = None
    interpolated: int = 0


@dataclass
class Block:
    path: Path
    condition: str
    windows: list

    @property
    def accepted(self):
        return [window.features for window in self.windows if window.features is not None]

    @property
    def median(self):
        accepted = self.accepted
        return np.median(accepted, axis=0) if accepted else None


@dataclass
class Comparison:
    classes: tuple
    predictions: dict
    balanced_accuracy: float


class RecordingCatalog:
    def __init__(self, path):
        self.path = Path(path)

    def connect(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        return sqlite3.connect(self.path, timeout=0.5)

    def entries(self):
        if not self.path.is_file():
            return []
        with closing(self.connect()) as db:
            return [
                (Path(path), condition, bool(included))
                for path, condition, included in db.execute(
                    "SELECT path, class_name, included FROM recordings ORDER BY rowid"
                )
                if condition in CONDITIONS
            ]

    def save(self, recordings, replace_selection=False):
        with closing(self.connect()) as db, db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS recordings ("
                "path TEXT PRIMARY KEY, class_name TEXT NOT NULL, included INTEGER NOT NULL)"
            )
            if replace_selection:
                db.execute("UPDATE recordings SET included = 0 WHERE included = 1")
            db.executemany(
                "INSERT INTO recordings (path, class_name, included) VALUES (?, ?, 1) "
                "ON CONFLICT(path) DO UPDATE SET class_name = excluded.class_name, included = 1",
                [(str(path), condition) for path, condition in recordings.items()],
            )


def welch_bands(data, rate, bands):
    segment = min(len(data), max(2, round(2 * rate)))
    frequencies, density = signal.welch(
        data, fs=rate, nperseg=segment, noverlap=segment // 2, axis=0
    )
    width = frequencies[1] - frequencies[0]
    power = np.column_stack([
        density[(frequencies >= low) & (frequencies < high)].sum(axis=0) * width
        for _, low, high in bands
    ])
    return frequencies, density, power


def log_power(power):
    return 10 * np.log10(np.maximum(power, 1e-12))


def analyze_window(samples, times, start=0.0):
    expected = round(RATE * WINDOW_SECONDS)
    if len(samples) < expected * 0.97 or len(samples) > expected * 1.03:
        return Window(start, "short")
    steps = np.diff(times)
    if (not np.isfinite(times).all() or np.any(steps < -0.01) or
            np.any(steps > 0.12) or not 3.85 <= times[-1] - times[0] <= 4.15):
        return Window(start, "clock")

    eeg = samples[:, :len(CHANNELS)]
    usable = np.isfinite(eeg).all(axis=1)
    indices = np.arange(len(samples))
    has_aux = samples.shape[1] == len(CHANNELS) + len(AUX_CHANNELS)
    if has_aux:
        counters = samples[:, 15]
        if not np.isfinite(counters).all():
            return Window(start, "loss")
        steps = np.diff(counters)
        if np.any(steps < 1) or np.any(steps > 4) or np.any(steps != np.rint(steps)):
            return Window(start, "loss")
        indices = np.rint(counters - counters[0]).astype(int)
        usable &= samples[:, 16] == 1

    span = indices[-1] + 1
    missing = span - int(usable.sum())
    if not expected * 0.97 <= span <= expected * 1.03 or missing > span * 0.02:
        return Window(start, "loss")
    good_indices = indices[usable]
    if (good_indices[0] > 3 or span - 1 - good_indices[-1] > 3 or
            np.any(np.diff(good_indices) > 4)):
        return Window(start, "loss")

    if has_aux:
        movement = samples[usable, 8:14]
        if not np.isfinite(movement).all():
            return Window(start, "loss")
        acceleration = movement[:, :3]
        accel_change = np.linalg.norm(acceleration - np.median(acceleration, axis=0), axis=1)
        rotation = np.linalg.norm(movement[:, 3:], axis=1)
        if np.percentile(accel_change, 95) > 0.18 or np.percentile(rotation, 95) > 35:
            return Window(start, "motion")

    if missing:
        grid = np.arange(span)
        eeg = np.column_stack([
            np.interp(grid, good_indices, values) for values in eeg[usable].T
        ])

    common = np.median(eeg, axis=1)
    edge = round(RATE / 2)
    if abs(np.median(common[-edge:]) - np.median(common[:edge])) > 500:
        return Window(start, "drift")
    if np.max(np.abs(eeg)) >= 700_000:
        return Window(start, "amplitude")
    filtered = signal.sosfiltfilt(FILTER, eeg, axis=0)
    ranges = np.ptp(filtered, axis=0)
    if np.max(ranges) > 350:
        return Window(start, "amplitude")
    if np.min(ranges) < 0.5:
        return Window(start, "flat")

    _, _, power = welch_bands(filtered, RATE, FEATURE_BANDS)
    # Fz theta is already the first feature.
    channel_features = np.delete(log_power(power).ravel(), 1)
    features = np.r_[log_power([power[0, 1], power[4:, 2].mean()]), channel_features]
    return Window(start, "ok", features, missing)


def infer_condition(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as file:
        row = next(csv.DictReader(file), {})
        label = (row.get("condition") or "").strip()
        if label:
            match = re.fullmatch(r"class[-_ ]?([1-4])", label, re.IGNORECASE)
            return f"Class{match[1]}" if match else label
    name = Path(path).stem.lower()
    match = re.search(r"(?<![a-z0-9])class[-_ ]?([1-4])(?![a-z0-9])", name)
    if match:
        return f"Class{match[1]}"
    if "휴식" in name or re.search(r"(?<![a-z0-9])rest(?![a-z0-9])", name):
        return "rest"
    match = re.search(r"(?<![a-z0-9])([03])[-_ ]?back(?![a-z0-9])", name)
    return f"{match[1]}-back" if match else ""


def read_block(path, condition):
    path = Path(path)
    windows = []
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        names = set(reader.fieldnames or ())
        if not {"elapsed_s", *CHANNELS}.issubset(names):
            raise ValueError("elapsed_s와 8개 EEG 열이 있는 플로터 CSV가 필요합니다.")
        columns = (*CHANNELS, *AUX_CHANNELS) if set(AUX_CHANNELS).issubset(names) else CHANNELS
        last = -np.inf

        def timed_rows():
            nonlocal last
            for row in reader:
                time = float(row["elapsed_s"])
                if not np.isfinite(time) or time < last - 0.01:
                    raise ValueError("CSV의 경과 시간이 불연속입니다.")
                last = time
                if time >= ONSET_SECONDS:
                    yield time, row

        for index, rows in groupby(timed_rows(), lambda item: int(item[0] // WINDOW_SECONDS)):
            rows = list(rows)
            times = np.asarray([time for time, _ in rows])
            samples = np.asarray([
                [float(row[col]) if row[col] else np.nan for col in columns] for _, row in rows
            ])
            windows.append(analyze_window(samples, times, index * WINDOW_SECONDS))
    return Block(path, condition, windows)


def condition_summary(blocks):
    summary = {}
    for code in CONDITIONS:
        matching = [block for block in blocks if block.condition == code]
        medians = [median for block in matching if (median := block.median) is not None]
        total = sum(len(block.windows) for block in matching)
        usable = sum(len(block.accepted) for block in matching)
        features = np.median(medians, axis=0) if medians else None
        summary[code] = (len(medians), usable, total, features)
    return summary


def classify(train_x, train_y, test_x):
    center = train_x.mean(axis=0)
    scale = np.maximum(train_x.std(axis=0), 1.0)
    normalized = (train_x - center) / scale
    design = np.column_stack((np.ones(len(normalized)), normalized))
    counts = np.bincount(train_y)
    n_classes = len(counts)
    targets = np.eye(n_classes)[train_y]
    weights = 1 / (n_classes * counts[train_y])

    def loss_and_gradient(flat):
        params = flat.reshape(design.shape[1], n_classes)
        logits = design @ params
        log_probs = logits - special.logsumexp(logits, axis=1, keepdims=True)
        penalty = 0.10 * np.sum(params[1:] ** 2)
        loss = -np.dot(weights, log_probs[np.arange(len(train_y)), train_y]) + penalty
        gradient = design.T @ (weights[:, None] * (np.exp(log_probs) - targets))
        gradient[1:] += 0.20 * params[1:]
        return loss, gradient.ravel()

    fit = optimize.minimize(
        loss_and_gradient, np.zeros(design.shape[1] * n_classes), jac=True, method="L-BFGS-B"
    )
    if not fit.success:
        raise ValueError("로지스틱 회귀가 수렴하지 않았습니다.")
    params = fit.x.reshape(design.shape[1], n_classes)
    normalized_test = (test_x - center) / scale
    return int(np.argmax(params[0] + normalized_test @ params[1:]))


def compare_blocks(blocks):
    eligible = [(block, median) for block in blocks if (median := block.median) is not None]
    counts = Counter(block.condition for block, _ in eligible)
    classes = tuple(condition for condition in CONDITIONS if counts[condition] >= 2)
    if len(classes) < 2:
        return None
    selected = [(block, features) for block, features in eligible if block.condition in classes]
    x = np.asarray([features for _, features in selected])
    y = np.asarray([classes.index(block.condition) for block, _ in selected])
    predictions = []
    for index in range(len(x)):
        train = np.arange(len(x)) != index
        predictions.append(classify(x[train], y[train], x[index]))
    predicted = np.asarray(predictions)
    balanced = np.mean([np.mean(predicted[y == i] == i) for i in range(len(classes))])
    labels = {block.path: classes[guess] for (block, _), guess in zip(selected, predictions)}
    return Comparison(classes, labels, balanced)


def ranked_features(summary, pair=None):
    values = {condition: entry[3] for condition, entry in summary.items() if entry[3] is not None}
    if len(values) < 2:
        return []
    difference = values[pair[1]] - values[pair[0]] if pair else np.ptp(list(values.values()), axis=0)
    order = np.argsort(-np.abs(difference), kind="stable")
    return [(index, difference[index]) for index in order]


class AnalysisWorker(QtCore.QThread):
    result = QtCore.Signal(object, object, object, object, object)

    def __init__(self, recordings, cache, parent):
        super().__init__(parent)
        self.recordings = recordings
        self.cache = cache

    def run(self):
        blocks = []
        errors = []
        seen = set()
        cache = {}
        for path, condition in self.recordings:
            try:
                stat = path.stat()
                stamp = (stat.st_size, stat.st_mtime_ns)
                cached = self.cache.get(path)
                if cached is not None and cached[0] == stamp:
                    _, key, windows = cached
                else:
                    digest = sha256()
                    with path.open("rb") as source:
                        for chunk in iter(lambda: source.read(1024 * 1024), b""):
                            digest.update(chunk)
                    key = digest.digest()
                    windows = None
                if key in seen:
                    errors.append(f"{path.name} · 내용이 같은 녹음을 제외했습니다.")
                    continue
                if windows is None:
                    windows = read_block(path, condition).windows
                seen.add(key)
                cache[path] = (stamp, key, windows)
                blocks.append(Block(path, condition, windows))
            except (OSError, ValueError, TypeError, csv.Error) as error:
                errors.append(f"{path.name} · {error}")
        try:
            comparison = compare_blocks(blocks)
        except ValueError as error:
            comparison = None
            errors.append(str(error))
        self.result.emit(blocks, condition_summary(blocks), comparison, errors, cache)


def result_table(headers):
    table = QtWidgets.QTableWidget(0, len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.verticalHeader().hide()
    table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.Stretch)
    table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
    return table


class RecordingList(QtWidgets.QDialog):
    preview_requested = QtCore.Signal(object)

    def __init__(self, records, included, analyses, parent):
        super().__init__(parent)
        self.records = list(records.items())
        self.setWindowTitle("클래스별 기록 목록")
        self.resize(760, 460)
        layout = QtWidgets.QVBoxLayout(self)

        controls = QtWidgets.QHBoxLayout()
        self.class_filter = QtWidgets.QComboBox()
        self.class_filter.addItem("전체 클래스", "")
        for condition in CONDITIONS:
            self.class_filter.addItem(condition, condition)
        controls.addWidget(self.class_filter)
        controls.addStretch()
        include_all = QtWidgets.QPushButton("전체 포함")
        include_all.clicked.connect(lambda: self.set_all(True))
        controls.addWidget(include_all)
        exclude_all = QtWidgets.QPushButton("전체 해제")
        exclude_all.clicked.connect(lambda: self.set_all(False))
        controls.addWidget(exclude_all)
        self.preview_button = QtWidgets.QPushButton("파형 보기")
        self.preview_button.clicked.connect(self.show_preview)
        controls.addWidget(self.preview_button)
        layout.addLayout(controls)

        self.table = result_table(("분석 포함", "클래스", "녹음 파일", "사용 구간"))
        header = self.table.horizontalHeader()
        for column, width in ((0, 85), (1, 95), (3, 110)):
            header.setSectionResizeMode(column, QtWidgets.QHeaderView.ResizeMode.Fixed)
            header.resizeSection(column, width)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setRowCount(len(self.records))
        for row, (path, condition) in enumerate(self.records):
            available = path.is_file()
            checkbox = QtWidgets.QTableWidgetItem()
            checkbox.setFlags(
                (QtCore.Qt.ItemFlag.ItemIsEnabled | QtCore.Qt.ItemFlag.ItemIsSelectable |
                 QtCore.Qt.ItemFlag.ItemIsUserCheckable) if available
                else QtCore.Qt.ItemFlag.NoItemFlags
            )
            checkbox.setCheckState(
                QtCore.Qt.CheckState.Checked if available and path in included else QtCore.Qt.CheckState.Unchecked
            )
            self.table.setItem(row, 0, checkbox)
            block = analyses.get(path)
            status = "파일 없음" if not available else (
                f"{len(block.accepted)}/{len(block.windows)}" if block is not None else "—"
            )
            for column, text in enumerate((condition, path.name, status), 1):
                item = QtWidgets.QTableWidgetItem(text)
                if column == 2:
                    item.setToolTip(str(path))
                else:
                    item.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
                self.table.setItem(row, column, item)
        self.class_filter.currentIndexChanged.connect(self.filter_rows)
        self.table.itemSelectionChanged.connect(self.update_preview_button)
        self.table.cellDoubleClicked.connect(self.show_preview)
        layout.addWidget(self.table)
        self.update_preview_button()
        if not self.records:
            note = QtWidgets.QLabel("기록을 저장하거나 CSV를 열면 이 목록에 추가됩니다.")
            note.setObjectName("muted")
            layout.addWidget(note)

        buttons = QtWidgets.QDialogButtonBox()
        self.analyze_button = buttons.addButton("선택 분석", QtWidgets.QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.addButton("닫기", QtWidgets.QDialogButtonBox.ButtonRole.RejectRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.table.itemChanged.connect(self.update_selected_count)
        self.update_selected_count()

    def filter_rows(self):
        condition = self.class_filter.currentData()
        self.table.clearSelection()
        for row, (_, label) in enumerate(self.records):
            self.table.setRowHidden(row, bool(condition and label != condition))

    def set_all(self, included):
        state = QtCore.Qt.CheckState.Checked if included else QtCore.Qt.CheckState.Unchecked
        with QtCore.QSignalBlocker(self.table):
            for row in range(self.table.rowCount()):
                item = self.table.item(row, 0)
                if item.flags() & QtCore.Qt.ItemFlag.ItemIsEnabled:
                    item.setCheckState(state)
        self.update_selected_count()

    def update_selected_count(self):
        count = len(self.chosen())
        self.analyze_button.setText(f"선택 분석 ({count})")
        self.analyze_button.setEnabled(count > 0)

    def chosen(self):
        return [
            record for row, record in enumerate(self.records)
            if self.table.item(row, 0).checkState() == QtCore.Qt.CheckState.Checked
        ]

    def selected_record(self):
        selected = self.table.selectedIndexes()
        if not selected:
            return None
        path, _ = self.records[selected[0].row()]
        return path if path.is_file() else None

    def update_preview_button(self):
        self.preview_button.setEnabled(self.selected_record() is not None)

    def show_preview(self):
        path = self.selected_record()
        if path is not None:
            self.preview_requested.emit(path)


class ClassDetails(QtWidgets.QDialog):
    def __init__(self, blocks, summary, comparison, parent):
        super().__init__(parent)
        self.blocks = blocks
        self.summary = summary
        self.predictions = comparison.predictions if comparison else {}
        self.setWindowTitle("클래스별 특징과 녹음 블록")
        self.resize(880, 625)
        layout = QtWidgets.QVBoxLayout(self)
        tabs = QtWidgets.QTabWidget()
        layout.addWidget(tabs)

        feature_page = QtWidgets.QWidget()
        feature_layout = QtWidgets.QVBoxLayout(feature_page)
        self.pair = QtWidgets.QComboBox()
        self.pair.addItem("전체 클래스 · 최대−최소", None)
        available = [condition for condition in CONDITIONS if summary[condition][3] is not None]
        for low, high in combinations(available, 2):
            self.pair.addItem(f"{high} − {low}", (low, high))
        self.pair.currentIndexChanged.connect(self.show_features)
        feature_layout.addWidget(self.pair, alignment=QtCore.Qt.AlignmentFlag.AlignLeft)
        self.feature_note = QtWidgets.QLabel()
        self.feature_note.setObjectName("muted")
        self.feature_note.setWordWrap(True)
        feature_layout.addWidget(self.feature_note)
        self.features = result_table(("특징", *CONDITIONS, "차이 (dB)"))
        self.features.horizontalHeader().setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        feature_layout.addWidget(self.features)
        tabs.addTab(feature_page, "특징 차이")

        block_page = QtWidgets.QWidget()
        block_layout = QtWidgets.QVBoxLayout(block_page)
        self.block_filter = QtWidgets.QComboBox()
        self.block_filter.addItem("전체 클래스", "")
        for code, label in CONDITIONS.items():
            self.block_filter.addItem(label, code)
        self.block_filter.currentIndexChanged.connect(self.show_blocks)
        block_layout.addWidget(self.block_filter, alignment=QtCore.Qt.AlignmentFlag.AlignLeft)
        self.block_table = result_table(
            ("녹음 파일", "클래스", "사용 구간", f"{CHANNEL_LABELS[0]}\nθ (dB)", "후방 α (dB)", "보류 예측")
        )
        self.block_table.horizontalHeader().setMinimumHeight(40)
        self.block_table.horizontalHeader().setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeMode.Interactive)
        self.block_table.setColumnWidth(0, 280)
        block_layout.addWidget(self.block_table)
        tabs.addTab(block_page, "녹음 블록")

        buttons = QtWidgets.QDialogButtonBox()
        buttons.addButton("닫기", QtWidgets.QDialogButtonBox.ButtonRole.RejectRole)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.show_features()
        self.show_blocks()

    def show_features(self):
        pair = self.pair.currentData()
        rows = ranked_features(self.summary, pair)
        self.features.setRowCount(len(rows))
        if not rows:
            self.feature_note.setText("사용 가능한 녹음이 있는 클래스 두 개부터 특징을 비교합니다.")
            return
        basis = f"{pair[1]} − {pair[0]}" if pair else "클래스 간 최대−최소"
        self.feature_note.setText(f"{basis} · 각 값은 블록별 중앙값을 클래스 안에서 다시 요약한 파워(dB)입니다.")
        for row, (index, difference) in enumerate(rows):
            values = [self.summary[condition][3] for condition in CONDITIONS]
            texts = (
                FEATURE_LABELS[index], *("—" if value is None else f"{value[index]:.1f}" for value in values),
                f"{difference:+.1f}" if pair else f"{difference:.1f}",
            )
            for column, text in enumerate(texts):
                item = QtWidgets.QTableWidgetItem(text)
                if column:
                    item.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
                if column == self.features.columnCount() - 1:
                    item.setForeground(QtGui.QColor("#79dec9"))
                self.features.setItem(row, column, item)

    def show_blocks(self):
        selected = self.block_filter.currentData()
        blocks = [block for block in self.blocks if not selected or block.condition == selected]
        self.block_table.setRowCount(len(blocks))
        for row, block in enumerate(blocks):
            features = block.median
            theta, alpha = ("—", "—") if features is None else (f"{features[0]:.1f}", f"{features[1]:.1f}")
            values = (block.path.name, block.condition, f"{len(block.accepted)}/{len(block.windows)}",
                      theta, alpha, self.predictions.get(block.path, "—"))
            for column, value in enumerate(values):
                item = QtWidgets.QTableWidgetItem(value)
                if column:
                    item.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
                else:
                    item.setToolTip(str(block.path))
                self.block_table.setItem(row, column, item)


class WorkloadPanel(QtWidgets.QFrame):
    idle = QtCore.Signal()
    preview_requested = QtCore.Signal(object)

    def __init__(self, catalog_path=RECORDING_CATALOG):
        super().__init__()
        self.setObjectName("card")
        self.catalog = RecordingCatalog(catalog_path)
        self.catalog_error = ""
        self.known_recordings = {}
        self.blocks = []
        self.summary = {}
        self.comparison = None
        self.recordings = {}
        self.cache = {}
        self.analysis_queued = False
        self.worker = None
        self.dialog = None
        self.live_window = None

        body = QtWidgets.QVBoxLayout(self)
        body.setContentsMargins(14, 12, 14, 13)
        body.setSpacing(9)
        title = QtWidgets.QLabel("클래스별 EEG 비교")
        title.setObjectName("section")
        body.addWidget(title)
        self.quality_line = QtWidgets.QLabel()
        body.addWidget(self.quality_line)
        self.metrics = QtWidgets.QLabel()
        self.metrics.setWordWrap(True)
        body.addWidget(self.metrics)

        reference = QtWidgets.QHBoxLayout()
        reference_label = QtWidgets.QLabel("실시간 기준 클래스")
        reference_label.setObjectName("muted")
        reference.addWidget(reference_label)
        self.baseline = QtWidgets.QComboBox()
        self.baseline.addItem("선택 안 함", "")
        for code, label in CONDITIONS.items():
            self.baseline.addItem(label, code)
        self.baseline.currentIndexChanged.connect(self.show_live)
        reference.addWidget(self.baseline)
        reference.addStretch()
        body.addLayout(reference)

        controls = QtWidgets.QHBoxLayout()
        controls.setSpacing(6)
        self.load_button = QtWidgets.QPushButton("CSV 열기")
        self.load_button.clicked.connect(self.choose_recordings)
        controls.addWidget(self.load_button)
        self.library_button = QtWidgets.QPushButton("기록 목록")
        self.library_button.clicked.connect(self.choose_library)
        controls.addWidget(self.library_button)
        self.detail_button = QtWidgets.QPushButton("특징 비교")
        self.detail_button.setEnabled(False)
        self.detail_button.clicked.connect(self.show_details)
        controls.addWidget(self.detail_button)
        self.export_button = QtWidgets.QPushButton("특징 저장")
        self.export_button.setEnabled(False)
        self.export_button.clicked.connect(self.choose_export)
        controls.addWidget(self.export_button)
        self.clear_button = QtWidgets.QPushButton("초기화")
        self.clear_button.setToolTip("현재 클래스 비교 목록을 비웁니다.")
        self.clear_button.setEnabled(False)
        self.clear_button.clicked.connect(self.clear_comparison)
        reference.addWidget(self.clear_button)
        controls.addStretch()
        body.addLayout(controls)

        self.table = QtWidgets.QTableWidget(len(CONDITIONS), 5)
        self.table.setHorizontalHeaderLabels(
            ("클래스", "유효 블록", "사용 구간", f"{CHANNEL_LABELS[0]}\nθ (dB)", "후방 α (dB)")
        )
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setMinimumHeight(40)
        self.table.verticalHeader().setDefaultSectionSize(30)
        self.table.setFixedHeight(172)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.NoSelection)
        body.addWidget(self.table)
        self.comparison_line = QtWidgets.QLabel()
        self.comparison_line.setWordWrap(True)
        body.addWidget(self.comparison_line)
        self.delta_line = QtWidgets.QLabel()
        self.delta_line.setObjectName("muted")
        self.delta_line.setWordWrap(True)
        self.delta_line.hide()
        body.addWidget(self.delta_line)
        self.notice = QtWidgets.QLabel()
        self.notice.setObjectName("muted")
        self.notice.setWordWrap(True)
        body.addWidget(self.notice)
        body.addStretch()
        self.reset_live()
        self.show_comparison()
        QtCore.QTimer.singleShot(0, self.restore_recordings)

    def catalog_entries(self):
        try:
            return self.catalog.entries()
        except (OSError, sqlite3.Error) as error:
            self.catalog_error = f"누적 기록 목록을 열지 못했습니다 · {error}"
            self.notice.setText(self.catalog_error)
            return []

    def save_catalog(self, recordings, replace_selection=False):
        try:
            self.catalog.save(recordings, replace_selection)
        except (OSError, sqlite3.Error) as error:
            self.catalog_error = f"누적 기록 목록 저장 실패 · {error}"
            self.notice.setText(self.catalog_error)
        else:
            self.catalog_error = ""

    def restore_recordings(self):
        entries = self.catalog_entries()
        self.known_recordings.update((path, condition) for path, condition, _ in entries)
        self.recordings = {path: condition for path, condition, included in entries if included}
        if self.recordings:
            self.request_analysis()

    def reset_live(self):
        self.samples = None
        self.times = np.empty(0)
        self.last_update = -np.inf
        self.live_window = None
        self.show_live()

    def observe(self, samples, times, rate):
        if not np.isclose(rate, RATE):
            self.reset_live()
            self.quality_line.setText("부하 분석은 Unicorn 250 Hz 입력에서 동작합니다.")
            return
        if not np.isfinite(times[-1]):
            return
        if self.samples is None or times[-1] < self.last_update - 0.1:
            self.samples = samples
            self.times = times
            self.last_update = -np.inf
        else:
            self.samples = np.concatenate((self.samples, samples))
            self.times = np.concatenate((self.times, times))
        count = round(4.3 * RATE)
        self.samples, self.times = self.samples[-count:], self.times[-count:]

        now = times[-1]
        if now - self.last_update < 1:
            return
        self.last_update = now
        selected = (self.times > now - WINDOW_SECONDS) & (self.times <= now)
        self.live_window = analyze_window(self.samples[selected], self.times[selected])
        self.show_live()

    def show_live(self):
        window = self.live_window
        good = window is not None and window.features is not None
        color = "#63dfc7" if good else "#ffc38b"
        self.quality_line.setStyleSheet(f"color: {color};")
        if window is None:
            self.quality_line.setText("최근 4초 · EEG 수신 대기")
        else:
            repair = f" · 짧은 누락 {window.interpolated}개 보간" if window.interpolated else ""
            self.quality_line.setText(f"최근 4초 · {QUALITY[window.quality]}{repair}")
        theta_label = f"{CHANNEL_LABELS[0]} 세타"
        if not good:
            self.metrics.setText(f"{theta_label}  —\n후방 알파  —")
            return
        reference = self.baseline.currentData()
        baseline = self.summary.get(reference, (0, 0, 0, None))[3]
        result = []
        for index, name in enumerate((theta_label, "후방 알파")):
            value = window.features[index]
            change = f"   ·   {reference} 대비 {value - baseline[index]:+.1f} dB" if baseline is not None else ""
            result.append(f"{name}  {value:.1f} dB{change}")
        self.metrics.setText("\n".join(result))

    def choose_recordings(self):
        if self.dialog is not None or self.worker is not None:
            return
        dialog = QtWidgets.QFileDialog(self, "같은 참가자의 기록 CSV 선택", "", "CSV (*.csv)")
        dialog.setOption(QtWidgets.QFileDialog.Option.DontUseNativeDialog)
        dialog.setFileMode(QtWidgets.QFileDialog.FileMode.ExistingFiles)
        self.dialog = dialog
        dialog.finished.connect(self.on_recordings_chosen)
        dialog.open()

    def on_recordings_chosen(self, result):
        dialog = self.dialog
        self.dialog = None
        files = dialog.selectedFiles() if result == QtWidgets.QDialog.DialogCode.Accepted else []
        dialog.deleteLater()
        if not files:
            return

        paths = list(dict.fromkeys(Path(file).resolve() for file in files))
        labels = QtWidgets.QDialog(self)
        labels.setWindowTitle("녹음 블록의 클래스 확인")
        labels.resize(630, 350)
        layout = QtWidgets.QVBoxLayout(labels)
        table = QtWidgets.QTableWidget(len(paths), 3)
        table.setHorizontalHeaderLabels(("파일", "기존 라벨", "클래스"))
        table.horizontalHeader().setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeMode.Stretch)
        table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        choices = []
        for index, path in enumerate(paths):
            table.setItem(index, 0, QtWidgets.QTableWidgetItem(path.name))
            combo = QtWidgets.QComboBox()
            combo.addItem("제외", "")
            for code, name in CONDITIONS.items():
                combo.addItem(name, code)
            try:
                name = infer_condition(path)
            except (OSError, UnicodeError, csv.Error):
                name = ""
            table.setItem(index, 1, QtWidgets.QTableWidgetItem(name or "—"))
            combo.setCurrentIndex(max(0, combo.findData(name)))
            table.setCellWidget(index, 2, combo)
            choices.append(combo)
        layout.addWidget(table)
        buttons = QtWidgets.QDialogButtonBox()
        buttons.addButton("비교", QtWidgets.QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.addButton("취소", QtWidgets.QDialogButtonBox.ButtonRole.RejectRole)
        buttons.accepted.connect(labels.accept)
        buttons.rejected.connect(labels.reject)
        layout.addWidget(buttons)
        self.dialog = labels
        labels.finished.connect(lambda code: self.on_labels_confirmed(code, paths, choices))
        labels.open()

    def on_labels_confirmed(self, result, paths, choices):
        dialog = self.dialog
        self.dialog = None
        recordings = [(path, choice.currentData()) for path, choice in zip(paths, choices) if choice.currentData()]
        dialog.deleteLater()
        if result == QtWidgets.QDialog.DialogCode.Accepted and recordings:
            self.start_comparison(recordings)
        elif result == QtWidgets.QDialog.DialogCode.Accepted:
            self.notice.setText("비교할 녹음에 Class1–Class4를 지정하세요.")

    def choose_library(self):
        if self.dialog is not None or self.worker is not None:
            return
        self.known_recordings.update((path, condition) for path, condition, _ in self.catalog_entries())
        self.known_recordings.update(self.recordings)
        dialog = RecordingList(
            self.known_recordings, self.recordings, {block.path: block for block in self.blocks}, self
        )
        self.dialog = dialog
        dialog.preview_requested.connect(self.preview_requested.emit)
        dialog.finished.connect(self.on_library_chosen)
        dialog.open()

    def on_library_chosen(self, result):
        dialog = self.dialog
        self.dialog = None
        if result == QtWidgets.QDialog.DialogCode.Accepted:
            self.start_comparison(dialog.chosen())
        dialog.deleteLater()

    def start_comparison(self, recordings):
        if not recordings:
            self.clear_comparison()
            return
        self.recordings = {Path(path).resolve(): condition for path, condition in recordings}
        self.known_recordings.update(self.recordings)
        self.save_catalog(self.recordings, replace_selection=True)
        self.request_analysis()

    def add_recording(self, path, condition, analyze=True):
        path = Path(path).resolve()
        self.recordings[path] = condition
        self.known_recordings[path] = condition
        self.save_catalog({path: condition})
        if analyze:
            self.request_analysis()

    def request_analysis(self):
        if self.worker is not None:
            self.analysis_queued = True
            return
        self.notice.setText("CSV 분석 중")
        for button in (self.load_button, self.library_button, self.detail_button, self.export_button, self.clear_button):
            button.setEnabled(False)
        self.worker = AnalysisWorker(list(self.recordings.items()), self.cache, self)
        self.worker.result.connect(self.on_comparison)
        self.worker.finished.connect(self.on_analysis_finished)
        self.worker.start()

    def on_comparison(self, blocks, summary, comparison, errors, cache):
        self.blocks = blocks
        self.summary = summary
        self.comparison = comparison
        self.cache = cache
        self.show_comparison()
        self.show_live()
        if errors:
            self.notice.setText(f"제외·오류 {len(errors)}개 · {errors[0]}")
            self.notice.setToolTip("\n".join(errors))
        else:
            self.notice.setText("블록 전환 후 4초 제외 · 1–40 Hz 고정 필터 · 4초 Welch")
            self.notice.setToolTip(
                "급격한 공통 이동, 큰 진폭, 평탄 신호, 머리 움직임과 전송 누락을 검사합니다. "
                "짧은 구멍은 최대 연속 3샘플, 구간 전체 2% 이내에서 보간합니다."
            )
        if self.catalog_error:
            self.notice.setText(f"{self.notice.text()}\n{self.catalog_error}")

    def on_analysis_finished(self):
        worker = self.worker
        self.worker = None
        worker.deleteLater()
        if self.analysis_queued:
            self.analysis_queued = False
            self.request_analysis()
            return
        self.load_button.setEnabled(True)
        self.library_button.setEnabled(True)
        self.detail_button.setEnabled(bool(self.blocks))
        self.export_button.setEnabled(bool(self.blocks))
        self.clear_button.setEnabled(bool(self.recordings))
        self.idle.emit()

    def clear_comparison(self):
        self.recordings.clear()
        self.cache.clear()
        self.blocks = []
        self.summary = {}
        self.comparison = None
        self.detail_button.setEnabled(False)
        self.export_button.setEnabled(False)
        self.clear_button.setEnabled(False)
        self.notice.clear()
        self.save_catalog({}, replace_selection=True)
        self.show_comparison()
        self.show_live()

    def show_details(self):
        if self.dialog is not None:
            return
        dialog = ClassDetails(self.blocks, self.summary, self.comparison, self)
        self.dialog = dialog
        dialog.finished.connect(self.on_details_closed)
        dialog.open()

    def on_details_closed(self):
        dialog = self.dialog
        self.dialog = None
        dialog.deleteLater()

    def show_comparison(self):
        for row, (code, label) in enumerate(CONDITIONS.items()):
            blocks, usable, total, powers = self.summary.get(code, (0, 0, 0, None))
            values = (label, str(blocks), f"{usable}/{total}", "—", "—")
            if powers is not None:
                values = (*values[:3], f"{powers[0]:.1f}", f"{powers[1]:.1f}")
            for column, text in enumerate(values):
                cell = QtWidgets.QTableWidgetItem(text)
                cell.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
                self.table.setItem(row, column, cell)
        ranking = ranked_features(self.summary)
        if ranking:
            top = "  ·  ".join(
                f"{FEATURE_LABELS[index].split(' · ')[0]} {difference:.1f} dB"
                for index, difference in ranking[:2]
            )
            self.delta_line.setText(f"관측 차이가 큰 특징 · {top}")
            self.delta_line.show()
        else:
            self.delta_line.hide()
        if self.comparison is None:
            self.comparison_line.setText("분류 검증 · 두 클래스 이상에 유효 블록이 각 2개 이상 필요합니다.")
            return
        result = self.comparison
        score = 100 * result.balanced_accuracy
        self.comparison_line.setText(
            f"{' · '.join(result.classes)} · 균형 정확도 {score:.1f}%\n"
            f"녹음 블록 {len(result.predictions)}개를 하나씩 통째로 보류해 평가"
        )

    def choose_export(self):
        if self.dialog is not None:
            return
        dialog = QtWidgets.QFileDialog(self, "구간별 EEG 특징 저장", "", "CSV (*.csv)")
        dialog.setOption(QtWidgets.QFileDialog.Option.DontUseNativeDialog)
        dialog.setAcceptMode(QtWidgets.QFileDialog.AcceptMode.AcceptSave)
        dialog.setDefaultSuffix("csv")
        dialog.selectFile("unicorn_workload_features.csv")
        self.dialog = dialog
        dialog.finished.connect(self.on_export_chosen)
        dialog.open()

    def on_export_chosen(self, result):
        dialog = self.dialog
        self.dialog = None
        files = dialog.selectedFiles() if result == QtWidgets.QDialog.DialogCode.Accepted else []
        dialog.deleteLater()
        if not files:
            return
        destination = Path(files[0])
        if destination.resolve() in self.known_recordings:
            self.notice.setText("특징 CSV에 사용할 별도의 파일 이름을 선택하세요.")
            return
        buffer = StringIO(newline="")
        writer = csv.writer(buffer)
        writer.writerow(("recording", "condition", "window_start_s", "quality", "interpolated_samples",
                         "held_out_prediction", *FEATURE_NAMES))
        predictions = self.comparison.predictions if self.comparison else {}
        for block in self.blocks:
            for window in block.windows:
                powers = window.features if window.features is not None else [""] * len(FEATURE_NAMES)
                writer.writerow((block.path.name, block.condition, window.start, window.quality,
                                 window.interpolated, predictions.get(block.path, ""), *powers))
        payload = buffer.getvalue().encode("utf-8-sig")
        output = QtCore.QSaveFile(str(destination))
        if (not output.open(QtCore.QIODevice.OpenModeFlag.WriteOnly) or
                output.write(payload) != len(payload) or not output.commit()):
            if output.isOpen():
                output.cancelWriting()
            self.notice.setText(f"특징 CSV 저장 실패 · {output.errorString()}")
        else:
            self.notice.setText(f"특징 CSV 저장 완료 · {destination.name}")
