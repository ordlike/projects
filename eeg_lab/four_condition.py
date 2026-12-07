"""Protocol and scoring rules for the four-condition experiment."""

import hashlib
import json
import math
import random
from dataclasses import asdict, dataclass
from functools import lru_cache
from itertools import combinations, permutations, product
from statistics import median

PRESET = 'Four-condition (A/B/C/D)'
OPTION_NUMBER, ANSWER_VALUE = 'option_number', 'answer_value'
LABELS = {'A': 'Rest', 'B': '2-back', 'C': 'Determinant', 'D': 'Listen and select'}
STANDALONE_MODES = {f'{cond} · {label}': cond for cond, label in LABELS.items()}
ORDERS = ('ABDC', 'BCAD', 'CDBA', 'DACB')
COMPARISONS = ('C–D', 'A–B', 'A–C')
CUE_SECONDS = 4
CONDITION_SECONDS = 60
BREAK_SECONDS = 15
TRAIN_BLOCKS = range(1, 5)
TEST_BLOCKS = range(5, 9)
INSTRUCTIONS = {
    'A': '가운데 십자를 편하게 보세요.',
    'B': '두 칸 전 숫자와 같으면 1, 다르면 0을 누르세요.',
    'C': '가운데 점을 보면서 암산하세요. 손가락으로 세거나 소리 내지 마세요.\n선지가 나오면 정답 번호를 누르세요.',
    'D': '가운데 점을 보면서 기다리세요.\n정답이 들리면 그 답에 해당하는 번호를 누르세요.',
}
EVENT_FIELDS = ('split', 'cond', 'attempt', 'segment', 'problem_id', 'item_set',
                'a', 'b', 'c', 'd', 'det', 'opt1', 'opt2', 'correct_key', 'status',
                'audio_file', 'audio_cmd_s', 'audio_start_s', 'audio_dur_s', 'early_audio')
MANIFEST_FIELDS = ('L', 'comparison', 'block', 'split', 'cond', 'segment', 'trial',
                   'onset_s', 'planned_main_s', 'start_sample', 'end_sample', 'valid', 'reason')
SEGMENT_FIELDS = ('block', 'condition', 'start_s', 'end_s', 'split', 'cond', 'segment',
                  'start_sample', 'end_sample', 'cue_sample', 'complete')
BEHAVIOR_FIELDS = ('cond', 'split', 'planned', 'normal', 'correct', 'wrong', 'no_response',
                   'tech_error', 'accuracy', 'meets_85_percent', 'hit_rate', 'false_alarm_rate',
                   'median_correct_rt_ms', 'locked_keys', 'early_audio', 'key1_on_1', 'key2_on_1',
                   'key1_on_2', 'key2_on_2', 'd_prime', 'position_bias')


@dataclass(frozen=True)
class Matrix:
    cells: tuple[int, int, int, int]
    det: int
    options: tuple[int, int]
    correct_key: int
    item_set: str

    @property
    def id(self):
        return '-'.join(map(str, self.cells))


@dataclass(frozen=True)
class Protocol:
    window: float
    trial_seconds: int
    orders: tuple[str, ...]
    digits: dict
    matrices: dict
    viewing_distance: float
    difficulty: str
    c_set: str
    d_set: str

    @property
    def trials(self):
        return CONDITION_SECONDS // self.trial_seconds

    def window_offsets(self, comparison):
        return window_offsets(comparison, self.trial_seconds)

    def fingerprint(self):
        items = [(block, cond, [asdict(item) for item in rows])
                 for (block, cond), rows in sorted(self.matrices.items())]
        payload = json.dumps((self.window, self.trial_seconds, self.orders, self.digits, items), sort_keys=True)
        return hashlib.sha256(payload.encode('utf-8')).hexdigest()

    def manifest(self):
        offset = 0
        segment = 0
        for block, order in enumerate(self.orders, 1):
            if block > 1:
                offset += BREAK_SECONDS
            for cond in order:
                segment += 1
                offset += CUE_SECONDS
                for comparison in COMPARISONS:
                    if cond not in comparison:
                        continue
                    for trial, onset in enumerate(self.window_offsets(comparison), 1):
                        yield {'L': self.window, 'comparison': comparison, 'block': block,
                               'split': split_for(block), 'cond': cond, 'segment': segment, 'trial': trial,
                               'onset_s': onset, 'planned_main_s': offset + onset}
                offset += CONDITION_SECONDS


@dataclass(frozen=True)
class ConditionRun:
    cond: str
    window: float
    duration: int
    trial_seconds: int
    viewing_distance: float
    digits: tuple = ()
    matrices: tuple[Matrix, ...] = ()
    difficulty: str = ''

    def manifest(self):
        if self.matrices:
            offsets = range(0, self.duration, self.trial_seconds)
        else:
            window_ms = round(self.window * 1000)
            first = 4000 if self.digits else 0
            offsets = (start / 1000 for start in range(first, self.duration * 1000 - window_ms + 1, window_ms))
        for trial, onset in enumerate(offsets, 1):
            yield {'L': self.window, 'comparison': '', 'block': 1, 'split': 'recording',
                   'cond': self.cond, 'segment': 1, 'trial': trial, 'onset_s': onset,
                   'planned_main_s': CUE_SECONDS + onset}


def make_condition_run(seed, cond, window, duration, trial_seconds, matrix_trials, difficulty, viewing_distance):
    if not math.isfinite(window) or window < 2:
        raise ValueError('Use an EEG window of at least 2 s.')
    if not math.isfinite(viewing_distance) or not 20 <= viewing_distance <= 200:
        raise ValueError('Use a viewing distance between 20 and 200 cm.')
    rng = random.Random(seed)
    if cond in 'CD':
        check_timing(window, trial_seconds)
        if matrix_trials < 1:
            raise ValueError('Choose at least one matrix trial.')
        sets = matrix_sets(rng, difficulty_items(difficulty), matrix_trials, set())
        matrices = tuple(sets[cond == 'D'])
        return ConditionRun(cond, window, trial_seconds * matrix_trials, trial_seconds, viewing_distance,
                            matrices=matrices, difficulty=difficulty)
    if cond == 'B':
        if duration < 8 or duration % 2 or duration < window + 4:
            raise ValueError('2-back needs an even number of seconds, at least 8 s and one EEG window after the first 4 s.')
        count = duration // 2
        targets = max(1, round((count - 2) * 8 / 28))
        return ConditionRun(cond, window, duration, 2, viewing_distance, digits=n_back(rng, count, targets))
    if cond != 'A' or duration < window:
        raise ValueError('The rest recording needs at least one full EEG window.')
    return ConditionRun(cond, window, duration, 0, viewing_distance)


def split_for(block):
    return 'practice' if not block else 'train' if block in TRAIN_BLOCKS else 'test'


def window_offsets(comparison, trial_seconds):
    start = 4 if comparison == 'A–B' else 0
    return tuple(start + offset for offset in range(0, CONDITION_SECONDS, trial_seconds))


def check_timing(window, trial_seconds):
    if trial_seconds not in (15, 20, 30):
        raise ValueError('Choose a 15, 20 or 30 s matrix trial.')
    if not math.isfinite(window) or window < 2 or trial_seconds - window - 2 < 4:
        raise ValueError('Use an EEG window of at least 2 s and leave at least 4 s for the response.')
    if window_offsets('A–B', trial_seconds)[-1] + window > CONDITION_SECONDS:
        raise ValueError('The last A–B window must end within the 60 s condition.')


def n_back(rng, count, target_count):
    targets = set(rng.sample(range(2, count), target_count))
    digits = []
    for i in range(count):
        previous = digits[i - 2][0] if i >= 2 else None
        digit = previous if i in targets else rng.choice([n for n in range(1, 10) if n != previous])
        digits.append((digit, i in targets if i >= 2 else None))
    return tuple(digits)


@lru_cache(maxsize=1)
def matched_items():
    """Match X and Y by determinant magnitude and both component products."""
    products = {}
    for a, b in combinations((n for n in range(11, 100) if n % 10), 2):
        products.setdefault(a * b, []).append((a, b))
    items = []
    for a, b in combinations(range(2, 10), 2):
        for large_product, pairs in products.items():
            det = large_product - a * b
            if 100 <= det <= 999 and len(pairs) >= 2:
                items.append((det, large_product, (a, b), tuple(pairs)))
    return tuple(items)


def difficulty_items(difficulty):
    if difficulty == 'Easier':
        return [item for item in matched_items() if item[1] <= 500]
    if difficulty == 'Harder':
        return [item for item in matched_items() if item[1] >= 700]
    if difficulty == 'Standard':
        return matched_items()
    raise ValueError('Choose a supported matrix difficulty.')


def matrix_sets(rng, items, count, used_magnitudes):
    # A full set of eight balances sign, answer position, and distractor direction.
    strata = tuple(product((-1, 1), (1, 2), (-1, 1)))
    balanced_four = [row for row in strata if row[0] * row[2] == (1 if row[1] == 1 else -1)]
    groups = list(strata) * (count // 8)
    remainder = count % 8
    if remainder in (4, 5):
        groups.extend(balanced_four)
    elif remainder in (2, 3, 6, 7):
        first = rng.choice(strata)
        pair = (first, (-first[0], 3 - first[1], -first[2]))
        groups.extend(pair if remainder < 4 else (row for row in strata if row not in pair))
    if remainder % 2:
        groups.append(rng.choice([row for row in strata if row not in groups[-(remainder - 1):]]
                                 if remainder > 1 else strata))
    rng.shuffle(groups)
    sets = [], []
    for sign, key, direction in groups:
        pool = [item for item in items if item[0] not in used_magnitudes and
                100 <= item[0] + sign * direction * 10 <= 999]
        if not pool:
            raise ValueError('The requested number of unique matrix problems is unavailable at this difficulty.')
        rng.shuffle(pool)
        magnitude, _, small, large_pairs = pool[0]
        layouts = []
        for two_digit in large_pairs:
            for (a, d), (b, c) in product(permutations(small), permutations(two_digit)):
                cells = (a, b, c, d) if sign < 0 else (b, a, d, c)
                layouts.append((two_digit, cells))
        first = rng.choice(layouts)
        second = rng.choice([row for row in layouts if row[0] != first[0]])
        det = sign * magnitude
        used_magnitudes.add(magnitude)
        wrong = det + 10 * direction
        options = (det, wrong) if key == 1 else (wrong, det)
        for rows, (_, cells), name in zip(sets, (first, second), ('X', 'Y')):
            rows.append(Matrix(cells, det, options, key, name))
    return tuple(sets)


def paired_matrices(rng, trials_per_block, difficulty):
    items = difficulty_items(difficulty)
    used_magnitudes = set()
    banks = []
    for _ in range(2):
        x, y = matrix_sets(rng, items, 4 * trials_per_block, used_magnitudes)
        # The matched answers occur in different blocks to prevent immediate answer recall.
        shift = rng.randrange(1, 4) * trials_per_block
        y = y[shift:] + y[:shift]
        for block in range(4):
            start = block * trials_per_block
            end = start + trials_per_block
            y[start:end] = rng.sample(y[start:end], trials_per_block)
        banks.append((x, y))
    for _ in range(2):
        # Practice uses fresh items and isn't part of the matched analysis.
        x = matrix_sets(rng, items, 2, used_magnitudes)[0]
        y = matrix_sets(rng, items, 2, used_magnitudes)[1]
        banks.append((x, y))
    return banks


def make_protocol(seed, window, trial_seconds, difficulty, participant_number, viewing_distance):
    check_timing(window, trial_seconds)
    if participant_number < 1:
        raise ValueError('Use a positive participant number for X/Y assignment.')
    if not math.isfinite(viewing_distance) or not 20 <= viewing_distance <= 200:
        raise ValueError('Use a viewing distance between 20 and 200 cm.')
    rng = random.Random(seed)
    orders = tuple(rng.sample(ORDERS, 4) + rng.sample(ORDERS, 4))
    x, y = (0, 1) if participant_number % 2 else (1, 0)
    n = CONDITION_SECONDS // trial_seconds
    banks = paired_matrices(rng, n, difficulty)
    matrices = {}
    for block in (*TRAIN_BLOCKS, *TEST_BLOCKS):
        bank = banks[int(block in TEST_BLOCKS)]
        start = ((block - 1) % 4) * n
        matrices[block, 'C'] = tuple(bank[x][start:start + n])
        matrices[block, 'D'] = tuple(bank[y][start:start + n])
    for attempt in (1, 2):
        bank = banks[1 + attempt]
        matrices[-attempt, 'C'] = tuple(bank[x])
        matrices[-attempt, 'D'] = tuple(bank[y])
    digits = {block: n_back(rng, 30, 8) for block in (*TRAIN_BLOCKS, *TEST_BLOCKS)}
    digits.update({-attempt: n_back(rng, 20, 5) for attempt in (1, 2)})
    return Protocol(window, trial_seconds, orders, digits, matrices, viewing_distance, difficulty,
                    ('X', 'Y')[x], ('X', 'Y')[y])


def practice_passed(events, attempt):
    rows = [row for row in events if row.get('attempt') == attempt]
    technical = {(row['cond'], row['trial']) for row in rows if row.get('status') == 'tech_error'}
    correct = {(row['cond'], row['correct_key']) for row in rows if row.get('status') == 'correct' and
               (row['cond'], row['trial']) not in technical}
    return ('B', 0) in correct and ('B', 1) in correct and all(
        any((cond, key) in correct for key in (1, 2)) for cond in 'CD')


def summarize_behavior(events, protocol):
    from scipy.special import ndtri

    if isinstance(protocol, ConditionRun):
        groups = [('recording', protocol.cond)] if protocol.cond != 'A' else []
    else:
        groups = product(('practice', 'train', 'test'), 'BCD')
    for split, cond in groups:
        rows = [r for r in events if r.get('cond') == cond and r.get('split') == split]
        outcomes = [r for r in rows if r.get('status') in ('correct', 'wrong', 'no_response', 'tech_error')]
        # A playback failure supersedes a response that was logged before the failure.
        by_trial = {}
        for row in outcomes:
            trial_id = row['block'], row.get('attempt'), row['trial']
            if trial_id not in by_trial or row['status'] == 'tech_error':
                by_trial[trial_id] = row
        outcomes = tuple(by_trial.values())
        counts = {status: sum(row['status'] == status for row in outcomes)
                  for status in ('correct', 'wrong', 'no_response', 'tech_error')}
        normal = len(outcomes) - counts['tech_error']
        accuracy = counts['correct'] / normal if normal else None
        planned = (18 if cond == 'B' else 2) * max((r.get('attempt', 0) for r in rows), default=0)
        if split == 'recording':
            planned = len(protocol.digits) - 2 if cond == 'B' else len(protocol.matrices)
        elif split != 'practice':
            planned = 4 * (28 if cond == 'B' else protocol.trials)
        times = [r['rt_ms'] for r in outcomes if r['status'] == 'correct']
        result = dict(cond=cond, split=split, planned=planned, normal=normal, **counts, accuracy=accuracy,
                      meets_85_percent=(100 * counts['correct'] >= 85 * normal
                                        if split == 'test' and normal and len(outcomes) == planned else None),
                      median_correct_rt_ms=median(times) if times else None,
                      locked_keys=sum(r.get('status') == 'locked_key' for r in rows),
                      early_audio=sum(bool(r.get('early_audio')) for r in outcomes))
        if cond == 'B':
            for target, name in ((1, 'hit_rate'), (0, 'false_alarm_rate')):
                valid = [r for r in outcomes if r['status'] != 'tech_error' and r['correct_key'] == target]
                result[name] = sum(r.get('key') == 1 for r in valid) / len(valid) if valid else None
        else:
            h, m, f, c = (sum(r.get('correct_key') == answer and r.get('key') == key and
                              r['status'] in ('correct', 'wrong') for r in outcomes)
                          for answer, key in product((1, 2), repeat=2))
            result.update(key1_on_1=h, key2_on_1=m, key1_on_2=f, key2_on_2=c)
            if (h + m) and (f + c):
                zh, zf = ndtri((h + .5) / (h + m + 1)), ndtri((f + .5) / (f + c + 1))
                result.update(d_prime=(zh - zf) / math.sqrt(2), position_bias=-(zh + zf) / 2)
        yield result
