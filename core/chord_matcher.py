"""Шаблоны аккордов и распознавание прогрессии (задачи 2–3).

Аккорд здесь — это набор из 12 классов высоты тона. Мажорное трезвучие
строится из интервалов ``0, 4, 7`` полутонов, минорное — ``0, 3, 7``.
Шаблон аккорда не является «единицей на трёх нотах и нулями на остальных»:
он учитывает обертоны из ряда Фурье. Если нота C звучит на гитаре, вместе с
ней всегда звучат её обертоны — C на октаву выше, G (квинта), снова C,
E (терция) и т. д. Поэтому шаблон C-мажора выглядит как настоящий спектр
аккорда, а не как идеальная математическая схема.

Путь распознавания:

1. хроматограмма по долям (задача 1 + :mod:`core.rhythm`);
2. косинусное сходство с шаблонами мажорных, минорных и расширенных аккордов;
3. выбор лучшего шаблона для каждой доли;
4. сдвиг тактовой сетки по сменам аккордов;
5. один-три аккорда на такт для итоговой сетки.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from typing import Optional, Sequence

import numpy as np

from core import rhythm
from core.audio_processor import AudioAnalysis, analyze_audio

#: Названия 12 классов высоты тона.
NOTE_NAMES = (
    "C",
    "C#",
    "D",
    "D#",
    "E",
    "F",
    "F#",
    "G",
    "G#",
    "A",
    "A#",
    "B",
)

#: Интервалы базовых трезвучий в полутонах.
BASIC_CHORD_INTERVALS = {
    "": (0, 4, 7),   # мажор
    "m": (0, 3, 7),  # минор
}

#: Расширенные качества аккордов: (суффикс, качество, интервалы).
EXTENDED_CHORD_QUALITIES = (
    ("", "maj", (0, 4, 7)),
    ("m", "min", (0, 3, 7)),
    ("7", "dom7", (0, 4, 7, 10)),
    ("maj7", "maj7", (0, 4, 7, 11)),
    ("m7", "min7", (0, 3, 7, 10)),
    ("m7b5", "half_dim", (0, 3, 6, 10)),
    ("dim7", "dim7", (0, 3, 6, 9)),
    ("sus2", "sus2", (0, 2, 7)),
    ("sus4", "sus4", (0, 5, 7)),
)

#: Название паузы / отсутствия аккорда.
NO_CHORD = "N"

#: Окно сглаживания: сколько соседних долей смотреть слева и справа.
DEFAULT_SMOOTH_WINDOW = 1

#: Относительный запас голосов для смены аккорда на слабой доле.
DEFAULT_SMOOTH_MARGIN = 0.35

#: Штраф за sus-аккорды: проходящие ноты часто дают ложные срабатывания.
SUSPENDED_PENALTY = 0.15


@dataclass(frozen=True, eq=False)
class ChordTemplate:
    """Шаблон аккорда в пространстве 12 классов высоты тона.

    Attributes:
        name: Название аккорда, например ``"C"``, ``"Am"`` или ``"N"``.
        root: Корень аккорда (0 = C, 1 = C#, ..., 11 = B). Для ``"N"`` — ``-1``.
        quality: Качество аккорда: ``"maj"``, ``"min"``, ``"dom7"``, ``"maj7"``,
    ``"min7"``, ``"half_dim"``, ``"dim7"``, ``"sus2"``, ``"sus4"``
    или ``"none"`` для ``"N"``.
        vector: Вектор длины 12 с весами нот и обертонов.
    """

    name: str
    root: int
    quality: str
    vector: np.ndarray

    @property
    def norm(self) -> float:
        """Длина вектора шаблона."""
        return float(np.linalg.norm(self.vector))


@dataclass(frozen=True, eq=False)
class BeatChord:
    """Аккорд, выбранный для одной доли.

    Attributes:
        beat_index: Индекс доли в общем массиве долей.
        start: Время начала доли в секундах.
        end: Время конца доли в секундах.
        chord: Название аккорда или ``"N"``.
        score: Косинусное сходство с шаблоном (0..1).
    """

    beat_index: int
    start: float
    end: float
    chord: str
    score: float


@dataclass(frozen=True, eq=False)
class ChordSpan:
    """Непрерывный участок такта с одним аккордом.

    Attributes:
        chord: Название аккорда.
        start: Время начала участка в секундах.
        end: Время конца участка в секундах.
        start_beat: Индекс первой доли участка.
        end_beat: Индекс после последней доли участка.
    """

    chord: str
    start: float
    end: float
    start_beat: int
    end_beat: int

    @property
    def duration(self) -> float:
        """Длительность участка в секундах."""
        return float(self.end - self.start)

    @property
    def n_beats(self) -> int:
        """Число долей в участке."""
        return int(self.end_beat - self.start_beat)


@dataclass(frozen=True, eq=False)
class BarChords:
    """Аккорды одного такта.

    В такте может быть один, два или три аккорда. Если аккорд меняется
    внутри такта, сохраняются временные границы каждого участка — по ним
    интерфейс сможет разделить ячейку такта пополам.

    Attributes:
        number: Номер такта, начиная с 1.
        start: Время начала такта.
        end: Время конца такта.
        chords: Участки с аккордами внутри такта.
    """

    number: int
    start: float
    end: float
    chords: tuple[ChordSpan, ...]

    @property
    def label(self) -> str:
        """Строка аккордов такта, например ``"C  G"``."""
        return "  ".join(span.chord for span in self.chords)

    @property
    def chord_names(self) -> tuple[str, ...]:
        """Названия аккордов такта без временных границ."""
        return tuple(span.chord for span in self.chords)


@dataclass(frozen=True, eq=False)
class ProgressionResult:
    """Итоговая аккордовая сетка по тактам.

    Attributes:
        bpm: Использованный темп.
        mode: ``"auto"`` или ``"manual"``.
        confident: Уверенность автоопределения темпа.
        warning: Подсказка для интерфейса, если темп ненадёжен.
        beats_per_bar: Размер такта в долях.
        bar_offset: Сдвиг первой доли такта.
        beat_times: Времена долей.
        beat_chords: Аккорды по долям.
        bars: Аккорды по тактам.
    """

    bpm: float
    mode: str
    confident: bool
    warning: Optional[str]
    beats_per_bar: int
    bar_offset: int
    beat_times: np.ndarray
    beat_chords: tuple[BeatChord, ...]
    bars: tuple[BarChords, ...]

    @property
    def n_bars(self) -> int:
        """Количество тактов в результате."""
        return len(self.bars)

    @property
    def chord_sequence(self) -> list[tuple[int, str]]:
        """Последовательность ``(номер такта, аккорды)``."""
        return [(bar.number, bar.label) for bar in self.bars]

    def to_text(self, bars_per_line: int = 4) -> str:
        """Отформатировать сетку как обычную аккордовую шпаргалку.

        Args:
            bars_per_line: Сколько тактов печатать в одной строке.

        Returns:
            Текст с строками вида ``| 1: Am | 2: F | ... |``.

        Raises:
            ValueError: Если ``bars_per_line`` не положительное.
        """
        if bars_per_line <= 0:
            raise ValueError("bars_per_line должен быть положительным")

        cells = [f"{bar.number}: {bar.label}" for bar in self.bars]
        if not cells:
            return ""

        width = max(len(cell) for cell in cells)
        lines: list[str] = []
        for start in range(0, len(cells), bars_per_line):
            chunk = cells[start:start + bars_per_line]
            padded = [cell.ljust(width) for cell in chunk]
            lines.append("| " + " | ".join(padded) + " |")
        return "\n".join(lines)


def harmonic_weight(harmonic_number: int, decay: float = 2.0) -> float:
    """Вычислить вес обертона по его номеру.

    Ряд Фурье говорит, что обертоны обычно тише основного тона, причём
    с ростом номера их амплитуда падает. Здесь используется простая модель
    ``1 / h^decay``.

    Args:
        harmonic_number: Номер обертона, начиная с 2.
        decay: Скорость падения веса. Больше — обертоны тише.

    Returns:
        Положительный вес обертона.

    Raises:
        ValueError: Если номер обертона меньше 2 или ``decay`` отрицательный.
    """
    if harmonic_number < 2:
        raise ValueError("harmonic_number должен быть не меньше 2")
    if decay < 0:
        raise ValueError("decay не может быть отрицательным")
    return 1.0 / (float(harmonic_number) ** float(decay))


def harmonic_pitch_offset(harmonic_number: int) -> int:
    """Перевести номер обертона в сдвиг по полутонам.

    Обертон с номером ``h`` имеет частоту ``h * f0``. В логарифмической
    шкале нот это ``12 * log2(h)`` полутонов. Например:

    * ``h = 2`` — октава (12 полутонов);
    * ``h = 3`` — октава + квинта (19 полутонов);
    * ``h = 4`` — две октавы (24 полутона);
    * ``h = 5`` — две октавы + большая терция (28 полутонов).

    Args:
        harmonic_number: Номер обертона, начиная с 1.

    Returns:
        Сдвиг по полутонам (целое число).

    Raises:
        ValueError: Если номер обертона меньше 1.
    """
    if harmonic_number < 1:
        raise ValueError("harmonic_number должен быть не меньше 1")

    return int(np.rint(12.0 * np.log2(float(harmonic_number))))

def chord_pitch_classes(
    root: int,
    intervals: Sequence[int],
) -> tuple[int, ...]:
    """Вернуть уникальный набор классов высоты тона аккорда.

    Используется для дедупликации: у dim7 корни C, D# и F# дают одно и то
    же множество нот, поэтому шаблон нужен только один.

    Args:
        root: Корень аккорда (0 = C, ..., 11 = B).
        intervals: Интервалы аккорда в полутонах.

    Returns:
        Отсортированный кортеж классов высоты тона.

    Raises:
        ValueError: Если корень вне диапазона или интервалы пусты.
    """
    if not 0 <= root <= 11:
        raise ValueError("root должен быть от 0 до 11")
    if not intervals:
        raise ValueError("intervals не может быть пустым")

    return tuple(sorted({(int(root) + int(interval)) % 12 for interval in intervals}))

def build_chord_template(
    root: int,
    intervals: Sequence[int],
    n_harmonics: int = 6,
    harmonic_decay: float = 2.0,
    chord_tone_weight: float = 1.0,
) -> np.ndarray:
    """Построить шаблон аккорда с учётом обертонов.

    Сначала в вектор добавляются основные ноты аккорда с весом
    ``chord_tone_weight``. Затем для каждой ноты добавляются обертоны
    ``2, 3, ..., n_harmonics`` с убывающими весами. Все ноты сворачиваются
    по модулю 12, поэтому октавы не различаются.

    Args:
        root: Корень аккорда (0 = C, ..., 11 = B).
        intervals: Интервалы аккорда в полутонах, например ``(0, 4, 7)``.
        n_harmonics: Сколько обертонов учитывать.
        harmonic_decay: Скорость падения веса обертонов.
        chord_tone_weight: Вес основных нот аккорда.

    Returns:
        Нормированный по L2 вектор длины 12.

    Raises:
        ValueError: Если параметры выходят за допустимые пределы.
    """
    if not 0 <= root <= 11:
        raise ValueError("root должен быть от 0 до 11")
    if not intervals:
        raise ValueError("intervals не может быть пустым")
    if n_harmonics < 1:
        raise ValueError("n_harmonics должен быть не меньше 1")
    if harmonic_decay < 0:
        raise ValueError("harmonic_decay не может быть отрицательным")
    if chord_tone_weight <= 0:
        raise ValueError("chord_tone_weight должен быть положительным")

    vector = np.zeros(12, dtype=np.float64)

    for interval in intervals:
        tone = (int(root) + int(interval)) % 12
        vector[tone] += float(chord_tone_weight)

        for harmonic_number in range(2, n_harmonics + 1):
            harmonic_tone = (
                tone + harmonic_pitch_offset(harmonic_number)
            ) % 12
            vector[harmonic_tone] += harmonic_weight(
                harmonic_number,
                decay=harmonic_decay,
            )

    norm = np.linalg.norm(vector)
    if norm > 0:
        vector /= norm
    return vector

def build_chord_templates(
        n_harmonics: int = 6,
        harmonic_decay: float = 2.0,
        include_no_chord: bool = True,
        mode: str = "basic",
    ) -> list[ChordTemplate]:

    """Построить шаблоны аккордов для выбранного режима.

    В режиме ``"basic"`` создаются 24 мажорных и минорных трезвучия.
    В режиме ``"extended"`` добавляются септаккорды, sus и dim7. У dim7
    остаётся только 3 различимых варианта из 12 корней, потому что его
    ноты повторяются при сдвиге на 3 полутона. Если ``include_no_chord``
    истинно, в конец добавляется шаблон ``"N"`` с нулевым вектором.

    Args:
        n_harmonics: Сколько обертонов учитывать в каждом шаблоне.
        harmonic_decay: Скорость падения веса обертонов.
        include_no_chord: Добавлять ли шаблон паузы ``"N"``.
        mode: ``"basic"`` — 24 трезвучия, ``"extended"`` — расширенный набор.

    Returns:
        Список :class:`ChordTemplate`: 25 в ``basic`` и 100 в ``extended``.

    Raises:
        ValueError: Если режим неизвестен.
    """

    if mode not in ("basic", "extended"):
        raise ValueError("mode должен быть 'basic' или 'extended'")

    if mode == "basic":
        qualities = (
            ("", "maj", BASIC_CHORD_INTERVALS[""]),
            ("m", "min", BASIC_CHORD_INTERVALS["m"]),
        )
    else:
        qualities = EXTENDED_CHORD_QUALITIES

    templates: list[ChordTemplate] = []
    seen: set[tuple[str, tuple[int, ...]]] = set()

    for root in range(12):
        for suffix, quality, intervals in qualities:
            key = (quality, chord_pitch_classes(root, intervals))
            if key in seen:
                continue
            seen.add(key)
            templates.append(
                ChordTemplate(
                    name=NOTE_NAMES[root] + suffix,
                    root=root,
                    quality=quality,
                    vector=build_chord_template(
                        root=root,
                        intervals=intervals,
                        n_harmonics=n_harmonics,
                        harmonic_decay=harmonic_decay,
                    ),
                )
            )

    if include_no_chord:
        templates.append(
            ChordTemplate(
                name=NO_CHORD,
                root=-1,
                quality="none",
                vector=np.zeros(12, dtype=np.float64),
            )
        )

    return templates


def _unit_vector(vector: np.ndarray) -> np.ndarray:
    """Нормировать вектор по L2, не деля на ноль.

    Args:
        vector: Входной вектор.

    Returns:
        Единичный вектор или нулевой вектор, если норма равна нулю.
    """
    values = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(values))
    if norm <= 0:
        return np.zeros_like(values)
    return values / norm


def score_templates(
    chroma_vector: np.ndarray,
    templates: Sequence[ChordTemplate],
) -> tuple[list[ChordTemplate], np.ndarray]:
    """Посчитать косинусное сходство хромы со всеми аккордами.

    Косинусное сходство сравнивает форму векторов, а не их громкость:

    .. math::

        \\text{score} = \\frac{x \\cdot t}{\\lVert x \\rVert \\lVert t \\rVert}.

    Args:
        chroma_vector: Вектор хромы длины 12.
        templates: Шаблоны аккордов.

    Returns:
        Кортеж ``(шаблоны, оценки)``. Шаблон ``"N"`` исключается из оценки.

    Raises:
        ValueError: Если размер хромы не равен 12.
    """
    vector = np.asarray(chroma_vector, dtype=np.float64)
    if vector.ndim != 1 or vector.size != 12:
        raise ValueError("chroma_vector должен иметь длину 12")

    usable = [template for template in templates if template.name != NO_CHORD]
    if not usable:
        return [], np.zeros(0, dtype=np.float64)

    matrix = np.vstack([template.vector for template in usable])
    scores = matrix @ _unit_vector(vector)
    return usable, np.asarray(scores, dtype=np.float64)


def classify_chroma(
    chroma_vector: np.ndarray,
    templates: Sequence[ChordTemplate],
    bass_vector: Optional[np.ndarray] = None,
    bass_weight: float = 0.0,
) -> tuple[str, float]:
    """Выбрать аккорд, наиболее похожий на вектор хромы.

    Для ``sus2``/``sus4`` применяется небольшой штраф: проходящие ноты
    часто дают ложные срабатывания, и без штрафа sus-шаблон выигрывает у
    обычного трезвучия.

    Args:
        chroma_vector: Вектор хромы длины 12.
        templates: Шаблоны аккордов.
        bass_vector: Вектор басовой хромы длины 12. ``None`` — не учитывать.
        bass_weight: Вес бонуса за совпадение корня аккорда с сильной нотой
            баса. ``0`` — не учитывать бас.

    Returns:
        Кортеж ``(название аккорда, оценка)``. Для тишины возвращается
        ``("N", 0.0)``.

    Raises:
        ValueError: Если размер хромы или баса не равен 12 либо
            ``bass_weight`` отрицательный.
    """
    if bass_weight < 0:
        raise ValueError("bass_weight не может быть отрицательным")

    vector = np.asarray(chroma_vector, dtype=np.float64)
    if vector.ndim != 1 or vector.size != 12:
        raise ValueError("chroma_vector должен иметь длину 12")
    if float(np.linalg.norm(vector)) <= 0:
        return NO_CHORD, 0.0

    usable, scores = score_templates(vector, templates)
    if not usable or scores.size == 0:
        return NO_CHORD, 0.0

    # Проходящие ноты легко превращают трезвучие в sus2/sus4. Небольшой
    # штраф оставляет sus только там, где он действительно подтверждён.
    scores = scores - np.array(
        [
            SUSPENDED_PENALTY if _is_suspended_chord(template.name) else 0.0
            for template in usable
        ],
        dtype=np.float64,
    )

    bass = None
    if bass_vector is not None:
        bass = np.asarray(bass_vector, dtype=np.float64)
        if bass.ndim != 1 or bass.size != 12:
            raise ValueError("bass_vector должен иметь длину 12")

    if bass is not None and bass_weight > 0:
        peak = float(np.max(bass))
        if peak > 0:
            for index, template in enumerate(usable):
                if 0 <= template.root < 12:
                    scores[index] += bass_weight * (bass[template.root] / peak)

    best = int(np.argmax(scores))
    return usable[best].name, float(scores[best])


def classify_beats(
    beat_chroma: np.ndarray,
    beat_times: np.ndarray,
    templates: Sequence[ChordTemplate],
    duration: Optional[float] = None,
    silence_threshold: float = 1e-8,
    beat_bass: Optional[np.ndarray] = None,
    bass_weight: float = 0.0,
) -> list[BeatChord]:
    """Определить аккорд для каждой доли.

    Для каждой доли считается косинусное сходство со всеми шаблонами, и
    выбирается лучший. Если энергии в доле почти нет, ставится ``"N"``.

    Args:
        beat_chroma: Хроматограмма по долям ``(12, n_beats)``.
        beat_times: Времена долей в секундах.
        templates: Шаблоны аккордов.
        duration: Длительность записи для закрытия последней доли.
        silence_threshold: Норма хромы, ниже которой доля считается паузой.
        beat_bass: Базовая хроматограмма по долям ``(12, n_beats)``
            или ``None``.
        bass_weight: Вес баса при выборе аккорда. ``0`` — не учитывать.

    Returns:
        Список :class:`BeatChord`.

    Raises:
        ValueError: Если размеры матриц не согласованы.
    """
    chroma = np.asarray(beat_chroma, dtype=np.float64)
    times = np.asarray(beat_times, dtype=np.float64)

    if chroma.ndim != 2 or chroma.shape[0] != 12:
        raise ValueError("beat_chroma должна иметь форму (12, n_beats)")
    if times.ndim != 1 or times.size != chroma.shape[1]:
        raise ValueError("beat_times должна содержать по времени на каждую долю")
    if silence_threshold < 0:
        raise ValueError("silence_threshold не может быть отрицательным")
    if beat_bass is not None:
        beat_bass = np.asarray(beat_bass, dtype=np.float64)
        if (
            beat_bass.ndim != 2
            or beat_bass.shape[0] != 12
            or beat_bass.shape[1] != chroma.shape[1]
        ):
            raise ValueError("beat_bass должна иметь форму (12, n_beats)")
    if bass_weight < 0:
        raise ValueError("bass_weight не может быть отрицательным")

    if times.size == 0:
        return []

    if duration is None:
        if times.size >= 2:
            median_interval = float(np.median(np.diff(times)))
        else:
            median_interval = 0.5
        duration = float(times[-1] + median_interval)
    duration = max(float(duration), float(times[-1]) + 1e-6)

    result: list[BeatChord] = []
    for index in range(times.size):
        end = float(times[index + 1]) if index + 1 < times.size else duration
        vector = chroma[:, index]

        if float(np.linalg.norm(vector)) <= silence_threshold:
            chord, score = NO_CHORD, 0.0
        else:
            bass_vector = beat_bass[:, index] if beat_bass is not None else None
            chord, score = classify_chroma(
                vector,
                templates,
                bass_vector=bass_vector,
                bass_weight=bass_weight,
            )
        result.append(
            BeatChord(
                beat_index=index,
                start=float(times[index]),
                end=max(end, float(times[index]) + 1e-6),
                chord=chord,
                score=score,
            )
        )

    return result

def _chord_root_name(chord: str) -> Optional[str]:
    """Вернуть корень аккорда без качества.

    Args:
        chord: Название аккорда, например ``"C#m7"`` или ``"N"``.

    Returns:
        Название корня (``"C#"``) или ``None`` для паузы.
    """
    if chord == NO_CHORD:
        return None

    for note in sorted(NOTE_NAMES, key=len, reverse=True):
        if chord.startswith(note):
            return note
    return None


def _is_suspended_chord(chord: str) -> bool:
    """Проверить, является ли аккорд задержанным (``sus2``/``sus4``).

    Args:
        chord: Название аккорда.

    Returns:
        ``True`` для аккордов с суффиксом ``sus2`` или ``sus4``.
    """
    return chord.endswith("sus2") or chord.endswith("sus4")


def _collapse_suspended_runs(beat_chords: Sequence[BeatChord]) -> list[BeatChord]:
    """Заменить sus-аккорды на обычный аккорд того же корня.

    Проходящая нота часто превращает трезвучие в ``sus2``/``sus4`` на одну
    долю. Если рядом с таким аккордом есть обычный аккорд с тем же корнем,
    оба участка получают обычное название. Если обычного варианта нет,
    аккорд считается настоящим и остаётся без изменений.

    Args:
        beat_chords: Аккорды по долям.

    Returns:
        Новый список :class:`BeatChord` с исправленными названиями.
    """
    result = list(beat_chords)
    index = 0

    while index < len(result):
        if not _is_suspended_chord(result[index].chord):
            index += 1
            continue

        root = _chord_root_name(result[index].chord)

        start = index
        while start > 0 and _chord_root_name(result[start - 1].chord) == root:
            start -= 1

        end = index + 1
        while end < len(result) and _chord_root_name(result[end].chord) == root:
            end += 1

        run = result[start:end]
        plain = [beat for beat in run if not _is_suspended_chord(beat.chord)]
        if plain:
            target = max(plain, key=lambda beat: beat.score).chord
            for position in range(start, end):
                if _is_suspended_chord(result[position].chord):
                    result[position] = replace(result[position], chord=target)

        index = end

    return result


def smooth_beat_chords(
    beat_chords: Sequence[BeatChord],
    beats_per_bar: int = rhythm.DEFAULT_BEATS_PER_BAR,
    bar_offset: int = 0,
    window: int = DEFAULT_SMOOTH_WINDOW,
    downbeat_margin: float = 0.0,
    weak_margin: float = DEFAULT_SMOOTH_MARGIN,
) -> list[BeatChord]:
    """Сгладить аккорды по долям с учётом границ тактов.

    Для каждой доли собираются взвешенные голоса соседних долей в окне
    ``window``. Вес голоса — уверенность соседней доли (``score``). Смена
    аккорда на первой доле такта считается нормальной, а на слабой доле
    принимается только при запасе голосов ``weak_margin``.

    Паузы ``"N"`` не участвуют в голосовании, не заменяются и служат
    границей: голоса не переносятся через паузу. В конце соседние
    ``sus2``/``sus4`` с тем же корнем, что и обычный аккорд, заменяются
    этим обычным аккордом.

    Args:
        beat_chords: Аккорды по долям.
        beats_per_bar: Число долей в такте.
        bar_offset: Индекс первой доли такта.
        window: Число соседних долей слева и справа.
        downbeat_margin: Минимальный относительный запас голосов для смены
            аккорда на первой доле такта.
        weak_margin: Минимальный относительный запас голосов для смены
            аккорда на слабой доле.

    Returns:
        Новый список :class:`BeatChord` с исправленными названиями аккордов.
        Времена, индексы и оценки исходных долей сохраняются.

    Raises:
        ValueError: Если параметры некорректны.
    """
    if beats_per_bar <= 0:
        raise ValueError("beats_per_bar должен быть положительным")
    if not 0 <= bar_offset < beats_per_bar:
        raise ValueError("bar_offset должен быть от 0 до beats_per_bar - 1")
    if window < 1:
        raise ValueError("window должен быть не меньше 1")
    if downbeat_margin < 0:
        raise ValueError("downbeat_margin не может быть отрицательным")
    if weak_margin < 0:
        raise ValueError("weak_margin не может быть отрицательным")

    beats = list(beat_chords)
    if not beats:
        return []

    smoothed: list[BeatChord] = []

    for index, beat in enumerate(beats):
        if beat.chord == NO_CHORD:
            smoothed.append(beat)
            continue

        votes: dict[str, float] = {beat.chord: max(float(beat.score), 0.0)}

        for direction in (-1, 1):
            for step in range(1, window + 1):
                neighbor_index = index + direction * step
                if not 0 <= neighbor_index < len(beats):
                    break

                neighbor = beats[neighbor_index]
                if neighbor.chord == NO_CHORD:
                    break

                votes[neighbor.chord] = (
                    votes.get(neighbor.chord, 0.0)
                    + max(float(neighbor.score), 0.0)
                )

        candidate = max(votes, key=lambda chord: votes[chord])
        if candidate == beat.chord:
            smoothed.append(beat)
            continue

        # Сглаживание не должно само создавать sus-аккорд: если доля
        # уверенно распознана как обычный аккорд, соседние проходящие ноты
        # не должны превращать её в sus.
        if _is_suspended_chord(candidate) and not _is_suspended_chord(beat.chord):
            smoothed.append(beat)
            continue

        current_votes = votes.get(beat.chord, 0.0)
        candidate_votes = votes[candidate]
        is_downbeat = (index - bar_offset) % beats_per_bar == 0
        margin = downbeat_margin if is_downbeat else weak_margin
        accepted = candidate_votes >= current_votes * (1.0 + margin)

        if accepted:
            smoothed.append(replace(beat, chord=candidate))
        else:
            smoothed.append(beat)

    return _collapse_suspended_runs(smoothed)


def _merge_chord_segments(
    segments: list[list],
    max_chords: int,
) -> list[list]:
    """Сократить число участков такта до ``max_chords``.

    Каждый участок имеет вид
    ``[chord, start_beat, end_beat, start_time, end_time]``.
    Самый короткий участок сливается с предыдущим (или со следующим, если
    предыдущего нет). Так проходящая нота не создаёт лишний аккорд, а
    временное покрытие такта сохраняется.

    Args:
        segments: Список участков.
        max_chords: Максимальное число участков.

    Returns:
        Сокращённый список участков.
    """
    while len(segments) > max_chords:
        durations = [float(segment[4] - segment[3]) for segment in segments]
        index = int(np.argmin(durations))
        current = segments[index]

        if index > 0:
            segments[index - 1][2] = current[2]
            segments[index - 1][4] = current[4]
            segments.pop(index)
        elif index + 1 < len(segments):
            segments[index + 1][1] = current[1]
            segments[index + 1][3] = current[3]
            segments.pop(index)
        else:
            break

    return segments


def summarize_bar_chords(
    bars: Sequence[rhythm.Bar],
    beat_chords: Sequence[BeatChord],
    max_chords: int = 3,
) -> list[BarChords]:
    """Собрать аккорды по тактам, оставив один-три аккорда на такт.

    Если все доли такта имеют один аккорд, в результате будет одна запись.
    Если аккорд меняется, сохраняются 2–3 участка с временными границами.

    Args:
        bars: Такты из :func:`core.rhythm.group_beats_into_bars`.
        beat_chords: Аккорды по долям.
        max_chords: Максимальное число аккордов в такте (не меньше 1).

    Returns:
        Список :class:`BarChords`.

    Raises:
        ValueError: Если ``max_chords`` не положительное.
    """
    if max_chords <= 0:
        raise ValueError("max_chords должен быть положительным")

    result: list[BarChords] = []

    for bar in bars:
        local_beats = [
            beat_chords[index]
            for index in range(bar.beat_start, min(bar.beat_end, len(beat_chords)))
        ]

        if not local_beats:
            result.append(
                BarChords(
                    number=bar.number,
                    start=bar.start,
                    end=bar.end,
                    chords=(
                        ChordSpan(
                            chord=NO_CHORD,
                            start=bar.start,
                            end=bar.end,
                            start_beat=bar.beat_start,
                            end_beat=bar.beat_end,
                        ),
                    ),
                )
            )
            continue

        segments: list[list] = []
        for local_index, beat in enumerate(local_beats):
            if not segments or segments[-1][0] != beat.chord:
                segments.append(
                    [beat.chord, local_index, local_index + 1, beat.start, beat.end]
                )
            else:
                segments[-1][2] = local_index + 1
                segments[-1][4] = beat.end

        segments = _merge_chord_segments(segments, max_chords)

        spans = tuple(
            ChordSpan(
                chord=str(segment[0]),
                start=float(segment[3]),
                end=float(segment[4]),
                start_beat=bar.beat_start + int(segment[1]),
                end_beat=bar.beat_start + int(segment[2]),
            )
            for segment in segments
        )

        result.append(
            BarChords(
                number=bar.number,
                start=bar.start,
                end=bar.end,
                chords=spans,
            )
        )

    return result


def recognize_progression(
    analysis: AudioAnalysis,
    bpm: Optional[float] = None,
    beats_per_bar: int = rhythm.DEFAULT_BEATS_PER_BAR,
    first_beat: Optional[float] = None,
    bar_offset: Optional[int] = None,
    mode: str = "basic",
    n_harmonics: int = 6,
    harmonic_decay: float = 2.0,
    max_chords_per_bar: int = 3,
    start_bpm: float = 100.0,
    bass_weight: float = 0.0,
    smooth: bool = True,
) -> ProgressionResult:
    """Распознать аккордовую прогрессию по результатам задачи 1.

    Полный конвейер задач 2–3:

    1. автоопределение долей или ручная сетка по BPM;
    2. усреднение хромы внутри каждой доли;
    3. при ``bass_weight > 0`` — усреднение басовой хромы по долям;
    4. классификация аккорда каждой доли;
    5. выбор сдвига тактовой сетки по базовым трезвучиям — он устойчивее
       расширенных аккордов;
    6. сглаживание аккордов по долям с учётом границ тактов;
    7. сборка 1–3 аккордов на такт.

    Args:
        analysis: Результат :func:`core.audio_processor.analyze_audio`.
        bpm: Ручной темп. Если ``None``, темп определяется автоматически.
        beats_per_bar: Размер такта в долях.
        first_beat: Время первой доли для ручного режима. Если ``None``,
            берётся первая заметная атака ударной части.
        bar_offset: Ручной сдвиг первой доли такта. ``None`` — выбрать
            автоматически по сменам аккордов.
        mode: ``"basic"`` — 24 трезвучия, ``"extended"`` — расширенный набор.
        n_harmonics: Число обертонов в шаблонах.
        harmonic_decay: Скорость падения веса обертонов. Значение по
            умолчанию 2.0 подобрано перебором на синтетических примерах и
            проверено по устойчивости корней на реальном треке.
        max_chords_per_bar: Максимум аккордов в одном такте.
        start_bpm: Начальное предположение темпа для авторежима.
        bass_weight: Вес басовой хромы при выборе аккорда.
            ``0`` — не учитывать бас.
        smooth: Сглаживать ли аккорды по долям. ``False`` отключает
            сглаживание и сохраняет сырой результат классификации.

    Returns:
        :class:`ProgressionResult` с аккордами по тактам.

    Raises:
        ValueError: Если параметры некорректны.
        RuntimeError: Если не удалось построить ни одной доли.
    """
    if beats_per_bar <= 0:
        raise ValueError("beats_per_bar должен быть положительным")
    if mode not in ("basic", "extended"):
        raise ValueError("mode должен быть 'basic' или 'extended'")
    if max_chords_per_bar <= 0:
        raise ValueError("max_chords_per_bar должен быть положительным")
    if bar_offset is not None and not 0 <= bar_offset < beats_per_bar:
        raise ValueError("bar_offset должен быть от 0 до beats_per_bar - 1")
    if bass_weight < 0:
        raise ValueError("bass_weight не может быть отрицательным")

    if bpm is None:
        beat_result = rhythm.detect_beats(
            analysis.percussive_magnitude,
            sr=analysis.sample_rate,
            hop_length=analysis.hop_length,
            start_bpm=start_bpm,
        )
    else:
        beat_result = rhythm.build_manual_grid(
            analysis.percussive_magnitude,
            sr=analysis.sample_rate,
            hop_length=analysis.hop_length,
            bpm=bpm,
            first_beat=first_beat,
            duration=analysis.duration,
        )

    if beat_result.beat_times.size == 0:
        raise RuntimeError("Не удалось найти ни одной доли")
    beat_bass = None
    if bass_weight > 0:
        beat_bass = rhythm.average_chroma_per_beat(
            analysis.bass_chroma,
            analysis.times,
            beat_result.beat_times,
            duration=analysis.duration,
        )
    beat_chroma = rhythm.average_chroma_per_beat(
        analysis.chroma,
        analysis.times,
        beat_result.beat_times,
        duration=analysis.duration,
    )

    basic_templates = build_chord_templates(
        n_harmonics=n_harmonics,
        harmonic_decay=harmonic_decay,
        mode="basic",
    )
    basic_beat_chords = classify_beats(
        beat_chroma,
        beat_result.beat_times,
        basic_templates,
        duration=analysis.duration,
        beat_bass=beat_bass,
        bass_weight=bass_weight,
    )

    if mode == "extended":
        templates = build_chord_templates(
            n_harmonics=n_harmonics,
            harmonic_decay=harmonic_decay,
            mode="extended",
        )
        beat_chords = classify_beats(
            beat_chroma,
            beat_result.beat_times,
            templates,
            duration=analysis.duration,
            beat_bass=beat_bass,
            bass_weight=bass_weight,
        )
    else:
        beat_chords = basic_beat_chords

    if bar_offset is None:
        # Сдвиг такта ищем по простым трезвучиям: расширенные аккорды
        # меняются чаще и делают эту оценку менее устойчивой.
        bar_offset = rhythm.select_bar_offset(
            [beat.chord for beat in basic_beat_chords],
            beats_per_bar=beats_per_bar,
            beat_strengths=beat_result.beat_strengths,
        )

    if smooth:
        beat_chords = smooth_beat_chords(
            beat_chords,
            beats_per_bar=beats_per_bar,
            bar_offset=bar_offset,
        )

    bars = rhythm.group_beats_into_bars(
        beat_result.beat_times,
        beats_per_bar=beats_per_bar,
        offset=bar_offset,
        duration=analysis.duration,
    )
    bar_chords = summarize_bar_chords(
        bars,
        beat_chords,
        max_chords=max_chords_per_bar,
    )

    return ProgressionResult(
        bpm=beat_result.bpm,
        mode=beat_result.mode,
        confident=beat_result.confident,
        warning=beat_result.warning,
        beats_per_bar=beats_per_bar,
        bar_offset=int(bar_offset),
        beat_times=beat_result.beat_times,
        beat_chords=tuple(beat_chords),
        bars=tuple(bar_chords),
    )


def _build_argument_parser() -> argparse.ArgumentParser:
    """Создать парсер аргументов для консольной проверки задач 2–3.

    Returns:
        Настроенный :class:`argparse.ArgumentParser`.
    """
    parser = argparse.ArgumentParser(
        description="Распознавание аккордов по тактам (задачи 2–3).",
    )
    parser.add_argument("audio", help="Путь к аудиофайлу (.wav, .mp3, ...)")
    parser.add_argument(
        "--bpm",
        type=float,
        default=None,
        help="Ручной темп; если не указан, определяется автоматически",
    )
    parser.add_argument(
        "--meter",
        type=int,
        default=rhythm.DEFAULT_BEATS_PER_BAR,
        help=f"Число долей в такте (по умолчанию {rhythm.DEFAULT_BEATS_PER_BAR})",
    )

    parser.add_argument(
        "--bass-weight",
        type=float,
        default=0.0,
        help="Вес басовой хромы при выборе аккорда (0 — не учитывать; "
        "для extended рекомендуется 0.15)",
    )

    parser.add_argument(
        "--no-smooth",
        dest="smooth",
        action="store_false",
        help="Отключить сглаживание аккордов по долям",
    )

    parser.add_argument(
        "--first-beat",
        type=float,
        default=None,
        help="Время первой доли для ручного режима",
    )
    parser.add_argument(
        "--offset",
        type=int,
        default=None,
        help="Ручной сдвиг первой доли такта (0..meter-1)",
    )
    parser.add_argument(
        "--mode",
        choices=("basic", "extended"),
        default="basic",
        help="Режим аккордов: basic — 24 трезвучия, extended — джазовые качества",
    )
    parser.add_argument(
        "--max-chords",
        type=int,
        default=3,
        help="Максимум аккордов в одном такте",
    )
    parser.add_argument(
        "--harmonics",
        type=int,
        default=6,
        help="Число обертонов в шаблонах",
    )
    parser.add_argument(
        "--decay",
        type=float,
        default=2.0,
        help="Скорость падения веса обертонов",
    )
    parser.add_argument(
        "--start-bpm",
        type=float,
        default=100.0,
        help="Начальное предположение темпа для авторежима",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Точка входа консольной проверки задач 2–3.

    Args:
        argv: Аргументы без имени программы. ``None`` — ``sys.argv[1:]``.

    Returns:
        Код возврата: ``0`` при успехе.
    """
    parser = _build_argument_parser()
    args = parser.parse_args(argv)

    analysis = analyze_audio(args.audio)
    result = recognize_progression(
        analysis,
        bpm=args.bpm,
        beats_per_bar=args.meter,
        first_beat=args.first_beat,
        bar_offset=args.offset,
        mode=args.mode,
        n_harmonics=args.harmonics,
        harmonic_decay=args.decay,
        max_chords_per_bar=args.max_chords,
        start_bpm=args.start_bpm,
        bass_weight=args.bass_weight,
        smooth=args.smooth,
    )

    print(f"Файл: {analysis.path}")
    print(f"Темп: {result.bpm:.1f} BPM ({result.mode})")
    if result.warning:
        print(f"Предупреждение: {result.warning}")
    print(
        f"Размер такта: {result.beats_per_bar} долей, "
        f"сдвиг первой доли: {result.bar_offset}"
    )
    print(f"Тактов: {result.n_bars}")
    print()
    print(result.to_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
