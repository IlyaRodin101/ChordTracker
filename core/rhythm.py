"""Ритмический анализ: темп, доли и такты (задача 2).

Модуль работает с результатами задачи 1:

* ударная часть спектрограммы (``percussive_magnitude``) даёт onset-функцию —
  резкие изменения энергии, по которым ищутся доли;
* хроматограмма (``chroma``) усредняется внутри каждой доли, чтобы арпеджио и
  перебор склеились в один аккорд;
* доли группируются в такты по заданному размеру (4/4, 3/4, 6/8, ...).

Ряд Фурье здесь напрямую не вычисляется: он уже дал спектр в задаче 1. Зато
ритм опирается на ту же идею — в каждом кадре STFT считается энергия, а
разница энергий соседних кадров показывает момент удара (onset).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import librosa
import numpy as np

#: Размер такта по умолчанию для режима «Авто».
DEFAULT_BEATS_PER_BAR = 4

#: Допустимый диапазон темпа для проверки автоопределения.
MIN_BPM = 40.0
MAX_BPM = 220.0

#: Порог коэффициента вариации интервалов между долями.
BEAT_INTERVAL_CV_THRESHOLD = 0.15

#: Допустимое относительное расхождение темпа и медианного интервала долей.
TEMPO_RELATIVE_ERROR = 0.10


@dataclass(frozen=True, eq=False)
class BeatTrackingResult:
    """Результат определения темпа и позиций долей.

    Attributes:
        bpm: Темп в ударах в минуту.
        beat_times: Времена долей в секундах, по возрастанию.
        beat_strengths: Сила onset-функции в каждой доле. Используется при
            выборе первой доли такта.
        mode: ``"auto"`` или ``"manual"``.
        confident: ``True``, если автоматика уверена в результате.
        warning: Текст подсказки для интерфейса, если темп ненадёжен.
    """

    bpm: float
    beat_times: np.ndarray
    beat_strengths: np.ndarray
    mode: str
    confident: bool
    warning: Optional[str]

    @property
    def n_beats(self) -> int:
        """Количество найденных долей."""
        return int(self.beat_times.size)


@dataclass(frozen=True, eq=False)
class Bar:
    """Один такт, собранный из долей.

    Attributes:
        number: Номер такта, начиная с 1.
        start: Время начала такта в секундах.
        end: Время конца такта в секундах.
        beat_start: Индекс первой доли такта в общем массиве долей.
        beat_end: Индекс после последней доли такта.
        beat_times: Времена долей внутри такта.
    """

    number: int
    start: float
    end: float
    beat_start: int
    beat_end: int
    beat_times: np.ndarray

    @property
    def n_beats(self) -> int:
        """Число долей в такте (последний такт может быть неполным)."""
        return int(self.beat_times.size)

    @property
    def duration(self) -> float:
        """Длительность такта в секундах."""
        return float(self.end - self.start)


def _validate_spectrogram(percussive: np.ndarray) -> np.ndarray:
    """Проверить ударную спектрограмму и привести её к ``float32``.

    Args:
        percussive: Неотрицательная матрица ``(n_freq, n_frames)``.

    Returns:
        Проверенная матрица ``float32``.

    Raises:
        ValueError: Если матрица не двумерная, пустая или содержит
            отрицательные значения.
    """
    spectrum = np.asarray(percussive, dtype=np.float32)
    if spectrum.ndim != 2:
        raise ValueError("percussive_magnitude должна быть двумерной матрицей")
    if spectrum.size == 0:
        raise ValueError("percussive_magnitude не может быть пустой")
    if np.any(spectrum < 0):
        raise ValueError("percussive_magnitude не может содержать отрицательные значения")
    return spectrum


def onset_envelope(
    percussive: np.ndarray,
    sr: int,
    hop_length: int,
) -> np.ndarray:
    """Построить onset-функцию по ударной части спектрограммы.

    Onset-функция — это мера изменения энергии между соседними кадрами.
    Удары барабана дают резкий рост энергии, поэтому максимумы функции
    соответствуют моментам атак.

    Args:
        percussive: Ударная часть спектрограммы из задачи 1.
        sr: Частота дискретизации.
        hop_length: Шаг STFT в отсчётах.

    Returns:
        Одномерный массив onset-силы по кадрам.

    Raises:
        ValueError: Если спектрограмма или параметры некорректны.
    """
    spectrum = _validate_spectrogram(percussive)
    if sr <= 0 or hop_length <= 0:
        raise ValueError("sr и hop_length должны быть положительными")

    envelope = librosa.onset.onset_strength(
        S=spectrum,
        sr=sr,
        hop_length=hop_length,
    )
    return np.asarray(envelope, dtype=np.float64)


def _first_onset_time(
    envelope: np.ndarray,
    sr: int,
    hop_length: int,
) -> float:
    """Найти время первой заметной атаки по onset-функции.

    Args:
        envelope: Onset-функция.
        sr: Частота дискретизации.
        hop_length: Шаг STFT.

    Returns:
        Время первой атаки в секундах или ``0.0``, если атак не найдено.
    """
    if envelope.size == 0:
        return 0.0

    onsets = librosa.onset.onset_detect(
        onset_envelope=envelope,
        sr=sr,
        hop_length=hop_length,
        units="time",
        backtrack=True,
        # Низкий порог нужен для тихих вступлений: стандартный delta может
        # пропустить первые 30–40 секунд и вернуть первую громкую атаку.
        delta=0.01,
    )
    if np.asarray(onsets).size == 0:
        return 0.0
    return float(np.asarray(onsets, dtype=np.float64)[0])


def detect_first_beat(
    percussive: np.ndarray,
    sr: int,
    hop_length: int,
) -> float:
    """Определить время первого заметного удара.

    В ручном режиме сетка долей начинается с этого момента, чтобы не
    «уезжать» относительно записи.

    Args:
        percussive: Ударная часть спектрограммы.
        sr: Частота дискретизации.
        hop_length: Шаг STFT.

    Returns:
        Время первой атаки в секундах.

    Raises:
        ValueError: Если спектрограмма или параметры некорректны.
    """
    envelope = onset_envelope(percussive, sr=sr, hop_length=hop_length)
    return _first_onset_time(envelope, sr=sr, hop_length=hop_length)


def _sample_envelope(envelope: np.ndarray, frames: np.ndarray) -> np.ndarray:
    """Взять значения onset-функции в заданных кадрах.

    Args:
        envelope: Onset-функция.
        frames: Индексы кадров.

    Returns:
        Массив значений той же длины, что и ``frames``.
    """
    frame_indices = np.asarray(frames, dtype=np.int64)
    if frame_indices.size == 0:
        return np.zeros(0, dtype=np.float64)

    clipped = np.clip(frame_indices, 0, envelope.size - 1)
    return envelope[clipped].astype(np.float64)


def _spectrogram_duration(
    percussive: np.ndarray,
    sr: int,
    hop_length: int,
) -> float:
    """Оценить длительность записи по числу кадров спектрограммы.

    Args:
        percussive: Ударная часть спектрограммы.
        sr: Частота дискретизации.
        hop_length: Шаг STFT.

    Returns:
        Длительность в секундах.
    """
    spectrum = _validate_spectrogram(percussive)
    return float(spectrum.shape[1] * hop_length / sr)


def _tempo_matches_interval(tempo: float, interval_bpm: float) -> bool:
    """Проверить, согласуются ли темп и медианный интервал долей.

    Автоопределение иногда ошибается в два раза (половинный или двойной
    темп). Поэтому сравнение допускает коэффициенты 0.5, 1 и 2.

    Args:
        tempo: Темп, возвращённый ``librosa.beat.beat_track``.
        interval_bpm: Темп, вычисленный по медианному интервалу долей.

    Returns:
        ``True``, если один из вариантов совпадает в пределах допуска.
    """
    if tempo <= 0 or interval_bpm <= 0:
        return False

    errors = [
        abs(tempo * factor - interval_bpm) / interval_bpm
        for factor in (0.5, 1.0, 2.0)
    ]
    return min(errors) <= TEMPO_RELATIVE_ERROR


def _confidence_warning(
    tempo: float,
    beat_times: np.ndarray,
    duration: Optional[float] = None,
) -> Optional[str]:
    """Сформировать предупреждение, если автоопределение ненадёжно.

    Проверяются:

    * слишком мало долей;
    * темп вне диапазона 40–220 BPM;
    * нестабильные интервалы между долями;
    * расхождение темпа и медианного интервала;
    * неполное покрытие трека (доли начинаются поздно или заканчиваются рано).

    Args:
        tempo: Темп из автоопределения.
        beat_times: Времена долей.
        duration: Длительность записи в секундах.

    Returns:
        Текст предупреждения или ``None``, если результат надёжен.
    """
    problems: list[str] = []

    if beat_times.size < 8:
        problems.append("найдено слишком мало долей")

    if not MIN_BPM <= tempo <= MAX_BPM:
        problems.append(f"темп {tempo:.1f} BPM вне диапазона {MIN_BPM:.0f}-{MAX_BPM:.0f}")

    if duration is not None and duration > 0 and beat_times.size:
        if beat_times[0] > 0.10 * duration:
            problems.append("доли начинаются слишком поздно (возможно, нет ударных во вступлении)")
        if beat_times[-1] < 0.90 * duration:
            problems.append("доли заканчиваются слишком рано")

    intervals = np.diff(beat_times)
    if intervals.size:
        median_interval = float(np.median(intervals))
        if median_interval > 0:
            interval_bpm = 60.0 / median_interval
            if not _tempo_matches_interval(tempo, interval_bpm):
                problems.append("темп расходится с интервалами между долями")

        mean_interval = float(np.mean(intervals))
        if mean_interval > 0:
            cv = float(np.std(intervals) / mean_interval)
            if cv > BEAT_INTERVAL_CV_THRESHOLD:
                problems.append("интервалы между долями нестабильны")

    if not problems:
        return None

    return (
        "Автоопределение темпа ненадёжно: "
        + "; ".join(problems)
        + ". Введите BPM вручную."
    )


def _fallback_beat_times(
    tempo: float,
    duration: float,
    first_beat: float,
) -> np.ndarray:
    """Построить ровную сетку долей, если автоопределение не удалось.

    Args:
        tempo: Темп для сетки. Если он некорректен, используется 120 BPM.
        duration: Длительность записи в секундах.
        first_beat: Время первой доли.

    Returns:
        Массив времён долей.
    """
    safe_tempo = tempo if MIN_BPM <= tempo <= MAX_BPM else 120.0
    return build_manual_beat_times(
        bpm=safe_tempo,
        duration=duration,
        first_beat=first_beat,
    )


def build_manual_beat_times(
    bpm: float,
    duration: float,
    first_beat: float = 0.0,
) -> np.ndarray:
    """Построить ровную сетку долей по заданному BPM.

    Каждая доля отстоит от предыдущей на ``60 / BPM`` секунд. Для треков под
    метроном такая сетка часто надёжнее автоопределения.

    Args:
        bpm: Темп в ударах в минуту.
        duration: Длительность записи в секундах.
        first_beat: Время первой доли в секундах.

    Returns:
        Массив времён долей.

    Raises:
        ValueError: Если BPM или длительность неположительные, либо
            ``first_beat`` выходит за пределы записи.
    """
    if bpm <= 0:
        raise ValueError("bpm должен быть положительным")
    if duration <= 0:
        raise ValueError("duration должна быть положительной")
    if not 0.0 <= first_beat < duration:
        raise ValueError("first_beat должен находиться внутри записи")

    period = 60.0 / bpm
    # ceil, а не floor+1: доля ровно в момент окончания записи не нужна.
    count = int(np.ceil((duration - first_beat) / period))
    return first_beat + np.arange(count, dtype=np.float64) * period


def build_manual_grid(
    percussive: np.ndarray,
    sr: int,
    hop_length: int,
    bpm: float,
    first_beat: Optional[float] = None,
    duration: Optional[float] = None,
) -> BeatTrackingResult:
    """Построить ручную сетку долей с постоянным темпом.

    Если ``first_beat`` не задан, сетка начинается с первой заметной атаки
    ударной части. Для записи с паузой или затактом время первой доли можно
    передать явно.

    Args:
        percussive: Ударная часть спектрограммы.
        sr: Частота дискретизации.
        hop_length: Шаг STFT.
        bpm: Темп в ударах в минуту.
        first_beat: Время первой доли. ``None`` — определить автоматически.
        duration: Длительность записи. ``None`` — оценить по спектрограмме.

    Returns:
        :class:`BeatTrackingResult` с режимом ``"manual"``.

    Raises:
        ValueError: Если параметры некорректны.
    """
    spectrum = _validate_spectrogram(percussive)
    if duration is None:
        duration = _spectrogram_duration(spectrum, sr=sr, hop_length=hop_length)
    if duration <= 0:
        raise ValueError("duration должна быть положительной")

    if first_beat is None:
        first_beat = detect_first_beat(spectrum, sr=sr, hop_length=hop_length)
    if not 0.0 <= first_beat < duration:
        first_beat = 0.0

    beat_times = build_manual_beat_times(
        bpm=bpm,
        duration=duration,
        first_beat=first_beat,
    )

    envelope = onset_envelope(spectrum, sr=sr, hop_length=hop_length)
    beat_frames = np.rint(beat_times * sr / hop_length).astype(np.int64)
    strengths = _sample_envelope(envelope, beat_frames)

    return BeatTrackingResult(
        bpm=float(bpm),
        beat_times=beat_times,
        beat_strengths=strengths,
        mode="manual",
        confident=True,
        warning=None,
    )


def detect_beats(
    percussive: np.ndarray,
    sr: int,
    hop_length: int,
    start_bpm: float = 100.0,
) -> BeatTrackingResult:
    """Определить темп и доли автоматически по ударной части.

    Используется ``librosa.beat.beat_track``: он оценивает темп по
    onset-функции и расставляет доли динамическим программированием. Если
    результат выглядит ненадёжным, возвращается ровная сетка-запасной вариант
    и предупреждение для интерфейса.

    Args:
        percussive: Ударная часть спектрограммы из задачи 1.
        sr: Частота дискретизации.
        hop_length: Шаг STFT.
        start_bpm: Начальное предположение о темпе.

    Returns:
        :class:`BeatTrackingResult` с режимом ``"auto"``.

    Raises:
        ValueError: Если спектрограмма или параметры некорректны.
    """
    spectrum = _validate_spectrogram(percussive)
    if start_bpm <= 0:
        raise ValueError("start_bpm должен быть положительным")

    envelope = onset_envelope(spectrum, sr=sr, hop_length=hop_length)
    tempo_value, beat_frames = librosa.beat.beat_track(
        onset_envelope=envelope,
        sr=sr,
        hop_length=hop_length,
        start_bpm=start_bpm,
        trim=False,
        units="frames",
    )

    tempo = float(np.atleast_1d(tempo_value)[0]) if np.size(tempo_value) else start_bpm
    beat_frames = np.asarray(beat_frames, dtype=np.int64)
    beat_times = np.asarray(
        librosa.frames_to_time(beat_frames, sr=sr, hop_length=hop_length),
        dtype=np.float64,
    )
    duration = _spectrogram_duration(spectrum, sr=sr, hop_length=hop_length)

    if beat_times.size >= 2:
        warning = _confidence_warning(tempo, beat_times, duration=duration)
        strengths = _sample_envelope(envelope, beat_frames)
        return BeatTrackingResult(
            bpm=tempo,
            beat_times=beat_times,
            beat_strengths=strengths,
            mode="auto",
            confident=warning is None,
            warning=warning,
        )

    first_beat = _first_onset_time(envelope, sr=sr, hop_length=hop_length)
    fallback = _fallback_beat_times(
        tempo=tempo,
        duration=duration,
        first_beat=min(first_beat, max(duration - 1e-6, 0.0)),
    )
    fallback_frames = np.rint(fallback * sr / hop_length).astype(np.int64)
    strengths = _sample_envelope(envelope, fallback_frames)

    return BeatTrackingResult(
        bpm=tempo if MIN_BPM <= tempo <= MAX_BPM else start_bpm,
        beat_times=fallback,
        beat_strengths=strengths,
        mode="auto",
        confident=False,
        warning=(
            "Автоопределение долей не удалось: найдено менее двух долей. "
            "Построена ровная сетка, проверьте BPM вручную."
        ),
    )


def average_chroma_per_beat(
    chroma: np.ndarray,
    times: np.ndarray,
    beat_times: np.ndarray,
    duration: Optional[float] = None,
) -> np.ndarray:
    """Усреднить хроматограмму внутри каждой доли.

    Усреднение склеивает арпеджио и перебор: если внутри доли прозвучали
    C, E и G по отдельности, средняя хрома становится похожа на аккорд
    C-мажор. Каждая доля длится от своего времени до времени следующей доли.

    Args:
        chroma: Хроматограмма ``(12, n_frames)`` из задачи 1.
        times: Времена кадров хроматограммы в секундах.
        beat_times: Времена долей в секундах.
        duration: Длительность записи для последней доли.

    Returns:
        Матрица ``(12, n_beats)`` с усреднённой хромой.

    Raises:
        ValueError: Если размеры матриц не согласованы.
    """
    values = np.asarray(chroma, dtype=np.float64)
    frame_times = np.asarray(times, dtype=np.float64)
    beats = np.asarray(beat_times, dtype=np.float64)

    if values.ndim != 2 or values.shape[0] != 12:
        raise ValueError("chroma должна иметь форму (12, n_frames)")
    if frame_times.ndim != 1 or frame_times.size != values.shape[1]:
        raise ValueError("times должна содержать по времени на каждый кадр chroma")
    if beats.ndim != 1:
        raise ValueError("beat_times должен быть одномерным массивом")
    if beats.size == 0:
        return np.zeros((12, 0), dtype=np.float32)

    beats = np.sort(beats)
    if frame_times.size == 0:
        return np.zeros((12, beats.size), dtype=np.float32)

    if duration is None:
        duration = float(frame_times[-1])
    duration = max(float(duration), float(beats[-1]) + 1e-6)

    edges = np.concatenate([beats, [duration]])
    result = np.zeros((12, beats.size), dtype=np.float64)

    for index in range(beats.size):
        start = edges[index]
        end = edges[index + 1]
        if end <= start:
            end = start + 1e-6

        first_frame = int(np.searchsorted(frame_times, start, side="left"))
        last_frame = int(np.searchsorted(frame_times, end, side="left"))

        if last_frame <= first_frame:
            nearest = min(max(first_frame, 0), frame_times.size - 1)
            result[:, index] = values[:, nearest]
        else:
            first_frame = min(max(first_frame, 0), last_frame - 1)
            last_frame = min(last_frame, values.shape[1])
            result[:, index] = np.mean(values[:, first_frame:last_frame], axis=1)

    return result.astype(np.float32)


def select_bar_offset(
    beat_chords: Sequence[str],
    beats_per_bar: int,
    beat_strengths: Optional[np.ndarray] = None,
) -> int:
    """Выбрать сдвиг первой доли такта.

    Для каждого варианта сдвига проверяется, насколько смены аккордов
    совпадают с сильными долями. Смена аккорда на первой доле такта
    поощряется, смена на слабой доле штрафуется. Сила onset-функции служит
    дополнительным признаком сильной доли.

    Args:
        beat_chords: Названия аккордов по долям (``"N"`` для паузы).
        beats_per_bar: Число долей в такте.
        beat_strengths: Сила onset-функции по долям.

    Returns:
        Индекс первой доли такта от 0 до ``beats_per_bar - 1``.

    Raises:
        ValueError: Если ``beats_per_bar`` не положительное.
    """
    if beats_per_bar <= 0:
        raise ValueError("beats_per_bar должен быть положительным")

    labels = list(beat_chords)
    if not labels:
        return 0

    strengths = np.asarray(beat_strengths, dtype=np.float64) if beat_strengths is not None else np.zeros(len(labels))
    if strengths.size != len(labels):
        strengths = np.zeros(len(labels))
    if strengths.size and np.max(strengths) > 0:
        strengths = strengths / np.max(strengths)

    changes = [
        index
        for index in range(1, len(labels))
        if labels[index] != labels[index - 1]
        and labels[index] != "N"
        and labels[index - 1] != "N"
    ]

    best_offset = 0
    best_score = -np.inf
    for offset in range(beats_per_bar):
        downbeats = np.arange(offset, len(labels), beats_per_bar)
        downbeat_set = set(int(index) for index in downbeats)

        change_score = 0.0
        for change in changes:
            change_score += 1.0 if change in downbeat_set else -0.5

        strength_score = (
            float(np.mean(strengths[downbeats])) if downbeats.size else 0.0
        )

        # Если сдвиг отбрасывает звучащие доли в начале трека, это, скорее
        # всего, затакт. Штрафуем такой вариант, чтобы не терять первую долю.
        leading_beats = min(offset, len(labels))
        pickup_penalty = sum(
            1.0 for index in range(leading_beats) if labels[index] != "N"
        )

        score = change_score + 0.25 * strength_score - pickup_penalty

        if score > best_score + 1e-12:
            best_score = score
            best_offset = offset

    return int(best_offset)


def group_beats_into_bars(
    beat_times: np.ndarray,
    beats_per_bar: int,
    offset: int = 0,
    duration: Optional[float] = None,
) -> list[Bar]:
    """Сгруппировать доли в такты по заданному размеру.

    ``offset`` задаёт, какая доля считается первой долей такта. Это нужно,
    потому что доли можно найти точно, а начало такта — нет. Сдвиг выбирается
    функцией :func:`select_bar_offset` или вручную.

    Args:
        beat_times: Времена долей в секундах.
        beats_per_bar: Число долей в такте.
        offset: Индекс первой доли такта (0..``beats_per_bar - 1``).
        duration: Длительность записи для закрытия последнего такта.

    Returns:
        Список тактов :class:`Bar`.

    Raises:
        ValueError: Если параметры некорректны.
    """
    if beats_per_bar <= 0:
        raise ValueError("beats_per_bar должен быть положительным")

    beats = np.asarray(beat_times, dtype=np.float64)
    if beats.ndim != 1:
        raise ValueError("beat_times должен быть одномерным массивом")
    if beats.size == 0:
        return []
    if not 0 <= offset < beats_per_bar:
        raise ValueError("offset должен быть от 0 до beats_per_bar - 1")

    beats = np.sort(beats)
    if duration is None:
        if beats.size >= 2:
            median_interval = float(np.median(np.diff(beats)))
        else:
            median_interval = 0.5
        duration = float(beats[-1] + median_interval)
    duration = max(float(duration), float(beats[-1]) + 1e-6)

    bars: list[Bar] = []
    start_index = int(offset)
    number = 1

    while start_index < beats.size:
        end_index = min(start_index + beats_per_bar, beats.size)
        start = float(beats[start_index])
        if end_index < beats.size:
            end = float(beats[end_index])
        else:
            end = duration

        bars.append(
            Bar(
                number=number,
                start=start,
                end=max(end, start + 1e-6),
                beat_start=start_index,
                beat_end=end_index,
                beat_times=beats[start_index:end_index].copy(),
            )
        )
        number += 1
        start_index = end_index

    return bars
