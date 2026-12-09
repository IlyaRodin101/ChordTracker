"""Тесты сглаживания аккордов по долям (задача 3)."""

from typing import Optional

import pytest

from core.chord_matcher import (
    DEFAULT_SMOOTH_MARGIN,
    NO_CHORD,
    BeatChord,
    smooth_beat_chords,
)


def make_beats(
    chords: list[str],
    scores: Optional[list[float]] = None,
) -> list[BeatChord]:
    """Собрать список аккордов по долям для тестов.

    Args:
        chords: Названия аккордов по долям.
        scores: Уверенность каждой доли. ``None`` — все доли уверены
            одинаково.

    Returns:
        Список :class:`BeatChord` с ровными временными границами.
    """
    if scores is None:
        scores = [1.0] * len(chords)

    return [
        BeatChord(
            beat_index=index,
            start=0.5 * index,
            end=0.5 * (index + 1),
            chord=chord,
            score=score,
        )
        for index, (chord, score) in enumerate(zip(chords, scores))
    ]


def test_empty_input_returns_empty_list():
    """Пустой вход даёт пустой выход."""
    assert smooth_beat_chords([]) == []


def test_isolated_chord_on_weak_beat_is_removed():
    """Одиночный выброс на слабой доле заменяется соседним аккордом."""
    beats = make_beats(["C", "C", "G", "C"])
    smoothed = smooth_beat_chords(beats, beats_per_bar=4, bar_offset=0)
    assert [beat.chord for beat in smoothed] == ["C", "C", "C", "C"]


def test_chord_change_on_downbeat_is_kept():
    """Смена аккорда на первой доле такта не сглаживается."""
    beats = make_beats(["C", "C", "C", "C", "G", "G", "G", "G"])
    smoothed = smooth_beat_chords(beats, beats_per_bar=4, bar_offset=0)
    assert [beat.chord for beat in smoothed] == ["C", "C", "C", "C", "G", "G", "G", "G"]


def test_supported_weak_beat_change_is_kept():
    """Смена на слабой доле сохраняется, если её поддерживают соседи."""
    beats = make_beats(["C", "G", "G", "G"])
    smoothed = smooth_beat_chords(beats, beats_per_bar=4, bar_offset=0)
    assert [beat.chord for beat in smoothed] == ["C", "G", "G", "G"]


def test_silence_is_not_smoothed_through():
    """Пауза не заменяется и не пропускает голоса соседей через себя."""
    beats = make_beats(["C", NO_CHORD, "C"])
    smoothed = smooth_beat_chords(beats, beats_per_bar=4, bar_offset=0, window=2)
    assert [beat.chord for beat in smoothed] == ["C", NO_CHORD, "C"]


def test_times_and_scores_are_preserved():
    """Сглаживание меняет только название аккорда."""
    beats = make_beats(["C", "C", "G", "C"], scores=[1.0, 1.0, 0.7, 1.0])
    smoothed = smooth_beat_chords(beats, beats_per_bar=4, bar_offset=0)

    for original, result in zip(beats, smoothed):
        assert result.beat_index == original.beat_index
        assert result.start == original.start
        assert result.end == original.end
        assert result.score == original.score


def test_bar_offset_changes_downbeat_rule():
    """Смена, слабая при одном сдвиге, принимается на сильной доле при другом."""
    beats = make_beats(["C", "G", NO_CHORD], scores=[0.9, 0.7, 1.0])

    weak = smooth_beat_chords(beats, beats_per_bar=2, bar_offset=0)
    strong = smooth_beat_chords(beats, beats_per_bar=2, bar_offset=1)

    assert [beat.chord for beat in weak] == ["C", "G", NO_CHORD]
    assert [beat.chord for beat in strong] == ["C", "C", NO_CHORD]


def test_weak_margin_controls_smoothing():
    """Меньший запас голосов разрешает смену на слабой доле."""
    beats = make_beats(["C", "G", NO_CHORD], scores=[0.9, 0.7, 1.0])

    strict = smooth_beat_chords(
        beats,
        beats_per_bar=2,
        bar_offset=0,
        weak_margin=0.35,
    )
    loose = smooth_beat_chords(
        beats,
        beats_per_bar=2,
        bar_offset=0,
        weak_margin=0.1,
    )

    assert [beat.chord for beat in strict] == ["C", "G", NO_CHORD]
    assert [beat.chord for beat in loose] == ["C", "C", NO_CHORD]


def test_suspended_neighbor_of_same_root_is_collapsed():
    """Gsus4 рядом с G становится G."""
    beats = make_beats(["C", "C", "Gsus4", "G"])
    smoothed = smooth_beat_chords(beats, beats_per_bar=4, bar_offset=0)
    assert [beat.chord for beat in smoothed] == ["C", "C", "G", "G"]


def test_sus2_neighbor_of_same_root_is_collapsed():
    """Csus2 рядом с C становится C."""
    beats = make_beats(["C", "Csus2"])
    smoothed = smooth_beat_chords(beats, beats_per_bar=4, bar_offset=0)
    assert [beat.chord for beat in smoothed] == ["C", "C"]


def test_suspended_run_without_plain_chord_is_kept():
    """Если обычного варианта нет, sus-аккорд считается настоящим."""
    beats = make_beats(["Dsus4", "Dsus4", "Dsus4", "Dsus4"])
    smoothed = smooth_beat_chords(beats, beats_per_bar=4, bar_offset=0)
    assert [beat.chord for beat in smoothed] == ["Dsus4", "Dsus4", "Dsus4", "Dsus4"]


def test_suspended_chords_with_different_roots_are_kept():
    """Sus-аккорды с разными корнями не склеиваются."""
    beats = make_beats(["Csus4", "Gsus2"])
    smoothed = smooth_beat_chords(beats, beats_per_bar=4, bar_offset=0)
    assert [beat.chord for beat in smoothed] == ["Csus4", "Gsus2"]


def test_default_margin_is_used():
    """Значение запаса по умолчанию остаётся положительным."""
    assert DEFAULT_SMOOTH_MARGIN > 0


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"beats_per_bar": 0}, "beats_per_bar"),
        ({"bar_offset": 4}, "bar_offset"),
        ({"window": 0}, "window"),
        ({"downbeat_margin": -0.1}, "downbeat_margin"),
        ({"weak_margin": -0.1}, "weak_margin"),
    ],
)
def test_invalid_parameters_raise(kwargs, message):
    """Некорректные параметры сглаживания дают ``ValueError``."""
    with pytest.raises(ValueError, match=message):
        smooth_beat_chords(make_beats(["C"]), **kwargs)
