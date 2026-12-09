"""Тесты шаблонов аккордов и классификации (задача 3)."""

import numpy as np
import pytest

from core.chord_matcher import (
    NO_CHORD,
    build_chord_templates,
    classify_beats,
    classify_chroma,
)


@pytest.fixture(scope="module")
def basic_templates():
    """Шаблоны базового режима."""
    return build_chord_templates(mode="basic")


@pytest.fixture(scope="module")
def extended_templates():
    """Шаблоны расширенного режима."""
    return build_chord_templates(mode="extended")


def chroma_from_notes(notes: list[int]) -> np.ndarray:
    """Собрать вектор хромы из списка классов высоты тона.

    Args:
        notes: Классы высоты тона (0 — C, 1 — C#, ..., 11 — B).

    Returns:
        Вектор длины 12 с единицами в указанных позициях.
    """
    vector = np.zeros(12, dtype=np.float64)
    vector[notes] = 1.0
    return vector


def bass_from_note(note: int) -> np.ndarray:
    """Собрать басовый вектор с одной сильной нотой.

    Args:
        note: Класс высоты тона басовой ноты (0–11).

    Returns:
        Вектор длины 12 с единицей в позиции ``note``.
    """
    vector = np.zeros(12, dtype=np.float64)
    vector[note] = 1.0
    return vector


def test_basic_template_count(basic_templates):
    """В базовом режиме 24 трезвучия и N."""
    assert len(basic_templates) == 25


def test_extended_template_count(extended_templates):
    """В расширенном режиме 99 аккордов и N."""
    assert len(extended_templates) == 100
    assert sum(t.name == NO_CHORD for t in extended_templates) == 1


def test_extended_quality_names(extended_templates):
    """Новые качества присутствуют в наборе."""
    names = {t.name for t in extended_templates}
    expected = {"C7", "Cmaj7", "Cm7", "Cm7b5", "Cdim7", "Csus2", "Csus4"}
    assert expected <= names


def test_sus2_and_sus4_are_both_kept(extended_templates):
    """Csus2 и Gsus4 — разные аккорды, хотя наборы нот совпадают."""
    names = {t.name for t in extended_templates}
    assert "Csus2" in names
    assert "Gsus4" in names
    assert sum(name.endswith("sus2") for name in names) == 12
    assert sum(name.endswith("sus4") for name in names) == 12


def test_dim7_is_deduplicated(extended_templates):
    """У dim7 остаётся 3 различимых варианта."""
    names = sorted(t.name for t in extended_templates if t.name.endswith("dim7"))
    assert names == ["C#dim7", "Cdim7", "Ddim7"]


def test_silence_returns_no_chord(extended_templates):
    """Нулевая хрома даёт N."""
    chord, score = classify_chroma(np.zeros(12), extended_templates)
    assert chord == NO_CHORD
    assert score == 0.0


@pytest.mark.parametrize(
    ("bass_note", "expected"),
    [(0, "C"), (9, "Am7")],
)
def test_bass_disambiguates_c_and_am7(extended_templates, bass_note, expected):
    """Бас выбирает между C и Am7 при общих нотах."""
    chroma = chroma_from_notes([0, 4, 7, 9])
    chord, _ = classify_chroma(
        chroma,
        extended_templates,
        bass_from_note(bass_note),
        bass_weight=0.3,
    )
    assert chord == expected


@pytest.mark.parametrize(
    ("bass_note", "expected"),
    [(0, "Cmaj7"), (4, "Em")],
)
def test_bass_disambiguates_cmaj7_and_em(extended_templates, bass_note, expected):
    """Бас выбирает между Cmaj7 и Em."""
    chroma = chroma_from_notes([0, 4, 7, 11])
    chord, _ = classify_chroma(
        chroma,
        extended_templates,
        bass_from_note(bass_note),
        bass_weight=0.3,
    )
    assert chord == expected


def test_bass_weight_zero_does_not_change_result(extended_templates):
    """При нулевом весе бас не влияет."""
    chroma = chroma_from_notes([0, 4, 7, 9])
    without_bass = classify_chroma(chroma, extended_templates)
    with_zero = classify_chroma(
        chroma,
        extended_templates,
        bass_from_note(0),
        bass_weight=0.0,
    )
    assert without_bass == with_zero


def test_inversion_keeps_chord(extended_templates):
    """C/G не должен превращаться в G."""
    chroma = chroma_from_notes([0, 4, 7])
    chord, _ = classify_chroma(
        chroma,
        extended_templates,
        bass_from_note(7),
        bass_weight=0.2,
    )
    assert chord == "C"


def test_classify_beats_uses_bass(extended_templates):
    """Бас должен влиять на аккорды внутри classify_beats."""
    beat_chroma = np.stack(
        [
            chroma_from_notes([0, 4, 7, 9]),
            chroma_from_notes([0, 4, 7, 9]),
        ],
        axis=1,
    )
    beat_bass = np.stack(
        [bass_from_note(0), bass_from_note(9)],
        axis=1,
    )

    beats = classify_beats(
        beat_chroma,
        np.array([0.0, 0.5]),
        extended_templates,
        beat_bass=beat_bass,
        bass_weight=0.3,
    )

    assert [beat.chord for beat in beats] == ["C", "Am7"]


def test_passing_fourth_does_not_turn_major_into_sus4(extended_templates):
    """Проходящая кварта не должна превращать C в Csus4."""
    chroma = chroma_from_notes([0, 4, 5, 7])
    chord, _ = classify_chroma(chroma, extended_templates)
    assert chord == "C"


def test_pure_sus4_is_still_recognized(extended_templates):
    """Настоящий sus4 остаётся sus4, несмотря на штраф."""
    chroma = chroma_from_notes([0, 5, 7])
    chord, _ = classify_chroma(chroma, extended_templates)
    assert chord == "Csus4"


def test_negative_bass_weight_raises(extended_templates):
    """Отрицательный вес баса — ошибка."""
    with pytest.raises(ValueError):
        classify_chroma(
            chroma_from_notes([0, 4, 7]),
            extended_templates,
            bass_from_note(0),
            bass_weight=-0.1,
        )