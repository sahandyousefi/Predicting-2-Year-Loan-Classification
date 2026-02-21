import numpy as np
import pytest

from credit_risk.llm.extraction import numbers_in
from credit_risk.llm.noise import (
    NEIGHBOURS,
    NOISES,
    extraction_noise_curve,
    notice_noise_curve,
    ocr,
    truncate,
    typo,
)

TEXT = "I am 34 years old and earn $4,200 a month. My cards are about 45% used."


@pytest.mark.parametrize("kind", list(NOISES))
def test_zero_rate_is_identity(kind):
    assert NOISES[kind](TEXT, 0.0, np.random.default_rng(0)) == TEXT


def test_noise_is_reproducible():
    a = typo(TEXT, 0.2, np.random.default_rng(5))
    b = typo(TEXT, 0.2, np.random.default_rng(5))
    assert a == b != TEXT


def test_typo_leaves_digits_alone():
    noisy = typo(TEXT, 1.0, np.random.default_rng(1))
    assert [c for c in noisy if c.isdigit()] == [c for c in TEXT if c.isdigit()]


def test_keyboard_neighbours_are_adjacent():
    assert set(NEIGHBOURS["s"]) == set("adwezx")
    assert "p" not in NEIGHBOURS["a"]


def test_ocr_at_full_rate_corrupts_numbers():
    noisy = ocr("earn 1,500 a month", 1.0, np.random.default_rng(0))
    assert noisy != "earn 1,500 a month"
    assert "rn" in ocr("rn", 0.0, np.random.default_rng(0))
    assert ocr("modern", 1.0, np.random.default_rng(0)).count("rn") >= 1


def test_ocr_can_change_a_parsed_value():
    noisy = ocr("$4,200", 1.0, np.random.default_rng(0))
    assert numbers_in(noisy) != numbers_in("$4,200")


def test_truncation_keeps_prefix():
    out = truncate(TEXT, 0.5, np.random.default_rng(0))
    assert TEXT.startswith(out) and len(out) == round(len(TEXT) / 2)


@pytest.fixture(scope="module")
def extraction_curve():
    return extraction_noise_curve(rates=(0.0, 0.1), n=60)


def test_extraction_accuracy_falls_with_noise(extraction_curve):
    for kind, group in extraction_curve.groupby("noise"):
        acc = group.sort_values("rate")["field_accuracy"].to_numpy()
        assert acc[1] < acc[0], kind


def test_clean_rate_is_the_same_for_every_kind(extraction_curve):
    clean = extraction_curve[extraction_curve["rate"] == 0]
    assert clean["field_accuracy"].nunique() == 1
    assert (clean["wrong_accepted"] == 0).all()


def test_ocr_lets_wrong_values_through_the_quote_check(extraction_curve):
    noisy = extraction_curve.query("noise == 'ocr' and rate == 0.1")
    assert noisy["wrong_accepted"].iloc[0] > 0


def test_notice_false_rejection_rises_with_typos():
    curve = notice_noise_curve(rates=(0.0, 0.1), kinds=("typo",), repeats=5)
    assert curve["false_rejection"].iloc[0] == 0
    assert curve["false_rejection"].iloc[1] > 0.1
