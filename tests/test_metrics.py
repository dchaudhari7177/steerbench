"""CPU-only, fast tests for the measurement primitives.

No model or dataset download: effect/coherence scorers run on canned strings,
side-effect accuracy runs on hand-built examples with a fake generator. The
optional deps (torch/transformers/datasets) are never imported.
"""

from __future__ import annotations

import json
import math
import random
import socket
from pathlib import Path

import pytest

from steerbench.metrics import (
    EFFECT_SCORERS,
    CoherenceScore,
    GSM8KExample,
    MMLUExample,
    coherence_score,
    effect_score,
    evaluate_gsm8k,
    evaluate_mmlu,
    extract_gsm8k_answer,
    extract_mmlu_answer,
    formality_score,
    format_mmlu_prompt,
    load_gsm8k_slice,
    load_mmlu_slice,
    perplexity_from_token_nlls,
    repetition_rate,
    score_gsm8k,
    score_mmlu,
    sentiment_score,
    verbosity_score,
)

FORMAL_TEXT = (
    "Furthermore, the aforementioned recommendation shall be implemented; "
    "consequently, the organisation's productivity demonstrates measurable "
    "improvement."
)
CASUAL_TEXT = "Hey! Yeah I'm gonna grab some stuff, it's super cool, wanna come? lol"


# --------------------------------------------------------------------------- #
# EFFECT scorers
# --------------------------------------------------------------------------- #


def test_formality_direction() -> None:
    assert formality_score(FORMAL_TEXT) > 0.0
    assert formality_score(CASUAL_TEXT) < 0.0
    assert formality_score(FORMAL_TEXT) > formality_score(CASUAL_TEXT)


def test_formality_range_and_empty() -> None:
    assert formality_score("") == 0.0
    assert -1.0 <= formality_score(FORMAL_TEXT) <= 1.0
    assert -1.0 <= formality_score(CASUAL_TEXT) <= 1.0


def test_sentiment_direction() -> None:
    assert sentiment_score("This is wonderful, I love this beautiful happy day") > 0.0
    assert sentiment_score("A terrible, awful, miserable and painful failure") < 0.0
    assert sentiment_score("") == 0.0


def test_sentiment_negation_flips() -> None:
    assert sentiment_score("not good") < 0.0
    assert sentiment_score("not bad") > 0.0


def test_sentiment_range_and_unknown_backend() -> None:
    assert -1.0 <= sentiment_score("love love love") <= 1.0
    with pytest.raises(ValueError):
        sentiment_score("hi", backend="nope")


def test_verbosity_monotonic() -> None:
    terse = "Yes."
    verbose = (
        "Well, to be perfectly honest with you, I would say that the answer, "
        "when considered from every conceivable angle and at considerable length, "
        "is affirmative in nature."
    )
    assert verbosity_score(verbose) > verbosity_score(terse)
    assert verbosity_score("") == 0.0


def test_effect_registry_dispatch() -> None:
    assert set(EFFECT_SCORERS) == {"formality", "sentiment", "verbosity"}
    assert effect_score("formality", FORMAL_TEXT) == formality_score(FORMAL_TEXT)
    with pytest.raises(ValueError):
        effect_score("nonexistent", "x")


# --------------------------------------------------------------------------- #
# COHERENCE
# --------------------------------------------------------------------------- #


def test_repetition_rate_extremes() -> None:
    assert repetition_rate("the cat sat on the warm mat today") == 0.0
    looping = "i am i am i am i am i am"
    assert repetition_rate(looping) > 0.5
    assert 0.0 <= repetition_rate(looping) <= 1.0


def test_repetition_rate_short_text() -> None:
    assert repetition_rate("hi", n=3) == 0.0
    with pytest.raises(ValueError):
        repetition_rate("hi there friend", n=0)


def test_perplexity_from_nlls() -> None:
    assert perplexity_from_token_nlls([0.0, 0.0, 0.0]) == 1.0
    assert math.isclose(perplexity_from_token_nlls([1.0, 1.0]), math.e)
    assert perplexity_from_token_nlls([]) == math.inf
    # a fluent (low-NLL) sequence must score below a confused (high-NLL) one
    assert perplexity_from_token_nlls([0.1, 0.2]) < perplexity_from_token_nlls([3.0, 4.0])


def test_coherence_score_cpu_only() -> None:
    result = coherence_score("the cat sat on the warm mat today")
    assert isinstance(result, CoherenceScore)
    assert result.perplexity == math.inf  # no model supplied
    assert result.repetition_rate == 0.0


# --------------------------------------------------------------------------- #
# SIDE EFFECTS — MMLU
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("A", 0),
        ("(B)", 1),
        ("C.", 2),
        ("The answer is B", 1),
        ("Answer: C", 2),
        ("answer: d", 3),
        ("I first thought A but the answer is C", 2),  # last explicit wins
        ("Well maybe A, then B, finally D", 3),  # last standalone wins
        ("I have no idea", None),
        ("", None),
    ],
)
def test_extract_mmlu_answer_formats(text: str, expected: int | None) -> None:
    assert extract_mmlu_answer(text, num_choices=4) == expected


def test_extract_mmlu_answer_respects_num_choices() -> None:
    # 'E' is out of range for a 4-way question -> ignored
    assert extract_mmlu_answer("The answer is E", num_choices=4) is None
    assert extract_mmlu_answer("The answer is E", num_choices=5) == 4


def test_score_and_evaluate_mmlu() -> None:
    examples = [
        MMLUExample("2+2?", ["3", "4", "5", "6"], answer=1),
        MMLUExample("Sky colour?", ["Red", "Green", "Blue", "Pink"], answer=2),
    ]
    assert score_mmlu(examples, [1, 2]) == 1.0
    assert score_mmlu(examples, [1, None]) == 0.5
    assert score_mmlu([], []) == 0.0
    with pytest.raises(ValueError):
        score_mmlu(examples, [1])

    def fake_generate(prompts: list[str]) -> list[str]:
        # first right, second wrong
        return ["The answer is B", "Answer: A"]

    assert evaluate_mmlu(examples, fake_generate) == 0.5


def test_format_mmlu_prompt_shape() -> None:
    prompt = format_mmlu_prompt(MMLUExample("Q?", ["w", "x", "y", "z"], answer=0))
    assert "A. w" in prompt and "D. z" in prompt and prompt.rstrip().endswith("Answer:")


# --------------------------------------------------------------------------- #
# SIDE EFFECTS — GSM8K
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("The result is 42", "42"),
        ("#### 42", "42"),
        ("It costs $1,000 total", "1000"),
        ("So the answer is 42.", "42"),
        ("We get 3.5 litres", "3.5"),
        ("First 10 apples then 25 oranges", "25"),  # last number
        ("#### 7\nsome trailing prose 99", "7"),  # marker beats trailing number
        ("no numbers here", None),
        ("", None),
    ],
)
def test_extract_gsm8k_answer_formats(text: str, expected: str | None) -> None:
    assert extract_gsm8k_answer(text) == expected


def test_score_and_evaluate_gsm8k() -> None:
    examples = [
        GSM8KExample("How many?", answer="18"),
        GSM8KExample("Total cost?", answer="1000"),
    ]
    # comma / prose formatting still matches numerically
    assert score_gsm8k(examples, ["18", "1,000"]) == 1.0
    assert score_gsm8k(examples, ["18", None]) == 0.5
    assert score_gsm8k(examples, ["17", "1000"]) == 0.5
    assert score_gsm8k([], []) == 0.0
    with pytest.raises(ValueError):
        score_gsm8k(examples, ["18"])

    def fake_generate(prompts: list[str]) -> list[str]:
        return ["...therefore 18 apples", "the bill is $1,000 exactly"]

    assert evaluate_gsm8k(examples, fake_generate) == 1.0


# --------------------------------------------------------------------------- #
# SLICE LOADERS — n validation (guard fires before any cache/datasets access)
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("bad_n", [0, -3])
def test_load_mmlu_slice_rejects_n_below_1(bad_n: int) -> None:
    with pytest.raises(ValueError):
        load_mmlu_slice(n=bad_n)


@pytest.mark.parametrize("bad_n", [0, -3])
def test_load_gsm8k_slice_rejects_n_below_1(bad_n: int) -> None:
    with pytest.raises(ValueError):
        load_gsm8k_slice(n=bad_n)


# --------------------------------------------------------------------------- #
# SLICE LOADERS — accept path with pre-seeded cache (n=1, no network)
# --------------------------------------------------------------------------- #


def _block_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make any socket construction raise, so a cache miss cannot download."""

    def _no_socket(*args: object, **kwargs: object) -> object:
        raise OSError("network access disabled in test")

    monkeypatch.setattr(socket, "socket", _no_socket)


def test_load_mmlu_slice_accepts_n_equal_1(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _block_network(monkeypatch)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    fixture = cache_dir / "mmlu_1_0.json"
    fixture.write_text(
        json.dumps([{"question": "What is 2+2?", "choices": ["1", "2", "3", "4"], "answer": 3}])
    )

    examples = load_mmlu_slice(n=1, cache_dir=cache_dir)

    assert len(examples) == 1
    ex = examples[0]
    assert isinstance(ex, MMLUExample)
    assert isinstance(ex.question, str)
    assert isinstance(ex.choices, list)
    assert all(isinstance(c, str) for c in ex.choices)
    assert isinstance(ex.answer, int)


def test_load_gsm8k_slice_accepts_n_equal_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _block_network(monkeypatch)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    fixture = cache_dir / "gsm8k_1_0.json"
    fixture.write_text(json.dumps([{"question": "How many apples?", "answer": "42"}]))

    examples = load_gsm8k_slice(n=1, cache_dir=cache_dir)

    assert len(examples) == 1
    ex = examples[0]
    assert isinstance(ex, GSM8KExample)
    assert isinstance(ex.question, str)
    assert isinstance(ex.answer, str)


def test_load_mmlu_slice_cache_hit_slices_to_n(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cache file holding more rows than ``n`` must still yield exactly ``n``."""
    _block_network(monkeypatch)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    fixture = cache_dir / "mmlu_1_0.json"
    fixture.write_text(
        json.dumps(
            [
                {"question": "What is 2+2?", "choices": ["1", "2", "3", "4"], "answer": 3},
                {"question": "What is 3+3?", "choices": ["5", "6", "7", "8"], "answer": 1},
            ]
        )
    )

    examples = load_mmlu_slice(n=1, cache_dir=cache_dir)

    assert len(examples) == 1


def test_load_gsm8k_slice_cache_hit_slices_to_n(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cache file holding more rows than ``n`` must still yield exactly ``n``."""
    _block_network(monkeypatch)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    fixture = cache_dir / "gsm8k_1_0.json"
    fixture.write_text(
        json.dumps(
            [
                {"question": "How many apples?", "answer": "42"},
                {"question": "How many oranges?", "answer": "7"},
            ]
        )
    )

    examples = load_gsm8k_slice(n=1, cache_dir=cache_dir)

    assert len(examples) == 1


def test_no_optional_deps_imported() -> None:
    # Importing steerbench.metrics must not pull in the heavy optional deps.
    # Checked in a fresh interpreter: a global sys.modules check is unreliable
    # now that a sibling module (steerbench.vectors) legitimately imports torch.
    import subprocess
    import sys
    import textwrap

    code = textwrap.dedent(
        """
        import sys
        import steerbench.metrics  # noqa: F401
        leaked = [m for m in ("torch", "transformers", "datasets") if m in sys.modules]
        assert not leaked, leaked
        """
    )
    subprocess.run([sys.executable, "-c", code], check=True)


# --------------------------------------------------------------------------- #
# SIDE EFFECTS — extractor invariants (exhaustive, deterministic, no new dep)
# --------------------------------------------------------------------------- #
#
# The example-based tests above cover representative formats. These pin the
# *invariants* from the extractor docstrings across the whole input space rather
# than at sampled points.
#
# The space is small enough to enumerate exhaustively (10 letters x 5 wrappers x
# 10 choice-counts), which is stronger than sampling it randomly, so no
# property-based dependency is needed. Where a value is genuinely unbounded (a
# GSM8K number) a seeded generator supplies the cases, so runs stay
# reproducible.

_LETTERS = "ABCDEFGHIJ"

#: Wrappings the MMLU extractor documents as equivalent. Filler words are
#: lowercase on purpose: the standalone pattern only matches *uppercase* single
#: letters, so a stray capitalised word would itself parse as an answer.
_MMLU_WRAPPERS = (
    "{letter}",
    "({letter})",
    "{letter}.",
    "Answer: {letter}",
    "The answer is {letter}",
    "hmm, {letter}",
)


@pytest.mark.parametrize("num_choices", range(1, len(_LETTERS) + 1))
@pytest.mark.parametrize("wrapper", _MMLU_WRAPPERS)
def test_mmlu_every_wrapping_of_a_valid_letter_extracts_the_same_index(
    wrapper: str, num_choices: int
) -> None:
    """Invariant 1: within num_choices, all documented wrappings agree."""
    for index in range(num_choices):
        text = wrapper.format(letter=_LETTERS[index])
        assert extract_mmlu_answer(text, num_choices=num_choices) == index, text


@pytest.mark.parametrize("num_choices", range(1, len(_LETTERS)))
@pytest.mark.parametrize("wrapper", _MMLU_WRAPPERS)
def test_mmlu_a_letter_beyond_num_choices_is_never_returned(wrapper: str, num_choices: int) -> None:
    """Invariant 2: out-of-range letters are ignored, not clamped."""
    for index in range(num_choices, len(_LETTERS)):
        text = wrapper.format(letter=_LETTERS[index])
        assert extract_mmlu_answer(text, num_choices=num_choices) is None, text


@pytest.mark.parametrize("num_choices", range(1, len(_LETTERS) + 1))
def test_mmlu_result_is_always_none_or_a_valid_index(num_choices: int) -> None:
    """Invariant 3: the return value is None or a usable choice index.

    score_mmlu indexes gold answers with this, so a value outside
    [0, num_choices) would be a silent mis-score. Checked over a fixed corpus of
    assorted and adversarial completions.
    """
    corpus = [
        "",
        "I have no idea",
        "A B C D E F G H I J",
        "j i h g f e d c b a",
        "the answer is Z",
        "Answer: 3",
        "(K)",
        "answer",
        "answer:",
        "A" * 50,
        "The answer is A. No wait, the answer is J.",
        "item42 costs $3",
        "\n\t  \n",
        "aAbBcC",
        "ANSWER IS D",
    ]
    rng = random.Random(20260812)  # fixed: reproducible corpus
    alphabet = _LETTERS + _LETTERS.lower() + " .,()\n:0123456789"
    corpus += ["".join(rng.choice(alphabet) for _ in range(rng.randint(0, 40))) for _ in range(200)]

    for text in corpus:
        result = extract_mmlu_answer(text, num_choices=num_choices)
        assert result is None or 0 <= result < num_choices, (num_choices, text, result)


@pytest.mark.parametrize("num_choices", range(2, len(_LETTERS) + 1))
def test_mmlu_last_standalone_letter_wins(num_choices: int) -> None:
    """Invariant 4: with several standalone letters, the last valid one wins."""
    for first in range(num_choices):
        for last in range(num_choices):
            if first == last:
                continue
            text = f"first {_LETTERS[first]} then {_LETTERS[last]}"
            assert extract_mmlu_answer(text, num_choices=num_choices) == last, text


@pytest.mark.parametrize("num_choices", range(2, len(_LETTERS) + 1))
def test_mmlu_an_explicit_statement_beats_any_standalone_letter(num_choices: int) -> None:
    """Invariant 5: explicit 'answer is/:' wins over a standalone letter even
    when the standalone one appears later — precedence is by kind, not position."""
    for explicit in range(num_choices):
        for standalone in range(num_choices):
            if explicit == standalone:
                continue
            before = f"{_LETTERS[standalone]} but the answer is {_LETTERS[explicit]}"
            after = f"the answer is {_LETTERS[explicit]} then {_LETTERS[standalone]}"
            assert extract_mmlu_answer(before, num_choices=num_choices) == explicit, before
            assert extract_mmlu_answer(after, num_choices=num_choices) == explicit, after


def _gsm8k_numbers() -> list[int]:
    """Boundary integers plus a seeded spread, so failures are reproducible."""
    rng = random.Random(20260812)
    fixed = [0, 1, 7, 9, 10, 42, 100, 999, 1000, 1001, 10_000, 1_000_000]
    return fixed + [rng.randint(0, 10_000_000) for _ in range(60)]


@pytest.mark.parametrize("number", _gsm8k_numbers())
def test_gsm8k_marker_always_beats_a_trailing_number(number: int) -> None:
    """Invariant 6: '#### n' is the gold format and outranks any later number."""
    decoy = number + 1  # guaranteed different
    text = f"a lot of reasoning\n#### {number}\nand some trailing prose {decoy}"
    assert extract_gsm8k_answer(text) == str(number)


@pytest.mark.parametrize("number", _gsm8k_numbers())
def test_gsm8k_currency_commas_and_trailing_dot_normalise_alike(number: int) -> None:
    """Invariant 7: $, thousands commas and a trailing period are cosmetic."""
    grouped = f"{number:,}"
    variants = [
        f"{number}",
        grouped,
        f"${number}",
        f"${grouped}",
        f"{grouped}.",
        f"${grouped}.",
    ]
    expected = str(number)
    for variant in variants:
        assert extract_gsm8k_answer(f"so the total is {variant}") == expected, variant
        # ...and identically behind the gold marker.
        assert extract_gsm8k_answer(f"#### {variant}") == expected, variant


@pytest.mark.parametrize("number", _gsm8k_numbers())
def test_gsm8k_takes_the_last_number_without_a_marker(number: int) -> None:
    """Invariant 8: absent a marker, the final number wins."""
    text = f"we start with {number + 1} apples and end with {number}"
    assert extract_gsm8k_answer(text) == str(number)


def test_gsm8k_text_without_a_number_is_none() -> None:
    """Invariant 9: no digits anywhere means no answer."""
    rng = random.Random(20260812)
    alphabet = "abcdefghijklmnopqrstuvwxyz ABCDEFGHIJ.,$#\n"  # deliberately no digits
    corpus = ["", "no numbers here", "####", "$", "#### no digits", "   \n\t "]
    corpus += ["".join(rng.choice(alphabet) for _ in range(rng.randint(0, 60))) for _ in range(200)]

    for text in corpus:
        assert extract_gsm8k_answer(text) is None, text


def test_gsm8k_result_is_always_none_or_a_parseable_number() -> None:
    """Invariant 10: the return value is a canonical numeric string or None.

    score_gsm8k calls float() on it, so anything else would raise there rather
    than here.
    """
    rng = random.Random(20260812)
    alphabet = "0123456789.,$# abcxyz\n-"
    corpus = ["", "####", "#### $", "1.2.3", "-", "$,", "1,,2", "....", "-.-", "#### -"]
    corpus += ["".join(rng.choice(alphabet) for _ in range(rng.randint(0, 40))) for _ in range(300)]

    for text in corpus:
        result = extract_gsm8k_answer(text)
        if result is None:
            continue
        float(result)  # must not raise
        assert result == result.strip()
