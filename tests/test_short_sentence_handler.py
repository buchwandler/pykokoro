"""Tests for pykokoro.short_sentence_handler module."""

from types import SimpleNamespace

import pytest

from pykokoro.short_sentence_handler import (
    PhraseResolveMode,
    RandomizedPhraseResolveMode,
    ShortSentenceConfig,
    _build_timing_tokens,
    _phrase_choices,
    _select_phrase_template,
    _terminal_form,
    apply_short_sentence_mode,
    is_segment_empty,
    is_segment_short,
    phonemize_short_sentence_phrase,
)
from pykokoro.short_sentence_phrases import (
    ShortSentencePhraseSet,
    resolve_short_sentence_phrase_language,
)
from pykokoro.synthesis_types import LinguisticToken
from pykokoro.types import PhonemeSegment


def test_phrase_cutters_default_to_timestamp_adaptive_with_compatibility_option() -> None:
    assert PhraseResolveMode().cutter == "timestamp-adaptive"
    assert RandomizedPhraseResolveMode().cutter == "timestamp-adaptive"
    assert PhraseResolveMode(cutter="energy-valley").cutter == "energy-valley"
    assert RandomizedPhraseResolveMode(cutter="energy-valley").cutter == "energy-valley"


def test_randomized_templates_match_terminal_punctuation() -> None:
    mode = RandomizedPhraseResolveMode()
    expected = {
        "Hello.": mode.end_phrases,
        "Why?": mode.question_phrases,
        "Stop!": mode.exclamation_phrases,
        "Wait…": mode.ellipsis_phrases,
        "Go": mode.fragment_phrases,
    }
    for text, templates in expected.items():
        assert _terminal_form(text) in {
            "declarative",
            "question",
            "exclamation",
            "ellipsis",
            "fragment",
        }
        assert _phrase_choices(text, mode) == templates
        if text != "Go":
            assert all(template.endswith("{segment}") for template in templates)


def test_short_sentence_config_rejects_negative_thresholds_and_retries():
    import pytest

    with pytest.raises(ValueError, match="min_phoneme_length"):
        ShortSentenceConfig(min_phoneme_length=-1)
    with pytest.raises(ValueError, match="phrase_fallback_tries"):
        ShortSentenceConfig(phrase_fallback_tries=-1)


def test_phrase_modes_validate_cutter_settings() -> None:
    import pytest

    mode_types = (PhraseResolveMode, RandomizedPhraseResolveMode)
    invalid_values = {
        "frame_duration_ms": 0,
        "energy_threshold": float("nan"),
        "min_silence_seconds": -0.1,
        "search_radius_ms": 0.0,
        "context_guard_ms": -1.0,
        "analysis_window_ms": float("inf"),
    }
    for mode_type in mode_types:
        for field_name, value in invalid_values.items():
            with pytest.raises(ValueError, match=field_name):
                mode_type(**{field_name: value})

    for mode_type in mode_types:
        mode = mode_type()
        assert mode.search_radius_ms == 35.0
        assert mode.context_guard_ms == 8.0
        assert mode.analysis_window_ms == 5.0


def test_short_sentence_config_rejects_unknown_mode_and_malformed_template():
    import pytest

    with pytest.raises(ValueError, match="resolve_mode"):
        ShortSentenceConfig(resolve_mode="missing")
    with pytest.raises(ValueError, match="placeholder"):
        ShortSentenceConfig(
            resolve_mode="phrase",
            resolve_modes={
                "phrase": PhraseResolveMode(neutral_phrase="missing target"),
            },
        )


def make_segment(text: str, phonemes: str) -> PhonemeSegment:
    """Create a PhonemeSegment for tests."""
    return PhonemeSegment(
        id="seg_0_ph0",
        segment_id="seg_0",
        phoneme_id=0,
        text=text,
        phonemes=phonemes,
        tokens=[],
        char_start=0,
        char_end=len(text),
    )


class TestIsSegmentEmpty:
    """Tests for is_segment_empty function."""

    def test_empty_phonemes_returns_false(self):
        """Whitespace-only phonemes should be treated as not empty."""
        segment = make_segment(text="", phonemes="   ")
        assert is_segment_empty(segment) is False

    def test_punctuation_only_short_returns_true(self):
        """Short punctuation-only segments should be considered empty."""
        segment = make_segment(text="!", phonemes="?!")
        assert is_segment_empty(segment) is True

    def test_punctuation_length_at_threshold_returns_false(self):
        """Segments at the length threshold should not count as empty."""
        segment = make_segment(text="!", phonemes="!!!!!")
        config = ShortSentenceConfig(min_phoneme_length=5)
        assert is_segment_empty(segment, config=config) is False

    def test_non_punctuation_returns_false(self):
        """Segments containing letters should not be considered empty."""
        segment = make_segment(text="Hi", phonemes="a!")
        assert is_segment_empty(segment) is False

    def test_disabled_config_returns_false(self):
        """Disabled config should always return False."""
        segment = make_segment(text="!", phonemes="?!")
        config = ShortSentenceConfig(enabled=False)
        assert is_segment_empty(segment, config=config) is False


class TestIsSegmentShort:
    """Tests for is_segment_short function."""

    def test_short_single_word_returns_true(self):
        """Short single-word segments should be considered short."""
        segment = make_segment(text="Go", phonemes="abc")
        assert is_segment_short(segment) is True

    def test_multi_word_can_be_short(self):
        """Multi-word segments can still be considered short."""
        segment = make_segment(text="Go now", phonemes="abc")
        assert is_segment_short(segment) is True

    def test_long_phonemes_return_false(self):
        """Segments with phonemes at the threshold should not be short."""
        segment = make_segment(text="Go", phonemes="abcde")
        config = ShortSentenceConfig(min_phoneme_length=5)
        assert is_segment_short(segment, config=config) is False

    def test_empty_phonemes_returns_false(self):
        """Whitespace-only phonemes should not be considered short."""
        segment = make_segment(text="", phonemes="   ")
        assert is_segment_short(segment) is False

    def test_disabled_config_returns_false(self):
        """Disabled config should always return False."""
        segment = make_segment(text="Go", phonemes="abc")
        config = ShortSentenceConfig(enabled=False)
        assert is_segment_short(segment, config=config) is False


def test_phrase_language_aliases_are_explicit() -> None:
    assert resolve_short_sentence_phrase_language("en-US") == "en"
    assert resolve_short_sentence_phrase_language("de_DE") == "de"
    assert resolve_short_sentence_phrase_language("xx-YY") is None


def test_custom_phrase_catalog_is_selected_for_segment_language() -> None:
    custom = ShortSentencePhraseSet(
        language="xx",
        declarative=("LOCAL {segment}",),
        question=("LOCAL? {segment}",),
        exclamation=("LOCAL! {segment}",),
        ellipsis=("LOCAL… {segment}",),
        fragment=("LOCAL {segment}",),
    )
    config = ShortSentenceConfig(
        phrase_catalog={"xx": custom},
        resolve_mode="phrase",
    )
    segment = make_segment("word", "abc")
    segment.lang = "xx"
    calls: list[tuple[str, str]] = []

    def context_phonemizer(text: str, language: str):
        calls.append((text, language))
        return type("Result", (), {"phonemes": "context", "ids": [1], "tokens": []})()

    result = apply_short_sentence_mode(
        segment,
        segment.phonemes,
        [1],
        config,
        lambda text: [1 for _ in text],
        context_phonemizer=context_phonemizer,
    )
    assert result.metadata is not None
    assert result.metadata["phrase_language"] == "xx"
    assert result.metadata["phrase_template"] == "LOCAL {segment}"
    assert calls == [("LOCAL word", "xx")]


def test_phrase_timing_tokens_infer_model_geometry_from_tokenizer() -> None:
    phrase_set = ShortSentencePhraseSet(
        language="xx",
        declarative=("A {segment} B",),
        question=("A {segment} B?",),
        exclamation=("A {segment} B!",),
        ellipsis=("A {segment} B…",),
        fragment=("A {segment} B",),
    )
    config = ShortSentenceConfig(
        phrase_catalog={"xx": phrase_set},
        resolve_mode="phrase",
    )
    segment = make_segment("Hi", "hI")
    segment.lang = "xx"

    def context_phonemizer(text: str, language: str) -> SimpleNamespace:
        assert text == "A Hi B"
        assert language == "xx"
        return SimpleNamespace(
            phonemes="a bc d",
            token_ids=[1, 2, 3, 4, 5, 6],
            tokens=[
                SimpleNamespace(
                    text="A", char_start=0, char_end=1, meta={"phonemes": "a", "whitespace": " "}
                ),
                SimpleNamespace(
                    text="Hi", char_start=2, char_end=4, meta={"phonemes": "bc", "whitespace": " "}
                ),
                SimpleNamespace(
                    text="B", char_start=5, char_end=6, meta={"phonemes": "d", "whitespace": ""}
                ),
            ],
        )

    result = apply_short_sentence_mode(
        segment,
        segment.phonemes,
        [1],
        config,
        lambda phonemes: list(range(len(phonemes))),
        context_phonemizer=context_phonemizer,
    )

    assert result.metadata is not None
    timing_tokens = result.metadata["timing_tokens"]
    assert isinstance(timing_tokens, list)
    assert [token["model_token_count"] for token in timing_tokens] == [1, 2, 1]
    assert [token["model_span_token_count"] for token in timing_tokens] == [2, 3, 1]
    assert sum(token["model_span_token_count"] for token in timing_tokens) == len(result.tokens)
    assert timing_tokens[1]["is_target"] is True


@pytest.mark.parametrize(
    "annotations",
    [(), (LinguisticToken(0, 4, text="Wait"),)],
    ids=("unannotated", "annotated"),
)
def test_empty_closing_parenthesis_whitespace_reconciles_with_exact_model_ids(
    annotations: tuple[LinguisticToken, ...],
) -> None:
    segment = make_segment("Wait (now)", "wˈAt nˈW")
    phoneme_text = "wˈAt nˈWðˌə"

    def tokenize(value: str) -> list[int]:
        return [ord(character) for character in value]

    calls: list[tuple[str, str, tuple[LinguisticToken, ...] | None]] = []

    def context_phonemizer(
        text: str,
        language: str,
        received_annotations: tuple[LinguisticToken, ...] | None = None,
    ) -> SimpleNamespace:
        calls.append((text, language, received_annotations))
        return SimpleNamespace(
            phonemes=phoneme_text,
            token_ids=tokenize(phoneme_text),
            tokens=(
                SimpleNamespace(
                    text="Wait",
                    char_start=0,
                    char_end=4,
                    meta={"phonemes": "wˈAt", "whitespace": " "},
                ),
                SimpleNamespace(
                    text="(",
                    char_start=5,
                    char_end=6,
                    meta={"phonemes": "", "whitespace": ""},
                ),
                SimpleNamespace(
                    text="now",
                    char_start=6,
                    char_end=9,
                    meta={"phonemes": "nˈW", "whitespace": ""},
                ),
                SimpleNamespace(
                    text=")",
                    char_start=9,
                    char_end=10,
                    meta={"phonemes": "", "whitespace": " "},
                ),
                SimpleNamespace(
                    text="The",
                    char_start=11,
                    char_end=14,
                    meta={"phonemes": "ðˌə", "whitespace": ""},
                ),
            ),
        )

    phonemes, tokens, timing_tokens = phonemize_short_sentence_phrase(
        segment,
        "{segment} The",
        context_phonemizer=context_phonemizer,
        tokenize=tokenize,
        context_annotations=annotations,
    )

    assert calls == [("Wait (now) The", "en-us", annotations or None)]
    assert phonemes == phoneme_text
    assert tokens == tokenize(phoneme_text)
    assert [token["is_target"] for token in timing_tokens] == [True, True, True, True, False]
    assert timing_tokens[3]["phonemes"] == ""
    assert timing_tokens[3]["whitespace"] == " "
    assert [token["model_span_token_count"] for token in timing_tokens] == [5, 0, 3, 0, 3]
    assert sum(token["model_span_token_count"] for token in timing_tokens) == len(tokens)


def test_invalid_parenthesis_character_boundary_keeps_unreconciled_geometry() -> None:
    segment = make_segment("Wait)", "wˈAt")
    phoneme_text = "wˈAtðˌə"

    def tokenize(value: str) -> list[int]:
        return [ord(character) for character in value]

    def context_phonemizer(text: str, language: str) -> SimpleNamespace:
        assert text == "Wait) The"
        assert language == "en-us"
        return SimpleNamespace(
            phonemes=phoneme_text,
            token_ids=tokenize(phoneme_text),
            tokens=(
                SimpleNamespace(
                    text="Wait",
                    char_start=0,
                    char_end=4,
                    meta={"phonemes": "wˈAt", "whitespace": ""},
                ),
                SimpleNamespace(
                    text=")",
                    char_start=3,
                    char_end=4,
                    meta={"phonemes": "", "whitespace": " "},
                ),
                SimpleNamespace(
                    text="The",
                    char_start=6,
                    char_end=9,
                    meta={"phonemes": "ðˌə", "whitespace": ""},
                ),
            ),
        )

    _, tokens, timing_tokens = phonemize_short_sentence_phrase(
        segment,
        "{segment} The",
        context_phonemizer=context_phonemizer,
        tokenize=tokenize,
    )

    assert [token["model_span_token_count"] for token in timing_tokens] == [4, 1, 3]
    assert sum(token["model_span_token_count"] for token in timing_tokens) == len(tokens) + 1


def test_ambiguous_empty_parenthesis_whitespace_keeps_unreconciled_geometry() -> None:
    segment = make_segment(") )", "")
    phoneme_text = " ðˌə"

    def tokenize(value: str) -> list[int]:
        return [ord(character) for character in value]

    def context_phonemizer(text: str, language: str) -> SimpleNamespace:
        assert text == ") ) The"
        assert language == "en-us"
        return SimpleNamespace(
            phonemes=phoneme_text,
            token_ids=tokenize(phoneme_text),
            tokens=(
                SimpleNamespace(
                    text=")",
                    char_start=0,
                    char_end=1,
                    meta={"phonemes": "", "whitespace": " "},
                ),
                SimpleNamespace(
                    text=")",
                    char_start=2,
                    char_end=3,
                    meta={"phonemes": "", "whitespace": " "},
                ),
                SimpleNamespace(
                    text="The",
                    char_start=4,
                    char_end=7,
                    meta={"phonemes": "ðˌə", "whitespace": ""},
                ),
            ),
        )

    _, tokens, timing_tokens = phonemize_short_sentence_phrase(
        segment,
        "{segment} The",
        context_phonemizer=context_phonemizer,
        tokenize=tokenize,
    )

    assert [token["model_span_token_count"] for token in timing_tokens] == [1, 1, 3]
    assert sum(token["model_span_token_count"] for token in timing_tokens) == len(tokens) + 1


@pytest.mark.parametrize(
    ("request_id", "model_position_count", "closing_parentheses"),
    [
        pytest.param(
            "sha256:457b896f84a823467d7ee36806ed9db21f9936f7232093d7a4c78d6259c35d3a",
            203,
            2,
            id="chapter-5-segment-53",
        ),
        pytest.param(
            "sha256:17853b2ef8770b18c43a96dcf9f6f5db1dce5de337b58f36d20e634dfabc297b",
            140,
            2,
            id="chapter-5-segment-138",
        ),
        pytest.param(
            "sha256:15ee21cae558e7409dcf28d505204ed27c9fe39893def1e094955d28b594828d",
            87,
            2,
            id="chapter-7-segment-4",
        ),
        pytest.param(
            "sha256:4f9f0fafbdac68724b83a032043a3d5d65e3de0abdaa0f71dcef05a7cee57c6a",
            280,
            3,
            id="chapter-7-segment-142",
        ),
        pytest.param(
            "sha256:297e5727d1ec51eea88e9503f240ce4d25c00fb14ca01f5f262a5d7d59c700e7",
            320,
            2,
            id="chapter-7-segment-144",
        ),
    ],
)
def test_reported_murderbot_parenthesis_mismatches_reproduce_position_geometry(
    request_id: str,
    model_position_count: int,
    closing_parentheses: int,
) -> None:
    """Reproduce observed model counts with compact local token metadata fixtures."""
    source_text = "base" + ") " * closing_parentheses
    full_phonemes = "a" * model_position_count
    raw_tokens = [
        SimpleNamespace(
            text="base",
            char_start=0,
            char_end=4,
            meta={"phonemes": full_phonemes, "whitespace": ""},
        )
    ]
    raw_tokens.extend(
        SimpleNamespace(
            text=")",
            char_start=4 + 2 * index,
            char_end=5 + 2 * index,
            meta={"phonemes": "", "whitespace": " "},
        )
        for index in range(closing_parentheses)
    )

    def tokenize(value: str) -> list[int]:
        return [ord(character) for character in value]

    timing_tokens = _build_timing_tokens(
        raw_tokens,
        segment_start=0,
        segment_end=len(source_text),
        tokenize=tokenize,
        phrase_text=source_text,
        full_phonemes=full_phonemes,
        full_token_ids=tokenize(full_phonemes),
    )

    candidate_indices = [index for index, token in enumerate(timing_tokens) if token["text"] == ")"]
    assert len(candidate_indices) == closing_parentheses, request_id
    assert sum(token["model_span_token_count"] for token in timing_tokens) == model_position_count
    assert all(timing_tokens[index]["model_span_token_count"] == 0 for index in candidate_indices)
    for candidate_index in candidate_indices:
        reconstructed_ids = [
            token_id
            for index, token in enumerate(timing_tokens)
            for token_id in tokenize(
                str(token["phonemes"])
                + ("" if index == candidate_index else str(token["whitespace"]))
            )
        ]
        assert reconstructed_ids != tokenize(full_phonemes)
    all_candidates_removed = [
        token_id
        for index, token in enumerate(timing_tokens)
        for token_id in tokenize(
            str(token["phonemes"])
            + ("" if index in candidate_indices else str(token["whitespace"]))
        )
    ]
    assert all_candidates_removed == tokenize(full_phonemes)


@pytest.mark.parametrize(
    ("request_id", "model_position_count", "following_word"),
    [
        pytest.param(
            "sha256:af7d46b8c029626b7f4293aae17392f0a1669a9f7fbdbf19ad5d7940e3e35844",
            159,
            "corporate",
            id="chapter-6-segment-129",
        ),
        pytest.param(
            "sha256:f10ec21d567ce7d1a6c0ac893593c3901804d22cc88c7b2de51ce7e92334e68c",
            207,
            "zone",
            id="chapter-6-segment-204",
        ),
    ],
)
def test_reported_murderbot_possessive_mismatches_reproduce_missing_space(
    request_id: str,
    model_position_count: int,
    following_word: str,
) -> None:
    """Reconcile model whitespace whose split possessive owner is source-proven."""
    name = "Barish-Estranza"
    name_phonemes = "bˈɑɹɹɪʃɛstɹˈænzəz"
    possessive_phonemes = "ˈɛs"
    following_phonemes = "kˈɔɹpəɹət" if following_word == "corporate" else "zˈOn"
    suffix_phonemes = "z"
    prefix_count = model_position_count - (
        1
        + len(name_phonemes)
        + len(possessive_phonemes)
        + 1
        + len(following_phonemes)
        + 1
        + len(suffix_phonemes)
    )
    prefix_phonemes = "a" * prefix_count
    source_text = f"prefix {name}’s {following_word} tail"
    name_start = len("prefix ")
    name_end = name_start + len(name)
    following_start = name_end + 3
    following_end = following_start + len(following_word)
    suffix_start = following_end + 1
    raw_tokens = [
        SimpleNamespace(
            text="prefix",
            char_start=0,
            char_end=len("prefix"),
            meta={"phonemes": prefix_phonemes, "whitespace": " "},
        ),
        SimpleNamespace(
            text=name,
            char_start=name_start,
            char_end=name_end,
            meta={"phonemes": name_phonemes, "whitespace": ""},
        ),
        SimpleNamespace(
            text="’",
            char_start=name_end,
            char_end=name_end + 1,
            meta={"phonemes": "", "whitespace": ""},
        ),
        SimpleNamespace(
            text="s",
            char_start=name_end + 1,
            char_end=name_end + 2,
            meta={"phonemes": possessive_phonemes, "whitespace": ""},
        ),
        SimpleNamespace(
            text=following_word,
            char_start=following_start,
            char_end=following_end,
            meta={"phonemes": following_phonemes, "whitespace": " "},
        ),
        SimpleNamespace(
            text="tail",
            char_start=suffix_start,
            char_end=suffix_start + len("tail"),
            meta={"phonemes": suffix_phonemes, "whitespace": ""},
        ),
    ]
    full_phonemes = (
        prefix_phonemes
        + " "
        + name_phonemes
        + possessive_phonemes
        + " "
        + following_phonemes
        + " "
        + suffix_phonemes
    )

    def tokenize(value: str) -> list[int]:
        return [ord(character) for character in value]

    timing_tokens = _build_timing_tokens(
        raw_tokens,
        segment_start=0,
        segment_end=len(source_text),
        tokenize=tokenize,
        phrase_text=source_text,
        full_phonemes=full_phonemes,
        full_token_ids=tokenize(full_phonemes),
    )
    timing_phonemes = "".join(
        str(token["phonemes"]) + str(token["whitespace"]) for token in timing_tokens
    )

    assert prefix_count > 0, request_id
    assert len(tokenize(full_phonemes)) == model_position_count
    assert sum(token["model_span_token_count"] for token in timing_tokens) == model_position_count
    assert timing_phonemes == full_phonemes
    assert timing_tokens[2]["text"] == "’"
    assert timing_tokens[3]["text"] == "s"
    assert timing_tokens[3]["whitespace"] == " "
    assert timing_tokens[3]["is_target"] is True


@pytest.mark.parametrize(
    ("source_gap", "valid_model_ids"),
    [("  ", True), (" ", False)],
    ids=("non-single-space-source-gap", "model-ids-do-not-match"),
)
def test_split_possessive_whitespace_keeps_unproven_geometry(
    source_gap: str,
    valid_model_ids: bool,
) -> None:
    source_text = f"’s{source_gap}corporate"
    following_start = 2 + len(source_gap)
    following_phonemes = "kˈɔɹpəɹət"
    full_phonemes = "ˈɛs" + source_gap + following_phonemes
    raw_tokens = (
        SimpleNamespace(
            text="’",
            char_start=0,
            char_end=1,
            meta={"phonemes": "", "whitespace": ""},
        ),
        SimpleNamespace(
            text="s",
            char_start=1,
            char_end=2,
            meta={"phonemes": "ˈɛs", "whitespace": ""},
        ),
        SimpleNamespace(
            text="corporate",
            char_start=following_start,
            char_end=following_start + len("corporate"),
            meta={"phonemes": following_phonemes, "whitespace": ""},
        ),
    )

    def tokenize(value: str) -> list[int]:
        return [ord(character) for character in value]

    full_token_ids = tokenize(full_phonemes)
    if not valid_model_ids:
        full_token_ids[-1] += 1
    timing_tokens = _build_timing_tokens(
        list(raw_tokens),
        segment_start=0,
        segment_end=len(source_text),
        tokenize=tokenize,
        phrase_text=source_text,
        full_phonemes=full_phonemes,
        full_token_ids=full_token_ids,
    )

    assert timing_tokens[1]["whitespace"] == ""
    assert sum(token["model_span_token_count"] for token in timing_tokens) == len(
        tokenize("ˈɛskˈɔɹpəɹət")
    )


def test_mixed_possessive_and_parenthesis_mismatch_keeps_equal_total_unreconciled() -> None:
    source_text = "’s next) The"
    full_phonemes = "ˈɛs nˈɛkstðˌə"
    raw_tokens = [
        SimpleNamespace(
            text="’",
            char_start=0,
            char_end=1,
            meta={"phonemes": "", "whitespace": ""},
        ),
        SimpleNamespace(
            text="s",
            char_start=1,
            char_end=2,
            meta={"phonemes": "ˈɛs", "whitespace": ""},
        ),
        SimpleNamespace(
            text="next",
            char_start=3,
            char_end=7,
            meta={"phonemes": "nˈɛkst", "whitespace": ""},
        ),
        SimpleNamespace(
            text=")",
            char_start=7,
            char_end=8,
            meta={"phonemes": "", "whitespace": " "},
        ),
        SimpleNamespace(
            text="The",
            char_start=9,
            char_end=12,
            meta={"phonemes": "ðˌə", "whitespace": ""},
        ),
    ]

    def tokenize(value: str) -> list[int]:
        return [ord(character) for character in value]

    timing_tokens = _build_timing_tokens(
        raw_tokens,
        segment_start=0,
        segment_end=len(source_text),
        tokenize=tokenize,
        phrase_text=source_text,
        full_phonemes=full_phonemes,
        full_token_ids=tokenize(full_phonemes),
    )

    assert sum(token["model_span_token_count"] for token in timing_tokens) == len(
        tokenize(full_phonemes)
    )
    assert timing_tokens[1]["whitespace"] == ""
    assert timing_tokens[3]["model_span_token_count"] == 1
    assert timing_tokens[3]["whitespace"] == " "


def test_unsupported_phrase_language_uses_wrap_without_english_context() -> None:
    config = ShortSentenceConfig(resolve_mode="phrase")
    segment = make_segment("word", "abc")
    segment.lang = "xx"
    calls: list[tuple[str, str]] = []
    result = apply_short_sentence_mode(
        segment,
        segment.phonemes,
        [1],
        config,
        lambda text: [1 for _ in text],
        context_phonemizer=lambda text, language: calls.append((text, language)),
    )
    assert result.metadata is not None
    assert result.metadata["kind"] == "wrap"
    assert result.metadata["cut_failure_reason"] == "no-localized-phrase-catalog"
    assert calls == []


def test_swedish_builtin_phrase_catalog_is_used() -> None:
    config = ShortSentenceConfig(resolve_mode="phrase")
    segment = make_segment("Ja.", "abc")
    segment.lang = "sv"
    calls: list[tuple[str, str]] = []

    def context_phonemizer(text: str, language: str):
        calls.append((text, language))
        return type(
            "Result",
            (),
            {"phonemes": "context", "ids": [1], "tokens": []},
        )()

    result = apply_short_sentence_mode(
        segment,
        segment.phonemes,
        [1],
        config,
        lambda text: [1 for _ in text],
        context_phonemizer=context_phonemizer,
    )

    assert result.metadata is not None
    assert result.metadata["kind"] == "phrase"
    assert result.metadata["phrase_language"] == "sv"
    assert "Ja." in calls[0][0]
    assert calls[0][1] == "sv"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("はい。", "declarative"),
        ("为什么？", "question"),
        ("لماذا؟", "question"),
        ("止まれ！", "exclamation"),
        ("हाँ।", "declarative"),
        ("等等……", "ellipsis"),
    ],
)
def test_terminal_form_supports_native_punctuation(text: str, expected: str) -> None:
    assert _terminal_form(text) == expected


def test_cutter_override_keeps_german_builtin_carrier_localized() -> None:
    from pykokoro.short_sentence_phrases import GERMAN_SHORT_SENTENCE_PHRASES

    mode = PhraseResolveMode(cutter="energy-valley")
    template = _select_phrase_template("zwölf.", mode, phrase_set=GERMAN_SHORT_SENTENCE_PHRASES)
    assert template == GERMAN_SHORT_SENTENCE_PHRASES.declarative[0]
