from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from pykokoro import AudioOutputPolicy, LinguisticToken
from pykokoro.audio_generator import _SENTENCE_ENDING_CONTEXT_META_KEY, AudioGenerator
from pykokoro.short_sentence_handler import (
    MAX_PHONEME_LENGTH,
    ShortSentenceConfig,
    apply_sentence_ending_context,
    phonemize_short_sentence_phrase,
)
from pykokoro.types import G2PAlignmentToken, PhonemeSegment, Trace, WordTiming
from pykokoro.voice_level import VoiceLevelConfig


class _Input:
    def __init__(self, name: str, type_name: str = "tensor(float)") -> None:
        self.name = name
        self.type = type_name


class _Output:
    def __init__(self, name: str) -> None:
        self.name = name


class _Tokenizer:
    def tokenize(self, phonemes: str) -> list[int]:
        return list(range(1, len(phonemes) + 1))


class _Session:
    supports_timings = True
    sample_rate = 24_000
    cache_identity = ("test", "fp32", "cpu")

    def __init__(self, *, speed_type: str = "tensor(float)") -> None:
        _ = speed_type
        self.calls = 0

    def infer(self, token_ids, *, style, speed, seed=None):
        _ = token_ids, style, speed, seed
        self.calls += 1
        return SimpleNamespace(
            audio=np.array([0.1, 0.2, 0.3], dtype=np.float32),
            timings=np.array([1.0, 2.0, 3.0], dtype=np.float32),
        )


def _generator(**kwargs: Any) -> tuple[AudioGenerator, _Session]:
    session = _Session(**kwargs.pop("session_kwargs", {}))
    return AudioGenerator(session, _Tokenizer(), **kwargs), session


class _ContextSession:
    supports_timings = True
    sample_rate = 24_000
    cache_identity = ("context-test", "fp32", "cpu")
    resolved = SimpleNamespace(metadata={"runtime": {"layout": "language-router-onnx-v1"}})

    def __init__(self, responses: list[tuple[int, list[float] | None]]) -> None:
        self.responses = responses
        self.calls: list[tuple[list[int], str | None]] = []
        self.seeds: list[int | None] = []

    def infer(self, token_ids, *, style, speed, seed=None, language=None):
        _ = style, speed
        self.calls.append((list(token_ids), language))
        self.seeds.append(seed)
        audio_length, timings = self.responses[len(self.calls) - 1]
        return SimpleNamespace(
            audio=np.arange(audio_length, dtype=np.float32),
            timings=None if timings is None else np.asarray(timings, dtype=np.float32),
        )


def test_sentence_ending_context_application_checks_capacity(monkeypatch) -> None:
    segment = PhonemeSegment(
        id="ending",
        segment_id="request",
        phoneme_id=0,
        text="gold.",
        phonemes="body-phonemes",
        tokens=[1, 2],
        lang="en-us",
    )
    monkeypatch.setattr(
        "pykokoro.short_sentence_handler.phonemize_short_sentence_phrase",
        lambda *_args, **_kwargs: ("context-phonemes", [3, 4, 5], [{"text": "gold"}]),
    )

    application = apply_sentence_ending_context(
        segment, segment.phonemes, segment.tokens, lambda _phonemes: [1, 2]
    )

    assert application.phonemes == "context-phonemes"
    assert application.tokens == [3, 4, 5]
    assert application.metadata is not None
    assert application.metadata["kind"] == "sentence-ending-context"
    assert application.metadata["context_status"] == "ready"
    assert application.metadata["cutter"] == "timestamp-adaptive"
    assert application.metadata["fallback_phonemes"] == "body-phonemes"
    assert application.metadata["fallback_tokens"] == [1, 2]

    monkeypatch.setattr(
        "pykokoro.short_sentence_handler.phonemize_short_sentence_phrase",
        lambda *_args, **_kwargs: ("", [], []),
    )
    empty_fallback = apply_sentence_ending_context(
        segment, segment.phonemes, segment.tokens, lambda _phonemes: [1, 2]
    )
    assert empty_fallback.phonemes == "body-phonemes"
    assert empty_fallback.metadata is not None
    assert empty_fallback.metadata["fallback_reason"] == "context-phonemization-empty"

    monkeypatch.setattr(
        "pykokoro.short_sentence_handler.phonemize_short_sentence_phrase",
        lambda *_args, **_kwargs: ("too-long", list(range(MAX_PHONEME_LENGTH + 1)), []),
    )
    capacity_fallback = apply_sentence_ending_context(
        segment, segment.phonemes, segment.tokens, lambda _phonemes: [1, 2]
    )

    assert capacity_fallback.phonemes == "body-phonemes"
    assert capacity_fallback.tokens == [1, 2]
    assert capacity_fallback.metadata is not None
    assert capacity_fallback.metadata["context_status"] == "body-only"
    assert capacity_fallback.metadata["fallback_reason"] == "context-token-capacity-exceeded"


def test_sentence_ending_context_forwards_linguistic_tokens_to_context_g2p() -> None:
    segment = PhonemeSegment(
        id="ending:phoneme:0",
        segment_id="ending",
        phoneme_id=0,
        text="gold.",
        phonemes="body-phonemes",
        tokens=[1, 2],
        lang="en-us",
    )
    annotation = LinguisticToken(0, 4, text="gold", pos="NOUN", tag="NN")
    captured: list[tuple[str, str, tuple[LinguisticToken, ...]]] = []

    def context_phonemizer(text, language, annotations):
        captured.append((text, language, tuple(annotations)))
        return SimpleNamespace(phonemes="context-phonemes", ids=[3, 4], tokens=[])

    application = apply_sentence_ending_context(
        segment,
        segment.phonemes,
        segment.tokens,
        lambda _phonemes: [1, 2],
        context_phonemizer=context_phonemizer,
        context_annotations=(annotation,),
    )

    assert captured == [("gold. The next scene begins now.", "en-us", (annotation,))]
    assert application.phonemes == "context-phonemes"
    assert application.metadata is not None
    assert application.metadata["context_status"] == "ready"


def test_sentence_ending_context_capacity_fallback_keeps_body_inference(monkeypatch) -> None:
    monkeypatch.setattr(
        "pykokoro.short_sentence_handler.phonemize_short_sentence_phrase",
        lambda *_args, **_kwargs: ("too-long", list(range(MAX_PHONEME_LENGTH + 1)), []),
    )
    session = _ContextSession([(600, [1.0, 2.0])])
    generator = AudioGenerator(session, _Tokenizer(), inference_cache_enabled=False)
    segment = PhonemeSegment(
        id="ending:phoneme:0",
        segment_id="ending",
        phoneme_id=0,
        text="The ferry docked.",
        phonemes="body-phonemes",
        tokens=[1, 2],
        lang="en-us",
    )

    prepared = generator._preprocess_segments([segment], None, enable_sentence_ending_context=True)
    trace = Trace()
    result = generator._generate_raw_audio_segments(
        prepared, np.zeros((2, 256), dtype=np.float32), 1.0, trace
    )

    assert session.calls == [([1, 2], "en-us")]
    assert result[0].phonemes == "body-phonemes"
    assert result[0].raw_audio is not None
    assert result[0].raw_audio.size == 600
    assert trace.counters["sentence_ending_context_body_only_fallback"] == 1
    assert trace.counters.get("sentence_ending_context_attempted", 0) == 0
    assert any("context-token-capacity-exceeded" in warning for warning in trace.warnings)


def _narration_context_segment() -> PhonemeSegment:
    text = "before body after"
    context_tokens = [
        G2PAlignmentToken(
            token,
            token,
            char_start=start,
            char_end=end,
            model_token_count=1,
            model_span_token_count=1,
        )
        for token, start, end in (("before", 0, 6), ("body", 7, 11), ("after", 12, 17))
    ]
    body_token = G2PAlignmentToken(
        "body",
        "body",
        char_start=7,
        char_end=11,
        model_token_count=1,
        model_span_token_count=1,
    )
    return PhonemeSegment(
        id="request:phoneme:0",
        segment_id="request",
        phoneme_id=0,
        text=text,
        phonemes="before body after",
        tokens=[1, 2, 3],
        lang="de-de",
        char_start=0,
        char_end=len(text),
        engine_metadata={
            "__akinvox_narration_context": {
                "context_char_start": 0,
                "context_char_end": len(text),
                "body_char_start": 7,
                "body_char_end": 11,
                "context_before_words": 1,
                "context_after_words": 1,
                "context_text": text,
                "source_word_spans": [[0, 6], [7, 11], [12, 17]],
                "body_word_spans": [[7, 11]],
                "body": {
                    "text": "body",
                    "phonemes": "body",
                    "tokens": [2],
                    "char_start": 7,
                    "char_end": 11,
                    "alignment_tokens": [body_token.to_dict()],
                },
            }
        },
        alignment_tokens=context_tokens,
    )


@pytest.mark.parametrize(
    "policy", [AudioOutputPolicy.PROCESSED, AudioOutputPolicy.PRESERVE_SILENCE]
)
def test_narration_context_audio_is_trimmed_using_exact_word_timings(
    policy: AudioOutputPolicy,
) -> None:
    session = _ContextSession([(1800, [1.0, 1.0, 1.0])])
    generator = AudioGenerator(session, _Tokenizer(), inference_cache_enabled=False)
    segment = _narration_context_segment()

    result = generator._generate_raw_audio_segments(
        [segment],
        np.zeros((2, 256), dtype=np.float32),
        1.0,
        audio_output_policy=policy,
    )

    assert len(session.calls) == 1
    assert session.calls[0] == ([1, 2, 3], "de-de")
    assert result[0].text == "body"
    assert result[0].raw_audio is not None
    np.testing.assert_array_equal(result[0].raw_audio, np.arange(600, 1200, dtype=np.float32))
    assert [(timing.char_start, timing.char_end) for timing in result[0].word_timings] == [(7, 11)]
    assert (result[0].word_timings[0].start_sample, result[0].word_timings[0].end_sample) == (
        0,
        600,
    )


def test_raw_policy_disables_short_sentence_wrapping_before_inference() -> None:
    generator = AudioGenerator(
        _Session(),
        _Tokenizer(),
        short_sentence_config=ShortSentenceConfig(resolve_mode="wrap"),
    )
    segment = _narration_context_segment()

    processed = generator._preprocess_segments([segment], None)
    raw = generator._preprocess_segments(
        [_narration_context_segment()], None, audio_output_policy=AudioOutputPolicy.RAW
    )
    preserve_silence = generator._preprocess_segments(
        [_narration_context_segment()],
        None,
        audio_output_policy=AudioOutputPolicy.PRESERVE_SILENCE,
    )

    assert processed[0].phonemes != segment.phonemes
    assert "__short_sentence" in (processed[0].engine_metadata or {})
    assert raw[0].phonemes == segment.phonemes
    assert "__short_sentence" not in (raw[0].engine_metadata or {})
    assert preserve_silence[0].phonemes != segment.phonemes
    assert "__short_sentence" in (preserve_silence[0].engine_metadata or {})


def test_raw_postprocessing_skips_trim_cutter_and_voice_calibration(monkeypatch) -> None:
    generator, _ = _generator()
    segment = _narration_context_segment()
    audio = np.asarray([0.2, -0.3, 0.4, 0.0, 0.0], dtype=np.float32)
    segment.raw_audio = audio
    segment.engine_metadata = {
        **(segment.engine_metadata or {}),
        "__short_sentence": {"kind": "phrase"},
    }

    def unexpected_processing(*_args, **_kwargs):
        pytest.fail("raw postprocessing must not call signal-processing stages")

    monkeypatch.setattr("pykokoro.audio_generator.trim_audio", unexpected_processing)
    monkeypatch.setattr(
        "pykokoro.audio_generator.cut_short_sentence_phrase_audio", unexpected_processing
    )
    monkeypatch.setattr(
        "pykokoro.audio_generator.apply_voice_level_calibration", unexpected_processing
    )

    result = generator._postprocess_audio_segments(
        [segment],
        trim_silence=True,
        voice_level_config=VoiceLevelConfig(mode="calibrated", gain_db=-2.5),
        audio_output_policy=AudioOutputPolicy.RAW,
    )

    assert result[0].processed_audio is audio


def test_preserve_silence_postprocessing_forbids_trim_and_keeps_crop_and_voice_level(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    generator, _ = _generator()
    audio = np.asarray([0.1, 0.2, 0.3, 0.4, 0.5], dtype=np.float32)
    segment = PhonemeSegment(
        id="preserve-short",
        segment_id="preserve-short",
        phoneme_id=0,
        text="Hi!",
        phonemes="abc",
        tokens=[1, 2, 3],
        engine_metadata={"__short_sentence": {"kind": "phrase", "cut_applied": False}},
        raw_audio=audio,
    )
    cut_calls = 0

    def cut_phrase(waveform: np.ndarray, _metadata: dict[str, object]) -> np.ndarray:
        nonlocal cut_calls
        cut_calls += 1
        return waveform[1:-1]

    def unexpected_trim(_waveform: np.ndarray) -> np.ndarray:
        pytest.fail("PRESERVE_SILENCE must never call generic silence trimming")

    monkeypatch.setattr("pykokoro.audio_generator.cut_short_sentence_phrase_audio", cut_phrase)
    monkeypatch.setattr("pykokoro.audio_generator.trim_audio", unexpected_trim)
    trace = Trace()
    result = generator._postprocess_audio_segments(
        [segment],
        trim_silence=True,
        voice_level_config=VoiceLevelConfig(mode="calibrated", gain_db=-6.0),
        trace=trace,
        audio_output_policy=AudioOutputPolicy.PRESERVE_SILENCE,
    )

    expected = audio[1:-1] * np.float32(10 ** (-6.0 / 20.0))
    assert cut_calls == 1
    assert result[0].processed_audio is not None
    np.testing.assert_allclose(result[0].processed_audio, expected)
    assert trace.model["voice_leveling"][0]["applied"] is True


def test_processed_policy_runs_generic_trim_when_requested(monkeypatch: pytest.MonkeyPatch) -> None:
    generator, _ = _generator()
    audio = np.asarray([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
    segment = PhonemeSegment("processed", "processed", 0, "Hi", "abc", [1, 2, 3], raw_audio=audio)
    trim_calls: list[np.ndarray] = []

    def trim(waveform: np.ndarray) -> np.ndarray:
        trim_calls.append(waveform)
        return waveform[1:-1]

    monkeypatch.setattr("pykokoro.audio_generator.trim_audio", trim)
    result = generator._postprocess_audio_segments([segment], trim_silence=True)

    assert len(trim_calls) == 1
    assert trim_calls[0] is audio
    np.testing.assert_array_equal(result[0].processed_audio, audio[1:-1])


def test_raw_policy_restores_context_body_before_inference_and_skips_context_trim(
    monkeypatch,
) -> None:
    session = _ContextSession([(600, [1.0])])
    generator = AudioGenerator(session, _Tokenizer(), inference_cache_enabled=False)
    segment = _narration_context_segment()
    trace = Trace()

    def unexpected_processing(*_args, **_kwargs):
        pytest.fail("raw inference must not invoke context or phrase cutting")

    monkeypatch.setattr(generator, "_trim_narration_context", unexpected_processing)
    monkeypatch.setattr(generator, "_prepare_short_sentence_phrase_audio", unexpected_processing)

    result = generator._generate_raw_audio_segments(
        [segment],
        np.zeros((2, 256), dtype=np.float32),
        1.0,
        trace,
        audio_output_policy=AudioOutputPolicy.RAW,
    )

    assert session.calls == [([2], "de-de")]
    assert result[0].text == "body"
    assert result[0].engine_metadata is None
    np.testing.assert_array_equal(result[0].raw_audio, np.arange(600, dtype=np.float32))
    assert trace.inference[0]["duration_count"] == 1
    assert trace.inference[0]["duration_frames"] == 1
    assert trace.inference[0]["samples_per_frame"] == 600
    assert trace.inference[0]["expected_audio_samples"] == 600
    assert trace.inference[0]["actual_audio_samples"] == 600


def test_narration_context_without_exact_timings_retries_body_only() -> None:
    session = _ContextSession([(1800, None), (600, [1.0])])
    generator = AudioGenerator(session, _Tokenizer(), inference_cache_enabled=False)
    segment = _narration_context_segment()
    trace = Trace()

    result = generator._generate_raw_audio_segments(
        [segment], np.zeros((2, 256), dtype=np.float32), 1.0, trace
    )

    assert session.calls == [([1, 2, 3], "de-de"), ([2], "de-de")]
    assert result[0].text == "body"
    assert result[0].raw_audio is not None
    assert result[0].raw_audio.size == 600
    assert trace.counters["narration_context_body_only_fallback"] == 1
    assert [(timing.char_start, timing.char_end) for timing in result[0].word_timings] == [(7, 11)]


def test_trace_records_ort_timing_and_aggregate_metrics() -> None:
    generator, session = _generator(inference_cache_enabled=False)
    trace = Trace()

    audio, pred_dur = generator._run_onnx("abc", np.zeros((2, 256), dtype=np.float32), 1.0, trace)

    assert session.calls == 1
    assert audio.size == 3
    assert pred_dur is not None
    record = trace.inference[0]
    assert record["call_number"] == 1
    assert record["cache_hit"] is False
    assert record["runtime_ms"] >= 0.0
    assert record["audio_samples"] == 3
    assert record["audio_seconds"] > 0.0
    assert record["rtf"] is not None
    assert trace.inference_summary()["onnx_calls"] == 1
    assert trace.inference_summary()["onnx_cache_misses"] == 1


def test_waveform_diagnostics_are_explicitly_opt_in(monkeypatch) -> None:
    calls = {"noise": 0, "waveform": 0}

    def noise(audio: np.ndarray) -> tuple[bool, dict[str, float]]:
        calls["noise"] += 1
        return False, {}

    def waveform(audio: np.ndarray) -> dict[str, float | int | bool]:
        calls["waveform"] += 1
        return {"samples": int(audio.size)}

    monkeypatch.setattr("pykokoro.audio_generator._is_stationary_broadband_noise", noise)
    monkeypatch.setattr("pykokoro.audio_generator._waveform_metrics", waveform)

    ordinary, _ = _generator(inference_cache_enabled=False)
    ordinary._run_onnx("abc", np.zeros((2, 256), dtype=np.float32), 1.0, Trace())
    assert calls == {"noise": 0, "waveform": 0}

    diagnostic, _ = _generator(
        inference_cache_enabled=False,
        inference_audio_diagnostics=True,
    )
    trace = Trace()
    diagnostic._run_onnx("abc", np.zeros((2, 256), dtype=np.float32), 1.0, trace)
    assert calls == {"noise": 1, "waveform": 1}
    assert trace.inference[0]["audio"]["samples"] == 3


def test_diagnostic_setting_does_not_change_audio() -> None:
    style = np.zeros((2, 256), dtype=np.float32)
    normal, _ = _generator(inference_cache_enabled=False)
    diagnostic, _ = _generator(inference_cache_enabled=False, inference_audio_diagnostics=True)

    normal_audio, normal_duration = normal._run_onnx("abc", style, 1.0)
    diagnostic_audio, diagnostic_duration = diagnostic._run_onnx("abc", style, 1.0)

    np.testing.assert_array_equal(normal_audio, diagnostic_audio)
    np.testing.assert_array_equal(normal_duration, diagnostic_duration)


def test_exact_input_cache_reuses_raw_outputs_and_returns_copies() -> None:
    generator, session = _generator(inference_cache_max_bytes=1024)
    first_trace = Trace()
    first_audio, first_duration = generator._run_onnx(
        "abc", np.zeros((2, 256), dtype=np.float32), 1.0, first_trace
    )
    first_audio[0] = 99.0
    assert first_duration is not None
    assert not first_duration.values.flags.writeable

    second_trace = Trace()
    second_audio, second_duration = generator._run_onnx(
        "abc", np.zeros((2, 256), dtype=np.float32), 1.0, second_trace
    )

    assert session.calls == 1
    assert second_trace.inference[0]["cache_hit"] is True
    np.testing.assert_array_equal(second_audio, np.array([0.1, 0.2, 0.3], dtype=np.float32))
    np.testing.assert_array_equal(second_duration, np.array([1.0, 2.0, 3.0], dtype=np.float32))
    assert first_trace.inference_summary()["onnx_cache_misses"] == 1
    assert second_trace.inference_summary()["onnx_cache_hits"] == 1


def test_inference_cache_misses_for_changed_model_inputs() -> None:
    generator, session = _generator(inference_cache_max_bytes=1024)
    style = np.zeros((2, 256), dtype=np.float32)

    generator._run_onnx("abc", style, 1.0)
    generator._run_onnx("abcd", style, 1.0)
    generator._run_onnx("abc", np.ones((2, 256), dtype=np.float32), 1.0)
    generator._run_onnx("abc", style, 1.1)

    assert session.calls == 4


def test_inference_cache_key_includes_dtype_and_shape() -> None:
    generator, _ = _generator(inference_cache_max_bytes=1024)
    base = {"tokens": np.array([[1, 2]], dtype=np.int64)}
    different_dtype = {"tokens": np.array([[1, 2]], dtype=np.int32)}
    different_shape = {"tokens": np.array([[1], [2]], dtype=np.int64)}

    assert generator._inference_cache_key(base) != generator._inference_cache_key(different_dtype)
    assert generator._inference_cache_key(base) != generator._inference_cache_key(different_shape)


def test_inference_cache_evicts_by_bytes_and_close_clears_entries() -> None:
    generator, session = _generator(inference_cache_max_bytes=30)
    style = np.zeros((2, 256), dtype=np.float32)

    generator._run_onnx("abc", style, 1.0)
    generator._run_onnx("abcd", style, 1.0)
    generator._run_onnx("abc", style, 1.0)
    assert session.calls == 3

    generator.close()
    assert not generator._inference_cache
    generator._run_onnx("abc", style, 1.0)
    assert session.calls == 4


def test_trace_summary_exposes_short_sentence_counters() -> None:
    trace = Trace()
    for name in (
        "short_sentence_detected",
        "short_sentence_phrase_initial",
        "short_sentence_phrase_retry",
        "short_sentence_cut_strict_success",
        "short_sentence_cut_adaptive_success",
        "short_sentence_cut_failure",
        "short_sentence_wrap_fallback",
    ):
        trace.increment_counter(name)

    summary = trace.inference_summary()
    assert all(summary[name] == 1 for name in trace.counters)


class _PhraseSession(_Session):
    def __init__(self, audio: np.ndarray) -> None:
        super().__init__()
        self.audio = audio.astype(np.float32, copy=False)

    def infer(self, token_ids, *, style, speed, seed=None):
        _ = token_ids, style, speed, seed
        self.calls += 1
        return SimpleNamespace(
            audio=self.audio,
            timings=np.array([1.0, 2.0, 3.0], dtype=np.float32),
        )


def _phrase_metadata(*, cutter: str = "energy-valley", valid: bool = True) -> dict[str, object]:
    target_end = 2400 / 24000 if valid else 1600 / 24000
    return {
        "kind": "phrase",
        "cutter": cutter,
        "target_start_ts": 1600 / 24000,
        "target_end_ts": target_end,
        "previous_token_end_ts": 600 / 24000,
        "next_token_start_ts": 3400 / 24000,
        "has_left_context": True,
        "has_right_context": True,
        "frame_duration_ms": 5,
        "energy_threshold": 0.05,
        "min_silence_seconds": 0.02,
        "phrase_fallback_templates": ["retry {segment}"],
        "phrase_fallback_tries": 1,
        "fallback_phonemes": "—abc—",
        "fallback_tokens": [1, 2, 3],
    }


def _sentence_context_segment(metadata: dict[str, object]) -> PhonemeSegment:
    return PhonemeSegment(
        id="ending:phoneme:0",
        segment_id="ending",
        phoneme_id=0,
        text="The ferry docked.",
        phonemes="context-phonemes",
        tokens=[1, 2, 3],
        lang="en-us",
        engine_metadata={_SENTENCE_ENDING_CONTEXT_META_KEY: metadata},
    )


def test_sentence_ending_context_cuts_within_timed_target_boundaries() -> None:
    metadata = _phrase_metadata(cutter="timestamp-adaptive")
    metadata.update(
        {
            "kind": "sentence-ending-context",
            "context_status": "ready",
            "fallback_phonemes": "body-phonemes",
            "fallback_tokens": [9],
        }
    )
    session = _ContextSession([(4000, [1.0, 2.0, 3.0])])
    generator = AudioGenerator(session, _Tokenizer(), inference_cache_enabled=False)
    trace = Trace()

    result = generator._generate_raw_audio_segments(
        [_sentence_context_segment(metadata)],
        np.zeros((2, 256), dtype=np.float32),
        1.0,
        trace,
        seed=42,
    )

    audio = result[0].raw_audio
    assert audio is not None
    assert session.calls == [([1, 2, 3], "en-us")]
    assert session.seeds == [42]
    assert 0 < audio.size < 4000
    assert audio.min() >= 600
    assert audio.max() < 3400
    assert metadata["cut_applied"] is True
    assert trace.counters["sentence_ending_context_cut_applied"] == 1
    assert trace.counters["sentence_ending_context_attempted"] == 1
    assert trace.counters.get("sentence_ending_context_body_only_fallback", 0) == 0


def test_sentence_ending_context_reconciled_parenthesis_cuts_target_only() -> None:
    segment = PhonemeSegment(
        id="ending:reconciled-parenthesis",
        segment_id="ending",
        phoneme_id=0,
        text="Wait) .",
        phonemes="body-phonemes",
        tokens=[9],
        lang="en-us",
        char_start=0,
        char_end=7,
    )
    full_phonemes = "wˈAt. ðˌə"

    def tokenize(value: str) -> list[int]:
        return [ord(character) for character in value]

    def context_phonemizer(text: str, language: str) -> SimpleNamespace:
        assert text == "Wait) . The"
        assert language == "en-us"
        return SimpleNamespace(
            phonemes=full_phonemes,
            token_ids=tokenize(full_phonemes),
            tokens=(
                SimpleNamespace(
                    text="Wait",
                    char_start=0,
                    char_end=4,
                    meta={"phonemes": "wˈAt", "whitespace": ""},
                ),
                SimpleNamespace(
                    text=")",
                    char_start=4,
                    char_end=5,
                    meta={"phonemes": "", "whitespace": " "},
                ),
                SimpleNamespace(
                    text=".",
                    char_start=6,
                    char_end=7,
                    meta={"phonemes": ".", "whitespace": " "},
                ),
                SimpleNamespace(
                    text="The",
                    char_start=8,
                    char_end=11,
                    meta={"phonemes": "ðˌə", "whitespace": ""},
                ),
            ),
        )

    context_phonemes, context_tokens, timing_tokens = phonemize_short_sentence_phrase(
        segment,
        "{segment} The",
        context_phonemizer=context_phonemizer,
        tokenize=tokenize,
    )
    metadata = {
        "kind": "sentence-ending-context",
        "context_status": "ready",
        "generated_token_count": len(context_tokens),
        "timing_tokens": timing_tokens,
        "fallback_phonemes": "body-phonemes",
        "fallback_tokens": [9],
    }
    segment.phonemes = context_phonemes
    segment.tokens = context_tokens
    segment.engine_metadata = {_SENTENCE_ENDING_CONTEXT_META_KEY: metadata}

    class SmoothContextSession(_ContextSession):
        def infer(self, token_ids, *, style, speed, seed=None, language=None):
            result = super().infer(
                token_ids, style=style, speed=speed, seed=seed, language=language
            )
            return SimpleNamespace(audio=np.zeros_like(result.audio), timings=result.timings)

    session = SmoothContextSession([(4000, [0.0, *([1.0] * len(context_tokens)), 0.0])])
    generator = AudioGenerator(session, _Tokenizer(), inference_cache_enabled=False)
    trace = Trace()

    result = generator._generate_raw_audio_segments(
        [segment], np.zeros((2, 256), dtype=np.float32), 1.0, trace
    )

    audio = result[0].raw_audio
    assert audio is not None
    assert 0 < audio.size < 4000
    assert session.calls == [(context_tokens, "en-us")]
    assert metadata["timing_alignment_complete"] is True
    assert metadata["timing_model_position_count"] == len(context_tokens)
    assert metadata["timestamp_join_complete"] is True
    assert metadata["cut_applied"] is True
    assert trace.counters.get("sentence_ending_context_body_only_fallback", 0) == 0
    assert [
        (timing.text, timing.char_start, timing.char_end) for timing in result[0].word_timings
    ] == [("Wait", 0, 4)]


def test_sentence_ending_context_crop_preserves_terminal_audio_only() -> None:
    class MarkedSession(_ContextSession):
        def infer(self, token_ids, *, style, speed, seed=None, language=None):
            result = super().infer(
                token_ids, style=style, speed=speed, seed=seed, language=language
            )
            audio = np.zeros(result.audio.size, dtype=np.float32)
            audio[:600] = 2.0
            audio[1600:2300] = 0.25
            audio[2300:2400] = 0.75
            audio[3400:] = 3.0
            return SimpleNamespace(audio=audio, timings=result.timings)

    metadata = _phrase_metadata(cutter="timestamp-adaptive")
    metadata.update(
        {
            "kind": "sentence-ending-context",
            "context_status": "ready",
            "fallback_phonemes": "body-phonemes",
            "fallback_tokens": [9],
        }
    )
    session = MarkedSession([(4000, [1.0, 2.0, 3.0])])
    generator = AudioGenerator(session, _Tokenizer(), inference_cache_enabled=False)

    result = generator._generate_raw_audio_segments(
        [_sentence_context_segment(metadata)], np.zeros((2, 256), dtype=np.float32), 1.0
    )

    audio = result[0].raw_audio
    assert audio is not None
    assert audio.size < 4000
    assert audio.min() >= 0.0
    assert audio.max() < 1.0
    assert np.any(audio == 0.75)


def test_sentence_ending_context_word_timings_are_target_only_and_rebased() -> None:
    timing_tokens = [
        {
            "text": text,
            "phonemes": text,
            "whitespace": " ",
            "is_target": is_target,
            "char_start": char_start,
            "char_end": char_end,
            "model_token_count": 1,
            "model_span_token_count": 1,
        }
        for text, char_start, char_end, is_target in (
            ("The", 0, 3, True),
            ("ferry", 4, 9, True),
            ("docked.", 10, 17, True),
            ("The", None, None, False),
            ("scene", None, None, False),
        )
    ]
    segment = PhonemeSegment(
        id="ending:phoneme:1",
        segment_id="ending",
        phoneme_id=1,
        text="The ferry docked.",
        phonemes="context-phonemes",
        tokens=[1, 2, 3, 4, 5],
        lang="en-us",
        char_start=100,
        char_end=117,
        engine_metadata={_SENTENCE_ENDING_CONTEXT_META_KEY: {"timing_tokens": timing_tokens}},
    )
    generator, _ = _generator(inference_cache_enabled=False)

    timings = generator._map_pred_dur_to_word_timings(
        segment, np.asarray([0, 0.01, 0.02, 0.03, 0.02, 0.01, 0], dtype=np.float32), 4000
    )

    assert [timing.text for timing in timings] == ["The", "ferry", "docked."]
    assert [(timing.char_start, timing.char_end) for timing in timings] == [
        (100, 103),
        (104, 109),
        (110, 117),
    ]
    assert all(
        left.end_sample <= right.start_sample
        for left, right in zip(timings, timings[1:], strict=False)
    )


def test_parenthetical_context_join_keeps_target_timings_and_excludes_continuation() -> None:
    segment_text = "Wait (now)"
    phoneme_text = "wˈAt nˈWðˌə"

    def tokenize(value: str) -> list[int]:
        return [ord(character) for character in value]

    def context_phonemizer(text: str, language: str) -> SimpleNamespace:
        assert text == "Wait (now) The"
        assert language == "en-us"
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

    segment = PhonemeSegment(
        id="ending:parenthetical",
        segment_id="ending",
        phoneme_id=0,
        text=segment_text,
        phonemes="body-phonemes",
        tokens=[],
        lang="en-us",
        char_start=100,
        char_end=100 + len(segment_text),
    )
    _, token_ids, timing_tokens = phonemize_short_sentence_phrase(
        segment,
        "{segment} The",
        context_phonemizer=context_phonemizer,
        tokenize=tokenize,
    )
    assert [token["is_target"] for token in timing_tokens] == [True, True, True, True, False]
    assert sum(token["model_span_token_count"] for token in timing_tokens) == len(token_ids)
    segment.phonemes = phoneme_text
    segment.tokens = token_ids
    segment.engine_metadata = {
        _SENTENCE_ENDING_CONTEXT_META_KEY: {
            "generated_token_count": len(token_ids),
            "timing_tokens": timing_tokens,
        }
    }

    generator, _ = _generator(inference_cache_enabled=False)
    timings = generator._map_pred_dur_to_word_timings(
        segment,
        np.asarray([0.0, *([1.0] * len(token_ids)), 0.0], dtype=np.float32),
        10_000,
    )

    assert [timing.text for timing in timings] == ["Wait", "now"]
    assert [(timing.char_start, timing.char_end) for timing in timings] == [(100, 104), (106, 109)]
    assert all(timing.end_sample <= 10_000 for timing in timings)


def test_ambiguous_parenthesis_alignment_falls_back_to_body_only() -> None:
    phoneme_text = " ðˌə"

    def tokenize(value: str) -> list[int]:
        return [ord(character) for character in value]

    context_tokens = tokenize(phoneme_text)
    timing_tokens = [
        {
            "text": ")",
            "phonemes": "",
            "whitespace": " ",
            "is_target": True,
            "char_start": 0,
            "char_end": 1,
            "model_token_count": 0,
            "model_span_token_count": 1,
        },
        {
            "text": ")",
            "phonemes": "",
            "whitespace": " ",
            "is_target": True,
            "char_start": 1,
            "char_end": 2,
            "model_token_count": 0,
            "model_span_token_count": 1,
        },
        {
            "text": "The",
            "phonemes": "ðˌə",
            "whitespace": "",
            "is_target": False,
            "char_start": None,
            "char_end": None,
            "model_token_count": 3,
            "model_span_token_count": 3,
        },
    ]
    metadata = {
        "kind": "sentence-ending-context",
        "context_status": "ready",
        "generated_token_count": len(context_tokens),
        "timing_tokens": timing_tokens,
        "fallback_phonemes": "body-phonemes",
        "fallback_tokens": [9],
    }
    segment = PhonemeSegment(
        id="ending:ambiguous-parentheses",
        segment_id="ending",
        phoneme_id=0,
        text="))",
        phonemes="context-phonemes",
        tokens=context_tokens,
        lang="en-us",
        char_end=2,
        engine_metadata={_SENTENCE_ENDING_CONTEXT_META_KEY: metadata},
    )
    session = _ContextSession([(1800, [0.0, 1.0, 1.0, 1.0, 1.0, 0.0]), (600, [0.0, 1.0, 0.0])])
    generator = AudioGenerator(session, _Tokenizer(), inference_cache_enabled=False)
    trace = Trace()

    result = generator._generate_raw_audio_segments(
        [segment], np.zeros((2, 256), dtype=np.float32), 1.0, trace
    )

    assert session.calls == [(context_tokens, "en-us"), ([9], "en-us")]
    assert result[0].phonemes == "body-phonemes"
    assert result[0].tokens == [9]
    assert _SENTENCE_ENDING_CONTEXT_META_KEY not in (result[0].engine_metadata or {})
    assert trace.counters["sentence_ending_context_body_only_fallback"] == 1
    assert any("timing-model-position-mismatch" in warning for warning in trace.warnings)


def test_sentence_ending_context_crop_rebases_target_word_timings() -> None:
    metadata = _phrase_metadata(cutter="timestamp-adaptive")
    metadata.update(
        {
            "kind": "sentence-ending-context",
            "context_status": "ready",
            "fallback_phonemes": "body-phonemes",
            "fallback_tokens": [9],
        }
    )
    segment = _sentence_context_segment(metadata)
    segment.word_timings = [WordTiming("dock", 12, 16, 1600, 2400, segment.id)]
    generator = AudioGenerator(_ContextSession([]), _Tokenizer(), inference_cache_enabled=False)
    audio = np.arange(4000, dtype=np.float32)
    trace = Trace()

    cropped = generator._prepare_sentence_ending_context_audio(
        segment, audio, np.zeros((2, 256), dtype=np.float32), 1.0, metadata, trace=trace
    )

    left_cut = metadata["cut_left"]
    right_cut = metadata["cut_right"]
    assert isinstance(left_cut, int) and isinstance(right_cut, int)
    assert cropped.size == right_cut - left_cut
    assert segment.text == "The ferry docked."
    assert segment.phonemes == "context-phonemes"
    assert _SENTENCE_ENDING_CONTEXT_META_KEY in (segment.engine_metadata or {})
    assert len(segment.word_timings) == 1
    timing = segment.word_timings[0]
    assert timing.text == "dock"
    assert timing.char_start == 12 and timing.char_end == 16
    assert timing.start_sample == max(0, 1600 - left_cut)
    assert timing.end_sample == min(cropped.size, 2400 - left_cut)
    assert trace.counters["sentence_ending_context_cut_applied"] == 1


def test_sentence_ending_context_cut_errors_fall_back_to_body_only(monkeypatch) -> None:
    metadata = _phrase_metadata(cutter="timestamp-adaptive")
    metadata.update(
        {
            "kind": "sentence-ending-context",
            "context_status": "ready",
            "fallback_phonemes": "body-phonemes",
            "fallback_tokens": [9],
        }
    )

    def fail_cut(*_args, **_kwargs):
        raise IndexError("invalid boundary window")

    monkeypatch.setattr("pykokoro.audio_generator.cut_short_sentence_phrase_audio", fail_cut)
    session = _ContextSession([(4000, [1.0, 2.0, 3.0]), (600, [1.0])])
    generator = AudioGenerator(session, _Tokenizer(), inference_cache_enabled=False)
    trace = Trace()

    result = generator._generate_raw_audio_segments(
        [_sentence_context_segment(metadata)], np.zeros((2, 256), dtype=np.float32), 1.0, trace
    )

    assert session.calls == [([1, 2, 3], "en-us"), ([9], "en-us")]
    assert result[0].raw_audio is not None
    assert result[0].raw_audio.size == 600
    assert trace.counters["sentence_ending_context_body_only_fallback"] == 1
    assert trace.counters["sentence_ending_context_attempted"] == 1
    assert any("unsafe-context-boundary" in warning for warning in trace.warnings)


def test_sentence_ending_context_unsafe_cut_rerenders_body_only() -> None:
    metadata = _phrase_metadata(cutter="timestamp-adaptive", valid=False)
    metadata.update(
        {
            "kind": "sentence-ending-context",
            "context_status": "ready",
            "fallback_phonemes": "body-phonemes",
            "fallback_tokens": [9],
        }
    )
    session = _ContextSession([(4000, [1.0, 2.0, 3.0]), (600, [1.0])])
    generator = AudioGenerator(session, _Tokenizer(), inference_cache_enabled=False)
    trace = Trace()
    segment = _sentence_context_segment(metadata)

    result = generator._generate_raw_audio_segments(
        [segment], np.zeros((2, 256), dtype=np.float32), 1.0, trace, seed=42
    )

    audio = result[0].raw_audio
    assert audio is not None
    assert session.calls == [([1, 2, 3], "en-us"), ([9], "en-us")]
    assert session.seeds == [42, 42]
    np.testing.assert_array_equal(audio, np.arange(600, dtype=np.float32))
    assert result[0].phonemes == "body-phonemes"
    assert result[0].tokens == [9]
    assert _SENTENCE_ENDING_CONTEXT_META_KEY not in (result[0].engine_metadata or {})
    assert trace.counters["sentence_ending_context_body_only_fallback"] == 1
    assert trace.counters["sentence_ending_context_attempted"] == 1
    assert any("body-only" in warning for warning in trace.warnings)


@pytest.mark.parametrize(
    ("waveform", "cutter"),
    [
        (np.zeros(4000, dtype=np.float32), "energy-valley"),
        (np.ones(4000, dtype=np.float32), "timestamp-adaptive"),
    ],
)
def test_phrase_cut_success_uses_one_model_call(waveform, cutter) -> None:
    session = _PhraseSession(waveform)
    generator = AudioGenerator(session, _Tokenizer(), inference_cache_enabled=False)
    trace = Trace()
    audio, _ = generator._run_onnx("abc", np.zeros((2, 256), dtype=np.float32), 1.0, trace)
    segment = SimpleNamespace(
        text="Hi!",
        lang="en-us",
        phonemes="abc",
        tokens=[1, 2, 3],
        word_timings=[],
        engine_metadata={"__short_sentence": _phrase_metadata(cutter=cutter)},
    )

    result = generator._prepare_short_sentence_phrase_audio(
        segment, audio, np.zeros((2, 256), dtype=np.float32), 1.0, trace=trace
    )

    assert result.size > 0
    assert session.calls == 1
    assert trace.counters.get("short_sentence_cut_failure", 0) == 0


def test_preserve_silence_generates_and_crops_short_sentence_phrase() -> None:
    session = _PhraseSession(np.zeros(4000, dtype=np.float32))
    generator = AudioGenerator(session, _Tokenizer(), inference_cache_enabled=False)
    metadata = _phrase_metadata()
    segment = PhonemeSegment(
        id="phrase",
        segment_id="request",
        phoneme_id=0,
        text="Hi!",
        phonemes="abc",
        tokens=[1, 2, 3],
        engine_metadata={"__short_sentence": metadata},
    )

    result = generator._generate_raw_audio_segments(
        [segment],
        np.zeros((2, 256), dtype=np.float32),
        1.0,
        audio_output_policy=AudioOutputPolicy.PRESERVE_SILENCE,
    )

    assert session.calls == 1
    assert metadata["cut_applied"] is True
    assert result[0].raw_audio is not None
    assert 0 < result[0].raw_audio.size < session.audio.size


def test_invalid_timestamps_use_one_retry(monkeypatch) -> None:
    from pykokoro.short_sentence_handler import ShortSentenceApplication

    session = _PhraseSession(np.zeros(4000, dtype=np.float32))
    generator = AudioGenerator(session, _Tokenizer(), inference_cache_enabled=False)
    trace = Trace()
    audio, _ = generator._run_onnx("abc", np.zeros((2, 256), dtype=np.float32), 1.0, trace)
    retry_metadata = _phrase_metadata(valid=True)
    monkeypatch.setattr(
        "pykokoro.audio_generator.build_short_sentence_phrase_retry",
        lambda *args, **kwargs: ShortSentenceApplication("abc", [1, 2, 3], retry_metadata),
    )
    segment = SimpleNamespace(
        text="Hi!",
        lang="en-us",
        phonemes="abc",
        tokens=[1, 2, 3],
        word_timings=[],
        engine_metadata={"__short_sentence": _phrase_metadata(valid=False)},
    )

    result = generator._prepare_short_sentence_phrase_audio(
        segment, audio, np.zeros((2, 256), dtype=np.float32), 1.0, trace=trace
    )

    assert result.size > 0
    assert session.calls == 2
    assert trace.inference_summary()["short_sentence_phrase_retry"] == 1


def test_retry_failure_uses_one_retry_and_wrap_fallback(monkeypatch) -> None:
    from pykokoro.short_sentence_handler import ShortSentenceApplication

    session = _PhraseSession(np.zeros(4000, dtype=np.float32))
    generator = AudioGenerator(session, _Tokenizer(), inference_cache_enabled=False)
    trace = Trace()
    audio, _ = generator._run_onnx("abc", np.zeros((2, 256), dtype=np.float32), 1.0, trace)
    retry_metadata = _phrase_metadata(valid=False)
    monkeypatch.setattr(
        "pykokoro.audio_generator.build_short_sentence_phrase_retry",
        lambda *args, **kwargs: ShortSentenceApplication("abc", [1, 2, 3], retry_metadata),
    )
    segment = SimpleNamespace(
        text="Hi!",
        lang="en-us",
        phonemes="abc",
        tokens=[1, 2, 3],
        word_timings=[],
        engine_metadata={"__short_sentence": _phrase_metadata(valid=False)},
    )

    result = generator._prepare_short_sentence_phrase_audio(
        segment, audio, np.zeros((2, 256), dtype=np.float32), 1.0, trace=trace
    )

    assert result.size > 0
    assert session.calls == 3
    assert trace.inference_summary()["short_sentence_phrase_retry"] == 1
    assert trace.inference_summary()["short_sentence_wrap_fallback"] == 1


class _LanguageRouterSession(_Session):
    def __init__(self) -> None:
        super().__init__()
        self.resolved = SimpleNamespace(metadata={"runtime": {"layout": "language-router-onnx-v1"}})
        self.languages: list[str | None] = []

    def infer(self, token_ids, *, style, speed, seed=None, language=None):
        self.languages.append(language)
        return super().infer(token_ids, style=style, speed=speed, seed=seed)


def test_router_inference_cache_is_language_specific_and_traces_route() -> None:
    session = _LanguageRouterSession()
    generator = AudioGenerator(session, _Tokenizer())
    style = np.zeros((2, 256), dtype=np.float32)
    english_trace = Trace()
    german_trace = Trace()
    repeated_english_trace = Trace()

    generator._run_onnx("abc", style, 1.0, english_trace, language="en-US")
    generator._run_onnx("abc", style, 1.0, german_trace, language="de-DE")
    generator._run_onnx("abc", style, 1.0, repeated_english_trace, language="en-GB")

    assert session.calls == 2
    assert session.languages == ["en-US", "de-DE"]
    assert english_trace.inference[0]["acoustic_route"] == "en"
    assert german_trace.inference[0]["acoustic_route"] == "de"
    assert repeated_english_trace.inference[0]["cache_hit"] is True
