from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pytest

from pykokoro import AudioOutputPolicy, SynthesisInputTooLongError
from pykokoro.error_diagnostics import error_diagnostic
from pykokoro.exceptions import BackendError, ConfigurationError, InvalidVoiceError
from pykokoro.generation_config import GenerationConfig
from pykokoro.prepared_g2p import PreparedSynthesis
from pykokoro.request_renderer import OnnxRequestRenderer
from pykokoro.short_sentence_handler import ShortSentenceConfig
from pykokoro.synthesis_config import SynthesisConfig
from pykokoro.synthesis_types import (
    LinguisticToken,
    SayAsSpan,
    SynthesisRequest,
    SynthesisSegment,
)
from pykokoro.types import G2PAlignmentToken, PhonemeSegment, WordTiming
from pykokoro.voice_level import VoiceLevelConfig


class FakeG2PAdapter:
    def __init__(self) -> None:
        self.context_calls: list[tuple[str, str]] = []
        self.context_annotations: tuple[object, ...] = ()
        self.decoded: list[tuple[tuple[int, ...], str]] = []

    def phonemize_context(
        self,
        text: str,
        language: str,
        config: SynthesisConfig,
        annotations: tuple[LinguisticToken, ...] = (),
    ) -> object:
        self.context_calls.append((text, language))
        self.context_annotations = tuple(annotations)
        return object()

    def ids_to_phonemes(self, token_ids: list[int] | tuple[int, ...], target_model: str) -> str:
        self.decoded.append((tuple(token_ids), target_model))
        return f"phonemes:{','.join(str(token_id) for token_id in token_ids)}"


class FakeBackend:
    def __init__(self) -> None:
        self.closed = False
        self.preprocessed: list[PhonemeSegment] = []
        self.generated: list[PhonemeSegment] = []
        self.postprocess_options: dict[str, object] = {}

        self.audio = np.asarray([0.25, -0.25, 0.5], dtype=np.float32)
        self.postprocess_transform = lambda audio: audio
        self.preprocess_policy: AudioOutputPolicy | None = None
        self.sentence_ending_context_enabled: bool | None = None
        self.context_annotations: tuple[object, ...] = ()
        self.generation_policy: AudioOutputPolicy | None = None

    def resolve_voice_style(self, voice: str) -> str:
        return f"style:{voice}"

    def preprocess_segments(self, segments, enable_short_sentence, **kwargs):
        self.preprocessed = segments
        self.context_phonemizer = kwargs["context_phonemizer"]
        self.preprocess_policy = kwargs["audio_output_policy"]
        self.sentence_ending_context_enabled = kwargs["enable_sentence_ending_context"]
        self.context_annotations = tuple(kwargs["context_annotations"])
        return segments

    def generate_raw_audio_segments(self, segments, voice_style, speed, **kwargs):
        self.generated = segments
        self.generation_policy = kwargs["audio_output_policy"]
        voice_name = kwargs["default_voice_name"]
        assert voice_style == f"style:{voice_name}"
        assert speed == 1.0
        for segment in segments:
            segment.raw_audio = self.audio.copy()
            segment.word_timings = [WordTiming("Hello", 0, 5, 0, 2, segment.id)]
        return segments

    def postprocess_audio_segments(self, segments, *, trim_silence, **kwargs):
        self.postprocess_options = {"trim_silence": trim_silence, **kwargs}
        self.postprocess_policy = kwargs["audio_output_policy"]
        for segment in segments:
            segment.processed_audio = self.postprocess_transform(segment.raw_audio)
        return segments

    def close(self) -> None:
        self.closed = True


def _config(**kwargs: Any) -> SynthesisConfig:
    return SynthesisConfig(
        voice="af_heart",
        model_source="github",
        model_variant="v1.0",
        generation=GenerationConfig(lang="en-us"),
        **kwargs,
    )


def test_raw_policy_disables_akinvox_narration_context_selection() -> None:
    request = SynthesisSegment("raw-context", "One sentence.", "en-us", voice="AV_julia")
    config = dataclasses.replace(_config(), model_variant="akinvox-multispeaker-v1")
    raw_config = dataclasses.replace(config, audio_output_policy=AudioOutputPolicy.RAW)
    preserve_config = dataclasses.replace(
        config, audio_output_policy=AudioOutputPolicy.PRESERVE_SILENCE
    )

    assert OnnxRequestRenderer._akinvox_narration_context_counts(request, config) == (1, 2)
    assert OnnxRequestRenderer._akinvox_narration_context_counts(request, preserve_config) == (
        1,
        2,
    )
    assert OnnxRequestRenderer._akinvox_narration_context_counts(request, raw_config) is None


@pytest.mark.parametrize(
    ("voice", "phonemes", "policy", "enabled", "expected"),
    [
        ("AV_brody", None, AudioOutputPolicy.PROCESSED, True, True),
        ("AV_brody", None, AudioOutputPolicy.PROCESSED, False, False),
        ("AV_ariala", None, AudioOutputPolicy.PROCESSED, True, True),
        ("AV_david", None, AudioOutputPolicy.PROCESSED, True, True),
        ("AV_elliott", None, AudioOutputPolicy.PROCESSED, True, True),
        ("AV_ralph", None, AudioOutputPolicy.PROCESSED, True, True),
        ("AV_cori", None, AudioOutputPolicy.PROCESSED, True, False),
        ("AV_brody", "caller-phonemes", AudioOutputPolicy.PROCESSED, True, False),
        ("AV_brody", None, AudioOutputPolicy.RAW, True, False),
    ],
)
def test_renderer_scopes_sentence_ending_context_selection(
    voice: str,
    phonemes: str | None,
    policy: AudioOutputPolicy,
    enabled: bool,
    expected: bool,
) -> None:
    backend = FakeBackend()
    renderer = OnnxRequestRenderer(FakeG2PAdapter(), backend_factory=lambda _config: backend)
    request = SynthesisSegment("ending-selection", "Hello", "en-us", voice=voice, phonemes=phonemes)
    prepared = PreparedSynthesis(
        request_id=request.id,
        text=request.text,
        language=request.language,
        voice=voice,
        phonemes="body-phonemes",
        token_ids=(1, 2, 3),
    )
    config = dataclasses.replace(
        _config(),
        voice=voice,
        model_variant="akinvox-multispeaker-v1",
        generation=GenerationConfig(lang="en-us", enable_sentence_ending_context=enabled),
        audio_output_policy=policy,
        return_trace=True,
    )

    renderer.render(prepared, request, config)

    assert backend.sentence_ending_context_enabled is expected


def test_renderer_keeps_linguistic_tokens_for_sentence_context_g2p() -> None:
    token = LinguisticToken(0, 5, text="Hello", pos="INTJ", tag="UH")
    request = SynthesisSegment(
        "ending-annotations",
        "Hello",
        "en-us",
        voice="AV_brody",
        tokens=(token,),
    )
    prepared = PreparedSynthesis(
        request_id=request.id,
        text=request.text,
        language=request.language,
        voice="AV_brody",
        phonemes="həlˈoʊ",
        token_ids=(1, 2, 3),
    )
    adapter = FakeG2PAdapter()
    backend = FakeBackend()
    renderer = OnnxRequestRenderer(adapter, backend_factory=lambda _config: backend)
    config = dataclasses.replace(
        _config(),
        voice="AV_brody",
        model_variant="akinvox-multispeaker-v1",
        return_trace=True,
    )

    renderer.render(prepared, request, config)

    assert backend.sentence_ending_context_enabled is True
    assert backend.context_annotations == (token,)
    backend.context_phonemizer("Hello The next scene begins now.", "en-us", (token,))
    assert adapter.context_annotations == (token,)


def _render_audio_with_policy(backend: FakeBackend, policy: AudioOutputPolicy):
    request = SynthesisSegment("raw-waveform", "Hello", "en-us", voice="af_sarah")
    prepared = PreparedSynthesis(
        request_id=request.id,
        text=request.text,
        language=request.language,
        voice="af_sarah",
        phonemes="həlˈoʊ",
        token_ids=(1, 2, 3),
    )
    renderer = OnnxRequestRenderer(FakeG2PAdapter(), backend_factory=lambda _config: backend)
    return renderer.render(
        prepared,
        request,
        _config(
            audio_output_policy=policy,
            return_trace=True,
            voice_level=VoiceLevelConfig(mode="calibrated", gain_db=-2.5),
        ),
    )


@pytest.mark.parametrize("tail", ["distinctive", "silent"])
def test_raw_policy_preserves_complete_inference_waveform_and_trace(tail: str) -> None:
    backend = FakeBackend()
    audio = np.linspace(-0.9, 0.9, 61_800, dtype=np.float32)
    if tail == "distinctive":
        audio[-8:] = [0.11, -0.22, 0.33, -0.44, 0.55, -0.66, 0.77, -0.88]
    else:
        audio[-9_600:] = 0.0
    backend.audio = audio

    rendered = _render_audio_with_policy(backend, AudioOutputPolicy.RAW)

    np.testing.assert_array_equal(rendered.audio, audio)
    assert rendered.trace is not None
    assert rendered.trace.model["audio_output_policy"] == "raw"
    assert rendered.trace.model["narration_context_applied"] is False
    assert rendered.trace.model["short_sentence_mode"] == "off"
    assert rendered.trace.model["short_sentence_cut_applied"] is False
    assert rendered.trace.model["silence_trim_applied"] is False
    assert rendered.trace.model["voice_level_applied"] is False
    assert rendered.trace.model["inference_samples"] == len(audio)
    assert rendered.trace.model["returned_samples"] == len(audio)
    assert rendered.trace.model["sample_count_preserved"] is True
    assert rendered.trace.model["sample_values_preserved"] is True
    assert rendered.short_sentence_mode == "off"
    assert rendered.voice_level_applications[0].applied is False
    assert backend.preprocess_policy is AudioOutputPolicy.RAW
    assert backend.generation_policy is AudioOutputPolicy.RAW
    assert backend.postprocess_policy is AudioOutputPolicy.RAW
    assert backend.postprocess_options["trim_silence"] is False
    voice_level_config = backend.postprocess_options["voice_level_config"]
    assert isinstance(voice_level_config, VoiceLevelConfig)
    assert voice_level_config.mode == "off"


def test_preserve_silence_does_not_enforce_raw_sample_identity() -> None:
    backend = FakeBackend()
    audio = np.linspace(-0.9, 0.9, 32, dtype=np.float32)
    backend.audio = audio
    backend.postprocess_transform = lambda waveform: waveform[:-1] * 0.99

    rendered = _render_audio_with_policy(backend, AudioOutputPolicy.PRESERVE_SILENCE)

    np.testing.assert_array_equal(rendered.audio, audio[:-1] * 0.99)
    assert rendered.trace is not None
    assert rendered.trace.model["audio_output_policy"] == "preserve_silence"
    assert rendered.trace.model["silence_trim_allowed"] is False
    assert rendered.trace.model["silence_trim_applied"] is False
    assert "sample_count_preserved" not in rendered.trace.model
    assert "sample_values_preserved" not in rendered.trace.model
    assert "voice_level_applied" not in rendered.trace.model
    assert backend.postprocess_options["trim_silence"] is False
    assert rendered.voice_level_applications[0].applied is True
    voice_level_config = backend.postprocess_options["voice_level_config"]
    assert isinstance(voice_level_config, VoiceLevelConfig)
    assert voice_level_config.mode == "calibrated"


@pytest.mark.parametrize(
    ("mutation", "message"),
    [("drop", "changed sample count"), ("gain", "changed sample values")],
)
def test_raw_policy_rejects_postprocess_mutation(mutation: str, message: str) -> None:
    backend = FakeBackend()
    backend.audio = np.linspace(-0.9, 0.9, 32, dtype=np.float32)
    if mutation == "drop":
        backend.postprocess_transform = lambda audio: audio[:-1]
    else:
        backend.postprocess_transform = lambda audio: audio * 0.99

    with pytest.raises(BackendError, match=message):
        _render_audio_with_policy(backend, AudioOutputPolicy.RAW)


def test_backend_factory_forwards_cache_and_refresh_options(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    import pykokoro.onnx_backend as onnx_backend

    captured: dict[str, Any] = {}

    class Backend:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)

    monkeypatch.setattr(onnx_backend, "Kokoro", Backend)
    renderer = OnnxRequestRenderer(FakeG2PAdapter())

    renderer._create_backend(_config(cache_dir=tmp_path, refresh_model_assets=True))

    assert captured["cache_dir"] == tmp_path
    assert captured["refresh_model_assets"] is True
    assert renderer._backend_configuration_key(_config()) != renderer._backend_configuration_key(
        _config(refresh_model_assets=True)
    )


def test_renderer_keeps_one_request_independent_and_rebases_timings() -> None:
    adapter = FakeG2PAdapter()
    backend = FakeBackend()
    factory_configs: list[SynthesisConfig] = []
    backend = FakeBackend()

    def backend_factory(config: SynthesisConfig) -> FakeBackend:
        factory_configs.append(config)
        return backend

    renderer = OnnxRequestRenderer(adapter, backend_factory=backend_factory)
    request = SynthesisSegment("request-1", "Hello", "en-us", voice="af_sarah")
    prepared = PreparedSynthesis(
        request_id=request.id,
        text=request.text,
        language=request.language,
        voice="af_sarah",
        phonemes="həlˈoʊ",
        token_ids=(1, 2, 3),
        alignment_tokens=(
            G2PAlignmentToken(
                "Hello",
                "həlˈoʊ",
                char_start=0,
                char_end=5,
                pronunciation_source="local-g2lex",
                pronunciation_provider="file",
                pronunciation_lexicon_id="en-us:fixture",
                pronunciation_source_details={
                    "source_path": "/tmp/fixture.g2lex",
                    "sha256": "sha256:" + "a" * 64,
                },
            ),
        ),
        diagnostics=("frontend note",),
    )

    rendered = renderer.render(
        prepared,
        request,
        _config(
            return_trace=True,
            voice_level=VoiceLevelConfig(mode="calibrated", gain_db=-2.5),
            waveform_validation="strict",
        ),
    )

    assert rendered.id == request.id
    assert rendered.audio.dtype == np.float32
    assert rendered.audio.tolist() == [0.25, -0.25, 0.5]
    assert rendered.sample_rate == 24_000
    assert rendered.voice == "af_sarah"
    assert rendered.token_ids == (1, 2, 3)
    assert rendered.word_timings == (WordTiming("Hello", 0, 5, 0, 2, request.id),)
    assert rendered.diagnostics == ("frontend note",)
    assert rendered.synthesis_identity is not None
    assert rendered.synthesis_identity.voice == "af_sarah"
    assert rendered.synthesis_identity.language == "en-us"
    assert rendered.synthesis_identity.voice_level_gain_db == -2.5
    assert len(rendered.synthesis_identity.cache_key) == 64
    assert len(rendered.voice_level_applications) == 1
    assert rendered.voice_level_applications[0].applied is True
    assert rendered.voice_level_applications[0].gain_db == -2.5
    assert rendered.voice_level_applications[0].source == "override"

    assert rendered.short_sentence_mode is None
    assert rendered.trace is not None
    assert (
        rendered.trace.model["pronunciation_alignment"][0]["pronunciation_source"] == "local-g2lex"
    )
    assert (
        rendered.trace.model["pronunciation_alignment"][0]["pronunciation_source_details"]["sha256"]
        == "sha256:" + "a" * 64
    )
    assert rendered.trace.warnings == ["frontend note"]
    assert rendered.trace.model["audio_output_policy"] == "processed"
    assert rendered.trace.model["silence_trim_allowed"] is True
    assert rendered.trace.model["silence_trim_applied"] is False
    assert backend.preprocessed[0].tokens == [1, 2, 3]
    assert factory_configs[0].voice == "af_sarah"
    assert factory_configs[0].waveform_validation == "strict"
    assert backend.postprocess_options["trim_silence"] is False
    voice_level_config = backend.postprocess_options["voice_level_config"]
    assert isinstance(voice_level_config, VoiceLevelConfig)
    assert voice_level_config.mode == "calibrated"
    assert voice_level_config.gain_db == -2.5
    assert backend.context_phonemizer("context", "en-us") is not None
    assert adapter.context_calls == [("context", "en-us")]

    renderer.close()
    assert backend.closed


def test_renderer_traces_say_as_projection_and_identity_semantics() -> None:
    text = "Hello ART"
    start = text.index("ART")
    request = SynthesisRequest(
        id="say-as-trace",
        text=text,
        language="en-us",
        voice="af_sarah",
        say_as=(SayAsSpan(start, start + len("ART"), "characters"),),
    )
    prepared = PreparedSynthesis(
        request_id=request.id,
        text=text,
        language=request.language,
        voice="af_sarah",
        phonemes="həloʊ",
        token_ids=(1, 2, 3),
        alignment_tokens=(G2PAlignmentToken(text, "həloʊ", char_start=0, char_end=len(text)),),
    )
    renderer = OnnxRequestRenderer(FakeG2PAdapter(), backend_factory=lambda config: FakeBackend())

    rendered = renderer.render(prepared, request, _config(return_trace=True))

    assert rendered.trace is not None
    assert rendered.trace.frontend["say_as"] == [
        {
            "start": start,
            "end": start + len("ART"),
            "interpret_as": "characters",
            "canonical": "ART",
            "frontend": "A R T",
        }
    ]
    assert rendered.synthesis_identity is not None
    assert rendered.synthesis_identity.say_as == (
        (start, start + len("ART"), "characters", None, None),
    )


def test_renderer_traces_full_parenthesized_say_as_projection() -> None:
    text = "Hello (A R T)"
    surface = "(A R T)"
    start = text.index(surface)
    end = start + len(surface)
    span = SayAsSpan(start, end, "characters")
    request = SynthesisRequest(
        id="parenthetical-say-as-trace",
        text=text,
        language="en-us",
        voice="af_sarah",
        say_as=(span,),
    )
    prepared = PreparedSynthesis(
        request_id=request.id,
        text=text,
        language=request.language,
        voice="af_sarah",
        phonemes="letters",
        token_ids=(1, 2, 3),
        alignment_tokens=(G2PAlignmentToken(text, "letters", char_start=0, char_end=len(text)),),
    )

    class ParentheticalTimingBackend(FakeBackend):
        def generate_raw_audio_segments(self, segments, voice_style, speed, **kwargs):
            result = super().generate_raw_audio_segments(segments, voice_style, speed, **kwargs)
            for segment in result:
                timing_start = segment.text.index("(A R T)")
                timing_end = timing_start + len("(A R T)")
                segment.word_timings = [
                    WordTiming("(A R T)", timing_start, timing_end, 0, 2, segment.id)
                ]
            return result

    backend = ParentheticalTimingBackend()
    renderer = OnnxRequestRenderer(FakeG2PAdapter(), backend_factory=lambda config: backend)

    rendered = renderer.render(prepared, request, _config(return_trace=True))

    assert rendered.trace is not None
    assert rendered.trace.frontend["say_as"] == [
        {
            "start": start,
            "end": end,
            "interpret_as": "characters",
            "canonical": surface,
            "frontend": "(A R T)",
        }
    ]
    assert rendered.synthesis_identity is not None
    assert rendered.synthesis_identity.say_as == ((start, end, "characters", None, None),)
    timing = rendered.word_timings[0]
    assert (timing.text, timing.char_start, timing.char_end) == (surface, start, end)
    assert rendered.text[timing.char_start : timing.char_end] == surface


def test_renderer_word_timings_remain_in_canonical_say_as_coordinates() -> None:
    class CharacterTimingBackend(FakeBackend):
        def generate_raw_audio_segments(self, segments, voice_style, speed, **kwargs):
            result = super().generate_raw_audio_segments(segments, voice_style, speed, **kwargs)
            for segment in result:
                start = segment.text.index("ART")
                end = start + len("ART")
                segment.word_timings = [WordTiming("ART", start, end, 0, 2, segment.id)]
            return result

    request = SynthesisRequest(
        "canonical-timing",
        "ART",
        "en-us",
        voice="af_sarah",
        say_as=(SayAsSpan(0, 3, "characters"),),
    )
    prepared = PreparedSynthesis(
        request_id=request.id,
        text=request.text,
        language=request.language,
        voice="af_sarah",
        phonemes="letters",
        token_ids=(1, 2, 3),
        alignment_tokens=(G2PAlignmentToken("ART", "letters", char_start=0, char_end=3),),
    )
    renderer = OnnxRequestRenderer(
        FakeG2PAdapter(), backend_factory=lambda config: CharacterTimingBackend()
    )

    rendered = renderer.render(prepared, request, _config())

    timing = rendered.word_timings[0]
    assert (timing.text, timing.char_start, timing.char_end) == ("ART", 0, 3)
    assert rendered.text[timing.char_start : timing.char_end] == timing.text
    assert "-" not in timing.text


def test_reference_inference_failure_keeps_inference_stage() -> None:
    from pykokoro.reference_voice import ReferenceVoice

    reference = ReferenceVoice(
        style=np.zeros((1, 256), dtype=np.float32),
        memory=np.ones((1, 2, 192), dtype=np.float32),
        memory_mask=np.ones((1, 2), dtype=np.bool_),
        model_id="en-akinvox-cloning-v1",
        model_fingerprint="model-fingerprint",
    )

    class BrokenReferenceBackend(FakeBackend):
        def generate_reference_audio_segments(self, *args: object, **kwargs: object) -> object:
            raise RuntimeError("reference provider execution failed")

    request = SynthesisSegment("reference-inference", "Hello", "en-us", voice=reference)
    prepared = PreparedSynthesis(
        request_id=request.id,
        text=request.text,
        language=request.language,
        voice=None,
        phonemes="hello",
        token_ids=(1, 2, 3),
    )
    backend = BrokenReferenceBackend()
    renderer = OnnxRequestRenderer(FakeG2PAdapter(), backend_factory=lambda _: backend)
    config = SynthesisConfig(
        model_variant="en-akinvox-cloning-v1",
        voice=reference,
        generation=GenerationConfig(lang="en-us"),
    )

    with pytest.raises(BackendError, match="reference provider execution failed") as caught:
        renderer.render(prepared, request, config)

    assert caught.value.stage == "inference"
    assert caught.value.native_error_type == "RuntimeError"
    assert caught.value.native_error_message == "reference provider execution failed"
    diagnostic = error_diagnostic(caught.value)
    assert diagnostic["cause"]["message"] == "reference provider execution failed"  # type: ignore[index]


def test_renderer_rejects_oversized_request_before_model_inference() -> None:
    adapter = FakeG2PAdapter()
    backend = FakeBackend()
    renderer = OnnxRequestRenderer(adapter, backend_factory=lambda config: backend)
    text = "x" * 511
    request = SynthesisSegment("long-request", text, "en-us")
    prepared = PreparedSynthesis(
        request_id=request.id,
        text=request.text,
        language=request.language,
        voice="af_heart",
        phonemes=text,
        token_ids=tuple(range(511)),
    )

    with pytest.raises(SynthesisInputTooLongError) as raised:
        renderer.render(prepared, request, _config())

    assert raised.value.text_length == len(text)
    assert raised.value.token_count == 511
    assert raised.value.max_tokens == 510
    assert backend.generated == []


def test_named_router_voice_language_is_validated_before_style_resolution() -> None:
    class VoiceLanguageBackend(FakeBackend):
        def __init__(self) -> None:
            super().__init__()
            self.style_resolution_called = False
            self.validated: tuple[str, str] | None = None

        def validate_voice_language(self, voice: str, language: str) -> None:
            self.validated = (voice, language)
            raise ConfigurationError("voice does not support requested language")

        def resolve_voice_style(self, voice: str) -> str:
            self.style_resolution_called = True
            return super().resolve_voice_style(voice)

    request = SynthesisSegment("router-voice", "Hello", "en-us", voice="AV_julia")
    prepared = PreparedSynthesis(
        request_id=request.id,
        text=request.text,
        language=request.language,
        voice=request.voice,
        phonemes="hello",
        token_ids=(1, 2),
    )
    backend = VoiceLanguageBackend()
    renderer = OnnxRequestRenderer(FakeG2PAdapter(), backend_factory=lambda _: backend)

    with pytest.raises(ConfigurationError, match="requested language"):
        renderer.render(prepared, request, _config())

    assert backend.validated == ("AV_julia", "en-us")
    assert not backend.style_resolution_called


def test_renderer_reports_invalid_voice_as_typed_error() -> None:
    class MissingVoiceBackend(FakeBackend):
        def resolve_voice_style(self, voice: str) -> str:
            raise KeyError(voice)

    request = SynthesisSegment("bad-voice", "Hello", "en-us", voice="not-a-voice")
    prepared = PreparedSynthesis(
        request_id=request.id,
        text=request.text,
        language=request.language,
        voice=request.voice,
        phonemes="hello",
        token_ids=(1, 2),
    )
    renderer = OnnxRequestRenderer(
        FakeG2PAdapter(), backend_factory=lambda config: MissingVoiceBackend()
    )

    with pytest.raises(InvalidVoiceError, match="not-a-voice"):
        renderer.render(prepared, request, _config())


def test_renderer_propagates_configuration_error_from_voice_resolution() -> None:
    class ConfigurationFailureBackend(FakeBackend):
        def resolve_voice_style(self, voice: str) -> str:
            raise ConfigurationError("invalid model catalog configuration")

    request = SynthesisSegment("bad-catalog", "Hello", "en-us", voice="af_heart")
    prepared = PreparedSynthesis(
        request_id=request.id,
        text=request.text,
        language=request.language,
        voice=request.voice,
        phonemes="hello",
        token_ids=(1, 2),
    )
    renderer = OnnxRequestRenderer(
        FakeG2PAdapter(), backend_factory=lambda config: ConfigurationFailureBackend()
    )

    with pytest.raises(ConfigurationError, match="model catalog") as raised:
        renderer.render(prepared, request, _config())
    assert not isinstance(raised.value, InvalidVoiceError)


def test_renderer_checks_capacity_after_frontend_postprocessing() -> None:
    class ExpandingBackend(FakeBackend):
        def preprocess_segments(self, segments, enable_short_sentence, **kwargs):
            result = super().preprocess_segments(segments, enable_short_sentence, **kwargs)
            result[0].tokens.append(511)
            return result

    backend = ExpandingBackend()
    renderer = OnnxRequestRenderer(FakeG2PAdapter(), backend_factory=lambda config: backend)
    request = SynthesisSegment("expanded", "Hello", "en-us")
    prepared = PreparedSynthesis(
        request_id=request.id,
        text=request.text,
        language=request.language,
        voice="af_heart",
        phonemes="hello",
        token_ids=tuple(range(510)),
    )

    with pytest.raises(SynthesisInputTooLongError) as raised:
        renderer.render(prepared, request, _config())

    assert raised.value.token_count == 511
    assert raised.value.max_tokens == 510
    assert backend.generated == []


@pytest.mark.parametrize(
    "policy", [AudioOutputPolicy.PROCESSED, AudioOutputPolicy.PRESERVE_SILENCE]
)
def test_rendered_result_exposes_short_sentence_mode_without_context_text(
    policy: AudioOutputPolicy,
) -> None:
    class WrappedBackend(FakeBackend):
        def preprocess_segments(self, segments, enable_short_sentence, **kwargs):
            result = super().preprocess_segments(segments, enable_short_sentence, **kwargs)
            result[0].engine_metadata = {
                "__short_sentence": {
                    "kind": "wrap",
                    "phrase_template": "synthetic context around {segment}",
                }
            }
            return result

    request = SynthesisSegment("wrapped", "Hello", "en-us")
    prepared = PreparedSynthesis(
        request_id=request.id,
        text=request.text,
        language=request.language,
        voice="af_heart",
        phonemes="həlˈoʊ",
        token_ids=(1, 2, 3),
    )
    renderer = OnnxRequestRenderer(
        FakeG2PAdapter(), backend_factory=lambda config: WrappedBackend()
    )
    result = renderer.render(
        prepared,
        request,
        _config(
            short_sentence_config=ShortSentenceConfig(resolve_mode="wrap"),
            audio_output_policy=policy,
            return_trace=True,
        ),
    )

    assert result.text == request.text
    assert result.phonemes == prepared.phonemes
    assert result.short_sentence_mode == "wrap"
    assert result.trace is not None
    assert result.trace.model["audio_output_policy"] == policy.value
    assert result.trace.model["silence_trim_allowed"] is (policy is AudioOutputPolicy.PROCESSED)
    assert result.trace.model["silence_trim_applied"] is False
    if policy is AudioOutputPolicy.PRESERVE_SILENCE:
        assert "sample_count_preserved" not in result.trace.model
        assert "voice_level_applied" not in result.trace.model
    assert result.synthesis_identity is not None
    assert result.synthesis_identity.resolved_short_sentence_mode == "wrap"
    assert "synthetic context" not in result.synthesis_identity.short_sentence
