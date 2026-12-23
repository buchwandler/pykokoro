from collections.abc import Callable
from typing import assert_type

import numpy as np

from pykokoro import (
    AssetProgressCallback,
    AssetProgressEvent,
    AudioOutputPolicy,
    ConsoleAssetProgress,
    GenerationConfig,
    InnoEnrollmentOptions,
    KokoroSynthesizer,
    KokoroVoicePack,
    LexiconCapabilities,
    LexiconDiscoveryResult,
    ModelCapabilities,
    ModelDiscoveryResult,
    ReferenceVoice,
    RenderedSegment,
    RequestMeasure,
    SynthesisConfig,
    SynthesisSegment,
    VoiceCapabilities,
    VoiceEnrollerSpec,
    VoiceEnrollmentEngine,
    VoiceEnrollmentReadiness,
    VoiceEnrollmentReadinessStatus,
    discover_lexicons,
    discover_models,
    inspect_voice_enrollment_readiness,
)

config = SynthesisConfig(voice="af_sarah", generation=GenerationConfig(lang="en-us"))
sentence_ending_context_config = SynthesisConfig(
    voice="AV_brody",
    model_source="github",
    model_variant="akinvox-multispeaker-v1",
    generation=GenerationConfig(lang="en-us", enable_sentence_ending_context=True),
)
request = SynthesisSegment("line-1", "Hello.", "en-us", voice="af_sarah")
raw_config = SynthesisConfig(audio_output_policy=AudioOutputPolicy.RAW)
preserve_silence_config = SynthesisConfig(audio_output_policy=AudioOutputPolicy.PRESERVE_SILENCE)
reference_voice = ReferenceVoice(
    np.zeros((1, 256), dtype=np.float32),
    np.zeros((1, 1, 192), dtype=np.float32),
    np.ones((1, 1), dtype=np.bool_),
    "en-akinvox-cloning-v1",
    "model-fingerprint",
)
reference_request = SynthesisSegment("reference-1", "Hello.", "en-us", voice=reference_voice)
reference_config = SynthesisConfig(voice=reference_voice)

voice_pack = KokoroVoicePack.from_array(np.zeros((510, 1, 256), dtype=np.float32))
voice_pack_request = SynthesisSegment("voice-pack-1", "Hello.", "en-us", voice=voice_pack)
voice_pack_config = SynthesisConfig(voice=voice_pack)
inno_options = InnoEnrollmentOptions(fmax=8_000.0)
inno_enroller = VoiceEnrollerSpec(
    "inno-v0.2", "zero-shot-tuner", False, 3.0, 30.0, 10.0, "kokoro-voicepack-v1"
)
engine: VoiceEnrollmentEngine = "inno"
enrolled_voice = KokoroSynthesizer().enroll_voice("reference.wav", engine=engine)
measurement = KokoroSynthesizer().measure_request(request, maximum=10)
assert_type(AssetProgressCallback, type[AssetProgressCallback])
assert_type(AssetProgressEvent, type[AssetProgressEvent])
assert_type(ConsoleAssetProgress, type[ConsoleAssetProgress])
assert_type(ModelCapabilities, type[ModelCapabilities])
assert_type(ModelDiscoveryResult, type[ModelDiscoveryResult])
assert_type(VoiceCapabilities, type[VoiceCapabilities])
assert_type(VoiceEnrollmentReadiness, type[VoiceEnrollmentReadiness])
assert_type(VoiceEnrollerSpec, type[VoiceEnrollerSpec])
assert_type(KokoroVoicePack, type[KokoroVoicePack])
assert_type(InnoEnrollmentOptions, type[InnoEnrollmentOptions])
model_discoverer: Callable[..., ModelDiscoveryResult] = discover_models
assert_type(model_discoverer, Callable[..., ModelDiscoveryResult])
readiness_inspector: Callable[..., VoiceEnrollmentReadiness] = inspect_voice_enrollment_readiness
assert_type(readiness_inspector, Callable[..., VoiceEnrollmentReadiness])
readiness_status: VoiceEnrollmentReadinessStatus = "unknown"
assert_type(readiness_status, VoiceEnrollmentReadinessStatus)
assert_type(LexiconCapabilities, type[LexiconCapabilities])
assert_type(LexiconDiscoveryResult, type[LexiconDiscoveryResult])
lexicon_discoverer: Callable[..., LexiconDiscoveryResult] = discover_lexicons
assert_type(lexicon_discoverer, Callable[..., LexiconDiscoveryResult])
assert_type(KokoroSynthesizer, type[KokoroSynthesizer])
assert_type(RenderedSegment, type[RenderedSegment])
assert_type(SynthesisConfig, type[SynthesisConfig])
assert_type(AudioOutputPolicy, type[AudioOutputPolicy])
assert_type(raw_config.audio_output_policy, AudioOutputPolicy)
assert_type(preserve_silence_config.audio_output_policy, AudioOutputPolicy)
assert_type(ReferenceVoice, type[ReferenceVoice])
assert_type(reference_request, SynthesisSegment)
assert_type(reference_config, SynthesisConfig)
assert_type(voice_pack, KokoroVoicePack)
assert_type(voice_pack_request, SynthesisSegment)
assert_type(voice_pack_config, SynthesisConfig)
assert_type(inno_options, InnoEnrollmentOptions)
assert_type(inno_enroller, VoiceEnrollerSpec)
assert_type(enrolled_voice, KokoroVoicePack | ReferenceVoice)
assert_type(request, SynthesisSegment)
assert_type(config, SynthesisConfig)
assert_type(sentence_ending_context_config, SynthesisConfig)
assert_type(sentence_ending_context_config.generation.enable_sentence_ending_context, bool)
assert_type(measurement, RequestMeasure)
