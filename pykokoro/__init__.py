"""Public API for the request-centric Kokoro synthesis engine."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .api_contract import REQUEST_API_VERSION, RequestApiContract, request_api_contract
from .error_diagnostics import ERROR_DIAGNOSTICS_VERSION, error_diagnostic

if TYPE_CHECKING:
    from .asset_progress import (
        AssetProgressCallback,
        AssetProgressEvent,
        ConsoleAssetProgress,
    )
    from .discovery import (
        ModelCapabilities,
        ModelDiscoveryResult,
        VoiceCapabilities,
        VoiceEnrollerSpec,
        VoiceEnrollmentReadiness,
        VoiceEnrollmentReadinessStatus,
        discover_models,
        inspect_voice_enrollment_readiness,
    )
    from .lexicon_discovery import (
        LexiconCapabilities,
        LexiconDiscoveryResult,
        discover_lexicons,
    )
    from .synthesizer import KokoroSynthesizer

from .exceptions import (
    AlignmentError,
    BackendError,
    CapabilityError,
    ConfigurationError,
    EmptyTextError,
    InvalidLanguageError,
    InvalidLinguisticTokensError,
    InvalidModelError,
    InvalidPronunciationError,
    InvalidRequestError,
    InvalidVoiceError,
    KokoroError,
    PyKokoroError,
    SynthesisError,
    SynthesisInputTooLongError,
    SynthesisStateError,
    UnsupportedFeatureError,
)
from .generation_config import GenerationConfig
from .language_routing import LanguageRoutingConfig
from .reference_voice import ReferenceVoice
from .short_sentence_handler import ShortSentenceConfig
from .synthesis_config import AudioOutputPolicy, LongTextSplitMode, SynthesisConfig
from .synthesis_identity import SynthesisIdentity, build_synthesis_identity
from .synthesis_types import (
    LinguisticToken,
    PronunciationOverride,
    RenderedSegment,
    RequestMeasure,
    SayAsSpan,
    SynthesisRequest,
    SynthesisSegment,
    VoiceConditioning,
)
from .tokenizer import TokenizerConfig
from .types import WordTiming
from .voice_enrollment import InnoEnrollmentOptions, VoiceEnrollmentEngine
from .voice_level import VoiceLevelApplication, VoiceLevelConfig
from .voice_manager import VoiceBlend
from .voice_pack import KokoroVoicePack

try:
    from ._version import __version__, __version_tuple__
except ImportError:
    __version__ = "0.10.0"
    __version_tuple__ = (0, 10, 0)


def __getattr__(name: str) -> Any:
    if name in {"AssetProgressEvent", "AssetProgressCallback", "ConsoleAssetProgress"}:
        from .asset_progress import AssetProgressCallback, AssetProgressEvent, ConsoleAssetProgress

        return {
            "AssetProgressEvent": AssetProgressEvent,
            "AssetProgressCallback": AssetProgressCallback,
            "ConsoleAssetProgress": ConsoleAssetProgress,
        }[name]
    if name in {
        "ModelCapabilities",
        "ModelDiscoveryResult",
        "VoiceCapabilities",
        "VoiceEnrollmentReadiness",
        "VoiceEnrollmentReadinessStatus",
        "VoiceEnrollerSpec",
        "discover_models",
        "inspect_voice_enrollment_readiness",
    }:
        from .discovery import (
            ModelCapabilities,
            ModelDiscoveryResult,
            VoiceCapabilities,
            VoiceEnrollerSpec,
            VoiceEnrollmentReadiness,
            VoiceEnrollmentReadinessStatus,
            discover_models,
            inspect_voice_enrollment_readiness,
        )

        return {
            "ModelCapabilities": ModelCapabilities,
            "ModelDiscoveryResult": ModelDiscoveryResult,
            "VoiceCapabilities": VoiceCapabilities,
            "VoiceEnrollmentReadiness": VoiceEnrollmentReadiness,
            "VoiceEnrollmentReadinessStatus": VoiceEnrollmentReadinessStatus,
            "VoiceEnrollerSpec": VoiceEnrollerSpec,
            "discover_models": discover_models,
            "inspect_voice_enrollment_readiness": inspect_voice_enrollment_readiness,
        }[name]
    if name in {"LexiconCapabilities", "LexiconDiscoveryResult", "discover_lexicons"}:
        from .lexicon_discovery import (
            LexiconCapabilities,
            LexiconDiscoveryResult,
            discover_lexicons,
        )

        return {
            "LexiconCapabilities": LexiconCapabilities,
            "LexiconDiscoveryResult": LexiconDiscoveryResult,
            "discover_lexicons": discover_lexicons,
        }[name]
    if name in {"G2LexFileRef", "G2LexFileInspection", "inspect_g2lex_file"}:
        from .g2lex_sources import G2LexFileInspection, G2LexFileRef, inspect_g2lex_file

        return {
            "G2LexFileRef": G2LexFileRef,
            "G2LexFileInspection": G2LexFileInspection,
            "inspect_g2lex_file": inspect_g2lex_file,
        }[name]
    if name == "KokoroSynthesizer":
        from .synthesizer import KokoroSynthesizer

        return KokoroSynthesizer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AssetProgressEvent",
    "AssetProgressCallback",
    "ConsoleAssetProgress",
    "ModelCapabilities",
    "ModelDiscoveryResult",
    "VoiceEnrollerSpec",
    "VoiceCapabilities",
    "discover_models",
    "VoiceEnrollmentReadiness",
    "VoiceEnrollmentReadinessStatus",
    "inspect_voice_enrollment_readiness",
    "LexiconCapabilities",
    "LexiconDiscoveryResult",
    "discover_lexicons",
    "G2LexFileRef",
    "G2LexFileInspection",
    "inspect_g2lex_file",
    "GenerationConfig",
    "LanguageRoutingConfig",
    "SynthesisConfig",
    "SynthesisIdentity",
    "build_synthesis_identity",
    "AudioOutputPolicy",
    "LongTextSplitMode",
    "SynthesisInputTooLongError",
    "PyKokoroError",
    "KokoroError",
    "SynthesisError",
    "ConfigurationError",
    "InvalidRequestError",
    "EmptyTextError",
    "InvalidLanguageError",
    "InvalidVoiceError",
    "InvalidModelError",
    "InvalidPronunciationError",
    "InvalidLinguisticTokensError",
    "UnsupportedFeatureError",
    "CapabilityError",
    "SynthesisStateError",
    "AlignmentError",
    "BackendError",
    "VoiceLevelConfig",
    "VoiceLevelApplication",
    "VoiceBlend",
    "KokoroVoicePack",
    "InnoEnrollmentOptions",
    "VoiceEnrollmentEngine",
    "ReferenceVoice",
    "SynthesisRequest",
    "SynthesisSegment",
    "RequestMeasure",
    "RenderedSegment",
    "PronunciationOverride",
    "SayAsSpan",
    "LinguisticToken",
    "VoiceConditioning",
    "WordTiming",
    "TokenizerConfig",
    "ShortSentenceConfig",
    "KokoroSynthesizer",
    "ERROR_DIAGNOSTICS_VERSION",
    "error_diagnostic",
    "REQUEST_API_VERSION",
    "RequestApiContract",
    "request_api_contract",
    "__version__",
    "__version_tuple__",
]
