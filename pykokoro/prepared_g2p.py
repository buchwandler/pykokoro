"""Request-centric prepared-text integration with KokoroG2P."""

from __future__ import annotations

import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from kokorog2p import OverrideSpan, TokenAnnotation

from .constants import SUPPORTED_LANGUAGES
from .exceptions import AlignmentError, InvalidLinguisticTokensError
from .frontend_contracts import require_frontend
from .frontend_projection import FrontendTextProjection, project_frontend_text
from .lexicon_data import create_g2p_with_lexphon_retry
from .model_profiles import get_model_profile
from .synthesis_config import SynthesisConfig
from .synthesis_types import LinguisticToken, PronunciationOverride, SynthesisSegment
from .tokenizer import (
    TokenizerConfig,
    _default_lexicons_for_language,
    _effective_lexicons,
    _fallback_kwargs,
)
from .types import G2PAlignmentToken


@dataclass(frozen=True, slots=True)
class PreparedSynthesis:
    """Kokoro frontend output for one independent synthesis request."""

    request_id: str
    text: str
    language: str
    voice: str | None
    phonemes: str
    token_ids: tuple[int, ...]
    alignment_tokens: tuple[G2PAlignmentToken, ...] = ()
    diagnostics: tuple[str, ...] = ()


class PreparedG2PAdapter:
    """Call KokoroG2P prepared-text APIs while reusing language frontend instances."""

    def __init__(self, g2p_module: Any | None = None) -> None:
        self._g2p_module = g2p_module
        self._instances: dict[tuple[tuple[str, str], ...], Any] = {}
        self._lock = threading.RLock()

    def phonemize(self, segment: SynthesisSegment, config: SynthesisConfig) -> PreparedSynthesis:
        g2p_module = self._load()
        projection = project_frontend_text(segment.text, segment.say_as)
        target_model, profile = self._model_target(config)
        tokenizer_config = config.tokenizer_config or TokenizerConfig()
        if profile is not None:
            require_frontend(profile.variant, allow_experimental=config.allow_experimental_frontend)
        language = segment.language
        has_authoritative_annotations = bool(segment.tokens or segment.say_as)
        g2p = self._get_g2p_instance(
            language,
            config,
            tokenizer_config,
            profile,
            use_spacy=False if has_authoritative_annotations else None,
        )
        overrides = tuple(
            self._to_override(item, projection) for item in segment.pronunciation_overrides
        )
        ordinary_annotations = tuple(
            self._to_annotation(item, projection)
            for item in segment.tokens
            if not self._is_suppressed_by_character_span(item, segment)
        )
        annotations = tuple(
            sorted(
                (*ordinary_annotations, *self._character_annotations(segment, projection)),
                key=lambda item: item.start,
            )
        )
        routing = config.language_routing
        language_routing = (
            None
            if routing is None or routing.mode == "off"
            else {"mode": routing.mode, "languages": routing.languages}
        )

        if segment.phonemes is not None:
            phonemes = segment.phonemes
            token_ids = tuple(g2p_module.phonemes_to_ids(phonemes, model=target_model))
            raw_tokens: tuple[Any, ...] = ()
            warnings: tuple[str, ...] = ()
        else:
            result = g2p_module.phonemize_prepared(
                projection.frontend_text,
                language=language,
                overrides=overrides or None,
                annotations=annotations or None,
                return_ids=True,
                return_phonemes=True,
                language_routing=language_routing,
                target_model=target_model,
                alignment="span",
                overlap="snap",
                g2p=g2p,
                g2p_resolver=lambda candidate: self._get_g2p_instance(
                    candidate,
                    config,
                    tokenizer_config,
                    profile,
                    use_spacy=False if has_authoritative_annotations else None,
                ),
            )
            phonemes = str(getattr(result, "phonemes", "") or "")
            raw_ids = getattr(result, "token_ids", None)
            if raw_ids is None:
                raw_ids = getattr(result, "ids", ())
            token_ids = tuple(int(value) for value in raw_ids)
            raw_tokens = tuple(getattr(result, "tokens", ()) or ())
            warnings = tuple(str(item) for item in getattr(result, "warnings", ()) or ())

        alignments = tuple(
            self._map_alignment_to_canonical(
                self._alignment_token(token, g2p_module, target_model), projection, segment.text
            )
            for token in raw_tokens
        )
        return PreparedSynthesis(
            request_id=segment.id,
            text=segment.text,
            language=language,
            voice=segment.voice if isinstance(segment.voice, str) else None,
            phonemes=phonemes,
            token_ids=token_ids,
            alignment_tokens=alignments,
            diagnostics=warnings,
        )

    def phonemize_context(
        self,
        text: str,
        language: str,
        config: SynthesisConfig,
        annotations: Sequence[LinguisticToken] = (),
    ) -> Any:
        """Use the cached prepared-text frontend for engine-generated short-sentence context."""
        g2p_module = self._load()
        target_model, profile = self._model_target(config)
        tokenizer_config = config.tokenizer_config or TokenizerConfig()
        if profile is not None:
            require_frontend(profile.variant, allow_experimental=config.allow_experimental_frontend)
        g2p = self._get_g2p_instance(language, config, tokenizer_config, profile)
        routing = config.language_routing
        language_routing = (
            None
            if routing is None or routing.mode == "off"
            else {"mode": routing.mode, "languages": routing.languages}
        )
        projection = project_frontend_text(text, ())
        prepared_annotations = tuple(
            self._to_annotation(annotation, projection) for annotation in annotations
        )
        return g2p_module.phonemize_prepared(
            text,
            language=language,
            overrides=None,
            annotations=prepared_annotations or None,
            return_ids=True,
            return_phonemes=True,
            alignment="span",
            language_routing=language_routing,
            target_model=target_model,
            g2p=g2p,
            g2p_resolver=lambda candidate: self._get_g2p_instance(
                candidate, config, tokenizer_config, profile
            ),
        )

    @staticmethod
    def _to_override(
        value: PronunciationOverride, projection: FrontendTextProjection
    ) -> OverrideSpan:
        attrs: dict[str, str] = {}
        if value.phonemes is not None:
            attrs["ph"] = value.phonemes
        if value.language is not None:
            attrs["lang"] = value.language
        start, end = projection.map_canonical_span(value.start, value.end)
        return OverrideSpan(char_start=start, char_end=end, attrs=attrs)

    @staticmethod
    def _to_annotation(
        value: LinguisticToken, projection: FrontendTextProjection
    ) -> TokenAnnotation:
        start, end = projection.map_canonical_span(value.start, value.end)
        text = projection.frontend_text[start:end] if value.text is not None else None
        return TokenAnnotation(
            start=start,
            end=end,
            text=text,
            pos=value.pos,
            tag=value.tag,
            lemma=value.lemma,
            language=value.language,
            morph=value.morph,
        )

    @staticmethod
    def _character_annotations(
        segment: SynthesisSegment, projection: FrontendTextProjection
    ) -> tuple[TokenAnnotation, ...]:
        annotations: list[TokenAnnotation] = []
        for span in segment.say_as:
            for canonical_index in range(span.start, span.end):
                character = segment.text[canonical_index]
                if not (character.isascii() and character.isalnum()):
                    continue
                start, end = projection.map_canonical_span(canonical_index, canonical_index + 1)
                annotations.append(
                    TokenAnnotation(
                        start=start,
                        end=end,
                        text=projection.frontend_text[start:end],
                        tag="CHARACTER",
                        lemma=character,
                        language=segment.language,
                    )
                )
        return tuple(annotations)

    @staticmethod
    def _is_suppressed_by_character_span(token: LinguisticToken, segment: SynthesisSegment) -> bool:
        for span in segment.say_as:
            if token.start < span.end and span.start < token.end:
                if token.start < span.start or token.end > span.end:
                    raise InvalidLinguisticTokensError(
                        "linguistic token straddles a say_as characters span boundary"
                    )
                return True
        return False

    @staticmethod
    def _alignment_token(value: Any, g2p_module: Any, target_model: str) -> G2PAlignmentToken:
        def get(name: str, default: Any = None) -> Any:
            if isinstance(value, dict):
                return value.get(name, default)
            metadata = getattr(value, "meta", None)
            if isinstance(metadata, Mapping) and name in metadata:
                return metadata.get(name, default)
            return getattr(value, name, default)

        text = get("text", "")
        phonemes = get("phonemes", "")
        whitespace = get("whitespace", "") or ""
        model_token_count = get("model_token_count")
        if (
            not isinstance(model_token_count, int)
            or isinstance(model_token_count, bool)
            or model_token_count < 0
        ):
            try:
                model_token_count = len(g2p_module.phonemes_to_ids(phonemes, model=target_model))
            except (AttributeError, TypeError, ValueError, RuntimeError):
                model_token_count = None
        model_span_token_count = get("model_span_token_count")
        if (
            not isinstance(model_span_token_count, int)
            or isinstance(model_span_token_count, bool)
            or model_span_token_count < 0
        ):
            model_span_token_count = (
                model_token_count + (1 if whitespace else 0)
                if isinstance(model_token_count, int)
                else None
            )
        heteronym_resolution = get("heteronym_resolution")
        heteronym_resolution = get("heteronym_resolution")
        if not isinstance(heteronym_resolution, Mapping):
            heteronym_resolution = None
        else:
            heteronym_resolution = dict(heteronym_resolution)
        pronunciation_source_details = get("pronunciation_source_details")
        if not isinstance(pronunciation_source_details, Mapping):
            pronunciation_source_details = None
        else:
            pronunciation_source_details = dict(pronunciation_source_details)
        pronunciation_source = get("pronunciation_source")
        pronunciation_provider = get("pronunciation_provider")
        pronunciation_lexicon_id = get("pronunciation_lexicon_id")
        pronunciation_source_ipa = get("pronunciation_source_ipa")
        if heteronym_resolution is not None:
            pronunciation_provider = pronunciation_provider or heteronym_resolution.get("source")
            pronunciation_lexicon_id = pronunciation_lexicon_id or heteronym_resolution.get(
                "lexicon_id"
            )
            pronunciation_source_ipa = pronunciation_source_ipa or heteronym_resolution.get("ipa")
        return G2PAlignmentToken(
            text=text if isinstance(text, str) else "",
            phonemes=phonemes if isinstance(phonemes, str) else "",
            whitespace=whitespace if isinstance(whitespace, str) else "",
            char_start=get("char_start"),
            char_end=get("char_end"),
            model_token_count=model_token_count,
            model_span_token_count=model_span_token_count,
            pronunciation_source=pronunciation_source,
            pronunciation_provider=pronunciation_provider,
            pronunciation_lexicon_id=pronunciation_lexicon_id,
            pronunciation_requested_language=get("pronunciation_requested_language"),
            pronunciation_source_ipa=pronunciation_source_ipa,
            pronunciation_language_markers=get("pronunciation_language_markers"),
            heteronym_resolution=heteronym_resolution,
            pronunciation_source_details=pronunciation_source_details,
        )

    @staticmethod
    def _map_alignment_to_canonical(
        alignment: G2PAlignmentToken,
        projection: FrontendTextProjection,
        canonical_text: str,
    ) -> G2PAlignmentToken:
        if projection.frontend_text == projection.canonical_text:
            return alignment
        char_start = alignment.char_start
        char_end = alignment.char_end
        if char_start is None or char_end is None:
            if projection.frontend_text != projection.canonical_text and alignment.text:
                raise AlignmentError(
                    "KokoroG2P alignment lacks character offsets for projected frontend text"
                )
            return alignment
        canonical_start, canonical_end = projection.map_frontend_span(char_start, char_end)
        return replace(
            alignment,
            text=canonical_text[canonical_start:canonical_end],
            char_start=canonical_start,
            char_end=canonical_end,
        )

    def _load(self) -> Any:
        if self._g2p_module is None:
            import kokorog2p

            self._g2p_module = kokorog2p
        return self._g2p_module

    @staticmethod
    def _model_target(config: SynthesisConfig) -> tuple[str, Any | None]:
        source = config.model_source or "github"
        variant = config.model_variant or "v1.0"
        profile = get_model_profile(variant, source)
        return profile.tokenizer_vocab_version, profile

    def _get_g2p_instance(
        self,
        language: str,
        config: SynthesisConfig,
        tokenizer_config: TokenizerConfig,
        profile: Any | None,
        *,
        use_spacy: bool | None = None,
    ) -> Any:
        from kokorog2p.language_codes import normalize_language_code

        kokorog2p_language = SUPPORTED_LANGUAGES.get(language, language)
        backend = (
            profile.g2p_backend if profile and profile.g2p_backend else tokenizer_config.backend
        )
        lexicons = _effective_lexicons(tokenizer_config)
        normalized_language = normalize_language_code(kokorog2p_language)
        if lexicons is None and backend == "kokorog2p":
            lexicons = _default_lexicons_for_language(normalized_language)
        kwargs: dict[str, Any] = {
            "language": kokorog2p_language,
            "version": self._model_target(config)[0],
            "phoneme_quotes": "curly",
            **_fallback_kwargs(tokenizer_config.fallback),
            "use_spacy": tokenizer_config.use_spacy if use_spacy is None else use_spacy,
            "spacy_model": tokenizer_config.spacy_model,
            "spacy_model_size": tokenizer_config.spacy_model_size,
            "backend": backend,
            "lexicons": lexicons,
        }
        if tokenizer_config.g2lex_files:
            kwargs["g2lex_files"] = tuple(
                reference.to_source() for reference in tokenizer_config.g2lex_files
            )
        if backend == "kokorog2p" and normalized_language.startswith("en"):
            kwargs["resolve_heteronyms"] = tokenizer_config.resolve_heteronyms
        if profile is not None and profile.variant == "ar-nabra":
            kwargs["model_profile"] = "nabra-82m-v0.1"
        key = tuple(sorted((name, repr(value)) for name, value in kwargs.items())) + (
            ("lexicon_data_policy", tokenizer_config.lexicon_data_policy),
        )
        with self._lock:
            instance = self._instances.get(key)
            if instance is not None:
                return instance
            module = self._load()
            instance = create_g2p_with_lexphon_retry(
                module,
                language=kokorog2p_language,
                config=tokenizer_config,
                kwargs=kwargs,
            )
            self._instances[key] = instance
            return instance
