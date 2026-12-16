import hashlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import g2lex
import numpy as np
import pytest
from kokorog2p import OverrideSpan, TokenAnnotation
from kokorog2p.lexicons.registry import FileLexiconSource

from pykokoro import G2LexFileRef
from pykokoro.exceptions import InvalidLinguisticTokensError
from pykokoro.language_routing import LanguageRoutingConfig
from pykokoro.prepared_g2p import PreparedG2PAdapter
from pykokoro.synthesis_config import SynthesisConfig
from pykokoro.synthesis_types import (
    LinguisticToken,
    PronunciationOverride,
    RenderedSegment,
    SayAsSpan,
    SynthesisRequest,
    SynthesisSegment,
)
from pykokoro.synthesizer import KokoroSynthesizer
from pykokoro.tokenizer import TokenizerConfig


class FakeKokoroG2P:
    OverrideSpan = OverrideSpan
    TokenAnnotation = TokenAnnotation

    def __init__(self):
        self.calls = []
        self.g2p_creations = []

    def get_g2p(self, **kwargs):
        instance = object()
        self.g2p_creations.append((kwargs, instance))
        return instance

    def phonemize_prepared(self, text, **kwargs):
        self.calls.append((text, kwargs))
        return SimpleNamespace(
            phonemes="hˈɛloʊ wɜːld",
            token_ids=(1, 2, 3),
            tokens=(
                {
                    "text": "Hello",
                    "phonemes": "hˈɛloʊ",
                    "char_start": 0,
                    "char_end": 5,
                },
                {
                    "text": "world",
                    "phonemes": "wɜːld",
                    "char_start": 6,
                    "char_end": 11,
                },
            ),
            warnings=(),
        )

    def phonemes_to_ids(self, phonemes, model):
        return [ord(char) for char in phonemes]


class ShadowTextG2P(FakeKokoroG2P):
    def phonemize_prepared(self, text, **kwargs):
        self.calls.append((text, kwargs))
        if text == "A R T now":
            tokens = (
                {"text": "A R T", "phonemes": "letters", "char_start": 0, "char_end": 5},
                {"text": "now", "phonemes": "naʊ", "char_start": 6, "char_end": 9},
            )
        elif text == "A R T's house":
            tokens = (
                {"text": "A R T's", "phonemes": "letters", "char_start": 0, "char_end": 7},
                {"text": "house", "phonemes": "haʊs", "char_start": 8, "char_end": 13},
            )
        else:
            tokens = (
                {"text": text, "phonemes": "sentence", "char_start": 0, "char_end": len(text)},
            )
        return SimpleNamespace(
            phonemes="shadow phonemes", token_ids=(1, 2), tokens=tokens, warnings=()
        )


def _config():
    return SynthesisConfig(
        language_routing=LanguageRoutingConfig(mode="auto", languages=("en-us", "de")),
        tokenizer_config=TokenizerConfig(lexicons=(), lexicon_data_policy="installed-only"),
    )


def test_prepared_adapter_forwards_request_text_overrides_annotations_and_routing():
    module = FakeKokoroG2P()
    adapter = PreparedG2PAdapter(module)
    request = SynthesisSegment(
        id="line-1",
        text="Hello world",
        language="en-us",
        pronunciation_overrides=(
            PronunciationOverride(0, 5, phonemes="hˈɛloʊ"),
            PronunciationOverride(6, 11, language="de"),
        ),
        tokens=(
            LinguisticToken(0, 5, text="Hello", pos="INTJ", lemma="hello", morph="Number=Sing"),
        ),
    )
    config = _config()

    result = adapter.phonemize(request, config)

    text, kwargs = module.calls[0]
    assert text == request.text
    assert kwargs["language"] == "en-us"
    assert kwargs["language_routing"] == {"mode": "auto", "languages": ("en-us", "de-de")}
    assert kwargs["overlap"] == "snap"
    assert kwargs["target_model"] == "1.0"
    assert isinstance(kwargs["overrides"][0], OverrideSpan)
    assert kwargs["overrides"][0].attrs == {"ph": "hˈɛloʊ"}
    assert kwargs["overrides"][1].attrs == {"lang": "de-de"}
    assert isinstance(kwargs["annotations"][0], TokenAnnotation)
    assert kwargs["annotations"][0].pos == "INTJ"
    assert kwargs["annotations"][0].lemma == "hello"
    assert kwargs["annotations"][0].morph == "Number=Sing"
    assert module.g2p_creations[0][0]["use_spacy"] is False
    assert kwargs["g2p"].__class__ is object
    assert result.request_id == request.id
    assert result.alignment_tokens[1].char_start == 6
    assert result.alignment_tokens[1].char_end == 11


@pytest.mark.parametrize("text", ["ID", "I D"])
def test_prepared_adapter_projects_each_controlled_character_to_g2p_annotation(text: str) -> None:
    request = SynthesisRequest(
        id="character-annotations",
        text=text,
        language="en-us",
        tokens=(),
        say_as=(SayAsSpan(0, len(text), "characters"),),
    )
    module = ShadowTextG2P()

    PreparedG2PAdapter(module).phonemize(request, _config())
    assert module.g2p_creations[0][0]["use_spacy"] is False

    frontend_text, kwargs = module.calls[0]
    annotations = kwargs["annotations"]
    assert frontend_text == "I D"
    assert [
        (item.start, item.end, item.text, item.tag, item.lemma, item.language)
        for item in annotations
    ] == [
        (0, 1, "I", "CHARACTER", "I", "en-us"),
        (2, 3, "D", "CHARACTER", "D", "en-us"),
    ]


def test_prepared_adapter_suppresses_linguistic_token_inside_character_span() -> None:
    request = SynthesisRequest(
        id="character-token-suppression",
        text="ID",
        language="en-us",
        tokens=(LinguisticToken(0, 2, text="ID", tag="NNP"),),
        say_as=(SayAsSpan(0, 2, "characters"),),
    )
    module = ShadowTextG2P()

    PreparedG2PAdapter(module).phonemize(request, _config())

    annotations = module.calls[0][1]["annotations"]
    assert [(item.text, item.tag) for item in annotations] == [
        ("I", "CHARACTER"),
        ("D", "CHARACTER"),
    ]


def test_prepared_adapter_rejects_linguistic_token_straddling_character_span() -> None:
    text = "Hi ID"
    request = SynthesisRequest(
        id="character-token-straddle",
        text=text,
        language="en-us",
        tokens=(LinguisticToken(0, len(text), text=text, tag="NNP"),),
        say_as=(SayAsSpan(3, 5, "characters"),),
    )
    module = ShadowTextG2P()

    with pytest.raises(InvalidLinguisticTokensError, match="straddles"):
        PreparedG2PAdapter(module).phonemize(request, _config())

    assert module.calls == []


@pytest.mark.parametrize("language", ["en", "en-us", "en-gb"])
def test_prepared_adapter_realizes_compact_and_spaced_character_names_equivalently(
    language: str,
) -> None:
    config = SynthesisConfig(
        tokenizer_config=TokenizerConfig(lexicons=(), lexicon_data_policy="installed-only")
    )
    adapter = PreparedG2PAdapter()
    prepared_by_text = {}
    for text in ("ID", "I D"):
        request = SynthesisRequest(
            id=f"{language}-{text.replace(' ', '-')}",
            text=text,
            language=language,
            tokens=(),
            say_as=(SayAsSpan(0, len(text), "characters"),),
        )
        prepared_by_text[text] = adapter.phonemize(request, config)

    compact = prepared_by_text["ID"]
    spaced = prepared_by_text["I D"]
    compact_characters = tuple((item.text, item.phonemes) for item in compact.alignment_tokens)
    spaced_characters = tuple((item.text, item.phonemes) for item in spaced.alignment_tokens)
    assert compact.phonemes == spaced.phonemes
    assert compact_characters == spaced_characters
    assert [text for text, _ in compact_characters] == ["I", "D"]
    assert all(phonemes for _, phonemes in compact_characters)


def test_prepared_adapter_character_reading_overrides_conflicting_token_tags() -> None:
    config = SynthesisConfig(
        tokenizer_config=TokenizerConfig(lexicons=(), lexicon_data_policy="installed-only")
    )
    adapter = PreparedG2PAdapter()
    say_as = (SayAsSpan(0, 2, "characters"),)
    without_tokens = adapter.phonemize(
        SynthesisRequest(
            id="characters-without-tags",
            text="ID",
            language="en-us",
            tokens=(),
            say_as=say_as,
        ),
        config,
    )
    with_conflicting_tags = adapter.phonemize(
        SynthesisRequest(
            id="characters-with-conflicting-tags",
            text="ID",
            language="en-us",
            tokens=(
                LinguisticToken(0, 1, text="I", tag="PRP"),
                LinguisticToken(1, 2, text="D", tag="NNP"),
            ),
            say_as=say_as,
        ),
        config,
    )

    assert with_conflicting_tags.phonemes == without_tokens.phonemes
    assert [(item.text, item.phonemes) for item in with_conflicting_tags.alignment_tokens] == [
        (item.text, item.phonemes) for item in without_tokens.alignment_tokens
    ]


@pytest.mark.parametrize("text", ["Hi, ID child.", "The ID is valid."])
def test_prepared_adapter_character_pronunciation_is_independent_of_sentence_context(
    text: str,
) -> None:
    config = SynthesisConfig(
        tokenizer_config=TokenizerConfig(lexicons=(), lexicon_data_policy="installed-only")
    )
    adapter = PreparedG2PAdapter()
    standalone = adapter.phonemize(
        SynthesisRequest(
            id="standalone-characters",
            text="ID",
            language="en-us",
            tokens=(),
            say_as=(SayAsSpan(0, 2, "characters"),),
        ),
        config,
    )
    start = text.index("ID")
    in_context = adapter.phonemize(
        SynthesisRequest(
            id="contextual-characters",
            text=text,
            language="en-us",
            tokens=(),
            say_as=(SayAsSpan(start, start + 2, "characters"),),
        ),
        config,
    )

    expected = tuple((item.text, item.phonemes) for item in standalone.alignment_tokens)
    actual = tuple(
        (item.text, item.phonemes)
        for item in in_context.alignment_tokens
        if item.char_start is not None
        and item.char_end is not None
        and start <= item.char_start
        and item.char_end <= start + 2
    )
    assert actual == expected


def test_prepared_adapter_orders_annotations_for_multiple_character_spans() -> None:
    text = "ID met API."
    second_start = text.index("API")
    request = SynthesisRequest(
        id="multiple-character-spans",
        text=text,
        language="en-us",
        tokens=(),
        say_as=(
            SayAsSpan(0, 2, "characters"),
            SayAsSpan(second_start, second_start + 3, "characters"),
        ),
    )
    module = ShadowTextG2P()

    PreparedG2PAdapter(module).phonemize(request, _config())

    frontend_text, kwargs = module.calls[0]
    annotations = kwargs["annotations"]
    assert frontend_text == "I D met A P I."
    assert [(item.text, item.start, item.end) for item in annotations] == [
        ("I", 0, 1),
        ("D", 2, 3),
        ("A", 8, 9),
        ("P", 10, 11),
        ("I", 12, 13),
    ]
    assert all(item.tag == "CHARACTER" for item in annotations)
    assert all(
        left.end <= right.start for left, right in zip(annotations, annotations[1:], strict=False)
    )


def test_prepared_adapter_maps_each_mixed_alphanumeric_character() -> None:
    request = SynthesisRequest(
        id="mixed-character-annotations",
        text="R2D2",
        language="en-us",
        tokens=(),
        say_as=(SayAsSpan(0, 4, "characters"),),
    )
    module = ShadowTextG2P()

    PreparedG2PAdapter(module).phonemize(request, _config())

    annotations = module.calls[0][1]["annotations"]
    assert [(item.text, item.start, item.end, item.tag) for item in annotations] == [
        ("R", 0, 1, "CHARACTER"),
        ("2", 2, 3, "CHARACTER"),
        ("D", 4, 5, "CHARACTER"),
        ("2", 6, 7, "CHARACTER"),
    ]


def test_prepared_adapter_pronounces_mixed_letters_and_digits_separately() -> None:
    config = SynthesisConfig(
        tokenizer_config=TokenizerConfig(lexicons=(), lexicon_data_policy="installed-only")
    )
    request = SynthesisRequest(
        id="mixed-character-phonemes",
        text="R2D2",
        language="en-us",
        tokens=(),
        say_as=(SayAsSpan(0, 4, "characters"),),
    )

    prepared = PreparedG2PAdapter().phonemize(request, config)

    assert [item.text for item in prepared.alignment_tokens] == ["R", "2", "D", "2"]
    assert all(item.phonemes for item in prepared.alignment_tokens)
    assert prepared.alignment_tokens[1].phonemes == prepared.alignment_tokens[3].phonemes


def test_prepared_adapter_projects_character_span_before_kokoro_g2p() -> None:
    text = "Because someone called A R T finally."
    start = text.index("A R T")
    request = SynthesisRequest(
        id="characters",
        text=text,
        language="en-us",
        say_as=(SayAsSpan(start, start + len("A R T"), "characters"),),
    )
    module = ShadowTextG2P()

    prepared = PreparedG2PAdapter(module).phonemize(request, _config())

    assert len(module.calls) == 1
    assert module.calls[0][0] == "Because someone called A R T finally."
    assert prepared.text == text
    assert (prepared.alignment_tokens[0].char_start, prepared.alignment_tokens[0].char_end) == (
        0,
        len(text),
    )
    assert prepared.alignment_tokens[0].text == text


def test_prepared_adapter_projects_parenthetical_characters_in_one_request() -> None:
    text = "Because someone (A R T) thought this part could use more verisimilitude."
    start = text.index("A R T")
    request = SynthesisRequest(
        id="parenthetical-characters",
        text=text,
        language="en-us",
        say_as=(SayAsSpan(start, start + len("A R T"), "characters"),),
    )
    module = ShadowTextG2P()

    prepared = PreparedG2PAdapter(module).phonemize(request, _config())

    assert [call[0] for call in module.calls] == [
        "Because someone (A R T) thought this part could use more verisimilitude."
    ]
    assert prepared.text == text
    assert prepared.alignment_tokens[0].text == text


def test_prepared_adapter_keeps_parentheses_outside_character_annotations() -> None:
    request = SynthesisRequest(
        id="wrapped-character-annotations",
        text="(ID)",
        language="en-us",
        tokens=(),
        say_as=(SayAsSpan(0, 4, "characters"),),
    )
    module = ShadowTextG2P()

    prepared = PreparedG2PAdapter(module).phonemize(request, _config())

    frontend_text, kwargs = module.calls[0]
    annotations = kwargs["annotations"]
    assert frontend_text == "(I D)"
    assert [(item.text, item.start, item.end) for item in annotations] == [
        ("I", 1, 2),
        ("D", 3, 4),
    ]
    assert prepared.alignment_tokens[0].text == "(ID)"
    assert (prepared.alignment_tokens[0].char_start, prepared.alignment_tokens[0].char_end) == (
        0,
        4,
    )


def test_parenthesized_characters_measure_and_synthesize_through_shared_projection() -> None:
    text = "Because someone (A R T) thought this part could use more verisimilitude."
    surface = "(A R T)"
    start = text.index(surface)
    span = SayAsSpan(start, start + len(surface), "characters")
    request = SynthesisRequest(
        id="parenthetical-measure-and-synthesis",
        text=text,
        language="en-us",
        voice="af_sarah",
        say_as=(span,),
    )
    module = ShadowTextG2P()

    class RecordingRenderer:
        def __init__(self) -> None:
            self.prepared_requests = []

        def render(self, prepared, request, config):
            self.prepared_requests.append((prepared, request))
            return RenderedSegment(
                id=request.id,
                audio=np.zeros(1, dtype=np.float32),
                sample_rate=24000,
                text=request.text,
                language=request.language,
                voice=request.voice,
                phonemes=prepared.phonemes,
                token_ids=prepared.token_ids,
            )

    renderer: Any = RecordingRenderer()
    synthesizer = KokoroSynthesizer(
        _config(),
        g2p=PreparedG2PAdapter(module),
        renderer=renderer,
    )

    measured = synthesizer.measure_request(request)
    rendered = synthesizer.synthesize(request)

    expected_frontend = "Because someone (A R T) thought this part could use more verisimilitude."
    assert measured.amount == 2
    assert [call[0] for call in module.calls] == [expected_frontend, expected_frontend]
    assert len(renderer.prepared_requests) == 1
    prepared, rendered_request = renderer.prepared_requests[0]
    assert prepared.text == request.text
    assert rendered_request.say_as == (span,)
    assert (span.start, span.end) == (start, start + len(surface))
    assert prepared.alignment_tokens[0].char_start == 0
    assert prepared.alignment_tokens[0].char_end == len(text)
    assert rendered.text == text


def test_prepared_adapter_maps_overrides_tokens_and_alignment_around_projection() -> None:
    text = "ART now"
    request = SynthesisRequest(
        id="characters-with-context",
        text=text,
        language="en-us",
        pronunciation_overrides=(PronunciationOverride(4, 7, phonemes="naʊ"),),
        tokens=(LinguisticToken(4, 7, text="now", pos="ADV"),),
        say_as=(SayAsSpan(0, 3, "characters"),),
    )
    module = ShadowTextG2P()

    prepared = PreparedG2PAdapter(module).phonemize(request, _config())

    assert module.calls[0][0] == "A R T now"
    override = module.calls[0][1]["overrides"][0]
    annotation = next(item for item in module.calls[0][1]["annotations"] if item.text == "now")
    assert (override.char_start, override.char_end) == (6, 9)
    assert (annotation.start, annotation.end, annotation.text) == (6, 9, "now")
    assert [(item.text, item.char_start, item.char_end) for item in prepared.alignment_tokens] == [
        ("ART", 0, 3),
        ("now", 4, 7),
    ]


def test_prepared_adapter_joins_detached_possessive_and_maps_alignment_to_source() -> None:
    text = "A R T 's house"
    request = SynthesisRequest(
        id="characters-possessive",
        text=text,
        language="en-us",
        say_as=(SayAsSpan(0, len("A R T"), "characters"),),
    )
    module = ShadowTextG2P()

    prepared = PreparedG2PAdapter(module).phonemize(request, _config())

    assert module.calls[0][0] == "A R T's house"
    annotations = module.calls[0][1]["annotations"]
    assert [(item.text, item.start, item.end, item.tag) for item in annotations] == [
        ("A", 0, 1, "CHARACTER"),
        ("R", 2, 3, "CHARACTER"),
        ("T", 4, 5, "CHARACTER"),
    ]
    assert prepared.text == text
    assert [(item.text, item.char_start, item.char_end) for item in prepared.alignment_tokens] == [
        ("A R T 's", 0, 8),
        ("house", 9, 14),
    ]


def test_prepared_adapter_forwards_local_g2lex_without_named_installation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    installations = []
    monkeypatch.setattr(
        "pykokoro.lexicon_data.install_missing_lexphon_data",
        lambda language, lexicons: installations.append((language, lexicons)) or (),
    )
    ref = G2LexFileRef("custom/local.g2lex", sha256="a" * 64)
    config = SynthesisConfig(
        tokenizer_config=TokenizerConfig(
            lexicons=(),
            g2lex_files=(ref,),
            resolve_heteronyms=False,
        )
    )
    module = FakeKokoroG2P()
    adapter = PreparedG2PAdapter(module)

    adapter.phonemize(
        SynthesisSegment(id="local-source", text="Hello", language="en-us"),
        config,
    )

    kwargs = module.g2p_creations[0][0]
    assert kwargs["lexicons"] == ()
    assert kwargs["g2lex_files"] == (
        FileLexiconSource(
            path=ref.path,
            sha256=ref.sha256,
            logical_sha256=ref.logical_sha256,
        ),
    )
    assert kwargs["resolve_heteronyms"] is False
    assert installations == [("en-us", ())]


def test_alignment_preserves_contextual_heteronym_provenance() -> None:
    decision = {
        "source": "english-context-resolver",
        "context_rule": "lead.metal",
        "ipa": "lɛd",
        "reason": "A metal-object complement selects the element pronunciation.",
        "lexicon_id": "en-us:gold",
    }
    token = SimpleNamespace(
        text="lead",
        phonemes="lɛd",
        whitespace="",
        char_start=0,
        char_end=4,
        meta={
            "pronunciation_source": "contextual-heteronym",
            "heteronym_resolution": decision,
        },
    )

    alignment = PreparedG2PAdapter._alignment_token(token, FakeKokoroG2P(), "1.0")

    assert alignment.pronunciation_source == "contextual-heteronym"
    assert alignment.pronunciation_provider == "english-context-resolver"
    assert alignment.pronunciation_lexicon_id == "en-us:gold"
    assert alignment.pronunciation_source_ipa == "lɛd"
    assert alignment.heteronym_resolution == decision
    assert alignment.to_dict()["heteronym_resolution"] == decision


def test_alignment_preserves_local_g2lex_source_details() -> None:
    details = {
        "source_kind": "file",
        "selector": "editorial",
        "lexicon_id": "en-us:editorial",
        "source_path": "/tmp/editorial.g2lex",
        "sha256": "sha256:" + "a" * 64,
        "logical_sha256": "sha256:" + "b" * 64,
        "phoneme_encoding": "ipa",
    }
    token = SimpleNamespace(
        text="lead",
        phonemes="lɛd",
        whitespace="",
        char_start=0,
        char_end=4,
        meta={
            "pronunciation_source": "local-g2lex",
            "pronunciation_provider": "file",
            "pronunciation_lexicon_id": "en-us:editorial",
            "pronunciation_source_details": details,
        },
    )

    alignment = PreparedG2PAdapter._alignment_token(token, FakeKokoroG2P(), "1.0")

    assert alignment.pronunciation_source == "local-g2lex"
    assert alignment.pronunciation_provider == "file"
    assert alignment.pronunciation_lexicon_id == "en-us:editorial"
    assert alignment.pronunciation_source_details == details
    assert alignment.to_dict()["pronunciation_source_details"] == details


def test_local_g2lex_provenance_reaches_prepared_alignment(tmp_path: Path) -> None:
    source_json = tmp_path / "editorial.json"
    source_path = tmp_path / "editorial.g2lex"
    source_json.write_text(
        '{"read": {"DEFAULT": "riːd", "VERB": "riːd", "VBN": "rɛd"}}',
        encoding="utf-8",
    )
    g2lex.pack_file(
        source_json,
        source_path,
        input_format="kokoro-json",
        metadata={
            "id": "fixture:editorial",
            "name": "editorial",
            "language": "en-us",
            "phoneme_encoding": "ipa",
        },
    )
    digest = hashlib.sha256(source_path.read_bytes()).hexdigest()
    config = SynthesisConfig(
        tokenizer_config=TokenizerConfig(
            lexicons=(),
            g2lex_files=(G2LexFileRef(str(source_path), sha256=digest),),
            use_spacy=False,
            resolve_heteronyms=False,
        )
    )
    request = SynthesisSegment(
        id="local-g2lex",
        text="had read",
        language="en-us",
        tokens=(
            LinguisticToken(
                4,
                8,
                text="read",
                pos="VERB",
                tag="VBN",
                lemma="read",
                morph="VerbForm=Part",
            ),
        ),
    )

    result = PreparedG2PAdapter().phonemize(request, config)
    alignment = next(item for item in result.alignment_tokens if item.text == "read")

    assert alignment.phonemes == "ɹɛd"
    assert alignment.pronunciation_source == "local-g2lex"
    assert alignment.pronunciation_provider == "file"
    assert alignment.pronunciation_source_details is not None
    assert alignment.pronunciation_source_details["source_path"] == str(source_path.resolve())
    assert alignment.pronunciation_source_details["sha256"] == f"sha256:{digest}"


def test_prepared_adapter_preserves_tagged_live_annotation():
    module = FakeKokoroG2P()
    adapter = PreparedG2PAdapter(module)
    request = SynthesisSegment(
        id="live-verb",
        text="I live here.",
        language="en-us",
        tokens=(
            LinguisticToken(
                2,
                6,
                text="live",
                pos="VERB",
                tag="VBP",
                lemma="live",
                morph="Tense=Pres|VerbForm=Fin",
            ),
        ),
    )

    adapter.phonemize(request, _config())

    annotation = module.calls[0][1]["annotations"][0]
    assert isinstance(annotation, TokenAnnotation)
    assert (annotation.start, annotation.end, annotation.text) == (2, 6, "live")
    assert (annotation.pos, annotation.tag, annotation.lemma, annotation.morph) == (
        "VERB",
        "VBP",
        "live",
        "Tense=Pres|VerbForm=Fin",
    )


def test_prepared_adapter_reuses_g2p_instance_for_repeated_request():
    module = FakeKokoroG2P()
    adapter = PreparedG2PAdapter(module)
    request = SynthesisSegment(id="first", text="Hello", language="en-us")

    adapter.phonemize(request, _config())
    adapter.phonemize(
        SynthesisSegment(id="second", text="Hello again", language="en-us"), _config()
    )

    assert len(module.g2p_creations) == 1
    assert module.calls[0][1]["g2p"] is module.calls[1][1]["g2p"]


def test_whole_request_phonemes_bypass_text_phonemization():
    module = FakeKokoroG2P()
    adapter = PreparedG2PAdapter(module)
    request = SynthesisSegment(id="phonemes", text="Hello", language="en-us", phonemes="hˈɛloʊ")

    result = adapter.phonemize(request, _config())

    assert module.calls == []
    assert result.phonemes == "hˈɛloʊ"
    assert result.token_ids == tuple(ord(char) for char in "hˈɛloʊ")


def test_context_phonemization_uses_the_cached_prepared_g2p_instance():
    module = FakeKokoroG2P()
    adapter = PreparedG2PAdapter(module)

    result = adapter.phonemize_context("Wait, {segment}.", "en-us", _config())

    text, kwargs = module.calls[0]
    assert text == "Wait, {segment}."
    assert kwargs["alignment"] == "span"
    assert kwargs["target_model"] == "1.0"
    assert kwargs["overrides"] is None
    assert kwargs["annotations"] is None
    assert result.phonemes == "hˈɛloʊ wɜːld"
    assert len(module.g2p_creations) == 1
