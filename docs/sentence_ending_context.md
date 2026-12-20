# Sentence-ending context for AV_brody

## Status and scope

Sentence-ending context is an experimental, explicit opt-in. It is disabled by default
with `GenerationConfig.enable_sentence_ending_context=False`. The local comparison did
not establish perceptual benefit or a reliably safe crop, and a user-reported
experimental cut contained audible continuation. Do not enable this setting as an
application default without new listening evidence.

The setting can affect only English requests whose effective model identity is GitHub
`akinvox-multispeaker-v1` with voice `AV_brody`. Other voices, languages, models, and
`AudioOutputPolicy.RAW` requests keep their existing behavior. `False` explicitly
disables the treatment.

```python
config = SynthesisConfig(
    voice="AV_brody",
    model_source="github",
    model_variant="akinvox-multispeaker-v1",
    generation=GenerationConfig(
        lang="en-us",
        enable_sentence_ending_context=True,
    ),
)
```

Requests containing caller-supplied phonemes, pronunciation overrides, source linguistic
tokens, Requests containing caller-supplied phonemes, pronunciation overrides, source
linguistic tokens, or `say_as` spans are not expanded by this feature. PyKokoro emits a
warning, and separately configured short-sentence processing remains available. When
enabled for an eligible request, sentence-ending context takes precedence over that
handler to avoid double context.

## Rendering and fallback

For an eligible request, PyKokoro currently phonemizes the target followed by
`The next scene begins now.` It uses target-aligned word timings and the
timestamp-adaptive cutter to extract the target waveform. The returned text remains the
original request. Synthetic continuation is not returned as text, tokens, or word
timings.

The expanded model-token count is checked before contextual inference. If context
phonemization is empty or fails, the context exceeds capacity, timing is missing or
incomplete, or a crop is invalid, PyKokoro uses body-only audio. After a contextual
inference, an unsafe crop triggers a body-only rerender with the same configured seed.
It never truncates the contextual token sequence or returns the full synthetic
continuation as a successful crop. Normal ONNX inference errors still surface as errors.

A successful crop keeps target word timings within the cropped sample range and rebases
their sample offsets. `AudioOutputPolicy.PRESERVE_SILENCE` remains compatible: the
semantic context crop still runs, while generic silence trimming remains disabled. `RAW`
is excluded so raw sample identity is unchanged.

Context can change target prosody and costs an extra inference. Model timings are
estimates, not proof that a final consonant survived or that continuation is inaudible.
Explicit opt-in does not replace listening tests.

## Diagnostics and identity

With `return_trace=True`, trace counters distinguish context inference attempts,
successful crops, and body-only fallbacks:

- `sentence_ending_context_attempted`
- `sentence_ending_context_cut_applied`
- `sentence_ending_context_body_only_fallback`

Fallbacks also append a trace warning and emit a Python log warning. The effective
setting participates in PyKokoro synthesis identity so enabled and disabled eligible
requests do not share an artifact identity.

## Downstream compatibility

The inspected VoiceRender checkout is `/home/nahrstaedt/src/wandler/voicerender` at
revision `8014abdb5223ec1a2f4ce7c76242c9c9aaace482`. Its Kokoro adapter exposes
`short_sentence`, but does not advertise or map `enable_sentence_ending_context` into
`GenerationConfig`. Its canonical identity includes engine options, but that alone does
not implement the option. A downstream follow-up must add validation, mapping, identity
coverage, diagnostics propagation, and target-only output tests before VoiceRender users
can enable this feature.

The inspected Readio checkout is `/home/nahrstaedt/src/wandler/readio` at revision
`3231730843cb2bfb94b127bd84598043ca22e4a6`. Readio forwards generic
`SpeakRequest.engine_options` through RenderProfile creation or updates, but does not
define this PyKokoro-specific setting. It therefore cannot enable the behavior until
VoiceRender supports and validates it. No downstream files were changed.
