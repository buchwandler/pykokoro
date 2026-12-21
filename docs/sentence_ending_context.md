# Sentence-ending context for selected English AKinVox voices

## Status and scope

Sentence-ending context is automatically enabled for eligible English AKinVox requests
for `AV_ariala`, `AV_brody`, `AV_david`, `AV_elliott`, and `AV_ralph`. Set
`GenerationConfig(enable_sentence_ending_context=False)` to explicitly disable it in
PyKokoro. The user listened to one locally generated contextual sample and reported that
it worked. This is useful evidence for the reported sentence, but it does not establish
a safe crop for every sentence, punctuation mark, or seed. The local comparison did not
establish general perceptual benefit or a reliably safe crop, and a previous
experimental cut contained audible continuation. Fallback diagnostics remain important.

The setting can affect only English requests whose effective model identity is GitHub
`akinvox-multispeaker-v1` with one of `AV_ariala`, `AV_brody`, `AV_david`, `AV_elliott`,
or `AV_ralph`. Other voices, languages, models, and `AudioOutputPolicy.RAW` requests
keep their existing behavior. `False` explicitly disables the treatment.

```python
config = SynthesisConfig(
    voice="AV_brody",
    model_source="github",
    model_variant="akinvox-multispeaker-v1",
    generation=GenerationConfig(lang="en-us"),
)

# Opt out for this request/configuration if needed.
disabled_generation = GenerationConfig(enable_sentence_ending_context=False)
```

Caller-supplied whole-request phonemes, pronunciation overrides, and `say_as` spans are
not expanded by this feature. PyKokoro emits a warning and leaves their body-only path
unchanged. Source linguistic tokens are kept and passed through to contextual G2P. When
context is eligible, it takes precedence over separately configured short-sentence
processing to avoid double context.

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

Timing-position reconciliation is intentionally narrow. Empty closing-parenthesis
whitespace and split possessive `’s` gaps are adjusted only when the exact returned
model IDs, valid source offsets, and a unique per-token mapping establish the boundary.
A parenthesis candidate must correspond to a literal following source space. A
possessive gap is considered only after an adjacent apostrophe and only when exactly one
ASCII space occurs between `s` and the next token. Ambiguous, invalid, mixed
surplus/missing, or other ID mismatches retain the existing body-only fallback. Matching
totals alone are not sufficient. Reconciliation validates model-position accounting
only; it does not prove that the target speech is complete or that a crop is
acoustically safe. Body-only fallback is not a guarantee of complete or perceptually
correct speech. A successful crop keeps target word timings within the cropped sample
range and rebases their sample offsets. `AudioOutputPolicy.PRESERVE_SILENCE` remains
compatible: the semantic context crop still runs, while generic silence trimming remains
disabled. `RAW` is excluded so raw sample identity is unchanged.

Context can change target prosody and costs an extra inference. Model timings are
estimates, not proof that a final consonant survived or that continuation is inaudible.
Automatic activation does not replace listening tests; fallback diagnostics remain
important.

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
revision `8014abdb5223ec1a2f4ce7c76242c9c9aaace482`. Its Kokoro adapter constructs
`GenerationConfig` without this option, so the PyKokoro default automatically applies
for any eligible voice request. VoiceRender does not expose a caller-level opt-out or
forward the setting yet; that may be added downstream if users need it.

The inspected Readio checkout is `/home/nahrstaedt/src/wandler/readio` at revision
`3231730843cb2bfb94b127bd84598043ca22e4a6`. Readio forwards generic
`SpeakRequest.engine_options` but does not map this PyKokoro-specific setting. Its
one-shot workflow supplies source linguistic tokens, which PyKokoro now preserves and
passes to contextual G2P instead of treating them as a reason to skip context. A local
`readio speak` smoke test with this AV_brody request succeeded at 24 kHz and 105600
frames without the previous skip warning. The current adapter still does not provide an
explicit opt-out mapping. No downstream files were changed.
