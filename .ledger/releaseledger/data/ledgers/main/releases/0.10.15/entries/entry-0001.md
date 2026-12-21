---
schema_version: 2
object_type: release_entry
versioning:
  schema_version: 1
  revision: 1
entry_id: entry-0001
release_version: 0.10.15
kind: added
summary: Added sentence-ending context with target audio cropping and body-only fallback
status: accepted
audience: null
scopes: []
source_refs:
  - git:9169f55df86aed0c54f08aed6fadcfc1fab3566e
paths:
  - .ledger/conceptledger/.ledger-project.toml
  - .ledger/conceptledger/config.toml
  - .ledger/ledger.toml
  - .ledger/planledger/.ledger-project.toml
  - .ledger/planledger/config.toml
  - benchmarks/sentence_ending_context_compare.py
  - docs/advanced_features.md
  - docs/api_reference.md
  - docs/basic_usage.md
  - docs/index.md
  - docs/sentence_ending_context.md
  - pykokoro/audio_generator.py
  - pykokoro/generation_config.py
  - pykokoro/onnx_backend.py
  - pykokoro/request_renderer.py
  - pykokoro/short_sentence_handler.py
  - pykokoro/synthesis_config.py
  - pykokoro/synthesis_identity.py
  - tests/test_audio_generator_performance.py
  - tests/test_generation_config.py
  - tests/test_request_renderer.py
  - tests/test_synthesis_config.py
  - tests/test_synthesis_identity.py
  - tests/typecheck/public_api.py
issues: []
prs: []
sources:
  - git:9169f55df86aed0c54f08aed6fadcfc1fab3566e
contributors:
  - "@holgern"
breaking: false
internal: false
order: 1
---
