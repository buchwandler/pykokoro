---
schema_version: 2
object_type: release_entry
versioning:
  schema_version: 1
  revision: 1
entry_id: entry-0002
release_version: 0.10.15
kind: added
summary:
  Added automatic sentence-ending context by default for eligible requests, with an
  opt-out and linguistic token support
status: accepted
audience: null
scopes: []
source_refs:
  - git:6d15c2fd087bd866635253883da8962b390698ae
paths:
  - .ledger/ledger.toml
  - .ledger/verdictledger/.ledger-project.toml
  - .ledger/verdictledger/config.toml
  - docs/advanced_features.md
  - docs/api_reference.md
  - docs/basic_usage.md
  - docs/sentence_ending_context.md
  - pykokoro/audio_generator.py
  - pykokoro/generation_config.py
  - pykokoro/onnx_backend.py
  - pykokoro/prepared_g2p.py
  - pykokoro/request_renderer.py
  - pykokoro/short_sentence_handler.py
  - tests/test_audio_generator_performance.py
  - tests/test_generation_config.py
  - tests/test_request_renderer.py
  - tests/test_synthesis_config.py
  - tests/test_synthesis_identity.py
issues: []
prs: []
sources:
  - git:6d15c2fd087bd866635253883da8962b390698ae
contributors:
  - "@holgern"
breaking: false
internal: false
order: 2
---
