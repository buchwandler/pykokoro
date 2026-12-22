---
schema_version: 2
object_type: release_entry
versioning:
  schema_version: 1
  revision: 1
entry_id: entry-0002
release_version: 0.10.16
kind: added
summary:
  Added the Inno optional dependency and a voice enrollment example, with model asset
  refresh support
status: accepted
audience: null
scopes: []
source_refs:
  - git:67de514eecbac9921d1ca95cb4ce21f7f8946a78
paths:
  - README.md
  - docs/basic_usage.md
  - docs/examples.md
  - docs/reference_voice.md
  - examples/README.md
  - examples/inno_tuner.py
  - examples/run_all.py
  - pykokoro/_onnxvoice.py
  - pykokoro/model_registry.py
  - pykokoro/onnx_backend.py
  - pykokoro/request_renderer.py
  - pykokoro/synthesis_config.py
  - pykokoro/voice_pack.py
  - pyproject.toml
  - tests/test_example_runner.py
  - tests/test_new_examples.py
  - tests/test_onnxvoice_boundary.py
  - tests/test_packaging_metadata.py
  - tests/test_request_renderer.py
  - tests/test_voice_enroller_discovery.py
  - tests/test_voice_pack.py
issues: []
prs: []
sources:
  - git:67de514eecbac9921d1ca95cb4ce21f7f8946a78
contributors:
  - "@holgern"
breaking: false
internal: false
order: 2
---
