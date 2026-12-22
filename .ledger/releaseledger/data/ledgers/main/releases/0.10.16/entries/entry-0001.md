---
schema_version: 2
object_type: release_entry
versioning:
  schema_version: 1
  revision: 1
entry_id: entry-0001
release_version: 0.10.16
kind: fixed
summary:
  Fixed sentence-ending context timing alignment for split possessives and multiple
  silent closing parentheses
status: accepted
audience: null
scopes: []
source_refs:
  - git:6880228d3466598e0c31b5a0bbfd8111b349c81f
paths:
  - docs/sentence_ending_context.md
  - pykokoro/short_sentence_handler.py
  - tests/test_audio_generator_performance.py
  - tests/test_short_sentence_handler.py
issues: []
prs: []
sources:
  - git:6880228d3466598e0c31b5a0bbfd8111b349c81f
contributors:
  - "@holgern"
breaking: false
internal: false
order: 1
---
