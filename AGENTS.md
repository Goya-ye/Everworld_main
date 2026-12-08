# Core maintenance

Maintain EverWorld code, instructions, configuration, schemas, installation scripts and user documentation. Store project branding and overview media in `docs/assets`. Keep credentials, downloaded model weights and generated runtime data out of version control.

Use English for code comments, instructions, diagnostics and explanatory outputs. User scripts, requested dialogue and literal observed text may use other languages.

Preserve these invariants:

- The planner reasons about the remaining screenplay; the domain brain owns route/reference/edit decisions. Observations, planned outcomes and edited references are different evidence types.
- Brain and verifier use separate reasoning sessions (Codex by default, optionally OpenAI Responses) with native tools disabled. The verifier emits structured review or timestamp requests only; the harness samples evidence and executes domain operations.
- Normal mode allows the configured bounded revision budget. Keep failed verdicts visible when the budget authorizes continuation. Never record intended actions as observed facts.
- Debug mode has two durable gates: next-segment approval and generated-video acceptance. Resume must not bypass either gate.
- Geometry provenance, historical route anchors, object-state evidence, content hashes and world-version checks remain enforced.
- Preserve task-ID resume and uncertain-submission guards. A source change or failed reasoning request does not authorize duplicating a paid video task.
- Full-quality assembly uses original video, never compressed previews. Preserve old attempts and review records.

Validate changes with relevant local checks and packaging checks. Paid generation and publication require user authorization.
