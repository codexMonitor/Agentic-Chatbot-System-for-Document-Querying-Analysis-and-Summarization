# Sprint 05: Hardening

## Goal

Improve maintainability, safe logging, and architecture documentation without changing the
document assistant's existing behavior.

## Planned

- [x] T5.1 Refactor.
- [x] T5.2 Logging and errors.
- [x] T5.5 Diagrams from code.
- [x] T5.6 Delivery documentation and fresh-clone check.
- [ ] T5.9 Hosted demo: code ready; the human creates and checks the hosted app.

Other Phase 5 tasks are outside this work.

## Done

- T5.1: Share the common cited-answer path and document and type the affected node factories.
- T5.1 audit: 137 public functions typed and documented, no tests deleted; cleanup merged in
  `phase-5/cleanup`.
- T5.2: Centralize logging for the entry points and application error types; omit provider error
  details from node logs.
- T5.5: Document the architecture and ingestion pipeline and verify the graph exporter offline.
- T5.6: Update the Windows setup and usage guide, complete the ADR index, and verify setup,
  offline tests, and CLI in a local fresh clone. See ADR-0018 for the local-clone substitution.
- T5.7: Prepare the [report evidence guide](../report-evidence.md); traces and figures await the human.
- T5.10 (added by the Product Owner): Generate three report charts offline from saved evaluation
  and cost-study results.
- T5.8: Add chat provider and model options to the evaluation runner and an offline comparison
  script. The human ran both models on 2026-12-11: quality was about the same, and Claude's estimated
  cost was lower (QA $0.007217 against $0.010770; summary $0.024506 against $0.030328). These are
  single runs; see [ADR-0020](../adr/0020-llm-comparison-method.md#result) for the caveats. Rating
  the two summaries awaits the human.
- T5.9: Prepare a read-only public demo instead of the shared upload space in the spec
  ([ADR-0021](../adr/0021-read-only-public-demo.md)): entry file, demo mode, usage limits, seeding
  script, optional password and [hosting steps](../../README.md#hosting). Hosting awaits the human.
- Type checking: `mypy --ignore-missing-imports src\doc_agent` reported 28 errors in eight
  files, including provider SDK type mismatches and existing application typing issues.
  A permanent checker configuration was not added because resolving them requires broader work.

## Decisions

- No permanent mypy dependency or configuration for this sprint.

## Review

Human: record the demonstration and feedback here.

## Retrospective

- What went well:
- What to improve:
- Actions for the next sprint:
