# ADR-0019: Generate report charts offline

- **Status:** Accepted for T5.10

## Context

The Phase 5 procedure assigns report figures to the human and normally requires tasks in order.
The Product Owner authorized T5.10 as a narrow exception, independently of unfinished T5.1 work.

## Decision

Generate three charts offline from existing result JSON files, with their sources recorded.
For baseline key-fact bars only, use the baseline re-scored with key facts and mark those bars.
The human will update the procedure and remains responsible for report placement and captions.

## Consequences

No new evaluation or API calls are needed. The charts do not replace human review of the
measurements, missing values, or report presentation.
