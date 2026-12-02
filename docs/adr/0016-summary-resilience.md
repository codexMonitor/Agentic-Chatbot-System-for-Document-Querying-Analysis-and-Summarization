# ADR-0016: Preserve partial summaries during provider failures

## Status

Accepted

## Context

A long free-tier summarization can lose completed work when one model call exhausts its retries.
The earlier T2.8 specification avoided a second node-level retry layer to prevent retry counts from
multiplying. The requested recovery behavior deliberately changes that rule for summarization.

## Decision

Keep the provider's existing retry mechanism. After mapping, wait for the configured pause and make
one additional provider invocation for each failed part. Try a failed merge once more, then concatenate
its inputs in order. Never retry provider authentication or access failures. Stop scheduling work at
the request deadline, retain completed parts, and explain missing parts in the answer. If no part
produced a summary, retain the existing error answer. Report remaining failed parts, recovered parts,
and merge fallbacks in results and usage, including evaluation totals.

## Consequences

The extra invocation can itself use the provider's retry budget, so it increases calls and cost:
at most two invocations per failed map or merge operation, each with its normal provider retries.
The shared deadline limits waiting and scheduling; already-running threads cannot be forcibly
cancelled, although real provider calls retain their configured timeouts. Concatenation preserves
content and order but may be longer and less coherent than a successful merge. Part counts refer to
the selected chunks after any configured filtering, sampling, or reference removal.
