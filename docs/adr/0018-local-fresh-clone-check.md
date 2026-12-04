# ADR-0018: Use a local source for the T5.6 fresh-clone check

- **Status:** Accepted for T5.6

## Context

T5.6 specifies cloning the GitHub URL. The delivery request instead requires an offline check
using a local clone, without real API calls.

## Decision

Clone the committed local branch into a new temporary directory and follow the README there,
substituting the local repository path for the GitHub URL. Use only the example configuration.

## Consequences

The check exercises the committed files and clean-environment setup, but does not verify the
remote repository or its availability. The human reviews and pushes the local commits.
