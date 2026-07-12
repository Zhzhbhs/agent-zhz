# B2/B3 Reliability Improvements

## B3 validation and execution

- Recursive JSON-Schema-style validation now covers nested objects/arrays,
  enum/const, patterns, length/item limits, numeric ranges, `anyOf`, and
  `oneOf`.
- Validation and routing errors use specific codes such as
  `SCHEMA_VALIDATION_FAILED`, `TOOL_CALL_INVALID`, `TOOL_NOT_FOUND`, and
  `TOOL_LOAD_FAILED`.
- Successful calls are journaled by a fingerprint containing toolset, name,
  arguments, implementation path, and tool version. Replaying the exact call
  in the same run directory returns the recorded result with
  `idempotency_hit=true` instead of repeating side effects.
- Failed results are not cached. Retry is opt-in per tool, bounded, and uses
  exponential backoff.
- Logs include attempts, tool version, fingerprint, and idempotency status.

## B2 restricted execution

`code_executor` now launches isolated Python (`-I -S`) with a sanitized
environment, private temporary HOME/TMPDIR, process-group termination, and
CPU/memory/file/process/file-descriptor/core-dump limits. AST and import/API
allowlists remain in force.

This is still a restricted local executor, not a container or kernel-enforced
network namespace. Truly untrusted code should run in a disposable container
with seccomp/AppArmor and network disabled.

## Post-training candidates

The mini post-training lab now generates at least two candidates per task: a
positive B3/B2 trajectory and a real counterfactual trajectory with an invalid
or incomplete tool call. Both are executed and scored by the verifier. DPO
preference records use the lowest-scoring real trajectory for the same task,
rather than a templated rejected sentence whenever possible.

