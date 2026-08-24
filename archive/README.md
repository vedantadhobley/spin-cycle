# Archived Python implementation

This directory freezes the Python implementation and its build/runtime files at
the start of the Go rebuild. The source corresponds to the
`fix/verification-audit-iran-war` line at `a5691f3`; the archival commit changes
paths only and preserves Git history.

Use this tree to reconstruct observed behavior, extract scenarios, and explain
known failures. Do not translate its package structure or orchestration
mechanically into Go. The current design baseline is the
[rewrite audit](../docs/audit/README.md).

Moving these files did not stop, rebuild, or alter the existing Python
deployment or its PostgreSQL data. Retiring that deployment is a later cutover
decision with its own parity, migration, rollback, and operations gates.
