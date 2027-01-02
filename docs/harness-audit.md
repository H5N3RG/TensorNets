# Python workflow tool contract

The agent uses the same `tns workflow` grammar as the CLI: list/get/new/open,
clone, save Python source at an exact revision, syntax preflight, request run,
status, trace and stop by exact event ID.

The operator-only approval route is not available in the agent transport.
A source revision must be reviewed before local execution. It runs with the
local OS-user permissions, not in a security sandbox. Agent Ask mode is an
additional approval boundary, not a substitute for source review.

The trace is a sampled observation of real Torch operations, not a model
configuration. Code and execution receipts remain authoritative. Retained
native data, worker, architecture, model and training commands are explicit
services rather than workflow building blocks.
