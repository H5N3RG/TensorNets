# Agent harness inventory

Current executable registry: 35 canonical commands (21 READ, 14 WRITE),
with argument-dependent approvals for external inference and acquisition.

| Topic | Canonical commands | Count |
|---|---|---:|
| Core | help, status, preflight, start, stop | 5 |
| Configuration | presets, config get/set | 3 |
| Workers | workers, worker set | 2 |
| Runs | runs, metrics, logs, wait, pipeline | 5 |
| Network | index, federation | 2 |
| Inference | models, infer, eval, compare | 4 |
| Files | files list/delete | 2 |
| Corpus | corpus inspect/build/status/resume/cancel/activate/use | 7 |
| Architecture | arch list/inspect/create/edit/use | 5 |

The model receives one typed function, `tns(command: string)`, with compact
discovery and scoped help. The corpus acquisition workflow is static,
file-list-based and shared by the panel, normal service CLI and harness.
No Hub or legacy catalogue commands remain. Training still requires explicit
activation and start; job completion events use the existing subscription
mechanism. The ordinary service CLI and MCP server deliberately expose
different subsets of capabilities.

Remaining design concerns:
- Keep the capability index compact and generated from the executable registry.
- Avoid duplicate configuration ownership or non-atomic cross-domain edits.
- Keep remote calls and state-changing operations approval-aware.
- Avoid expanding discovery or training features before successful native runs.
