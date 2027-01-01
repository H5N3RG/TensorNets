# Agent harness inventory

Current executable registry: 66 canonical commands (31 READ, 35 WRITE),
with argument-dependent approvals for unknown inference selectors and external acquisition. Local run-qualified selectors stay READ; remote inference discovery does not imply remote generation.

| Topic | Canonical commands | Count |
|---|---|---:|
| Core | help, status, preflight, start, stop | 5 |
| Configuration | presets, config get/set | 3 |
| Workers | workers, worker set | 2 |
| Runs | runs, run delete, metrics, logs, wait, pipeline | 6 |
| Network | index, federation | 2 |
| Inference | models, infer, eval, compare | 4 |
| Files | files list/delete | 2 |
| Corpus | corpus inspect/build/status/resume/cancel/activate/use/prepare/preparation/prepstop | 10 |
| Architecture | arch list/inspect/create/edit/use | 5 |
| Sources | sources list/set/delete/check | 4 |
| Web research | web search/read | 2 |
| Posttraining | posttrain get/config/prepare/cancel/preflight/start | 6 |
| Model management | model imports/import/adapters/compose/adapter-delete | 5 |
| Graph | graph get/list/new/open/save-as/mode/apply/preflight/run/status | 10 |

The model receives one typed function, `tns(command: string)`, with compact
discovery and scoped help. The corpus acquisition workflow is static,
file-list-based and shared by the panel, normal service CLI and harness.
DDGS and optional Firecrawl Keyless supply public discovery only. A shared revision-guarded source registry feeds existing immutable acquisition plans; external research and source checks use the approval gate. Posttraining and import use the same command registry, durable job receipts, dataset library and model history. Unscoped help lists usage; scoped help retains descriptions. No Hub or legacy catalogue commands remain. Training requires explicit activation, independent preparation for acquired/BPE datasets, and start; job completion events use the existing subscription
mechanism. The ordinary service CLI and MCP server deliberately expose
different subsets of capabilities.

### Shared operator contract (first consolidation pass)

- The original 35 commands and compatibility aliases remain callable; run delete is the additional WRITE command. Dataset deletion supports explicit --force for historical dependencies only.
- GUI and agent Worker assignments call the same backend with role, active-job
  and corpus-busy guards; exact UI slots and auto-assignment retain their intended semantics.
- CLI / harness preflight use the same Coordinator check; scheduler selects
  online, compatible, idle workers and rejects training/pipelines with Coordinator disabled.
- CLI / harness / MCP config patches validate the complete candidate and commit
  once. A running service is updated through its API, not an external config file write.
- MCP job starts send the actual `type` payload; shell jobs live under
  `tns train` and do not collide with service lifecycle.
- Job stop is honest: queued work and future pipeline dispatch can stop; active
  job and merge cancellation still requires a cooperative worker protocol.
- The model sees the current registry and instructions to follow the selected architecture plan.

Remaining design concerns:
- Keep the capability index compact and generated from the executable registry.
- Avoid duplicate configuration ownership or non-atomic cross-domain edits.
- Keep remote calls and state-changing operations approval-aware.
- Avoid expanding discovery or training features before successful native runs.

Graph get/list/new/open/save-as/mode/apply/preflight/run/status share the authenticated revisioned graph API with Settings and the experimental canvas. Named workflows have independent revisions; grouping and nested edits use the same validated operation contract. The graph contract runs validated native dense workflows through the existing worker scheduler (protocol 14); programmatically generated custom Python definitions still store inert source and are not an execution escape hatch.
