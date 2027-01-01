# CLI and Agent harness: current command inventory

The service CLI, built-in Agent harness, web UI and optional external MCP
bridge share authenticated backend contracts. They deliberately have different
surfaces rather than identical command grammars.

The embedded Agent receives the typed `tns(command: string)` tool and scoped
help from the executable registry. At the current implementation baseline it
exposes **82 canonical commands (35 READ, 47 WRITE) and 13 compatibility
aliases**. Counts refer to the embedded registry, not argparse's service
administration subcommands. Some actions have argument-dependent approvals
(e.g. inference selector resolution).

| Topic | Canonical commands | Count |
| --- | --- | ---: |
| Core | help, status, preflight, start, stop | 5 |
| Configuration | presets, config get/set | 3 |
| Workers | workers, worker set | 2 |
| Runs | runs, run delete, metrics, logs, wait, pipeline | 6 |
| Network | index, federation | 2 |
| Broker board | board status/join/leave/preview/publish/apply/decide/withdraw/cancel | 9 |
| Inference | infer, eval, compare | 3 |
| Files | files list/delete | 2 |
| Corpus | corpus prepare/preparation/prepstop/status/inspect/build/activate/resume/cancel/use | 10 |
| Model management | model list/imports/import/adapters/compose/adapter-delete | 6 |
| Posttraining | posttrain get/config/prepare/cancel/preflight/start | 6 |
| Graph | graph get/list/new/open/delete/save-as/preflight/run/status/stop/apply | 11 |
| Custom nodes | custom-node list/inspect/scaffold/fork/save/request-delete | 6 |
| Sources | sources list/set/delete/check | 4 |
| Web research | web search/read | 2 |
| Architecture | arch list/inspect/create/edit/use | 5 |

`tns models` is an Agent compatibility alias for `tns model list`, not a
second catalog. The normal terminal uses `tns --help` and
`tns graph --help`; inside the agent, scoped discovery uses
`tns help graph`. The normal `tns start/stop` commands manage the service;
the classic direct-training commands are under `tns train`. In the Agent,
`start/stop` refer to classic jobs. Use Graph for new workflows rather than
confusing legacy jobs with service lifecycle.

## Shared Graph contract

`graph get` supports summaries, node and definition inspection; `graph list`
supports workflow previews. Named graphs can be created, opened, copied and
deleted. Mutation requires an exact revision; a structured operation array
is validated atomically. Preflight is independently callable and does not
dispatch work. Run pins the revision; status can inspect active execution,
jobs, event/node telemetry and history. Stop targets the exact workflow event.

For a local CPU-friendly smoke test, from a repository checkout with a running
Coordinator and compatible enabled Worker:

```bash
tns graph new "CPU smoke"
REV="$(tns graph get --summary | python3 -c 'import json,sys; print(json.load(sys.stdin)["revision"])')"
OPS="$(python3 -c 'import json; print(json.dumps([{"op":"replace","graph":json.load(open("samples/graph-dense.json"))}]))')"
tns graph apply --revision "$REV" --json "$OPS"
REV="$(tns graph get --summary | python3 -c 'import json,sys; print(json.load(sys.stdin)["revision"])')"
tns graph preflight --revision "$REV"
# Run only if preflight reports ready:
tns graph run --revision "$REV"
tns graph status --jobs --limit 15
tns model list
```

This changes the active graph; it does not rewrite existing named workflows.
Inspect the final workflow status and model catalog after completion. The
included data and small model are intended for pipeline validation, not a
quality benchmark.

Graph definitions are generated/edited through the validated operations
contract, including typed custom Python definitions. Custom source remains
inert: the Agent has no general-purpose Python executor or shell escape through the graph system. Separate local custom packages share the graph registry; the Agent can create and edit inert draft files but cannot authorize or revoke executable code. The local operator must explicitly trust an exact reviewed digest through the terminal or authenticated operator panel; the Agent cannot call its approval API. `custom-node fork` generates an inert SDK v2 package from one of the three supported native data operations; its declarative reference/service planner does not execute Python during preflight.

## Data, models and network

The data source registry is shared with the UI/CLI and uses revision checks.
External searches/checks/acquisition are explicit operations rather than
hidden background calls. Source-list and direct-file acquisition are separate
from preparation. Graph training consumes prepared data without implicit
tokenization.

Examples of CLI inspection:
```bash
tns sources list
tns files list
tns corpus preparation --library
tns model list
tns model imports
tns model adapters
tns board status
```

An explicit causal preparation recipe can be passed independently of training:

```bash
tns corpus prepare --recipe '{"ref":"file:my-data.txt","objective":"pretraining","tokenizer_type":"bpe","vocab_size":8192,"context_length":128,"token_budget":2000000,"token_budget_mode":"up_to","validation_fraction":0.05,"seed":0}'
```

Select a real original dataset from the library first. Use scoped command
help for available worker, recipe, cancel and deduplication flags. Older
corpus activation/use operations remain part of the classic compatibility
path; Graph uses typed exact dataset artifacts instead.

The Broker board commands allow explicit join/leave, offer preview/publish,
application/decision, withdrawal and cancellation. The board does not bypass
direct peer authorization and is not a shell or remote-job submission
interface. Remote model discovery likewise does not imply local or delegated
inference execution.

## Permission and event model

Ask/Auto settings apply to enabled Agent capabilities, not unlimited command
execution. External research and acquisitions, model mutation and graph/job
changes are approval-aware operations. Local run-qualified inference reads
remain READ; unknown selectors receive argument-dependent treatment. The
Agent cannot use provider settings or custom Python source to circumvent
backend validation, active-job guards or authorized peer connectivity.

Agent wake on completion is optional per session and driven by exact terminal
job receipts. A progress-only update does not trigger a completed-job
continuation. Interrupting chat suspends the pending Agent continuation;
stopping a training job remains a separate explicit operation. Durable event
history is not a guarantee of process recovery after restart.

The MCP stdio bridge is a smaller compatibility surface with its own
registered tools. See `python mcp_server.py --help` for current connection
options. It is not a general shell transport or a mirror of every Agent
command.

## Maintenance rules

- Derive capability counts and help from the executable registry when auditing.
- Keep graph, CLI and agent operations pointed at the same backend contract;
  avoid inventing a second implementation for convenience.
- Preserve exact revision checks and immutable artifact identities.
- Keep data preparation and model training distinct; do not reintroduce
  mandatory corpus acquisition/curation in a training call.
- Every new operation should report honest capability, progress, failure
  and terminal status; unknown telemetry is not zero.
- Classic jobs, configuration and architecture commands are compatibility
  paths, not proof that the Graph requires the same hardcoded composition.
