# Agent harness inventory

Baseline: main `c63fe12` (2026-12-28). Counted from the executable
`agent_tns.COMMAND_REGISTRY`, not the human-facing terminal help.

| Topic | Canonical commands | Count |
|---|---|---:|
| Core | help, status, preflight, start, stop | 5 |
| Configuration | presets, config get/set | 3 |
| Workers | workers, worker enable/disable/slots | 4 |
| Runs | runs, metrics, logs, wait, pipeline | 5 |
| Network | index, federation | 2 |
| Inference | models, infer, eval, compare | 4 |
| Files | files list/delete | 2 |
| Legacy Hub | hf presets/search/manifest/use | 4 |
| Corpus | corpus status/inspect/prepare/build/activate/resume/cancel/use | 8 |
| Architecture | arch list/inspect/validate/resolve/estimate/plan/export/create/import/edit/use | 11 |
| Total | 27 READ, 21 WRITE/EXTERNAL at registry level | 48 |

Three additional aliases: worker list, run list, corpus list.
The provider receives one function schema, `tns(command: string)`, not 48
separate functions. Some modes are argument-dependent (e.g. remote inference).
After the source-directory change, corpus inspect without a URL also runs as
READ; actual catalogue inspection remains external and approval-gated.
The separately exposed MCP stdio server has 10 tools and does not implement
the full harness coverage. The ordinary CLI is not equivalent to the agent
CLI: for example its start/stop manage the service, not training jobs.

## Findings and proposed consolidation

1. **Exact redundant architecture reads.** In server_arch.dispatch, inspect,
   resolve, validate, estimate, plan and export all return `_get(id, spec)`.
   One canonical inspect operation with optional output projection can retain
   the full information. Keep compatibility aliases until callers migrate.
2. **Overlapping architecture writes.** create/import use the same validated
   registry-save path; edit uses the same path but requires an existing revision.
   Unify implementation and distinguish create/revise/import semantics explicitly.
3. **Worker settings.** enable, disable and slots are facets of one worker
   configuration endpoint. Keep a single patch contract (enabled, slots), with
   compatibility aliases. Do not mix worker management with job cancellation.
4. **Config updates.** The harness currently merges and submits training,
   hardware and individual dotted updates sequentially. This is not a single
   atomic multi-domain update. Consolidate validation and commit for training
   and architecture rather than expand the command list.
5. **Discovery and acquisition.** The four legacy Hub-only commands are
   candidates for compatibility aliases/adapters, not the primary workflow.
   Corpus inspect, build, prepare, status, resume/cancel and activate express
   different states of the acquisition lifecycle. Build and prepare already
   share worker acquisition internals; preserve the saved-mix convenience.
   Provide a local directory, with optional pluggable external search later.
   DDGS would supply untrusted candidate URLs only; validate via the existing
   bounded public-HTTPS inspector. Do not make a search provider a requirement
   for training, or treat a result as licence/host approval.
6. **Protocol drift.** CLI, agent and MCP entry points have independent
   definitions; MCP is substantially smaller, while normal CLI contains
   lifecycle/auth/installer operations intentionally unavailable to the agent.
   A shared capability registry with typed parameters, permission policy and
   explicit frontend-specific exposure should generate all three surfaces.
   Do not expose arbitrary shell, secret retrieval or service shutdown to the
   agent merely for symmetry.
7. **Context overhead.** The baseline generated manual is 7,309 characters
   and is injected on every model step. Topic help also returns metadata for
   every command. Tool responses over 12,000 characters are cut mid-JSON;
   large catalogue replies can lose usable resource IDs/pins. Prefer a short
   capability index, scoped help, valid structured pagination/projections and
   bounded results instead of more commands or larger context windows.
8. **Keep distinct capabilities.** status vs preflight, pipeline vs individual
   training stages, metrics/logs vs run history, eval vs infer vs compare,
   explicit corpus activation vs preparation, and terminal-event waiting are
   not interchangeable. Preserve them and their approval/event contracts.

No existing command is removed by the source-directory increment. The
consolidation above is a proposed follow-up; measure compatibility and
regression coverage before any migration.

## Implemented consolidation

After the source directory increment, the agent has **40 canonical commands**
(22 READ, 18 WRITE/EXTERNAL at registry level) and 12 compatibility aliases.
Architecture inspect now owns the six identical preview operations; create
owns import. Worker set replaces enable/disable/slots with one transactional
assignment; old syntax maps to the same handler. Terminal arch export retains
its bare JSON output. Existing APIs accept legacy action names.

The per-model-call capability map is 723 characters instead of the baseline
7,309-character manual; detailed usage is available on demand. Topic help
returns scoped command metadata, default help avoids repeating descriptions,
and oversized results have an explicit, valid JSON truncation envelope.
Catalogue previews support bounded pages (eight entries by default in the
agent). No training stage, provider, approval gate or event behavior was
removed. The MCP and human service CLI retain their existing contracts;
cross-domain config transactions and deeper protocol unification remain
separate follow-up work.

## Corpus workflow follow-up

The default capability index no longer advertises legacy Hub search. Explicit legacy commands remain available via `tns help hf` for recovering existing configurations. `tns corpus inspect` now returns the fixed German Commons v1.1 inventory, not the old catalogue directory.
