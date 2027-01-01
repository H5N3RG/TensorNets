# Root layout audit

Baseline: published commit `8cb990a` (70 tracked root Python modules). This is an inventory of
actual dependencies and upgrade contracts, not a proposal to delete all
compatibility paths merely because the Graph UI has replaced a tab.

## Method and findings

Parsed every root Python file with Python's AST and indexed all import
statements, including imports inside functions. Checked dynamic imports,
Flask route registration, shell launchers, subprocess paths, template copying,
tracked references (including tests and docs), and copied-install source
selection. All 70 modules are active or independently callable. Zero
whole-file deletions are justified by the current evidence.

The six modules without static inbound imports are **not** legacy. Four are launchers:
`cli.py` is the installed CLI entrypoint; `server.py` is the HTTP/systemd
entrypoint; `node.py` is launched as a worker subprocess by
`server_workers.py` and also by setup; `setup_config.py` is invoked by setup's
local-checkout mode. Two more have important non-import references:
`mcp_server.py` is an independent executable referenced by server_agent's MCP
configuration, and `torch_export_runtime.py` is read as source text by
workflow_export to make a portable Torch export. Removing either because it
has no static imports would silently remove a supported product feature.

The tracked samples, browser assets and docs also have consumers:
`starter_corpus.txt` is the bundled local corpus; the four URL lists are
external public dataset indices referenced by corpus_builder; all five
graph JSON files are portable workflow examples documented in README.
`assets/app.*`, `assets/nodetorch.*` and the logo are panel resources.

Three unreferenced helper functions are safe to remove *within the current
repository*. A tracked full-text search found no caller, test or documented
public contract:
- `tokenizer.ensure_run_tokenizer`: obsolete implicit tokenizer creation
  inside a run (preparation is now explicit). Keep the active tokenizer
  loading/configuration functions.
- `corpus_tokens.estimate_token_budget`: unused fixed tokens-per-parameter
  heuristic; budgets are configured by actual graph settings.
- `agent_auth.decode_jwt_payload`: unused unsigned JWT payload helper;
  keep the active signature/JWKS validation functions.

No user data or compatibility artifacts should be deleted as a consequence.

## Future package map (70 modules; proposed ownership, not moved yet)

| Namespace | Current modules |
|---|---|
| root launchers/bootstrap | cli, server, node, mcp_server, setup_config, hardware, runtime_env |
| agent | agent, agent_auth, agent_job_wake, agent_tns, web_research, server_agent |
| graph | nodetorch, nodetorch_ops, graph_data_jobs, graph_posttraining, graph_resume, server_nodetorch, server_graph_runtime, workflow_export, torch_export_runtime, server_graph_artifacts |
| data | corpus_builder, corpus_store, corpus_tokens, corpus_worker, data_recipe, dataset, prepared_peer, preprocessing, preprocessing_worker, posttraining_data, tokenizer, server_corpus, server_data, server_preprocessing, server_sources, server_uploads |
| model/training/inference | architecture, core, flexolmo_backend, model_backends, vulkan_backend, inference, posttraining_worker, server_arch, server_model_import, server_openai, server_posttraining, server_training, server_training_config, server_runs |
| network | broker, broker_board, pairing, radar, swarm, worker_pool, server_board, server_federation, server_swarm, server_workers |
| application shared | config, eventlog, job_events, server_auth, server_jobs, server_routes, server_state |

Separate modules within each domain are often desirable: network bulletin
board vs scheduler, worker process vs coordinator, data acquisition vs
preparation, graph IR vs execution, authentication vs agent session handling.
Collapsing these into a giant module would improve file count but worsen
separation of responsibility.

## Actual legacy seams to audit before removing APIs

1. **Classic control surface:** Settings' compatibility editors still call
   `server_arch` and `server_training_config`; `server_routes.register_routes`
   explicitly registers /api/arch, /api/pipeline, training preflight and stop.
   Graph runtime also calls shared server_training functions. Remove classic
   selectors and CLI/Harness commands only after a capability-by-capability
   graph parity test; don't discard shared server_training.
2. **Old trunk/expert and flat runs:** the old model implementations still
   load checkpoints, serve inference, and maintain run histories.
   `server_training.has_legacy_files` discovers persisted flat run artifacts;
   legacy_uploads_dir still makes previous uploads available. Keep read/delete
   compatibility for real user models; don't treat these paths as dead code.
3. **Pairing and old broker federation:** pairing.py is still invoked by node's
   pairing fallback and endpoints /pairing/info and /pairing/accept, worker
   connection management and Radar. Broker board is a bulletin board rather
   than automatic scheduler; older broker lease operations still carry real
   direct transfer/authorization flows. A separate network-contract migration
   is needed, not removal by filename.
4. **Large implementation seams:** server_training (run/checkpoint lifecycle,
   scheduler, upload compatibility, metric/comparison), server_routes (legacy
   dispatch plus Flask registration), and config (settings validation,
   persistence, role configuration and paths) are the high-value decomposition
   targets. Extract only cohesive implementations with tests; do not merge
   server_state, server_auth or worker_pool just because they are small.

## Migration plan and safety gates

A copied install is not a git checkout. Before this patch, both setup.sh and
`tns update` copied root *.py plus explicitly listed directories
(`docs`, `assets`, `samples`; updater also copied `tests`). An old installed
CLI cannot see arbitrary package directories in a new source checkout. It
also records the source commit as installed, meaning a second plain update
can say "Already up to date" while the package directory is absent.

**Stage 1 (this change):** reserve a single `tensornets/` application package
namespace for both setup and updater. Keep all existing active modules in
place. Test old flat copy → bridge update → subsequent package-containing
update; test fresh setup, package assets, unrelated directories excluded, and
existing token/config/checkpoint/corpus/dataset state unchanged. A skipped
bridge test also verifies exactly why ordinary retry does not suffice and
that forced update can repair it *only while the new updater is independently
importable without the package*. No package has become mandatory in this
release.

**Stage 2 (separately):** before making any package import mandatory, retain a
small package-independent root CLI/bootstrap including enough config and
update logic to repair a skipped bridge via `tns update --force` or provide
and verify a separate installer repair path. Test direct upgrades from
pre-bridge releases with real packages missing, forced repair, restart and
worker registration. Don't assume every user installs intermediate releases.
Validate source selection and destination paths before copying any directory;
retain protected state. Test git checkout and dev links independently.
Move modules incrementally along the package map; fix absolute paths
(`config.ROOT`, `server_state.ROOT`, hardware/Vulkan probes and export
template paths) explicitly. Once callers are updated and upgrade proof is
green, add an explicit migration list of retired *source filenames* only;
never delete files just because they are absent upstream. Preserve old
source outside the import path or omit deletion when ownership is unknown.
Avoid permanent root import shims as they would negate the cleanup.

**Stage 3:** verify worker/Coordinator/Broker start, graph import/export,
acquisition, preprocessing, CPU training and inference, CLI/Harness/MCP,
browser routes and copied-install upgrades. Only then retire compatibility
selectors or routes when their remaining documented consumers have moved.

## Stage 2: network package migration

The nine network modules in the proposed map (except for the independent
`broker.py` launcher) now live under `tensornets/network/`. The namespace
contains no root forwarding shims. Explicit imports ensure old stale flat
modules in a copied installation are ignored; they are not deleted without
managed-source ownership.

The root CLI dispatches `update` through a dependency-independent parser
before building the full application parser. The mandatory network layout is
checked using local paths, not imports; incomplete copied installs, including
those whose old updater falsely recorded the new commit as installed, give
an explicit `tns update --force` repair instruction. Forced re-sync copies the
package directory and validates the expected files before recording success.
The server, standalone worker and broker entrypoints report the same diagnostic.
