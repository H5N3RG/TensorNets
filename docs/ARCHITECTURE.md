# Architecture and contracts

This document describes the current implementation, not a promise that every
PyTorch operation, external model format or distributed algorithm is available.
The [README](../README.md) is the operator's starting point; intended future work
is identified separately in the [roadmap](architecture-roadmap.md).

## Control plane, execution and shared state

The application is a Python service with a web UI, independent Coordinator,
Worker and Broker roles, a normal CLI and an in-panel Agent harness. The web UI
is now Graph-first. Graph, Training data, Model Gallery, Network, Custom nodes and Settings
are primary workspaces; management pages use a coherent workspace layout. Agent and Log console are independent drawers. Compatibility
training and saved-run controls remain in Settings' Workspace tools.

The Coordinator owns graph validation, execution planning, artifact registration
and the scheduler. Workers advertise their capabilities and perform authorized
work against pinned contracts. The Broker is optional and handles discovery,
membership, offers or legacy capacity leases, not training itself.

```text
Canvas / CLI / Agent ──→ authenticated HTTP contracts ──→ Coordinator
                                                          ├─ Graph IR and planner
                                                          ├─ Worker scheduler
                                                          ├─ Dataset/model libraries
                                                          ├─ Run and event history
                                                          └─ Local model inference
                                      Worker(s) ←── jobs + verified artifacts
                                           │
                               optional private peer transfer
                                           │
                              optional Broker / discovery board
```

Local changes are transactional at the relevant backend boundary. Complex
operations retain their own identities and status; a UI tab is not a separate
source of truth.

### Code map

The first package migration moved nine network implementation modules into
`tensornets/network/`; independent launchers and other active domains remain
flat until their own upgrade-tested migrations. See the [root layout audit](root-layout-audit.md).

| Area | Main implementation |
| --- | --- |
| Graph IR, native registry, graph API | `nodetorch.py`, `server_nodetorch.py` |
| Graph runtime, model artifact operations | `server_graph_runtime.py`, `server_graph_artifacts.py` |
| Service routes, shared state and authentication | `server_routes.py`, `server_state.py`, `server_auth.py` |
| Worker/task management | `node.py`, `tensornets/network/server_workers.py`, `server_jobs.py`, `server_training.py` |
| Data and sources | `corpus_store.py`, `server_corpus.py`, `server_data.py`, `server_sources.py`, `server_preprocessing.py`, `server_uploads.py` |
| Model catalog, inference, posttraining | `server_model_import.py`, `server_openai.py`, `server_posttraining.py`, `server_runs.py` |
| Network and discovery | `broker.py`, `tensornets/network/server_board.py`, `tensornets/network/server_federation.py`, `tensornets/network/server_swarm.py` |
| Agent and operator surfaces | `cli.py`, `server_agent.py`, `mcp_server.py`, `job_events.py` |

## Graph contract

The schema-2 graph IR is a typed directed acyclic graph of nodes and edges
with an associated custom-definition library. Named workflows have independent
revisions, and exactly one shared active selection. This is a pipeline-level
representation, not an FX trace or arbitrary Python reverse compiler.

- Revisions are calculated from workflow identity and canonical graph
  content. Mutating requests use compare-and-swap revision checks. Stale
  edits/deletes are rejected instead of overwriting newer edits.
- Nodes accept typed inputs and produce typed outputs. Only compatible ports
  connect; individual input ports have one producer. Required inputs and
  acyclicity are checked. Subgraphs have bounded nesting depth and explicit
  external ports.
- Applying a structural edit, grouping, creating a custom definition or
  editing a subgraph goes through the same graph operation API. Python
  definitions are inspected statically for annotations and literal defaults;
  embedded workflow source is inert and not automatically executed. Installed local custom-node packages use separately authorized, digest-pinned native operation entries.
- Preflight compiles against available capabilities and the exact saved graph
  revision. It resolves execution placement, architecture, data, tokenizer,
  objective, model and optimizer/scheduler constraints. Preflight cannot
  guarantee a successful future run or fit on hardware whose workload
  requirements change.
- Run pins the validated revision and plan. Graph editing does not mutate an
  active execution. Deleting the running workflow is disallowed. Deletion of
  other workflows does not delete training data, model weights or run history.
- Workflows are stored in the revisioned `.tensornets/nodetorch-v2.json`
  registry. The older experimental schema is not automatically executed or
  converted; existing model/run artifacts remain separately managed.

### Native execution

The registered native operations lower to the worker scheduler and coordinator
artifact operations. They do not invoke arbitrary generated code.

| Operation chain | Behavior |
| --- | --- |
| Acquire → original dataset → prepare → prepared dataset/tokenizer | Explicit acquisition and token production; immutable references. |
| Prepared dataset → Causal LM training | Native Dense, Qwen3 or an applicable supported FlexOlmo plan. |
| Model → optimizer → scheduler → trainer | Validated compatible Torch constructors and runtime parameters. |
| Worker Pool → Distribution Strategy → Execution Context | Placement policy; enabled/compatible worker validation. |
| Save Model → inference/download | Registered model artifact; local coordinator inference or export. |
| Load Saved Model → Merge Models | Supported dense weight interpolation on matching architecture, tensor and tokenizer identity, creating a separate run. |
| Load Saved Model → Prepare Posttraining Data → Posttraining | Immutable compatible dense base, explicit data preparation and full or supported LoRA updates. |
| Load Training Checkpoint → Causal LM training | Full compatible graph training resume in a new child run; parent unchanged. |

An empty worker pool means eligible automatic selection, not permission to
use every arbitrary peer. Explicit worker names constrain placement. Single
worker is the ordinary dense strategy. A selected worker must be available,
enabled and compatible; a missing explicitly designated specialist is not
silently substituted. Currently, independent trainer branches execute in
sequence and only one graph workflow is active at a Coordinator. Coordinator
operations remain local unless a distinct supported contract delegates them.

### Local custom-node extension SDK

SDK v2 (backward compatible with v1) discovers bounded package metadata and Python syntax from
`custom_nodes/<package>/` without importing modules. Each operation identity pins
package version and content SHA-256 by embedding the digest in its ID. Its
schema is registered into the existing CORE, PLANNERS and RUNNERS registries;
there is no separate workflow engine. Previously seen contracts remain
structurally available to saved graphs after edits, revocation or removal, but
cannot run until the exact package revision is present and approved.

A local terminal or an authenticated panel operator explicitly authorizes reviewed bytes. The Agent may scaffold/fork/edit/inspect but its internal transport cannot authorize or revoke trust. A panel review challenge binds the decision to exact package bytes. The planner checks requirements,
typed parameters, current digest and permission
without running package Python. SDK v2 declarative reference mappings preserve
canonical RawDataset, PreparedDataset, Tokenizer and WorkerPool handles.
A service planner can map a reviewed manifest recipe to the existing native
data-preparation planner, or resolve an original/prepared dataset library
reference. Only these three native operations are currently forkable. A trusted
snapshot child may call exactly the corresponding pinned native service, with
the actual connected inputs and planned parameters; the Coordinator compares
the request and dispatches the same existing worker preparation lifecycle.
It rejects altered output references and traces exact passthrough origins
for native trainer/tokenizer pairing. Native artifact metadata describes
measured shard token counts, not nonexistent document offsets.

The runner executes local Python with bounded JSON inputs/outputs and a
single bounded service exchange. Dependency installation is manual. This is
process isolation, not a security sandbox: approved Python has OS-user
privileges. Only shared verified services may dispatch workers; custom Python
cannot be delegated to remote workers. Embedded workflow Python remains
design-only. See
[Custom-node development](custom-nodes.md).

### Export

JSON export preserves the IR. Python export emits a standalone PyTorch
program for supported local plain-text dense workflows, together with the
appropriate bundle when necessary. The generated program exposes local input,
device and output options; use the exported program's help rather than relying
on TensorNets paths.

Remote acquisition, distributed deployment, prepared remote artifacts,
FlexOlmo assemblies, resume and posttraining are not automatically reproduced
by standalone Python export. Unsupported/custom source can be exported for
design and further development, but is not advertised as executable parity.

## Data pipeline

The source registry accepts public HTTPS file lists and direct supported files.
Entries are revision-guarded; acquisition pins its resolved list and options,
so editing/deleting a source does not silently redefine a running job.

- A manifest records original file identities, optional publisher digests and
  declared sizes. Host restrictions, supported suffix checks and bounded
  fetches protect the acquisition path. A source check probes availability;
  it does not certify every file or the source license.
- Acquisition uses complete original-file objects, verifies supplied
  integrity metadata and records observed digests. Source bytes are retained
  without implicit normalization, deduplication or tokenization. Stored-byte
  targets and download-byte ceilings are independent and may be explicitly
  unbounded. Retries, partial state and range validators allow supported
  downloads to resume.
- The local library includes uploaded/local original data, acquired data,
  supported local token shards and prepared artifacts. A prepared dataset
  is not merely a mutable file name: it identifies the preparation result
  and corresponding tokenizer.
- Preparation pins the source identity and canonical recipe. Causal recipe
  schema 2 records tokenizer, vocabulary, context, seed, validation split,
  partitions and token-budget policy. Preparation itself uses an eligible
  worker to produce the common tokenizer and token shards; a pool allowlist
  does not imply a distributed tokenizer-training algorithm.
- Tokenization is an explicit streaming operation with bounded tokenizer
  sampling. Train/validation ranges and applicable specialist partitions
  are separate. Up-to mode allows valid underfill; exact mode fails a
  shortfall without padding/repeating data to meet the count. Failed or
  partial work is not reported as a successful full preparation.
- Training receives the pinned tokenizer and token artifacts via verified
  private transfer. It does not silently reacquire, reclean or retokenize
  the chosen dataset.

Original and prepared assets are separate, allowing compatible completed
results to be reused. Optional deduplication is a recipe decision rather
than an obligatory quality filter; already known filtered sources can skip it.
Deleting a dataset is guarded against active consumption. Explicit force
overrides historical references, not active work, and does not cascade delete
model weights. Content-addressed shared caches are separate from a library
record's lifecycle.

## Models, posttraining and decentralization

The supported working model scope is causal language modeling:

- Native Dense, including the supported experimental Vulkan path.
- Qwen3 Dense, backed by the upstream Transformers implementation.
- FlexOlmo, backed by the upstream independently trainable expert
  implementation. A sealed reference is trained first. Each specialist
  receives the same verified reference and trains its assigned FFN and router
  rows on its assigned data partition. The Coordinator can assemble verified
  compatible specialist updates without a final joint retraining stage.

There is no general claim that arbitrary separately trained Dense shards can be
merged into one equivalent trained Dense model. DDP, FSDP, pipeline parallelism
and periodic Local-SGD/DiLoCo aggregation are distinct strategies which are not
yet implemented as graph runtime operations.

Supervised fine-tuning and continued causal pretraining pin an existing dense
base and the base tokenizer. Explicit SFT preparation produces assistant-only
loss masks over complete examples with compatible EOS semantics. Weight updates
can be full, or compatible Qwen3 PEFT LoRA. The adapter carries a base/tokenizer
identity and is not a standalone inference artifact. Composing a compatible
adapter creates a separate model.

Resume uses the full compatible graph training checkpoint, including optimizer,
scheduler and RNG state. It validates architecture, exact preparation/tokenizer
identities, precision and runtime compatibility. A child run records ancestry
without modifying the parent. Weight-only Safetensors is not a full resume
checkpoint.

### Catalog and inference

Model Gallery uses the existing authenticated model catalog rather than a second
artifact store. Format, task/family, architecture and origin are distinct.
TensorNets checkpoints (.pt), verified Safetensors model weights, compatible
adapter ZIP bundles, local imported models and remote advertised entries can
be inspected. A remote entry's actual storage format may be unknown. It is not
a proxy guarantee that the local Coordinator can load or serve that model.

Local imports require compatible known model/tokenizer metadata and existing
Safetensors in `model_imports/`; arbitrary legacy PyTorch files and external
model Python are not trusted imports. GGUF, arbitrary .ckpt, quantized model
formats, multimodal inference and diffusion are future extension points, not
implemented by this catalog. Lifecycle operations check exact identity and
active/dependent use before deletion.

The API switch gates the authenticated `/v1/models`, `/v1/completions`,
`/v1/chat/completions` routes and suppresses inference advertisements when
disabled. It does not disable internal panel inference. Current implementation
supports compatible local, non-streaming text inference; remote addresses
and credentials must be handled separately.

## Network and trust boundaries

Roles are independent of connection approval and worker scheduling permission.
A Coordinator can run its own Worker and separately serve as Broker. Node
discovery or appearance in a list is not proof of authorization or availability.

Direct peer connections use approved peer credentials, with applicable
instance-token compatibility. The default firewall mode is manual approval;
other configured modes constrain automatic acceptance. Revocation and
allow/deny policies remain separate from resource scheduling.

Optional private BitTorrent-assisted artifact transfers use authenticated
rendezvous and trusted private endpoints, content digest/length checks and
HTTP fallback. Public DHT, peer exchange and automatic public port mapping
are disabled. A private torrent flag is not an encryption or authentication
mechanism.

The **Broker job board** is an additional opt-in discovery plane:

1. Join a selected Broker with locally enabled role(s).
2. A Coordinator previews the metadata of an exact saved native causal graph
   revision and optionally publishes a bounded-slot, expiring offer.
3. Volunteering Workers apply; the publisher accepts/declines.
4. An accepted application reveals contact information for subsequent direct
   authorization and actual worker connection.
5. The usual worker role, enable/placement and graph preflight checks apply.

There is no automatic training delegation, token sharing, model/data transfer
or public graph publication through the board. Public Broker requests require
HTTPS, while trusted private/loopback HTTP remains available and unencrypted.
Local board preference persists; the broker's offer/member/application state
is ephemeral across restart. Rejoin/republish when necessary. The older
aggregate-capacity federation lease path is separate and retained for
compatibility.

Board estimates (parameter count, context/steps, nominal weight size, etc.) do
not represent measured peak VRAM or fit on all workers. Member hardware is
self-reported. Board approval does not certify useful compute. There is no
current cryptographically signed reliability certificate, execution-credit
ledger or verified peer reputation.

## Diagnostics and persistence

A training step counter is not checkpoint completion. Reported loss, validation
loss, throughput and accelerator memory allocation are recorded when available
and associated with particular run/phase/worker or graph event IDs. Do not
interpret missing telemetry as zero, a CPU worker as missing a known GPU, or
an accelerator allocation figure as physical-device total memory.

The Graph Jobs manager displays active execution, dispatched jobs, planned
remaining stages and completed receipts. Its Loss monitor plots measured series
with a legend. The scheduler records terminal completion only when required
artifacts have been transferred, verified and registered; timeout or heartbeat
loss alone does not establish a successful checkpoint. Abort stops future
dispatch and requests eligible active cancellation; it does not promise to
roll back already completed side effects.

The runtime records exact durable job receipts in `agent_job_events.sqlite3`
and per-run logs/metrics. Agent completion wake subscribes to those terminal
events, not arbitrary progress percentages. Graph submissions and explicit waits
on an active graph subscribe to the outer graph event, so an inner training
receipt cannot wake the Agent before export and inference finish. At wake,
`job_reports.py` projects bounded summaries of the exact execution's retained
worker metrics, measured validations and executed inference nodes. The
original receipts stay compact. A missing measurement is null and a completed
execution is not a quality verdict; these reports carry no write authorization.
Active in-memory dispatch may be
interrupted by coordinator restart: saved graphs, artifacts, and durable
history persist but all running Python tasks are not magically resumed.

Key storage locations relative to the installed application:

| Path | Contents |
| --- | --- |
| `.tensornets/` | Configuration, local credentials, peer/source/graph/board registry, provider authorization and state. |
| `training_data/` | Local training-data library and managed data artifacts. |
| `model_imports/` | Staging for compatible local model imports. |
| `custom_nodes/` | User-managed SDK packages; normal updates do not overwrite them. |
| `run/<run_id>/` | Run manifest/history, tokenizer/config metadata, checkpoints/exports and measured logs. |
| `.venv/` | Managed isolated runtime. |

The instance and broker tokens, peer secrets and provider authorization files
are private. Do not expose them in logs, exported graphs, offer descriptions or
shared shell history.

### Compatibility

Current worker protocol is 18. The wire version is not a model architecture
version. Earlier protocol capabilities include original-file acquisition (11),
prepared token training (12), graph-native dense execution (14), exact graph
resume (15), graph posttraining (16), FlexOlmo (17) and causal preparation
schema-2 budget semantics (18). Version-gated newer jobs require a compatible
worker; older capabilities are not blanket compatibility for all new operations.

Configuration and graph schema versions are separate. Full graph checkpoints
and Safetensors are different envelopes; legacy readers are not an invitation
to construct new trunk/expert graphs or arbitrarily import unsafe pickle
payloads. Update all participating workers and verify real capability and
hardware selection before using new graph operations.
