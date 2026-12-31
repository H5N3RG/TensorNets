# TensorNets Architecture

Status: design draft for review. Describes the target architecture on top of commit `b5d9f42`.
Nothing in this document is implemented yet unless it is marked as *current behaviour*.

TensorNets is a small distributed training system written in Python, PyTorch and Flask.
This document defines its three roles, one configuration model, self-describing artifacts,
hardware abstraction, the minimal v1 protocols, and a phased roadmap.

## 1. System overview and three-role topology

### 1.1 Roles

| Role | Responsibility | Talks to |
| --- | --- | --- |
| **Worker** | Executes compute jobs (trunk, expert, baseline training) on whatever hardware it has: laptop CPU or Apple MPS, desktop GPU, datacenter H200. Reports its capabilities (backend, device name, VRAM/RAM, precision). | Its own Coordinator only (pulls jobs). |
| **Coordinator** | Owns one local/private network of workers. Manages training runs, corpus, checkpoints, merging and inference, and serves the control panel. **Fully autonomous**: solo and LAN users never need a Broker. | Its Workers; optionally one Broker. |
| **Broker** | Optional federation control plane. Networks (Coordinators) register, advertise aggregate capacity and capabilities, and request training runs that can use capacity from other networks. | Coordinators only. Never Workers, never bulk data. |

A *network* is one Coordinator plus the Workers registered with it.

### 1.2 Topology

```mermaid
flowchart TB
    subgraph FED["Federation (optional)"]
        B["Broker<br/>control plane only"]
    end
    subgraph NA["Network A"]
        CA["Coordinator A"]
        WA1["Worker<br/>laptop CPU"]
        WA2["Worker<br/>desktop GPU"]
        CA -- "jobs / capabilities" --> WA1
        CA --> WA2
    end
    subgraph NB["Network B"]
        CB["Coordinator B"]
        WB1["Worker<br/>H200"]
        CB --> WB1
    end
    CA -. "register, heartbeat, run requests, leases, status" .-> B
    CB -. "register, heartbeat, run requests, leases, status" .-> B
    CA == "artifacts: corpus, trunk, weights (direct, never via Broker)" ==> CB
```

The same topology as plain text, for renderers without Mermaid:

```
                    +---------------------------------------+
                    | Broker (optional, control plane only) |
                    +---------------------------------------+
                         :                           :
                         : control plane             :
                         :                           :
  +-----------------------------+     +-----------------------------+
  | Coordinator A (Network A)   |     | Coordinator B (Network B)   |
  +-----------------------------+     +-----------------------------+
       |                 |                 |                  |
    Worker            Worker            Worker             Worker
  laptop CPU        desktop GPU       desktop GPU           H200

  Coordinator A <========================================> Coordinator B
         data plane: corpus, trunk, weights, directly or via
         a shared artifact URL, never through the Broker
```

Dotted lines in the diagram are control plane. Double lines are data plane.

### 1.3 Control plane vs. data plane

- **Control plane:** registration, authentication, capability inventory, quotas, job matching,
  leases and status. Small JSON messages.
- **Data plane:** corpus bytes, trunk weights, expert weights, merged models. Moved directly
  between a Worker and its Coordinator, or between participating Coordinators (or through a
  shared artifact store referenced by URL). **The Broker never proxies, stores or relays bulk data.**

Inside one network this separation already exists in spirit: Workers poll the Coordinator for
small job descriptions and then fetch corpus/trunk and upload weights over separate endpoints.

### 1.4 One instance, any combination of roles

Every machine runs the same installation. Roles are independent switches in `roles`.

| Deployment | coordinator | worker | broker | Notes |
| --- | --- | --- | --- | --- |
| Beginner all-in-one (current default) | on | on (local) | off | One command, local worker as supervised child process. |
| Dedicated Coordinator | on | off | off | `--no-local-worker` today. |
| Dedicated Worker | off | on (remote) | off | Joins a Coordinator on the LAN/Tailnet. |
| Coordinator in a federation | on | on/off | off | `broker.enabled = true`; registers with a Broker. |
| Standalone Broker | off | off | on | Only federation endpoints and a Broker panel. |
| Panel only (current) | off | off | off | UI stays available, no jobs accepted. |

The local panel is served by every instance regardless of roles, as today.

### 1.5 Design principles

1. Beginners get working defaults with one command; nothing about federation is required.
2. One configuration file is the single source of truth for GUI, CLI and API.
3. No architecture constant lives in code. Workers receive the full job specification.
4. Artifacts describe themselves; mismatches fail loudly.
5. Keep it lean: HTTP + JSON, polling, files on disk. No message queues, no orchestrators.

## 2. Unified configuration model

### 2.1 Location and versioning

Settings stay in `.tensornets/config.json` (owner-only directory, atomic writes, as today).
The new format adds `"schema_version": 2`. Secrets (instance token, Broker credentials) stay in
separate `0600` files, never in `config.json`.

### 2.2 Backward-compatible migration

`config.load()` detects the old flat format (no `schema_version`) and maps it in memory.
The file is rewritten in the new format on the next save; the old file is kept once as
`config.json.v1.bak`. Existing API clients that POST the flat network fields to `/api/config`
remain accepted.

| Current key | New location | Notes |
| --- | --- | --- |
| `bind_host`, `port`, `advertise_host` | `network.bind_host`, `network.port`, `network.advertise_host` | Same validation as `validate_network()`. |
| `wan_ip` | `network.wan_ip` | Informational, as today. |
| `masterservers` | `broker.urls` | The "future master servers" list becomes the Broker list. |
| `masterserver_index` | `broker.active_index` | Selected Broker. |
| `roles.coordinator`, `roles.worker` | `roles.coordinator`, `roles.worker` | Unchanged meaning. |
| *(new)* | `roles.broker` | Default `false`. |
| `roles.target` (`local`/`remote`) | `roles.worker_target` | Where this instance's worker works. |
| `roles.device` (`auto`/`cpu`) | `hardware.device` | Extended with `cuda`, `mps`, `xpu`. |
| `workers` | `workers` | Per-worker `slot` becomes an expert index `0 .. N-1`. |
| `remote_address` | `remote_address` | Unchanged. |
| *(absent today)* | `training` | Filled from the `default` preset, which reproduces current constants exactly. |

### 2.3 Full schema

```json
{
  "schema_version": 2,
  "roles": {
    "coordinator": true,
    "worker": true,
    "broker": false,
    "worker_target": "local"
  },
  "network": {
    "bind_host": "192.168.1.20",
    "port": 8700,
    "advertise_host": "192.168.1.20",
    "wan_ip": ""
  },
  "remote_address": "",
  "broker": {
    "enabled": false,
    "urls": [],
    "active_index": null,
    "network_name": "",
    "share_capacity": true,
    "listen_port": 8710
  },
  "hardware": {
    "device": "auto",
    "precision": "auto",
    "merge_device": "auto"
  },
  "training": {
    "preset": "default",
    "model": {
      "d_model": 256,
      "n_layers": 4,
      "n_heads": 4,
      "ctx_len": 256,
      "ffn_mult": 4,
      "vocab_size": 256
    },
    "experts": [
      {"name": "small",  "width": 128},
      {"name": "medium", "width": 384},
      {"name": "large",  "width": 896}
    ],
    "hyperparameters": {
      "steps": {"trunk": 2000, "expert": 600, "baseline": null, "router": 200},
      "lr":    {"trunk": 0.0003, "expert": 0.001, "baseline": 0.0003, "router": 0.003},
      "batch_size": {"trunk": 16, "expert": 16, "baseline": 16, "router": 8},
      "grad_clip": 1.0,
      "weight_decay": 0.01,
      "train_val_split": 0.95,
      "eval_rounds": 20,
      "eval_batch_size": 8,
      "seed": 0
    },
    "corpus": {
      "source": "upload",
      "path": "corpus.txt",
      "min_bytes": 20001,
      "max_bytes": 50000000
    }
  },
  "workers": {}
}
```

### 2.4 `training` semantics

**Model.** `d_model`, `n_layers`, `n_heads`, `ctx_len`, `ffn_mult` (trunk feed-forward width =
`ffn_mult * d_model`, currently fixed at 4) and `vocab_size`. Validation: all positive integers,
`d_model % n_heads == 0`. `vocab_size` must be `256` in v1 because tokenisation is byte-level;
the field exists so a tokenizer can be added later without a schema change.

**Experts.** `experts` is an ordered list of any length `N >= 1`. The list index is the expert
slot. Each entry has a display `name` and a hidden `width`. This replaces `WIDTHS = [128, 384, 896]`
and every `range(3)`, `slot in (0, 1, 2)` and `Small/Medium/Large` assumption in `core.py`,
`node.py`, `server.py`, `inference.py` and `ui.html`. The corpus is split into `N` contiguous
shards, each with `train_val_split` training data.

**Hyperparameters.** `steps` and `lr` are per job type because the current code already uses
different values per type. `steps.baseline = null` means the current rule
`trunk + N * expert`. `weight_decay` defaults to `0.01`, which is the PyTorch AdamW default the
current code uses implicitly. `seed` seeds model initialisation, batch sampling and the router;
today training uses an unseeded RNG, so runs are not reproducible.

**Corpus.** `source` is `upload` (current behaviour), `path` (a local UTF-8 file) or `bundled`
(the starter corpus shipped with the repository, so a first run needs no upload). `min_bytes`
and `max_bytes` replace the hardcoded 20 KB / 50 MB limits. The corpus must also be large enough
for `N` shards of at least `ctx_len + 2` bytes each; this is checked with a clear error.

### 2.5 Presets

A preset is a named partial `training` (plus optional `hardware`) document. Resolution order:

```
built-in defaults  <  preset  <  config file values  <  CLI flags  <  per-request API/UI override
```

| Preset | Intent | Sketch (final numbers tuned in Phase 2) |
| --- | --- | --- |
| `default` | Native Dense starting point. | d 256, 4 layers, ctx 256, no experts, 2000 steps. |
| `laptop-cpu` | Quick first run on a CPU or small laptop. | Smaller d/layers/ctx, no experts, few hundred steps, bundled corpus. |
| `desktop-gpu` | Single consumer GPU. | `default` size or moderately larger, more steps, bf16/fp16 if supported. |
| `datacenter-h200` | Large GPU. | Larger d/layers/ctx, dense, long runs, bf16. |

Choosing a preset in the GUI or with `--preset` copies its values into the editable fields;
any field the user changes afterwards is stored as an override. Users may add their own presets
in `.tensornets/presets/*.json`.

### 2.6 GUI and CLI parity

There is one resolver, `config.resolve()`, used by every entry point:

```
config file  ->  CLI flags  ->  HTTP API  ->  Web UI
```

- `GET /api/schema` returns the field list with type, range, default, preset values and a short
  help text. The UI builds its forms from it, so a new field appears in the UI without hand-written HTML.
- `GET /api/training` returns the resolved config, the server-computed
  architecture hash and manifest, and whether the current training recipe differs
  from an existing run's pinned recipe.
- `POST/PUT /api/training` accepts existing partial/full training patches for
  CLI, Harness, MCP and Data; the unified editor submits one transaction:
  `{"architecture": <ArchitectureSpec>, "training": {"hyperparameters": {...},
  "model": {"grad_checkpointing": true}, "preset": "custom"}}`.
  This validates backend compatibility and the architecture manifest before
  writing either part. The preset field is a label, not a destructive legacy
  preset application. A compatible tokenizer file and the data-owned split
  remain unchanged; architecture changes that invalidate the tokenizer type or
  vocabulary clear its old file. The editor never writes hardware or data.
- `/api/arch use`, explicit `/api/presets/apply` and wizard preset application
  reuse the same validation/persistence transaction. Configuration mutations
  are rejected while jobs, the pipeline, merge or inference are active. An
  architecture or effective dataset change detaches (but never deletes) the
  previous run; recipe changes apply to the next run and detach empty runs.
  An already trained run retains its pinned recipe on resume.
- CLI mirrors the same keys: `tensornets config show`, `tensornets config set training.model.n_layers 6`,
  `tensornets config preset laptop-cpu`, plus flags such as `--preset`, `--steps`, `--seed`,
  `--device`. A CLI module (`cli.py`) is new; `server.py` and `node.py` keep their current flags.
- Validation lives in one place (`config.py`) and is shared by CLI, API and UI.

## 3. Self-describing checkpoints and artifacts

### 3.1 Problem today

`trunk.pt`, `expert{i}.pt` and `baseline.pt` are raw state dicts with no metadata. They only load
if the code constants match, and a mismatch surfaces as an opaque `load_state_dict` error.
All runs share one flat `run/` directory, so changing the architecture silently collides with
old weights. `merged.safetensors` already stores `architecture` and `expert_slots` metadata and
rejects mismatches; that idea is generalised.

### 3.2 Run directories

```
run/
  <run_id>/
    run.json              # resolved training config, arch_hash, corpus sha256, created time
    trunk.pt
    expert0.pt ... expert{N-1}.pt
    baseline.pt
    merged.safetensors
```

`run_id` is `<UTC timestamp>-<arch_hash prefix>`, e.g. `20261225T160000Z-3f9a1c2b`.
Existing flat files in `run/` are treated as a legacy run named `legacy` and read with the
`default` architecture; they are not moved automatically.

### 3.3 Checkpoint envelope

New `.pt` files are a dict:

```json
{
  "format": "tensornets-checkpoint-v2",
  "kind": "expert",
  "slot": 1,
  "run_id": "20261225T160000Z-3f9a1c2b",
  "arch_hash": "3f9a1c2b...",
  "training": { "model": {"d_model": 256, "n_layers": 4, "n_heads": 4, "ctx_len": 256, "ffn_mult": 4, "vocab_size": 256},
                "experts": [{"name": "small", "width": 128}, {"name": "medium", "width": 384}, {"name": "large", "width": 896}] },
  "state_dict": { "<parameter name>": "<tensor>" }
}
```

`arch_hash` is the SHA-256 of the canonical JSON (sorted keys) of `model` plus `experts`.
Loading uses `weights_only=True` as today. A file without `format` is a legacy state dict.

### 3.4 Safetensors metadata

`merged.safetensors` keeps string metadata and adds `run_id`, `arch_hash`, `training` (JSON)
and `corpus_sha256`. The format string becomes `tensornets-v2`; `tensornets-nursery-v1` files
remain loadable with the `default` architecture.

### 3.5 Mismatch rules

- Loading an artifact whose `arch_hash` differs from the active run fails with a message naming
  both configurations, e.g. `expert1.pt was trained with d_model=256, n_layers=4, 3 experts; active run uses d_model=512, n_layers=8, 5 experts`.
- A Worker refuses a job whose `arch_hash` does not match the trunk it downloaded.
- Uploads are checked against the run they belong to before being written.

## 4. Hardware and backend abstraction

### 4.1 Detection

`core.device(want)` today returns `cuda` or `cpu`. The replacement probes in this order when
`hardware.device = "auto"`:

1. `cuda` — also covers ROCm builds, where `torch.version.hip` is set; reported as backend `rocm`.
2. `xpu` — Intel GPUs via `torch.xpu`.
3. `mps` — Apple Silicon via `torch.backends.mps`.
4. `cpu`.

Each candidate is verified with a tiny tensor operation, as the CUDA probe does today.
An explicit choice that is unavailable fails with a clear message instead of silently falling back.

### 4.2 Capability report per Worker

```json
{
  "backend": "cuda",
  "device_name": "NVIDIA H200",
  "device_count": 1,
  "vram_gb": 141.0,
  "ram_gb": 256.0,
  "precision": ["fp32", "bf16", "fp16"],
  "torch_version": "2.x",
  "protocol": 3
}
```

VRAM comes from `torch.cuda.get_device_properties`; on MPS/CPU, `vram_gb` is `null` and system
RAM (from `psutil` if present, otherwise `os.sysconf`/platform APIs) is reported. The Coordinator
shows capabilities in the worker list and can use them to suggest placements.

### 4.3 Precision

`hardware.precision`: `auto` (fp32 unless the backend supports bf16 well), `fp32`, `bf16`, `fp16`.
Mixed precision uses `torch.autocast` with a `GradScaler` for fp16. Default stays fp32-equivalent
behaviour until tested per backend.

### 4.4 Merge, evaluation and inference

Merge and evaluation run on CPU today. `hardware.merge_device = "auto"` lets them use the best
available accelerator on the Coordinator.

### 4.5 GPU-aware `setup.sh`

`setup.sh` detects the platform and installs a matching PyTorch wheel: NVIDIA CUDA when
`nvidia-smi` works, ROCm when `rocminfo`/`/opt/rocm` exists, the default wheel on Apple Silicon
(includes MPS) and on Intel when XPU is requested, otherwise CPU. `--torch cpu|cuda|rocm|default`
overrides detection. An existing environment with PyTorch is left untouched, as today.

## 5. Protocol and API contracts (minimal v1)

All messages are JSON over HTTP with the existing `X-Token` header unless noted. Workers and
Coordinators keep the current pull model: the side behind a possible NAT initiates connections.

### 5.1 Coordinator ↔ Worker

Protocol version `3`. Version `2` Workers remain accepted only for runs using the `default`
architecture, because they rely on compiled-in constants.

**Registration / heartbeat** — `POST /api/join`, `POST /api/poll`, `POST /api/heartbeat`
carry the capability report from 4.2:

```json
{"name": "mint", "protocol": 3, "slot": null, "capabilities": {"backend": "rocm", "device_name": "AMD ...", "vram_gb": 24.0, "ram_gb": 64.0, "precision": ["fp32", "bf16", "fp16"]}}
```

**Job delivery** — `POST /api/poll` response. The job contains everything needed to build and
train the model; the Worker does not read architecture constants from its own `core.py`:

```json
{
  "assignment": {"slot": 1, "enabled": true},
  "job": {
    "job_id": "j-000123",
    "run_id": "20261225T160000Z-3f9a1c2b",
    "type": "expert",
    "slot": 1,
    "arch_hash": "3f9a1c2b...",
    "training": { "model": {"...": "..."}, "experts": ["..."], "hyperparameters": {"...": "..."}, "corpus": {"...": "..."} },
    "shard": {"index": 1, "count": 3},
    "artifacts": {
      "corpus": "/api/runs/<run_id>/corpus",
      "trunk": "/api/runs/<run_id>/trunk",
      "upload": "/api/runs/<run_id>/upload?name=expert1"
    }
  }
}
```

`shard` tells the Worker which corpus shard to use, replacing the implicit `split()[slot]`.
Progress, `/api/job-done` and uploads keep their current shape, with `run_id`/`job_id` added.
Legacy paths (`/api/corpus`, `/api/trunk`, `/api/upload`) keep working for the `legacy` run.
Checkpoint uploads are streamed to disk and limited by network.checkpoint_upload_limit_bytes (default 8,000,000,000; range 1,000,000–64,000,000,000).

### 5.2 Broker ↔ Coordinator

The Coordinator always initiates. It registers, then polls the Broker; the Broker never needs to
reach into a private network. A standalone Broker listens on its own port (`broker.listen_port`,
default 8710) and authenticates Coordinators with per-network credentials issued at registration
(bootstrap via an invite token created by the Broker operator).

| Endpoint (Broker) | Purpose |
| --- | --- |
| `POST /broker/v1/register` | Coordinator registers a network with an invite token; receives `network_id` and network credential. Body: name, advertised URL (optional), protocol version. |
| `POST /broker/v1/heartbeat` | Aggregate capacity: worker count, backends, total VRAM, free/busy workers, supported protocol. Also returns pending leases/requests for this network. |
| `POST /broker/v1/runs` | Submit a federated run request: requested `training` spec, corpus descriptor (sha256, size, retrieval URL or "provided by requester"), resource needs, time limit. |
| `GET /broker/v1/runs/<id>` | Status of a request: queued, matched, running, done, failed, with assigned networks. |
| `POST /broker/v1/leases/<id>` | A matched Coordinator accepts or declines a lease. |
| `POST /broker/v1/runs/<id>/status` | Participants report progress/completion (control data only). |
| `POST /broker/v1/artifacts` | Register an artifact descriptor: URL, sha256, size, expiry, access token. No bytes. |

**Flow**

1. Coordinator registers its network and heartbeats aggregate capacity.
2. A Coordinator submits a run request with the training spec.
3. The Broker checks quotas and capabilities and creates leases for matching networks.
4. Matched Coordinators learn about the lease on their next heartbeat/poll and accept or decline.
5. Participants exchange artifacts **directly**: the holder serves them from its own artifact
   endpoint using the lease-scoped access token, or both sides use a shared artifact URL.
   Only descriptors (URL, hash, size) pass through the Broker.
6. Participants report status; the requesting Coordinator collects results and merges locally.

**Trust.** Federation implies running code-defined training on other people's machines, not
executing foreign code: jobs carry a declarative training spec, never Python. Artifact downloads
are verified by sha256. Public-internet federation needs TLS and stronger authentication; v1
targets private networks and Tailnets, consistent with the current security note in the README.

## 6. Phased implementation roadmap

### Phase 1 — Unified config, dynamic experts, self-describing checkpoints

- `config.py`: `schema_version: 2`, nested sections, migration from flat keys, `training`
  defaults, preset resolution, shared validation, `arch_hash`.
- `core.py`: model classes take a config object instead of module constants; `split(data, n)`;
  seeded RNGs; configurable clip, weight decay, batch size, eval rounds.
- `node.py`: build models from the job's training spec (fallback to `default` for protocol 2 jobs);
  remove `--slot` choices `0..2`.
- `server.py`: slot validation against `N`, dynamic upload names, merge/baseline over `N` experts,
  run directories, checkpoint envelopes, `/api/training`.
- `inference.py`: load architecture from metadata/run config; dynamic variant list.
- `tests/`: migration test, N-expert round trip, mismatch rejection, legacy artifact loading.

### Phase 2 — GUI/CLI parity, presets, starter corpus

- `ui.html`: training form generated from `/api/schema`, preset picker, dynamic expert diagram and
  slot dropdown, steps/seed fields, Broker list relabelled from "Master servers".
- New `cli.py`: `config show/set/preset`.
- `server.py`: `/api/schema`, `/api/presets`, bundled corpus selection.
- New `samples/` starter corpus (public-domain text, above the minimum size).
- `setup_config.py`, `setup.sh`: `--preset` option.

### Phase 3 — Hardware and backend abstraction

- `core.py`: backend detection for CUDA/ROCm, XPU, MPS, CPU; capability collection; AMP.
- `node.py`: send capabilities; `--device` accepts all backends.
- `server.py`: store/display capabilities; accelerator merge/eval via `hardware.merge_device`.
- `setup.sh`: GPU-aware PyTorch installation.
- `ui.html`: show backend, device name, VRAM/RAM per worker.

### Phase 4 — Broker role and federation

- New `broker.py`: Broker endpoints from 5.2, network registry, quotas, matching, leases.
- `server.py`: `roles.broker`, Broker client (register, heartbeat, poll leases), artifact
  endpoints with lease tokens, supervisor start of the Broker when enabled.
- `config.py`: `broker` section validation.
- `ui.html`: federation page (Broker connection, networks, run requests).
- `pairing.py`: unchanged for Worker pairing; Broker registration is separate.

### Deferred milestone — Optional Hivemind training engine

**Status: planned, deliberately deferred.** Prioritize the native TensorNets
engine until it has credible, reproducible training successes: completed
checkpoint/merge runs, held-out evaluation on nontrivial corpora, and verified
multi-worker execution. Do not replace the native engine to reach this milestone.

After that gate, evaluate [Hivemind](https://github.com/learning-at-home/hivemind)
as a separately selectable training engine, with the following goals:

- Preserve the native independent-expert/shard-and-merge engine as a first-class
  option. Treat Hivemind's collaborative optimization model as a different
  training topology, not a drop-in replacement for heterogeneous expert merges.
- Define a backend-neutral contract for job lifecycle, model/tokenizer identity,
  dataset manifests, metrics, checkpoints, cancellation and capability reporting.
  Keep data acquisition, private swarm transport, GUI, CLI and agent harness
  independent of the selected training engine.
- Prototype a small Hivemind run on consenting private-network workers; check
  supported Python/PyTorch versions, dependency isolation, peer discovery and
  checkpoint compatibility before offering it in the panel.
- Compare native and Hivemind runs on matched architecture, tokenizer, corpus,
  compute/token budget and held-out evaluation. Record communication overhead,
  recovery behavior and resource use; do not claim interchangeability without
  evidence.
- Keep contribution provenance, semantic quality checks and rollback explicit
  TensorNets responsibilities. Evaluate how continuous synchronization changes
  what can be attributed or rolled back.

No Hivemind dependency or runtime change is planned before the native-engine gate.

## 7. Confirmed design decisions

1. **Default preset (updated):** Fresh installations and all built-in training presets use dense models. The old three-expert constants remain strictly as a decoding/validation baseline for historical configurations and checkpoints, not as selectable presets. `laptop-cpu` is the lightweight dense option.
2. **Run storage:** Store runs under `run/<run_id>/` to avoid collisions, and treat any existing
   flat `run/*.pt` files as a `legacy` run.

### Remote dataset registry v2

The existing HF configuration and job route are retained as a compatibility
envelope. A source may be a legacy Hugging Face source, a registry Hugging Face
source (provider/filters), or a bulk source composed of immutable descriptors
(HTTPS URL, size, SHA-256, format, license, language, document ID). Registry
sources select manifest schema v2 and provider `registry`; update workers before
dispatching this new format. The same source validator is imported by the
stdlib-only config and full data-provider module.

The coordinator snapshots resolved HF revisions plus the tokenizer identity
into the run manifest. Bulk source tiles are assigned by index modulo shard
count; native HF registry rows are assigned by fixed 100-row logical tiles.
Trunk and baseline workers materialize all shards. Expert workers materialize
only their assigned shard. Train/validation selection is deterministic by text
hash and seed; exact duplicate sample text is deduplicated within each worker
shard and assigned the same split across workers. The token cache contains
uint32 arrays, provenance JSONL and an atomic completion record, and combined
memmap shards are sampled without concatenating the entire corpus into RAM.
Source rights are metadata, not independent legal attestations.
