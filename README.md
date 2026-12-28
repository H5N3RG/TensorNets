# TensorNets

![TensorNets logo](assets/tensornets.svg)

A distributed Mixture-of-Experts training system written in Python, PyTorch, and Flask. Supports any number of configurable experts, hardware from laptops to datacenter GPUs, a browser-based control panel and CLI, and optional multi-network federation.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full architecture, schema v2, and protocol specification.

## Three-role architecture

Every machine runs the same installation. Roles are independent toggles under **Instance roles** (or in `.tensornets/config.json`):

- **Worker:** Executes compute jobs (trunk, expert, baseline) on CUDA/ROCm, Intel XPU, Apple MPS, or CPU, and reports hardware capabilities (backend, device name, VRAM/RAM, precision) to its Coordinator.
- **Coordinator:** Owns a local/private network of Workers, manages training runs (`run/<run_id>/`), corpus, checkpoints, merging, inference, and the control panel. **Fully autonomous** — solo and LAN users never need a Broker.
- **Broker:** Optional federation control plane. Autonomous Coordinators register aggregate capacity, request federated runs using declarative training specs, and match leases across networks. Bulk weights and corpora always transfer **directly** between Coordinators using lease-scoped tokens and sha256 verification — never through the Broker.

## Rootless Setup & Hardware Audit

One-liner quick install (downloads the current `main` and runs `setup.sh`):

```sh
curl -fsSL https://raw.githubusercontent.com/H5N3RG/TensorNets/main/install.sh | bash
```

Pass installer options after `bash -s --`:

```sh
curl -fsSL https://raw.githubusercontent.com/H5N3RG/TensorNets/main/install.sh | bash -s -- --backend cpu --skip-wizard
```

Prefer to inspect the script before running it?

```sh
curl -fsSLO https://raw.githubusercontent.com/H5N3RG/TensorNets/main/install.sh && less install.sh && bash install.sh
```

`install.sh` clones the repository (or downloads the GitHub source tarball when `git` is missing) into a temporary directory, runs `./setup.sh` from there, and removes the temporary directory afterwards. When it is piped into `bash`, interactive prompts are read from `/dev/tty`; without a terminal it falls back to `--yes`. Override the source with `TENSORNETS_REPO`, `TENSORNETS_BRANCH`, or `TENSORNETS_TARBALL_URL`.

From a local checkout, TensorNets installs into user space without `sudo`:

```sh
./setup.sh                        # Hardware audit -> isolated venv -> ~/.local/bin/tns -> wizard
./setup.sh --dry-run              # Audit hardware & print exact install plan without modifying disk
./setup.sh --dev --yes            # Link directly to this git checkout (developer mode)
./setup.sh --backend cpu --yes    # Force lightweight CPU PyTorch (~250 MB)
./setup.sh --uninstall            # Remove ~/.local/bin/tns and user systemd service
```

Before installing PyTorch, `setup.sh` runs the stdlib-only hardware audit (`hardware.py`) to inspect CPU/SIMD, RAM, free disk space, NVIDIA CUDA (VRAM & compute capability), AMD ROCm (`/dev/kfd`, runtime, VRAM), Intel XPU / Vulkan, and Apple Silicon MPS. Heavy CUDA/ROCm wheels are only recommended when VRAM and free disk space meet minimum thresholds; otherwise lightweight CPU PyTorch is selected automatically.

Key installer flags:
- `--prefix DIR` — app & venv location (default: `${XDG_DATA_HOME:-~/.local/share}/tensornets`)
- `--bin-dir DIR` — CLI shim directory (default: `${XDG_BIN_HOME:-~/.local/bin}`)
- `--backend auto|cuda|rocm|vulkan|cpu|xpu|mps` (alias: `--torch-backend`)
- `--python auto|3.13|3.12` — choose an isolated Python runtime; auto prefers 3.13 and falls back to 3.12.
- `--repair-venv` — build and verify a new environment without deleting the old one.
- `--rollback-venv` — restore the most recent saved environment while TensorNets is stopped.
- `--dev`, `--yes`, `--non-interactive`, `--dry-run`, `--no-systemd`, `--skip-wizard`, `--uninstall`

Legacy local-checkout flags (`--init-only`, `--no-install`, `--systemd`, `--worker`, `--preset`, `--sample-corpus`, `--detect-torch-backend`) remain supported.

## `tns` CLI & First-Run Wizard

After installation (or directly via `./tns` in the repo), manage TensorNets with the `tns` CLI:

```sh
tns init                          # Interactive First-Run Setup Wizard (--non-interactive supported)
tns doctor                        # Full hardware, venv, PyTorch, config & permissions health check
tns hardware --json               # Stdlib hardware audit & backend/preset recommendation
tns start                         # Start via user systemd or managed background daemon (--foreground)
tns status                        # Service state, PID, panel URL & live API check
tns logs -n 50                    # Recent run or service logs (--run-id <id>, --service)
tns stop && tns restart           # Stop or restart the managed instance
tns token                         # Print the instance token (--broker for the broker token, --path/--json)
tns config show                   # Inspect .tensornets/config.json
tns config get training.preset    # Read a single dotted key
tns config set training.experts 128,256,512,1024
tns config presets                # List built-in and custom presets
tns radar status                  # Instance Radar & Firewall peers
tns firewall show                 # Inspect Firewall admission policy
tns agent status                  # Inspect Training Agent providers & tools
tns train preflight               # Run training preflight check
tns update                        # Update a git checkout or a rootless copied install (--check, --source, --branch)
tns update --check                # Show installed vs. remote commit without changing files
tns uninstall [--purge]           # Remove CLI shim, systemd unit, and optionally data
```

CUDA installation selects an official PyTorch wheel channel from the NVIDIA
driver's supported CUDA version and detected compute capability, then probes
wheel availability for the actual virtualenv Python before installing.
Older GPUs stay on compatible CUDA 12 channels. The installer verifies a real
CUDA tensor operation before continuing rather than silently switching to CPU.
Fresh installations no longer inherit the OS Python minor version: the installer
checks Python 3.13 first and 3.12 second, preferring a working BitTorrent wheel.
It reuses an installed interpreter of the selected version if possible, otherwise
uses [uv](https://docs.astral.sh/uv/guides/install-python/) to obtain the runtime in
the installation's private `.runtime/` directory. This uses no sudo, does not
replace the system Python, and can seed pip even if the OS lacks its venv package.
The existing system Python 3.10+ remains only the bootstrap for hardware detection
and installer logic. `PYTHON` overrides that bootstrap; use `--python` to select
the training runtime.

Before activating a candidate, the installer probes the actual wheel tags,
resolves required dependency wheels, installs the selected Torch backend and
checks imports, dependency consistency and a real tensor operation. It never
silently replaces a GPU backend with CPU. Supply `TN_TORCH_CUDA_INDEX` to override
the CUDA channel if necessary. If no compatible runtime can be installed the
original venv stays in place. Ordinary `tns update` keeps your Python and Torch;
it does not rebuild the environment. Finish jobs before updating: updates may restart the service.

To migrate existing installations, **finish active jobs and stop TensorNets first**:
```sh
tns stop
curl -fsSL https://raw.githubusercontent.com/H5N3RG/TensorNets/main/install.sh | bash -s -- --python 3.13 --repair-venv --non-interactive
tns doctor
tns start
```
In auto backend mode the previous installed Torch backend is preserved where
detectable. Explicit `--backend cuda` or `--backend cpu` selects a backend for
the rebuilt venv. The new environment is built at its final path, then linked
as `.venv`. The previous environment is retained as `.venv-backup-*`; models,
corpora and configuration are untouched. For rollback, stop TensorNets and run
`bash ~/.local/share/tensornets/setup.sh --rollback-venv` (or specify your
custom `--prefix`; use `--dev` for a development checkout), then start again.
Backups consume disk space; only remove a backup after checking the new runtime.


On first visit to the Web UI (when `setup_completed` is false), the **First-Run Setup Wizard** opens automatically to walk through Hardware Audit, Instance Name & Role, Training Preset, Network & Firewall, and optional Agent setup. It can be skipped or re-opened anytime from the sidebar or **Instance identity & roles**.

### Checkpoint upload limit

Checkpoint uploads, including optimizer state, are limited to **8 GB** by default. Change the limit in **Network → Address & ports → Checkpoint uploads**, or run:

```sh
tns config set network.checkpoint_upload_limit_bytes 12000000000
```

The value is in bytes and must be between 1,000,000 (1 MB) and 64,000,000,000 (64 GB). Changes take effect without a restart. The same limit applies to federated .pt and .safetensors transfers. Other API requests remain limited to 50 MB.

## Control panel & inference

Open the printed panel URL and sign in with the instance token from `.tensornets/token`:

- **Overview:** Read-only run status, weight availability, loss, evaluation results, and worker status.
- **Training Configuration:** Architecture profiles and revisions, model/tokenizer structure, experts, optimizer and training parameters, validation, and explicit job controls in one workspace. Apply the configuration before starting a trunk, expert, baseline, or merge job.
- **Training data:** Select a local source, upload a corpus or activate a prepared corpus, configure a remote mix, set the shared token budget and validation split, and optionally point to a compatible tokenizer file.
- **Workers:** Enable registered workers and assign expert slots; see their device capabilities and job status.
- **Network:** Discover peers, connect to coordinators or brokers, manage firewall, federation, private swarm and transport settings.
- **Instance:** Local identity, Coordinator/Worker/Broker roles, hardware audit and compute/precision preferences.
- **Inference:** Select one trained model, filter runs, generate or compare locally, export Safetensors or obtain an API example. Federated models expose their advertised remote endpoint; they are not proxied through local inference.
- **Agent:** Configure providers, auth, behavior, tools and MCP. The independent Agent and Log console drawers remain accessible throughout the panel. Setup Wizard uses the same server-side validation and configuration operations.

The architecture and training recipe share one draft and one **Apply Configuration**
action. Data settings are saved separately as a scoped patch. Selecting a training
preset in the panel populates the draft without altering the corpus or hardware.
Run controls use the applied configuration, never an unapplied draft. Old runs stay
on disk when a data or architecture change requires a fresh run; explicit resume
uses the pinned run settings. Existing CLI and harness commands remain available.

## Standalone Broker & manual Workers

Run the Federation Broker standalone (control plane only, default port `8710`, using `.tensornets/broker_token`):

```sh
python broker.py --host <IP> --port 8710 --print-token
```

Or enable the **Broker** role on any instance in the panel or via `python cli.py config set roles.broker true`.

Connect a standalone Worker manually:

```sh
TN_TOKEN='<coordinator-token>' python node.py http://<coordinator-ip>:8700 --device auto
```

Optional flags: `--name <label>`, `--slot <index>`, `--device auto|cpu|cuda|cuda:0|xpu|mps`.

## Training data: prepare once, train from verified shards

Open **Training data → Remote datasets → Open data sources**. Inspect a public Croissant manifest or CKAN catalogue, select licensed files, weight sources, and prepare the selected mix. Choose a token budget, validation split and seed separately; after preparation finishes, activate the resulting corpus. Training reads pinned prepared tiles independently of the original providers. The optional legacy Hub adapter is available for existing Hub datasets, but is no longer the default acquisition workflow.

```bash
# Re-prepare a previously activated source mix (or optional saved Hub mix):
tns corpus prepare --target-gb 0.064 --download-gb 0.537
tns corpus status
tns corpus activate <build_id> --budget 8000000
tns preflight
tns start --type trunk --node Mintference --steps 1000 --new-run
```

- **Optional Hugging Face:** the coordinator resolves a public dataset's declared configuration/split, exact commit, Parquet paths, LFS hash and size through the Hub metadata API. Workers read bounded HTTP ranges with strict Content-Range validation, backoff, and a reusable checked range cache. The entire multi-GB Parquet file is not downloaded. No Hub dataset code is executed; gated/private sources and sources without supported declared Parquet files or licenses are rejected with an actionable diagnostic. A partial-origin read is revision-pinned, **not** a verified whole-file publisher hash. The materialized clean tiles have locally verified SHA-256 hashes and provenance.
- **Preparation:** workers claim and deduplicate text across the planned mix, publish cleaned immutable tiles through authenticated private HTTP/BitTorrent, and retain source attribution. The coordinator stores only the bounded plan, receipts and hashes during acquisition. An underfilled source is never silently replaced or redistributed into a different mix. A raw payload allowance limits each attempt (retries can consume additional transfer, and cached ranges require no network transfer).
- **Training:** the selected weights become exact per-source token quotas across both training and validation. Documents are assigned disjointly to logical shards and a deterministic stratified split; the BPE sample is drawn from training documents. Token shards are hashed, cached across run IDs and shared as four authenticated content-addressed artifacts when each file fits the 512 MiB tile limit. Larger shards or offline peers fall back to local materialization from prepared text tiles, never to Hub access. The first job checks/materializes token quotas before its first model training step; preflight verifies prepared tile availability, not the eventual model quality. Shortages fail with actual missing quotas.
- **Compatibility:** training protocol 5 / corpus protocol 2 are required for prepared mixed-dataset jobs; corpus protocol 3 is required for the new open catalogue sources. Update all nodes. Legacy explicit `distributed`, `stream` and `local` HF run configurations remain readable and executable for compatibility, but are no longer selectable in the main panel. Local uploads and explicitly imported checksum-pinned bulk manifests also remain supported.

- **Project Gutenberg starter:** nine original literary texts (English/German) with pinned checksums via the [UK Mirror Service](https://www.mirrorservice.org/). This starter is deliberately small, not a sufficient corpus for a serious language model. Start with **0.04M tokens**, four expert slots and a small architecture. Gutenberg requests for bulk content should use mirrors, not its main website ([robot access policy](https://www.gutenberg.org/policy/robot_access.html)). The source labels refer to the original public-domain works, not a blanket legal guarantee for every ebook edition or jurisdiction.
- **Import bulk manifest:** upload a JSON source object or array of bulk source objects. Each tile must have HTTPS URL, SHA-256, exact byte size, format, declared license and language. Supported formats: `text`, `jsonl`, `text.gz`, `jsonl.gz`, `gutenberg`. JSONL uses the configured `text_field` (default `text`). A source must include at least as many tiles as expert slots. One tile belongs to exactly one expert shard; trunk/baseline consume every shard. Imported manifests are validated before saving.

Example schema (placeholder SHA/size/URL; replace with actual values):

```json
{
  "provider": "bulk",
  "repo_id": "my-corpus/books",
  "revision": "2026-12-27",
  "weight": 1,
  "tiles": [
    {
      "url": "https://raw.githubusercontent.com/OWNER/REPO/COMMIT/tile-000.jsonl",
      "sha256": "<64 lowercase hex characters>",
      "size_bytes": 12345,
      "format": "jsonl",
      "license": "CC0-1.0",
      "language": "en",
      "document_id": "tile-000"
    }
  ]
}
```

Bulk downloads are size-bounded, SHA-256 verified before tokenization and stored in a content-addressed cache under `.tensornets/dataset_cache/`. HTTP 429 and temporary server errors receive bounded backoff respecting feasible Retry-After values; permanent errors and changed checksums fail closed. Only known public hosts can be accessed by default. To permit your own HTTPS mirror, set `TN_DATASET_ALLOWED_HOSTS=mirror.example.org` in the local process/service environment on the relevant nodes; remote manifests cannot grant themselves network access. No URL credentials or query tokens are accepted.

Legacy registry v2 streaming/imported bulk paths store a canonical `dataset-manifest.json` with its hash in `run.json`. Token shards are written incrementally as uint32 files, with exact-text deduplication within each shard, deterministic disjoint sample-level train/validation assignment, actual token counts and a `provenance.jsonl` ledger. Gutenberg books are split into non-overlapping paragraph blocks; this is **not** a whole-book held-out evaluation. Filtered source weights are document-sampling weights, not guaranteed final token proportions; inspect actual counts in `complete.json`. An exhausted source may produce fewer tokens than requested; insufficient train/validation data fails explicitly. In stream mode the worker retains the provenance ledger without persisting token caches.

Upgrade every coordinator/worker before starting v2 runs. Legacy local and v1 HF manifests remain supported. Native HF streaming avoids the Datasets Server rows API but may still read skipped upstream rows; this is not yet a shared cross-node P2P cache or a guarantee against rate limits. Dataset-provided rights labels require review before distributing data or model artifacts.

## OpenAI-compatible inference API (`/v1`)

Every Coordinator serves trained models over standard OpenAI-compatible endpoints (accepting `Authorization: Bearer <token>` or `X-Token: <token>` using `.tensornets/token`):

- `GET /v1/models` — lists available variants (`tensornets:<variant>` and `<run_id>:<variant>`).
- `POST /v1/completions` — standard text completions (`model`, `prompt`, `max_tokens`, `temperature`, `top_k`, `seed`, `stop`).
- `POST /v1/chat/completions` — standard chat completions (`model`, `messages`, `max_tokens`, `temperature`, `top_k`, `seed`, `stop`).

Connect **Open WebUI**, `curl`, or any OpenAI SDK by pointing the base URL to `http://<coordinator-ip>:8700/v1` and using the instance token as the API key:

```sh
curl -H "Authorization: Bearer $(cat .tensornets/token)" \
  -H "Content-Type: application/json" \
  -d '{"model":"tensornets:merged","messages":[{"role":"user","content":"Hello"}],"max_tokens":64}' \
  http://127.0.0.1:8700/v1/chat/completions
```

When connected to a **Broker**, Coordinators also advertise their available inference models in heartbeats; clients can discover online networks' direct `/v1` base URLs via `GET /api/broker/v1/inference/models` (or `GET /api/federation/inference/models`) without routing inference traffic through the Broker.

## Provider registry & MCP bridge

Register any OpenAI-compatible or custom endpoint (local Open WebUI, Ollama, another TensorNets node, or a cloud API) without storing raw API keys in `config.json` (only the environment variable name is saved):

```sh
python cli.py providers add local-tensornets --base-url http://127.0.0.1:8700/v1 --model tensornets:merged --api-key-env TN_TOKEN
python cli.py providers list
python cli.py providers remove local-tensornets
```

TensorNets also ships a self-contained, zero-dependency **MCP server** (`mcp_server.py`, JSON-RPC 2.0 over stdio) for any MCP-capable agent client:

```sh
python mcp_server.py --coordinator http://127.0.0.1:8700
```

It exposes declarative tools for status, presets, configuration, parameter/VRAM estimation, starting jobs, text generation, federation status, and federated inference discovery (`TN_COORDINATOR_URL`, `TN_TOKEN`, `TN_BROKER_URL`, `TN_BROKER_TOKEN` are read automatically).

## Built-in Training Agent Harness

TensorNets includes a built-in **Training Agent** directly in the Web UI and CLI so you can inspect nodes, logs, presets, and federation or orchestrate training runs conversationally:

- **Slide-in Chat Drawer (Topbar):** Click **⚡ Agent** right next to **▣ Log console** in the top bar to slide open the Agent Harness from the right without leaving your current tab. Features live collapsible tool-call trace cards, quick provider switching, **Ask / Auto** autonomy toggle, inline approval cards for write actions, and a Stop button.
- **Agent Configuration (Left Sidebar → `Agent`):** Manage LLM providers, test connections & model availability, customize the system prompt, max steps, temperature, max tokens, and per-tool read/write permissions, or copy the external stdio MCP config snippet.
- **Provider & Auth Flexibility:**
  - **Generic OpenAI-compatible endpoints** (OpenAI, OpenRouter, Ollama, vLLM, LM Studio, Open WebUI, other TensorNets `/v1` nodes, or any custom URL)
  - **Anthropic Messages API** (`/v1/messages`)
  - **Optional Sign in with ChatGPT (OpenAI SIWC)** via official Open-Source OAuth 2.0 PKCE (`127.0.0.1` loopback callback, dynamic registration or configurable `client_id`, Responses API `/v1/responses`) plus Anthropic via API key
  - Raw keys and OAuth tokens are **never** written to `config.json`; sign-in tokens are stored locally in `.tensornets/agent_auth.json`, `.tensornets/peers.json` (`0600`), and API keys can be referenced via environment variable names (`api_key_env`).
- **Worker Control & Preflight:** `training_preflight` (read-only) reports readiness, required/assigned/missing pipeline slots (`trunk`, `baseline`, `expert0..N-1`), enabled/disabled workers, corpus status, blockers, and warnings. `set_worker_enabled` (write, approval-gated) enables or disables a worker (`worker_id` or `local`) and optionally assigns slots via a list of slot names, an expert index, or `all`; `assign_worker_slots` updates the slot assignment. A worker holds one expert slot, and trunk/baseline jobs run on any enabled worker that has a slot.
- **Persistent Run History:** Step metrics are appended to `run/<run_id>/metrics.jsonl` and log entries to `run/<run_id>/logs.jsonl`. On startup the coordinator restores the loss chart and recent logs of the active or most recent run. `GET /api/runs` lists runs with persistence flags, `GET /api/runs/<run_id>/metrics` returns persisted curves, `GET /api/runs/<run_id>/logs` and `GET /api/logs?run_id=<run_id>` return persisted logs. Agent tools `list_runs` and `get_run_metrics` expose the same history, and `get_logs` accepts an optional `run_id`.
- **Safety Modes:** **Ask** (default) runs read-only tools immediately and pauses for explicit inline approval before any mutating tool (`apply_preset`, `update_training_config`, `start_training`, `stop_training`, `set_worker_enabled`, `assign_worker_slots`); **Auto** executes enabled tools autonomously.

```sh
python cli.py providers test local-tensornets
python cli.py agent status
python cli.py agent chat "Check worker status and recommend a preset" --provider local-ollama
```

## Direct IP Networking, Instance Radar & Firewall

Connect TensorNets instances to a **Broker** — or directly to a **Coordinator** — using only an `IP:port`, without copying cluster or broker tokens by hand:

- **Unified `Network` Tab (Web UI):** Consolidates **Radar & Firewall** (default view), **Federation / Broker**, and **Bind & Ports** in one sidebar entry with a live pending-approval badge.
- **Zero-Token Pairing (Knock & Approve):** Enter a target `IP:port` (or click a peer discovered by the optional LAN UDP beacon on port `8709`) to send a knock. Once approved, both instances automatically negotiate a unique per-peer secret (`X-Peer-Id` + `X-Peer-Secret`), stored with `0600` permissions in `.tensornets/peers.json` and never written to `config.json`.
- **Instance Firewall Policy:**
  - **Modes:** `manual` (default, 1-click Approve/Reject/Ban), `auto_lan` (auto-approve LAN/RFC1918/Tailscale `100.64.0.0/10`, manual for public IPs), `auto_all` (auto-approve up to quotas), or `closed` (reject all new peers).
  - **Quotas:** Total `max_peers` plus per-role limits (`max_workers`, `max_coordinators`, `max_brokers`).
  - **Allowlist & Denylist:** Match by exact `instance_id`, IP address, or CIDR block (e.g. `192.168.1.0/24`).
  - **Instant Revoke / Ban:** Revoking or banning a peer immediately invalidates its credentials on both Coordinator and Broker endpoints. Existing `X-Token` / `X-Broker-Token` authentication remains fully supported for backward compatibility.

```sh
python cli.py firewall show
python cli.py firewall set --mode auto_lan --max-peers 16 --max-workers 8 --lan-discovery on
python cli.py radar status
python cli.py radar connect 192.168.1.50:8700 --role broker
python cli.py radar approve <instance_id>
python cli.py radar revoke <instance_id>
```

## Security note

**Use only on a private LAN or Tailnet.** HTTP without TLS is not suitable for exposure on the public internet. For Tailscale, use `./setup.sh --host <Tailscale-IP>`. Tokens (`.tensornets/token`, `.tensornets/broker_token`, `.tensornets/agent_auth.json`), corpus files, and weights are stored locally with owner-only permissions and excluded from Git.

### Experimental private training swarm

In **Network → Private training swarm**, enable sharing on the coordinator and
each participating worker before starting a run. It is disabled by default.
Setup/update probes compatible binary wheels before installing the optional
`libtorrent` bindings. Missing wheels (e.g. on Python 3.14) do not fail setup;
training uses the normal HTTP transport. Check `tns doctor` for availability. For a manually managed virtualenv:
`python -m pip install 'libtorrent>=2.0.11,<3'`.

* Pinned Registry v2 **bulk tiles** use local SHA-256 CAS → known run peers →
  original HTTPS source. A worker that obtains a verified tile announces a
  private single-file torrent to the authenticated coordinator and keeps seeding
  it for subsequent jobs in that run. Other workers need not query the source again.
* Coordinator-owned local corpora, tokenizers, trunk and resume checkpoints use
  immutable torrent snapshots with coordinator HTTP fallback. Artifacts remain
  tied to the existing run/architecture/checkpoint validation. Completed worker
  checkpoints still upload to the coordinator over its existing HTTP API.
* The coordinator is a rendezvous, not a public tracker. Only enabled workers
  with an active job can look up/announce run artifacts. No DHT, local discovery,
  PEX, UPnP or NAT-PMP. Direct TCP peers are restricted to private IPv4 addresses,
  including Tailnet CGNAT space. A random listening port is used on the private
  interface. A host firewall may prevent connections; use trusted LAN/Tailnet
  only. BitTorrent's private flag does **not** authenticate/encrypt data peers;
  there is no public-WAN or adversarial-peer security guarantee.
* Every received artifact is checked against SHA-256 and length before use;
  invalid/timed-out transfers fall back to the existing source. Bulk metadata
  must match the pinned manifest. Raw bulk tiles are already content-addressed;
  Hugging Face native row streaming remains unchanged until it has immutable
  materialized tiles. Unknown/mixed/restricted raw tile licenses are not shared. Only recognized
  open-license labels are eligible; the operator must verify actual redistribution rights.
  The coordinator also participates when sampling a BPE tokenizer or merging experts. No private credentials are passed into torrent metadata.
* Peer state is ephemeral, per run. Worker seeds live until the process exits,
  a new run starts, or sharing is disabled between jobs. Seed snapshots occupy
  temporary disk space. The PoC does not yet include persistent resumable torrent
  queues, NAT traversal, public federation, or peer authentication beyond the
  trusted-network boundary. HTTP and origin fetches remain the fallback.

### Distributed diagnostics

The live console includes category and text filters, a per-run archive selector,
and TXT/JSONL export. Each worker sends a bounded, retry-deduplicated batch of
structured diagnostics with its existing heartbeat and job completion; local
worker stdout also records the events. Credentials and URL queries are redacted.

In particular, reaching the final training step is **not** checkpoint completion.
The worker reports optimizer/model CPU staging, serialization, HTTP upload bytes
handed to the socket, and coordinator acknowledgement. The coordinator separately
reports actual network receipt at the Waitress request parser, buffered-file
staging, checkpoint validation and atomic commit. Byte/s and ETA are measured
per transfer, not guessed from training loss. Dataset cache/origin/peer activity
and fallback reasons are distinct events. A heartbeat timeout preserves the last
known job phase; it is not proof of failure or successful upload.

```bash
tns logs --run RUN_ID --source Mintference --category checkpoint --limit 50
tns logs --category transfer --search wire_receive --json
```

Per-run JSONL is bounded by the existing log retention limit. The worker's
diagnostic buffer is bounded too; events may be lost after a sudden process
exit, so consult local stdout for the last emitted phase if necessary.

### Agent command surface

The built-in agent exposes one in-process `tns(command)` tool, with 40 canonical
commands (22 READ, 18 WRITE/EXTERNAL at registry level) plus 12 compatibility
aliases. Its compact capability index is loaded automatically. Use
`tns help <topic>` for actual argument grammar, or `tns help <command>` for a
specific operation. For example, inside the agent:

```text
tns help workers
tns worker set local --enabled --slots all
tns worker set local --disabled
tns arch inspect native-modern
tns corpus inspect
```

Old worker enable/disable/slots commands still work. The separate terminal CLI
manages the service with start/stop, while agent start/stop manage training jobs.
The external MCP server remains a separate, smaller compatibility interface.
See [harness inventory](docs/harness-audit.md) for the consolidation and remaining
protocol differences.

### Open corpus acquisition: Croissant and CKAN

Under **Training data → Remote datasets → Open data sources**, enter a public
HTTPS [Croissant manifest](https://docs.mlcommons.org/croissant/docs/croissant-spec-1.1.html)
or a [CKAN Action API](https://docs.ckan.org/en/latest/api/) catalogue URL.
Use **Browse known sources** for the bundled directory of public metadata endpoints (GovData, Canada, UK, Gutenberg and an inspection-only Common Crawl example). The directory is local, not a live availability or licence check. Use the CKAN search field, open a dataset, then select eligible files. Add
multiple datasets, set their relative weights and an optional language filter,
choose the acquisition worker and byte budgets, and **Prepare selected sources**.
A completed build must be activated explicitly before training. The Hub is
optional under the legacy registry section; an open catalogue needs no token.
The bundled Gutenberg starter Croissant manifest reuses the nine existing
public-domain-original mirror references with their checked sizes and hashes.
It is for a small smoke test, not a 100M model corpus. The declared
`application/vnd.tensornets.gutenberg-text` encoding strips book wrappers.

The portable subset supports Croissant 1.0/1.1 FileObject HTTPS text, CSV,
JSONL and Parquet resources and checksummed plain/gzip path-list FileSets using
the declarative readLines transform. For the latter, URLs must be absolute or
relative to the path index directory and match its declared includes/excludes;
the first 256 matching files are selected by default (max_files in the
descriptor is adjustable up to 8192, subject to the global plan cap). Archive
member extraction, arbitrary JSON-LD context resolution and executable
transforms are not supported. For structured resources explicitly set the text
column. CKAN package_search/package_show metadata uses the same normalized
file selection. For arbitrary JSON/CSV indices the existing Advanced mapping
remains available.

Only declared supported open licences are eligible. A catalogue-level claim is
not proof that every document is redistributable. Common Crawl's December 2026
Croissant descriptor can be inspected, but its terms are not a blanket open
licence to the crawled pages, so the raw WET collection is not selectable for
training. Use appropriately licensed and curated sources. Publisher SHA-256
is verified where available; otherwise the observed content hash and metadata
pin are recorded separately. No source token is sent to workers. Download
hosts are explicitly approved by the operator, and local/private addresses
are rejected. Files with unknown lengths remain subject to the raw byte cap.

Normal CLI and the approval-aware agent harness share the discovery API:

```bash
tns corpus inspect # local source directory; no network request
tns corpus inspect https://ckan.govdata.de/api/3/action/package_search --query Korpus
tns corpus inspect 'https://example.org/croissant.json' --text-field text
```

The agent receives eight catalogue entries per page by default. Follow the
returned `next_offset` with `--offset`, or request fewer entries with `--limit`
if the result is too large; CKAN search also supplies the next catalogue URL.
Choose the returned eligible resource IDs and pins (the inspected text field
must match). The JSON used by `tns corpus build --sources-json` can contain
several open sources and Wikimedia sources:

```json
[{"kind":"open","index_url":"https://example.org/croissant.json",
  "selection":{"text-file":"<64-character pin returned by inspect>"},
  "download_hosts":["files.example.org"],"text_field":"text","weight":1}]
```

Open builds preserve source proportions and reuse the existing distributed
CAS/peer/token-shard pipeline. After activation, `tns corpus prepare` can
re-prepare the saved selection; changed metadata requires a new inspection.
The acquisition protocol is version 3 for open catalogues; update participating
nodes before building. Legacy prepared and Hub jobs remain compatible.

### Corpus Builder: arbitrary catalogue indices and Wikimedia

Open **Data → Corpus Builder**. An acquisition job is separate from training:
choose a *clean UTF-8 byte target*, language, a source mix and a separate
training-token budget, then build, inspect actual acquisition and activate a
completed corpus. A source exhausted below the target is labelled underfilled
and requires explicit partial activation. Activation starts no training and
clears the active-run pointer to avoid accidentally training experts against an
old corpus. Prepared tiles must have a local cache or a currently registered owner worker for preflight to pass.

The default Wikimedia adapter discovers the newest **complete** monthly
[MediaWiki Content File Export](https://wikitech.wikimedia.org/wiki/MediaWiki_Content_File_Exports)
from `mediawiki_content_current`, resolves its official SHA256SUMS, pins XML/BZ2 artifacts with their sizes and publisher hashes. Workers download them with range-resume support, parse latest main-namespace pages, skip redirects and strip wikitext markup. It retains page/revision
information and source attribution. Wikimedia text is not public domain;
respect the project and document licence (normally CC BY-SA 4.0).
Raw inputs may be several GB larger than the clean text target; inspect disk
space and use a smaller source first if needed.

A **generic catalogue descriptor** accepts JSON arrays (JSON Pointer),
CSV columns or a direct file, with HTTPS origin and explicitly permitted
download hosts. JSON pagination follows `next_path` links or, with
`cursor_param`, embeds the returned cursor in the catalogue's query.
For catalogues that directly embed records rather than file URLs, map a `text` field instead of `url`; the observed index-page SHA-256 is kept as provenance.
Recognized raw formats are TXT, JSONL, gzip/bzip2 variants, Parquet, Gutenberg
text and Wiki XML/BZ2. A source can specify an environment variable
(`auth_env`) for a bearer credential; downloads require explicit
`download_auth: true` and a locally configured `TNS_CORPUS_*` environment variable on each downloading worker. The credential is only sent to the catalogue host.
No credentials are included in run manifests. Unknown/restricted licences are
skipped; a declared open licence must accurately describe the actual content.

```json
[
  {
    "kind": "json",
    "index_url": "https://example.org/catalog.json",
    "items_path": "/items",
    "next_path": "/next",
    "fields": {
      "url": "/download/url",
      "sha256": "/download/sha256",
      "size_bytes": "/download/bytes",
      "language": "language",
      "license": "license"
    },
    "defaults": {"format": "jsonl.gz", "text_field": "text"},
    "download_hosts": ["cdn.example.org"],
    "weight": 1
  },
  {"kind": "wikimedia", "wiki": "dewiki", "date": "latest", "language": "de", "weight": 2}
]
```

Source weights are approximate clean-byte quotas, not training token weights.
The coordinator only enumerates and pins the origin manifest and assigns
non-overlapping source-file groups to enabled, updated workers. It does not
download raw files or build the complete prepared corpus itself. Inline JSON/CSV
catalogues are the exception: the index already contains the records, so the
bounded plan includes their text. Each worker downloads its assigned source
files, verifies publisher hashes when available (unpinned input is explicitly
recorded as an observed TLS snapshot), cleans the text, and keeps raw partial
downloads and immutable prepared JSONL tiles in its own local cache.

The coordinator's SQLite ledger accepts batches of normalized SHA-256 document
hashes and byte counts, eliminating exact duplicate content across workers
without receiving their text. Leases expire if a worker disappears; cancelled
or failed jobs can resume from the pinned plan. Completed tasks are retained,
unfinished tasks retry (preferably on the original worker), and unused byte
quotas can be reassigned to sources with remaining content. A single indivisible
compressed source file is assigned to one worker; multi-file exports are
parallelized across available workers. If sources exhaust below the target, the
result remains explicitly underfilled. The coordinator and workers are trusted
peers, not Byzantine-proof validators; payload integrity is verified against
the published tile hash at every acquisition.

Prepared tiles remain on their producing workers. Consumers resolve the
manifest's SHA-256 to a live private IPv4 owner, directly fetch from its
authenticated per-tile HTTP listener, or use its private BitTorrent seed when
swarm is enabled on both nodes. Verified copies are announced to the existing
training swarm and registered as replica owners. The private peer listener is
bound to the worker's route toward the coordinator, using a dynamically chosen
TCP port (set `TNS_PREPARED_PORT` in the worker environment for a fixed port); ensure that trusted LAN/Tailnet peers can reach it. No public listener
or public tracker is required. Keep at least one tile owner online; after a
restart, the worker's persistent published cache is re-advertised. Legacy
coordinator-built corpora still work. The coordinator may fetch individual
tiles on demand for tokenizer sampling, evaluation/merge, or HTTP fallback;
no full corpus is staged there at build time. Local worker mode naturally
stores its assigned data on the same machine as the coordinator.

Both the normal CLI and the approval-aware **agent harness** expose:
```bash
tns corpus prepare --target-gb 0.064 --download-gb 0.537
tns corpus build --target-gb 4 --language de --wiki dewiki
tns corpus status
tns corpus status --id corpus-0123456789abcdef
tns corpus activate corpus-0123456789abcdef --budget 80000000
tns corpus cancel corpus-0123456789abcdef
tns corpus resume corpus-0123456789abcdef
```
For custom indices, pass the descriptor array with `--sources-json` or paste it
into the panel. Keep all participating nodes on the same updated version.


### Event-driven agent job continuation

The Agent Harness has a per-chat **Wake on job completion** checkbox (enabled
by default). When the chat starts training, a full pipeline, merge or a
distributed corpus build/resume, the coordinator returns an execution receipt
with a unique event ID and subscribes the originating session. The model
yields after the current tool-call block and sleeps during those jobs. A
full pipeline wakes only on its final outcome, not intermediate expert steps.
The explicit `tns wait` tool in chat returns immediately and watches existing
session subscriptions (or jobs in the current run if this is the first wait).
Direct non-chat uses of the existing wait handler remain blocking.

Only matching executions wake their session, after verified checkpoint commit
and worker completion, failure, cancellation, merge completion or corpus
terminal outcome (including underfilled). Updated workers identify their exact
execution in uploads/completion reports; legacy worker name-only reports
retain compatibility and cannot provide the same stale-retry protection.
Progress, a heartbeat interruption, and viewing the browser do not wake
the model. The SQLite job-receipt journal and session files persist across
restarts. In-flight memory-only jobs at restart are reported as interrupted
rather than successful; a resumed chat should inspect artifacts before
restarting work. Explicitly stopped chats stay suspended until a new message.
Switching off wake clears subscriptions and does not cancel training.
Existing Ask/Auto approval policy still applies; a terminal receipt grants
no authority for further writes. Automatic continuation is bounded to 16
event turns per user message. A manual message resets the bound and suspension.

### Architecture Studio (within Training Configuration)

**Training Configuration** includes Architecture Studio, backed by the
`/api/arch` coordinator contract shared by the GUI, CLI and agent harness. It
provides built-in profiles, a JSON/field editor, immutable saved revisions
(`name@revision`), shape validation, analytic parameter counts, approximate
resource requirements and a dependency/partition visualization. Validation and
planning never allocate model tensors. Saving a design is not activating or
training it; **Apply Configuration** atomically validates and applies the
architecture and training recipe through `POST /api/training`, without
overwriting corpus or hardware settings. The standalone `tns arch use` remains
compatible and applies the architecture through the same transaction.

Executable profiles:
- **Native Classic** and **Native Modern** preserve the original layer
  implementations, checkpoint layouts and legacy architecture hashes.
- **Native Custom** creates a genuinely modular Transformer with independently
  configurable LayerNorm/RMSNorm, GELU/ReLU/SiLU/SwiGLU, learned/rotary/no
  positions, fused QKV or separately projected grouped-query attention,
  explicit FFN hidden size, normalization epsilon, attention/FFN bias,
  RoPE theta and linear scaling, embedding initialization standard deviation,
  individual expert norm/activation/bias/zero initialization, and router bias.
  Per-layer overrides may vary norm, activation, attention, FFN width,
  epsilon and biases; the positional encoding and hidden size remain shared.
  Custom workers require protocol 4 (update every node).
- **HF configuration templates/imports** (Llama, Mistral, Qwen2/Qwen3,
  GPT-2 and Mixtral) and native dense/layer-MoE/hybrid topology templates
  are explicitly **preview-only**. The resolver validates declared dimensions,
  but will not activate them or execute remote code. A future backend must
  register a factory and a tested partition strategy before it can train.
  No pretrained HF weights or Python plugins are downloaded.

The native Partition Planner produces a frozen-trunk dependency graph:
trunk → independent experts → coordinator merge/router, with a separate
comparison baseline. The current coordinator executes that registered native
strategy only. Training, inference, evaluation and merged-model reconstruction
use the Model Factory and the same resolved architecture. The planned artifacts
describe module-scoped weights and resume-only optimizer state, but the
existing checkpoint and private swarm transport has **not** yet been migrated
to separate, content-addressed weight/optimizer shards.

CLI / agent examples (the shell also supports `--file path.json`; chat
uses inline JSON only):

```bash
tns arch list
tns arch inspect native-modern
tns arch export native-custom > architecture.json
tns arch create experiment --file architecture.json
tns arch inspect experiment # validation, resolved spec, resource estimate, partition plan
tns arch edit experiment --file architecture.json
tns arch inspect experiment@1
tns arch use experiment
```

All responses are JSON; `arch export` on the shell emits a reimportable spec.
Mutation commands are WRITE actions in Ask mode. Use `arch create` for JSON
TNS or supported Hugging Face configuration data (not Python code). Legacy
`arch validate/resolve/estimate/plan/export` and `arch import` remain compatible aliases;
`arch export` on the terminal preserves the bare JSON format.
The active model is also editable through existing training controls; old
architecture hashes remain byte-for-byte compatible. Each new run pins
`architecture-manifest.json` (schema, component registry, resolved components,
parameter and partition plan, SHA-256). Workers validate the manifest and
assigned stage before allocating tensors, and new checkpoints and Safetensors
carry the manifest identity. Existing runs without a manifest are reconstructed
from the saved legacy architecture, then pinned on the next training dispatch.
The architecture registry stores immutable revisions separately from run
manifests. Subsequent edits do not mutate a previous run. A missing or
inconsistent pinned manifest fails closed. Architecture estimates are exact
for implemented parameter shapes but memory figures exclude variable
activations, allocator overhead and optimizer implementation differences.
