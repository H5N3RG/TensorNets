# TensorNets

![TensorNets logo](assets/tensornets.svg)

A distributed Mixture-of-Experts training system written in Python, PyTorch, and Flask. Supports any number of configurable experts, hardware from laptops to datacenter GPUs, a browser-based control panel and CLI, and optional multi-network federation.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full architecture, schema v2, and protocol specification.

## Three-role architecture

Every machine runs the same installation. Roles are independent toggles under **Network → This instance** (or in `.tensornets/config.json`):

- **Worker:** Executes compute jobs (trunk, expert, baseline) on CUDA/ROCm, Intel XPU, Apple MPS, experimental Vulkan, or CPU, and reports hardware capabilities (backend, device name, VRAM/RAM, precision) to its Coordinator.
- **Coordinator:** Owns a local/private network of Workers, manages training runs (`run/<run_id>/`), corpus, checkpoints, merging, inference, and the control panel. **Fully autonomous** — solo and LAN users never need a Broker.
- **Broker:** Optional federation control plane and opt-in metadata-only job board. Coordinators advertise saved workflows and Workers voluntarily apply; older aggregate-capacity lease matching remains a compatibility path. Bulk weights and corpora always transfer **directly** between Coordinators using lease-scoped tokens and sha256 verification — never through the Broker.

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

Before installing PyTorch, `setup.sh` runs the stdlib-only hardware audit (`hardware.py`) to inspect CPU/SIMD, RAM, free disk space, NVIDIA CUDA (VRAM & compute capability), AMD ROCm (`/dev/kfd`, runtime, VRAM), Intel XPU / Vulkan, and Apple Silicon MPS. Heavy CUDA/ROCm wheels are only recommended when VRAM and free disk space meet minimum thresholds; otherwise a physical Vulkan 1.3 GPU can qualify for experimental training, with lightweight CPU PyTorch as the fallback.

Key installer flags:
- `--prefix DIR` — app & venv location (default: `${XDG_DATA_HOME:-~/.local/share}/tensornets`)
- `--bin-dir DIR` — CLI shim directory (default: `${XDG_BIN_HOME:-~/.local/bin}`)
- `--backend auto|cuda|rocm|vulkan|cpu|xpu|mps` (alias: `--torch-backend`)
- `--python auto|3.13|3.12` — choose an isolated Python runtime; auto prefers 3.13 and falls back to 3.12.
- `--repair-venv` — build and verify a new environment without deleting the old one.
- `--rollback-venv` — restore the most recent saved environment while TensorNets is stopped.
- `--dev`, `--yes`, `--non-interactive`, `--dry-run`, `--no-systemd`, `--skip-wizard`, `--uninstall`

Legacy local-checkout flags (`--init-only`, `--no-install`, `--systemd`, `--worker`, `--preset`, `--sample-corpus`, `--detect-torch-backend`) remain supported.

### Experimental Vulkan training (Linux x86_64)

TensorNets uses [torchvulkan](https://github.com/zainsharief/torchvulkan), a separate
PyTorch training extension, **not** PyTorch's built-in mobile inference backend.
The installer uses CPU PyTorch 2.16.x and torchvulkan 0.3.3, verifies matching
binary wheels, discovers Vulkan 1.3 hardware through the system driver (no
`vulkaninfo` required), and excludes software devices such as lavapipe.
CUDA, ROCm, XPU and MPS take priority when recommended. The experimental
candidate is activated only after a strict FP32 TensorNets Transformer training
step (forward, backward, AdamW, portable checkpoint roundtrip) succeeds.
Missing operators fail the test instead of silently falling back to CPU.
A failed automatic Vulkan installation retains the previous environment or
installs the CPU runtime on a fresh machine. An explicitly requested Vulkan
installation fails without replacing the existing venv.

Every real `tns update` (even when already up to date) repeats the hardware audit.
Explicit installer backend choices are retained; legacy installations without
a saved choice use auto. Runtime migrations are deferred while TensorNets is
running. Finish jobs before updating:

```sh
tns stop
tns update
tns doctor
tns config set hardware.device auto
tns start
```

To explicitly try Vulkan, run the rootless installer with
`--backend vulkan --repair-venv` while stopped; use `--backend auto` to return
to automatic hardware selection. The Roles panel and CLI accept `vulkan` and
the indexed form `vulkan:N`. Existing explicitly configured device preferences
are not overridden by an update. Vulkan training currently uses FP32;
actual speed, memory limits and model-size support depend on the driver and GPU.
The hardware audit separates driver detection and the recommended install backend
from the configured runtime selection. Roles, Workers, `tns status` and `tns doctor` show the
resolved compute device and usable backends; a CPU PyTorch wheel does not imply
CPU execution when torchvulkan is selected. An explicit unavailable device is
reported as unavailable, not as an active CPU worker. An explicit CPU preference
remains CPU even when Vulkan is usable; choose `auto` or `vulkan` to change it.
`tns update --check` remains read-only; `--no-deps` audits but skips runtime
migration. No global drivers or system Python packages are installed.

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
tns config set n_heads=4 d_model=256 # One atomic patch (also --json / --preset)
tns config presets                # List built-in and custom presets
tns radar status                  # Instance Radar & Firewall peers
tns firewall show                 # Inspect Firewall admission policy
tns agent status                  # Inspect Training Agent providers & tools
tns train preflight               # The same backend check as harness tns preflight
tns train start dense --steps 100 # Auto-select an online compatible idle worker
tns train pipeline --steps 100    # Execute the active architecture plan
tns train stop                    # Cancel queued work and stop pipeline dispatch (not the service)
tns update                        # Update a git checkout or a rootless copied install (--check, --source, --branch)
tns update --check                # Show installed vs. remote commit without changing files
tns uninstall [--purge]           # Remove CLI shim, systemd unit, and optionally data
```

The shell CLI and the built-in agent retain their distinct lifecycle semantics:
shell `tns start/stop` runs/stops the service, while shell `tns train start/stop`
and harness `tns start/stop` control training jobs. Job stop cancels queued jobs
and ends future pipeline dispatch; **already dispatched jobs and an ongoing
merge are not interrupted**. Their receipts remain truthful.

Live training/hardware config edits from the CLI, MCP and harness use the same
validated atomic `POST /api/config/patch` transaction. No partial config is
persisted if any value is invalid. The CLI uses the same candidate validator
when the service is stopped, and will not silently edit disk on API/auth errors.
Role and network keys use their existing live management routes. GUI training
configuration continues through the common validated training commit.
The scheduler—not the caller's first enabled entry—chooses a compatible online
idle worker when no target is supplied. Legacy baseline jobs are only valid for
architectures whose partition plan includes them.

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


On first visit to the Web UI (when `setup_completed` is false), the **First-Run Setup Wizard** opens automatically to walk through Hardware Audit, Instance Name & Role, Training Preset, Network & Firewall, and optional Agent setup. It can be skipped or re-opened anytime from the sidebar or **Network → Hardware audit & recommendations**.

### Checkpoint upload limit

Checkpoint uploads, including optimizer state, are limited to **8 GB** by default. Change the limit in **Network → Advanced network settings → Address, ports & transport → Checkpoint uploads**, or run:

```sh
tns config set network.checkpoint_upload_limit_bytes 12000000000
```

The value is in bytes and must be between 1,000,000 (1 MB) and 64,000,000,000 (64 GB). Changes take effect without a restart. The same limit applies to federated .pt and .safetensors transfers. Other API requests remain limited to 50 MB.

## Control panel & inference

Open the printed panel URL and sign in with the instance token from `.tensornets/token`:

- **Graph:** The default Coordinator workspace. Compose, preflight and execute typed training, data preparation, evaluation, model export and inference workflows. The contextual Node library and Workflows drawers open next to the sidebar.
- **Network:** One workspace for independent roles, hardware, connections, registered workers, peer approvals, LAN radar and Broker networks. Worker-only and broker-only instances open Network automatically. Classic expert-slot assignments remain available under an explicit compatibility control.
- **Training data:** One dataset workspace with Library, Sources, Preparation and Acquisition jobs. Browse and upload exact DatasetRefs, manage source endpoints and acquisition budgets, explicitly prepare independent reusable recipes, and send a dataset or prepared recipe directly to the Graph draft.
- **Model Gallery:** One model workspace with Library, Inference and API views. Browse all saved runs by asset format, task and origin; inspect exact model references and training history, manage adapters and imports, test supported local models and control authenticated API serving.
- **Settings:** One workspace matching Training Data, with Providers (endpoint list and editor), Agent harness (behavior and enabled tools), MCP integration, and Workspace tools. The latter retain **Jobs & saved runs** (durable job receipts, measured progress, history and run deletion). Classic pretraining/posttraining editors remain in a collapsed compatibility section during migration. The independent Agent and Log console drawers remain accessible throughout the panel. Use the double chevrons beside the logo to collapse or expand the sidebar. Setup Wizard uses the same server-side validation and configuration operations.

Graph is always available; no activation switch is required. Existing workflows, datasets, model weights, checkpoints and run history are preserved. Classic direct training interfaces remain available for functionality not yet fully replaced by graph workflows. This is a staged migration, not a second training backend.

The architecture and training recipe share one draft and one **Apply Configuration**
action. Data settings are saved separately as a scoped patch. Selecting a training
preset in the panel populates the draft without altering the corpus or hardware.
Run controls use the applied configuration, never an unapplied draft. Old runs stay
on disk when a data or architecture change requires a fresh run; explicit resume
uses the pinned run settings. Existing CLI and harness commands remain available.

## Optional Broker job board

Standalone and direct-LAN training remain independent of Broker participation.
The Network workspace offers four views: Broker setup, Job offers, Members &
reliability, and Local roles & connections. The latter preserves direct Worker
control, Radar, firewall, addresses, and legacy federation settings. The Board
starts disabled. Configure a Broker service first, then join explicitly in
**Network → Broker setup**, selecting only locally enabled Worker and/or
Coordinator roles. The saved per-member credential is private to the instance;
joining alone changes neither roles, Worker permissions, firewall policy nor
network bind/public exposure. Public addresses require HTTPS; HTTP is limited
to loopback, trusted private IPs or Tailnet addresses.

A Coordinator publishes an exact saved native causal-training Graph revision,
a deliberately public title, number of volunteers, and an offer lifetime
(1–168 hours). The local preview analytically computes architecture, parameter
count, context, largest batch/stage step count and total 16-bit weight size as
a lower bound. It works before Workers are available but does not replace full
Graph preflight or estimate a guaranteed VRAM fit. Posttraining offers are not
yet supported. Only metadata reaches the Broker; no graph definitions, sources,
prompts, model files, data files or training commands. Other joined Workers can
apply; the Coordinator explicitly accepts or declines. Approved applicants see
the Coordinator's advertised contact URL and can prepare a direct connection.
Neither acceptance nor publication supplies a credential to execute a training
job: use the existing separately approved direct connection, Worker enable
setting, Graph placement, and execution preflight. There are no unsolicited
Worker advertisements.

The command registry exposes the same contracts to CLI and Harness:

```bash
tns board status
# Join in the UI for token entry, or use credentials already configured for the Broker.
tns board join http://192.168.1.50:8700 --roles coordinator
tns graph list
tns board preview <workflow_id> --revision <sha256>
tns board publish <workflow_id> --revision <sha256> --title "Volunteer training" --slots 2 --hours 24
tns board apply <offer_id>
tns board decide <application_id> --accept  # or --decline
tns board withdraw <offer_id>
tns board cancel <application_id>
tns board leave
```

Member hardware is self-reported, permitted roles are declared membership
permissions, and accepted assignments are **not verified computation**. This
version has no signed reliability certificate: it must not count an accepted
offer as completed or correctly trained work. Measured lifecycle availability
and checked/accepted results will require independently bound real execution
receipts, broker-issued signed, key-bound and expiring attestations with
observation windows. The board and its assignments are ephemeral on the Broker,
expire if a member is offline beyond its timeout, and require rejoining and
republishing after Broker restart. The local join opt-in alone persists; leaving
also disables local membership if the Broker is unreachable.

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

Optional flags: `--name <label>`, `--slot <index>`, `--device auto|cpu|cuda|cuda:0|xpu|mps|vulkan|vulkan:0`.

## Training data: prepare once, train from verified shards

**Training data → Sources** is the source registry and acquisition workspace. Choose a
Common Pile subset or paste any compatible public HTTPS file-list or single-file URL,
optionally filter paths, set original-file and network download budgets or enable
**Entire file list**, and select automatic or explicit worker placement. **Acquisition jobs**
shows the actual stored/downloaded bytes and file counts, with resume/cancel controls.
Completed/underfilled acquisition manifests appear in Library; their verified original
files remain on their owning workers.

The local library is stored in the install's private `training_data/` directory
(default copied install: `~/.local/share/tensornets/training_data/`). Upload
UTF-8 text files (up to 50 MB per device upload), or place larger `.txt` files
and native token-shard directories there directly. Nested folders and bounded
text previews are supported; symlinks are not browsed. Existing managed `run/uploads/` files remain accessible without moving or overwriting
them. An external classic-only `current` reference is excluded from the Graph library. Updates preserve `training_data/`. Select an unused dataset and delete it from
the library (confirmation required). Bundled samples and externally configured
paths are read-only; active datasets and datasets referenced by saved runs
cannot be deleted. Local text/upload files and manifest-owned token shards are
removed; unrelated files in shard folders are retained. For a prepared dataset,
removal deletes its completed acquisition manifest and plan, not shared
content-addressed tiles or raw caches on workers. Previously
prepared tiles and manifests remain in the existing distributed cache/store;
their library entry does not imply a full local copy.

In **Training Configuration → Dataset selection**, select a
dataset, set validation split, seed, optional tokenizer file and prepared-data
token budget, then save. Uploading or acquiring alone does not activate anything
or change a running experiment. Managed files are bound in place, rather than
overwriting another dataset. An underfilled prepared manifest requires explicit
consent to use it. The file-list manifest format and training configuration schema remain unchanged; causal preparation with the new budget policy requires worker protocol 18. The admin-only
`GET /api/data/library` lists dataset references; `GET ...?ref=...` returns a
bounded preview, `POST /api/data/library` binds a local reference using the
existing training settings transaction. `POST /api/corpus-upload?store_only=yes`
stores without activation; the legacy upload endpoint retains its activation
behavior. `DELETE /api/data/library?ref=...` removes an unused dataset; the
agent's `tns files delete <ref>` uses the same protection. The agent's existing `tns files list` and `tns corpus use` commands
also expose and select local library references; prepared datasets still use
`tns corpus activate`.

The default reference list is [Common Pile (ModelScope mirror)](samples/common-pile.urls.txt):
98 checksum-pinned gzip JSONL files from OER Commons, Pressbooks, USGPO,
arXiv abstracts, Project Gutenberg, Library of Congress and Wikimedia
(53.2 GB of compressed source files in total). The list is ordered from small
to large, so a smoke run can acquire the first 17 MB OER Commons file.
The reference list automatically permits its two public download hosts.
Additional independently selectable reference lists (compressed source/archive bytes at the pinned revisions):

| Index | Content | Files / size |
|---|---|---:|
| [Stack v2 Edu](samples/common-pile-code.urls.txt) | Quality-filtered openly licensed source code | 95 / 83.04 GB |
| [Stack v2 full](samples/common-pile-code-full.urls.txt) | Raw, openly licensed source code; alternative to Edu | 764 / 1.27 TB |
| [Developer context](samples/common-pile-dev.urls.txt) | GitHub discussions, Python PEPs, HTML-derived text and mixed-domain StackExchange Q&A | 69 / 52.12 GB |

All three contain direct public ModelScope URLs, pinned revision IDs, provider
SHA-256 and exact archived byte sizes. The reference hosts are automatically
permitted; each file still undergoes digest and length validation on download.
The raw and Edu code corpora overlap; choose one rather than mixing them.
Developer context is not pure source code. Review per-record licensing and
provenance; open-license filters do not guarantee perfect license metadata.

All **new** acquisitions store the publisher files **byte-for-byte**, in
their original compression format. Workers download, verify SHA-256/size
and register the verified file directly in the content-addressed cache.
There is no cleaner, JSONL repacking, recompression or text processing at
acquisition time. Decoding, record validation and tokenization happen in a separate, explicitly started data-preparation job, not in model training. The acquisition target now measures stored source bytes
(`stored_bytes`), not unpacked text; whole files may exceed the target but
never the separate maximum download budget. Document counts are not known
until decoding. New acquisition plans use `original-v1` (protocol 11); explicit causal preparation requires protocol 18; verified token descriptors retain the existing protocol 12 training transport. Existing prepared datasets and pinned runs remain
readable; interrupted older repacking plans cannot be resumed as such.
Start a new acquisition on the same worker to reuse verified
publisher-pinned raw downloads from the old job. Index revisions after this
update do not require a software update.

### Explicit acquisition worker pools

In Training Data → Sources, choose automatic scheduling, one enabled worker,
or an explicit pool of registered workers. The same selection is available to
the CLI and agent:

```sh
tns corpus build --source reference --workers 'HAL (local)' Mintference
```

The acquisition pins the chosen worker names with the manifest and budgets.
Every file group is leased only to eligible members of that pool; resume
retains the selection. Explicit pools can distribute smaller acquisitions
across selected workers when enough independent files and download budget
are available. A single publisher file is not split. Automatic mode continues
to select enabled workers. The same private peer cache and verified original
file transport are reused.

### Independent curation and preprocessing

Training Data keeps acquisition and preparation as separate operations. In
**Preparation**, use an independent library recipe, or explicitly select a
classic configuration whose dataset, tokenizer, split, seed and budget were saved:

```sh
tns corpus prepare --worker Mintference
# Or restrict the independent preparation to an explicit pool:
tns corpus prepare --workers 'HAL (local)' Mintference
tns corpus preparation
# Optional, not a default:
tns corpus prepare --worker Mintference --deduplicate
tns corpus prepstop
```

Use **Dataset library recipe** to select an exact DatasetRef without touching the
classic pretraining or posttraining configuration. For pretraining, select the
requested byte/BPE tokenizer, vocabulary, context, token budget, validation
fraction and split seed. The budget mode is **Up to budget** by default: a
valid shorter dataset is accepted and actual token counts and underfill are
reported. **Require exact budget** is opt-in. Both modes cap each planned
train/validation partition; they never pad/repeat documents, and every shard
needs enough tokens for its context. For FlexOlmo pretraining, set Specialist count to
the number of independent specialists in the graph model (0 = dense; N = one
reference partition plus N specialist partitions). This pins one shared
tokenizer and the matching partition count independently of model dimensions.
SFT/continued pretraining instead uses an exact saved
base model's original tokenizer and a sequence length. Optional curation remains
explicit and no model training is started. Saved recipe metadata appears next to
its preparation status. **Add recipe to Graph** inserts a single Prepared
Dataset Library node for the completed pretraining product; it pins the exact
preparation ID and result SHA-256. Its token shards and original tokenizer are
the only inputs to the trainer/model. There is no separate tokenizer
configuration to drift out of sync. Choose the same context and specialist
count in the model. The library's **Add to Graph** action for original datasets
inserts an Original Dataset Library source; connect it to Prepare Dataset.

The CLI and agent use the same recipe envelope, e.g.:

```bash
tns corpus prepare --recipe '{"ref":"file:my-data.txt","objective":"pretraining","tokenizer_type":"bpe","vocab_size":8192,"context_length":128,"token_budget":2000000,"token_budget_mode":"up_to","validation_fraction":0.05,"seed":0}'
tns corpus preparation --ref file:my-data.txt
# List exact verified Prepared Dataset Library IDs and result hashes:
tns corpus preparation --library
tns corpus preparation --recipe '{"ref":"file:my-data.txt","objective":"pretraining","tokenizer_type":"bpe","vocab_size":8192,"context_length":128,"token_budget":2000000,"token_budget_mode":"up_to","validation_fraction":0.05,"seed":0}'
```

`tns corpus prepstop --recipe '<same JSON>'` cancels that specific recipe.
If the preparation was explicitly deduplicated, include `--deduplicate` for its state
and cancellation as well. Without `--recipe`, the classic commands remain available.

Preparation runs on an enabled data worker, independently of model training. An explicit
worker pool limits eligible workers but does not split BPE training or create
separate tokenizers: the first eligible member of the selected pool performs
the one preparation job.
A matching finished product is reused across runs; source content, tokenizer,
context, partition count, token budget and mode, split, seed and the explicit
deduplication choice identify the causal recipe. Actual counts are stored with
verified token descriptors. Original structured corpora use a bounded tokenizer
sample followed by one streaming tokenization pass across all partitions; data
that falls short of a strict target retains its verified partial byte cache.
The tokenizer and content-addressed train/validation token shards are pinned
to the run. Workers fetch verified token files directly from their private
owner peer (optional BitTorrent, HTTP fallback), rather than decoding the
source or training a tokenizer when the model job starts. The coordinator
retains a small recipe/result and tokenizer; preparation is currently one
worker per recipe, not split across multiple workers. It may read full
original files from acquisition peers if they are not local to that worker.
Evaluation and merge also consume pinned token artifacts.

Curation is never implicit. Exact record deduplication is an explicit
opt-in on acquired corpora; known Common Pile filtered provider revisions
skip redundant deduplication. This recognizes provider claims, not a
guarantee of corpus quality. Custom sources are treated as unknown. Sources
are unchanged and originals remain available. Native already-tokenized
shards and byte-identity local input do not require re-tokenization.
Historical runs can still be read; new acquired and raw BPE inputs require
preparation. Workers must update before dispatching protocol-18 causal preparation jobs.

This is an interchangeable reference list, not a Common Pile-specific core.
The same importer accepts a
UTF-8 list with one absolute HTTPS URL per line, optionally followed by
publisher SHA-256 and exact file size in bytes. Blank lines and comments are
ignored. Supported formats: TXT, JSONL (text or raw_content), gzip (including Dolma `.json.gz`), bzip2
(JSONL) and Zstandard (JSONL). The list hostname is automatically permitted. If the list points to another
public hostname, approve it in the Additional public download hosts field or
with `--download-hosts` (comma-separated).
Private addresses, credential-bearing URLs and unapproved redirects are refused.

#### Dataset discovery and shared source library

The Training Data acquisition card, terminal CLI and Agent Harness share one
persistent source registry (`.tensornets/sources.json`). The reference entries
are seeded only until the first edit; add, edit, check or remove them without
touching previously acquired files or pinned jobs. Saved sources contain an
HTTPS file-list endpoint or one explicit supported data-file URL (`--direct`),
optional host allowlist and path filter. Replace/remove an existing source
with its revision from `tns sources list`; this prevents stale edits.
A check parses the list and reads at most one byte from the first file; it is
not proof that all files are downloadable or appropriately licensed.

```bash
tns web search "open licensed coding corpus JSONL download"
tns web read https://example.org/dataset-documentation
# Optional cloud read/search; no account or API key is used.
tns web search "public domain text corpus download" --provider firecrawl
tns sources list
tns sources set my-data https://example.org/urls.txt --name "My dataset" --download-hosts cdn.example.org
tns sources check my-data
tns corpus build --source my-data --target-gb 0.01 --download-gb 0.1
# One direct file, with precisely the same original-file acquisition engine.
tns sources set single https://example.org/corpus.jsonl.gz --direct
tns sources delete single --revision <revision-from-list>
```

DDGS is installed as a regular Python dependency; no service, Rust toolchain,
API key or separate MCP server. Local documentation reads use bounded HTTPS
requests to public addresses with certificate validation; they do not execute
JavaScript. Optional Firecrawl Keyless performs external requests and can refuse
VPN/proxy IPs or exhaust daily quotas. DDGS may also be rate-limited. No
automatic paid fallback, no research calls during training or acquisition.
External calls and source mutations require approval in Ask mode. Search
results are untrusted leads; operators/agents must verify licensing and data
provenance. A registered direct file has no publisher checksum unless the
source is represented by a checksum-bearing list; the downloader records its
observed SHA-256. Full-file acquisition still obeys download budget.


```bash
tns corpus inspect
# First live smoke: one 17 MB original file (whole-file target).
tns corpus build --target-gb 0.008 --download-gb 0.03
tns corpus status
tns corpus activate <build_id> --budget 1000000
# Acquire every file, with no aggregate byte limit:
tns corpus build --unlimited
# Quality-filtered code: a bounded first acquisition, larger download budget
tns corpus build --manifest-url https://raw.githubusercontent.com/H5N3RG/TensorNets/main/samples/common-pile-code.urls.txt --target-gb 0.25 --download-gb 1
# Or choose another public list:
tns corpus build --manifest-url https://example.org/urls.txt --contains /text/ --unlimited
```

10 billion tokens is a scale/acceptance target, **not an implementation
limit**. Aggregate acquisition and training budgets are independent. Unlimited
acquisition reads through the pinned list until exhaustion; actual disk,
network, metadata memory and source availability determine feasible scale.
A byte budget does not guarantee a BPE token count. The uint32 token cache
needs roughly 4 bytes/token plus provenance and source/tile storage. Use a
short trunk run before large training runs.

- The coordinator pins a non-overlapping file plan; workers stream raw
  downloads to disk, verify available publisher checksums, and register immutable
  original files without rewriting or repacking. When no publisher checksum exists, the recorded
  SHA-256 is an observed content identity, not proof of authenticity.
- Completed file receipts and raw partial downloads persist on each worker;
  resumable HTTP uses Range with a validator or publisher checksum.
  Transient 429/5xx/network failures respect Retry-After with bounded retries.
  Resume retains the pinned plan. Known oversized files are skipped before GET,
  and size/remaining-budget diagnostics are emitted. An exhausted byte budget
  is not completion.
- Training uses pinned file hashes, train-only BPE sampling and disk-backed
  token shards, not live upstream calls. Keep an owner online; the existing
  trusted private HTTP/BitTorrent transport distributes exact original files.
  Files beyond the private torrent size limit use streamed HTTP instead.
  If fewer original files than training shards are selected, records are
  deterministically assigned to shards during decoding. No acquisition-time
  splitting is required.
- Source/record provenance and available licence metadata are retained.
  Common Pile targets openly licensed/public-domain text, but individual
  metadata can be wrong. Review source-specific terms before redistribution
  or training; retain attribution where required. Private cluster access is
  not a licence. The reference corpus is predominantly English; custom lists
  can select other languages without a code change.
- Update the coordinator and all participating workers while idle (protocol
  11 for original-file corpora, 6 for legacy prepared tiles). The previous corpus subsystem was removed,
  not emulated. Existing user files and checkpoints are retained; old remote
  runs require their original version to resume. The first load backs up an
  old configuration before replacing its remote source selection. Prepare a
  new corpus explicitly. Local uploads remain available.

Dataset removal distinguishes live blockers from historical dependencies.
The library displays both. A preparing, queued or running job and the
currently selected dataset cannot be bypassed; saved checkpoint references
are warnings only. Choose **Force delete** or pass `--force` to acknowledge
that a historical run may require data restoration before resuming or
evaluating. Model weights remain intact. Empty/metrics-only runs do not
require force. Removing a prepared dataset removes its library manifest,
not shared content-addressed worker caches.

```bash
tns files list
tns files delete file:example.txt --force
tns run list
tns run delete 20261230T123456Z-abcdef12 --confirm
```

Settings → Workspace tools → Jobs & saved runs → **Saved runs** lists individually removable runs even when their
finished job history or last checkpoint has already been removed.
Deleting a run requires explicit confirmation, a current artifact revision
and no active consumers or federated leases. It removes only that local run
directory (weights, metadata, tokenizer, metrics and logs) and hides its
finished jobs from Overview, retaining durable agent wake receipts. Other
runs and datasets remain intact. Flat legacy runs must be managed via
individual models; the run root is never recursively deleted.

## Model Gallery

The Model Gallery is the output-asset counterpart to Training Data. It separates
**storage format**, **task/family**, **architecture**, and **origin** rather than
assuming that a file extension determines what a model does.

The Library groups supported output assets into:

- **Safetensors** — exported `merged.safetensors` weights for local inference.
- **Checkpoints** — local `.pt` training variants (trunk, expert and baseline).
  A checkpoint is not automatically a portable model; arbitrary `.ckpt` files
  are not imported.
- **LoRA adapters** — saved `adapter.zip` artifacts containing adapter weights.
  These may be downloaded, composed with their exact base, or removed independently,
  but are not directly selectable for inference.
- **Remote / unspecified** — models announced by another Coordinator. Their underlying
  storage format, architecture and task are not guessed; remote APIs require remote credentials.

The current locally supported model family is causal text language modeling; a
different architecture, quantization or task (multimodal, diffusion, etc.) is not
made runnable by adding a catalog label. The classification is kept independent
so new backends can introduce additional tasks and artifact formats without
replacing the Gallery. The internal `GET /api/inference/models` expands existing
run-qualified model entries with optional `asset` metadata. The authenticated
`GET /api/inference/catalog` combines exact local assets, adapters and existing
Federation discovery for the Gallery, ordinary CLI and Harness. Public
`GET /v1/models` and Broker advertisements retain their existing contract.

Library filters select exact run-qualified model IDs. Inference uses the same
selection and existing authenticated playground. API exposes the instance URL,
model ID, authenticated text endpoints and the server's existing enable/disable
switch. Run `tns model list` in the terminal or Harness (legacy Harness alias
`tns models`), with `tns model imports` and `tns model adapters` for direct asset
operations. The Gallery does not create a second catalog or inference engine.

## OpenAI-compatible inference API (`/v1`)

Every Coordinator can serve trained models over standard OpenAI-compatible endpoints (accepting `Authorization: Bearer <token>` or `X-Token: <token>` using `.tensornets/token`):

- `GET /v1/models` — lists available variants (`tensornets:<variant>` and `<run_id>:<variant>`).
- `POST /v1/completions` — standard text completions (`model`, `prompt`, `max_tokens`, `temperature`, `top_k`, `seed`, `stop`).
- `POST /v1/chat/completions` — standard chat completions (`model`, `messages`, `max_tokens`, `temperature`, `top_k`, `seed`, `stop`).

Model Gallery → Inference exposes temperature, output length (1–2048),
top-k, top-p (nucleus), min-p, repetition penalty, frequency/presence penalties,
seed, stop sequences (up to eight), and optional system context in chat.
Both public generation endpoints and the internal playground use the same
sampler. Defaults preserve the previous behavior: top-p=1, min-p=0,
repetition penalty=1, frequency/presence penalties=0. Repetition penalty
uses the current context; frequency and presence penalties apply to generated
tokens. Temperature 0 is greedy after penalties.
The same optional sampling flags are available via `tns help inference` and MCP generation.

The persisted `inference_api_enabled` switch (on by default for compatibility)
gates new authenticated requests to all three external `/v1` routes; disabled
routes return 503. It also suppresses inference advertisements in subsequent
Broker heartbeats. In-flight generation is allowed to finish; this does not
disable the Coordinator or authenticated internal panel/Harness inference.
The external API switch is not a firewall; the panel and admin API retain
their existing token protection. Technical details and history use the
selected run's saved metadata and recorded metrics, not the current training
draft. Remote models show their direct base URL, never receive the local token. Local model variants can be permanently deleted from Model Gallery → Library after confirmation.
The authenticated DELETE operation targets an exact run-qualified checkpoint
and verifies the selected file revision; queued/running jobs, evaluation/inference
and known federated leases block deletion. A trunk with dependent expert checkpoint
files is protected until those experts are deleted. Merged Safetensors and baseline
snapshots are independent. Deletion removes only the selected weight file from
the coordinator, not run metadata, metrics, datasets, other variants or worker
and temporary swarm caches. Remote models cannot be deleted through this panel.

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

- **Slide-in Chat Drawer (Sidebar):** Click **⚡ Agent** next to **▣ Log console** in the sidebar to slide open the Agent Harness from the right without leaving your current tab. Features live collapsible tool-call trace cards, quick provider switching, **Ask / Auto** autonomy toggle, inline approval cards for write actions, and a Stop button.
- **Agent Configuration (Left Sidebar → `Agent`):** Manage LLM providers, test connections & model availability, customize the system prompt, max steps, temperature, max tokens, and per-tool read/write permissions, or copy the external stdio MCP config snippet.
- **Provider & Auth Flexibility:**
  - **Generic OpenAI-compatible endpoints** (OpenAI, OpenRouter, Ollama, vLLM, LM Studio, Open WebUI, other TensorNets `/v1` nodes, or any custom URL)
  - **Anthropic Messages API** (`/v1/messages`)
  - **Optional Sign in with ChatGPT (OpenAI SIWC)** via official Open-Source OAuth 2.0 PKCE (`127.0.0.1` loopback callback, dynamic registration or configurable `client_id`, Responses API `/v1/responses`) plus Anthropic via API key
  - Raw keys and OAuth tokens are **never** written to `config.json`; sign-in tokens are stored locally in `.tensornets/agent_auth.json`, `.tensornets/peers.json` (`0600`), and API keys can be referenced via environment variable names (`api_key_env`).
- **Worker Control & Preflight:** `training_preflight` (read-only) reports readiness, required/assigned/missing pipeline slots (`trunk`, `baseline`, `expert0..N-1`), enabled/disabled workers, corpus status, blockers, and warnings. `set_worker_enabled` (write, approval-gated) enables or disables a worker (`worker_id` or `local`) and optionally assigns slots via a list of slot names, an expert index, or `all`; `assign_worker_slots` updates the slot assignment. Dense jobs use any enabled compatible worker without an expert slot. For expert strategies, a worker holds one specialist slot.
- **Persistent Run History:** Step metrics are appended to `run/<run_id>/metrics.jsonl` and log entries to `run/<run_id>/logs.jsonl`. On startup the coordinator restores the loss chart and recent logs of the active or most recent run. `GET /api/runs` lists runs with persistence flags, `GET /api/runs/<run_id>/metrics` returns persisted curves, `GET /api/runs/<run_id>/logs` and `GET /api/logs?run_id=<run_id>` return persisted logs. Agent tools `list_runs` and `get_run_metrics` expose the same history, and `get_logs` accepts an optional `run_id`.
- **Safety Modes:** **Ask** (default) runs read-only tools immediately and pauses for explicit inline approval before any mutating tool (`apply_preset`, `update_training_config`, `start_training`, `stop_training`, `set_worker_enabled`, `assign_worker_slots`); **Auto** executes enabled tools autonomously.

```sh
python cli.py providers test local-tensornets
python cli.py agent status
python cli.py agent chat "Check worker status and recommend a preset" --provider local-ollama
```

## Direct IP Networking, Instance Radar & Firewall

Connect TensorNets instances to a **Broker** — or directly to a **Coordinator** — using only an `IP:port`, without copying cluster or broker tokens by hand:

- **Unified `Network` Tab (Web UI):** Consolidates local role assignment, Worker administration, Radar, Federation/Broker, and advanced firewall/address/transport settings into one sidebar entry with a live pending-approval badge. The connection form supports automatic detection or explicit Coordinator/Broker selection. Firewall, address/ports, tokens, private swarm and hardware audit remain accessible from This instance; peer-level access controls remain distinct from Worker compute enablement.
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

In **Network → Advanced network settings → Address, ports & transport → Private training swarm**, enable sharing on the coordinator and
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

### Posttraining and local model imports

**Pretraining Configuration** and **Posttraining Configuration** are independent
recipes. Both use the same Training Data library, private worker scheduling,
checkpoint transport, logs, Overview job board and Model Manager. Preparing or
training a posttraining run does not activate or overwrite the pretraining
configuration or parent model.

Posttraining currently uses one enabled protocol-13 worker (CPU/CUDA or another
standard supported PyTorch device, not Vulkan). Full updates work on supported
dense reference/native models; LoRA uses upstream PEFT 0.22.0 on Qwen3. The same
AdamW, AMP, gradient accumulation, clipping and LR schedule engine serves:
- **Continued pretraining:** next-token loss on text, with the frozen base
  tokenizer and a new learning recipe.
- **SFT / instruction tuning:** JSONL with `messages` (text-only role/content,
  ends in user/assistant), `prompt`/`completion`, or
  `instruction`/`input`/`output`. A pinned `tns-role-lines-v1` text template is
  identical to the built-in chat formatter. Earlier conversation, prompt and
  right padding are masked; only final assistant response and EOS are labels.
  Overlong/empty examples are skipped and counted, never silently truncated.
  Prompt hashes keep repeated prompts on the same side of train/validation.
- **Full** updates all dense model parameters; **LoRA** freezes base weights
  and trains selected low-rank adapters (rank, alpha, dropout and target
  projections configurable). No separate LoRA training workflow.

Upload UTF-8 TXT/JSONL to Training Data or acquire supported JSONL originals using
the same acquisition engine. For example, an instruction-tuning JSONL record:

```json
{"messages":[{"role":"user","content":"How many days are in a week?"},{"role":"assistant","content":"Seven."}]}
```

Select the dataset and an exact saved dense `run-id:merged` model in
Posttraining Configuration. **Save**, go to Training Data → Preparation →
Classic posttraining configuration (or use an independent library recipe with the
exact same base, dataset and objective), and explicitly prepare. This uses the
existing data-worker lease and private content-addressed artifacts. The
prepared data includes the base tokenizer hash, sequence length (0 = automatic
up to 256, or choose a smaller training window than the model's architecture
context), token budget and split. SFT artifacts retain input IDs and signed
assistant-only labels; model workers do not tokenize raw data. Preflight
refuses missing/incompatible preparation or worker capabilities.

```bash
tns posttrain get
tns posttrain config --json '{"base_model":"<run-id>:merged","dataset":"file:instructions.jsonl","objective":"sft","update":"lora","rank":8,"alpha":16,"target_modules":["q_proj","v_proj"],"steps":100,"sequence_length":128}'
tns posttrain prepare
tns posttrain preflight
tns posttrain start
```

The worker measures matched held-out loss before and after the update, not
general benchmark quality. Each completed job creates a separate child run
with parent SHA-256, tokenizer, dataset and recipe provenance, and a directly
usable merged Safetensors model. LoRA also produces a standard PEFT
`adapter_config.json` + `adapter_model.safetensors` ZIP with TNS base identity.
Model Manager lists, downloads, composes and deletes saved adapters independently
of merged models. Compose requires the exact original base and tokenizer; it
produces a separate model. To continue a completed posttraining job, choose its
exported model as the next base; exact optimizer-state resume of interrupted
posttraining is not yet implemented. Preference optimization and RL are later
objectives, not extra fake tabs.

#### Import external base weights

Create a real folder under `model_imports/` in the Coordinator installation
(for rootless installs, normally `~/.local/share/tensornets/model_imports/`).
Place either:
- a TensorNets dense Safetensors export plus its exact `tokenizer.json` (BPE), or
- a local text-only Qwen3 Hugging Face folder containing `config.json`,
  `tokenizer.json`, and `model.safetensors` or its Safetensors shard index/files.

Model Manager → Import external base models → select folder → Import.
The equivalent CLI/Harness commands are:

```bash
tns model imports
tns model import my-model
tns model adapters
tns model compose <adapter-run-id>
tns model adapter-delete <adapter-run-id> --revision <revision-from-list>
```

Imports create a new model run, not a pretraining checkpoint: the original
source directory remains unchanged. Standard Qwen3 default-RoPE configurations
support independent attention head size, explicit intermediate size, RMSNorm
epsilon and tied embeddings. External weights are converted to FP32 for the
existing training/export contract. Unsupported models, quantized formats,
custom/remote code, sliding-window or non-default RoPE scaling, mismatched EOS
or invalid tensor dimensions are refused. Imported context is bounded by the
current engine's 32,768-token maximum; imported models use the TNS text chat
template, not arbitrary external template code. No model Hub download is
implicitly triggered. Both model and tokenizer need to travel together.

Update workers before dispatching posttraining (protocol 13); existing
pretraining and acquisition protocols remain compatible.

### Graph (default workspace)

Graph opens directly on Coordinator instances. Saved workflows persist in
`.tensornets/nodetorch-v2.json`; older saved enabled flags are no longer used.
Schema 2 deliberately starts a clean workspace when upgrading from schema 1;
old workflow documents and the former `nodetorch.json` remain untouched, as do
models, checkpoints, data and run history.
The **Jobs** button at the upper-right of the canvas opens the live job
manager. Running and queued jobs come from the same coordinator job ledger as
the retained history view; remaining stages of the active graph are listed
separately, rather than inventing additional worker jobs. Finished receipts can
be paged; select a graph receipt for its exact execution history and metrics.
**Abort active workflow** requires confirmation and targets its exact execution
ID; queued successors are cancelled, while an in-flight operation may finish.
The runtime currently accepts one active workflow at a time; the displayed
queue is the actual worker queue and the current workflow's remaining stages,
not a separate queue for simultaneous workflow submissions.
The **Loss** preview immediately to the left of Jobs opens an expandable
training monitor. The active workflow is followed by exact execution ID even
while editing another graph. Select a trainer when a graph contains several
training stages. Worker/specialist curves share the Loss diagram with a clickable
colour legend; actual held-out validation samples are dashed and marked.
Throughput (tokens/s) and Torch accelerator allocation (GiB) have separate axes.
The latter is reported by CUDA/ROCm or XPU when available, not estimated from
device capacity and not measured on CPU. Validation is shown only when an
evaluation was actually recorded (posttraining baseline/final or exact dense
export). Training, acquisition and preparation nodes display measured progress
bars; unknown totals are indeterminate. Reaching the final training step is not
the same as completing checkpoint transfer and verification. The UI and
`tns graph status --workflow <id> --event <id> --node <trainer-id>` use the same
durable job metrics, with optional `validation` and `memory` sample arrays.
Use Graph → Workflows to open a vertical gallery of saved graphs, including
miniature vector previews derived from the actual node coordinates and links.
The plus creates a named empty workflow; the import icon creates an independent
workflow from validated JSON without overwriting existing workflows. Click a preview
to switch workflows. The ⋮ menu next to each workflow's delete control offers
rename, save as copy, JSON export and standalone PyTorch Python export; the active workflow also
offers Apply changes (Ctrl+S) and Reload saved version. Active draft exports
preserve unsaved changes; inactive exports use the exact saved revision.
Deleting a workflow requires
explicit confirmation and its saved revision; in-progress executions are
protected, and models, training datasets, checkpoints and historical runs are
not deleted. Deleting the last workflow creates a fresh empty workflow.
Each workflow has its own revision and graph; switching retains the others.
The active workflow is shared with the agent.

The internal node core uses a **shared, revisioned intermediate representation (IR)**. Native operations have an executable typed contract; custom Python source remains inert.
The canvas starts blank, with Run, Preflight, zoom controls and transient popovers rather than permanent cards. The smaller Node library subentry appears directly below Graph only while the graph is open. It opens a left-hand sliding drawer flush with the main sidebar (including compact navigation), containing only native and custom node definitions and Python node generation. The separate Workflows subentry opens the matching left-hand gallery; only one left-hand drawer is open at a time. On narrow workspaces it overlays the canvas instead of squeezing it. The library closes when leaving Graph; on desktop the remaining canvas stays usable next to the library, Agent and Log console. Generated definitions have a compact delete control independent of the label width; removing a definition retains existing instances. Generate definitions from Python functions using static AST inspection (annotations become ports; literal defaults become parameters), or ask the agent to create them. The library includes native TNS operations and separate user/agent-generated Python definitions; subgraph interfaces are generated from grouped connections. Add, drag and label generated nodes, connect typed output/input ports,
click a compact node to edit its parameters and Python source in the right-hand node inspector; expand it to edit the same fields inline, without a duplicate inspector, then collapse it to recover space, right-click a node for its context menu (edit, rename, center, duplicate, group, disconnect or delete), drag the empty canvas (or middle-drag anywhere) freely in both axes, zoom around the pointer and fit all nodes (F). An overview map and Locate graph appear only when some nodes leave the viewport. The camera does not modify saved node coordinates, and nodes can be placed on either side of the origin. A demo graph has only its generated nodes; the library grows as more definitions are generated, and the same type can be instantiated repeatedly. Create Python operation nodes with
custom typed ports and source, import/export a workflow JSON, and explicitly Apply
to save. Python code is inert text, never executed. Cycles, incompatible ports, input fan-in and
dangling edges are rejected; loops belong inside a future operation. Missing
connections and Python syntax issues are draft diagnostics. Shift-click node headers
to multi-select, then Group into subgraph. Grouping retains internal and crossing
connections, deriving typed input and output interface nodes. Open the subgraph
to edit its contents; the breadcrumb returns to its parent without losing edits.
Node duplication retains pinned source, parameters and inner subgraphs, but deliberately does not attach external connections. Use Shift+F10 on a focused node for the same context menu. Interface nodes cannot be deleted or duplicated. Groups can be nested (four levels); a selection that would create a cycle is
rejected rather than silently altering execution order. Save/export the entire
workflow, including nested graphs.

**Preflight and portable Python:** Preflight sits beside Run and checks the
current saved workflow or unsaved draft using the same execution compiler,
without saving the draft or queueing a job. It reports blockers and resolved
placement per executable operation. Run also performs preflight before dispatch.

Export JSON is the lossless NodeTorch interchange format. **Export Python**
generates independent, editable **PyTorch/Transformers training code**, not a
second graph format or a TensorNets API client. Native model creation, optimizer
and scheduler constructors, next-token cross-entropy, gradient accumulation,
evaluation, and Safetensors/checkpoint output are real Python/Torch statements.
Native Dense uses the same RMSNorm/RoPE/GQA/SwiGLU layers as TensorNets; Qwen3
uses upstream Transformers. Simple graphs produce a self-contained `.py`;
nested or large graphs and graphs with custom source produce a modular ZIP.
No server, TNS package or authentication token is required after export.

```bash
# Use a Python environment with torch, numpy, safetensors, and optionally
# transformers (Qwen3) and tokenizers (BPE).
python workflow.py --data data=corpus.txt --device cpu --output results
# Use the original BPE tokenizer when preparing raw text:
python workflow.py --data data=corpus.jsonl --tokenizer tokens=tokenizer.json --device cuda --output results
```

Use the exported node IDs (including subgraph paths) in the mapping arguments.
The selected source files and original tokenizer are not silently copied from
the coordinator. Local raw TXT/JSONL or compatible prepared token shards are
read with bounded-memory token preparation. Load Saved Model accepts a portable
exported model directory or local HF Qwen3 Safetensors using `--model NODE=PATH`.
Qwen3 weights and config can be loaded by standard Transformers; Native Dense
weights use the included model code. Use a fresh output directory for each run;
existing model directories are not overwritten. Original Single Worker /
Coordinator placement is explicitly lowered to one local Torch process using
`--device`. No TNS remote dispatch is simulated. Unsupported/incomplete
operations stop explicitly before starting any node; custom Python source is
included separately for manual integration and never executed by the exporter.

Authenticated read-only saved export is
`GET /api/graph?view=export&workflow=<id>&revision=<sha>&format=json|python`;
draft export is `POST /api/graph` with `action:export`, `graph` and `format`.
Neither modifies the saved graph.

**Executable training graph:** Create an Original Dataset Library or Acquire Dataset
source, Prepare Dataset, Causal LM architecture, Optimizer, Learning rate
scheduler, Causal LM training and Save Model. Prepare Dataset outputs typed
`PreparedDataset` and `Tokenizer` artifacts. Or directly select a verified
existing preparation in **Prepared Dataset Library**. The old Prepared tokens /
tokenizer node is hidden from the new-node library, and old graphs using it
retain their explicit compatibility path; a contradictory Prepare branch must
be rewired to its actual outputs. Optionally connect Worker Pool and Distribution Strategy nodes. The optimizer and scheduler variant lists
are discovered from the installed public PyTorch classes, with incompatible
closure/sparse/callback-based implementations excluded. Parameters are derived
from their signatures. Connect the typed ports (or import `samples/graph-dense.json` as an example workflow
below). Selecting an alternate compatible optimizer/scheduler changes the actual
worker training loop, not just its label. An already connected input can be
rewired to a different compatible output. Drag any input or output port: a
live cable follows the pointer, and dropping on an empty canvas opens a
searchable list of compatible native and generated node types. Selecting a
specific matching port places the node near the drop and connects it
automatically. Drop on an existing compatible port to wire it directly;
invalid types, cycles and cancelled drags leave the original connection
unchanged. The click-to-connect gesture remains available.

Run saves a valid draft, checks required inputs, init/exit, data/tokenizer
identity and optimizer/model lineage (including across nested subgraphs) and
available enabled workers. For newly acquired data, preflight validates the
typed recipe, but cannot predict its realized token count. The executor checks
the actual verified acquisition/preparation product at its dependency boundary
before dispatching the real dense or FlexOlmo training pipeline. The selected
dataset is resolved from the central library, not copied into a second data
manager. No hidden tokenization is triggered by the trainer. Choose Qwen3 or Native Dense and output
a checkpoint or evaluated Safetensors; FlexOlmo assembles its sealed reference
and independent specialists into evaluated Safetensors. The existing worker and Overview job state,
run directory, progress logs, event receipt and inference Model Manager are used.
The run pins the workflow, optimizer, scheduler and training configuration;
classic training configuration is not rewritten. Use protocol 18 for new
causal data preparation; dense training by itself retains protocol 14.

**Execution placement:** Connect a **Worker Pool** (`tns-worker-pool`) to
**Distribution Strategy** (`tns-distribution`), then connect its typed
`ExecutionContext` output to a trainer. An empty pool means automatically
select eligible workers; a list of worker names (or `local`) sets preference
order. Single worker resolves the first compatible, online, enabled, idle
worker, using the existing TNS scheduler at preflight and again at dispatch.
The context may be shared across trainer branches. With no context the
trainer uses automatic single-worker placement. Coordinator only selects its
enabled local worker for training; Save Model, Merge Models and Inference
Playground execute in the coordinator process and accept a coordinator-only
context (or no context). Worker placement has one contract: Worker Pool → Distribution Strategy → ExecutionContext.
Requested and resolved placement are recorded per node. Preflight returns the DAG order and per-node placements rather than a global first-trainer recipe.
No network or model settings are silently changed.
**Distributed FlexOlmo:** Select FlexOlmo in Causal LM architecture, set
`specialist_count` (1–64) and `flex_top_k`, and select the FlexOlmo
strategy in Distribution Strategy. The connected Worker Pool is an explicit
allowlist. Choose a registered worker for the public reference and one per
specialist slot in order; one worker may handle multiple slots sequentially.
Different workers can train independently and concurrently after the
reference checkpoint is sealed. Causal LM training exposes separate reference
and specialist steps/batch sizes. Graph-selected Torch optimizers/schedulers
run on the actual trainable parameters. Workers receive pinned token data and
the exact verified reference hash. An unavailable designated worker blocks
preflight or fails that stage, never silently substitutes. Save Model must use
Safetensors for this checkpoint set; it verifies/merges accepted specialists
without joint retraining. The original reference remains unchanged. Graph
history reports exact worker assignments and stage metrics. Inference and
model assembly remain Coordinator operations.

Import `samples/graph-flexolmo.json` for a small smoke-test workflow; replace
its worker names with your own registered worker names and run Preflight.
Use the same specialist count (reference + specialists), context and exact
prepared tokenizer in the model and preparation. Update all involved
data-preparation workers to protocol 18; FlexOlmo graph train jobs need
protocol 17, dense training 14, resume 15, and graph posttraining 16. DDP, FSDP, pipeline
parallelism, DiLoCo and remote artifact operations still need separate
execution adapters. Independent graph branches remain sequential, not a
simulation of synchronized distributed training.

**Typed graph data operations:** A Worker Pool can feed **Acquire Dataset**.
Pick a registered source, stored/download byte budgets (or entire file list),
and optionally a previously stopped acquisition ID with its same pinned pool.
The node leases original file groups using the shared manifest scheduler, and
outputs an exact `RawDataset` reference. **Original Dataset Library** can
instead supply a previously stored original-file reference. Connect either to
**Prepare Dataset**, optionally with a selected Worker Pool. Explicit recipe
settings include the tokenizer, vocabulary, context, token-budget mode,
actual budget, split, seed, FlexOlmo specialist count and optional deduplication.
It outputs the verified `PreparedDataset` (to the Trainer) and its matching
`Tokenizer` (to the Model). One worker prepares the shared tokenizer and all
disjoint partitions. The product is also persisted in the dataset library;
**Prepared Dataset Library** loads it by exact preparation ID and result hash
on a later run. A different tokenizer/recipe cannot silently replace it.

Import `samples/graph-data-pipeline.json` for the whole manifest → preparation
→ model → inference DAG (review source and budgets before running). The original
library and explicit preparation are also usable as separate terminal data jobs.
A stop targets the exact active operation and retains verified caches. Network
and Training Data remain available for resource and source management. No hidden
work happens during preflight. Actual late-bound products are validated before
dependent operations are dispatched. Standalone Python export never pretends
to implement the distributed acquisition/worker runtime. Local plain-text dense Byte/BPE Prepare graphs
can still export an independent executable training program using its local
`--data` input; acquired manifests, structured data, distributed FlexOlmo and
remote cached-preparation references are explicitly source-only.

The executor follows the graph's typed dependency order, rather than requiring
one globally fixed training recipe. Each trainer independently compiles its
upstream recipe, and independent trainer branches execute sequentially through
the shared worker scheduler. **Save Model** (operation ID
`tns-save-model`) is an optional terminal with a `ModelArtifact` output. Connect
it to **Inference Playground**, **Download Model** or **Merge Models (linear)**.
Import `samples/graph-artifacts.json` for a ready-to-run training → Save Model
→ inference/download fan-out example.
**Load Saved Model** is a source for exact run/variant IDs (also usable without
training). Linear merge requires matching dense architecture, tensor layout
and tokenizer; it publishes a separate immutable Safetensors run, not an
overwrite or a guarantee of merge quality. Download prepares an authenticated
ZIP with the original checkpoint/Safetensors, matching tokenizer and architecture
metadata. Inference displays generated text on the node; select it in compact mode or expand it
to try another prompt against the saved artifact without retraining.
The graph receives one final durable completion event (all connected branches
must finish); progress and node-specific results are visible in Graph and
`tns graph status`. The workflow card's **Run history** action shows distinct,
paginated durable executions, including previous revisions, with recorded
per-trainer loss and throughput. Stop targets the exact active workflow and
receipt, even when another workflow is displayed. It prevents further
operations; the coordinator cannot preempt an already executing model operation.
A restart interrupts the graph without deleting previously committed artifacts.

**Load Training Checkpoint** connects to the optional Trainer resume input.
Select the exact `run_id:trunk` from a protocol 15 graph training checkpoint.
The architecture, dataset, tokenizer, optimizer, scheduler and precision must
match the original recipe; configure only the additional training steps. The
child run restores optimizer, scheduler and RNG state, leaves the parent
unchanged, and uses the existing worker scheduler. Preflight rejects incompatible
or unverifiable sources, including Safetensors-only weights and older checkpoints
without continuation state. Update Coordinator and Workers for this feature;
ordinary graph execution still accepts protocol 14 workers. Standalone Python
export of a resume workflow is currently source-only, not an executable resume.

**Posttraining in Graph:** Import `samples/graph-posttraining.json`, then select a
saved dense Safetensors base and an original dataset from the central library.
The base can also be the `ModelArtifact` produced by an earlier Save Model node
in the same graph. Connect **Prepare Posttraining Data** to the existing
Original Dataset Library (or an acquired original dataset) and base; select SFT (BPE with EOS, assistant-only labels) or
Continued Pretraining (causal tokens, up-to or exact budget). SFT preserves
complete examples and uses an upper budget. This explicit, independently scheduled
preparation node can run alone, reuses compatible verified token shards, and
pins their source and original tokenizer; training never tokenizes data itself.
Its Model output is a recipe for the existing Torch Optimizer and LR Scheduler
nodes, which must be connected to the same **Posttraining** trainer. Choose
Full weights or Qwen3 PEFT LoRA in **Weight Update Strategy**; no separate
hardcoded training loop or operator configuration is created. The worker
publishes a new immutable merged Safetensors artifact and matched held-out
losses. LoRA additionally publishes an adapter package. **Extract LoRA
Adapter** or **Load LoRA Adapter** supplies an `AdapterArtifact` to **Compose
LoRA Adapter** (exact original base and tokenizer; new model) or **Download
LoRA Adapter** (original ZIP). The resulting model can connect to Inference
Playground, Download Model, linear merge or another posttraining branch.
Preparation and training can each select the shared execution context; all
operations keep their own receipts and training loss curves. Graph Stop cancels
only its exact queued/running preparation receipt, while already executing
training can finish. Graph posttraining using selectable Torch optimizers and
schedulers requires worker protocol 16; the old posttraining interface still
accepts compatible protocol 13 workers. Posttraining/adapter standalone Python
exports are explicitly source-only until the portable runtime supports these
recipes. CPU/CUDA are supported by the backend; physical GPU tests are separate.

Custom arbitrary Python execution remains a future runtime adapter; invalid or unsupported graphs stay editable but do not run. Classic operation interfaces remain accessible through Settings during migration.

**Graph-first navigation:** Graph directly below the TensorNets logo, followed by
Network, Training data and Settings. Agent and Log console remain independent
drawers. Classic job/run and model lifecycle tools are reachable through Settings;
the old training editors are retained as explicit compatibility tools until
their remaining operations have graph-native equivalents. CLI and Harness use
the same graph command registry without the former mode switch. Classic direct
training and architecture commands are compatibility paths; ordinary service
start/stop/update and network/data administration remain unchanged.

The GUI and agent both use the same authenticated `/api/graph` revisioned
transaction. Clean views refresh when another client saves; a dirty view must
resolve revision conflicts without overwriting the newer revision. A stale
revision cannot modify the stored graph. The agent can inspect a single node or
submit incremental operations, including unrestricted JSON parameters and
inert Python source and native operation instances; no new parallel training backend or shell is exposed.

```bash
tns graph list
# Optional: include miniature node and link geometry.
tns graph list --previews
# Delete only a saved workflow definition after explicit confirmation:
tns graph delete <workflow-id> --revision <target-sha-from-list> --confirm
tns graph new "Experiment A"
tns graph get
tns graph get --summary
tns graph get --node my-node
tns graph get --definition train_model
tns graph get --core torch-optimizer
# graph get also exposes core_catalog, including installed Torch variants.
tns graph preflight --revision <sha-from-get>
tns graph run --revision <sha-from-get>
tns graph status
tns graph status --jobs --limit 15
tns graph status --history --workflow <workflow-id>
tns graph status --workflow <workflow-id> --event <event-id> --node <trainer-id>
tns graph stop --workflow <workflow-id> --event <active-event-id>
# Generate a type first, then instantiate it in the same graph transaction.
# See tns help graph apply for define_python and instantiate JSON shapes.
tns graph apply --revision <sha-from-get> --json '[{"op":"rename","name":"Experiment"}]'
# Group existing node IDs atomically:
tns graph apply --revision <sha-from-get> --json '[{"op":"group","ids":["train","evaluate"],"id":"training","label":"Training"}]'
# edit_subgraph accepts the same operations inside its named group.
tns graph save-as "Experiment B"
tns graph open <workflow-id-from-list>
```

Dataset selection uses an exact library reference, never the classic training configuration. Prepared datasets provide their pinned tokenizer; no classic tokenizer path is accepted. The versioned workflow schema is `{schema:2,name,nodes,edges,library}`. The server generates node definitions from arbitrary Python source without executing it. Use instantiate_core to add a native operation from core_catalog. `define_python`, `instantiate`, and `remove_definition` manage reusable node definitions; instances pin their source and parameters independently. `put_node`, `remove_node`,
`put_edge`, `remove_edge`, `rename`, `replace`, `group` and `edit_subgraph` operate transactionally;
`tns help graph apply` documents argument shapes. A Python node declares its
input/output name-to-type mappings and code. Do not put credentials in the workflow;
its source is data, not an executable permission grant. A future executor must compile a pinned workflow revision
into isolated, capability-checked tasks using the existing worker scheduler,
CAS and checkpoint contracts. Native graph execution delegates each registered operation to the existing training, model and inference services; arbitrary Python execution is not yet implemented.

### Agent command surface

The built-in agent exposes one in-process `tns(command)` tool, with 68 canonical
commands (31 READ, 37 WRITE/EXTERNAL at registry level) plus 12 compatibility
aliases. Its compact capability index is loaded automatically. Use
`tns help <topic>` for actual argument grammar, or `tns help <command>` for a
specific operation. For example, inside the agent:

```text
tns help workers
tns worker set local --enabled --slots all
tns worker set local --disabled
tns arch inspect native-dense
tns corpus inspect
```

Old worker enable/disable/slots commands still work. The separate terminal CLI
manages the service with start/stop, while agent start/stop manage training jobs.
The external MCP server remains a separate, smaller compatibility interface.
See [harness inventory](docs/harness-audit.md) for the consolidation and remaining
protocol differences.

### Event-driven agent job continuation

The Agent Harness has a per-chat **Wake on job completion** checkbox (enabled
by default). When the chat starts training, a full pipeline, merge or a
distributed corpus build/resume/preparation, posttraining preparation/start, graph run or model import/composition, the coordinator returns an execution receipt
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
resource requirements, a generated/downloadable SVG model diagram and a separate dependency/partition visualization. The diagram is generated from the resolved manifest, groups identical layers, shows residual paths and structural dimensions, and updates live in the upper-right card after a short debounce while fields or Source JSON are edited. The read-only resolver preview never applies a training draft; stale results cannot replace a newer diagram and invalid drafts show a diagnostic instead of a stale graph. Preview-only configurations are not presented as executable model graphs. Validation and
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
- **Native Dense** is a genuine zero-expert strategy on the native classic,
  modern or custom Transformer. The modern BPE reference profile
  `native-dense` is trainable; no expert slot, router, comparison baseline or
  expert merge is needed. The worker trains the full dense model in one job.
  Evaluation exports a self-describing Safetensors snapshot. Dense workers
  require protocol 7; update coordinator and workers together. Existing
  trunk-expert architecture hashes and checkpoints are unchanged.
- **Qwen3 Dense reference** uses the upstream Apache-2.0
  [Transformers Qwen3 implementation](https://huggingface.co/docs/transformers/model_doc/qwen3)
  (`Qwen3ForCausalLM`, pinned Transformers 5.27.1), without copying model code,
  downloading pretrained weights, Hub access or remote code. `qwen3-dense-20m`
  (20,061,568 parameters) and `qwen3-dense-95m` (95,179,008 parameters)
  are scaled, randomly initialized reference shapes, not official pretrained
  Qwen models. They use Q/K RMSNorm, GQA/RoPE, SiLU-gated MLP, independent LM
  head, and the same TNS local/manifest BPE data and training recipe.
  Shapes, vocabulary and context are editable through the same architecture
  UI/CLI/Harness. Qwen3 requires zero experts, a compatible protocol-8 worker
  with the pinned Transformers library, and standard PyTorch devices.
  CPU was execution-tested; physical CUDA/other accelerators need local
  validation. TorchVulkan is not enabled for this reference path.
  Qwen3 snapshots preserve the exact upstream implementation/configuration
  in their manifest and the existing checkpoint, evaluation, inference and
  Safetensors contracts.
- **FlexOlmo coordinated reference** (`flexolmo-coordinated`) is the
  supported reference for asynchronous specialist training. It uses
  [upstream Transformers FlexOlmo](https://huggingface.co/docs/transformers/model_doc/flex_olmo)
  and the coordinated training principle in
  [FlexOlmo §3.3](https://arxiv.org/abs/2507.07024), informed by
  [Ai2's Apache-2.0 training/merge implementation](https://github.com/allenai/FlexOlmo)
  (revision `65e9b46b43ecb6ae66995b9d97b375c4b4dfd70c`).
  The profile is a small randomly initialized model (16,001,036 parameters
  with two specialists and 8,192 BPE vocabulary entries); not the released
  33B/37B checkpoint. No Hub or pretrained weights required.
  - Public reference: train one FFN per layer, reserve corpus shard 0,
    initialize each public router row from the public layer activations,
    then seal the checkpoint with a SHA-256 identity.
  - Private branch: initialize each specialist from the corresponding public
    FFN. Optimize only its FFNs, per-layer router rows and nonpositive
    routing biases on its own shard (slot + 1). The reference, embeddings,
    attention, normalization, LM head and public router rows remain frozen.
    Local top-1 uses the two competing experts, with load-balancing and
    router z-loss; AdamW betas are (0.9, 0.95).
  - Merge: validate each specialist, combine accepted FFNs/rows and perform
    token-level sparse top-k dispatch within the existing decoder layers.
    **No post-merge parameter optimization.** Export one portable TNS
    Safetensors snapshot, including the public reference and selected
    specialists; reject mismatched seed identities. A measured global
    validation regression is logged as a warning, not advertised as an
    improvement. Each worker uploads only its private module plus ordinary
    resume optimizer state; there is no live gradient exchange.
  - This is a lightweight TNS adaptation of the paper, not Ai2's distributed
    OLMo-core training stack: it uses local layer-activation centroids rather
    than GritLM embeddings, the existing TNS corpus shards (not automatically
    domain-curated datasets), and existing evaluation/transport. Prepared
    corpora need at least one tile for the public anchor and one per expert.
    The reference runtime requires protocol 9 and pinned Transformers
    5.27.1; CPU end-to-end tested, physical GPU training not yet verified.
    TorchVulkan and gradient checkpointing are not enabled for this path.
    Change model width, layer count, heads, FFN multiplier, vocabulary,
    context, number/names of specialists and merged top-k through the
    Architecture Studio. Specialist widths must match the reference FFN.
  - **Native Dense** remains a supported profile, including the experimental
    Vulkan path. Native classic/modern/custom Trunk/Expert profiles have been
    retired from the selectable built-in library. The historical models and
    architecture hashes remain supported; no existing model or configuration
    is automatically deleted or migrated.
- **HF configuration templates/imports** (Llama, Mistral, Qwen2/Qwen3,
  GPT-2 and Mixtral) are explicitly **preview-only**. The resolver validates declared dimensions,
  but will not activate them or execute remote code. A future backend must
  register a factory and a tested partition strategy before it can train.
  No pretrained HF weights or Python plugins are downloaded. Use the explicitly registered Qwen3 reference profile rather than importing an arbitrary HF config to train.

For historical or manually authored native T/E specifications, the Partition Planner still produces a frozen-trunk dependency graph:
trunk → independent experts → coordinator merge/router, with a separate
comparison baseline. Dense registers an independent fit → evaluate/export plan. The coordinator
selects the initial stage and expert dependencies from the pinned plan. Training, inference, evaluation and merged-model reconstruction
use the Model Factory and the same resolved architecture. The planned artifacts
describe module-scoped weights and resume-only optimizer state, but the
existing checkpoint and private swarm transport has **not** yet been migrated
to separate, content-addressed weight/optimizer shards.

For a reference dense run after activating a corpus (the following are built-in **agent/harness** commands; shell job operations use `tns train …`):

```bash
tns arch use qwen3-dense-20m
# Native/Vulkan alternative: tns arch use native-dense
tns worker set local --enabled
tns corpus prepare # optional --worker <registered-name>; wait until verified
tns preflight
tns start --type dense --node local --steps 100
# After the checkpoint is verified:
tns start --type export
# Or run both stages automatically:
tns pipeline --steps 100
```

The existing native checkpoint transport uses `trunk.pt` and
`merged.safetensors` for both strategies; dense snapshots contain only
backbone tensors and no expert or router tensors. The playground labels them
as Dense model. Recipe keys `steps.trunk`, `lr.trunk`, and `batch_size.trunk`
control dense pretraining; the panel hides unrelated expert/router settings.
This is single-worker dense training for both native and upstream models, not distributed data-parallel or tensor-sharded training. A reference checkpoint is not a pretrained or instruction-tuned chatbot.

For a coordinated FlexOlmo run, activate a sufficiently large corpus first.
Select the built-in profile in Training Configuration, or use:

```bash
tns arch use flexolmo-coordinated
tns worker set local --enabled --slots expert0
tns corpus prepare # wait until verified
tns preflight
tns pipeline --steps 100
# Or train public reference with --type trunk, each branch with --type expert,
# then assemble with --type merge. No baseline/router-training stage exists.
```

A single worker can execute specialists sequentially; multiple eligible
workers can train them concurrently. The reference must not change after
specialists exist; use a new run to continue pretraining the reference.
### Preset policy

All built-in training presets (including hardware recommendations and the fresh
`default`) now describe **dense models**. Choose Qwen3 Dense or FlexOlmo from
the architecture profile library; Native Dense remains available for the
experimental Vulkan hardware path. The historical native Trunk/Expert
profiles and explicit native Trunk/Expert custom presets are no longer offered
for new preset selection. Existing configuration files, user preset files,
saved architecture revisions and pinned runs/checkpoints are retained;
the legacy model decoder and checkpoint hashes are unchanged. Updating an
existing installation does not silently replace its active architecture.
Select a dense preset or a FlexOlmo profile to start a new architecture.

The fixed training strategy specifies which modules participate, which are
frozen, shard assignment, loss terms and how checkpoints are assembled.
Editable recipe settings such as learning rates, steps, micro-batches and
accumulation remain separate from that strategy and from architecture shape.

CLI / agent examples (the shell also supports `--file path.json`; chat
uses inline JSON only):

```bash
tns arch list
tns arch inspect native-dense
tns arch export qwen3-dense-20m > architecture.json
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
