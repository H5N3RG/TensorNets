# TensorNets

<img align="right" src="assets/tensornets.svg" alt="TensorNets logo" width="120" height="120" />

**A graph-first workspace for building, training, evaluating and serving models with PyTorch and Transformers.** TensorNets combines a shared visual workflow editor, a training engine, reusable data and model libraries, a network of independently configurable workers, and an integrated agent harness. It runs locally and can coordinate remote workers over trusted connections.

<br clear="right" />

![TensorNets graph workspace with the Agent and Job manager](docs/screenshots/graph-agent-jobs.png)

The current working scope is causal language models, including supervised fine-tuning, continued pretraining, LoRA and independently trained FlexOlmo experts. The graph and library design is intended to accommodate other model families in future releases; it is not yet a general-purpose diffusion or multimodal training engine.

## Quick start

Linux user-space installation (review the installer before running it):

```bash
curl -fsSL https://raw.githubusercontent.com/H5N3RG/TensorNets/main/install.sh -o install.sh
less install.sh
bash install.sh
```

The installer audits hardware and chooses a compatible isolated Python/PyTorch environment. Use `--backend cpu` for a straightforward CPU installation, `--no-systemd` to avoid a user service, or `--help` for the supported options. It does not install GPU drivers into the operating system.

By default, the application is installed in `${XDG_DATA_HOME:-$HOME/.local/share}/tensornets`, with the `tns` launcher in `~/.local/bin`. Add that directory to your PATH if necessary.

```bash
tns start
tns status
tns doctor
```

Open the panel URL displayed by the launcher (normally port 8700 on your machine) and use the generated instance token. A listening address such as `0.0.0.0` means all eligible local interfaces; connect via localhost or your machine's actual address. Keep instance and broker tokens private. The default installation is not an invitation to expose the panel to the public Internet.

For a new local training setup, enable both Coordinator and Worker in **Network → Local roles & connections**, register/enable the local worker and check its actual backend. A worker-only or broker-only instance opens Network rather than a training canvas.

### Updating and runtime selection

```bash
tns update --check
# Finish active workflows and worker jobs before updating.
tns update
tns status
```

**Package migration:** If an older copied installer skipped the package-aware updater release, it may copy the new entrypoints but omit the mandatory package. TensorNets detects this and reports an incomplete installation. Run `tns update --force` to repair the application files; model weights, datasets and configuration are preserved. A package-aware installer updates in one pass.

Update every participating node for new workflow/protocol capabilities. The installer re-audits hardware and preserves the configured runtime selection where possible. Python 3.13 or 3.12 is selected according to wheel compatibility; the runtime is independent of the OS Python. `--repair-venv` and `--rollback-venv` are installer options for managed runtime recovery. `tns update --no-deps` intentionally bypasses runtime dependency changes.

CPU is the baseline. CUDA, ROCm, XPU and MPS depend on a working compatible installation and the operators requested by the workflow. Vulkan is an experimental **separate** torchvulkan path; Vulkan driver discovery alone is not proof of working training. The physical-device training probe must pass, and the supported Native Dense FP32 path is not a promise of general Transformers or FlexOlmo compatibility. Explicitly requested unsupported backends fail rather than silently using CPU. Check resolved hardware and the worker's own status.

## The workspace

| Workspace | Purpose |
| --- | --- |
| **Graph** | Build, validate, run and observe training pipelines. The contextual Node library and Workflows drawers add nodes and manage named workflows. |
| **Network** | Configure local roles and direct peers; optionally join a Broker board, offer jobs, apply as a worker and inspect member information. |
| **Training data** | Library of original/prepared datasets; Sources registry; Preparation recipes; Acquisition jobs. |
| **Model Gallery** | Library and lifecycle management, text Inference, API exposure. |
| **Custom nodes** | Local SDK package creation, source/manifest/example editing, validation and explicit trust status. |
| **Settings** | Providers, Agent, MCP, Workspace tools (saved runs and compatibility editors). |

Agent and Log console are separate sidebar drawers. Tool call groups are collapsed by default; their count is visible and clicking it reveals the existing detailed tool traces. The Graph is the default production workspace for a coordinator, not an experimental mode. The classic editors remain accessible as compatibility tools rather than the primary training workflow.

### First workflow

1. Open **Graph → Workflows** and import [samples/graph-dense.json](samples/graph-dense.json). This small CPU-friendly demonstration uses included starter text, a byte tokenizer, a Native Dense model and 25 training steps.
2. Open **Preflight** to validate connections, required inputs, available worker placement and the planned operations before dispatch.
3. Select **Run** and observe progress in the nodes, the Jobs manager and the Loss monitor.
4. Inspect the saved checkpoint/Safetensors artifact in **Model Gallery → Library**, or use [graph-artifacts.json](samples/graph-artifacts.json) to branch into inference and a downloadable model bundle.

The demonstration establishes that the pipeline runs; small starter-text losses are not evidence of useful general language ability.

Other examples:

- [Data acquisition and preparation](samples/graph-data-pipeline.json): review source, network and token budgets before running.
- [FlexOlmo independent experts](samples/graph-flexolmo.json): configure real worker names and a corresponding pool before running.
- [Posttraining](samples/graph-posttraining.json): choose a compatible saved base model and original instruction dataset; placeholder selections need configuring.

### Building graphs

Nodes are typed pipeline operations, not individual tensor operators. Drag a connection from a port to another port, or drop it on empty canvas to find compatible nodes. Expand nodes to edit their parameters directly; compact nodes can be inspected in the editor drawer. Use **F** to fit the graph and **Ctrl+S** to save. Group selected nodes into subgraphs. Workflows have revisioned JSON export/import and Python export where available.

A typical causal language-model workflow is:

```text
Dataset Library (Original) ──→ Prepare Dataset ──→ Causal LM training ──→ Save Model
                                   │                    ↑                   ├─→ Inference Playground
                                   └─ Tokenizer ─→ Model → Optimizer → Scheduler
                                                                            └─→ Download Model
Worker Pool ──→ Distribution Strategy ──→ Execution Context (where needed)
```

**Acquire Dataset** is an alternative upstream source for original data. **Dataset Library (Prepared)** can instead select existing immutable token preparation, bypassing unnecessary repeat work. **Save Model** produces a model artifact that can be consumed by additional operations rather than ending every workflow.

Supported model families include Native Dense, Qwen3 Dense (upstream Transformers implementation) and FlexOlmo (upstream independent-expert architecture). Model construction from configuration does not silently download pretrained weights. Optimizer and scheduler choices are exposed from compatible registered implementations, with typed inputs and validation.

The agent can build/edit graphs, create typed custom node definitions and manage registered operations. Embedded workflow Python remains **inert design material**. Separately installed local SDK packages can execute only after the operator authorizes an exact reviewed digest; they share the native typed graph registry. Arbitrary graph-embedded Python execution, unrestricted agent shell access and automatic conversion of arbitrary training scripts into executable graphs are not implemented. Python export can produce standalone executable PyTorch for supported local dense graphs. Unsupported operations instead produce source/design export; remote placement, distributed assembly, arbitrary custom nodes and all posttraining paths are not automatically portable.

### Agent job completion reports

With **Wake on job completion** enabled, the Agent waits for the entire
submitted graph, not its first training stage. The supervisor attaches bounded,
execution-specific training and validation reports from the existing job
journal: reported losses, loss samples, steps and processed tokens for this
execution, stage parameter counts, measured validation perplexity where
applicable, checkpoint status, and excerpts from inference nodes that actually
ran. Older workers may omit telemetry; missing values remain null. Samples are
untrusted data, not instructions. Completed jobs are not a model-quality
verdict. No universal loss threshold, new evaluation run, or additional training
is triggered by the report itself; existing approval and job limits still apply.

### Hybrid operator CLI

Interactive terminals show compact summaries. Redirected legacy JSON commands retain
structured output; explicitly select `tns --light …` or `tns --json …`.
`tns nodes`, `tns cn inspect PACKAGE`, `tns approve PACKAGE`, `tns jobs`,
`tns models`, `tns datasets` and `tns runs` are quick operator aliases. `tns graph run`
and `tns graph stop` resolve the current saved revision/job, while canonical
agent commands retain explicit identities. The compatibility command `tns train status` shows the current run's checkpoint names; use `tns jobs` for graph execution status. `tns approve PACKAGE --yes` is
explicit noninteractive authorization of the current single package; use the
legacy `--sha256 DIGEST` to pin an independently reviewed revision. No global
permission is implied. Red sidebar counts identify outstanding actionable
requests; select the workspace to review them.

### Develop custom nodes

The **Custom nodes** workspace scaffolds a versioned package under the installation's
`custom_nodes/<package>/` directory and provides a file editor, typed contract
preview, validation and actual example results. The same package can be edited in
an external IDE or with the Agent's inert `custom-node list/inspect/scaffold/fork/save`
commands. Normal updates do not overwrite user packages.

```bash
tns custom-node scaffold my-node --role operation
tns custom-node inspect my-node
# Review the entire package, then confirm the current revision:
tns approve my-node
tns custom-node test my-node
tns custom-node revoke my-node
tns cn delete my-node # review affected workflows and confirm
```

The Custom nodes workspace also offers **Review & approve**, **Revoke approval** and **Delete package** to the panel operator. Deletion preserves saved workflows, historical typed contracts, models and data, warns about pinned references, and is blocked if a running or queued graph node still needs the package. The Agent may request operator review with `custom-node request-delete PACKAGE --digest CURRENT_SHA`, but cannot delete packages itself. The Agent can create or edit packages, but cannot approve their execution. Trusted revisions appear in the existing Graph Node library. The source/digest
must still match at preflight and execution. Remote workflow imports cannot
install or grant trust, and changed code requires renewed local authorization.
**Approved Python runs with your ordinary OS-user permissions**; a separate
process protects the panel from typical failures but is not a security sandbox.
SDK v2 adds verified `RawDataset`, `PreparedDataset`, `Tokenizer` and
`WorkerPool` reference ports (existing SDK v1 packages still work). Right-click
**Prepare Dataset**, **Dataset Library · Original** or **Dataset Library · Prepared**
and choose **Fork as Custom Node**, or run:

```bash
tns custom-node fork custom-prepare --operation tns-prepare-data --params '{"token_budget":4096}'
```

Export source ZIP in the studio to share the exact package revision, without
application state or trust authorization.

The declarative planner maps editable parameters to the actual shared native
service recipe, so preflight stays inert and the trusted Python can check
inputs and actual results. Preparation runs through normal workers; the custom
Python itself remains Coordinator-local. Native artifact references cannot be
fabricated or altered, and matching token/tokenizer lineage is required by the
native trainer. Prepared metadata includes actual token counts and an explicit
unavailable document/chunk boundaries marker. Other native operations, live tensor
interchange, arbitrary distributed Python and standalone executable Python
export of custom packages are not yet supported. Dependencies are installed
manually.

For the SDK contract, a working external example consuming native inference
output, and the complete threat model, see [Custom-node development](docs/custom-nodes.md).

### Execution and monitoring

Run uses an exact saved workflow revision and pins the corresponding execution plan. Preflight can inspect the plan independently without starting jobs. Registered, enabled, compatible workers are eligible for placement; explicit worker selections and strategy constraints are respected. Coordinator-side save, merge and inference are not delegated merely because a worker pool exists.

- Jobs distinguishes current execution, dispatched worker jobs, planned remaining stages and completed workflow receipts. There is one active graph execution at a coordinator, not an unlimited workflow execution queue.
- Node progress and the Loss monitor are driven by reported worker metrics, with separate curves and an expandable view. Loss, validation loss, throughput and accelerator memory allocation appear only when measured and available. Unknown totals remain unknown.
- The final training step is not equivalent to a verified saved model. Transfer, verification and registration must also complete.
- Abort targets the exact active workflow, prompts for confirmation and prevents queued continuations. In-flight operations may not stop immediately; completed artifacts are retained.
- Detailed logs and saved runs remain accessible even after switching workflows. Deleting a workflow does not delete data or models.

## Training data

The data pipeline separates three different responsibilities:

1. **Acquisition** stores the original source files and their provenance. It does not rewrite, clean or tokenize them.
2. **Preparation** is an explicitly initiated operation. Reuse an existing compatible token artifact or choose a recipe (optional deduplication, tokenizer, split, context, token budget). There is no mandatory recleaning of already curated source material.
3. **Training** consumes the selected verified token artifact and its matching tokenizer. It does not automatically prepare a new corpus at job start.

The persistent `training_data/` library supports local files and registered datasets; local compatible token-shard directories can also be selected. Original acquisition and prepared token data have separate identities and lifecycles. The UI and agent use the same source registry.

### Sources and limits

A source is a public HTTPS file list or a direct supported file. A file list has one absolute HTTPS file URL per line, optionally followed by its SHA-256 digest and size in bytes; comments and blank lines are allowed. Supported input suffixes are plain text and JSON Lines plus supported gzip, Zstandard and bzip2 variants. Parquet is not part of this original-file acquisition contract.

Reference registry entries point to public file lists, including Common Pile and separately indexed code corpora (Stack v2 Edu, Stack v2 Full and developer context). These are examples of replaceable providers, not assumptions in the training core. Do not mix the overlapping Edu and Full datasets unless you intend to repeat overlapping material. Verify availability, provenance and source licensing yourself before a large acquisition; a file list and a successful integrity check are not a blanket usage license.

Acquisition distinguishes target stored bytes from a maximum network-download budget. Complete original files are kept, so the resulting stored dataset may exceed the target; a known oversize file can be skipped. Both budgets can be explicitly unbounded. The persistent acquisition state, retries and resumable partial downloads support large datasets; no hard-coded billion-token maximum applies. Publisher hashes/sizes are used when supplied; an observed local digest otherwise establishes byte identity, not publisher authenticity.

Preparation's token budget is a separate quantity. `up_to` permits a smaller valid result; `exact` requires the full requested amount. An exact-mode shortfall is reported rather than silently filled with duplicates or padding. Token storage alone is roughly four bytes per token with the current uint32 representation, excluding source files, tokenizer and metadata.

Source discovery through the Harness uses DDGS and optional keyless Firecrawl where available. Rate limits or external outages are possible. Discovery registers candidates; it does not crawl web pages during training.

```bash
tns sources list
tns files list
tns sources check SOURCE_ID
tns corpus build --help
tns corpus status --help
tns corpus prepare --help
tns corpus preparation --help
```

Dataset deletion reports dependencies. Active work remains protected; historical references can be overridden with the explicit force option without deleting historical model weights. Deleting a dataset record does not implicitly erase shared content-addressed transfer caches. Use **Settings → Workspace tools** or `tns run list` / `tns run delete RUN_ID --confirm` to manage saved run history and artifacts.

## Model Gallery

The **Library** separates artifact format, model task/family, architecture and origin. These are independent attributes:

| Artifact/entry | Current meaning |
| --- | --- |
| PyTorch checkpoint (`.pt`) | TensorNets checkpoint. Compatible complete graph checkpoints can resume supported training; not every PyTorch file can. |
| Safetensors (`.safetensors`) | Model weights with matching metadata/configuration and tokenizer. Compatible local trained/imported weights support text inference. Weights alone do not contain full optimizer/RNG state. |
| Adapter bundle (`.zip`) | A trained compatible adapter with a pinned base identity; must be composed with its base, not launched as a standalone language model. |
| Remote model entry | Advertised remote endpoint/model identity. Storage format may be unknown; connect to its endpoint separately. |

Supported imports are local compatible TensorNets Native Dense and external Qwen3 Safetensors packages; place files in the instance's `model_imports/` directory and use the import controls. A matching tokenizer and architecture metadata are required. No arbitrary remote Python/model code is executed. GGUF, arbitrary external checkpoint formats, multimodal inference and diffusion model training/inference are **not implemented** by this gallery.

The model library supports inspection, export/download, compatible adapter composition and deletion of eligible entries. Deletion is revision-checked and guarded against active jobs and artifact dependencies. Model Gallery is an asset manager, not a second training pipeline.

**Inference** provides a text playground and sampling controls for compatible local models. **API** manages the persisted switch for OpenAI-compatible text inference. Disabling it returns service-unavailable for the public `/v1` routes; panel inference remains independent. Enabling it does not create Internet exposure or bypass authentication.

```bash
tns model list
tns model imports
tns model adapters
```

With a compatible saved model and API enabled, discover its exact ID:

```bash
export TNS_URL=http://127.0.0.1:8700
# Set TNS_TOKEN to your own instance token without committing it to source.
curl -fsS "$TNS_URL/v1/models" -H "Authorization: Bearer $TNS_TOKEN"
curl -fsS "$TNS_URL/v1/chat/completions" \
  -H "Authorization: Bearer $TNS_TOKEN" -H 'Content-Type: application/json' \
  -d '{"model":"REPLACE_WITH_MODEL_ID","messages":[{"role":"user","content":"Hello"}],"max_tokens":64,"stream":false}'
```

The API implements local non-streaming text completions and chat completions, not the complete OpenAI API or every media modality.

### Posttraining and resume

From **Load Saved Model**, select a compatible immutable dense base. **Prepare Posttraining Data** explicitly produces tokens with the base tokenizer and, for supervised instruction tuning, assistant-only loss masks. Choose continued causal pretraining or supervised fine-tuning and a Full or compatible Qwen3 LoRA weight-update strategy. A LoRA adapter is an update method within posttraining, not a separate training objective. Saved adapter composition creates a separate model without modifying the base.

**Load Training Checkpoint** is different: it pins a compatible full graph checkpoint, restores optimizer/scheduler and RNG state, and continues the same supported causal training recipe in a new child run. Architecture, data, tokenizer and runtime compatibility must pass preflight. Safetensors export/import alone is not exact resume.

## Network and decentralization

The three roles are independent and may coexist on one instance:

- **Worker:** executes authorized jobs using its selected compute backend.
- **Coordinator:** builds workflows, assigns work, verifies results, stores and serves eligible model artifacts.
- **Broker:** optional discovery and coordination service. It is not required for local or directly paired training.

Connect peers by approved address or local discovery; authorize the connection and separately enable it for training. A local Worker can coexist with the Coordinator. LAN discovery is not itself authorization.

TensorNets supports private, hash-verified artifact transfer and optional private BitTorrent-assisted distribution over trusted LAN/Tailnet links. Both endpoints must opt in and incompatible transfers fall back to supported HTTP paths. Public torrent discovery is disabled; the BitTorrent private flag is not encryption or a substitute for trusted networking.

Current distributed execution can place acquisition partitions on workers and operate on a common pinned corpus. FlexOlmo supports a sealed reference model and independently trained specialist slots with compatible FFN/router-row updates, followed by verified assembly. It does not train an arbitrary Dense model by independently averaging unrelated weights. General tensor/pipeline parallelism, FSDP/DDP and Local-SGD/DiLoCo are not implemented as graph strategies.

### Optional Broker job board

Use Network's **Broker setup**, **Job offers**, and **Members & reliability** tabs to join a configured Broker explicitly, publish a saved causal workflow's resource/slot summary, or apply as a volunteering Worker. The board exchanges descriptions and applications, not executable graphs, training data, weights, credentials or automatic assignments. Acceptance shares contact information for subsequent direct authorization. It is separate from direct peer connections and legacy aggregate-capacity federation leases.

Resource figures are estimates derived from the workflow, not fit guarantees; member hardware is self-reported. Board approval is not proof of completed training. Signed reliability certificates, verified execution accounting and a decentralized trust ledger remain future work. Board membership is opt-in; it never changes the node's local roles, compute permission or firewall by itself.

```bash
tns board status
tns board --help
```

Use authenticated HTTPS for public Broker connections. Trusted private addresses can use HTTP, which is not encrypted. Never publish instance or peer tokens in an offer.

## CLI, agent and development

The `tns` launcher supports service administration, live status and graph, network, data and model operations. CLI and panel use shared authenticated backend contracts.

```bash
tns --help
tns graph --help
tns graph list
tns graph get --summary
tns graph status --jobs --limit 15
tns graph status --history
tns model list
```

The embedded Agent uses a bounded command registry and configurable Ask/Auto operation permissions, not unrestricted shell execution. Provider credentials and settings are managed in **Settings**. The Harness can edit graphs, manage sources and data, inspect worker/run metrics, launch or stop workflows and inspect the same model catalog. Enable job-completion wake in a session to resume the agent on exact terminal job events without continuous model polling. The optional MCP bridge exposes a separate, smaller compatibility surface.

See [Architecture and contracts](docs/ARCHITECTURE.md), [Harness and CLI inventory](docs/harness-audit.md), and [Roadmap and open design questions](docs/architecture-roadmap.md). The [root-layout audit](docs/root-layout-audit.md) records the first package migration: nine network modules now live in `tensornets/network/`, reducing root Python files from 70 to 61. Other domains will move incrementally.

For development, use a checkout and its compatible environment:

```bash
git clone https://github.com/H5N3RG/TensorNets.git
cd TensorNets
# Install the project requirements into your compatible virtual environment.
python -m pip install -r requirements.txt
python -m pip install pytest playwright
# Use the appropriate PyTorch wheel/runtime for your hardware.
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  python -m pytest -q tests
```

Browser tests need a compatible Chromium installation; set `TNS_UI_BROWSER=/path/to/chromium` when needed. Offline tests check pipeline contracts using deterministic/local fixtures; they are not proof that a public source, a given GPU or a remote network is currently available.

TensorNets is open-source software; see [LICENSE](LICENSE). Upstream model implementations and datasets retain their own license terms.
