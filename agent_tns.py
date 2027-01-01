"""Unified in-process `tns` CLI command surface for the built-in TensorNets Agent Harness.

All commands are parsed safely in-process using `shlex.split` and a non-exiting
`argparse.ArgumentParser` — no shell or external subprocess is ever invoked.
Every command is explicitly classified as `read` or `write` in a single
source-of-truth registry that also generates the compact built-in manual.
"""

import argparse
import json
import re
import shlex
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple


class TnsParseError(ValueError):
    """Raised when a tns command is malformed, unsafe, unknown, or uses invalid flags."""


# Forbidden unquoted shell metacharacters / command-chaining tokens rejected before parsing.
# Inside single or double quotes these characters are treated as literal argument text
# (nothing is ever passed to a shell); NUL bytes are always rejected.
_UNQUOTED_FORBIDDEN_TWO = ("&&", "||", "$(")
_UNQUOTED_FORBIDDEN_ONE = (";", "|", "`", "\n", "\r", ">", "<")

# Strictly local inference model identifiers that never leave this coordinator.
_LOCAL_INFER_VARIANTS = frozenset({"merged", "trunk", "baseline", "default", "tensornets"})
_LOCAL_EXPERT_RE = re.compile(r"^expert[0-9]+$")

_MAX_COMMAND_LEN = 4096
# Declarative architecture documents can be larger than ordinary single commands.
_MAX_ARCH_COMMAND_LEN = 65_536
_MAX_ARCH_SPEC_BYTES = 1_048_576
_ARCH_ALIASES = {a: "inspect" for a in ("validate", "resolve", "estimate", "export", "plan")}
_ARCH_ALIASES["import"] = "create"
_ARCH_ACTIONS = ("list", "inspect", "create", "edit", "use", *_ARCH_ALIASES)
_ARCH_SAVES = frozenset({"create", "edit"})

# Secret patterns that must never appear in tns command outputs or error messages.
_SECRET_VALUE_RE = re.compile(
    r"(?:"
    r"hf_[A-Za-z0-9]{10,}"
    r"|sk-ant-[A-Za-z0-9_-]{10,}"
    r"|sk-[A-Za-z0-9_-]{12,}"
    r"|ghp_[A-Za-z0-9]{16,}"
    r"|Bearer\s+[A-Za-z0-9._-]{12,}"
    r")"
)

_SENSITIVE_KEYS = frozenset({
    "token",
    "api_key",
    "secret",
    "broker_token",
    "access_token",
    "refresh_token",
    "password",
    "authorization",
    "x-token",
})


# Single source of truth for every tns subcommand, its read/write mode, and manual text.
COMMAND_REGISTRY: Tuple[Dict[str, Any], ...] = (
    # --- READ commands (auto-executed in Ask and Auto modes) ---
    {
        "id": "help",
        "mode": "read",
        "topic": "core",
        "aliases": (),
        "usage": "tns help [topic]",
        "summary": "Show the compact tns manual or detailed help for one topic.",
        "details": "Topics: core, config, workers, runs, network, inference, files, corpus, sources, web, arch, posttrain, model, graph, board.",
    },
    {
        "id": "status",
        "mode": "read",
        "topic": "core",
        "aliases": (),
        "usage": "tns status",
        "summary": "Coordinator, worker, active/queued job, corpus, and recent loss status.",
    },
    {
        "id": "preflight",
        "mode": "read",
        "topic": "core",
        "aliases": (),
        "usage": "tns preflight",
        "summary": "Check legacy direct-training readiness; use graph preflight for the standard workflow.",
    },
    {
        "id": "presets",
        "mode": "read",
        "topic": "config",
        "aliases": (),
        "usage": "tns presets",
        "summary": "List built-in and custom legacy direct-training presets; graph workflows select their own nodes and parameters.",
    },
    {
        "id": "config get",
        "mode": "read",
        "topic": "config",
        "aliases": (),
        "usage": "tns config get",
        "summary": "Show active training config, architecture summary, param count, and hardware.",
    },
    {
        "id": "workers",
        "mode": "read",
        "topic": "workers",
        "aliases": ("worker list",),
        "usage": "tns workers",
        "summary": "List registered, local, and enabled workers with slots and hardware (alias: tns worker list).",
    },
    {
        "id": "runs",
        "mode": "read",
        "topic": "runs",
        "aliases": ("run list",),
        "usage": "tns runs",
        "summary": "List active and persisted training runs (alias: tns run list).",
    },
    {
        "id": "run delete",
        "mode": "write",
        "topic": "runs",
        "aliases": (),
        "usage": "tns run delete <run_id> --confirm",
        "summary": "Permanently remove an idle saved run, its checkpoints and local logs. Datasets and other runs are kept.",
    },
    {
        "id": "metrics",
        "mode": "read",
        "topic": "runs",
        "aliases": (),
        "usage": "tns metrics [--run <id>] [--limit <n>]",
        "summary": "Inspect loss curves and summary metrics for active or persisted runs.",
    },
    {
        "id": "logs",
        "mode": "read",
        "topic": "runs",
        "aliases": (),
        "usage": "tns logs [--run <id>] [--limit <n>] [--level <lvl>] [--source <src>] [--category <cat>] [--search <text>]",
        "summary": "Read structured coordinator/worker diagnostics, transfer phases, and run logs (falls back to latest persisted run).",
    },
    {
        "id": "wait",
        "mode": "read",
        "topic": "runs",
        "aliases": (),
        "usage": "tns wait [--timeout <sec>] [--poll <sec>]",
        "summary": "In chat, report this session's subscribed jobs immediately and yield to terminal events.",
        "details": "Chat launches automatically subscribe when job wake is enabled. No polling is needed. A direct non-chat invocation retains the legacy blocking wait and timeout/poll options.",
    },
    {
        "id": "index",
        "mode": "read",
        "topic": "network",
        "aliases": (),
        "usage": "tns index",
        "summary": "Query broker participant index (allowlisted fields only; no tokens/IPs/paths).",
    },
    {
        "id": "federation",
        "mode": "read",
        "topic": "network",
        "aliases": (),
        "usage": "tns federation",
        "summary": "Show federation broker connection status, shared capacity, and leases.",
    },
    {'id': 'board status', 'mode': 'read', 'topic': 'board', 'aliases': (), 'usage': 'tns board status', 'summary': 'Show optional board presence, current offers, member-reported hardware and your applications.'},
    {'id': 'board join', 'mode': 'write', 'topic': 'board', 'aliases': (), 'usage': 'tns board join <url> --roles worker|coordinator [worker|coordinator]', 'summary': 'Join broker bulletin board using already configured Broker or approved-peer credentials; roles must already be enabled locally.'},
    {'id': 'board leave', 'mode': 'write', 'topic': 'board', 'aliases': (), 'usage': 'tns board leave', 'summary': 'Disable this board membership without altering local worker authorization.'},
    {'id': 'board preview', 'mode': 'read', 'topic': 'board', 'aliases': (), 'usage': 'tns board preview <workflow> --revision <sha>', 'summary': 'Compute workload metadata from an exact saved causal training graph; not execution/device preflight.'},
    {'id': 'board publish', 'mode': 'write', 'topic': 'board', 'aliases': (), 'usage': 'tns board publish <workflow> --revision <sha> --title <name> --slots <n> [--hours <n>]', 'summary': "Publish a saved workflow's metadata, without training, code transfer, worker permission changes or data."},
    {'id': 'board apply', 'mode': 'write', 'topic': 'board', 'aliases': (), 'usage': 'tns board apply <offer>', 'summary': 'Apply as a voluntary worker to an available offer.'},
    {'id': 'board decide', 'mode': 'write', 'topic': 'board', 'aliases': (), 'usage': 'tns board decide <application> --accept|--decline', 'summary': 'Offer owner explicitly decides an application; not a direct worker credential or training lease.'},
    {'id': 'board withdraw', 'mode': 'write', 'topic': 'board', 'aliases': (), 'usage': 'tns board withdraw <offer>', 'summary': 'Withdraw your offer and its active applications.'},
    {'id': 'board cancel', 'mode': 'write', 'topic': 'board', 'aliases': (), 'usage': 'tns board cancel <application>', 'summary': 'Withdraw your own application or accepted offer assignment.'},
    {
        "id": "infer",
        "mode": "read",
        "topic": "inference",
        "aliases": (),
        "usage": "tns infer <prompt> [--model <name>] [--max-tokens <n>] [--temperature <t>] [--top-k <n>] [--top-p <p>] [--min-p <p>] [--repetition-penalty <p>] [--frequency-penalty <p>] [--presence-penalty <p>] [--seed <n>] [--stop <text>]",
        "summary": "Generate text from a local model; unknown model IDs require approval in Ask mode.",
        "details": "Strictly local targets (merged, trunk, baseline, expertN, tensornets:<variant>, generated run ID:variant) run as READ; unknown model IDs require approval in Ask mode; generation currently resolves only local models.",
    },
    {
        "id": "eval",
        "mode": "read",
        "topic": "inference",
        "aliases": (),
        "usage": "tns eval [--run <id>] [--model <variant>] [--prompts <p1;p2;...|default>] [--max-tokens <n>] [--val]",
        "summary": "Evaluate a local run: persisted/live validation loss & perplexity and optional multi-prompt smoke suite.",
        "details": "Pass --val to force live validation loss computation; quote semicolon-separated prompts (e.g. --prompts 'Hello;Once upon a time') or use --prompts default.",
    },
    {
        "id": "compare",
        "mode": "read",
        "topic": "inference",
        "aliases": (),
        "usage": "tns compare <run_a|var_a> <run_b|var_b> [--model <variant>] [--prompts <p1;p2;...|default>] [--max-tokens <n>]",
        "summary": "Compare two runs (or two variants in the active run) side-by-side: config diff, train/val loss, perplexity, winner, and optional prompts.",
    },
    {
        "id": "files list",
        "mode": "read",
        "topic": "files",
        "aliases": ("corpus list",),
        "usage": "tns files list",
        "summary": "List the dataset library, including uploads, samples, local files, shard directories and prepared manifests, without absolute host paths.",
    },
    {"id":"corpus prepare","mode":"write","topic":"corpus","aliases":(),"usage":"tns corpus prepare [--recipe <JSON>] [--worker <name> | --workers <name> ...] [--deduplicate]","summary":"Prepare an explicit library recipe (or the classic selected dataset) as a separate worker job. Deduplication is opt-in; known filtered sources skip redundant dedup. Does not train a model."},
    {"id":"corpus preparation","mode":"read","topic":"corpus","aliases":(),"usage":"tns corpus preparation [--recipe <JSON> | --ref <DatasetRef> | --library] [--deduplicate]","summary":"Check a library recipe, list persisted recipes for an exact DatasetRef, list exact prepared products and result hashes using --library, or inspect classic preparation."},
    {"id":"corpus prepstop","mode":"write","topic":"corpus","aliases":(),"usage":"tns corpus prepstop [--recipe <JSON>] [--deduplicate]","summary":"Cancel the specified library recipe or classic preparation; verified caches retained."},
    {"id":"corpus status","mode":"read","topic":"corpus","aliases":(),"usage":"tns corpus status [--id <build_id>]",
     "summary":"Inspect verified original-file size and background acquisition progress."},
    {"id":"corpus inspect","mode":"read","topic":"corpus","aliases":(),"usage":"tns corpus inspect","summary":"Show the static URL-file-list contract and text/code/developer reference manifests."},
    {"id":"model list","mode":"read","topic":"model","aliases":("models",),"usage":"tns model list","summary":"List Model Gallery assets: exact local model IDs with storage format, task and origin; LoRA adapters and advertised remote models (alias: tns models)."},
    {"id":"model imports","mode":"read","topic":"model","aliases":(),"usage":"tns model imports","summary":"List local staged Safetensors model folders under model_imports/."},
    {"id":"model import","mode":"write","topic":"model","aliases":(),"usage":"tns model import <folder>","summary":"Import a staged TensorNets dense or supported external Qwen3 Safetensors and tokenizer as a new model; no remote code."},
    {"id":"model adapters","mode":"read","topic":"model","aliases":(),"usage":"tns model adapters","summary":"List saved LoRA adapters, base references and revisions."},
    {"id":"model compose","mode":"write","topic":"model","aliases":(),"usage":"tns model compose <run-id>","summary":"Apply a saved adapter to its exact original base, export a new merged model."},
    {"id":"model adapter-delete","mode":"write","topic":"model","aliases":(),"usage":"tns model adapter-delete <run-id> --revision <sha>","summary":"Delete only the selected adapter; keep its merged model."},
    {"id":"posttrain get","mode":"read","topic":"posttrain","aliases":(),"usage":"tns posttrain get","summary":"Inspect legacy direct posttraining config, compatible base models and preparation status."},
    {"id":"posttrain config","mode":"write","topic":"posttrain","aliases":(),"usage":"tns posttrain config --json '<patch>'","summary":"Legacy direct posttraining: configure base_model (run:merged), dataset ref, objective (continued/sft), update (full/lora), training hyperparameters and worker. Does not change pretraining."},
    {"id":"posttrain prepare","mode":"write","topic":"posttrain","aliases":(),"usage":"tns posttrain prepare","summary":"Legacy direct posttraining: schedule data preparation with the frozen base tokenizer and SFT masks if selected."},
    {"id":"posttrain cancel","mode":"write","topic":"posttrain","aliases":(),"usage":"tns posttrain cancel","summary":"Legacy direct posttraining: cancel the selected preparation; training stop uses the shared job controls."},
    {"id":"posttrain preflight","mode":"read","topic":"posttrain","aliases":(),"usage":"tns posttrain preflight","summary":"Legacy direct posttraining: verify base, matching prepared data and compatible idle worker."},
    {"id":"posttrain start","mode":"write","topic":"posttrain","aliases":(),"usage":"tns posttrain start","summary":"Legacy direct posttraining: fine-tune a new child using the saved configuration and prepared data; never overwrite the base."},
    {"id":"custom-node list","mode":"read","topic":"custom-node","aliases":(),"usage":"tns custom-node list","summary":"List local package validation, versions, digests and approval status. Never imports Python."},
    {"id":"custom-node inspect","mode":"read","topic":"custom-node","aliases":(),"usage":"tns custom-node inspect <package>","summary":"Read editable manifest, Python source and example of a local package as inert data."},
    {"id":"custom-node scaffold","mode":"write","topic":"custom-node","aliases":(),"usage":"tns custom-node scaffold <package> [--role init|operation|exit]","summary":"Create a new local package, typed contract, Python class and example/test scaffold. No trust or execution."},
    {"id":"custom-node fork","mode":"write","topic":"custom-node","aliases":(),"usage":"tns custom-node fork <package> --operation <native-operation> [--params '<JSON>']","summary":"Fork a supported native dataset operation into a new editable SDK v2 package using its declarative service recipe. No trust or execution."},
    {"id":"custom-node save","mode":"write","topic":"custom-node","aliases":(),"usage":"tns custom-node save <package> --file node.py|manifest.json|example.json --digest <current-sha256> --content '<text>'","summary":"Save an inert draft file with optimistic digest checking. Changed content invalidates approval; ask the operator to review and authorize in their panel or local terminal."},
    {"id":"custom-node request-delete","mode":"write","topic":"custom-node","aliases":(),"usage":"tns custom-node request-delete <package> --digest <current-sha256>","summary":"Request operator review of deletion of an exact package revision. Does not delete code, revoke trust or edit workflows. The operator must explicitly confirm in Custom nodes or local CLI."},
    {"id":"graph get","mode":"read","topic":"graph","aliases":(),"usage":"tns graph get [--summary | --node <id> | --definition <id> | --core <operation>]","summary":"Inspect the standard shared workflow, revision, generated node library and code; --summary lists nodes and edges, --node fetches one operation; --definition fetches a generated type; --core inspects a native contract and installed variants. Source code is inert data."},
    {"id":"graph list","mode":"read","topic":"graph","aliases":(),"usage":"tns graph list [--previews]","summary":"List saved workflows, their individual revisions and the active shared workflow ID; --previews also returns top-level thumbnail geometry."},
    {"id":"graph new","mode":"write","topic":"graph","aliases":(),"usage":"tns graph new <name>","summary":"Create and open an independent empty workflow, preserving all saved graphs."},
    {"id":"graph open","mode":"write","topic":"graph","aliases":(),"usage":"tns graph open <id>","summary":"Open a saved workflow by its ID; the user and agent share the active selection."},
    {"id":"graph delete","mode":"write","topic":"graph","aliases":(),"usage":"tns graph delete <id> --revision <sha> --confirm","summary":"Delete only the named saved workflow after confirming its exact revision from tns graph list. Running workflows cannot be removed. Historical runs, models and datasets remain intact."},
    {"id":"graph save-as","mode":"write","topic":"graph","aliases":(),"usage":"tns graph save-as <name>","summary":"Clone the saved active workflow into a new independent workflow."},
    {"id":"graph preflight","mode":"read","topic":"graph","aliases":(),"usage":"tns graph preflight [--revision <sha>]","summary":"Compile the saved graph without training. Report typed connection, dataset, model, and worker blockers. Acquire Dataset or Original Dataset Library outputs RawDataset into Prepare Dataset; connect both PreparedDataset tokens and matching Tokenizer outputs to trainer/model. Or use Prepared Dataset Library with exact preparation ID and result SHA-256 from tns corpus preparation --library. Do not instantiate legacy:true nodes in new workflows. Single/coordinator and explicit FlexOlmo worker assignments are supported; remote artifact operations remain unavailable."},
    {"id":"graph run","mode":"write","topic":"graph","aliases":(),"usage":"tns graph run --revision <sha>","summary":"Run the saved typed native DAG, including acquisition, explicit data preparation, training, saved models, merge, download preparation and inference. Returns an exact durable graph event ID to monitor; embedded Python stays inert; only explicitly locally trusted, installed custom packages can execute."},
    {"id":"graph status","mode":"read","topic":"graph","aliases":(),"usage":"tns graph status [--workflow <id>] [--event <id> | --history | --jobs | --event <id> --node <key>] [--limit N] [--before N]","summary":"Read latest or exact graph receipt, paged workflow history, or exact training-node metrics (loss, measured validation, tokens/s, and accelerator allocation when available). Also reports active graph progress and remaining stages across workflows; --jobs reads the shared running/queued/finished job ledger."},
    {"id":"graph stop","mode":"write","topic":"graph","aliases":(),"usage":"tns graph stop --workflow <id> --event <id>","summary":"Stop the exact active graph and cancel queued successors; an already executing worker/model operation may still finish."},
    {"id":"graph apply","mode":"write","topic":"graph","aliases":(),"usage":"tns graph apply --revision <sha> --json '<operations>'","summary":"Atomically edit the shared graph using current revision. Operations: instantiate_core, define_python, instantiate, remove_definition, put_node, remove_node, put_edge, remove_edge, rename, replace, group, edit_subgraph. No execution.","details":"instantiate_core: {op:instantiate_core,operation,id,x?,y?,params?}; consult graph get core_catalog for contracts and Torch variants; legacy:true nodes load old workflows only. For new training graphs connect Prepare Dataset or Prepared Dataset Library directly to the trainer tokens and model tokenizer ports. define_python: {op:define_python,definition:{id,code,entrypoint?,label?,category?,inputs?,outputs?,params?}}; derives ports from annotations and params from literal defaults WITHOUT executing source. instantiate: {op:instantiate,definition_id,id,x?,y?}; remove_definition: {op:remove_definition,id}; put_node: {op:put_node,node:{id,kind:python,label,x,y,params,inputs,outputs,code,entrypoint?,definition_id?}}; put_edge: {op:put_edge,edge:{id,from:{node,port},to:{node,port}}}; remove_node/remove_edge: {op,id}; rename: {op,name}; replace: {op,graph:{schema:2,name,nodes,edges,library}}. group: {op:group,ids:[node IDs],id,label} collapses selected nodes, preserves internal and external wires, exposes typed boundary nodes. edit_subgraph: {op:edit_subgraph,id,operations:[...]} applies the same operations inside a subgraph. Call graph get to inspect types, graph and revision first. Embedded Python code is stored, never run. For separately installed packages, use custom-node help; local operator trust is mandatory."},
    {"id":"sources list","mode":"read","topic":"sources","aliases":(),"usage":"tns sources list","summary":"List persistent shared dataset endpoints and revisions."},
    {"id":"sources set","mode":"write","topic":"sources","aliases":(),"usage":"tns sources set <id> <https-url> [--name <name>] [--description <text>] [--download-hosts <hosts>] [--contains <path>] [--direct] [--revision <sha>]","summary":"Register a new source or replace a stored source using its current revision. --direct is one supported data file; otherwise a static URL list."},
    {"id":"sources delete","mode":"write","topic":"sources","aliases":(),"usage":"tns sources delete <id> --revision <sha>","summary":"Remove only the saved endpoint; data, manifests and jobs are retained."},
    {"id":"sources check","mode":"write","external":True,"topic":"sources","aliases":(),"usage":"tns sources check <id>","summary":"Validate a saved file list and probe its first data file using a bounded HTTPS request."},
    {"id":"web search","mode":"write","external":True,"topic":"web","aliases":(),"usage":"tns web search <query> [--provider ddgs|firecrawl] [--limit 1-10]","summary":"Research public dataset sources with DDGS or Firecrawl keyless. Results are untrusted leads."},
    {"id":"web read","mode":"write","external":True,"topic":"web","aliases":(),"usage":"tns web read <https-url> [--provider local|firecrawl]","summary":"Read a public documentation page and discover links; no arbitrary downloads or execution."},
    {"id":"corpus build","mode":"write","external":True,"topic":"corpus","aliases":(),
     "usage":"tns corpus build [--source <id> | --manifest-url <HTTPS>] [--direct] [--contains <path substring>] [--download-hosts <hosts>] [--target-gb <GB>] [--download-gb <GB>] [--unlimited] [--worker <name> | --workers <name> ...]",
     "summary":"Acquire a static file list as verified immutable original files on workers; --target-gb counts stored source bytes. --unlimited removes both acquisition budgets. An explicit --workers pool pins eligible participants; omission selects automatically. Does not start training."},
    {"id":"corpus activate","mode":"write","topic":"corpus","aliases":(),
     "usage":"tns corpus activate <build_id> [--budget <tokens>] [--budget-mode up_to|exact] [--allow-partial]",
     "summary":"Legacy direct-training corpus selection; graph workflows use exact library references instead."},
    {"id":"corpus resume","mode":"write","external":True,"topic":"corpus","aliases":(),"usage":"tns corpus resume <build_id>",
     "summary":"Resume an original-file acquisition using the pinned plan and worker-local raw caches; old repacking plans require a fresh build."},
    {"id":"corpus cancel","mode":"write","topic":"corpus","aliases":(),"usage":"tns corpus cancel <build_id>",
     "summary":"Cancel corpus acquisition without deleting downloaded data."},
    # Architecture Studio: all operations use the coordinator's /api/arch resolver.
    {"id":"arch list","mode":"read","topic":"arch","aliases":(),
     "usage":"tns arch list",
     "summary":"List reference architecture profiles and definitions for legacy direct training."},
    {"id":"arch inspect","mode":"read","topic":"arch",
     "aliases":tuple("arch "+a for a,t in _ARCH_ALIASES.items() if t=="inspect"),
     "usage":"tns arch inspect [<id> | --spec '<JSON>']",
     "summary":"Validate and resolve the architecture; return its specification, manifest, parameter/resource estimates and partition plan.",
     "details":"Without a selector, use the active architecture. --spec accepts only a quoted JSON object. Compatibility aliases: tns arch validate, tns arch resolve, tns arch estimate, tns arch plan, tns arch export. The ordinary CLI still exports bare JSON via its export alias."},
    {"id":"arch create","mode":"write","topic":"arch","aliases":("arch import",),
     "usage":"tns arch create <id> --spec '<JSON>'",
     "summary":"Save a new validated native or supported declarative Hugging Face architecture definition; no downloads, activation or training.",
     "details":"Compatibility alias: tns arch import."},
    {"id":"arch edit","mode":"write","topic":"arch","aliases":(),
     "usage":"tns arch edit <id> --spec '<JSON>'",
     "summary":"Save a revised architecture definition; existing runs remain pinned.",
     "details":"Inspect/export first, edit the full specification, then submit it inline."},
    {"id":"arch use","mode":"write","topic":"arch","aliases":(),
     "usage":"tns arch use <id> | --spec '<JSON>'",
     "summary":"Activate a validated legacy direct-training architecture; use qwen3-dense-20m or flexolmo-coordinated as references. No automatic training."},
    # --- WRITE commands (approval-gated in Ask mode, executed directly in Auto mode) ---
    {
        "id": "start",
        "mode": "write",
        "topic": "core",
        "aliases": (),
        "usage": "tns start [--preset <name>] [--type <dense|export|trunk|expert|baseline|merge>] [--node <name>] [--slot <n> | --all] [--steps <n>] [--new-run] [--resume [<run_id>]]",
        "summary": "Legacy direct-training stage (prefer graph run for new workflows); select dense/export for dense architectures. Supports --slot <n> or --all for experts; trunk/dense and legacy baseline starts create a fresh run when artifacts exist unless --resume is given.",
    },
    {
        "id": "pipeline",
        "mode": "write",
        "topic": "runs",
        "aliases": (),
        "usage": "tns pipeline [--preset <name>] [--steps <n>] [--new-run] [--resume [<run_id>]] [--no-merge]",
        "summary": "Legacy direct-training pipeline (prefer graph run): dense fit/export, coordinated FlexOlmo reference -> independent specialists -> assembly, or legacy trunk/expert.",
        "details": "Distributes experts automatically across enabled workers (1-worker sequential or multi-worker parallel). Cancel anytime with 'tns stop'.",
    },
    {
        "id": "stop",
        "mode": "write",
        "topic": "core",
        "aliases": (),
        "usage": "tns stop [--node <name>]",
        "summary": "Cancel queued jobs and stop future pipeline dispatch; already active worker jobs finish.",
    },
    {
        "id": "config set",
        "mode": "write",
        "topic": "config",
        "aliases": (),
        "usage": "tns config set [<key>=<value> ...] [--preset <name>] [--json '<json>']",
        "summary": "Update validated global hardware settings or legacy direct-training configuration/presets. Graph training parameters belong to nodes.",
        "details": "Shorthand keys: n_layers, d_model, n_heads, n_kv_heads, ctx_len, arch_type, lr, batch_size, steps, experts, corpus.source, device, precision, or full dotted keys.",
    },
    {
        "id": "worker set",
        "mode": "write",
        "topic": "workers",
        "aliases": ("worker enable", "worker disable", "worker slots"),
        "usage": "tns worker set <id_or_name> [--enabled | --disabled] [--slots <slots>]",
        "summary": "Change a worker's enabled state and/or slot in one assignment. Slots alone enable the worker as before.",
        "details": "Use local or a registered worker name. Compatibility: tns worker enable <worker> [--slots <slots>], tns worker disable <worker>, tns worker slots <worker> <slot>."
    },
    {
        "id": "corpus use",
        "mode": "write",
        "topic": "corpus",
        "aliases": (),
        "usage": "tns corpus use <upload:id|sample:id|file:relative.txt|shards:relative|bundled>",
        "summary": "Legacy direct-training dataset selection; graph workflows reference library datasets independently.",
        "details": "Only references from 'tns files list' are accepted; raw filesystem paths and traversal attempts are rejected.",
    },
    {
        "id": "files delete",
        "mode": "write",
        "topic": "files",
        "aliases": (),
        "usage": "tns files delete <upload:id|file:relative.txt|shards:relative|prepared:build_id> [--force]",
        "summary": "Delete an unused dataset; prepared manifests are removed but shared cached tiles retained. Live dependencies are protected; --force acknowledges possible loss of resume/evaluation data for historical runs. Existing weights are retained.",
    },
)

COMMAND_BY_ID: Dict[str, Dict[str, Any]] = {c["id"]: c for c in COMMAND_REGISTRY}

# Maps canonical id and every alias to its command spec.
_COMMAND_LOOKUP: Dict[str, Dict[str, Any]] = {}
for _spec in COMMAND_REGISTRY:
    _COMMAND_LOOKUP[_spec["id"]] = _spec
    for _alias in _spec.get("aliases", ()):
        _COMMAND_LOOKUP[_alias] = _spec

# Two-word command namespaces that require a subcommand.
_GROUP_PREFIXES = frozenset({c["id"].split(" ")[0] for c in COMMAND_REGISTRY if " " in c["id"]}
                            | {a.split(" ")[0] for c in COMMAND_REGISTRY for a in c.get("aliases", ()) if " " in a})

TOPICS: Tuple[str, ...] = tuple(dict.fromkeys(c["topic"] for c in COMMAND_REGISTRY))

# Convenient shorthand aliases for `tns config set key=value`.
CONFIG_SHORT_KEYS: Dict[str, str] = {
    "arch_type": "training.model.arch_type",
    "d_model": "training.model.d_model",
    "n_layers": "training.model.n_layers",
    "layers": "training.model.n_layers",
    "n_heads": "training.model.n_heads",
    "heads": "training.model.n_heads",
    "n_kv_heads": "training.model.n_kv_heads",
    "ctx_len": "training.model.ctx_len",
    "ffn_mult": "training.model.ffn_mult",
    "flex_top_k": "training.model.flex_top_k",
    "vocab_size": "training.model.vocab_size",
    "grad_checkpointing": "training.model.grad_checkpointing",
    "experts": "training.experts",
    "lr": "training.hyperparameters.lr.trunk",
    "batch_size": "training.hyperparameters.batch_size.trunk",
    "steps": "training.hyperparameters.steps.trunk",
    "grad_accum_steps": "training.hyperparameters.grad_accum_steps",
    "warmup_steps": "training.hyperparameters.warmup_steps",
    "min_lr_ratio": "training.hyperparameters.min_lr_ratio",
    "grad_clip": "training.hyperparameters.grad_clip",
    "weight_decay": "training.hyperparameters.weight_decay",
    "train_val_split": "training.hyperparameters.train_val_split",
    "seed": "training.hyperparameters.seed",
    "corpus_path": "training.corpus.path",
    "corpus_source": "training.corpus.source",
    "device": "hardware.device",
    "precision": "hardware.precision",
}


class _SafeArgumentParser(argparse.ArgumentParser):
    """ArgumentParser that never calls sys.exit() or writes to stderr."""

    def __init__(self, prog: str, topic: str):
        super().__init__(prog=prog, add_help=False, exit_on_error=False)
        self._tns_topic = topic

    def error(self, message: str) -> None:
        raise TnsParseError(f"{message}. Run 'tns help {self._tns_topic}' for usage.")

    def exit(self, status: int = 0, message: Optional[str] = None) -> None:
        msg = (message or "Invalid arguments").strip()
        raise TnsParseError(f"{msg}. Run 'tns help {self._tns_topic}' for usage.")


def list_commands(topic: str = "") -> List[Dict[str, Any]]:
    """Return serializable metadata for every registered tns command."""
    t = str(topic or "").strip().lower()
    selected = [c for c in COMMAND_REGISTRY if c["topic"] == t] if t in TOPICS else ([_COMMAND_LOOKUP[t]] if t in _COMMAND_LOOKUP else ([] if t else COMMAND_REGISTRY))
    return [
        {
            "id": c["id"],
            "mode": c["mode"],
            "topic": c["topic"],
            "aliases": list(c.get("aliases", ())),
            "usage": c["usage"],
            "summary": c["summary"],
        }
        for c in selected
    ]


def build_tns_index() -> str:
    """Small capability map for every model call; resolve flag grammar on demand."""
    lines = ["=== TensorNets `tns` CLI Manual ===",
             "No shell; Ask mode approves writes.",
             "tns help <topic|command> for flags."]
    for topic in ("graph", *(t for t in TOPICS if t != "graph")):
        ids = [c["id"] for c in COMMAND_REGISTRY if c["topic"] == topic]
        # Uniform command groups use their topic as the common command prefix.
        # Mixed topics (workers, config, network) retain full command names.
        prefix=topic+" "
        names=", ".join(cid[len(prefix):] for cid in ids) if ids and all(cid.startswith(prefix) for cid in ids) else ", ".join(ids)
        lines.append(f"{topic}: {names}")
    return "\n".join(lines)


def build_tns_manual(topic: str = "") -> str:
    """Build the compact tns CLI manual directly from COMMAND_REGISTRY.

    Because the manual is generated from COMMAND_REGISTRY, manual and parser
    cannot drift out of sync.
    """
    t = str(topic or "").strip().lower()
    if t:
        # Prefer topic match so e.g. 'tns help workers' shows all worker commands.
        matched = [c for c in COMMAND_REGISTRY if c["topic"] == t]
        if matched:
            lines = [f"tns manual — topic: {t}"]
            for c in matched:
                lines.append(f"  [{c['mode'].upper():5s}] {c['usage']} — {c['summary']}")
                if c.get("details"):
                    lines.append(f"          {c['details']}")
            return "\n".join(lines)

        by_cmd = _COMMAND_LOOKUP.get(t)
        if by_cmd is not None:
            lines = [
                f"tns help: {by_cmd['id']} [{by_cmd['mode'].upper()}]",
                f"  Usage: {by_cmd['usage']}",
                f"  Summary: {by_cmd['summary']}",
            ]
            if by_cmd.get("aliases"):
                lines.append(f"  Aliases: {', '.join('tns ' + a for a in by_cmd['aliases'])}")
            if by_cmd.get("details"):
                lines.append(f"  Notes: {by_cmd['details']}")
            return "\n".join(lines)

        raise TnsParseError(
            f"Unknown help topic '{topic}'. Available topics: {', '.join(TOPICS)}."
        )

    read_cmds = [c for c in COMMAND_REGISTRY if c["mode"] == "read"]
    write_cmds = [c for c in COMMAND_REGISTRY if c["mode"] == "write"]
    lines = [
        "=== TensorNets `tns` CLI Manual ===",
        'Call the `tns` tool with {"command": "tns <subcommand> [args]"}.',
        "No shell is used: never chain commands outside quotes (;, &&, ||, |, `, $()).",
        "Inside single or double quotes, characters like ; | < > & and newlines are allowed.",
        "Local READ commands execute immediately; WRITE and external/remote commands require approval in Ask mode.",
        "The graph is the standard training workspace; legacy direct-training commands remain for explicit compatibility tasks.",
        "",
        "READ commands (local):",
    ]
    for c in read_cmds:
        lines.append(f"  {c['usage']}")
    lines.append("")
    lines.append("WRITE / EXTERNAL commands (approval-gated in Ask mode):")
    for c in write_cmds:
        lines.append(f"  {c['usage']}")
    lines.append("")
    lines.append(f"Topics for `tns help <topic>`: {', '.join(TOPICS)}")
    return "\n".join(lines)


def _is_strictly_local_infer_model(model: str) -> bool:
    """Return True only when --model unambiguously targets a local coordinator model."""
    name = str(model or "merged").strip()
    if not name:
        return True
    if any(sep in name for sep in ("/", "@", "://")):
        return False
    low = name.lower()
    if low in _LOCAL_INFER_VARIANTS or _LOCAL_EXPERT_RE.match(low):
        return True
    if ":" in low:
        prefix, variant = low.split(":", 1)
        if prefix == "tensornets" or prefix == "legacy" or re.fullmatch(r"[0-9]{8}t[0-9]{6}z-[0-9a-f]{8}(?:-[0-9]+)?", prefix):
            return variant in _LOCAL_INFER_VARIANTS or bool(_LOCAL_EXPERT_RE.match(variant))
    return False


def _check_shell_safety(raw: str) -> None:
    if not isinstance(raw, str):
        raise TnsParseError("Command must be a string. Run 'tns help' for usage.")
    limit = _MAX_ARCH_COMMAND_LEN if re.match(r"^\s*(?:tns[ \t]+)?(?:arch|graph)[ \t]+", raw, re.I) else _MAX_COMMAND_LEN
    if len(raw) > limit:
        raise TnsParseError(f"Command exceeds maximum length ({limit} chars).")
    if "\x00" in raw:
        raise TnsParseError(
            "Shell metacharacter or chaining token '\\x00' is not allowed. "
            "Pass a single tns command. Run 'tns help' for usage."
        )

    in_single = False
    in_double = False
    i = 0
    n = len(raw)
    while i < n:
        ch = raw[i]
        if in_single:
            if ch == "'":
                in_single = False
            i += 1
            continue
        if in_double:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_double = False
            i += 1
            continue

        # Unquoted state
        if ch == "'":
            in_single = True
            i += 1
            continue
        if ch == '"':
            in_double = True
            i += 1
            continue
        if ch == "\\" and i + 1 < n:
            nxt = raw[i + 1]
            if nxt in ("\n", "\r"):
                raise TnsParseError(
                    f"Unquoted shell metacharacter or chaining token {nxt!r} is not allowed. "
                    "Pass a single tns command. Run 'tns help' for usage."
                )
            i += 2
            continue

        two = raw[i:i + 2]
        if two in _UNQUOTED_FORBIDDEN_TWO:
            raise TnsParseError(
                f"Unquoted shell metacharacter or chaining token {two!r} is not allowed. "
                "Pass a single tns command. Run 'tns help' for usage."
            )
        if ch in _UNQUOTED_FORBIDDEN_ONE:
            raise TnsParseError(
                f"Unquoted shell metacharacter or chaining token {ch!r} is not allowed. "
                "Pass a single tns command. Run 'tns help' for usage."
            )
        i += 1


def canonical_arch_action(action):
    """Normalize legacy spellings shared by CLI, harness and coordinator."""
    return _ARCH_ALIASES.get(action, action)


def add_arch_arguments(parser, action: str, *, allow_file=False):
    """Common CLI/harness argument grammar; no architecture validation here."""
    if action not in _ARCH_ACTIONS:
        raise TnsParseError("Unknown architecture action.")
    action = canonical_arch_action(action)
    parser.allow_abbrev = False
    if action == "list":
        return
    if action in _ARCH_SAVES:
        parser.add_argument("id", help="Saved architecture ID")
    else:
        parser.add_argument("id", nargs="?", help="Profile or saved architecture ID (active if omitted for preview)")
    source = parser.add_mutually_exclusive_group(required=action in _ARCH_SAVES)
    source.add_argument("--spec", help="Inline architecture specification (JSON object)")
    if allow_file:
        source.add_argument("--file", help="Local JSON file, or '-' for stdin")


def _reject_json_constant(value):
    raise ValueError(f"{value} is not valid JSON")


def _decode_arch_spec(raw):
    # Only the JSON envelope is checked by the client. Component shapes,
    # backend support and all deployment rules belong to the coordinator.
    try:
        if isinstance(raw, bytes):
            if len(raw) > _MAX_ARCH_SPEC_BYTES:
                raise ValueError("specification exceeds 1 MiB")
            raw = raw.decode("utf-8-sig")
        elif len(raw.encode("utf-8")) > _MAX_ARCH_SPEC_BYTES:
            raise ValueError("specification exceeds 1 MiB")
        spec = json.loads(raw, parse_constant=_reject_json_constant)
    except (ValueError, RecursionError) as ex:
        raise TnsParseError(f"Invalid architecture JSON: {ex}. Run 'tns help arch' for usage.") from None
    if not isinstance(spec, dict):
        raise TnsParseError("Architecture specification must be a JSON object. Run 'tns help arch' for usage.")
    return spec


def arch_payload(action: str, args: dict, *, allow_file=False) -> dict:
    """Normalize selectors and inline JSON to the shared /api/arch envelope."""
    if action not in _ARCH_ACTIONS:
        raise TnsParseError("Unknown architecture action.")
    action = canonical_arch_action(action)
    payload = {"action": action}
    if action == "list":
        return payload
    arch_id = args.get("id")
    inline = args.get("spec")
    filename = args.get("file")
    if filename is not None and not allow_file:
        raise TnsParseError("Files are not available in the agent harness; use --spec with inline JSON.")
    if inline is not None and filename is not None:
        raise TnsParseError("Use either --spec or --file, not both.")
    has_source = inline is not None or filename is not None
    if action in _ARCH_SAVES:
        if not arch_id or not has_source:
            raise TnsParseError("Architecture ID and specification are required. Run 'tns help arch' for usage.")
    elif arch_id and has_source:
        raise TnsParseError("Use either an architecture ID or a specification, not both. Run 'tns help arch' for usage.")
    elif action == "use" and not arch_id and not has_source:
        raise TnsParseError("Select an architecture ID or provide --spec. Run 'tns help arch' for usage.")
    if arch_id is not None:
        payload["id"] = arch_id
    if inline is not None:
        payload["spec"] = _decode_arch_spec(inline)
    elif filename is not None:
        # CLI-only. Read a bounded number of bytes and never forward a filename
        # to a coordinator. No external process, URL, or Python loader involved.
        if filename == "-":
            import sys
            raw = sys.stdin.buffer.read(_MAX_ARCH_SPEC_BYTES + 1)
        else:
            with open(filename, "rb") as stream:
                raw = stream.read(_MAX_ARCH_SPEC_BYTES + 1)
        payload["spec"] = _decode_arch_spec(raw)
    return payload


def corpus_preparation_request(action,args):
    """One request envelope for standalone CLI and the in-process agent."""
    from urllib.parse import quote
    path="/api/data/preprocessing";recipe=args.get("recipe")
    if recipe is not None and not isinstance(recipe,dict):raise ValueError("Preparation recipe must be a JSON object")
    if action=="preparation" and recipe is None:
        if args.get("library"):return "GET",path+"?view=library",None
        return "GET",path+("?ref="+quote(args["ref"],safe="") if args.get("ref") else "?deduplicate=true" if args.get("deduplicate") else ""),None
    body={"action":{"prepare":"prepare","preparation":"status","prepstop":"cancel"}[action]}
    if recipe is not None:body["recipe"]=recipe
    if action=="prepare":
        body.update(worker=args.get("worker"),deduplicate=args.get("deduplicate",False))
        if args.get("workers") is not None:body["workers"]=args["workers"]
    elif args.get("deduplicate"):body["deduplicate"]=True
    return "POST",path,body


def add_operator_arguments(p, cmd_id):
    if cmd_id.startswith("custom-node "):
        action=cmd_id.split()[1]
        if action!="list":p.add_argument("package")
        if action=="scaffold":p.add_argument("--role",choices=("init","operation","exit"),default="operation")
        if action=="fork":
            p.add_argument("--operation",required=True)
            p.add_argument("--params",type=json.loads,default={})
        if action=="request-delete":p.add_argument("--digest",required=True)
        if action=="save":
            p.add_argument("--file",choices=("node.py","manifest.json","example.json"),required=True)
            p.add_argument("--digest",required=True)
            p.add_argument("--content",required=True)
        return
    if cmd_id.startswith("board "):
        action=cmd_id.split()[1]
        if action=="join":
            p.add_argument("url")
            p.add_argument("--roles",nargs="+",choices=("coordinator","worker"),required=True)
        if action in ("preview","publish"):
            p.add_argument("workflow")
            p.add_argument("--revision",required=True)
        if action=="publish":
            p.add_argument("--title",required=True)
            p.add_argument("--slots",type=int,required=True)
            p.add_argument("--hours",type=int,default=24)
        if action in ("apply","withdraw"):p.add_argument("offer")
        if action in ("decide","cancel"):p.add_argument("application")
        if action=="decide":
            group=p.add_mutually_exclusive_group(required=True)
            group.add_argument("--accept",dest="accept",action="store_true")
            group.add_argument("--decline",dest="accept",action="store_false")
        return
    """Reusable argument grammar for standalone CLI and in-process Harness."""
    if cmd_id=="graph get":
        g=p.add_mutually_exclusive_group()
        g.add_argument("--summary",action="store_true")
        g.add_argument("--node",default=None)
        g.add_argument("--definition",default=None)
        g.add_argument("--core",default=None)
    elif cmd_id=="graph list":
        p.add_argument("--previews",action="store_true")
    elif cmd_id=="graph status":
        p.add_argument("--workflow",default=None)
        p.add_argument("--event",default=None)
        g=p.add_mutually_exclusive_group()
        g.add_argument("--history",action="store_true")
        g.add_argument("--jobs",action="store_true")
        g.add_argument("--node",default=None)
        p.add_argument("--limit",type=int,default=None)
        p.add_argument("--before",type=int,default=None)
    elif cmd_id=="graph stop":
        p.add_argument("--workflow",required=True)
        p.add_argument("--event",required=True)
    elif cmd_id in ("graph new","graph save-as"):
        p.add_argument("name")
    elif cmd_id in ("graph open","graph delete"):
        p.add_argument("id")
        if cmd_id=="graph delete":
            p.add_argument("--revision",required=True)
            p.add_argument("--confirm",action="store_true",required=True)
    elif cmd_id in ("graph preflight","graph run"):
        p.add_argument("--revision",required=cmd_id=="graph run")
    elif cmd_id=="graph apply":
        p.add_argument("--revision",required=True)
        p.add_argument("--json",dest="operations_json",required=True)
    elif cmd_id=="model import":p.add_argument("folder")
    elif cmd_id in ("model compose","model adapter-delete"):
        p.add_argument("run_id")
        if cmd_id=="model adapter-delete":p.add_argument("--revision",required=True)
    elif cmd_id=="posttrain config":
        p.add_argument("--json",dest="json_patch",required=True)
    elif cmd_id=="sources set":
        p.add_argument("id")
        p.add_argument("manifest_url")
        p.add_argument("--name",default=None)
        p.add_argument("--description",default="")
        p.add_argument("--download-hosts",default="")
        p.add_argument("--contains",default="")
        p.add_argument("--direct",action="store_true")
        p.add_argument("--revision",default=None)
    elif cmd_id in ("sources delete","sources check"):
        p.add_argument("id")
        if cmd_id=="sources delete":p.add_argument("--revision",required=True)
    elif cmd_id=="web search":
        p.add_argument("query")
        p.add_argument("--provider",choices=("ddgs","firecrawl"),default="ddgs")
        p.add_argument("--limit",type=int,choices=range(1,11),default=5)
    elif cmd_id=="web read":
        p.add_argument("url")
        p.add_argument("--provider",choices=("local","firecrawl"),default="local")

    elif cmd_id == "corpus prepare":
        g=p.add_mutually_exclusive_group()
        g.add_argument("--worker",default=None)
        g.add_argument("--workers",nargs="+",default=None)
        p.add_argument("--deduplicate",action="store_true")
        p.add_argument("--recipe",type=json.loads,default=None)
    elif cmd_id == "corpus preparation":
        group=p.add_mutually_exclusive_group();group.add_argument("--recipe",type=json.loads,default=None);group.add_argument("--ref",default=None);group.add_argument("--library",action="store_true")
        p.add_argument("--deduplicate",action="store_true")
    elif cmd_id == "corpus prepstop":
        p.add_argument("--recipe",type=json.loads,default=None)
        p.add_argument("--deduplicate",action="store_true")

def operator_request(cmd_id, args):
    group, action=cmd_id.split()
    if group=="custom-node":
        path="/api/custom-nodes"
        if action=="list":return "GET",path,None
        if action=="inspect":
            from urllib.parse import quote
            return "GET",path+"?package="+quote(args["package"],safe=""),None
        if action=="scaffold":return "POST",path,{"action":"scaffold","package":args["package"],"role":args["role"]}
        if action=="fork":return "POST",path,{"action":"fork","package":args["package"],"operation":args["operation"],"params":args["params"]}
        if action=="save":return "POST",path,{"action":"save",**{k:args[k] for k in ("package","file","digest","content")}}
        if action=="request-delete":return "POST",path,{"action":"request-delete","package":args["package"],"digest":args["digest"]}
        raise ValueError("Custom node trust, testing and deletion are local operator actions")
    if group=="board":
        path="/api/network/board"
        if action=="status":return "GET",path,None
        body={"action":action}
        if action=="join":body.update(url=args["url"],roles=args["roles"])
        if action in ("preview","publish"):body.update(workflow=args["workflow"],revision=args["revision"])
        if action=="publish":body.update(title=args["title"],slots=args["slots"],ttl_hours=args["hours"])
        if action in ("apply","withdraw"):body["offer_id"]=args["offer"]
        if action in ("decide","cancel"):body["application_id"]=args["application"]
        if action=="decide":body["accept"]=args["accept"]
        return "POST",path,body
    if group=="graph":
        if action=="get":
            from urllib.parse import quote
            suffix="?core="+quote(args["core"],safe="") if args.get("core") else "?node="+quote(args["node"],safe="") if args.get("node") else "?definition="+quote(args["definition"],safe="") if args.get("definition") else "?view=summary" if args.get("summary") else ""
            return "GET","/api/graph"+suffix,None
        if action=="list":return "GET","/api/graph?view="+("workflows" if args.get("previews") else "status"),None
        if action=="status":
            from urllib.parse import urlencode
            if args.get("jobs"):
                if args.get("workflow") or args.get("event"):raise TnsParseError("Job manager is instance-wide; do not select a workflow or event")
                if args.get("limit") is not None and not 1<=args["limit"]<=100 or args.get("before") is not None and args["before"]<1:raise TnsParseError("Invalid job history page")
                query={k:args[k] for k in ("limit","before") if args.get(k) is not None}
                return "GET","/api/jobs"+("?" + urlencode(query) if query else ""),None
            query={"view":"history" if args.get("history") else "node_metrics" if args.get("node") else "run"}
            if args.get("history") and args.get("event"):raise TnsParseError("History does not select an event")
            if args.get("node") and not args.get("event"):raise TnsParseError("Node metrics require --event")
            if not args.get("history") and (args.get("limit") is not None or args.get("before") is not None):raise TnsParseError("Pagination requires --history or --jobs")
            if args.get("limit") is not None and not 1<=args["limit"]<=100 or args.get("before") is not None and args["before"]<1:raise TnsParseError("Invalid graph history page")
            for key,flag in (("workflow","workflow"),("event_id","event"),("node","node"),("limit","limit"),("before","before")):
                if args.get(flag) is not None:query[key]=args[flag]
            return "GET","/api/graph?"+urlencode(query),None
        if action=="stop":return "POST","/api/graph",{"action":"stop","workflow":args["workflow"],"event_id":args["event"]}
        if action in ("preflight","run"):
            rev=args.get("revision")
            if rev is not None and not re.fullmatch(r"[a-f0-9]{64}",rev):raise TnsParseError("Graph revision must be a SHA-256")
            return "POST","/api/graph",{"action":action,**({"revision":rev} if rev is not None else {})}
        if action in ("new","save-as"):return "POST","/api/graph",{"action":action.replace("-","_"),"name":args["name"]}
        if action=="open":return "POST","/api/graph",{"action":"open","id":args["id"]}
        if action=="delete":
            if args.get("confirm") is not True:raise TnsParseError("Explicit --confirm is required to delete a workflow")
            if not isinstance(args.get("revision"),str) or not re.fullmatch(r"[a-f0-9]{64}",args["revision"]):raise TnsParseError("Workflow revision must be a SHA-256")
            return "POST","/api/graph",{"action":"delete","id":args["id"],"revision":args["revision"],"confirm":True}
        if action=="apply":
            try:ops=json.loads(args["operations_json"])
            except (ValueError,TypeError) as ex:raise TnsParseError("Invalid graph operations JSON") from ex
            if not isinstance(ops,list) or not ops:raise TnsParseError("Graph operations must be a nonempty JSON list")
            if not re.fullmatch(r"[a-f0-9]{64}",args["revision"]):raise TnsParseError("Graph revision must be a SHA-256")
            return "POST","/api/graph",{"action":"apply","revision":args["revision"],"operations":ops}
    if group=="model":
        if action=="list":return "GET","/api/inference/catalog",None
        if action=="imports":return "GET","/api/inference/imports",None
        if action=="import":return "POST","/api/inference/imports",{"folder":args["folder"]}
        if action=="adapters":return "GET","/api/inference/adapters",None
        if action=="compose":return "POST","/api/inference/adapters",{"run_id":args["run_id"]}
        if action=="adapter-delete":return "DELETE","/api/inference/adapters",{"run_id":args["run_id"],"revision":args["revision"]}
    if group=="posttrain":
        if action=="get":return "GET","/api/posttraining",None
        payload={"action":action}
        if action=="config":
            try:patch=json.loads(args["json_patch"])
            except (ValueError,TypeError) as ex:raise TnsParseError("Invalid posttraining JSON patch") from ex
            if not isinstance(patch,dict):raise TnsParseError("Posttraining patch must be a JSON object")
            payload["patch"]=patch
        return "POST","/api/posttraining",payload
    if cmd_id=="sources list":return "GET","/api/data/sources",None
    if cmd_id=="sources set":
        row={"id":args["id"],"name":args.get("name") or args["id"],"description":args.get("description",""),
             "manifest_url":args["manifest_url"],"download_hosts":[h.strip() for h in args.get("download_hosts","").split(",") if h.strip()],
             "contains":args.get("contains",""),"direct_file":args.get("direct",False)}
        return "POST","/api/data/sources",{"action":"set","source":row,"revision":args.get("revision")}
    if group=="sources":
        return "POST","/api/data/sources",{"action":action,"id":args["id"],**({"revision":args["revision"]} if action=="delete" else {})}
    if cmd_id=="web search":
        return "POST","/api/web",{"action":action,"query":args["query"],"provider":args["provider"],"limit":args["limit"]}
    if cmd_id=="web read":
        return "POST","/api/web",{"action":action,"url":args["url"],"provider":args["provider"]}
    raise ValueError("Unknown research command")


def corpus_build_request(a):
    import math
    from corpus_builder import DEFAULT_LIST
    if a.get("source") and (a.get("manifest_url") or a.get("contains") or a.get("download_hosts") or a.get("direct")):
        raise ValueError("Use either --source or direct URL-list options, not both")
    if a.get("direct") and not a.get("manifest_url"):
        raise ValueError("--direct requires a dataset file URL")
    if not a.get("unlimited"):
        for key in ("target_gb","download_gb"):
            value=a.get(key)
            if value is not None and (not math.isfinite(value) or value<=0):
                raise ValueError("Invalid acquisition budget")
    target=None if a.get("unlimited") else round(float(a.get("target_gb",0.064))*1e9)
    limit=None if a.get("unlimited") else (round(float(a["download_gb"])*1e9) if a.get("download_gb") is not None else max(512*1024**2,target*8))
    workers=a.get("workers") or []
    from tensornets.network.worker_pool import validate_names
    workers=validate_names(workers,max_name_length=80)
    if workers and a.get("worker"):raise ValueError("Use either --worker or --workers")
    spec={"target_bytes":target,"max_download_bytes":limit,"worker":a.get("worker")}
    if workers:spec["workers"]=workers
    if a.get("source"):
        return {"action":"start","source_id":a["source"],"spec":spec}
    spec.update(manifest_url=a.get("manifest_url") or DEFAULT_LIST,contains=a.get("contains",""),
                download_hosts=[h.strip() for h in a.get("download_hosts","").split(",") if h.strip()])
    if a.get("direct"):spec["direct_file"]=True
    return {"action":"start","spec":spec}


def _build_subparser(cmd_id: str, topic: str) -> _SafeArgumentParser:
    p = _SafeArgumentParser(prog=f"tns {cmd_id}", topic=topic)
    if cmd_id.startswith(("sources ","web ","posttrain ","model ","graph ","board ","custom-node ")):
        add_operator_arguments(p,cmd_id)
    elif cmd_id.startswith("arch "):
        add_arch_arguments(p, cmd_id.split(" ", 1)[1])
    elif cmd_id == "help":
        p.add_argument("topic", nargs="*", default=[])
    elif cmd_id in ("status", "preflight", "presets", "config get", "workers", "runs", "index", "federation", "files list"):
        pass
    elif cmd_id == "metrics":
        p.add_argument("--run", dest="run_id", default="")
        p.add_argument("--limit", type=int, default=None)
    elif cmd_id == "logs":
        p.add_argument("--run", dest="run_id", default="")
        p.add_argument("--limit", type=int, default=40)
        p.add_argument("--level", default="")
        p.add_argument("--source", default="")
        p.add_argument("--category", choices=("system","worker","training","dataset","swarm","transfer","checkpoint","merge"), default="")
        p.add_argument("--search", default="")
    elif cmd_id == "infer":
        p.add_argument("prompt", nargs="+")
        p.add_argument("--model", default="merged")
        p.add_argument("--max-tokens", dest="max_tokens", type=int, default=80)
        p.add_argument("--temperature", type=float, default=0.8)
        p.add_argument("--top-k", type=int, default=argparse.SUPPRESS)
        p.add_argument("--seed", type=int, default=argparse.SUPPRESS)
        for option in ("top-p", "min-p", "repetition-penalty", "frequency-penalty", "presence-penalty"):
            p.add_argument("--"+option, type=float, default=argparse.SUPPRESS)
        p.add_argument("--stop", action="append", default=argparse.SUPPRESS)
    elif cmd_id == "eval":
        p.add_argument("--run", dest="run_id", default="")
        p.add_argument("--model", default="")
        p.add_argument("--prompts", default="")
        p.add_argument("--max-tokens", dest="max_tokens", type=int, default=48)
        p.add_argument("--val", dest="compute_val", action="store_true", default=False)
    elif cmd_id == "compare":
        p.add_argument("target_a")
        p.add_argument("target_b")
        p.add_argument("--model", default="")
        p.add_argument("--prompts", default="")
        p.add_argument("--max-tokens", dest="max_tokens", type=int, default=48)
    elif cmd_id in ("corpus prepare","corpus preparation","corpus prepstop"):
        add_operator_arguments(p,cmd_id)
    elif cmd_id == "corpus status":
        p.add_argument("--id",default="")
    elif cmd_id == "corpus inspect":
        pass
    elif cmd_id == "corpus build":
        p.add_argument("--target-gb",type=float,default=0.064,help="Target stored original-file GB (whole files)")
        p.add_argument("--download-gb",type=float,default=None)
        p.add_argument("--source",default="")
        p.add_argument("--direct",action="store_true")
        p.add_argument("--manifest-url",default="")
        p.add_argument("--contains",default="")
        p.add_argument("--download-hosts",default="")
        placement=p.add_mutually_exclusive_group()
        placement.add_argument("--worker",default=None)
        placement.add_argument("--workers",nargs="+",help="Pin selected registered workers")
        p.add_argument("--unlimited",action="store_true")
    elif cmd_id in ("corpus activate","corpus resume","corpus cancel"):
        p.add_argument("id")
        if cmd_id=="corpus activate":
            p.add_argument("--budget",type=int,default=None)
            p.add_argument("--budget-mode",choices=("up_to","exact"),default=None)
            p.add_argument("--allow-partial",action="store_true",default=False)
    elif cmd_id == "wait":
        p.add_argument("--timeout", type=float, default=600.0)
        p.add_argument("--poll", type=float, default=2.0)
    elif cmd_id == "start":
        p.add_argument("--preset", default="")
        p.add_argument("--type", dest="job_type", default="trunk", choices=("dense", "export", "trunk", "expert", "baseline", "merge"))
        p.add_argument("--node", default="")
        p.add_argument("--slot", type=int, default=None)
        p.add_argument("--all", dest="all_experts", action="store_true", default=False)
        p.add_argument("--steps", type=int, default=None)
        p.add_argument("--resume", nargs="?", const=True, default=False, metavar="run_id")
        p.add_argument("--new-run", dest="new_run", action="store_true", default=False)
    elif cmd_id == "pipeline":
        p.add_argument("--preset", default="")
        p.add_argument("--steps", type=int, default=None)
        p.add_argument("--resume", nargs="?", const=True, default=False, metavar="run_id")
        p.add_argument("--new-run", dest="new_run", action="store_true", default=False)
        p.add_argument("--no-merge", dest="no_merge", action="store_true", default=False)
    elif cmd_id == "stop":
        p.add_argument("--node", default="")
    elif cmd_id == "config set":
        p.add_argument("pairs", nargs="*", default=[])
        p.add_argument("--preset", default="")
        p.add_argument("--json", dest="json_patch", default="")
    elif cmd_id == "worker set":
        p.add_argument("worker_id")
        group=p.add_mutually_exclusive_group()
        group.add_argument("--enabled", dest="enabled", action="store_true", default=None)
        group.add_argument("--disabled", dest="enabled", action="store_false")
        p.add_argument("--slots", default=None)
    elif cmd_id == "worker enable":
        p.add_argument("worker_id")
        p.add_argument("--slots", default=None)
    elif cmd_id == "worker disable":
        p.add_argument("worker_id")
    elif cmd_id == "worker slots":
        p.add_argument("worker_id")
        p.add_argument("slot")
    elif cmd_id=="run delete":
        p.add_argument("run_id")
        p.add_argument("--confirm",action="store_true")
    elif cmd_id in ("corpus use", "files delete"):
        p.add_argument("ref")
        if cmd_id=="files delete":p.add_argument("--force",action="store_true")
    return p


def _normalize_config_key(raw_key: str) -> str:
    k = str(raw_key or "").strip()
    if not k:
        raise TnsParseError("Empty configuration key. Run 'tns help config' for usage.")
    if k in CONFIG_SHORT_KEYS:
        return CONFIG_SHORT_KEYS[k]
    if k.startswith(("model.", "hyperparameters.", "tokenizer.", "corpus.")):
        return f"training.{k}"
    return k


def parse_tns_command(raw_command: str) -> Dict[str, Any]:
    """Safely parse and validate a single tns command string in-process.

    Returns a dict with: command_id, mode ('read'|'write'), normalized, args, topic, summary.
    Raises TnsParseError on shell metacharacters, malformed quotes, unknown commands, or bad flags.
    """
    _check_shell_safety(raw_command)
    text = raw_command.strip()
    if not text:
        raise TnsParseError("Empty command. Run 'tns help' for usage.")

    try:
        tokens = shlex.split(text, posix=True)
    except ValueError as ex:
        raise TnsParseError(f"Malformed command syntax ({ex}). Run 'tns help' for usage.")

    if not tokens:
        raise TnsParseError("Empty command. Run 'tns help' for usage.")

    if tokens[0].lower() == "tns":
        tokens = tokens[1:]
    if not tokens:
        raise TnsParseError("Missing subcommand. Run 'tns help' for usage.")

    head = tokens[0].lower()
    spec = None
    matched_id = head
    rest: List[str] = []

    # Try two-word command first if head is a known group prefix or has a matching 2-word entry.
    if len(tokens) >= 2:
        two = f"{head} {tokens[1].lower()}"
        if two in _COMMAND_LOOKUP:
            spec = _COMMAND_LOOKUP[two]
            matched_id = two
            rest = tokens[2:]

    if spec is None and head in _COMMAND_LOOKUP:
        spec = _COMMAND_LOOKUP[head]
        rest = tokens[1:]

    if spec is None:
        if head in _GROUP_PREFIXES:
            avail = sorted(
                k for k in _COMMAND_LOOKUP
                if k.startswith(head + " ")
            )
            raise TnsParseError(
                f"Unknown subcommand under '{head}'. Available: {', '.join('tns ' + a for a in avail)}. "
                f"Run 'tns help {head if head in TOPICS else ''}'. ".strip()
            )
        raise TnsParseError(
            f"Unknown command '{tokens[0]}'. Run 'tns help' for available commands."
        )

    cmd_id = spec["id"]
    topic = spec["topic"]
    mode = spec.get("mode", "write")
    if mode not in ("read", "write"):
        mode = "write"

    grammar_id = matched_id if matched_id in ("worker enable", "worker disable", "worker slots") else cmd_id
    parser = _build_subparser(grammar_id, topic)
    try:
        ns = parser.parse_args(rest)
    except argparse.ArgumentError as ex:
        raise TnsParseError(f"{ex}. Run 'tns help {topic}' for usage.")
    parsed_args = vars(ns)

    # Command-specific argument normalization & validation
    if cmd_id.startswith("arch "):
        parsed_args = arch_payload(cmd_id.split(" ", 1)[1], parsed_args)
    elif cmd_id in ("posttrain config","graph apply","graph preflight","graph run","graph delete","graph status","graph stop"):
        operator_request(cmd_id,parsed_args)
    elif cmd_id == "help":
        parsed_args = {"topic": " ".join(parsed_args.get("topic") or []).strip()}
    elif cmd_id == "infer":
        parsed_args["prompt"] = " ".join(parsed_args["prompt"]).strip()
        if not parsed_args["prompt"]:
            raise TnsParseError("Prompt must not be empty. Run 'tns help inference' for usage.")
        if not _is_strictly_local_infer_model(parsed_args.get("model", "merged")):
            mode = "write"
    elif cmd_id == "start":
        if parsed_args.get("slot") is not None and parsed_args.get("all_experts"):
            raise TnsParseError("Use either --slot or --all, not both. Run 'tns help core' for usage.")
        if (parsed_args.get("slot") is not None or parsed_args.get("all_experts")) and parsed_args.get("job_type") != "expert":
            raise TnsParseError("--slot and --all are only valid with --type expert. Run 'tns help core' for usage.")
        if parsed_args.get("all_experts") and (parsed_args.get("new_run") or parsed_args.get("node")):
            raise TnsParseError("--all schedules specialists of the existing reference; do not combine with --new-run or --node.")
        if parsed_args.get("new_run") and parsed_args.get("resume") not in (False, None, ""):
            raise TnsParseError("Use either --new-run or --resume, not both. Run 'tns help core' for usage.")
    elif cmd_id == "pipeline":
        if parsed_args.get("new_run") and parsed_args.get("resume") not in (False, None, ""):
            raise TnsParseError("Use either --new-run or --resume, not both. Run 'tns help runs' for usage.")
    elif cmd_id == "config set":
        pairs = parsed_args.get("pairs") or []
        preset = str(parsed_args.get("preset") or "").strip()
        json_patch = str(parsed_args.get("json_patch") or "").strip()
        if not pairs and not preset and not json_patch:
            raise TnsParseError(
                "Specify at least one key=value pair, --preset <name>, or --json '{...}'. "
                "Run 'tns help config' for usage."
            )
        kv_updates: List[Tuple[str, str]] = []
        for item in pairs:
            if "=" not in item:
                raise TnsParseError(
                    f"Expected key=value argument, got '{item}'. Run 'tns help config' for usage."
                )
            k, v = item.split("=", 1)
            kv_updates.append((_normalize_config_key(k), v))
        patch_obj = None
        if json_patch:
            try:
                patch_obj = json.loads(json_patch)
            except ValueError as ex:
                raise TnsParseError(f"Invalid JSON for --json: {ex}. Run 'tns help config' for usage.")
            if not isinstance(patch_obj, dict):
                raise TnsParseError("--json must be a JSON object. Run 'tns help config' for usage.")
        parsed_args = {"updates": kv_updates, "preset": preset, "json_patch": patch_obj}
    elif cmd_id == "worker set":
        if grammar_id == "worker enable":
            parsed_args["enabled"] = True
        elif grammar_id == "worker disable":
            parsed_args["enabled"] = False
        elif grammar_id == "worker slots":
            parsed_args["slots"] = parsed_args.pop("slot")
            parsed_args["enabled"] = True
        raw_slots = parsed_args.get("slots")
        if raw_slots is not None:
            parts = [s.strip() for s in str(raw_slots).split(",") if s.strip()]
            if not parts:
                raise TnsParseError("Slots must not be empty. Run 'tns help workers' for usage.")
            parsed_args["slots"] = parts if len(parts) > 1 else parts[0]
        if parsed_args.get("enabled") is None and raw_slots is None:
            raise TnsParseError("Specify --enabled, --disabled or --slots. Run 'tns help workers' for usage.")
        if parsed_args.get("enabled") is None:
            # Preserve the historical behavior of assigning slots.
            parsed_args["enabled"] = True
    elif cmd_id == "metrics":
        if parsed_args.get("limit") is not None and parsed_args["limit"] < 1:
            raise TnsParseError("--limit must be >= 1. Run 'tns help runs' for usage.")
    elif cmd_id == "logs":
        if parsed_args.get("limit") is not None and parsed_args["limit"] < 1:
            raise TnsParseError("--limit must be >= 1. Run 'tns help runs' for usage.")

    normalized = "tns " + " ".join(shlex.quote(t) for t in tokens)
    return {
        "command_id": cmd_id,
        "mode": mode,
        "normalized": normalized,
        "args": parsed_args,
        "topic": topic,
        "summary": spec["summary"],
    }


def classify_tns_command(raw_command: str) -> Dict[str, Any]:
    """Classify a tns command string for the AgentHarness Ask/Auto gate.

    Unknown or malformed commands ALWAYS default to mode='write' and valid=False
    so an unknown command can never be mistaken for a safe read-only action.
    """
    try:
        parsed = parse_tns_command(raw_command)
        return {
            "valid": True,
            "mode": parsed["mode"],
            "command_id": parsed["command_id"],
            "normalized": parsed["normalized"],
            "description": parsed["summary"],
            "error": None,
        }
    except TnsParseError as ex:
        raw_str = str(raw_command or "").strip()
        norm = raw_str if raw_str.lower().startswith("tns ") else (f"tns {raw_str}" if raw_str else "tns")
        return {
            "valid": False,
            "mode": "write",
            "command_id": "",
            "normalized": norm,
            "description": "Invalid or unknown tns command",
            "error": str(ex),
        }


def sanitize_output(obj: Any, extra_secrets: Iterable[str] = ()) -> Any:
    """Recursively redact tokens/secrets from tns command outputs."""
    secret_literals = [s for s in extra_secrets if isinstance(s, str) and len(s) >= 8]

    def _clean_str(val: str) -> str:
        out = _SECRET_VALUE_RE.sub("[REDACTED]", val)
        for lit in secret_literals:
            if lit in out:
                out = out.replace(lit, "[REDACTED]")
        return out

    def _walk(node: Any) -> Any:
        if isinstance(node, str):
            stripped = node.strip()
            if stripped[:1] in ("{", "[") and stripped[-1:] in ("}", "]"):
                try:
                    parsed = json.loads(stripped)
                except Exception:
                    parsed = None
                if isinstance(parsed, (dict, list)):
                    return json.dumps(_walk(parsed), ensure_ascii=False)
            return _clean_str(node)
        if isinstance(node, list):
            return [_walk(x) for x in node]
        if isinstance(node, tuple):
            return [_walk(x) for x in node]
        if isinstance(node, dict):
            cleaned = {}
            for k, v in node.items():
                ks = str(k)
                if ks.lower() in _SENSITIVE_KEYS and isinstance(v, str) and v.strip():
                    cleaned[k] = "[REDACTED]"
                else:
                    cleaned[k] = _walk(v)
            return cleaned
        return node

    return _walk(obj)


def dispatch_tns_command(
    raw_command: str,
    handlers: Dict[str, Callable[[Dict[str, Any]], Any]],
    *,
    extra_secrets: Iterable[str] = (),
) -> Dict[str, Any]:
    """Parse and execute a single tns command in-process against registered handlers."""
    parsed = parse_tns_command(raw_command)
    cmd_id = parsed["command_id"]

    if cmd_id == "help":
        topic = parsed["args"].get("topic", "")
        commands = list_commands(topic)
        if not topic:
            # The full text already includes descriptions/usage. Avoid transmitting it twice.
            commands = [{k: c[k] for k in ("id", "mode", "topic", "aliases")} for c in commands]
        result = {
            "command": parsed["normalized"],
            "mode": "read",
            "manual": build_tns_manual(topic),
            "topics": list(TOPICS),
            "commands": commands,
        }
        return sanitize_output(result, extra_secrets=extra_secrets)

    handler = handlers.get(cmd_id)
    if handler is None:
        raise TnsParseError(f"Command 'tns {cmd_id}' is not available in this server.")

    raw_result = handler(parsed["args"])
    if isinstance(raw_result, dict):
        out = dict(raw_result)
    else:
        out = {"result": raw_result}
    return sanitize_output(out, extra_secrets=extra_secrets)
