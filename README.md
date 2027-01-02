# TensorNets

<img align="right" src="assets/tensornets.svg" alt="TensorNets logo" width="120" height="120" />

**Python-first, agent-assisted model development and training on your own hardware.**
TensorNets combines a shared Python workspace, live PyTorch execution visualization (NodeTorch), local data and model libraries, hardware discovery, optional coordinator/worker networking, and an integrated agent.

<br clear="right" />

![Python source and the actual observed PyTorch module hierarchy from a synthetic test run](docs/screenshots/python-workspace.png)

Early proof of concept for Linux. NodeTorch is an observer of actual Python/PyTorch execution, **not** a graphical training language. The Python source is the only executable workflow.

## Quick start

Install on Linux in one command (review [install.sh](install.sh) first if you prefer):

```bash
curl -fsSL https://raw.githubusercontent.com/H5N3RG/TensorNets/main/install.sh | bash
```

The installer adds the CLI directory to supported user shell startup files (Bash, Zsh, Fish and POSIX shells), without duplicating entries. Open a new terminal after installation, or run the PATH command printed by the installer to use `tns` immediately in the current shell. Use `--no-path` to leave shell startup files unchanged.

Then start TensorNets and check its status:

```bash
tns start
tns status
```

The installer audits hardware and chooses an isolated compatible Python/PyTorch environment. Use `--backend cpu` for CPU, `--no-systemd` to avoid a user service, or `--help`. It does not install GPU drivers into the OS.

Open the panel URL displayed by the launcher (normally localhost port 8700) and enter the generated instance token. A bind address of `0.0.0.0` means all eligible interfaces, not an assurance of privacy. Do not expose the privileged panel to untrusted networks.

```bash
tns update --check
tns update    # finish active jobs first
tns doctor
```

Model files, training data and user configuration are not deleted by the Python-first redesign. Old graph JSON is not an executable format in this release. The old node catalog, graph editor, export compiler and custom-node SDK have been removed from the application.

## Python workflows and NodeTorch

1. Open **Graph**. The **Python editor** and **Workflows** subitems slide in from the sidebar; the first project contains an ordinary tiny PyTorch synthetic-data example. Create projects, add/edit Python files and keep `main.py` as the entry point. Workflows show previews of their latest observed module graph, never a fabricated graph before execution.
2. **Preflight** compiles Python syntax without running it. It cannot certify arbitrary Python's dependencies, training semantics or device memory requirements.
3. **Run** requests execution of the exact source revision. Review the full source, then explicitly approve or decline it. An agent cannot approve its own code.
4. The subprocess runs the actual source with the installation's Python/PyTorch environment. The viewport shows called modules, parameter counts, tensor shapes and gradient metadata, and sampled real eager operators with observed tensor-object dependencies. Drag cards to arrange the view, pan or scroll to zoom, and use Fit or the minimap to locate the graph. Compact cards open a detail inspector; expanded cards show their contents inline. Dashed module containment edges are distinct from solid observed operator dependencies.
5. The canvas-local **Jobs** and metrics controls show the shared execution ledger, Python-run outputs and actual reported scalar curves. The console remains independently available. A zero exit code is not a model-quality verdict.

### Bidirectional source editing

Switch the Graph view selector to **Python source** to browse the saved project's actual calls, assignments and function defaults, even before execution. Select a file or filter by expression name (for example AdamW). Open or expand its node to edit an explicit Python expression such as the learning rate, callable, configuration value or function default. **Apply** shows the old and new expression before saving. The Python editor and agent see the resulting ordinary .py file; saving changes there updates the source projection in turn.

The runtime **Modules** and **Operators** views retain observed execution. When a module registration can be traced to its exact construction call in the reviewed source, its constructor fields are editable directly in the observed node; actual initializer signatures supply positional names where available. Other recorded calls can lead to the invoking expression, but that is not necessarily the internal operator's implementation or parameter definition. Old executions stay unchanged and source bindings from an earlier revision are not editable.

No graph DSL, mandatory template, or inverse of arbitrary runtime behavior is introduced. NodeTorch parses Python without running it, patches only the identified expression in the original file, checks the resulting syntax and AST, and rejects stale revisions. Dashed edges in the source view represent lexical nesting, not predicted execution order. Dynamic expressions remain ordinary Python; ambiguous, hidden, generated or external code can be inspected where available or edited in the full Python editor. Graph edits are saved for the next explicitly approved run, never silently applied to a running process. Long expressions, additional arguments and structural rewiring are handled in the Python editor rather than constrained by a node schema.

The observer uses forward hooks and a bounded sampled eager Torch dispatch trace. Module containment and observed tensor-object edges are distinct views; no missing edge is fabricated. A functional operator that is not exposed as a Python module can still appear in the sampled operator view. Compiled kernels, other threads and device-specific operations may be opaque. Operator wall times are host dispatch times, not synchronized GPU timings. The optional helper `nodetorch.metric(step=..., loss=...)` reports scalar measurements without defining a training contract.

Examples:
- [Synthetic PyTorch example](samples/python_workflow.py): verifies execution and observation, not language-model quality.
- [Qwen3 pretraining example](samples/python_qwen_pretrain.py): ordinary Transformers, BPE, optimizer, true forward/backward steps, held-out loss, standard Safetensors export. Specify a real corpus and realistic budget for meaningful results.

Scripts receive `TNS_DATA_ROOT`, `TNS_OUTPUT_DIR`, and `TNS_MODEL_IMPORTS` paths. They can otherwise use normal Python, PyTorch, Transformers, or installed packages. The original source files can be exported as a ZIP; no translation is needed.

**Trust boundary:** Approved scripts run locally with the TensorNets process's OS-user permissions. They are NOT security-sandboxed and can read/write files or use network access. Only approve code you understand and trust. NodeTorch does not implement remote arbitrary-code execution. Direct worker training/preparation services are still available separately, and the optional broker board only coordinates participants; it does not dispatch Python. Automatic distributed Python scheduling, arbitrary-modality Gallery import and whole-program tracing are not implemented.

## CLI and agent

```bash
tns workflow list
tns workflow get --json
tns workflow new "Experiment"
tns workflow save --file main.py --source 'import torch; print(torch.rand(2))'
tns workflow preflight
tns workflow run
tns workflow status
tns workflow approve EVENT_ID
tns workflow trace EVENT_ID
tns workflow stop EVENT_ID
tns jobs
tns models
tns datasets
```

The human CLI resolves the active revision for convenience; agent save/run commands require exact source revisions. An agent can create and edit programs, inspect status, request execution, and resume after subscribed terminal events. Operator approval remains mandatory even in agent Auto mode. Machine output is JSON; use `tns --light …` for compact terminal summaries.

The existing native training, posttraining, corpus and model services remain accessible for explicitly requested native jobs. The Python workspace does not translate code into those jobs or invent worker assignments. Use `tns help` in the agent tool for the current command registry and `tns --help` in the terminal.

## Training data and models

**Training data** provides the existing local file library, public file-list sources, resumable downloads, distributed acquisition and explicit tokenizer/preparation recipes. Dataset preparation is optional and separate from running Python. The data library exposes exact references; source scripts can use their own data readers and tokenizers.

**Model Gallery** manages the existing local TNS model artifacts, supported external text-only Qwen3 Safetensors imports, supported LoRA composition and inference. Standard Transformers models can be staged in a new directory under `TNS_MODEL_IMPORTS` and explicitly imported. Arbitrary output artifacts remain in the exact Python execution's output directory; not every model family is supported by the Gallery.

The optional authenticated inference API uses the existing OpenAI-compatible routes for supported catalog models.

## Network and decentralization

The Coordinator, Worker and Broker roles are separately configurable. Existing direct connections, peer approval, worker hardware reports, native training jobs, corpus acquisition and prepared token distribution are retained. The Python workspace runs on the Coordinator in this version. Worker connections alone never authorize execution of source from another machine.

The opt-in Broker board can advertise a source revision and coordination offer. Resource requirements for arbitrary Python are not inferred from syntax. Participation and application approvals do not grant direct access, code execution or upload permissions.

## Development

Use a compatible environment with the appropriate Torch wheel, then install `requirements.txt`. For the independent observer no TensorNets server or graph registry is required:

```bash
python nodetorch_runner.py samples/python_workflow.py trace.json
python -m pytest tests/test_python_workflows.py
```

See [architecture and contracts](docs/ARCHITECTURE.md) for the execution boundary, trace semantics and preserved services.
