# Developing local custom nodes (SDK v1)

TensorNets has one typed pipeline graph, one operation registry and one
executor. A developer package can add a local operation without modifying the
core. This is an early extension API, not a general distributed PyTorch plugin
system. A workflow's embedded Python definitions are still inert.

## Create and edit

Use the Custom nodes workspace or the local launcher:

```bash
tns custom-node scaffold my-node --role operation
tns custom-node inspect my-node
```

Choose `init` for a source, `operation` for an intermediate operation or
`exit` for a terminal-capable node. The generated source produces a small
PyTorch mean (source) or numerical transform (operation/output). The scaffold
contains:

```text
custom_nodes/my-node/
  manifest.json     # mandatory versioned contract
  node.py           # mandatory class Node(TNSNode)
  example.json      # mandatory example input/params/expected output
  requirements.txt  # manual dependency notes
  tests/test_node.py
```

Edit files with your local IDE or with the panel's Python, manifest and example
file selector and save/validation controls. Additional root-relative helper
source files may be imported by the trusted class at execution time. One
package defines one operation. Normal application update/sync does not copy
or prune `custom_nodes/`. Do not store credentials in source or manifests.

The scaffold is concrete and self-contained. The mandatory manifest identifies
SDK API 1, package slug, semantic version, label, category, role, typed port maps,
optional inputs, parameter types/defaults/optional numeric bounds or choices,
and required installed Python distribution names. Discovery checks syntax,
schema and example shape without importing code or installing dependencies.
Package files are bounded (4 MiB, 128 files, maximum 64 discovered packages).
Only ordinary files are accepted; symlinks are rejected. Git/cache/compiled
bytecode directories/files are not copied into the execution snapshot.

## Contract

```python
from tensornets.extensions.sdk import TNSNode, NodeContext

class Node(TNSNode):
    def execute(self, context: NodeContext, inputs: dict, params: dict) -> dict:
        return {"result": inputs["value"] * params["factor"]}
```

SDK v1 port types: `Text`, `Number`, `Integer`, `Boolean`, `Json`, custom
namespaced `Custom.*` types and an optional `ExecutionContext` input. Custom
types match exact wire names and carry bounded JSON; they do not dynamically
serialize Python objects. `ExecutionContext` must resolve to Coordinator
placement. Core model/checkpoint/data/optimizer handles and live Torch tensors
are not interchangeable with custom values. Use standard Torch computation
internally, converting outputs to the declared JSON data types; don't return
pickles or model objects. Model lifecycle and verified artifact construction
remain the responsibility of native operations.

Parameters support JSON string, number, integer, boolean, array and object
defaults. Optional bounds apply to numeric parameters; declared choices constrain
values. At run time input and output types, required ports, parameter constraints
and exactly declared output keys are checked. Init nodes have no input ports;
operations require outputs; exit nodes may have outputs to support further DAG
connections. Values and example output are limited to 256 KiB. Public node IDs
include the package name and complete content SHA-256. A workflow references
that immutable ID, not arbitrary package source.

## Explicit local trust and tests

Review the package's complete contents and its dependencies in a local
terminal/editor. Only after you are satisfied, copy the exact digest from
`tns custom-node inspect` or the workspace and run:

```bash
tns custom-node trust my-node --sha256 REVIEWED_DIGEST
tns custom-node test my-node
```

No automatic dependency installation; the requirements are documentation.
Additional Python dependencies must be consciously installed in your managed
application environment. Runtime environment replacement may require reinstalling
them. The test command runs the actual example via the same isolated subprocess
used by Graph and checks the declared expected outputs. The scaffold's optional
pytest test can also be run explicitly in a reviewed local package.

Trusted compatible packages appear in the existing Graph Node library after
refresh; add the operation normally and connect compatible ports. Preflight
rejects stale/revoked/absent packages, missing dependencies, invalid parameters
and unsupported placement. A saved graph with a previously discovered revision
can still open after package changes, using its inert archived port contract.
The old operation is hidden from the creation palette. Re-authorize changed
packages locally and replace the old operation in the graph intentionally;
an old workflow is never silently rebound to new code.

The Agent can use `tns custom-node list`, `inspect`, `scaffold`, and `save`
(the latter accepts only the three required editable files, with exact prior
digest). There is deliberately no trust-grant, revoke or arbitrary execution
command in its Harness. The UI can run the exact already-trusted example.
The ordinary launcher can explicitly revoke:

```bash
tns custom-node revoke my-node
```

A running invocation may already have launched; revocation blocks future
invocations, not a guaranteed rollback. A malformed or unapproved package is
not imported and is not offered for new graph nodes.

**Trust is powerful.** Approved code runs with TensorNets' OS-user rights.
The subprocess avoids ordinary import failures or exceptions crashing the
Coordinator and is bounded by an execution timeout (120 seconds); it is not
a security sandbox. A malicious trusted package could access local files,
network, models or credentials accessible to that user, or spawn processes.
Do not trust packages or dependencies unless you reviewed and trust them.
An imported workflow cannot install, authorize or automatically execute
arbitrary embedded Python. Native graph preflight and runtime recheck exact
content identity and local trust. No plugin code is transferred to workers.

## Example: native inference followed by an external Torch node

The tracked [text-count package](../samples/custom_nodes/text-count) can be
copied from a reviewed checkout or installed samples directory into your
instance's own `custom_nodes/text-count/`. Inspect and authorize its digest.
Run the package example, then create a graph:

```text
Load Saved Model → Inference Playground (Text output) → UTF-8 byte count
```

Select a compatible already-saved model and configure the native inference
node. The external package consumes the actual continuation, computes the
UTF-8 byte count using PyTorch and returns the Integer result. It appears in
the same execution receipts and node progress area as native operations.
The automated integration test publishes a small real local model and
exercises this entire graph.

## Boundaries for this release

Local Coordinator only, no remote distribution or general custom training
job protocol. Trust does not sandbox dependencies, and the current package
version is not automatically synchronized across workers. Model artifact,
tensor, tokenizer and optimizer object interchange and standalone executable
Python export of custom packages are future work. Workflow JSON preserves
references; moving to a different TensorNets instance requires independently
installing and trusting the exact corresponding package. No automatic plugin
download, package manager or dependency resolution is implemented.
