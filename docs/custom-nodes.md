# Developing local custom nodes (SDK v2)

TensorNets has one typed pipeline graph, one operation registry and one
executor. A developer package can add a local operation without modifying the
core. This is an early extension API, not a general distributed PyTorch plugin
system. SDK v1 packages remain valid, with unchanged digests and approval. A workflow's embedded Python definitions are still inert.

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
SDK API 2 (v1 accepted), package slug, semantic version, label, category, role, typed port maps,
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

SDK v2 port types: `Text`, `Number`, `Integer`, `Boolean`, `Json`, custom
namespaced `Custom.*` types, verified `RawDataset`, `PreparedDataset`, `Tokenizer`
and `WorkerPool` references, and an optional `ExecutionContext` input.
Custom namespaced types carry bounded JSON; they do not dynamically serialize
Python objects. Native references are immutable IDs and canonical metadata,
not raw data copies or permission to write an artifact. Runtime verifies
prepared artifact identity and matching tokenizer hash. A custom node may
consume them, return exactly mapped input references, or call one supported
native service to obtain verified new references. `ExecutionContext` must resolve
to Coordinator placement. Core model/checkpoint/optimizer handles and live
Torch tensors are not yet interchangeable with custom values. Use standard Torch
computation internally, converting ordinary outputs to the declared JSON data types.

SDK v2 adds a mandatory declarative `planner`. For a scalar-only node use
`{"kind":"passthrough","outputs":{}}`. The mapping for a verified native output
must refer to a required input of the same type, e.g.:

```json
{
  "kind": "passthrough",
  "outputs": {"checked_data":"dataset", "checked_tokenizer":"tokenizer"}
}
```

The runtime rejects forged or altered reference values. The native trainer
traces passthrough wires to their original producer and requires the same
verified preparation for both tokens and tokenizer. SDK v1 is unchanged and
does not support native references. A reference-consuming/producing package
uses a real graph example instead of synthetic reference fixtures:

```json
{"mode":"graph","instructions":"Connect verified reference inputs and run the graph.","params":{}}
```

Parameters support JSON string, number, integer, boolean, array and object
defaults. Optional bounds apply to numeric parameters; declared choices constrain
values. At run time input and output types, required ports, parameter constraints
and exactly declared output keys are checked. Init nodes have no input ports;
operations require outputs; exit nodes may have outputs to support further DAG
connections. Values and example output are limited to 256 KiB. Public node IDs
include the package name and complete content SHA-256. A workflow references
that immutable ID, not arbitrary package source.

## Fork a native data node

Right-click a node in Graph and choose **Fork as Custom Node** where available.
Currently supported:

| Native operation | Shared trusted service |
| --- | --- |
| Prepare Dataset (`tns-prepare-data`) | Verified worker preparation |
| Dataset Library · Original (`tns-dataset`) | Exact raw dataset identity (only ref and allow_partial are active) |
| Dataset Library · Prepared (`tns-prepared-dataset`) | Verified prepared dataset and tokenizer identity |

The original graph node is unchanged. The studio offers **Export source ZIP**,
or the local launcher can export an exact digest with
`tns custom-node export my-prepare --digest REVIEWED_DIGEST --output my-prepare.zip`.
The ZIP contains every file in that bounded package snapshot, not application
state, trust authorization, datasets or weights outside it. Review its contents
before sharing, unpack under another instance’s `custom_nodes/` directory, and
review/authorize that same digest on the destination. There is no auto-install
or trust grant through import. This is portable source, not a standalone
executable Python training workflow.

Current active parameter values become
the new package defaults; inactive legacy original-library recipe fields are
not part of its fork. Other native nodes do not display the action.

```bash
tns custom-node fork my-prepare --operation tns-prepare-data --params '{"token_budget":4096}'
```

The generated package owns its schema, Python runtime code and declarative
planner. For example, the prepare service planner maps its `dataset` and
optional `pool` input ports, every native preparation recipe parameter and
its verified `tokens` and `tokenizer` output ports. You can rename exposed
parameters, map them to different keys, or change a mapping to a constant
such as `"token_budget":{"value":8192}`. The actual worker job uses this
validated recipe. The generated runtime uses
`context.call_service("prepare_dataset", service_inputs, recipe)`, drawing
the recipe from `context.planned_parameters`; it can add its own checks,
computation and scalar metadata before or after this call. Runtime must match
the declarative preflight request exactly (no silently switched recipes,
datasets or workers). It may invoke the service once. Changing code or
mapping invalidates trust. Preflight never imports package Python.

The same existing native preparation scheduler and verification routines run
the worker job; there is no duplicate tokenizer, worker or training engine,
and no plugin source is sent to workers. The Python itself runs on the
Coordinator. The generated `metadata` output for prepared products includes
actual counts per train/validation shard, total tokens, tokenizer hash, recipe,
and an explicit `document_boundaries.available=false` and `chunk_boundaries.available=false` flags. The existing
concatenated token shards do not persist document/chunk offsets, so no
boundaries are inferred or invented. Canonical reference contents are unchanged.

Run the graph example with real datasets/worker selection instead of the
scalar-only Run example button. The generated test scaffold can inspect a
completed real graph receipt. The project's integration test drives an actual
forked worker preparation, passes the canonical pair through an external
inspector, runs the native CPU trainer, exports Safetensors, and reuses the
prepared-library fork.

## Explicit operator trust and tests

Review the package's complete contents and its dependencies in a local
terminal/editor or the Development workspace. Click **Review & approve** in the panel, or run the compact terminal command and confirm the exact current revision:

```bash
tns approve my-node
tns custom-node test my-node
```

The panel review challenge expires and binds approval to the current digest; edits invalidate it. Only a holder of the panel operator token or a local terminal operator can approve; the agent transport cannot. `tns approve my-node --yes` is explicitly noninteractive for that one current package; `--sha256` remains available for pinned automation. `tns --json nodes` and `tns --json cn inspect my-node` return complete structured metadata.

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

The Agent can use `tns custom-node list`, `inspect`, `scaffold`, `fork`, and `save`
(the latter accepts only the three required editable files, with exact prior
digest). There is deliberately no trust-grant, revoke or arbitrary execution
command in its Harness. The UI can run the exact already-trusted example.
For reference packages the test command requires a real Graph, not synthetic fixtures. The ordinary launcher can explicitly revoke:

```bash
tns custom-node revoke my-node
```

A running invocation may already have launched; revocation blocks future
invocations, not a guaranteed rollback. A malformed or unapproved package is
not imported and is not offered for new graph nodes.

**Trust is powerful.** Approved code runs with TensorNets' OS-user rights.
The subprocess avoids ordinary import failures or exceptions crashing the
Coordinator and is bounded by a Python execution timeout (120 seconds; the pinned native service uses its own worker lifecycle); it is not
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

Custom Python is Coordinator-local, no general custom worker-training
job protocol. The shared preparation service can use existing workers. Trust does not sandbox dependencies, and the current package
version is not automatically synchronized across workers. Model/checkpoint artifact,
live tensor, tokenizer object and optimizer interchange and standalone executable
Python export of custom packages are future work. Workflow JSON preserves
references; moving to a different TensorNets instance requires independently
installing and trusting the exact corresponding package. No automatic plugin
download, package manager or dependency resolution is implemented.

## Delete a local package

In Custom nodes select the package and click **Delete package**. Review all affected saved workflows, then confirm. Their pinned nodes remain visible but cannot execute until replaced or an exact revision is reinstalled and approved. Models, training data and the inert contract history are not deleted. Deletion is blocked while a running or queued graph operation still needs the package, or an example is executing. Package or reference changes invalidate the review.

The terminal equivalent is `tns cn delete PACKAGE` (`--yes` explicitly confirms; `tns --json cn delete PACKAGE --yes` returns structured output). Start the local service first: the CLI needs the same live graph/job check as the panel. `tns custom-node request-delete PACKAGE --digest CURRENT_SHA` submits an operator review request only; the Agent cannot confirm it. All existing approvals for the deleted package are removed; reinstalling identical bytes requires a new approval.
