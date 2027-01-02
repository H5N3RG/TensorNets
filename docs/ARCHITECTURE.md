# Architecture and execution boundaries

## Source-first design

Python is the executable workflow. A project consists of ordinary .py files
with a main.py entry point. Project selection and names are persistent metadata,
not model architecture or execution contracts. A SHA-256 over the source-file
map identifies the exact revision. Preflight compiles Python syntax only.
No graph compiler, typed port registry, custom node manifest or secondary
executable representation of Python is part of the execution path.

```
Python source editor / Agent / CLI / source-bound visual fields
                  │ authenticated revisioned file operations
                  ▼
        server_workflows.py
        request → exact immutable source snapshot → operator approval
                  │
                  ▼
        local Python subprocess (nodetorch_runner.py)
        actual editable Python code, imports, Torch, Transformers…
                  │
        nodetorch.py observational hooks / sampled dispatch
                  ▼
        trace snapshots → browser viewport / verified source links
        process exit → durable job event → jobs / agent wake
```

The runner uses the installation's Python interpreter. It runs the actual
entrypoint with runpy, not a second training engine. Trace capture starts before
the entrypoint imports and stops when execution ends. A small optional
`metric(**numeric_values)` API reports measured scalar metrics. The runner
does not force any model family, optimizer, scheduler or training objective.

Observation distinguishes module containment from concrete observed
producer/consumer references: forward hooks track called modules, direct
parameters and tensor shapes; a bounded eager dispatcher sample records
operator names, input/output metadata and actual dependencies between
observed tensor objects. Parameter gradient hooks record metadata without
altering gradient values. A snapshot is an observation, not an executable
representation of Python. The full-bleed Graph workspace is a visual projection: its movable cards, pan/zoom, minimap and observed workflow previews are local presentation state, never execution inputs. Python source lives in the sidebar editor and can be changed through explicit source-bound visual fields. It does not claim complete tracing of arbitrary
Python, compiled kernels, concurrent threads, unobserved aliases or other
processes. Host wall timing is not GPU execution time. No tensor values,
activations, model weights or dataset contents are sent in the trace by default.

## Source projection and round-trip editing

`nodetorch_source.py` projects standard Python AST call expressions,
assignments and function defaults. It does not import, evaluate or execute
the project. The source view presents lexical nesting, never fabricated
runtime edges. Each field identifies an expression by an AST source span
within one SHA-256 source revision and one project file. Fields contain the
original expression text, including dynamic expressions; the renderer never
claims a runtime value is an independently editable configuration variable.

The reverse mapping re-resolves the node and field against the saved source
using the same project revision, checks the old expression, splices its
UTF-8 byte range, parses and compiles the result, and compares the entire AST
against the intended single-expression substitution. Parentheses are added
only if needed to preserve the surrounding AST. Bytes outside the replaced
expression, including comments and formatting, are not regenerated. An exact
revision mismatch, ambiguous or invalid expression edit is rejected.
This is source synchronization, not code execution. The existing editor,
CLI and agent continue to operate on the same plain Python files.

The runtime observer associates sampled Python invocation positions using
CPython bytecode source positions and exact call spans. PyTorch module
registration hooks also recover direct constructor call locations where
available; a module's Python initializer can provide positional argument
names. Links identify the original file and content digest and are only
writable against the same project revision. Indirect invocations are labeled
as such, and inaccessible constructor origins are not invented. This is
best-effort provenance, not full Python tracing, and does not instrument
foreign threads, compiled graphs or arbitrary dynamically generated code.
The immutable running source snapshot is never modified. The new revision
must undergo the normal explicit execution review.

## Operator trust

Arbitrary Python execution is privileged. Only authenticated local operator
approval via the distinct approval route authorizes the exact pending source
revision. The embedded agent can write source and request execution but its
internal tool transport cannot approve that route. Revisions are rechecked
before launch; edits invalidate queued review. Approval is not a sandbox
and does not prove a physical human's identity. Trusted code has the OS-user
permissions of the TensorNets process. Credential-like environment variables
are not inherited by default, but approved code can still access that user's
files, network and installed programs. Remote worker membership is not
authorization to run third-party Python.

Execution has a durable event ID; requested jobs wait for review, terminal
receipts reflect process exit, decline, failure or cancellation. A stop
targets the exact process group; it cannot roll back files already written.
The agent job-wake mechanism subscribes to exact events and reads the
observed metric summary after completion. No universal quality threshold or
automatic continuation beyond the user's budget is implied.

## Storage

| Location | Role |
|---|---|
| .tensornets/python-workflows/projects/ | ordinary Python project directories |
| .tensornets/python-workflows/projects.json | active project and names |
| .tensornets/python-workflows/executions/ | exact source snapshots, trace, output per event |
| run/agent_job_events.sqlite3 | durable lifecycle receipts |
| training_data/ | managed corpus library and data products |
| run/ | native training/model artifacts and metadata |
| model_imports/ | explicit compatible model import staging |

The previous graph JSON and custom node directories are not required or read
for the new execution path. Updates do not delete user models or data.

## Preserved TensorNets services

The local/federated Coordinator and worker job services, hardware discovery,
data acquisition and preparation, native model train/posttrain operations,
checkpoint validation, compatible model imports, Model Gallery inference,
provider settings and log streaming remain distinct services. Python scripts
can use conventional installed ML libraries, ordinary files or explicit
services, rather than a hardcoded node catalog. The initial Python runner is
local to the Coordinator; arbitrary remote source execution and automatic
distributed resource allocation are not implemented.

Network role permissions and peer approval remain separate from code
execution. The broker bulletin board advertises source revision and
coordination intent only; requirements for arbitrary code are not inferred
from syntax. Board applications do not establish worker reliability or
automatically launch jobs.

## Primary code

- nodetorch.py / nodetorch_runner.py: independent PyTorch observer and entrypoint.
- server_workflows.py: Python file revision store, approval, subprocess and trace API.
- nodetorch_source.py: inert Python expression projection, exact source spans and checked reverse patching.
- assets/nodetorch.js / nodetorch.css: source editor, editable projection and runtime observations.
- agent_tns.py / server_agent.py / agent_job_wake.py: shared tool grammar,
  operator boundary and exact durable event feedback.
- server_training.py / server_posttraining.py / torch_optim.py / node.py:
  retained native worker training services, independent of the Python UI.
- server_data.py / server_corpus.py / server_preprocessing.py:
  data services and worker acquisition/preparation.
- job_events.py / job_reports.py / server_jobs.py: durable receipts,
  measured report summaries and common job ledger.
