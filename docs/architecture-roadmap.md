# Roadmap and design questions

This is a forward-looking document. It separates architectural goals from
the [implemented contracts](ARCHITECTURE.md). It is not a release schedule,
performance promise or claim that all proposed operations already exist.

## Direction

TensorNets began with a custom trunk/expert experiment and a conventional
training dashboard. The main direction has changed: a graph-first workspace
over established PyTorch/Transformers model implementations, with typed
reusable operations, explicit asset preparation, independent network roles
and a common operator/agent interface.

Today the Graph can execute registered causal-language-model operations,
including dense training, verified compatible checkpoint resume,
posttraining and independent FlexOlmo expert training/assembly. The data
library and Model Gallery own original/prepared data and model artifacts.
Legacy interfaces and old artifact readers are compatibility paths, not
preferred ways to design new workflows.

Future work should extend these contracts rather than adding unrelated UX
silos or forcing the user into a single hardcoded model topology.

## Priorities

### Graph capability and portability

- Extend the native node registry through typed operation contracts and
  coherent parameter categories instead of introducing redundant nodes.
- Improve preflight, node placement, runtime diagnostics and executable
  standalone exports for more operation combinations.
- Expand the local, digest-authorized SDK v2 reference/service contracts beyond
  raw/prepared dataset and tokenizer handles. Extend reviewed dependency
  environments and worker compatibility; make other native operations
  forkable only once their real canonical services exist.
  Embedded Python remains design-only; the current local process boundary
  is not a security sandbox.
- Preserve the same workflow representation across editor, agent and runtime,
  including revision conflicts, subgraphs and reproducible export.

### Model families and the asset library

- Extend model metadata and adapter contracts for additional architecture
  families; separate task/modality from serialization, quantization and
  provenance.
- Add supported image, audio and multimodal model families and diffusion
  training/inference only with appropriate data and execution operations.
- Broaden compatible import/export, quantization and deployment with explicit
  validation and backend support; a filename extension alone does not
  determine architecture, runtime compatibility or training readiness.
- Keep full optimizer/RNG checkpoints distinct from portable weight-only
  exports. Improve artifact provenance and storage deduplication where
  measurements justify it.

### Distributed training and trust

- Benchmark real heterogeneous workers, transfer times, memory usage and
  failure recovery with reproducible data and equivalent model configurations.
  A completed system test does not establish downstream model quality.
- Compare established independent-expert methods to dense distributed
  strategies such as periodic Local-SGD/DiLoCo, and tightly coupled
  DDP/FSDP/pipeline methods where networking permits. They solve different
  problems and need distinct verified algorithms, not one generic merge.
- Keep the optional Broker discovery board separate from actual scheduling and
  execution. A board acceptance is a contact decision, not a compute receipt.
- Design independently verifiable execution receipts and explicit
  reliability semantics before considering signed attestations. A future
  certificate must bind issuer, member key, evidence, scope, validity and
  revocation. No reliable execution score or signed certificate is present
  today; self-reported hardware and board application status are not proof.
- Preserve locally controlled authorization and avoid unsolicited public
  compute offers, dataset exposure or automatic trust expansion.

### Data and deployment

- Validate source mirrors, dataset licenses and large resumable acquisitions
  in real installations, not only simulated endpoints. Keep data budgets
  configurable, including explicitly unbounded acquisition.
- Reuse original bytes and immutable preparation recipes; avoid duplicating
  data unnecessarily or implicitly preprocessing on every training start.
- Improve actual device support via hardware-specific training tests, not
  merely detecting a driver or reporting a configured backend.
- After the first network-package migration, move other cohesive domains
  incrementally. Retain the package-independent updater and verify direct
  old-install recovery before deleting or moving active entrypoints. Do not
  move persistent user data as part of source layout changes.

## Acceptance philosophy

Before removing a compatibility path, demonstrate a replacement through
the corresponding end-to-end operation: acquisition through prepared
artifact, training through verified saved weights, inference from an exact
model, resume through a child checkpoint, or peer registration through actual
eligible job placement. Track distinct metrics for model quality, hardware
performance and transport reliability. Keep the README, CLI help and Agent
capability index consistent with the implemented behavior.
