# Architecture layer: incremental rollout

## Why this change

The original core combined shape configuration, hard-wired classic/modern
block construction, a specific frozen-trunk/expert schedule and the transport
checkpoint format. Merely adding more dimension presets would not solve this.
The first priority is a single declarative contract; changing transport before
the module boundaries are stable would break compatibility twice.

## Increment 1 — implemented

- Registry/specification: JSON schema v1, immutable user revisions, explicit
  native component registry with legacy-compatible profiles and safe preview
  configurations.
- Resolver/validator: deterministic resolved defaults, head/KV/RoPE/FFN and
  layer override constraints; analytical counts without Torch allocation.
- Factory: native Classic/Modern retain their exact state keys and semantics;
  Custom composes registered normalization, attention, position and FFN
  modules, with explicit expert and router settings.
- Planner: a sequence of typed modules and dependencies, native
  `tns-frozen-trunk-experts-v1` strategy, artifact roles, stage identity and
  trainable/frozen module lists. New jobs carry the resolved stage and
  manifest, checked by worker protocol 4 for Custom. Existing native worker
  protocol remains compatible for existing Classic/Modern profiles.
- Run pinning: architecture hash remains the existing legacy identity.
  Full resolved manifest hash independently binds component and partition
  contracts in new runs, checkpoints and merged snapshots. Old runs derive
  the native manifest from their saved architecture (pin on next dispatch).
- Registry/REST/CLI/Harness/Studio use the same validated contracts. No
  remote code, arbitrary executable plugins or auto-training on activation.

## Increment 2 — next: Weight Artifact Protocol v3

Keep the existing checkpoint reader and full-resume envelope as compatibility
paths. Introduce a content-addressed weights-only, immutable module artifact
and a separate optimizer/step/resume artifact. Each module manifest should
declare architecture identity, tensors (shape/dtype/bytes), file SHA-256 and
dependency module hashes, not an absolute file path. Frozen trunk consumers
request weights only; resume requests both. Start with file-backed
safetensors/mmap and bounded streaming, reuse the existing private swarm and
verified CAS, and add run-independent digest reuse. Commit atomically only
after complete hash and shape verification; measure network bytes, peak RAM,
identical logits and resume equivalence. Do not silently cast to BF16 or
discard optimizer state. Delta transport is deferred until measurements
justify it.

## Increment 3 — additional executable backends

Import and inspect known Hugging Face configuration data now; templates and
other topologies are **not trainable** until each backend explicitly registers
a factory, tokenizer/shape contract, execution strategy, merge/inference
implementation and compatibility tests. Dense training can become the first
alternative strategy. Layer-MoE/hybrid require a different module/gradient
dependency graph and routing/merge semantics; they are not approximated by a
native residual expert. Do not instantiate custom remote code or pretend a
native module is a pretrained HF model. Native independent expert training
remains the default until an alternate strategy passes real paired benchmarks.
