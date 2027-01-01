"""Versioned SDK for locally installed TensorNets node extensions."""
from dataclasses import dataclass,field
from typing import Any,Callable

API_VERSION = 2

@dataclass(frozen=True)
class NodeContext:
    """Execution identity; Python runs locally, approved services may dispatch workers."""
    workflow_id: str
    event_id: str
    node_id: str
    planned_parameters: dict[str,Any]=field(default_factory=dict)
    _service: Callable|None=field(default=None,repr=False,compare=False)

    def call_service(self,service: str,inputs: dict,parameters: dict) -> dict:
        """Invoke the single native service pinned by declarative preflight."""
        if self._service is None:
            raise RuntimeError("No native service is planned for this invocation")
        return self._service(service,inputs,parameters)

class TNSNode:
    """Implement execute; ports, parameters and declarative plan live in manifest.json."""
    def execute(self, context: NodeContext, inputs: dict[str, Any],
                params: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError


def prepared_dataset_metadata(reference: dict) -> dict:
    """Summarize a materialized PreparedDataset handle passed by the engine.

    This is metadata, not raw token contents. Existing concatenated token shards
    do not retain document boundaries. Never infer them from shard token counts.
    """
    if reference.get("type")!="PreparedDataset" or reference.get("pending") is not False:
        raise ValueError("A materialized PreparedDataset reference is required")
    return {"preparation_id":reference["preparation_id"],"preparation_sha256":reference["preparation_sha256"],
            "tokenizer_hash":reference["tokenizer_hash"],"actual_vocab_size":reference["actual_vocab_size"],
            "recipe":reference["recipe"],"tokens":reference["tokens"],"shard_count":reference["shard_count"],
            "counts":reference["counts"],"document_boundaries":{"available":False,
            "reason":"Existing uint32 token shards are concatenated; document offsets are not persisted."},
            "chunk_boundaries":{"available":False,"reason":"Chunk offsets are not persisted by the current token preparation."}}
