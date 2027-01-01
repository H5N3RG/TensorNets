"""Small versioned SDK for locally installed TensorNets node extensions."""
from dataclasses import dataclass
from typing import Any

API_VERSION = 1

@dataclass(frozen=True)
class NodeContext:
    """Execution identity; local Coordinator only in SDK v1."""
    workflow_id: str
    event_id: str
    node_id: str

class TNSNode:
    """Implement execute; ports and parameter schema live in manifest.json."""
    def execute(self, context: NodeContext, inputs: dict[str, Any],
                params: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError
