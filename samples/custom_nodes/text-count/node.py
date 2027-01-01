"""Example external node: count UTF-8 bytes with PyTorch."""
from tensornets.extensions.sdk import TNSNode, NodeContext
import torch

class Node(TNSNode):
    def execute(self, context: NodeContext, inputs: dict, params: dict) -> dict:
        return {"length": torch.tensor(list(inputs["text"].encode()), dtype=torch.long).numel()}
