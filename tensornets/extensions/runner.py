"""Child process for one explicitly approved, snapshotted local extension.

Process isolation prevents ordinary Python crashes from killing the panel.
It is NOT a security sandbox: approved Python has the service user's rights.
"""
import contextlib
import json
import runpy
import sys
from pathlib import Path

# Invoked with -I -B: only add the explicit installed SDK and snapshot directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tensornets.extensions.sdk import TNSNode, NodeContext

def main():
    directory = Path(sys.argv[1])
    payload = json.loads((directory / "request.json").read_text())
    package = directory / "package"
    sys.path.insert(0, str(package))
    with contextlib.redirect_stdout(sys.stderr):
        scope = runpy.run_path(str(package / "node.py"))
        cls = scope.get("Node")
        if not isinstance(cls, type) or not issubclass(cls, TNSNode):
            raise TypeError("node.py must define class Node(TNSNode)")
        output = cls().execute(NodeContext(**payload["context"]), payload["inputs"], payload["params"])
    (directory / "result.json").write_text(json.dumps(output, allow_nan=False))

if __name__ == "__main__":
    main()
