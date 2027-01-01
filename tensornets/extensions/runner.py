"""Child process for one explicitly approved, snapshotted local extension.

Process isolation prevents ordinary Python crashes from killing the panel.
It is NOT a security sandbox: approved Python has the service user's rights.
"""
import contextlib
import json
import runpy
import sys
import time
from pathlib import Path

# Invoked with -I -B: only add the explicit installed SDK and snapshot directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tensornets.extensions.sdk import TNSNode, NodeContext

def main():
    directory = Path(sys.argv[1])
    payload = json.loads((directory / "request.json").read_text())
    package = directory / "package"
    sys.path.insert(0, str(package))
    def service(name,inputs,parameters):
        request=directory/"service-request.json"
        if request.exists():raise RuntimeError("Only one native service call is allowed")
        raw=json.dumps({"service":name,"inputs":inputs,"parameters":parameters},allow_nan=False).encode()
        if len(raw)>256*1024:raise ValueError("Native service request exceeds bound")
        temp=directory/"service-request.tmp"
        temp.write_bytes(raw);temp.replace(request)
        response=directory/"service-response.json"
        while not response.is_file():time.sleep(.03)
        if response.stat().st_size>256*1024:raise RuntimeError("Native service response exceeds bound")
        return json.loads(response.read_bytes())
    with contextlib.redirect_stdout(sys.stderr):
        scope = runpy.run_path(str(package / "node.py"))
        cls = scope.get("Node")
        if not isinstance(cls, type) or not issubclass(cls, TNSNode):
            raise TypeError("node.py must define class Node(TNSNode)")
        output = cls().execute(NodeContext(**payload["context"],planned_parameters=payload.get("planned_parameters",{}),_service=service if payload.get("service_allowed") else None), payload["inputs"], payload["params"])
    (directory / "result.json").write_text(json.dumps(output, allow_nan=False))

if __name__ == "__main__":
    main()
