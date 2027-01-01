"""Developer-invoked test only, never imported by the application."""
from pathlib import Path
import runpy
from tensornets.extensions.sdk import NodeContext

def test_count_utf8():
    cls=runpy.run_path(str(Path(__file__).resolve().parents[1]/"node.py"))["Node"]
    assert cls().execute(NodeContext("test","test","test"),{"text":"ß"},{})=={"length":2}
