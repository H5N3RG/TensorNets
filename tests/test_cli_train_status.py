"""CLI train status against the coordinator's JSON wire contract."""
import json
import os
import subprocess
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class TrainStatusTest(unittest.TestCase):
    def invoke(self, files, *flags):
        payload = {"run_id": "test-run", "corpus_ready": True,
                   "nodes": {"worker-a": {}}, "files": files}
        requests = []

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                requests.append((self.path, self.headers.get("X-Token")))
                data = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *_):
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                result = subprocess.run(
                    [str(ROOT / "tns"), "train", "status", "--url",
                     f"http://127.0.0.1:{server.server_port}", *flags],
                    env={**os.environ, "TENSORNETS_HOME": str(ROOT),
                         "TENSORNETS_PYTHON": sys.executable, "TN_TOKEN": "test-token"},
                    capture_output=True, text=True, timeout=15)
            finally:
                server.shutdown()
                thread.join(timeout=5)
        self.assertEqual(requests, [("/api/state", "test-token")])
        self.assertNotIn("Traceback", result.stderr)
        return result

    def test_native_list_of_artifacts(self):
        for files, display in [([], "none"), (["trunk", "expert0"], "trunk, expert0")]:
            with self.subTest(files=files):
                result = self.invoke(files)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(f"Artifacts    : {display}", result.stdout)
                self.assertIn("Workers      : 1", result.stdout)

    def test_legacy_mapping(self):
        result = self.invoke({"trunk": True})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Artifacts    : trunk", result.stdout)

    def test_json_preserves_wire_format(self):
        result = self.invoke(["trunk"], "--json")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["files"], ["trunk"])

    def test_bad_contract_is_readable_error(self):
        result = self.invoke("invalid")
        self.assertEqual(result.returncode, 1)
        self.assertIn("Invalid artifact list", result.stderr)


if __name__ == "__main__":
    unittest.main()
