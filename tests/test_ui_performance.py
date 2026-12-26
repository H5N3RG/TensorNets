"""Frontend anti-freeze & UI performance regression tests."""

import json
import pathlib
import re
import subprocess

ROOT = pathlib.Path(__file__).resolve().parent.parent
APP_JS = ROOT / "assets" / "app.js"


def _extract_perf_helpers() -> str:
    text = APP_JS.read_text(encoding="utf-8")
    m = re.search(
        r"/\* ui-perf-helpers-start \*/(.*?)/\* ui-perf-helpers-end \*/",
        text,
        re.S,
    )
    assert m, "ui-perf-helpers block not found in assets/app.js"
    return m.group(1)


def _run_node(script: str) -> dict:
    helpers = _extract_perf_helpers()
    full = helpers + "\n" + script
    proc = subprocess.run(
        ["node", "-e", full],
        capture_output=True,
        text=True,
        check=True,
        timeout=20,
    )
    return json.loads(proc.stdout)


def test_app_js_syntax_valid():
    proc = subprocess.run(
        ["node", "--check", str(APP_JS)],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0, proc.stderr


def test_curve_bounds_and_downsample_60k_points():
    out = _run_node(
        """
        const pts = [];
        for (let i = 0; i < 60000; i++) {
          let y = 3.0 - (i / 60000) * 2.0;
          if (i === 12345) y = 9.75; // spike
          if (i === 45678) y = 0.05; // dip
          pts.push([i + 1, y]);
        }
        const bounds = curveBounds({ trunk: pts });
        const ds = downsampleCurve(pts, 800);
        let hasSpike = false, hasDip = false;
        for (const p of ds) {
          if (p[1] === 9.75) hasSpike = true;
          if (p[1] === 0.05) hasDip = true;
        }
        const sig1 = curvesSignature({ trunk: pts }, 800, 240);
        const sig2 = curvesSignature({ trunk: pts }, 800, 240);
        pts.push([60001, 0.99]);
        const sig3 = curvesSignature({ trunk: pts }, 800, 240);
        console.log(JSON.stringify({
          count: bounds.count,
          maxX: bounds.maxX,
          minY: bounds.minY,
          maxY: bounds.maxY,
          dsLen: ds.length,
          first: ds[0],
          last: ds[ds.length - 1],
          hasSpike,
          hasDip,
          sigSame: sig1 === sig2,
          sigChanged: sig1 !== sig3,
        }));
        """
    )
    assert out["count"] == 60000
    assert out["maxX"] == 60000
    assert abs(out["minY"] - 0.05) < 1e-9
    assert abs(out["maxY"] - 9.76) < 1e-9
    assert out["dsLen"] <= 800
    assert out["first"] == [1, 3.0]
    assert out["last"][0] == 60000
    assert out["hasSpike"] is True
    assert out["hasDip"] is True
    assert out["sigSame"] is True
    assert out["sigChanged"] is True


def test_set_html_if_changed_skips_identical_writes():
    out = _run_node(
        """
        let writes = 0;
        const fakeEl = {
          _html: '',
          get innerHTML() { return this._html; },
          set innerHTML(v) { writes++; this._html = v; },
        };
        const r1 = setHtmlIfChanged(fakeEl, '<div>hello</div>');
        const r2 = setHtmlIfChanged(fakeEl, '<div>hello</div>');
        const r3 = setHtmlIfChanged(fakeEl, '<div>world</div>');
        const r4 = setHtmlIfChanged(null, '<div>x</div>');
        console.log(JSON.stringify({ writes, r1, r2, r3, r4, html: fakeEl.innerHTML }));
        """
    )
    assert out["writes"] == 2
    assert out["r1"] is True
    assert out["r2"] is False
    assert out["r3"] is True
    assert out["r4"] is False
    assert out["html"] == "<div>world</div>"


def test_agent_signature_and_tool_output_truncation():
    out = _run_node(
        """
        const bigResult = { rows: Array.from({ length: 500 }, (_, i) => ({ step: i, loss: 2.5 - i * 0.001 })) };
        const tcBig = { name: 'tns', result: bigResult };
        const previewBig = formatToolResultPreview(tcBig, 2000);
        const previewSmall = formatToolResultPreview({ name: 'tns', result: { ok: true } }, 2000);
        const previewErr = formatToolResultPreview({ name: 'tns', error: 'boom' }, 2000);

        const sessA = {
          id: 's1', status: 'running', updated_at: 100,
          messages: [{ role: 'assistant', content: 'hi', tool_calls: [{ id: 't1', status: 'running' }] }],
        };
        const sessASame = JSON.parse(JSON.stringify(sessA));
        const sessB = JSON.parse(JSON.stringify(sessA));
        sessB.messages[0].tool_calls[0].status = 'ok';
        sessB.updated_at = 101;

        console.log(JSON.stringify({
          bigTruncated: previewBig.truncated,
          bigPreviewLen: previewBig.preview.length,
          bigFullLen: previewBig.full.length,
          bigTotalChars: previewBig.totalChars,
          smallTruncated: previewSmall.truncated,
          errPreview: previewErr.preview,
          sigSame: agentSessionSignature(sessA, true) === agentSessionSignature(sessASame, true),
          sigDiff: agentSessionSignature(sessA, true) !== agentSessionSignature(sessB, true),
        }));
        """
    )
    assert out["bigTruncated"] is True
    assert out["bigPreviewLen"] < 2100
    assert out["bigFullLen"] == out["bigTotalChars"]
    assert out["bigTotalChars"] > 10000
    assert out["smallTruncated"] is False
    assert out["errPreview"] == "Error: boom"
    assert out["sigSame"] is True
    assert out["sigDiff"] is True


def test_app_js_anti_freeze_invariants():
    src = APP_JS.read_text(encoding="utf-8")
    # MutationObserver on tile grids must never use subtree: true
    assert "subtree: true" not in src
    assert "subtree: false" in src
    # No spread Math.max/Math.min on all curve points
    assert "Math.max(1,...all.map" not in src
    assert "Math.min(...all.map" not in src
    # Visibility / hidden-tab pause
    assert "document.hidden" in src
    assert "visibilitychange" in src
    # Incremental log append
    assert "function appendLogEvents(" in src
    assert "createDocumentFragment()" in src
    # Layout visibility guard
    assert "grid.offsetParent === null" in src
