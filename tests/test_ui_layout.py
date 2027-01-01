"""Regression tests for workspace dock anchoring and space-filling expanded tile layout."""

import json
import pathlib
import re
import subprocess

ROOT = pathlib.Path(__file__).resolve().parent.parent
UI_HTML = ROOT / "ui.html"
APP_CSS = ROOT / "assets" / "app.css"
APP_JS = ROOT / "assets" / "app.js"


def test_agent_and_log_anchored_in_sidebar_outside_pages():
    html = UI_HTML.read_text(encoding="utf-8")
    main_idx = html.index('<main')
    sidebar_idx = html.index('<aside class="sidebar">')
    toggle_idx = html.index('id="sidebar-toggle"')
    tools_idx = html.index('<div class="sidebar-tools"')
    agent_idx = html.index('id="agent-toggle"')
    log_idx = html.index('id="log-toggle"')
    body_idx = html.index('<div class="workspace-body">')
    first_page_idx = html.index('<section class="page"')
    assert sidebar_idx < toggle_idx < tools_idx < agent_idx < log_idx < main_idx < body_idx < first_page_idx
    assert 'class="workspace-dock"' not in html


def test_all_tiles_expanded_by_default_in_markup():
    html = UI_HTML.read_text(encoding="utf-8")
    assert 'data-default-expanded="false"' not in html
    assert '<div class="card-header" role="button" tabindex="0" aria-expanded="false">' not in html
    expanded_headers = html.count('<div class="card-header" role="button" tabindex="0" aria-expanded="true">')
    # Overview, Training Data and Inference intentionally use stable layouts.
    # Every remaining collapsible tile must have an expanded header.
    assert expanded_headers == len(re.findall(r'class="card collapsible-card(?: [^"]*)?"', html))
    # Settings migration removes the remaining collapsible cards.
    settings=html.split('id="page-settings"',1)[1]
    assert expanded_headers==0
    assert 'class="dataset-workspace settings-workspace"' in settings
    assert re.findall(r'data-settings-view="([^"]+)"',settings)==["providers","harness","mcp","workspace"]
    inference = html.split('id="page-inference"', 1)[1].split('id="page-settings"', 1)[0]
    assert 'data-grid-id="inference"' not in inference
    assert 'class="dataset-workspace gallery-workspace"' in inference
    assert re.findall(r'data-gallery-view="([^"]+)"',inference)==["library","inference","api"]
    assert re.findall(r'data-gallery-panel="([^"]+)"',inference)==["library","inference","api"]
    assert '<article class="card ' not in inference


def test_workspace_css_fills_edge_to_edge_and_anchors_sidebar():
    css = APP_CSS.read_text(encoding="utf-8")
    main_block = re.search(r"main\s*\{([^}]*)\}", css)
    assert main_block, "main CSS block missing"
    assert "max-width:1450px" not in main_block.group(1)
    assert "display:flex" in main_block.group(1)
    assert "min-height:100dvh" in main_block.group(1)

    sidebar_block = re.search(r"\.sidebar\s*\{([^}]*)\}", css)
    assert sidebar_block, ".sidebar CSS block missing"
    assert "position:sticky" in sidebar_block.group(1)
    assert "top:0" in sidebar_block.group(1)
    assert ".layout.sidebar-compact" in css
    assert "grid-template-columns:64px minmax(0,1fr)" in css

    grid_block = re.search(r"\.card-grid\s*\{([^}]*)\}", css)
    assert grid_block, ".card-grid CSS block missing"
    assert "flex: 1 1 auto" in grid_block.group(1)


def test_tile_engine_versioned_storage_expanded_default_and_dynamic_scaling():
    src = APP_JS.read_text(encoding="utf-8")
    assert "const TILE_STORAGE_PREFIX = 'tn.tileLayout.v2:';" in src
    assert "card.dataset.defaultExpanded !== 'false'" in src

    # Extract pure grid math helpers and verify scaling across 1..12 tiles in Node
    m_cols = re.search(r"function defaultColsForCount\([^)]*\)\s*\{.*?\n\}", src, re.S)
    m_norm = re.search(r"function normalizeRowSpans\([^)]*\)\s*\{.*?\n\}", src, re.S)
    assert m_cols and m_norm

    script = (
        "const TILE_GRID_COLS = 12; const TILE_MIN_COLS = 2;\n"
        + m_cols.group(0)
        + "\n"
        + m_norm.group(0)
        + """
        const out = {};
        for (const count of [1, 2, 3, 4, 6, 8, 12]) {
          const c = defaultColsForCount(count, 1200);
          const rows = [];
          let cur = [], sum = 0;
          for (let i = 0; i < count; i++) {
            if (cur.length && sum + c > 12) { rows.push(cur); cur = [c]; sum = c; }
            else { cur.push(c); sum += c; }
          }
          if (cur.length) rows.push(cur);
          const norm = rows.map(r => normalizeRowSpans(r));
          out[count] = { defaultCols: c, rows: norm, sums: norm.map(r => r.reduce((a, b) => a + b, 0)) };
        }
        console.log(JSON.stringify(out));
        """
    )
    proc = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True, timeout=15)
    data = json.loads(proc.stdout)
    assert data["1"]["defaultCols"] == 12
    assert data["2"]["defaultCols"] == 6
    assert data["4"]["defaultCols"] == 6
    assert data["8"]["defaultCols"] < data["2"]["defaultCols"]
    for k, v in data.items():
        assert all(s == 12 for s in v["sums"]), f"count {k} rows did not sum to 12: {v}"


def test_independent_drawers_have_accessible_resize_separators():
    html = UI_HTML.read_text(encoding="utf-8")
    js = APP_JS.read_text(encoding="utf-8")
    css = APP_CSS.read_text(encoding="utf-8")
    for kind in ("agent", "log"):
        assert f'id="{kind}-resize" class="drawer-resize" role="separator"' in html
        assert f'aria-controls="{kind}-drawer" tabindex="0"' in html
    assert "if(open&&logOpen)setLog(false)" not in js
    assert "if(open&&typeof setAgentDrawer" not in js
    assert "right:var(--log-pane-offset,0px)" in css
    assert ".console-open .layout" not in css
    assert ".agent-open .layout" not in css
    assert "setPointerCapture" in js
    assert "persistDrawerSizes" in js


def test_drawer_size_math_bounds_and_independent_preferences():
    src = APP_JS.read_text(encoding="utf-8")
    fn = re.search(r"function drawerSizes\([^)]*\)\s*\{.*?\n\}", src, re.S)
    assert fn
    script = fn.group(0) + """
    const assert=require('node:assert/strict');
    for (const width of [0, 320, 620, 744, 960, 1640, 2600]) {
      for (const flags of [[false,false],[true,false],[false,true],[true,true]]) {
        for (const priority of ['agent','log']) {
          for (const desired of [[460,640],[9999,9999],[1,1],[9999,300],[300,9999]]) {
            const [a,l]=flags;
            const s=drawerSizes(width,a,l,...desired,priority);
            assert(s.agent+s.log<=width);
            assert(s.agent>=0 && s.log>=0);
            if(!a)assert.equal(s.agent,0);
            if(!l)assert.equal(s.log,0);
            if(a)assert(s.agent>=s.min);
            if(l)assert(s.log>=s.min);
          }
        }
      }
      assert.equal(drawerSizes(width,true,false,9999,640,'agent').agent,width);
      assert.equal(drawerSizes(width,false,true,460,9999,'log').log,width);
    }
    const a=drawerSizes(1000,true,true,9999,640,'agent');
    assert.equal(a.agent,720); assert.equal(a.log,280);
    const l=drawerSizes(1000,true,true,460,9999,'log');
    assert.equal(l.agent,280); assert.equal(l.log,720);
    const normal=drawerSizes(1800,true,true,460,640,'agent');
    assert.equal(normal.agent,460); assert.equal(normal.log,640);
    """
    subprocess.run(["node", "-e", script], check=True, timeout=15)
