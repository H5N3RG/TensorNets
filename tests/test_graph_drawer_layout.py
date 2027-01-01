"""Regression for a native CSS specificity/layout conflict in the Graph drawer."""
import os
from pathlib import Path

import pytest

ROOT=Path(__file__).resolve().parents[1]
BROWSER=os.environ.get("TNS_UI_BROWSER")


@pytest.mark.skipif(not BROWSER,reason="Set TNS_UI_BROWSER to Chromium")
def test_generated_node_delete_stays_compact_at_narrow_drawer_widths():
    from playwright.sync_api import sync_playwright
    app=(ROOT/"assets/app.css").read_text()
    graph=(ROOT/"assets/nodetorch.css").read_text()
    html=f"""<style>{app}\n{graph}</style>
    <div id="test-container" class="graph-editor library-open" style="position:relative;width:400px;height:600px;min-height:0">
      <aside class="graph-palette graph-library-drawer" id="graph-palette">
        <div class="graph-library-body"><div id="graph-palette-list">
          <button data-core="native">Native operation</button>
          <div class="graph-library-row"><button data-kind="a">Train model</button><button aria-label="Remove definition Train model">×</button></div>
          <div class="graph-library-row"><button data-kind="b">AnExtremelyLongGeneratedNodeNameWithNoSpacesThatPreviouslyWouldOverflowItsRow</button><button aria-label="Remove definition Long name">×</button></div>
        </div></div>
      </aside>
    </div>"""
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=BROWSER,headless=True,args=["--no-sandbox","--disable-dev-shm-usage","--disable-gpu"])
        try:
            page=browser.new_page(viewport={"width":900,"height":700})
            page.set_content(html)
            for width in (500,360,240,190):
                page.locator("#test-container").evaluate("(e,w)=>e.style.width=w+'px'",width)
                for row in page.locator(".graph-library-row").all():
                    bounds=row.bounding_box()
                    label=row.locator("button[data-kind]").bounding_box()
                    delete=row.locator("button:last-child").bounding_box()
                    assert delete["width"]==pytest.approx(34,abs=1)
                    assert delete["height"]==pytest.approx(34,abs=1)
                    assert label["width"]>0
                    assert label["x"]+label["width"]<=delete["x"]
                    assert delete["x"]+delete["width"]<=bounds["x"]+bounds["width"]+1
                    assert row.evaluate("e=>e.scrollWidth<=e.clientWidth+1")
                native=page.locator("button[data-core]").bounding_box()
                assert native["width"]==pytest.approx(page.locator("#graph-palette-list").bounding_box()["width"],abs=1)
            # Verify real pointer hit is on the narrow delete control.
            page.locator(".graph-library-row button:last-child").first.evaluate("e=>e.onclick=()=>e.dataset.clicked='yes'")
            page.locator(".graph-library-row button:last-child").first.click()
            assert page.locator(".graph-library-row button:last-child").first.get_attribute("data-clicked")=="yes"
        finally:
            browser.close()
