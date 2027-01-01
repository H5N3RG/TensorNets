"""Experimental graph: an authenticated shared draft; custom Python is inert."""
import copy
import json
import os
import shlex
import threading
from pathlib import Path
from urllib.parse import urlparse

import pytest

import nodetorch
import config
import server
import server_state
import server_agent
import server_nodetorch
import agent_tns

from test_network_rework import isolated_net_server  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
BROWSER = os.environ.get("TNS_UI_BROWSER")


@pytest.fixture
def workspace(isolated_net_server, tmp_path, monkeypatch):
    state, *_ = isolated_net_server
    monkeypatch.setattr(server_state, "ROOT", tmp_path)
    monkeypatch.setattr(server_state, "RUN", tmp_path / "run")
    server_state.RUN.mkdir()
    monkeypatch.setattr(server_state, "TOKEN", "isolated-graph-admin")
    monkeypatch.setattr(config, "AGENT_AUTH_FILE", state / "agent_auth.json")
    monkeypatch.setattr(server_state, "active", {})
    monkeypatch.setattr(server_state, "jobs", {})
    monkeypatch.setattr(server_state, "nodes", {})
    server_state.settings["setup_completed"] = True
    return server.app.test_client(), {"X-Token": server_state.TOKEN}


def node(nid, kind, **kw):
    return {"id": nid, "kind": kind, "x": 20, "y": 20, **kw}


def edge(eid, a, ap, b, bp):
    return {"id": eid, "from": {"node": a, "port": ap}, "to": {"node": b, "port": bp}}


def test_graph_schema_and_diagnostics(tmp_path):
    g = nodetorch.empty()
    code = "open(" + repr(str(tmp_path / "DO_NOT_RUN")) + ", 'w').write('bad')"
    g["nodes"] = [node("src", "core", operation="tns-dataset"), node("prep", "core", operation="tns-tokenizer"),
                  node("py", "python", inputs={"x": "TokenDataset"}, outputs={"y": "metrics"}, code=code)]
    g["edges"] = [edge("first", "src", "dataset", "prep", "dataset"), edge("second", "prep", "tokens", "py", "x")]
    norm, order = nodetorch.validate(g)
    assert order == ["src", "prep", "py"]
    assert nodetorch.diagnostics(norm) == []
    assert not (tmp_path / "DO_NOT_RUN").exists()
    assert nodetorch.revision(norm) == nodetorch.revision(copy.deepcopy(norm))
    bad = copy.deepcopy(norm)
    bad["edges"][1]["from"]["port"] = "tokenizer"
    with pytest.raises(ValueError, match="Incompatible"):
        nodetorch.validate(bad)
    bad = copy.deepcopy(norm)
    bad["edges"].append(edge("extra", "prep", "tokens", "py", "x"))
    with pytest.raises(ValueError, match="one incoming"):
        nodetorch.validate(bad)
    bad = copy.deepcopy(norm)
    bad["edges"][0]["from"]["node"] = "missing"
    with pytest.raises(ValueError, match="unknown node"):
        nodetorch.validate(bad)
    cyc = nodetorch.empty()
    cyc["nodes"] = [node("aa", "python"), node("bb", "python")]
    cyc["edges"] = [edge("ab", "aa", "output", "bb", "input"), edge("ba", "bb", "output", "aa", "input")]
    with pytest.raises(ValueError, match="acyclic"):
        nodetorch.validate(cyc)
    bad = copy.deepcopy(norm);bad["nodes"][2]["code"] = "if:"
    norm2, _ = nodetorch.validate(bad)
    assert "Python syntax" in nodetorch.diagnostics(norm2)[0]["message"]
    bad = copy.deepcopy(norm);bad["nodes"][2]["params"] = {"x": float("nan")}
    with pytest.raises(ValueError, match="JSON"):
        nodetorch.validate(bad)


def test_programmatic_definitions_are_generated_and_instances_pinned(tmp_path):
    target = tmp_path / "never-created"
    source = f"open({str(target)!r}, 'w').write('bad')\n" + "def train(model: torch.nn.Module, steps=100, *, lr=0.001) -> Model:\n    return model\n"
    d = nodetorch.generate_definition({"id":"trainer","code":source})
    assert d["inputs"] == {"model":"torch.nn.Module"}
    assert d["params"] == {"steps":100,"lr":0.001}
    assert d["outputs"] == {"result":"Model"}
    assert not target.exists()
    g,_=nodetorch.apply(nodetorch.empty(),[{"op":"define_python","definition":{"id":"trainer","code":source}},{"op":"instantiate","definition_id":"trainer","id":"train1","x":100,"y":200}])
    g2,_=nodetorch.apply(g,[{"op":"define_python","definition":{"id":"trainer","code":"def train(model: Model, steps=5) -> Model:\n    return model"}}])
    assert g2["nodes"][0]["code"]==source and g2["nodes"][0]["params"]["steps"]==100
    assert g2["library"][0]["params"]["steps"]==5
    g3,_=nodetorch.apply(g2,[{"op":"remove_definition","id":"trainer"}])
    assert not g3["library"] and g3["nodes"]==g2["nodes"]
    assert not target.exists()
    with pytest.raises(ValueError,match="entrypoint"):
        nodetorch.generate_definition({"id":"ambiguous","code":"def a(): pass\ndef b(): pass"})
    older={"schema":1,"name":"old","nodes":[node("old","model")],"edges":[]}
    with pytest.raises(ValueError,match="Unsupported workflow schema"):nodetorch.validate(older)
    with pytest.raises(ValueError,match="Unknown node kind"):nodetorch.validate({**nodetorch.empty(),"nodes":[node("old","model")]})
    for operation in ("tns-worker","tns-export"):
        with pytest.raises(ValueError,match="Unknown core operation"):nodetorch.validate({**nodetorch.empty(),"nodes":[node("old","core",operation=operation)]})
    with pytest.raises(ValueError,match="Unknown core operation parameter"):
        nodetorch.validate({**nodetorch.empty(),"nodes":[node("tokens","core",operation="tns-tokenizer",params={"tokenizer_path":"legacy"})]})
    no_library=nodetorch.empty();no_library.pop("library")
    with pytest.raises(ValueError,match="Unsupported workflow schema"):nodetorch.validate(no_library)
    signed = copy.deepcopy(g)
    signed["nodes"][0].update(x=-145.5, y=-73)
    normalized, _ = nodetorch.validate(signed)
    assert (normalized["nodes"][0]["x"], normalized["nodes"][0]["y"]) == (-145.5, -73)
    signed["nodes"][0]["x"] = -100001
    with pytest.raises(ValueError, match="Invalid node position"):
        nodetorch.validate(signed)


def test_authenticated_api_revision_and_agent(workspace, tmp_path):
    client, headers = workspace
    get = lambda **kw: client.get("/api/graph", headers=headers, **kw).json
    def post(**d): return client.post("/api/graph", headers=headers, json=d)
    assert client.get("/api/graph").status_code == 403
    before = copy.deepcopy(server_state.settings)
    start = get()
    assert start["enabled"] and start["execution_supported"] and start["graph"] == nodetorch.empty() and start["catalog"] == {}
    assert not server_nodetorch.path().exists()
    assert post(action="preflight").status_code == 200
    call = lambda cmd: server_agent._agent_tool_tns({"command": cmd})
    r = call("tns graph get")
    code = "import torch\nmodel = torch.nn.Linear(8, 2)\n"
    ops = [{"op":"put_node","node":node("custom", "python", code=code, params={"custom_hyperparameter":12345}, inputs={},outputs={"model":"Checkpoint"})},
           {"op":"put_node","node":node("export", "core",operation="tns-save-model")},
           {"op":"put_edge","edge":edge("conn","custom","model","export","checkpoint")}]
    saved = call("tns graph apply --revision "+r["revision"]+" --json "+shlex.quote(json.dumps(ops)))
    assert saved["node_count"] == 2 and saved["edge_count"] == 1
    assert call("tns graph get --node custom")["node"]["code"] == code
    assert get()["graph"]["nodes"][0]["params"]["custom_hyperparameter"] == 12345
    assert post(action="apply",revision=r["revision"],operations=[{"op":"rename","name":"stale"}]).status_code == 409
    rev = get()["revision"]
    badview=client.post("/api/graph?view=invalid",headers=headers,json={"action":"apply","revision":rev,"operations":[{"op":"rename","name":"not saved"}]})
    assert badview.status_code==400 and get()["revision"]==rev
    assert post(action="apply",revision=rev,operations=[{"op":"rename","name":"must not persist"},{"op":"put_edge","edge":edge("bad","no","p","export","checkpoint")}]).status_code == 400
    assert get()["revision"] == rev and get()["graph"]["name"] == "Untitled workflow"
    preview = copy.deepcopy(get()["graph"]);preview["name"]="preview"
    v = post(action="validate",graph=preview)
    assert v.status_code==200 and v.json["graph"]["name"]=="preview"
    assert get()["revision"]==rev
    # A formerly disabled workspace is readable without a destructive
    # migration. The next ordinary edit removes its obsolete visibility flag.
    doc = json.loads(server_nodetorch.path().read_text())
    assert "enabled" not in doc
    doc["enabled"] = False
    server_nodetorch.path().write_text(json.dumps(doc))
    original_disk = server_nodetorch.path().read_bytes()
    assert get()["enabled"] is True and get()["revision"] == rev and get()["graph"]["edges"]
    assert post(action="mode",enabled=False).status_code == 409
    assert post(action="mode",enabled=True).json["revision"] == rev
    assert server_nodetorch.path().read_bytes() == original_disk
    assert post(action="apply",revision=rev,operations=[{"op":"remove_node","id":"custom"}]).json["edge_count"] == 0
    assert server_state.settings == before and not server_state.jobs and not server_state.active
    assert agent_tns.classify_tns_command("tns graph get")["mode"] == "read"
    assert agent_tns.classify_tns_command("tns graph mode on")["valid"] is False
    assert "enabled" not in json.loads(server_nodetorch.path().read_text())
    assert agent_tns.classify_tns_command("tns graph apply --revision "+rev+" --json '[]'")["valid"] is False


def test_shell_cli_and_http(workspace, monkeypatch, capsys):
    import cli
    from werkzeug.serving import make_server
    _, headers = workspace
    http = make_server("127.0.0.1", 0, server.app, threaded=True)
    thread = threading.Thread(target=http.serve_forever, daemon=True);thread.start()
    original = copy.deepcopy(server_state.settings)
    monkeypatch.setattr(config, "load", lambda: {**original, "network":{**original["network"],"port":http.server_port}})
    monkeypatch.setattr(config, "token", lambda: headers["X-Token"])
    try:
        with pytest.raises(SystemExit) as removed:
            cli.main(["graph","mode","on"])
        assert removed.value.code == 2
        assert cli.main(["graph","get","--summary"]) == 0
        content = capsys.readouterr().out
        assert '"enabled": true' in content and '"node_count": 0' in content
    finally:
        http.shutdown();thread.join(timeout=3)


@pytest.mark.skipif(not BROWSER, reason="Set TNS_UI_BROWSER to Chromium")
def test_settings_graph_browser(workspace, tmp_path):
    from playwright.sync_api import sync_playwright, expect
    client, headers = workspace
    errors = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=BROWSER, headless=True,
                args=["--no-sandbox","--disable-dev-shm-usage","--disable-gpu"])
        try:
            page = browser.new_page(viewport={"width":1700,"height":1000},accept_downloads=True)
            page.on("pageerror", lambda e: errors.append(str(e)))
            prompt_values=[]
            page.on("dialog", lambda d: d.accept(prompt_values.pop(0)) if d.type=="prompt" and prompt_values else d.accept())
            page.add_init_script("localStorage.setItem('tn','isolated-graph-admin')")
            def serve(route):
                u=urlparse(route.request.url)
                if u.path=="/":return route.fulfill(status=200,content_type="text/html",body=(ROOT/"ui.html").read_bytes())
                if u.path.startswith("/assets/") and (ROOT/u.path.lstrip("/")).is_file():
                    mime="text/css" if u.path.endswith(".css") else "application/javascript"
                    return route.fulfill(status=200,content_type=mime,body=(ROOT/u.path.lstrip("/")).read_bytes())
                payload=route.request.post_data_json if route.request.method=="POST" else None
                r=client.open(u.path+("?"+u.query if u.query else ""),method=route.request.method,headers=headers,json=payload)
                return route.fulfill(status=r.status_code,content_type=r.content_type,headers={k:v for k,v in r.headers.items() if k.lower()=="content-disposition"},body=r.get_data())
            page.route("http://tns.test/**",serve)
            page.goto("http://tns.test/")
            expect(page.locator("#graph-nav")).to_be_visible()
            expect(page.locator("#page-graph")).to_be_visible()
            expect(page.locator("#graph-status")).to_contain_text("Saved revision")
            assert page.locator("#primary-navigation button[data-page]:visible").evaluate_all("(nodes)=>nodes.map(n=>n.dataset.page)")==["graph","network","data","inference","custom-nodes","settings"]
            assert page.locator("#graph-mode-enabled").count()==0
            page.locator("nav [data-page=settings]").click()
            expect(page.locator("#page-settings")).to_be_visible()
            expect(page.locator("#agent-provider-list")).to_be_visible()
            workspace=page.locator("[data-settings-view=workspace]")
            if workspace.count(): workspace.click()
            expect(page.locator("#workspace-tools-card [data-page=overview]")).to_be_visible()
            assert page.locator("#workspace-tools-card [data-page=inference]").count()==0
            expect(page.locator("#workspace-tools-card [data-page=training]")).to_be_hidden()
            page.locator("#workspace-tools-card [data-page=overview]").click()
            expect(page.locator("#page-overview")).to_be_visible()
            expect(page.locator("#legacy-page-notice")).to_be_visible()
            page.locator("#legacy-page-notice [data-page=graph]").click()
            expect(page.locator("#legacy-page-notice")).to_be_hidden()
            expect(page.locator("#graph-library-toggle")).to_be_visible()
            expect(page.locator("#graph-palette")).to_be_hidden()
            expect(page.locator("#graph-inspector")).to_be_hidden()
            expect(page.locator(".graph-node")).to_have_count(0)
            assert page.locator("#page-graph .card").count()==0
            page.screenshot(path=str(tmp_path/"graph-blank.png"))
            # Empty library; agent generates two actual types, with typed ports
            # and default parameters derived from their Python functions.
            page.locator("#graph-library-toggle").click()
            expect(page.locator("#graph-palette-list button[data-kind]")).to_have_count(0)
            current=client.get("/api/graph",headers=headers).json
            ops=[{"op":"define_python","definition":{"id":"make_model","code":"import torch\ndef make_model(width=8) -> Model:\n    return torch.nn.Linear(width, width)"}},
                 {"op":"define_python","definition":{"id":"train","code":"def train(model: Model, steps=100) -> Model:\n    return model"}}]
            server_agent._agent_tool_tns({"command":"tns graph apply --revision "+current["revision"]+" --json "+shlex.quote(json.dumps(ops))})
            expect(page.locator("#graph-palette-list button[data-kind]")).to_have_count(2,timeout=12000)
            page.locator('#graph-palette-list button[data-kind=make_model]').click()
            expect(page.locator(".graph-node")).to_have_count(1)
            expect(page.locator("#graph-palette")).to_be_hidden()
            page.locator("#graph-library-toggle").click()
            page.locator('#graph-palette-list button[data-kind=train]').click()
            expect(page.locator(".graph-node")).to_have_count(2)
            page.locator(".graph-node").first.locator('[data-direction=out][data-port=result]').click()
            page.locator(".graph-node").last.locator('[data-direction=in][data-port=model]').click()
            expect(page.locator(".graph-edge")).to_have_count(1)
            # Node-local menu opens via right click, remains inside the canvas,
            # and duplicates only a node (not its external connections).
            n=page.locator(".graph-node").first
            n.locator(".graph-node-head").click(button="right")
            menu=page.locator("#graph-context-menu")
            expect(menu).to_be_visible()
            expect(menu.get_by_role("menuitem",name="Duplicate node")).to_be_enabled()
            page.screenshot(path=str(tmp_path/"graph-context-menu.png"))
            menu.get_by_role("menuitem",name="Duplicate node").click()
            expect(page.locator(".graph-node")).to_have_count(3)
            expect(page.locator(".graph-edge")).to_have_count(1)
            duplicate=page.locator(".graph-node").last
            duplicate.locator(".graph-node-head").click(button="right")
            menu.get_by_role("menuitem",name="Rename").click()
            expect(page.get_by_label("Label",exact=True)).to_be_focused()
            page.get_by_label("Label",exact=True).fill("Copy renamed")
            duplicate.locator(".graph-node-head").click(button="right")
            menu.get_by_role("menuitem",name="Delete node").click()
            expect(page.locator(".graph-node")).to_have_count(2)
            expect(page.locator(".graph-edge")).to_have_count(1)
            # Reopen by keyboard, ensure Escape dismisses only the menu.
            n.locator(".graph-node-head").focus()
            page.keyboard.press("Shift+F10")
            expect(menu).to_be_visible()
            page.keyboard.press("Escape")
            expect(menu).to_be_hidden()
            # Collapse rail, preserving navigation icons and the graph.
            expanded_sidebar=page.locator(".sidebar").bounding_box()["width"]
            expanded_canvas=page.locator("#graph-scroll").bounding_box()["width"]
            page.locator("#sidebar-toggle").click()
            assert page.locator(".sidebar").bounding_box()["width"]==pytest.approx(64,abs=1)
            assert page.locator("#graph-scroll").bounding_box()["width"]>expanded_canvas+150
            expect(page.locator("#graph-nav .nav-icon")).to_be_visible()
            expect(page.locator("#graph-nav .nav-label").first).to_be_hidden()
            page.screenshot(path=str(tmp_path/"graph-compact.png"))
            # Context unlink changes only the chosen node's wire.
            target=page.locator(".graph-node").last
            target.locator(".graph-node-head").click(button="right")
            menu.get_by_role("menuitem",name="Disconnect inputs").click()
            expect(page.locator(".graph-edge")).to_have_count(0)
            page.locator(".graph-node").first.locator('[data-direction=out][data-port=result]').click()
            target.locator('[data-direction=in][data-port=model]').click()
            expect(page.locator(".graph-edge")).to_have_count(1)
            page.locator("#sidebar-toggle").click()
            assert page.locator(".sidebar").bounding_box()["width"]==pytest.approx(expanded_sidebar,abs=1)
            page.locator("#graph-zoom-fit").click()
            # Free camera movement in both axes, including a graph smaller than
            # the viewport (the original scroll-based implementation could not).
            viewport=page.locator("#graph-scroll").bounding_box()
            first=page.locator(".graph-node").first
            surface=page.locator("#graph-surface")
            camera=lambda: surface.evaluate("n=>{const m=new DOMMatrix(getComputedStyle(n).transform);return [m.e,m.f,m.a]}")
            world=lambda: first.evaluate("n=>[n.offsetLeft,n.offsetTop]")
            def pan(dx,dy,button="left"):
                x=viewport["x"]+viewport["width"]*.53
                y=viewport["y"]+viewport["height"]*.63
                before=camera();coords=world();before_box=first.bounding_box()
                page.mouse.move(x,y);page.mouse.down(button=button)
                page.mouse.move(x+dx,y+dy,steps=8);page.mouse.up(button=button)
                after=camera()
                assert after[0]-before[0]==pytest.approx(dx,abs=1)
                assert after[1]-before[1]==pytest.approx(dy,abs=1)
                assert world()==coords
                after_box=first.bounding_box()
                assert after_box["x"]-before_box["x"]==pytest.approx(dx,abs=1)
                assert after_box["y"]-before_box["y"]==pytest.approx(dy,abs=1)
            pan(100,0);pan(0,-75);pan(-100,75);pan(-70,-50,"middle");pan(70,50,"middle")
            # Pointer-centred zoom has the same world location before/after.
            x=viewport["width"]*.5;y=viewport["height"]*.55
            before=camera()
            page.mouse.move(viewport["x"]+x,viewport["y"]+y)
            page.mouse.wheel(0,-120)
            page.wait_for_function("(old)=>Math.abs(new DOMMatrix(getComputedStyle(document.getElementById('graph-surface')).transform).a-old)>.01",arg=before[2])
            after=camera()
            assert (x-after[0])/after[2]==pytest.approx((x-before[0])/before[2],abs=0.1)
            assert (y-after[1])/after[2]==pytest.approx((y-before[1])/before[2],abs=0.1)
            page.mouse.wheel(0,120)
            page.wait_for_function("(old)=>Math.abs(new DOMMatrix(getComputedStyle(document.getElementById('graph-surface')).transform).a-old)<.01",arg=before[2])
            # Drag a visible node and verify its actual saved position changes.
            first=page.locator(".graph-node").first
            old=first.evaluate("n=>parseInt(n.style.left)")
            head=first.locator(".graph-node-head").bounding_box()
            page.mouse.move(head["x"]+50,head["y"]+20);page.mouse.down()
            page.mouse.move(head["x"]+85,head["y"]+50,steps=6);page.mouse.up()
            assert first.evaluate("n=>parseInt(n.style.left)")>old
            page.locator("#graph-library-toggle").click()
            page.locator("#graph-create-def").click()
            page.locator("#graph-definition-id").fill("export_model")
            page.locator("#graph-definition-code").fill("def export_model(model: Model, format='safetensors') -> Artifact:\n    return model")
            page.locator("#graph-definition-generate").click()
            expect(page.locator('#graph-palette-list button[data-kind=export_model]')).to_be_visible()
            page.locator('#graph-palette-list button[data-kind=export_model]').click()
            expect(page.locator(".graph-node")).to_have_count(3)
            page.locator("#graph-workflows-toggle").click()
            prompt_values.append("User workflow")
            page.locator(".graph-workflow-more").first.click()
            page.locator("#graph-workflow-menu").get_by_role("menuitem",name="Rename").click()
            page.locator(".graph-workflow-more").first.click()
            page.locator("#graph-workflow-menu").get_by_role("menuitem",name="Apply changes (Ctrl+S)").click()
            expect(page.locator("#graph-status")).to_contain_text("Saved revision")
            current=client.get("/api/graph",headers=headers).json
            assert current["graph"]["name"]=="User workflow"
            assert current["node_count"]==3 and current["definition_count"]==3 and current["edge_count"]==1
            assert current["catalog"]["train"]["inputs"]=={"model":"Model"}
            assert server_agent._agent_tool_tns({"command":"tns graph get --definition train"})["definition"]["entrypoint"]=="train"
            assert current["catalog"]["train"]["params"]=={"steps":100}
            assert current["catalog"]["export_model"]["outputs"]=={"result":"Artifact"}
            # Agent applies a change to the same graph. Clean canvas refreshes it.
            cmd="tns graph apply --revision "+current["revision"]+" --json "+shlex.quote(json.dumps([{"op":"rename","name":"Agent workflow"}]))
            server_agent._agent_tool_tns({"command":cmd})
            expect(page.get_by_role("button",name="Open workflow Agent workflow")).to_be_visible(timeout=12000)
            # Dirty human draft cannot overwrite a concurrently saved edit.
            prompt_values.append("Unsaved user draft")
            page.locator(".graph-workflow-more").first.click()
            page.locator("#graph-workflow-menu").get_by_role("menuitem",name="Rename").click()
            newer=client.get("/api/graph",headers=headers).json
            client.post("/api/graph",headers=headers,json={"action":"apply","revision":newer["revision"],"operations":[{"op":"rename","name":"Agent revision 2"}]})
            page.locator(".graph-workflow-more").first.click()
            page.locator("#graph-workflow-menu").get_by_role("menuitem",name="Apply changes (Ctrl+S)").click()
            expect(page.locator("#graph-status")).to_contain_text("changed",timeout=8000)
            assert client.get("/api/graph",headers=headers).json["name"]=="Agent revision 2"
            page.locator(".graph-workflow-more").first.click()
            page.locator("#graph-workflow-menu").get_by_role("menuitem",name="Reload saved version").click()
            expect(page.get_by_role("button",name="Open workflow Agent revision 2")).to_be_visible()
            page.locator(".graph-workflow-more").first.click()
            with page.expect_download() as downloaded:page.locator("#graph-workflow-menu").get_by_role("menuitem",name="Export JSON").click()
            assert downloaded.value.suggested_filename.endswith(".json")
            page.locator("#graph-workflows-close").click()
            page.keyboard.press("Escape")
            page.screenshot(path=str(tmp_path/"graph.png"))
            page.locator("nav [data-page=settings]").click()
            expect(page.locator("#graph-nav")).to_be_visible()
            page.reload()
            expect(page.locator("#page-graph")).to_be_visible()
            expect(page.locator("#graph-nav")).to_be_visible()
            expect(page.locator("#graph-status")).to_contain_text("Saved revision")
            page.locator("#graph-workflows-toggle").click()
            expect(page.get_by_role("button",name="Open workflow Agent revision 2")).to_be_visible()
            page.locator("#graph-workflows-close").click()
            expect(page.locator(".graph-node")).to_have_count(3)
            # Generate additional types through the agent, not a canned catalog.
            current=client.get("/api/graph",headers=headers).json
            new_defs=[{"op":"define_python","definition":{"id":f"operation_{i}","code":f"def operation_{i}(model: Model, steps={i}) -> Model:\n    return model"}} for i in range(8)]
            cmd="tns graph apply --revision "+current["revision"]+" --json "+shlex.quote(json.dumps(new_defs))
            server_agent._agent_tool_tns({"command":cmd})
            expect(page.locator("#graph-palette-list button[data-kind]")).to_have_count(11,timeout=12000)
            # Insert more than the former 3x4 placement pattern without overlaps.
            for i in range(15):
                if page.locator("#graph-library-toggle").get_attribute("aria-expanded")!="true":page.locator("#graph-library-toggle").click()
                page.locator('#graph-palette-list button[data-kind=make_model]').click()
            expect(page.locator(".graph-node")).to_have_count(18)
            coords=page.locator(".graph-node").evaluate_all("ns=>ns.map(n=>[n.offsetLeft,n.offsetTop])")
            assert len({tuple(c) for c in coords})==18
            # Verify distinct node rectangles, not merely distinct origins.
            rects=page.locator(".graph-node").evaluate_all("ns=>ns.map(n=>[n.offsetLeft,n.offsetTop,n.offsetWidth,n.offsetHeight])")
            for i,(x,y,w,h) in enumerate(rects):
                assert all(x+w<=a or a+bw<=x or y+h<=b or b+bh<=y for a,b,bw,bh in rects[i+1:])
            page.keyboard.press("Control+s")
            expect(page.locator("#graph-status")).to_contain_text("18 nodes")
            final=client.get("/api/graph",headers=headers).json
            assert final["node_count"]==18 and final["definition_count"]==11
            page.locator("#graph-zoom-fit").click()
            page.screenshot(path=str(tmp_path/"graph-many.png"))
            # Pan far away; navigator appears and returns the user to the graph.
            page.keyboard.press("Escape")
            viewport=page.locator("#graph-scroll").bounding_box()
            for _ in range(5):
                x=viewport["x"]+viewport["width"]*.8;y=viewport["y"]+viewport["height"]*.45
                page.mouse.move(x,y);page.mouse.down(button="middle")
                page.mouse.move(x-viewport["width"]*.6,y+100,steps=6);page.mouse.up(button="middle")
            expect(page.locator("#graph-map")).to_be_visible()
            page.screenshot(path=str(tmp_path/"graph-lost.png"))
            page.locator("#graph-locate").click()
            expect(page.locator("#graph-map")).to_be_hidden()
            # Create an independent workspace and reopen the saved graph.
            page.locator("#graph-workflows-toggle").click()
            page.locator("#graph-add-workflow").click()
            page.locator("#graph-new-name").fill("Independent workflow")
            page.locator("#graph-new-workflow").click()
            expect(page.locator(".graph-node")).to_have_count(0)
            expect(page.locator("#graph-status")).to_contain_text("Independent workflow")
            page.locator('[data-workflow-id="'+final["workflow_id"]+'"]').click()
            expect(page.locator(".graph-node")).to_have_count(18)
            page.locator("#graph-workflows-close").click()
            page.locator("#graph-zoom-fit").click()
            # Collapse two real nodes with a crossing edge to the outer graph.
            # The first two original nodes are linked to each other.
            page.locator(".graph-node").nth(0).locator(".graph-node-head").click()
            page.locator(".graph-node").nth(1).locator(".graph-node-head").click(modifiers=["Shift"])
            expect(page.locator("#graph-inspector-content")).to_contain_text("2 nodes selected")
            page.get_by_label("Subgraph name").fill("Training block")
            page.get_by_role("button",name="Group into subgraph").click()
            expect(page.locator(".graph-node.subgraph")).to_have_count(1)
            expect(page.locator(".graph-node")).to_have_count(17)
            page.locator(".graph-node.subgraph .graph-node-open").click()
            expect(page.locator(".graph-node")).to_have_count(4)
            expect(page.locator(".graph-node.boundary_in")).to_have_count(1)
            expect(page.locator("#graph-breadcrumb")).to_be_visible()
            page.locator(".graph-node").filter(has_text="Make Model").locator(".graph-node-toggle").click()
            expect(page.locator("#graph-inspector")).to_be_hidden()
            page.get_by_label("Label",exact=True).fill("Inner renamed operation")
            page.keyboard.press("Control+s")
            expect(page.locator("#graph-status")).to_contain_text("Saved revision")
            expect(page.locator("#graph-breadcrumb")).to_be_visible()
            page.locator("#graph-breadcrumb button").first.click()
            expect(page.locator(".graph-node")).to_have_count(17)
            saved=client.get("/api/graph",headers=headers).json
            group=next(n for n in saved["graph"]["nodes"] if n["kind"]=="subgraph")
            assert any(n["label"]=="Inner renamed operation" for n in group["graph"]["nodes"])
            # Agent-defined types in a nested library appear in that subgraph.
            op={"op":"edit_subgraph","id":group["id"],"operations":[{"op":"define_python","definition":{"id":"local_operation","code":"def local_operation(v: Model) -> Model:\n    return v"}}]}
            server_agent._agent_tool_tns({"command":"tns graph apply --revision "+saved["revision"]+" --json "+shlex.quote(json.dumps([op]))})
            page.locator(".graph-node.subgraph .graph-node-open").click()
            page.locator("#graph-library-toggle").click()
            expect(page.locator('#graph-palette-list button[data-kind=local_operation]')).to_be_visible(timeout=12000)
            page.locator("#graph-palette-close").click()
            page.screenshot(path=str(tmp_path/"graph-subgraph.png"))
            page.locator("#graph-breadcrumb button").first.click()
            page.locator("#graph-workflows-toggle").click()
            prompt_values.append("Copy with subgraph")
            page.locator(".graph-workflow-card.active .graph-workflow-more").click()
            page.locator("#graph-workflow-menu").get_by_role("menuitem",name="Save as copy").click()
            expect(page.locator("#graph-status")).to_contain_text("Copy with subgraph")
            assert len(client.get("/api/graph",headers=headers).json["workflows"])==3
            page.reload()
            page.locator("#graph-nav").click()
            expect(page.locator(".graph-node.subgraph")).to_have_count(1)
            assert not errors,errors
        finally:browser.close()


def test_named_workflows_new_schema_and_isolate_revisions(workspace):
    client, headers = workspace
    get = lambda: client.get("/api/graph", headers=headers).json
    def post(**d): return client.post("/api/graph?view=full", headers=headers, json=d)
    original = nodetorch.empty()
    original["name"] = "Current schema"
    original["nodes"] = [node("src", "core",operation="tns-dataset")]
    legacy=server_nodetorch.path().with_name("nodetorch.json")
    legacy.parent.mkdir(parents=True,exist_ok=True)
    legacy.write_text(json.dumps({"enabled":True,"graph":{"schema":1,"name":"Untouched","nodes":[node("old","model")],"edges":[]}}))
    old_bytes=legacy.read_bytes()
    initial=get();assert initial["graph"]==nodetorch.empty() and initial["enabled"]
    assert not server_nodetorch.path().exists()
    assert post(action="mode",enabled=True).status_code==200
    first=post(action="apply",revision=get()["revision"],operations=[{"op":"replace","graph":original}]).json
    assert first["workflow_id"]=="default-v2" and first["graph"]["nodes"][0]["id"]=="src" and legacy.read_bytes()==old_bytes
    call = lambda cmd: server_agent._agent_tool_tns({"command": cmd})
    new = call("tns graph new 'Fresh graph'")
    assert new["workflow_id"] != first["workflow_id"]
    assert get()["graph"] == {**nodetorch.empty(), "name": "Fresh graph"}
    assert post(action="apply",revision=first["revision"],operations=[{"op":"rename","name":"wrong"}]).status_code==409
    assert len(call("tns graph list")["workflows"])==2
    call("tns graph open default-v2")
    assert get()["graph"]==first["graph"]
    clone = call("tns graph save-as 'Current schema'")
    assert clone["revision"]!=first["revision"] and get()["graph"]==first["graph"]
    assert post(action="apply",revision=first["revision"],operations=[{"op":"rename","name":"wrong"}]).status_code==409
    draft=copy.deepcopy(get()["graph"]);draft["nodes"]=[]
    copied=post(action="save_as",name="Draft copy",graph=draft).json
    assert copied["graph"]["nodes"]==[] and len(copied["workflows"])==4
    assert post(action="open",id="default-v2").json["graph"]==first["graph"]
    assert post(action="open",id="does-not-exist").status_code==400
    assert get()["workflow_id"]=="default-v2"


def test_subgraph_preserves_wires_and_nested_edits(workspace):
    client, headers=workspace
    def operator(label, ins, outs):
        return node(label,"python",inputs=ins,outputs=outs,code="def operation(): pass")
    g=nodetorch.empty()
    g["nodes"]=[operator("source",{},{"tokens":"Tokens"}),operator("train",{"tokens":"Tokens"},{"model":"Model"}),
                operator("eval",{"model":"Model"},{"metrics":"Metrics"}),operator("export",{"metrics":"Metrics"},{})]
    g["edges"]=[edge("a","source","tokens","train","tokens"),edge("b","train","model","eval","model"),edge("c","eval","metrics","export","metrics")]
    g,_=nodetorch.validate(g)
    ops=[{"op":"group","ids":["train","eval"],"id":"training","label":"Training and evaluation"}]
    candidate,_=nodetorch.apply(g,ops)
    group=next(n for n in candidate["nodes"] if n["id"]=="training")
    assert nodetorch.ports(group)==({"tokens":"Tokens"},{"metrics":"Metrics"})
    assert candidate["edges"]==[edge("a","source","tokens","training","tokens"),edge("c","training","metrics","export","metrics")]
    child=group["graph"]
    assert len(child["nodes"])==4 and len(child["edges"])==3
    assert next(n for n in child["nodes"] if n["id"]=="train")==g["nodes"][1]
    assert not nodetorch.diagnostics(candidate)
    nested,_=nodetorch.apply(candidate,[{"op":"edit_subgraph","id":"training","operations":[{"op":"group","ids":["train"],"id":"inner","label":"Train"}]}])
    assert not nodetorch.diagnostics(nested)
    with pytest.raises(ValueError,match="acyclic"):
        nodetorch.apply(g,[{"op":"group","ids":["source","eval"],"id":"bad","label":"Bad selection"}])
    bad=copy.deepcopy(candidate);bad["nodes"][-1]["graph"]["nodes"].pop(0)
    with pytest.raises(ValueError,match="interface"):
        nodetorch.validate(bad)
    assert len(g["nodes"])==4
    client.post("/api/graph",headers=headers,json={"action":"mode","enabled":True})
    start=client.get("/api/graph",headers=headers).json
    preview=client.post("/api/graph",headers=headers,json={"action":"transform","graph":g,"operations":ops})
    assert preview.status_code==200 and preview.json["graph"]==candidate
    assert client.get("/api/graph",headers=headers).json["revision"]==start["revision"]
    saved=client.post("/api/graph?view=full",headers=headers,json={"action":"apply","revision":start["revision"],"operations":[{"op":"replace","graph":nested}]})
    assert saved.status_code==200 and saved.json["graph"]==nested
    assert server_agent._agent_tool_tns({"command":"tns graph get --node training"})["node"]["kind"]=="subgraph"
