"""Broker bulletin board: isolated real HTTP and operator browser exercise."""
import copy
import json
import os
import threading
from pathlib import Path
from urllib.parse import urlparse
import urllib.request

import pytest
from werkzeug.serving import make_server

import broker
from tensornets.network import server_board
import server_state
import agent_tns
import server_agent
from test_nodetorch import workspace, isolated_net_server
from test_graph_execution import graph

ROOT=Path(__file__).resolve().parents[1]
TOKEN="board-test-admission-token"


@pytest.fixture
def live_broker():
    service=broker.BrokerService(token=TOKEN)
    server=make_server("127.0.0.1",0,broker.create_standalone_app(service=service),threaded=True)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    try:yield ("http://127.0.0.1:"+str(server.server_port),service)
    finally:server.shutdown();thread.join(timeout=3)


def join(url,name,roles):
    return server_board._http(url,"/api/broker/v1/board/join",{"name":name,"roles":roles,"capabilities":{"backend":"cpu","ram_gb":8},"contact_url":"http://192.168.1.1:8700" if "coordinator" in roles else ""},{"X-Broker-Token":TOKEN})


def call(url,member,body):
    return server_board._http(url,"/api/broker/v1/board",body,{"X-Board-Member":member["member"]["id"],"X-Board-Key":member["credential"]})


def save_graph(client,h):
    before=client.get("/api/graph",headers=h).json
    r=client.post("/api/graph",headers=h,json={"action":"apply","revision":before["revision"],"operations":[{"op":"replace","graph":graph()}]})
    assert r.status_code==200,r.data
    return {"workflow":r.json["workflow_id"],"revision":r.json["revision"]}


def test_real_board_requests_permissions_and_no_training(workspace,live_broker,monkeypatch):
    client,h=workspace;url,service=live_broker
    monkeypatch.setattr(server_board,"_caps",lambda:{"ram_gb":32,"backend":"cpu"})
    local=copy.deepcopy(server_state.settings)
    assert client.get("/api/network/board",headers=h).json["enabled"] is False
    assert client.get("/api/network/board").status_code==403
    target=save_graph(client,h)
    p=client.post("/api/network/board",headers=h,json={"action":"preview",**target})
    assert p.status_code==200,p.data
    assert p.json["requirements"][0]["parameters"]>0
    assert not server_state.nodes  # publication before any eligible Worker exists
    assert client.post("/api/network/board",headers=h,json={"action":"join","url":"http://example.org","token":TOKEN,"roles":["coordinator"]}).status_code==400
    joined=client.post("/api/network/board",headers=h,json={"action":"join","url":url,"token":TOKEN,"roles":["coordinator"]})
    assert joined.status_code==200,joined.data
    assert "credential" not in json.dumps(joined.json)
    assert server_agent._agent_tool_tns({"command":"tns board status"})["enabled"] is True
    assert server_board._path().stat().st_mode & 0o777==0o600
    host_member=joined.json["board"]["member"]["id"]
    worker=join(url,"authoritative-worker",["worker"])
    outsider=join(url,"another-coordinator",["coordinator"])
    request={"action":"publish","title":"Causal training offer","slots":1,"ttl_hours":1,**target}
    pub=client.post("/api/network/board",headers=h,json=request)
    assert pub.status_code==200,pub.data
    offer=pub.json["board"]["offers"][0]
    assert set(offer["requirements"][0])=={"architecture","parameters","context","batch_size","steps","precision","specialists","weight_bytes_lower_bound"}
    assert "file:graph.txt" not in json.dumps(offer) and "contact_url" not in offer
    received=call(url,worker,{"action":"apply","offer_id":offer["id"]})
    application=received["applications"][0]
    assert application["status"]=="pending" and "contact_url" not in application
    with pytest.raises(RuntimeError,match="403"):
        call(url,outsider,{"action":"decide","application_id":application["id"],"accept":True})
    with pytest.raises(RuntimeError,match="403"):
        server_board._http(url,"/api/broker/v1/board",{"action":"withdraw","offer_id":offer["id"]},{"X-Board-Member":host_member,"X-Broker-Token":TOKEN})
    decision=client.post("/api/network/board",headers=h,json={"action":"decide","accept":True,"application_id":application["id"]})
    assert decision.status_code==200,decision.data
    assignment=call(url,worker,{"action":"status"})["applications"][0]
    assert assignment["status"]=="accepted" and assignment["contact_url"].startswith("http://127.0.0.1")
    assert service.board.admin_snapshot()["certificate_status"]=="not_issued"
    assert server_state.settings==local
    assert not server_state.jobs and not server_state.active and not server_state.nodes
    # Workers cannot promote themselves to coordinator while sharing admission token.
    with pytest.raises(RuntimeError,match="400"):
        call(url,worker,{"action":"heartbeat","roles":["worker","coordinator"],"capabilities":{}})
    # Existing role switch changes permissions independently.
    server_state.settings["roles"]["coordinator"]=False
    assert client.post("/api/network/board",headers=h,json=request).status_code==403
    view=client.get("/api/network/board",headers=h).json["board"]
    assert view["member"]["roles"]==[]
    assert service.board.offers[offer["id"]]["status"]=="withdrawn"
    assert client.post("/api/network/board",headers=h,json={"action":"leave"}).json["enabled"] is False
    assert not server_board._read()


def test_expiry_and_broker_identity():
    from tensornets.network.broker_board import BulletinBoard
    clock=[100]
    b=BulletinBoard(clock=lambda:clock[0],timeout=lambda:30)
    c=b.join({"name":"coord","roles":["coordinator"],"capabilities":{},"contact_url":"https://example.org"})
    w=b.join({"name":"worker","roles":["worker"],"capabilities":{},"contact_url":""})
    def run(m,p):return b.operate(m["member"]["id"],m["credential"],p)
    r=run(c,{"action":"publish","revision":"a"*64,"title":"Test","slots":1,"ttl_hours":1,
        "requirements":[{"architecture":"qwen3","parameters":123,"context":32,"batch_size":1,"steps":2,"specialists":0,"precision":"auto","weight_bytes_lower_bound":246}]})
    a=run(w,{"action":"apply","offer_id":r["offers"][0]["id"]})["applications"][0]
    run(c,{"action":"decide","application_id":a["id"],"accept":True})
    clock[0]+=31
    assert run(w,{"action":"status"})["applications"][0]["status"]=="expired"
    assert "contact_url" not in run(w,{"action":"status"})["applications"][0]
    with pytest.raises(PermissionError):
        BulletinBoard().operate(c["member"]["id"],c["credential"],{"action":"status"})


def test_cli_harness_contract():
    info=agent_tns.classify_tns_command("tns board publish test --revision "+"a"*64+" --title 'Hello' --slots 2")
    assert info["valid"] and info["mode"]=="write"
    assert agent_tns.operator_request("board publish",agent_tns.parse_tns_command("tns board publish test --revision "+"a"*64+" --title Hello --slots 2")["args"])[2]["slots"]==2
    assert agent_tns.classify_tns_command("tns board status")["mode"]=="read"


@pytest.mark.skipif(not os.environ.get("TNS_UI_BROWSER"),reason="Set TNS_UI_BROWSER")
def test_board_browser_join_publish_and_decide(workspace,live_broker,monkeypatch):
    from playwright.sync_api import sync_playwright,expect
    client,h=workspace;url,service=live_broker
    target=save_graph(client,h)
    monkeypatch.setattr(server_board,"_caps",lambda:{"backend":"cpu","ram_gb":16})
    errors=[]
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=os.environ["TNS_UI_BROWSER"],headless=True,args=["--no-sandbox","--disable-dev-shm-usage","--disable-gpu"])
        try:
            page=browser.new_page(viewport={"width":1450,"height":920})
            page.on("pageerror",lambda e: errors.append(str(e)))
            page.on("dialog",lambda d:d.accept())
            page.add_init_script("localStorage.setItem('tn','isolated-graph-admin')")
            def serve(route):
                u=urlparse(route.request.url)
                if u.path=="/":return route.fulfill(status=200,content_type="text/html",body=(ROOT/"ui.html").read_bytes())
                if u.path.startswith("/assets/") and (ROOT/u.path.lstrip("/")).is_file():
                    mime="text/css" if u.path.endswith(".css") else "application/javascript" if u.path.endswith(".js") else "image/svg+xml"
                    return route.fulfill(status=200,content_type=mime,body=(ROOT/u.path.lstrip("/")).read_bytes())
                payload=route.request.post_data_json if route.request.method=="POST" else None
                r=client.open(u.path+("?" + u.query if u.query else ""),method=route.request.method,headers=h,json=payload)
                return route.fulfill(status=r.status_code,content_type=r.content_type,body=r.data)
            page.route("http://tns.test/**",serve);page.goto("http://tns.test/")
            page.locator("nav [data-page=network]").click()
            expect(page.locator("#roles-form")).to_be_visible()
            page.locator('[data-network-view=broker]').click()
            expect(page.locator("#board-join-form")).to_be_visible();page.locator("#board-url").fill(url)
            page.locator("#board-token").fill(TOKEN);page.locator("#board-coordinator").check()
            page.locator("#board-join-form button[type=submit]").click()
            expect(page.locator("#board-enabled")).to_have_text("Board joined")
            page.locator('[data-network-view=offers]').click()
            expect(page.locator("#board-workflow")).to_have_value(target["workflow"])
            page.locator("#board-title").fill("Browser offer")
            page.locator("#board-preview").click()
            expect(page.locator("#board-requirements")).to_contain_text("parameters")
            page.locator("#board-publish").click()
            expect(page.locator("#board-offers")).to_contain_text("Browser offer")
            w=join(url,"Browser worker",["worker"])
            call(url,w,{"action":"apply","offer_id":next(iter(service.board.offers))})
            page.locator("#board-refresh").click()
            page.locator('#board-applications [data-board-action=accept]').click(timeout=15000)
            expect(page.locator("#board-applications")).to_contain_text("accepted")
            page.locator('[data-network-view=members]').click()
            expect(page.locator("#board-members")).to_contain_text("Browser worker")
            expect(page.get_by_text("No signed certificate issued")).to_be_visible()
            assert not state_jobs()
            assert not errors,errors
        finally:browser.close()


def state_jobs():return bool(server_state.active or server_state.jobs)
