"""Deletion reviews exact package bytes and affected workflows, not graph artifacts."""
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from urllib.parse import urlparse

import pytest
from werkzeug.serving import make_server
import cli
import config
import nodetorch
import server_agent
import server_graph_runtime as runtime
import server_state as state
from tensornets.extensions import custom_nodes as sdk
from test_custom_nodes import ROOT
from test_nodetorch import workspace,edge
from test_network_rework import isolated_net_server
from test_graph_execution import setup_graph,add_native,save_graph,wait_graph
from test_operator_ux import terminal

ROUTE='/api/operator/custom-node-approval'

def preview(client,hdr,row):
    r=client.post(ROUTE,headers=hdr,json={'action':'delete-preview','package':row['package'],'digest':row['digest']})
    assert r.status_code==200,r.json
    return r.json


def delete(client,hdr,row):
    return client.post(ROUTE,headers=hdr,json={'action':'delete','package':row['package'],'digest':row['digest'],'challenge':row['challenge'],'confirmed':True})


def make_graph(root):
    src=sdk.scaffold(root,'source','init');dst=sdk.scaffold(root,'sink','exit')
    for row in (src,dst):sdk.authorize(root,row['package'],row['digest'])
    g=nodetorch.empty();g['name']='Referenced workflow'
    add_native(g,'source',src['operation']);add_native(g,'sink',dst['operation'])
    g['edges']=[edge('a','source','result','sink','value')]
    return g,src,dst


def test_exact_delete_preserves_graph_and_clears_all_approval(workspace,tmp_path,monkeypatch):
    client,hdr=setup_graph(workspace,tmp_path,monkeypatch);g,src,dst=make_graph(tmp_path)
    rev=save_graph(client,hdr,g)
    original_graph=client.get('/api/graph',headers=hdr).json['graph']
    review=preview(client,hdr,dst);assert review['workflows'][0]['name']=='Referenced workflow'
    assert review['workflows'][0]['nodes'][0]['id']=='sink' and not review['blockers']
    assert client.post(ROUTE,headers={**hdr,'X-TNS-Internal-Agent':'1'},json={'action':'delete','package':dst['package'],'digest':dst['digest'],'challenge':review['challenge'],'confirmed':True}).status_code==403
    with pytest.raises(ValueError):server_agent._agent_tool_tns({'command':'tns custom-node delete sink'})
    requested=server_agent._agent_tool_tns({'command':'tns custom-node request-delete sink --digest '+dst['digest']})
    assert requested['requested'] and sdk.inspect(tmp_path,'sink')['trusted']
    assert any(x['kind']=='delete-request' for x in client.get('/api/attention',headers=hdr).json['tabs']['custom-nodes'])
    old_approval=client.post(ROUTE,headers=hdr,json={'action':'review','package':'sink','digest':dst['digest']}).json
    model=tmp_path/'model.safetensors';model.write_bytes(b'keep')
    raw=tmp_path/'training_data'/'graph.txt';raw.parent.mkdir(exist_ok=True);raw.write_text('keep')
    original=(tmp_path/'custom_nodes'/'sink'/'node.py').read_bytes()
    r=delete(client,hdr,review);assert r.status_code==200,r.json
    assert not (tmp_path/'custom_nodes'/'sink').exists() and model.read_bytes()==b'keep' and raw.read_text()=='keep'
    saved=client.get('/api/graph',headers=hdr).json;assert saved['revision']==rev and saved['graph']==original_graph
    assert saved['core_catalog'][dst['operation']]['hidden']
    assert not client.post('/api/graph',headers=hdr,json={'action':'preflight','revision':rev}).json['ready']
    assert any(x['kind']=='missing-custom' for x in client.get('/api/attention',headers=hdr).json['tabs']['graph'])
    recreated=sdk.scaffold(tmp_path,'sink','exit');assert recreated['digest']==dst['digest'] and not recreated['trusted']
    assert (tmp_path/'custom_nodes'/'sink'/'node.py').read_bytes()==original
    assert not sdk._read_state(tmp_path,'custom-node-delete-requests.json').get('sink')
    assert client.post(ROUTE,headers=hdr,json={'action':'approve','package':'sink','digest':dst['digest'],'challenge':old_approval['challenge'],'reviewed':True}).status_code==400


def test_deletion_stale_reference_and_package_revision(workspace,tmp_path,monkeypatch):
    client,hdr=setup_graph(workspace,tmp_path,monkeypatch);g,src,dst=make_graph(tmp_path)
    saved=preview(client,hdr,dst);save_graph(client,hdr,g)
    assert delete(client,hdr,saved).status_code==400
    saved=preview(client,hdr,dst)
    sdk.save(tmp_path,'sink','node.py',dst['files']['node.py']+'\n# changes\n',dst['digest'])
    assert delete(client,hdr,saved).status_code==400
    assert (tmp_path/'custom_nodes'/'sink').is_dir()
    # Invalid packages without the mandatory SDK files can still be removed.
    bad=tmp_path/'custom_nodes'/'broken';bad.mkdir();(bad/'junk.txt').write_text('broken')
    draft=client.get('/api/custom-nodes?package=broken',headers=hdr).json
    assert draft['error'] and draft['digest']
    assert delete(client,hdr,preview(client,hdr,draft)).status_code==200
    # Refuse symlink traversal, including excluded cache subdirectories.
    malicious=tmp_path/'custom_nodes'/'sink'/'__pycache__';malicious.mkdir();outside=tmp_path/'outside';outside.write_text('safe');(malicious/'escape').symlink_to(outside)
    row=sdk.draft(tmp_path,'sink');assert delete(client,hdr,preview(client,hdr,row)).status_code==400 and outside.read_text()=='safe'


def test_actual_active_and_queued_graph_protection(workspace,tmp_path,monkeypatch):
    client,hdr=setup_graph(workspace,tmp_path,monkeypatch);g,src,dst=make_graph(tmp_path)
    hold=tmp_path/'started';release=tmp_path/'release'
    code=src['files']['node.py']+f'\nfrom pathlib import Path\nimport time\nPath({str(hold)!r}).touch()\nwhile not Path({str(release)!r}).exists(): time.sleep(0.05)\n'
    src=sdk.save(tmp_path,'source','node.py',code,src['digest']);sdk.authorize(tmp_path,'source',src['digest']);g['nodes'][0]['operation']=src['operation']
    rev=save_graph(client,hdr,g)
    pre=preview(client,hdr,dst)
    r=client.post('/api/graph',headers=hdr,json={'action':'run','revision':rev});assert r.status_code==200,r.json
    try:
        until=time.monotonic()+15
        while not hold.exists() and time.monotonic()<until:time.sleep(.05)
        assert hold.exists()
        for row in (src,dst):
            newer=preview(client,hdr,row);assert newer['blockers'],newer
            assert delete(client,hdr,newer).status_code==400
        assert delete(client,hdr,pre).status_code==400
        unused=sdk.scaffold(tmp_path,'unused');assert delete(client,hdr,preview(client,hdr,unused)).status_code==200
    finally:release.touch()
    assert wait_graph(client,hdr)['status']=='completed'
    assert delete(client,hdr,preview(client,hdr,dst)).status_code==200


def test_real_cli_delete_through_live_coordinator(workspace,tmp_path,monkeypatch):
    client,hdr=setup_graph(workspace,tmp_path,monkeypatch);g,src,dst=make_graph(tmp_path);save_graph(client,hdr,g)
    cli._sync_update_files(ROOT,tmp_path)
    server=make_server('127.0.0.1',0,client.application,threaded=True)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    try:
        cfg=config.load();cfg['network']['port']=server.server_port;config.save(cfg);config.TOKEN_FILE.write_text(state.TOKEN)
        cmd=[sys.executable,str(tmp_path/'cli.py'),'cn','delete','sink']
        rc,out=terminal(cmd,b'n\n');assert rc!=0 and 'Referenced workflow' in out and (tmp_path/'custom_nodes'/'sink').exists(),out
        r=subprocess.run([sys.executable,str(tmp_path/'cli.py'),'--json','cn','delete','sink','--yes'],capture_output=True,text=True,timeout=30)
        assert r.returncode==0,r.stderr+' '+r.stdout
        assert json.loads(r.stdout)['deleted'] and not (tmp_path/'custom_nodes'/'sink').exists()
    finally:server.shutdown();thread.join(timeout=5)


def test_custom_delete_browser(workspace,tmp_path,monkeypatch):
    executable=os.environ.get('TNS_UI_BROWSER')
    if not executable:pytest.skip('Set TNS_UI_BROWSER')
    from playwright.sync_api import sync_playwright,expect
    client,hdr=setup_graph(workspace,tmp_path,monkeypatch);g,src,dst=make_graph(tmp_path);save_graph(client,hdr,g)
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=executable,headless=True,args=['--no-sandbox','--disable-dev-shm-usage','--disable-gpu'])
        try:
            page=browser.new_page(viewport={'width':1920,'height':1080});errors=[];page.on('pageerror',lambda ex:errors.append(str(ex)))
            page.add_init_script("localStorage.setItem('tn','isolated-graph-admin')")
            def serve(route):
                u=urlparse(route.request.url)
                if u.path=='/':return route.fulfill(status=200,content_type='text/html',body=(ROOT/'ui.html').read_bytes())
                if u.path.startswith('/assets/') and (ROOT/u.path.lstrip('/')).is_file():
                    mime='text/css' if u.path.endswith('.css') else 'application/javascript' if u.path.endswith('.js') else 'image/svg+xml'
                    return route.fulfill(status=200,content_type=mime,body=(ROOT/u.path.lstrip('/')).read_bytes())
                payload=route.request.post_data_json if route.request.method=='POST' else None
                with client.application.test_client() as c:
                    r=c.open(u.path+('?' + u.query if u.query else ''),method=route.request.method,headers=hdr,json=payload)
                    return route.fulfill(status=r.status_code,content_type='application/json',body=r.get_data())
            page.route('http://tns.test/**',serve);page.goto('http://tns.test/')
            page.get_by_role('button',name='Custom nodes',exact=True).click();page.locator('#custom-list button').filter(has_text='sink').click()
            page.locator('#custom-delete').click();expect(page.locator('#custom-delete-dialog')).to_be_visible();expect(page.locator('#custom-delete-workflows')).to_contain_text('Referenced workflow')
            page.locator('#custom-delete-cancel').click();expect(page.locator('#custom-title')).to_have_text('sink')
            page.locator('#custom-delete').click();page.locator('#custom-delete-confirm').click();expect(page.locator('#custom-status')).to_contain_text('Deleted sink')
            expect(page.locator('#custom-list button').filter(has_text='sink')).to_have_count(0);expect(page.locator('#custom-empty')).to_be_visible()
            assert not (tmp_path/'custom_nodes'/'sink').exists() and not errors,errors
        finally:browser.close()
