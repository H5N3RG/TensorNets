"""One operator contract: compact terminal, exact approval, and actionable UI counts."""
import json
import os
import pty
import select
import subprocess
import sys
import time
import pytest
import cli
import server_agent
import server_state as state
from tensornets.extensions import custom_nodes as sdk
from test_custom_nodes import ROOT
from test_nodetorch import workspace
from test_network_rework import isolated_net_server
from test_graph_execution import setup_graph


def terminal(command,answer=None):
    master,slave=pty.openpty()
    p=subprocess.Popen(command,stdin=slave,stdout=slave,stderr=slave)
    os.close(slave);out=b'';deadline=time.monotonic()+30
    try:
        while time.monotonic()<deadline:
            if not select.select([master],[],[],0.1)[0]:continue
            try:data=os.read(master,65536)
            except OSError:break
            if not data:break
            out+=data
            if answer is not None and b'[y/N]' in out: os.write(master,answer);answer=None
        return p.wait(timeout=5),out.decode(errors='replace')
    finally:
        os.close(master)
        if p.poll() is None:p.kill();p.wait()


def test_terminal_hybrid_and_approval(tmp_path):
    target=tmp_path/'install';target.mkdir();cli._sync_update_files(ROOT,target)
    one=sdk.scaffold(target,'first');sdk.scaffold(target,'second')
    cmd=[sys.executable,str(target/'cli.py')]
    rc,out=terminal(cmd+['nodes']);assert rc==0,out
    assert 'Needs approval' in out and 'first' in out and 'manifest' not in out and len(out.splitlines())<=8
    r=subprocess.run(cmd+['--json','nodes'],text=True,capture_output=True,timeout=30)
    assert r.returncode==0,r.stderr;assert json.loads(r.stdout)[0]['manifest']
    legacy=subprocess.run(cmd+['custom-node','list'],text=True,capture_output=True,timeout=30)
    assert json.loads(legacy.stdout)==json.loads(r.stdout)
    missing=subprocess.run(cmd+['approve','first'],text=True,capture_output=True,timeout=30)
    assert missing.returncode and not sdk.inspect(target,'first')['trusted']
    rc,out=terminal(cmd+['approve','first'],b'y\n');assert rc==0,out
    assert one['digest'] in out and sdk.inspect(target,'first')['trusted']
    r=subprocess.run(cmd+['--json','approve','second','--yes'],text=True,capture_output=True,timeout=30)
    assert r.returncode==0,r.stderr;assert json.loads(r.stdout)['trusted']


def test_panel_exact_approval_and_agent_denial(workspace,tmp_path,monkeypatch):
    client,hdr=setup_graph(workspace,tmp_path,monkeypatch)
    row=sdk.scaffold(tmp_path,'owner-review');route='/api/operator/custom-node-approval'
    request={'action':'review','package':row['package'],'digest':row['digest']}
    assert client.post(route,json=request).status_code==403
    assert client.post(route,json=request,headers={**hdr,'X-TNS-Internal-Agent':'1'}).status_code==403
    with pytest.raises(ValueError,match='Agent cannot'):server_agent._internal_api('POST',route,request)
    with pytest.raises(ValueError):server_agent._agent_tool_tns({'command':'tns custom-node trust owner-review'})
    assert client.get('/api/attention',headers=hdr).json['counts']['custom-nodes']==1
    review=client.post(route,json=request,headers=hdr);assert review.status_code==200,review.json
    challenge=review.json['challenge']; assert any(f['path']=='node.py' for f in review.json['review_files'])
    approval={**request,'action':'approve','challenge':challenge,'reviewed':True}
    row=sdk.save(tmp_path,row['package'],'node.py',row['files']['node.py']+'\n# changed\n',row['digest'])
    assert client.post(route,json=approval,headers=hdr).status_code==400
    assert not sdk.inspect(tmp_path,row['package'])['trusted']
    request['digest']=row['digest'];review=client.post(route,json=request,headers=hdr).json
    approval={**request,'action':'approve','challenge':review['challenge'],'reviewed':True}
    assert client.post(route,json=approval,headers=hdr).json['trusted']
    assert client.post(route,json=approval,headers=hdr).status_code==400
    assert client.get('/api/attention',headers=hdr).json['counts']['custom-nodes']==0
    assert client.post(route,json={**request,'action':'revoke'},headers=hdr).status_code==200
    assert not sdk.inspect(tmp_path,row['package'])['trusted']
    assert client.get('/api/attention',headers=hdr).json['counts']['custom-nodes']==0


def test_attention_real_local_states(workspace,tmp_path,monkeypatch):
    client,hdr=setup_graph(workspace,tmp_path,monkeypatch)
    import server_corpus,server_model_import
    base=server_model_import.root();(base/'staged-model').mkdir(parents=True)
    (base/'staged-model'/'config.json').write_text('{}');(base/'staged-model'/'model.safetensors').write_bytes(b'')
    (base/'native').mkdir();(base/'native'/'model.safetensors').write_bytes(b'')
    monkeypatch.setattr(server_corpus,'status',lambda:{'builds':[{'id':'failed-data','manifest_url':'https://example.test/manifest','status':'failed','message':'Retry download','created_at':'2027-01-01'}]})
    monkeypatch.setattr(server_agent.agent_harness,'list_sessions',lambda:[{'id':'agent-session','title':'Example request','has_pending_approval':True}])
    r=client.get('/api/attention',headers=hdr).json
    assert r['counts']['inference']==r['counts']['data']==r['counts']['agent']==1,r
    notice=r['tabs']['data'][0];assert notice['target']=='failed-data'
    dismissed=client.post('/api/attention',headers=hdr,json={'action':'dismiss','id':notice['id']});assert dismissed.status_code==200,dismissed.json
    assert dismissed.json['counts']['data']==0
    assert client.get('/api/attention',headers=hdr).json['counts']['data']==0


def test_graph_preflight_badge_and_revision(workspace,tmp_path,monkeypatch):
    client,hdr=setup_graph(workspace,tmp_path,monkeypatch)
    status=client.get('/api/graph?view=status',headers=hdr).json
    result=client.post('/api/graph',headers=hdr,json={'action':'preflight','revision':status['revision']}).json
    assert not result['ready']
    attention=client.get('/api/attention',headers=hdr).json
    assert attention['counts']['graph']==1,attention
    assert 'valid source' in attention['tabs']['graph'][0]['message']
    changed=client.post('/api/graph',headers=hdr,json={'action':'new','name':'New graph'})
    assert changed.status_code==200
    assert client.get('/api/attention',headers=hdr).json['counts']['graph']==0
