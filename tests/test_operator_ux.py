import pytest
import server_agent
from test_network_rework import isolated_net_server
from test_nodetorch import workspace
from workspace_fixtures import setup_workspace as setup_graph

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
