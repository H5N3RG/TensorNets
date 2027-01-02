"""One independent library recipe prepares real tokens consumed by the Graph."""
import copy
import json
import shlex
import time
import os
from pathlib import Path
from urllib.parse import urlparse

import pytest
import server_state as state
import server_preprocessing
import server_posttraining
import server_agent
import config
import node
import prepared_peer
import preprocessing_worker
from test_nodetorch import workspace
from test_network_rework import isolated_net_server
from workspace_fixtures import setup_workspace as setup_graph


RECIPE={"ref":"file:graph.txt","objective":"pretraining","tokenizer_type":"bpe","vocab_size":512,"context_length":32,
        "token_budget":2048,"validation_fraction":.1,"seed":0,"allow_partial":False}


def make_peer(tmp_path):return prepared_peer.Peer('http://127.0.0.1:8700',tmp_path/'worker'/'.tensornets')


def finish_preparation(client,hdr,peer,worker='graph-worker'):
    caps={'backend':'cpu','protocol':18,'transformers_version':'5.27.1','peft_version':'0.22.0'}
    r=client.post('/api/poll',headers=hdr,json={'name':worker,'protocol':18,'capabilities':caps,'device':'cpu','corpus_peer':peer.advertise()})
    assert r.status_code==200,r.data
    task=r.json['preprocessing_job'];assert task,r.json
    def invoke(path,body=None):
        with client.application.test_client() as c:
            r=c.get(path,headers=hdr) if body is None else c.post(path,headers=hdr,json=body)
            assert r.status_code==200,(path,r.data)
            return r.data
    def download(path,out,size):
        raw=invoke(path);assert len(raw)==size;out.write(raw)
    preprocessing_worker.run(task,peer,invoke,download)
    return task


def test_library_recipe_cancel_is_exact_and_classic_config_unchanged(workspace,tmp_path,monkeypatch):
    client,hdr=setup_graph(workspace,tmp_path,monkeypatch)
    state.nodes['graph-worker'].update(protocol=18);state.nodes['graph-worker']['capabilities']['protocol']=18
    before=copy.deepcopy(state.settings['training'])
    recipe=RECIPE|{'seed':1}
    r=server_agent._agent_tool_tns({'command':'tns corpus prepare --worker graph-worker --recipe '+shlex.quote(json.dumps(recipe))})
    assert r['status']=='queued'
    wrong=client.post('/api/data/preprocessing',headers=hdr,json={'action':'cancel','recipe':RECIPE}).json
    assert wrong['status']=='not_running'
    stop=server_agent._agent_tool_tns({'command':'tns corpus prepstop --recipe '+shlex.quote(json.dumps(recipe))})
    assert stop['status']=='cancelled' and not server_preprocessing._active and state.settings['training']==before
    for bad in (RECIPE|{'ref':'current'},RECIPE|{'ref':'file:../outside.txt'},RECIPE|{'token_budget':0}):
        assert client.post('/api/data/preprocessing',headers=hdr,json={'action':'prepare','recipe':bad}).status_code==400


def test_library_recipe_cli_request_contract(monkeypatch,capsys):
    import cli,agent_tns,argparse
    requests=[]
    monkeypatch.setattr(config,'token',lambda:'test')
    monkeypatch.setattr(config,'load',config.defaults)
    monkeypatch.setattr(cli,'_cli_coord_request',lambda url,token,method,path,payload=None:requests.append((method,path,payload)) or {'ok':True})
    parser=argparse.ArgumentParser();agent_tns.add_operator_arguments(parser,'corpus prepare')
    args=parser.parse_args(['--recipe',json.dumps(RECIPE),'--worker','graph-worker']);args.action='prepare';cli.cmd_corpus(args)
    assert requests[-1]==('POST','/api/data/preprocessing',{'action':'prepare','recipe':RECIPE,'worker':'graph-worker','deduplicate':False})
    parser=argparse.ArgumentParser();agent_tns.add_operator_arguments(parser,'corpus preparation')
    args=parser.parse_args(['--ref','file:graph.txt']);args.action='preparation';cli.cmd_corpus(args)
    assert requests[-1]==('GET','/api/data/preprocessing?ref=file%3Agraph.txt',None)
    args=parser.parse_args(['--library']);args.action='preparation';cli.cmd_corpus(args)
    assert requests[-1]==('GET','/api/data/preprocessing?view=library',None)
