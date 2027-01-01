"""One independent library recipe prepares real tokens consumed by the Graph."""
import copy
import json
import shlex
import time
import os
from pathlib import Path
from urllib.parse import urlparse

import pytest
import server_graph_runtime as runtime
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
from test_graph_execution import setup_graph,graph,run_worker_job,start_graph,wait_graph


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


def prepared_graph():
    g=graph('checkpoint')
    next(n for n in g['nodes'] if n['id']=='data')['params'].update(token_budget=2048,validation_fraction=.1,seed=0)
    next(n for n in g['nodes'] if n['id']=='tokens')['params'].update(type='bpe',vocab_size=512)
    return g


def test_library_preparation_and_graph_execution(workspace,tmp_path,monkeypatch):
    client,hdr=setup_graph(workspace,tmp_path,monkeypatch)
    state.nodes['graph-worker'].update(protocol=18);state.nodes['graph-worker']['capabilities']['protocol']=18
    before=copy.deepcopy(state.settings['training']);post_before=server_posttraining.load()
    r=client.get('/api/data/library',headers=hdr).json
    assert next(f for f in r['files'] if f['ref']==RECIPE['ref'])['graph_selectable']
    assert not runtime.compile_graph(prepared_graph())['ready']
    command='tns corpus preparation --recipe '+shlex.quote(json.dumps(RECIPE))
    assert server_agent._agent_tool_tns({'command':command})['status']=='not_prepared'
    assert client.post('/api/data/preprocessing',json={'action':'status','recipe':RECIPE}).status_code==403
    response=client.post('/api/data/preprocessing',headers=hdr,json={'action':'prepare','recipe':RECIPE,'worker':'graph-worker'});assert response.status_code==200,response.data
    assert response.json['status']=='queued' and state.settings['training']==before and not state.jobs
    peer=make_peer(tmp_path)
    try:
        task=finish_preparation(client,hdr,peer)
        status=client.post('/api/data/preprocessing',headers=hdr,json={'action':'status','recipe':RECIPE}).json
        assert status['status']=='complete' and status['id']==task['id']
        listed=server_agent._agent_tool_tns({'command':'tns corpus preparation --ref file:graph.txt'})['preparations']
        assert len(listed)==1 and listed[0]['id']==status['id'] and listed[0]['library_recipe']['ref']==RECIPE['ref']
        assert runtime.compile_graph(prepared_graph())['ready']
        bad=prepared_graph();next(n for n in bad['nodes'] if n['id']=='model')['params']['ctx_len']=64
        assert not runtime.compile_graph(bad)['ready']
        monkeypatch.setattr(node,'_prepared_peer',peer)
        start_graph(client,hdr,prepared_graph());job=run_worker_job(client,hdr,monkeypatch,16)
        receipt=wait_graph(client,hdr);assert receipt['status']=='completed',receipt
        assert job['token_preparation']['recipe_id']==status['id'] and (state.RUN/job['run_id']/'trunk.pt').is_file()
        assert state.settings['training']==before and server_posttraining.load()==post_before
    finally:peer.close()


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


def test_dataset_workspace_browser_and_graph_insert(workspace,tmp_path,monkeypatch):
    if not os.environ.get('TNS_UI_BROWSER'):pytest.skip('Set TNS_UI_BROWSER')
    from playwright.sync_api import sync_playwright,expect
    client,hdr=setup_graph(workspace,tmp_path,monkeypatch)
    state.nodes['graph-worker'].update(protocol=18);state.nodes['graph-worker']['capabilities']['protocol']=18
    before=copy.deepcopy(state.settings['training']);root=Path(__file__).resolve().parents[1]
    peer=make_peer(tmp_path)
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=os.environ['TNS_UI_BROWSER'],headless=True,args=['--no-sandbox','--disable-dev-shm-usage','--disable-gpu'])
        try:
            page=browser.new_page(viewport={'width':1800,'height':1000},reduced_motion='reduce')
            errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
            page.add_init_script("localStorage.setItem('tn','isolated-graph-admin')")
            def serve(route):
                u=urlparse(route.request.url)
                if u.path=='/':return route.fulfill(status=200,content_type='text/html',body=(root/'ui.html').read_bytes())
                if u.path.startswith('/assets/') and (root/u.path.lstrip('/')).is_file():
                    mime='text/css' if u.path.endswith('.css') else 'application/javascript' if u.path.endswith('.js') else 'image/svg+xml'
                    return route.fulfill(status=200,content_type=mime,body=(root/u.path.lstrip('/')).read_bytes())
                payload=route.request.post_data_json if route.request.method=='POST' else None
                with client.application.test_client() as c:
                    r=c.open(u.path+('?' + u.query if u.query else ''),method=route.request.method,headers=hdr,json=payload)
                    route.fulfill(status=r.status_code,content_type=r.content_type,body=r.get_data());r.close()
            page.route('http://tns.test/**',serve);page.goto('http://tns.test/')
            page.locator('nav [data-page=data]').click()
            expect(page.locator('#page-data .dataset-workspace')).to_have_count(1)
            expect(page.locator('#page-data .card')).to_have_count(0)
            page.locator('[data-library-ref="file:graph.txt"]').click()
            expect(page.locator('#data-library-reference')).to_have_value('file:graph.txt')
            expect(page.locator('#data-library-preview')).to_contain_text('Tiny reproducible graph training corpus')
            page.screenshot(path=str(tmp_path/'library.png'))
            page.locator('#data-library-prepare').click()
            expect(page.locator('#prep-ref')).to_have_value('file:graph.txt')
            expect(page.locator('#prep-base-field')).to_be_hidden()
            page.locator('#prep-objective').select_option('sft');expect(page.locator('#prep-base-field')).to_be_visible();expect(page.locator('#prep-tokenizer-field')).to_be_hidden()
            page.locator('#prep-objective').select_option('pretraining');expect(page.locator('#prep-base-field')).to_be_hidden()
            for id,value in [('prep-vocab','512'),('prep-context','32'),('prep-token-budget','2048'),('prep-validation','0.1')]:
                page.locator('#'+id).fill(value);page.locator('#'+id).press('Tab')
            expect(page.locator('#prep-status')).to_contain_text('not_prepared')
            page.locator('#prep-start').click();expect(page.locator('#prep-status')).to_contain_text('queued')
            finish_preparation(client,hdr,peer)
            page.locator('#prep-refresh').click();expect(page.locator('#prep-status')).to_contain_text('complete')
            expect(page.locator('#prep-variants button')).to_have_count(1)
            page.screenshot(path=str(tmp_path/'preparation.png'))
            page.locator('#prep-graph').click()
            expect(page.locator('#page-graph')).to_be_visible();expect(page.locator('.graph-node.core')).to_have_count(1)
            expect(page.locator('.graph-edge')).to_have_count(0)
            page.keyboard.press('Control+s');expect(page.locator('#graph-status')).to_contain_text('Saved revision')
            g=client.get('/api/graph',headers=hdr).json['graph']
            prepared=next(n for n in g['nodes'] if n['operation']=='tns-prepared-dataset')
            items=client.get('/api/data/preprocessing?view=library',headers=hdr).json['preparations']
            exact=next(row for row in items if row['id']==prepared['params']['preparation_id'])
            assert prepared['params']['preparation_sha256']==exact['result_sha256']
            assert exact['library_recipe']['ref']=='file:graph.txt' and exact['library_recipe']['token_budget']==2048
            # Complete the actual UI-created graph using only the pinned prepared
            # artifact and tokenizer, not a second tokenizer definition.
            rest=prepared_graph();mapping={'tokens':prepared['id']}
            g['nodes'] += [n for n in rest['nodes'] if n['id'] not in ('data','tokens')]
            for e in rest['edges']:
                if e['from']['node']=='data':continue
                for end in ('from','to'):e[end]['node']=mapping.get(e[end]['node'],e[end]['node'])
                g['edges'].append(e)
            monkeypatch.setattr(node,'_prepared_peer',peer)
            start_graph(client,hdr,g);job=run_worker_job(client,hdr,monkeypatch,16)
            assert wait_graph(client,hdr)['status']=='completed'
            assert (state.RUN/job['run_id']/'trunk.pt').is_file()
            assert state.settings['training']==before and not errors,errors
        finally:browser.close();peer.close()


def test_library_sft_recipe_is_reused_by_graph_without_classic_save(tmp_path,monkeypatch):
    from test_posttraining import setup
    from test_graph_posttraining import graph as post_graph,wait_for
    import job_events
    server,st,*_=setup(tmp_path,monkeypatch)
    st.nodes['worker']['protocol']=16;st.nodes['worker']['capabilities']['protocol']=16
    client=server.app.test_client();hdr={'X-Token':st.TOKEN};before=server_posttraining.load()
    r={'ref':'file:dialogues.jsonl','objective':'sft','base_model':'base:merged','context_length':0,'token_budget':2048,'validation_fraction':.2,'seed':42}
    response=client.post('/api/data/preprocessing',headers=hdr,json={'action':'prepare','recipe':r,'worker':'worker'})
    assert response.status_code==200,response.data
    peer=make_peer(tmp_path)
    try:
        task=finish_preparation(client,hdr,peer,'worker')
        ret=client.post('/api/data/preprocessing',headers=hdr,json={'action':'status','recipe':r}).json
        assert ret['status']=='complete' and ret['id']==task['id']
        assert server_posttraining.load()==before
        client.post('/api/graph',headers=hdr,json={'action':'mode','enabled':True})
        result=start_graph(client,hdr,post_graph('sft','full'))
        job=wait_for(lambda:st.jobs.get('worker'))
        assert job['token_preparation']['recipe_id']==task['id'] and not server_preprocessing._active
        event=result['event_id'];wid=result['run']['workflow_id']
        stop=client.post('/api/graph',headers=hdr,json={'action':'stop','workflow':wid,'event_id':event})
        assert stop.status_code==200,stop.data
        wait_for(lambda:not runtime._active_for_root());assert job_events.get(event)['status']=='stopped'
        assert server_posttraining.load()==before
    finally:peer.close()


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
