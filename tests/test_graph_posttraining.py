"""Native posttraining graphs use existing preparation, worker and model stores."""
import copy
import json
import time
import pytest
import torch

import config
import core
import inference
import job_events
import nodetorch
import server_graph_runtime as runtime
from test_posttraining import setup
from test_nodetorch import edge,workspace
from test_network_rework import isolated_net_server
from test_graph_execution import add_native


def graph(objective='sft',update='lora'):
    g=nodetorch.empty();g['name']='Posttraining'
    for node,op,p in (
        ('base','tns-load-model',{'model_ref':'base:merged'}),
        ('data','tns-dataset',{'ref':'file:dialogues.jsonl' if objective=='sft' else 'file:text.txt','token_budget':2048,'validation_fraction':.2,'seed':42}),
        ('prep','tns-posttrain-data',{'objective':objective}),
        ('update','tns-posttrain-update',{'update':update,'rank':2,'alpha':4}),
        ('opt','torch-optimizer',{'implementation':'SGD','options':{'lr':.003,'momentum':.9}}),
        ('sched','torch-scheduler',{'implementation':'StepLR','options':{'step_size':1,'gamma':.9}}),
        ('train','tns-posttrain',{'steps':2,'batch_size':2,'eval_rounds':2,'eval_batch_size':2}),
        ('infer','tns-inference',{'prompt':'User: How many?','max_tokens':3,'temperature':0.0}),
        ('download','tns-download-model',{})):
        add_native(g,node,op,p)
    g['edges']=[edge('e'+str(i),*ports) for i,ports in enumerate((
      ('base','artifact','prep','base'),('data','dataset','prep','dataset'),('prep','model','opt','model'),
      ('opt','optimizer','sched','optimizer'),('prep','prepared','train','prepared'),('update','update','train','update'),
      ('opt','optimizer','train','optimizer'),('sched','scheduler','train','scheduler'),
      ('train','artifact','infer','artifact'),('train','artifact','download','artifact')))]
    if update=='lora':
        for nid,op in [('adapter','tns-lora-adapter'),('compose','tns-compose-lora'),('adapter-download','tns-download-adapter')]:add_native(g,nid,op)
        g['edges'] += [edge('lora1','train','artifact','adapter','artifact'),edge('lora2','adapter','adapter','compose','adapter'),edge('lora3','adapter','adapter','adapter-download','adapter')]
    return nodetorch.validate(g)[0]


def wait_for(fn):
    until=time.monotonic()+15
    while time.monotonic()<until:
        x=fn()
        if x:return x
        time.sleep(.05)
    raise AssertionError('Timed out waiting for graph stage')


@pytest.mark.parametrize('objective,update',[('sft','full'),('sft','lora'),('continued','full'),('continued','lora')])
def test_real_posttraining_graph(tmp_path,monkeypatch,objective,update):
    import server_posttraining as post,server_preprocessing,prepared_peer,preprocessing_worker,posttraining_worker
    server,state,parent,tok,t=setup(tmp_path,monkeypatch)
    # Isolate all monitoring globals as well as worker state.
    for k,v in {'result':{},'curves':{},'worker_errors':{}}.items():monkeypatch.setattr(state,k,v)
    protocol=18 if objective=='continued' else 16
    caps=state.nodes['worker']['capabilities'];caps['protocol']=protocol;state.nodes['worker']['protocol']=protocol
    original=(parent/'merged.safetensors').read_bytes();settings=copy.deepcopy(state.settings['training']);old=post.load()
    peer=prepared_peer.Peer('http://127.0.0.1:8700',tmp_path/'worker'/'.tensornets')
    client=server.app.test_client();hdr={'X-Token':state.TOKEN}
    def invoke(path,body=None):
        with server.app.test_client() as c:
            r=c.get(path,headers=hdr) if body is None else c.post(path,headers=hdr,json=body)
            assert r.status_code==200,(path,r.data)
            return r.data
    def download(path,out,size):
        raw=invoke(path);assert len(raw)==size;out.write(raw)
    def poll(protocol=protocol):
        return json.loads(invoke('/api/poll',{'name':'worker','protocol':protocol,'capabilities':{**caps,'protocol':protocol},'device':'cpu','corpus_peer':peer.advertise()}))
    try:
        g=graph(objective,update)
        plan=runtime.compile_graph(g);assert plan['ready'],plan
        state.nodes['worker']['protocol']=15;assert not runtime.compile_graph(g)['ready'];state.nodes['worker']['protocol']=protocol
        bad=copy.deepcopy(g);bad['edges']=[e for e in bad['edges'] if e['to']['port']!='prepared'];assert not runtime.compile_graph(bad)['ready']
        client.post('/api/graph',headers=hdr,json={'action':'mode','enabled':True})
        before=client.get('/api/graph',headers=hdr).json
        saved=client.post('/api/graph',headers=hdr,json={'action':'apply','revision':before['revision'],'operations':[{'op':'replace','graph':g}]});assert saved.status_code==200,saved.data
        response=client.post('/api/graph',headers=hdr,json={'action':'run','revision':saved.json['revision']});assert response.status_code==200,response.data
        task=wait_for(lambda:poll().get('preprocessing_job'))
        preprocessing_worker.run(task,peer,invoke,download)
        wait_for(lambda:state.jobs.get('worker'))
        assert poll(15)['job'] is None
        job=wait_for(lambda:poll().get('job'));assert job['type']=='posttrain'
        assert job['graph_recipe']['optimizer']['implementation']=='SGD'
        def upload(path,file):
            r=client.post(path,headers={**hdr,'X-TNS-Event-Id':job['event_id']},data=file.read_bytes());assert r.status_code==200,(path,r.data)
        result=posttraining_worker.run(job,peer,invoke,download,'cpu','worker','fp32',upload)
        invoke('/api/job-done',{'name':'worker','job_id':job['job_id'],'event_id':job['event_id']})
        eid=response.json['event_id'];receipt=wait_for(lambda:(r if (r:=job_events.get(eid))['status']!='pending' else None))
        assert receipt['status']=='completed',receipt
        wait_for(lambda:not runtime._active_for_root())
        child=state.RUN/job['run_id'];assert (child/'merged.safetensors').is_file()
        assert (child/'adapter.zip').is_file()==(update=='lora')
        assert (parent/'merged.safetensors').read_bytes()==original and state.settings['training']==settings and post.load()==old
        assert (child/'tokenizer.json').read_bytes()==(parent/'tokenizer.json').read_bytes()
        row=runtime.latest(saved.json['workflow_id'],eid)
        assert row['node_results']['infer']['status']=='completed' and row['node_results']['download']['status']=='completed'
        metrics=runtime.node_metrics(saved.json['workflow_id'],eid,'train');assert metrics['available'] and metrics['loss']
        assert metrics['validation'][0]==pytest.approx([0,result['before_loss']])
        assert metrics['validation'][-1]==pytest.approx([job['steps'],result['after_loss']])
        assert metrics['memory']==[]
        import job_reports
        summary=job_reports.report_for(receipt)['training_reports'][0]
        assert summary['validation_loss']==pytest.approx(result['after_loss'])
        assert summary['tokens_processed_this_execution']>0
        assert summary['stage_parameters']>=result['trainable_parameters']

        if update=='lora':
            assert result['trainable_parameters']<core.count_parameters(t)['total']
            composed=row['node_results']['compose']['outputs']['artifact']['run_id']
            cm,*_=inference.load_merged_with_meta(state.RUN/composed/'merged.safetensors')
            trained,*_=inference.load_merged_with_meta(child/'merged.safetensors')
            x=torch.tensor([[2,3,4]]);torch.testing.assert_close(cm(x),trained(x))
            r=client.get('/api/graph',headers=hdr,query_string={'view':'download','workflow':saved.json['workflow_id'],'event_id':eid,'node':'adapter-download'})
            assert r.status_code==200 and r.data==(child/'adapter.zip').read_bytes()
            # Exact historical adapter reference fails closed if removed.
            (child/'adapter.zip').unlink()
            assert client.get('/api/graph',headers=hdr,query_string={'view':'download','workflow':saved.json['workflow_id'],'event_id':eid,'node':'adapter-download'}).status_code==400
    finally:peer.close()


def test_prepare_to_posttrain_chained_from_fresh_pretraining(tmp_path,monkeypatch,workspace):
    import prepared_peer,preprocessing_worker,posttraining_worker
    import server_state as state
    from test_graph_execution import setup_graph,graph as pretrain_graph,run_worker_job,start_graph
    client,hdr=setup_graph(workspace,tmp_path,monkeypatch)
    state.nodes['graph-worker'].update(protocol=18)
    state.nodes['graph-worker']['capabilities']['protocol']=18
    g=pretrain_graph('safetensors');p=graph('continued','full')
    for n in p['nodes']:
        if n['id']=='base':continue
        n['id']='post-'+n['id']
        if n['id']=='post-data':n['params']['ref']='file:graph.txt'
        g['nodes'].append(n)
    for e in p['edges']:
        e['id']='post-'+e['id']
        e['from']['node']='out' if e['from']['node']=='base' else 'post-'+e['from']['node']
        e['to']['node']='post-'+e['to']['node'];g['edges'].append(e)
    g=nodetorch.validate(g)[0]
    assert runtime.compile_graph(g)['ready'],runtime.compile_graph(g)
    bad=copy.deepcopy(g);next(n for n in bad['nodes'] if n['id']=='post-prep')['params']['objective']='sft'
    assert not runtime.compile_graph(bad)['ready']
    run=start_graph(client,hdr,g)
    base_job=run_worker_job(client,hdr,monkeypatch,18)
    peer=prepared_peer.Peer('http://127.0.0.1:8700',tmp_path/'worker'/'tns')
    caps={'protocol':18,'backend':'cpu','transformers_version':'5.27.1'}
    def invoke(path,body=None):
        with client.application.test_client() as c:
            r=c.get(path,headers=hdr) if body is None else c.post(path,headers=hdr,json=body)
            assert r.status_code==200,(path,r.data)
            return r.data
    def poll():return json.loads(invoke('/api/poll',{'name':'graph-worker','protocol':18,'device':'cpu','capabilities':caps,'corpus_peer':peer.advertise()}))
    def download(path,out,size):
        data=invoke(path);assert len(data)==size;out.write(data)
    try:
        task=wait_for(lambda:poll().get('preprocessing_job'))
        parent=state.RUN/base_job['run_id']/'merged.safetensors';before=parent.read_bytes()
        preprocessing_worker.run(task,peer,invoke,download)
        job=wait_for(lambda:poll().get('job'));assert job['type']=='posttrain'
        assert job['posttraining']['base_run']==base_job['run_id']
        def upload(path,file):
            r=client.post(path,headers={**hdr,'X-TNS-Event-Id':job['event_id']},data=file.read_bytes());assert r.status_code==200,r.data
        posttraining_worker.run(job,peer,invoke,download,'cpu','graph-worker','fp32',upload)
        invoke('/api/job-done',{'name':'graph-worker','job_id':job['job_id'],'event_id':job['event_id']})
        receipt=wait_for(lambda:(r if (r:=job_events.get(run['event_id']))['status']!='pending' else None))
        assert receipt['status']=='completed',receipt
        wait_for(lambda:not runtime._active_for_root());assert parent.read_bytes()==before
    finally:peer.close()


def test_graph_stop_cancels_only_its_preparation(tmp_path,monkeypatch):
    import server_preprocessing
    server,state,*_=setup(tmp_path,monkeypatch)
    state.nodes['worker']['protocol']=16;state.nodes['worker']['capabilities']['protocol']=16
    client=server.app.test_client();hdr={'X-Token':state.TOKEN}
    from test_graph_execution import start_graph
    assert client.post('/api/graph',headers=hdr,json={'action':'mode','enabled':True}).status_code==200
    run=start_graph(client,hdr,graph('sft','full'))
    active=wait_for(lambda:next(iter(server_preprocessing._active.values()),None))
    assert not server_preprocessing.cancel_receipt(active['id'],'wrong-event')
    wid=run['run']['workflow_id'];eid=run['event_id']
    stopped=client.post('/api/graph',headers=hdr,json={'action':'stop','workflow':wid,'event_id':eid})
    assert stopped.status_code==200,stopped.data
    wait_for(lambda:not runtime._active_for_root())
    assert job_events.get(eid)['status']=='stopped'
    assert job_events.get(active['event_id'])['status']=='cancelled'
    assert not server_preprocessing._active and not state.jobs


def test_posttraining_export_is_explicitly_source_only():
    import workflow_export
    file,name,mime=workflow_export.bundle(graph(),'python')
    assert file.export_status=='source-only'
    file.close()


def test_update_selection_and_typed_parameters_in_canvas(workspace):
    import os
    from pathlib import Path
    from urllib.parse import urlparse
    if not os.environ.get('TNS_UI_BROWSER'):pytest.skip('Set TNS_UI_BROWSER')
    from playwright.sync_api import sync_playwright,expect
    client,hdr=workspace;g=nodetorch.empty()
    add_native(g,'update','tns-posttrain-update')
    assert client.post('/api/graph',headers=hdr,json={'action':'mode','enabled':True}).status_code==200
    from test_graph_execution import save_graph
    save_graph(client,hdr,g)
    root=Path(__file__).resolve().parents[1]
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
            page.locator('#graph-nav').click()
            page.locator('#graph-node-update .graph-node-head strong').click()
            inspector=page.locator('#graph-inspector')
            expect(inspector.get_by_label('update',exact=True)).to_have_value('full')
            expect(inspector.get_by_label('LoRA target modules')).to_have_count(0)
            inspector.get_by_label('update',exact=True).select_option('lora')
            expect(inspector.get_by_label('LoRA target modules')).to_be_visible()
            inspector.get_by_label('LoRA target modules').fill('q_proj\nk_proj\nv_proj')
            inspector.get_by_label('rank',exact=True).click()
            page.keyboard.press('Control+s');expect(page.locator('#graph-status')).to_contain_text('Saved revision')
            saved=client.get('/api/graph',headers=hdr).json['graph']['nodes'][0]['params']
            assert saved['update']=='lora' and saved['target_modules']==['q_proj','k_proj','v_proj']
            assert not errors,errors
        finally:browser.close()
