"""Typed graph adapters for the existing posttraining and preparation services.

The graph owns an immutable recipe, not a second persisted operator config.
Only the explicit preparation node may tokenize data; training consumes its
verified output. Existing Torch optimizer/scheduler nodes are reused.
"""
import copy

import config
import job_events
import nodetorch_ops as ops
import server_graph_artifacts as artifacts
import server_posttraining as post
import server_preprocessing as prep
import server_state as state


def _dataset(raw,p):
    if raw.get("type")!="RawDataset":raise ValueError("Connect an original Dataset Library or Acquire Dataset output")
    return dict(dataset=raw["ref"],token_budget=p["token_budget"],token_budget_mode=p["token_budget_mode"],
                val_ratio=p["validation_fraction"],seed=p["seed"],allow_partial=raw["allow_partial"])


def _execution(inputs):
    return inputs.get('execution',{'strategy':'single','workers':[]})


def _worker(t,d,execution,*,preparing=False):
    with state.lock:
        names=ops.context_workers(execution,sorted(state.settings['workers']),state.local_worker_name)
        reasons=[]
        for name in names:
            minimum=max(ops.GRAPH_POSTTRAIN_PROTOCOL,getattr(__import__('preprocessing'),'BUDGET_PROTOCOL',18)) if preparing and d['objective']=='continued' else ops.GRAPH_POSTTRAIN_PROTOCOL
            if state.nodes.get(name,{}).get('protocol',0)<minimum:
                reasons.append(name+': graph posttraining needs protocol '+str(minimum));continue
            reason=post.worker_error(name,t,d)
            if not reason:return name
            reasons.append(name+': '+reason)
        raise ValueError('; '.join(reasons) or 'No compatible posttraining worker')


def _validate_base(base,d):
    if base.get('format')!='safetensors' or not base.get('dense'):
        raise ValueError('Posttraining requires saved dense Safetensors; connect Save Model with Safetensors')
    if base.get('model_ref'):
        _,_,_,t,tok=artifacts.inspect_artifact(base)
        if d['objective']=='sft' and (tok.type!='bpe' or tok.eos_id is None):raise ValueError('SFT needs a base BPE tokenizer with EOS')
        return t
    # An upstream training or merge stage has not executed yet. Its declared
    # shape is known; artifact and data identities are verified again at runtime.
    t=base.get('training')
    if not t:raise ValueError('Upstream model has no declared training architecture')
    if d['objective']=='sft' and t['tokenizer']['type']!='bpe':raise ValueError('SFT needs a base BPE tokenizer with EOS')
    return t


def _dataset_identity(d):
    import server_data,server_corpus,corpus_store
    if d['dataset'].startswith('prepared:'):
        r=server_corpus.result(d['dataset'].split(':',1)[1])
        if not r.get('tiles') or (not r.get('complete') and not d['allow_partial']):raise ValueError('Dataset is incomplete')
        return {'tiles':[{k:x[k] for k in ('sha256','size_bytes','format')} for x in r['tiles']]}
    path,kind,_=server_data.resolve_local(d['dataset'])
    if kind=='shards':raise ValueError('Select original text or instruction records, not token shards')
    # Use the same content-identity cache as explicit dataset preparation.
    st=path.stat();digest,size=prep._file_identity(str(path),(st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns))
    if not size:raise ValueError('Empty posttraining dataset')
    return {'sha256':digest,'size_bytes':size}


def plan_data(ctx,key,inputs):
    base=inputs['base'];p=ctx['nodes'][key]['params']
    raw=inputs['dataset']
    d=post.validate({**_dataset(raw,p),**{k:p[k] for k in ("objective","sequence_length")},'base_model':base.get('model_ref','')})
    t=_validate_base(base,d)
    source_identity=None if raw.get("pending") else _dataset_identity(d)
    post.sequence_length(t,d)
    if base.get('model_ref') and not raw.get("pending"):
        _,_,_,t,_=post.training_for(d)
        prep.snapshot(t,d['objective'],post.sequence_length(t,d))
    execution=_execution(inputs);worker=_worker(t,d,execution,preparing=True)
    return {'outputs':{'prepared':{'config':d,'base':base,'training':t,'source_identity':source_identity},'model':{'node':key,'type':'Model'}},
            'placement':{'worker':worker,'execution_context':execution}}


def plan_update(ctx,key,inputs):
    d=post.validate(ctx['nodes'][key]['params'])
    return {'outputs':{'update':{k:d[k] for k in ('update','rank','alpha','dropout','target_modules')}}}


def _recipe(ctx,key,inputs):
    node=ctx['nodes'][key];links=ctx['links'];nodes=ctx['nodes']
    data=links[key]['prepared'][0];opt=links[key]['optimizer'][0];sched=links[key]['scheduler'][0]
    if (nodes[data]['operation']!='tns-posttrain-data' or nodes[opt]['operation']!='torch-optimizer' or nodes[sched]['operation']!='torch-scheduler'
        or links[opt].get('model')!=(data,'model') or links[sched].get('optimizer')!=(opt,'optimizer')):
        raise ValueError('Optimizer must use the model output of the same preparation node; scheduler must use that optimizer')
    optimizer=copy.deepcopy(nodes[opt]['params']);scheduler=copy.deepcopy(nodes[sched]['params'])
    effective=ops.probe(optimizer,scheduler,node['params']['steps'])
    d=post.validate({**inputs['prepared']['config'],**inputs['update'],**node['params'],
        'lr':effective.get('lr',post.DEFAULTS['lr']),'weight_decay':effective.get('weight_decay',0.0)})
    return d,{'optimizer':optimizer,'scheduler':scheduler}


def plan_train(ctx,key,inputs):
    d,recipe=_recipe(ctx,key,inputs);p=inputs['prepared'];t=p['training']
    if d['update']=='lora' and t['model']['arch_type']!='qwen3':raise ValueError('LoRA currently supports Qwen3')
    execution=_execution(inputs);worker=_worker(t,d,execution)
    base=p['base'];predicted={k:v for k,v in base.items() if k not in ('model_ref','run_id','revision','filename','variant','bytes')}
    predicted.update(format='safetensors',dense=True,training=t,has_adapter=d['update']=='lora')
    return {'outputs':{'artifact':predicted},'post_recipe':recipe,'post_config':d,'placement':{'worker':worker,'execution_context':execution}}


def _wait(ex,event):
    while True:
        ex.check_stop()
        receipt=job_events.get(event)
        if not receipt:raise RuntimeError('Execution receipt disappeared')
        if receipt['status']!='pending':break
        ex.stop_flag.wait(.15)
    if receipt['status']!='completed':raise RuntimeError(receipt.get('message') or receipt['status'])
    return receipt


def run_data(ex,key,inputs):
    from server_graph_runtime import GraphStopped
    base=inputs['base'];artifacts.inspect_artifact(base)
    from graph_data_jobs import inspect_raw
    raw=inspect_raw(inputs['dataset'])
    p=ex.plan['plans'][key];predicted=p['outputs']['prepared']
    d=post.validate({**predicted['config'],'base_model':base['model_ref'],'dataset':raw['ref'],'allow_partial':raw['allow_partial']})
    source_identity=_dataset_identity(d)
    if predicted['source_identity'] is not None and source_identity!=predicted['source_identity']:raise ValueError('Posttraining source changed after graph preflight')
    _,_,_,t,tok=post.training_for(d);seq=post.sequence_length(t,d)
    d['worker']=_worker(t,d,p['placement']['execution_context'],preparing=True)
    ex.row['worker']=d['worker'];ex.row['node_results'][key]['worker']=d['worker'];ex.persist()
    spec,_,_=prep.snapshot(t,d['objective'],seq)
    product=prep.lookup(t,require=False,spec=spec)
    if product is None or product.get('deduplicate_requested'):
        receipt=prep.start(d['worker'],False,training=t,post_objective=d['objective'],sequence_length=seq,exclusive=True)
        if receipt.get('event_id'):
            ex.row['node_results'][key].update(worker=d['worker'],preparation_id=receipt['id'],preparation_event_id=receipt['event_id'])
            ex.persist()
            try:_wait(ex,receipt['event_id'])
            except GraphStopped:
                prep.cancel_receipt(receipt['id'],receipt['event_id']);raise
        product=prep.lookup(t,spec=spec)
    if product['tokenizer_hash']!=tok.sha256():raise ValueError('Prepared tokenizer differs from base')
    artifacts.inspect_artifact(base)
    if _dataset_identity(d)!=source_identity:raise ValueError('Posttraining source changed during preparation')
    result={'config':d,'base':base,'recipe_id':product['recipe_id']}
    return {'prepared':result,'model':{'node':key,'type':'Model'}}


def run_train(ex,key,inputs):
    from server_graph_runtime import GraphStopped
    p=ex.plan['plans'][key];prepared=inputs['prepared'];base=prepared['base']
    d=post.validate({**p['post_config'],'base_model':base['model_ref'],'dataset':prepared['config']['dataset'],'allow_partial':prepared['config']['allow_partial']})
    _,_,_,t,_=post.training_for(d)
    d['worker']=_worker(t,d,p['placement']['execution_context'])
    ex.check_stop()
    result=post.start(d,graph_recipe=p['post_recipe'],base_ref=base,expected_preparation=prepared['recipe_id'],
        graph_context={'workflow_id':ex.wid,'revision':ex.revision,'event_id':ex.row['event_id'],'node':key,'optimizer':p['post_recipe']['optimizer'],'scheduler':p['post_recipe']['scheduler']})
    rid=result['run_id'];eid=result['event_id']
    ex.row.update(run_id=rid,worker=d['worker'],stage='tns-posttrain')
    ex.row['node_results'][key].update(run_id=rid,worker=d['worker'],training_event_id=eid,training_job_id=result['job_id'],execution_context=p['placement']['execution_context'])
    ex.persist()
    try:_wait(ex,eid)
    except GraphStopped:
        import server_training
        server_training.stop_training_jobs(d['worker']);raise
    ref=artifacts.resolve(rid+':merged')[0]
    ex.row['artifact']=ref['filename']
    return {'artifact':ref}


def adapter_ref(rid):
    import server_model_import as imports
    import server_training
    from server_openai import artifact_revision
    path=imports.adapter_path(rid)
    lineage=server_training.load_run_meta(rid).get('posttraining') or {}
    if lineage.get('update')!='lora':raise ValueError('Run has no verified LoRA adapter')
    return {'kind':'adapter','run_id':rid,'filename':'adapter.zip','revision':artifact_revision(path),'base_run':lineage['base_run'],'base_sha256':lineage['base_sha256']}


def inspect_adapter(ref):
    import server_model_import
    if adapter_ref(ref['run_id'])!=ref:raise ValueError('LoRA adapter changed; reload graph')
    return server_model_import.adapter_path(ref['run_id'])


def plan_adapter(ctx,key,inputs):
    base=inputs['artifact']
    if base.get('model_ref'):
        return {'outputs':{'adapter':adapter_ref(base['run_id'])}}
    if not base.get('has_adapter'):raise ValueError('Connect a LoRA posttraining result, not a Full update')
    return {'outputs':{'adapter':{'kind':'adapter','training':base['training'],'vocab_size':base['vocab_size'],'arch_hash':base['arch_hash'],'tokenizer_sha256':base.get('tokenizer_sha256')}}}


def plan_load_adapter(ctx,key,inputs):
    return {'outputs':{'adapter':adapter_ref(ctx['nodes'][key]['params']['adapter_run'])}}


def plan_compose(ctx,key,inputs):
    if inputs.get('execution',{}).get('strategy','coordinator')!='coordinator':raise ValueError('Adapter composition runs on the Coordinator')
    ref=inputs['adapter']
    if ref.get('run_id'):
        import corpus_store
        inspect_adapter(ref)
        _,_,path,t,tok=post.base_run(ref['base_run']+':merged')
        if corpus_store.hash_file(path)[0]!=ref['base_sha256']:raise ValueError('Adapter requires its exact original base weights')
        predicted={'training':t,'vocab_size':tok.vocab_size,'arch_hash':config.arch_hash(t),'tokenizer_sha256':tok.sha256()}
    else:predicted={k:v for k,v in ref.items() if k!='kind'}
    return {'outputs':{'artifact':{**predicted,'format':'safetensors','dense':True}}}


def run_adapter(ex,key,inputs):
    artifacts.inspect_artifact(inputs['artifact'])
    return {'adapter':adapter_ref(inputs['artifact']['run_id'])}


def run_load_adapter(ex,key,inputs):
    ref=ex.plan['plans'][key]['outputs']['adapter'];inspect_adapter(ref)
    return {'adapter':ref}


def run_compose(ex,key,inputs):
    import server_model_import
    ref=inputs['adapter'];inspect_adapter(ref)
    result=server_model_import.compose(ref['run_id'],expected_revision=ref['revision'],background=False)
    _wait(ex,result['event_id'])
    out=artifacts.resolve(result['model'])[0]
    ex.row['artifact']=out['filename']
    return {'artifact':out}


def run_download_adapter(ex,key,inputs):
    ref=inputs['adapter'];inspect_adapter(ref)
    ex.row['node_results'][key]['download']=ref
    return {}
