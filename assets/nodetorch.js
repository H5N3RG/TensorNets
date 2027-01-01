/* Shared revisioned workflow editor. Source code is inert text, never evaluated. */
window.NodeTorch=(()=>{
  const el=id=>document.getElementById(id);
  const copy=x=>JSON.parse(JSON.stringify(x));
  let revision=null,graph=null,catalog={},selected=null,pending=null,dirty=false,busy=false,fetching=false,lastCheck=0,remoteRevision=null,zoom=1,panX=0,panY=0,gesture=null;
  let rootGraph=null,workflowId=null,workflows=[],trail=[],multi=new Set(),mapFrame=0,libraryOwners={},coreCatalog={},pluginRevision=null,executionErrors=[],runInfo=null;
  const invalidFields=new Map(),workflowPreviews=new Map();
  let previewLoading=false,previewEpoch=0,workflowMenuTarget=null,compactInspector=false;
  let activeGraph=null,watchedEvent=null,historyWorkflow=null,historyCursor=null,historySelected=null,historyEpoch=0;
  let jobsCursor=null,jobsNext=null,jobsEpoch=0,jobsFetching=false,jobsSignature=null;
  const metricCache=new Map(),metricPending=new Set();
  let monitorRow=null,monitorNode=null,monitorEvent=null,monitorPinned=false,monitorFetching=false,monitorSignature=null;
  const monitorHidden=new Set();
  // Presentation-only state: never modifies a saved graph or interferes with
  // revision checks. Include the workflow + nested path to avoid ID collisions.
  const expandedKey='tns.graph.expanded.v2';
  let expandedNodes=new Set();
  try{const values=JSON.parse(localStorage.getItem(expandedKey)||'[]');if(Array.isArray(values))expandedNodes=new Set(values.filter(x=>typeof x==='string'))}catch{}
  const viewKey=n=>[workflowId,...trail.map(x=>x.id),n.id].join('/');
  const isExpanded=n=>expandedNodes.has(viewKey(n));
  function setExpanded(n,value){
    const key=viewKey(n);if(value)expandedNodes.add(key);else expandedNodes.delete(key);
    try{localStorage.setItem(expandedKey,JSON.stringify([...expandedNodes]))}catch{}
  }
  function selectNode(n){
    setJobsOpen(false);setMonitorOpen(false);multi.clear();selected={kind:'node',id:n.id};pending=null;compactInspector=true;
    el('graph-nodes').querySelectorAll('.graph-port.pending,.graph-port.incompatible').forEach(x=>x.classList.remove('pending','incompatible'));
    el('graph-nodes').querySelectorAll('.graph-node').forEach(x=>x.classList.toggle('selected',x.dataset.node===n.id));
    inspector();refreshMetrics()
  }
  function revealNode(n){
    const box=el('graph-node-'+n.id),v=el('graph-scroll');if(!box)return;
    const r=box.getBoundingClientRect(),b=v.getBoundingClientRect(),pad=22;
    const dx=r.width>b.width-2*pad?b.left+pad-r.left:r.right>b.right-pad?b.right-pad-r.right:r.left<b.left+pad?b.left+pad-r.left:0;
    const dy=r.height>b.height-2*pad?b.top+pad-r.top:r.bottom>b.bottom-pad?b.bottom-pad-r.bottom:r.top<b.top+pad?b.top+pad-r.top:0;
    panX+=dx;panY+=dy;canvasSize();drawEdges()
  }
  function toggleExpanded(n,value=!isExpanded(n),focus=true){
    if(busy||gesture||!nodeBy(n.id))return;
    selectNode(n);setExpanded(n,value);render();inspector();
    if(value)revealNode(n);
    if(focus)el('graph-node-'+n.id)?.querySelector('.graph-node-toggle')?.focus({preventScroll:true})
  }
  let contextNode=null,viewportSize=null,wireDrag=null,wireMenu=null;
  const openNow=()=>!el('page-graph').hidden;
  function msg(text){el('graph-status').textContent=text}
  function lockEditor(value){
    if(value){wireDrag?.cancel?.();closeContext();closeWireMenu();closeWorkflowActions()}
    document.querySelector('.graph-editor').inert=value;
    el('graph-library-toggle').disabled=el('graph-workflows-toggle').disabled=value;
    for(const key of ['graph-import','graph-definition-generate','graph-add-workflow'])el(key).disabled=value
  }
  function mark(){
    executionErrors=[];dirty=true;updateWorkflowDraftBadge();paintExecution();
    if(!el('graph-preflight-report').hidden)renderPreflight(null,'Draft changed. Run Preflight again.');
    msg(remoteRevision?'Conflict: the saved graph changed. Export this draft or reload before applying.':invalidFields.size?'Fix invalid node fields before applying.':'Unsaved draft');
  }
  function id(prefix){const rand=globalThis.crypto?.randomUUID?.().replaceAll('-','')||Math.random().toString(36).slice(2)+Date.now().toString(36);return prefix+'-'+rand}
  function make(tag,text,cls){
    const e=document.createElement(tag);if(text!=null)e.textContent=text;if(cls)e.className=cls;return e
  }
  function input(label,value,onchange,{area=false,cls='',rows=5}={}){
    const wrap=make('label',label),i=make(area?'textarea':'input');if(area)i.rows=rows;else i.type='text';
    i.value=value;i.className=cls;i.addEventListener('change',()=>onchange(i.value));wrap.append(i);return wrap
  }
  function button(text,handler,cls='subtle'){const b=make('button',text,cls);b.type='button';b.onclick=handler;return b}
  function portMap(n,dir){
    if(n.kind==='core')return coreCatalog[n.operation]?.[dir==='in'?'inputs':'outputs']||{};
    if(n.kind==='subgraph'){const boundary=n.graph.nodes.find(x=>x.kind===(dir==='in'?'boundary_in':'boundary_out'));return boundary?.ports||{}}
    if(n.kind==='boundary_in')return dir==='out'?n.ports:{};
    if(n.kind==='boundary_out')return dir==='in'?n.ports:{};
    return n.kind==='python'?(n[dir==='in'?'inputs':'outputs']||{}):{}
  }
  function optionalInput(n,port){
    if(n.kind==='core')return !!coreCatalog[n.operation]?.optional_inputs?.includes(port);
    if(n.kind!=='subgraph')return false;
    const boundary=n.graph.nodes.find(x=>x.kind==='boundary_in');
    const targets=n.graph.edges.filter(e=>e.from.node===boundary?.id&&e.from.port===port);
    return targets.length>0&&targets.every(e=>{const dest=n.graph.nodes.find(x=>x.id===e.to.node);return dest&&optionalInput(dest,e.to.port)})
  }
  function nodeBy(nid){return graph?.nodes.find(n=>n.id===nid)}
  function openPreflight(){
    el('graph-preflight-report').hidden=false;el('graph-preflight').setAttribute('aria-expanded','true')
  }
  function closePreflight(){
    el('graph-preflight-report').hidden=true;el('graph-preflight').setAttribute('aria-expanded','false')
  }
  function renderPreflight(report,message=''){
    const box=el('graph-diagnostic-list'),pill=el('graph-diag-count');box.replaceChildren();
    pill.classList.remove('preflight-ready','preflight-blocked');
    if(!report){pill.textContent='Not checked';box.append(make('p',message||'Check the current workflow without starting a job.'));return}
    const issues=report.errors||[];
    pill.textContent=report.ready?'Ready':'Blocked';pill.classList.add(report.ready?'preflight-ready':'preflight-blocked');
    if(report.ready){
      box.append(make('p',(report.order?.length||0)+' operations validated. No training started.'));
      const entries=Object.entries(report.placements||{});
      if(entries.length){const ul=make('ul');for(const [key,pl] of entries){
        const label=nodeBy(key)?.label||key;
        if(pl.assignment){
          ul.append(make('li',label+' · Public reference → '+pl.assignment.reference));
          pl.assignment.experts.forEach((worker,i)=>ul.append(make('li','Specialist '+i+' → '+worker)))
        }else ul.append(make('li',label+' → '+pl.worker))
      }box.append(ul)}
    }else{
      const ul=make('ul');for(const issue of issues)ul.append(make('li',(issue.node?(nodeBy(issue.node)?.label||issue.node)+': ':'')+issue.message));box.append(ul);
      if(!issues.length)box.append(make('p',message||'Workflow is not executable.'))
    }
  }
  function svgElement(tag,attrs={},label=null){
    const e=document.createElementNS('http://www.w3.org/2000/svg',tag);
    for(const [k,v] of Object.entries(attrs))e.setAttribute(k,String(v));
    if(label!==null)e.textContent=label;
    return e
  }
  function workflowPreview(w){
    const svg=svgElement('svg',{viewBox:'0 0 300 138',class:'graph-workflow-preview','aria-hidden':'true'});
    const cached=workflowPreviews.get(w.id),data=cached?.revision===w.revision?cached.preview:null;
    const nodes=(data?.nodes||[]).filter(n=>Number.isFinite(n.x)&&Number.isFinite(n.y));
    if(!nodes.length){
      svg.append(svgElement('rect',{x:128,y:38,width:44,height:26,rx:5,fill:'none',stroke:'var(--muted)','stroke-dasharray':'4 3'}));
      svg.append(svgElement('text',{x:150,y:89,'text-anchor':'middle','font-size':11},w.node_count?(data?'Preview unavailable':'Loading preview…'):'Empty workflow'));
      return svg
    }
    const nw=196,nh=90,left=Math.min(...nodes.map(n=>n.x)),top=Math.min(...nodes.map(n=>n.y));
    const right=Math.max(...nodes.map(n=>n.x+nw)),bottom=Math.max(...nodes.map(n=>n.y+nh)),scale=Math.min(270/(right-left),112/(bottom-top),.82);
    const ox=(300-(right-left)*scale)/2,oy=(138-(bottom-top)*scale)/2;
    const points=new Map(nodes.map(n=>[n.id,{...n,x:ox+(n.x-left)*scale,y:oy+(n.y-top)*scale,w:nw*scale,h:nh*scale}]));
    for(const edge of data.edges||[]){
      const a=points.get(edge.from),b=points.get(edge.to);if(!a||!b)continue;
      const x=a.x+a.w,y=a.y+a.h*.6,tx=b.x,ty=b.y+b.h*.6,dx=Math.max(8,Math.abs(tx-x)*.45);
      svg.append(svgElement('path',{d:`M${x},${y} C${x+dx},${y} ${tx-dx},${ty} ${tx},${ty}`,fill:'none',stroke:'var(--accent)','stroke-width':1.3,opacity:.8}))
    }
    for(const n of points.values()){
      const r=Math.min(4,n.h*.12);
      svg.append(svgElement('rect',{x:n.x,y:n.y,width:n.w,height:n.h,rx:r,fill:'var(--surface)',stroke:'var(--accent)','stroke-width':Math.max(.35,Math.min(1,scale*2)),...(n.kind==='subgraph'?{'stroke-dasharray':'3 2'}:{})}));
      svg.append(svgElement('rect',{x:n.x+.5,y:n.y+.5,width:Math.max(0,n.w-1),height:n.h*.34,rx:r,fill:'var(--accent-soft)'}));
      if(scale>=.28&&n.label)svg.append(svgElement('text',{x:n.x+4*scale,y:n.y+n.h*.26,'font-size':Math.min(10,14*scale)},String(n.label).slice(0,20)))
    }
    return svg
  }
  function updateWorkflowDraftBadge(){
    const active=el('graph-workflow-list').querySelector('.graph-workflow-card.active [data-workflow-meta]');
    const row=workflows.find(w=>w.id===workflowId);
    if(active&&row)active.textContent=(dirty?'Unsaved draft · ':'Active · ')+row.node_count+' nodes · '+row.edge_count+' links'
  }
  function workflowMenu(){
    const list=el('graph-workflow-list'),scroll=list.parentElement,oldTop=scroll.scrollTop,focused=document.activeElement?.dataset?.workflowId;
    closeWorkflowActions();list.replaceChildren();
    for(const w of workflows){
      const active=w.id===workflowId,displayName=active&&dirty&&rootGraph?rootGraph.name:w.name,card=make('article',null,'graph-workflow-card'+(active?' active':''));
      const tab=button('',()=>switchWorkflow('open',w.id),'graph-workflow-tab');tab.dataset.workflowId=w.id;
      tab.setAttribute('aria-label','Open workflow '+displayName);if(active)tab.setAttribute('aria-current','true');
      const caption=make('div',null,'graph-workflow-caption'),meta=make('span',(active?(dirty?'Unsaved draft · ':'Active · '):'')+w.node_count+' nodes · '+w.edge_count+' links','small');
      meta.dataset.workflowMeta='true';caption.append(make('strong',displayName),meta);const live=make('span','','small graph-live-badge');live.dataset.liveWorkflow=w.id;live.hidden=true;caption.append(live);
      tab.append(workflowPreview(w),caption);
      const del=button('',()=>deleteWorkflow(w),'graph-workflow-delete');del.setAttribute('aria-label','Delete workflow '+w.name);del.title='Delete workflow';del.disabled=!w.revision;
      const icon=svgElement('svg',{viewBox:'0 0 24 24',fill:'none',stroke:'currentColor','stroke-width':1.8,'stroke-linecap':'round','stroke-linejoin':'round','aria-hidden':'true'});
      icon.append(svgElement('path',{d:'M4 7h16m-14 0 1 14h10l1-14M9 7V4h6v3m-5 4v6m4-6v6'}));del.append(icon);
      const more=button('',()=>openWorkflowActions(w,more),'graph-workflow-more');more.setAttribute('aria-label','Actions for '+displayName);more.title='Workflow actions';more.setAttribute('aria-haspopup','menu');more.setAttribute('aria-expanded','false');more.setAttribute('aria-controls','graph-workflow-menu');
      const dots=svgElement('svg',{viewBox:'0 0 20 20',fill:'currentColor','aria-hidden':'true'});
      for(const y of [5,10,15])dots.append(svgElement('circle',{cx:10,cy:y,r:1.55}));more.append(dots);
      card.append(tab,more,del);list.append(card)
    }
    updateLiveBadge();scroll.scrollTop=oldTop;
    if(focused)list.querySelectorAll('[data-workflow-id]').forEach(x=>{if(x.dataset.workflowId===focused)x.focus({preventScroll:true})});
    el('graph-workflow-status').textContent=workflows.length?workflows.length+' saved workflow'+(workflows.length===1?'':'s'):'No saved workflows';
  }
  function updateWorkflows(rows){
    if(!Array.isArray(rows))return false;
    const next=rows.map(({preview,...row})=>row);
    const changed=JSON.stringify(next)!==JSON.stringify(workflows);
    workflows=next;
    for(const key of workflowPreviews.keys())if(!workflows.some(w=>w.id===key))workflowPreviews.delete(key);
    if(changed)previewEpoch++;
    return changed
  }
  async function loadWorkflowPreviews(force=false){
    if(!workflowsOpen()||previewLoading||(!force&&workflows.every(w=>workflowPreviews.get(w.id)?.revision===w.revision)))return;
    const epoch=previewEpoch;previewLoading=true;
    try{
      const data=await api('/api/graph?view=workflows');
      if(epoch!==previewEpoch)return;
      updateWorkflows(data.workflows);
      for(const row of data.workflows||[])if(row.preview)workflowPreviews.set(row.id,{revision:row.revision,preview:row.preview});
      workflowMenu()
    }catch(e){if(workflowsOpen())el('graph-workflow-status').textContent=e.message}
    finally{previewLoading=false;if(epoch!==previewEpoch&&workflowsOpen()&&workflows.some(w=>workflowPreviews.get(w.id)?.revision!==w.revision))loadWorkflowPreviews()}
  }
  function showNewWorkflow(open){
    el('graph-new-form').hidden=!open;el('graph-add-workflow').setAttribute('aria-expanded',String(open));
    if(open)el('graph-new-name').focus({preventScroll:true})
  }
  function closeWorkflowActions(restoreFocus=false){
    const target=workflowMenuTarget;workflowMenuTarget=null;
    el('graph-workflow-menu').hidden=true;
    if(target?.isConnected){target.setAttribute('aria-expanded','false');if(restoreFocus)target.focus({preventScroll:true})}
  }
  function openWorkflowActions(w,trigger){
    if(busy||gesture)return;
    const wasOpen=workflowMenuTarget===trigger;closeWorkflowActions();
    if(wasOpen)return;
    workflowMenuTarget=trigger;trigger.setAttribute('aria-expanded','true');
    const active=w.id===workflowId,menu=el('graph-workflow-menu');menu.replaceChildren();menu.hidden=false;
    const title=active&&dirty?rootGraph.name:w.name;
    menu.append(make('div',title,'context-heading'));
    const action=(label,fn,disabled=false)=>{
      const b=button(label,()=>{closeWorkflowActions();fn()},'subtle');b.setAttribute('role','menuitem');b.disabled=disabled;menu.append(b)
    };
    action('Run history',()=>openHistory(w));
    action('Rename',()=>renameWorkflow(w),!w.revision);
    action('Save as copy',()=>copyWorkflow(w),!w.revision);
    if(active){
      action('Apply changes (Ctrl+S)',save,!dirty||!!invalidFields.size);
      action('Reload saved version',reloadWorkflow);
    }
    const sep=make('div',null,'context-separator');sep.setAttribute('role','separator');menu.append(sep);
    action('Export JSON',()=>exportWorkflow(w,'json'));
    action('Export Python',()=>exportWorkflow(w,'python'));menu.lastElementChild.title='Standalone PyTorch / Transformers source (.py or ZIP)'
    const r=el('graph-workflow-drawer').getBoundingClientRect(),at=trigger.getBoundingClientRect();
    menu.style.left=Math.max(6,Math.min(at.right-r.left-menu.offsetWidth,r.width-menu.offsetWidth-6))+'px';
    menu.style.top=Math.max(6,Math.min(at.bottom-r.top+5,r.height-menu.offsetHeight-6))+'px';
    menu.querySelector('button:not(:disabled)')?.focus({preventScroll:true})
  }
  function promptName(label,initial){
    const value=prompt(label,initial);if(value===null)return null;
    const name=value.trim();
    if(!name||name.length>120){msg('Use a name between 1 and 120 characters.');return null}
    return name
  }
  async function renameWorkflow(w){
    const active=w.id===workflowId,old=active?rootGraph.name:w.name,name=promptName('Rename workflow',old);
    if(!name||name===old)return;
    if(active){rootGraph.name=name;mark();breadcrumb();workflowMenu();return}
    busy=true;lockEditor(true);
    try{
      const r=await api('/api/graph?view=full',{action:'rename_workflow',id:w.id,revision:w.revision,name});
      if(!dirty)accept(r);else{updateWorkflows(r.workflows);workflowMenu();loadWorkflowPreviews();if(r.workflow_id!==workflowId||r.revision!==revision){remoteRevision=r.revision;msg('Conflict: the saved graph changed. Export your draft or reload before applying.')}}
    }catch(e){el('graph-workflow-status').textContent=e.message}
    finally{busy=false;lockEditor(false)}
  }
  async function copyWorkflow(w){
    const active=w.id===workflowId,name=promptName('Save workflow as copy',(active?rootGraph.name:w.name)+' copy');
    if(!name)return;
    if(active){await switchWorkflow('save_as',null,name);return}
    if(dirty&&!confirm('Discard unsaved changes in this workflow before opening the copy?'))return;
    busy=true;lockEditor(true);
    try{accept(await api('/api/graph?view=full',{action:'copy_workflow',id:w.id,revision:w.revision,name}))}
    catch(e){el('graph-workflow-status').textContent=e.message}
    finally{busy=false;lockEditor(false)}
  }
  async function reloadWorkflow(){
    if(dirty&&!confirm('Discard unsaved graph changes and reload?'))return;
    try{await load()}catch(e){msg(e.message)}
  }
  async function exportWorkflow(w,format){
    if(busy)return;
    const active=w.id===workflowId;
    if(active&&invalidFields.size){msg('Fix invalid fields before exporting.');return}
    const draft=active&&dirty;
    const url=draft?'/api/graph':'/api/graph?'+new URLSearchParams({view:'export',workflow:w.id,revision:w.revision,format});
    try{
      const response=await fetch(url,{headers:{'X-Token':token,...(draft?{'Content-Type':'application/json'}:{})},...(draft?{method:'POST',body:JSON.stringify({action:'export',graph:rootGraph,format})}:{})});
      if(!response.ok){const failure=await response.json();throw Error(failure.error||'Export failed')}
      const disposition=response.headers.get('Content-Disposition')||'',match=/filename="?([^";]+)"?/i.exec(disposition);
      const filename=(match?.[1]||('nodetorch-workflow.'+(format==='json'?'json':response.headers.get('Content-Type')?.includes('zip')?'zip':'py'))).split(/[\\/]/).pop();
      const blob=await response.blob(),downloadUrl=URL.createObjectURL(blob),a=make('a');
      a.href=downloadUrl;a.download=filename;a.click();setTimeout(()=>URL.revokeObjectURL(downloadUrl),1000);
      el('graph-workflow-status').textContent=response.headers.get('X-Workflow-Export-Status')==='source-only'?'Exported source only · resolve BLOCKERS before running':'Exported '+filename
    }catch(e){el('graph-workflow-status').textContent=e.message;msg(e.message)}
  }
  function updateLiveBadge(){
    for(const badge of el('graph-workflow-list').querySelectorAll('[data-live-workflow]')){
      const yes=activeGraph?.workflow_id===badge.dataset.liveWorkflow;
      badge.hidden=!yes;badge.textContent=yes?'Running · '+(activeGraph.worker||'Coordinator'):''
    }
    const stopper=el('graph-stop');stopper.hidden=!activeGraph;
    const badge=el('graph-jobs-badge');badge.hidden=!activeGraph;badge.textContent=activeGraph?'Running':'';
    const owner=workflows.find(w=>w.id===activeGraph?.workflow_id)?.name;
    stopper.title=activeGraph?'Stop '+(owner||'active graph')+'; a running worker job may finish':'Stop graph execution';
  }
  function setJobsOpen(open){
    open=!!open&&openNow();
    const panel=el('graph-jobs'),toggle=el('graph-jobs-toggle');
    if(open===!panel.hidden)return;
    panel.hidden=!open;toggle.setAttribute('aria-expanded',String(open));
    jobsEpoch++;jobsFetching=false;jobsSignature=null;
    if(open){
      setMonitorOpen(false);closeHistory();clearSelection();inspector();
      jobsCursor=null;jobsNext=null;el('graph-jobs-content').replaceChildren();
      el('graph-jobs-status').textContent='Loading jobs…';
      refreshJobs();
    }
  }
  function jobManagerRow(j){
    const isGraph=j.kind==='graph'&&j.workflow_id;
    const name=isGraph?(workflows.find(w=>w.id===j.workflow_id)?.name||'Graph workflow'):jobTitle(j);
    const row=make(isGraph?'button':'div',null,'graph-job-entry '+(isGraph?'subtle':''));
    row.dataset.eventId=j.event_id;
    if(isGraph){row.type='button';row.onclick=async()=>{setJobsOpen(false);await openHistory({id:j.workflow_id,name});await viewHistoryRun(j.workflow_id,j.event_id)}}
    const head=make('span',null,'graph-job-entry-head');
    head.append(make('strong',name),make('span',jobStateLabels[j.status]||j.status,'pill '+(j.status==='completed'?'good':j.status==='running'||j.status==='queued'?'warn':'')));
    row.append(head);
    const meta=[j.node?workerLabel(j.node):null,jobProgress(j),jobDate(j.finished_at||j.created_at)].filter(Boolean).join(' · ');
    if(meta)row.append(make('span',meta,'small muted'));
    if(j.message)row.append(make('span',j.message,'small muted'));
    return row
  }
  async function refreshJobs(){
    if(el('graph-jobs').hidden||!openNow()||jobsFetching)return;
    const epoch=jobsEpoch; jobsFetching=true;
    try{
      const data=await api('/api/jobs?limit=15'+(jobsCursor?'&before='+encodeURIComponent(jobsCursor):''));
      if(epoch!==jobsEpoch)return;
      if(!Array.isArray(data.active)||!Array.isArray(data.finished))throw Error('Job ledger unavailable');
      const queue=activeGraph?.queued_nodes||[];
      const signature=JSON.stringify([data,queue,activeGraph?.event_id]);
      jobsNext=data.next_cursor;el('graph-jobs-older').hidden=jobsNext==null;
      el('graph-jobs-latest').disabled=jobsCursor==null;
      if(signature!==jobsSignature){
        jobsSignature=signature;
        const content=el('graph-jobs-content'),scroll=el('graph-jobs').scrollTop,focus=document.activeElement?.dataset?.eventId;
        content.replaceChildren();
        const groups=[['Running',data.active.filter(j=>j.status==='running')],['Queue',data.active.filter(j=>j.status!=='running')],['Finished',data.finished]];
        for(const [name,rows] of groups){
          const group=make('section',null,'graph-job-group'),title=make('h4',name);
          title.append(make('span',String(rows.length),'pill'));group.append(title);
          for(const j of rows)group.append(jobManagerRow(j));
          if(!rows.length)group.append(make('p','No '+name.toLowerCase()+' jobs.','small muted'));
          if(name==='Queue'&&queue.length){
            group.append(make('strong','Remaining workflow stages · '+queue.length,'small'));
            for(const q of queue)group.append(make('div',q.label,'graph-job-queue-node'));
          }
          content.append(group);
        }
        el('graph-jobs').scrollTop=scroll;
        if(focus)[...content.querySelectorAll('button[data-event-id]')].find(x=>x.dataset.eventId===focus)?.focus({preventScroll:true});
      }
      el('graph-jobs-status').textContent=jobsCursor?'Older finished jobs · live queue still shown':'Live coordinator jobs · queued worker jobs and remaining workflow stages';
    }catch(e){if(epoch===jobsEpoch)el('graph-jobs-status').textContent=e.message}
    finally{if(epoch===jobsEpoch)jobsFetching=false}
  }
  async function stopGraph(){
    if(!activeGraph||busy)return;
    const target={...activeGraph},name=workflows.find(w=>w.id===target.workflow_id)?.name||'active workflow';
    if(!confirm('Stop '+name+'? Queued successors are cancelled; an already running worker or model operation may finish.'))return;
    busy=true;lockEditor(true);
    try{
      const r=await api('/api/graph',{action:'stop',workflow:target.workflow_id,event_id:target.event_id});
      msg(r.message||'Stop requested')
    }catch(e){msg(e.message)}
    finally{busy=false;lockEditor(false)}
    await refreshRun().catch(()=>{});await refreshJobs()
  }
  function closeHistory(){
    historyEpoch++;historyWorkflow=null;historyCursor=null;historySelected=null;watchedEvent=null;
    el('graph-history').hidden=true
  }
  async function openHistory(w){
    closePreflight();closeHistory();historyWorkflow=w.id;el('graph-history-title').textContent=w.name+' · Runs';
    el('graph-history').hidden=false;el('graph-history-list').replaceChildren();el('graph-history-details').textContent='Loading…';
    await readHistory(false)
  }
  async function readHistory(older){
    const wid=historyWorkflow,epoch=++historyEpoch;if(!wid)return;
    const params=new URLSearchParams({view:'history',workflow:wid,limit:'20'});
    if(older&&historyCursor)params.set('before',historyCursor);
    try{
      const data=await api('/api/graph?'+params);if(epoch!==historyEpoch)return;
      activeGraph=data.active;updateLiveBadge();
      historyCursor=data.next_cursor;el('graph-history-more').hidden=!historyCursor;
      const list=el('graph-history-list');if(!older)list.replaceChildren();
      for(const row of data.runs||[]){
        const b=button('',()=>viewHistoryRun(wid,row.event_id),'subtle');b.dataset.eventId=row.event_id;
        const stamp=row.created_at?new Date(row.created_at*1000).toLocaleString():row.event_id.slice(0,12);
        b.append(make('span',stamp),make('strong',row.status));list.append(b)
      }
      if(!older)el('graph-history-details').textContent=data.runs?.length?'Select an execution.':'No executions recorded yet.'
    }catch(e){if(epoch===historyEpoch)el('graph-history-details').textContent=e.message}
  }
  async function viewHistoryRun(wid,eid){
    const epoch=++historyEpoch;historySelected=eid;
    try{
      const r=await api('/api/graph?'+new URLSearchParams({view:'run',workflow:wid,event_id:eid}));if(epoch!==historyEpoch)return;
      activeGraph=r.active;updateLiveBadge();
      const row=r.run,box=el('graph-history-details');box.replaceChildren();
      for(const b of el('graph-history-list').querySelectorAll('button'))b.setAttribute('aria-current',String(b.dataset.eventId===eid));
      box.append(make('strong',row.status+' · '+(row.completed_stages??Object.values(row.node_results||{}).filter(x=>x.status==='completed').length)+' stages complete'));
      if(row.message)box.append(make('p',row.message));
      if(wid===workflowId&&row.revision===revision&&!dirty){watchedEvent=eid;runInfo=row;paintExecution();drawEdges();refreshMetrics()}
      else box.append(make('p','Historical revision: results are shown here without changing your canvas.'));
      for(const [key,n] of Object.entries(row.node_results||{})){
        const line=make('div',null,'graph-history-node');
        line.append(make('strong',n.label||key),make('div',n.status+(n.worker?' · '+n.worker:''),'small muted'));
        if(['tns-train','tns-posttrain'].includes(n.operation)&&n.run_id){
          const report=make('div');const control=button('Loss & throughput',async()=>{
            const metrics=await api('/api/graph?'+new URLSearchParams({view:'node_metrics',workflow:wid,event_id:eid,node:key})).catch(e=>({available:false,reason:e.message}));
            report.replaceChildren(metricsView(metrics))
          },'subtle');line.append(control,report)
        }
        box.append(line)
      }
    }catch(e){if(epoch===historyEpoch)el('graph-history-details').textContent=e.message}
  }
  function sparkline(points){
    const pts=(points||[]).filter(p=>Array.isArray(p)&&Number.isFinite(p[0])&&Number.isFinite(p[1]));
    if(!pts.length)return null;
    const svg=svgElement('svg',{viewBox:'0 0 174 48',class:'graph-metrics-spark',role:'img','aria-label':'Training loss curve'});
    const min=Math.min(...pts.map(x=>x[1])),max=Math.max(...pts.map(x=>x[1])),start=pts[0][0],end=pts.at(-1)[0];
    const coords=pts.map(([x,y])=>[5+164*(x-start)/Math.max(1,end-start),42-36*(y-min)/Math.max(1e-8,max-min)]);
    svg.append(svgElement('polyline',{points:coords.map(x=>x.join(',')).join(' '),fill:'none',stroke:'var(--accent)','stroke-width':1.5,'stroke-linecap':'round','stroke-linejoin':'round'}));
    if(pts.length===1)svg.append(svgElement('circle',{cx:coords[0][0],cy:coords[0][1],r:2,fill:'var(--accent)'}));
    return svg
  }
  function metricsView(report){
    const box=make('div',null,'graph-metrics');
    if(!report?.available){box.append(make('span',report?.reason||'No recorded metrics yet.','small muted'));return box}
    if(Array.isArray(report.stages)){
      for(const stage of report.stages){
        const job=stage.job||{};
        box.append(make('strong',stage.label+' · '+(job.node||'')+' · '+(job.status||'')),metricsView(stage));
      }
      return box
    }
    const chart=sparkline(report.loss);if(chart)box.append(chart);
    const p=report.job?.progress||{},last=report.loss?.at(-1)?.[1],speed=p.tokens_s??report.speed?.at(-1)?.[1];
    const parts=[];
    if(Number.isFinite(last??p.loss))parts.push('Loss '+Number(last??p.loss).toFixed(3));
    if(Number.isFinite(speed))parts.push(Math.round(speed)+' tok/s');
    if(p.step!=null&&p.total!=null)parts.push(p.step+'/'+p.total);
    if(parts.length)box.append(make('div',parts.join(' · '),'graph-metric-caption'));
    return box
  }
  const trainingNodes=row=>Object.entries(row?.node_results||{}).filter(([,n])=>['tns-train','tns-posttrain'].includes(n.operation)&&n.run_id);
  async function fetchMetrics(row,key,n){
    const id=row.event_id+'/'+key,old=metricCache.get(id);
    const evaluationKey=JSON.stringify(Object.values(row.node_results||{}).filter(x=>x.run_id===n.run_id&&x.validation_event_id).map(x=>[x.validation_event_id,x.status]));
    if(metricPending.has(id)||old&&old.status===n.status&&old.evaluationKey===evaluationKey&&(n.status!=='running'||Date.now()-old.at<2500))return;
    metricPending.add(id);
    try{
      const data=await api('/api/graph?'+new URLSearchParams({view:'node_metrics',workflow:row.workflow_id,event_id:row.event_id,node:key}));
      metricCache.set(id,{data,status:n.status,evaluationKey,at:Date.now()});if(metricCache.size>128)metricCache.delete(metricCache.keys().next().value);
      if(runInfo?.event_id===row.event_id&&!gesture){paintExecution();drawEdges();queueMap()}
      if(monitorRow?.event_id===row.event_id)renderMonitor();
    }catch{}finally{metricPending.delete(id)}
  }
  async function refreshMetrics(){
    const row=runInfo;if(!row?.event_id||row.revision!==revision||dirty)return;
    const selectedKey=selected?.kind==='node'?[...trail.map(x=>x.id),selected.id].join('/'):null;
    const entries=trainingNodes(row),targets=entries.filter(([k,n])=>n.status==='running'||k===selectedKey);
    if(!targets.length&&entries.length)targets.push(entries.at(-1));
    for(const [key,n] of targets)await fetchMetrics(row,key,n);
  }
  function setMonitorOpen(open){
    open=!!open&&openNow();
    const panel=el('graph-monitor');
    if(open===!panel.hidden)return;
    panel.hidden=!open;el('graph-monitor-toggle').setAttribute('aria-expanded',String(open));
    if(open){setJobsOpen(false);closeHistory();clearSelection();inspector();monitorSignature=null;renderMonitor();refreshMonitor()}
  }
  const monitorColors=['#009b71','#d97706','#337dda','#b64c9a','#7255c6','#c44639','#158a9b','#667b28','#a85532','#697bb5'];
  const finitePoints=points=>(points||[]).filter(p=>Array.isArray(p)&&Number.isFinite(p[0])&&Number.isFinite(p[1]));
  function monitorSeries(report,metric){
    const stages=Array.isArray(report?.stages)?report.stages:report?.available?[report]:[];
    const lines=[];
    stages.forEach((stage,i)=>{
      const job=stage.job||{},id=job.event_id||String(i),label=[stage.label,job.node].filter(Boolean).join(' · ')||'Training';
      const color=monitorColors[i]||'hsl('+Math.round((i*137.508)%360)+' 67% 43%)';
      const add=(name,points,dashed=false)=>{
        const pts=finitePoints(points);if(pts.length)lines.push({id:id+'/'+name,label:label+' · '+name,points:pts,color,dashed});
      };
      if(metric==='loss'){add('Train loss',stage.loss);add('Validation loss',stage.validation,true)}
      if(metric==='speed')add('Tokens/s',stage.speed);
      if(metric==='memory')add('Allocated GiB',finitePoints(stage.memory).map(([x,y])=>[x,y/1073741824]));
    });
    return lines
  }
  function monitorPlot(series,label,mini=false){
    const lines=series.filter(s=>s.points.length&&!(!mini&&monitorHidden.has(s.id)));
    if(!lines.length)return null;
    const pts=lines.flatMap(s=>s.points),minX=Math.min(...pts.map(p=>p[0])),maxX=Math.max(...pts.map(p=>p[0])),minY=Math.min(...pts.map(p=>p[1])),maxY=Math.max(...pts.map(p=>p[1]));
    const W=mini?174:650,H=mini?48:192,L=mini?4:49,T=mini?4:15,R=mini?4:16,B=mini?4:32;
    const dy=maxY-minY||Math.max(Math.abs(minY)*.02,.001),lo=minY===maxY?minY-dy/2:minY,hi=minY===maxY?maxY+dy/2:maxY;
    const x=v=>L+(W-L-R)*(maxX===minX ? .5 : (v-minX)/(maxX-minX)),y=v=>T+(H-T-B)*(1-(v-lo)/(hi-lo));
    const svg=svgElement('svg',{viewBox:'0 0 '+W+' '+H,role:'img','aria-label':label});
    if(!mini){
      for(let i=0;i<4;i++){
        const v=lo+(hi-lo)*i/3,yy=y(v);
        svg.append(svgElement('line',{x1:L,x2:W-R,y1:yy,y2:yy,stroke:'currentColor','stroke-opacity':.18}));
        const tick=svgElement('text',{x:L-6,y:yy+3,'text-anchor':'end',fill:'currentColor','font-size':10});tick.textContent=Number(v.toPrecision(4));svg.append(tick);
      }
      for(const [v,anchor] of minX===maxX?[[minX,'middle']]:[[minX,'start'],[maxX,'end']]){
        const tick=svgElement('text',{x:x(v),y:H-B+15,'text-anchor':anchor,fill:'currentColor','font-size':10});tick.textContent=v;svg.append(tick);
      }
      const axis=svgElement('text',{x:W/2,y:H-3,'text-anchor':'middle',fill:'currentColor','font-size':10});axis.textContent='Training step';svg.append(axis);
    }
    for(const line of lines){
      const xy=line.points.map(([step,value])=>[x(step),y(value)]);
      if(xy.length>1)svg.append(svgElement('polyline',{points:xy.map(p=>p.join(',')).join(' '),fill:'none',stroke:line.color,'stroke-width':mini?2:1.9,'stroke-linecap':'round','stroke-linejoin':'round',...(line.dashed?{'stroke-dasharray':'5 3'}:{})}));
      if(line.dashed||xy.length===1)for(const p of xy)svg.append(svgElement('circle',{cx:p[0],cy:p[1],r:mini?2:3,fill:line.color}));
    }
    return svg
  }
  function renderMonitor(){
    const row=monitorRow,entries=trainingNodes(row),entry=entries.find(([k])=>k===monitorNode);
    const report=entry?metricCache.get(row.event_id+'/'+entry[0])?.data:null;
    const signature=JSON.stringify([row?.event_id,row?.status,entries.map(([k,n])=>[k,n.label,n.status]),monitorNode,report,[...monitorHidden]]);
    if(signature===monitorSignature)return;monitorSignature=signature;
    const preview=el('graph-monitor-preview'),loss=monitorSeries(report,'loss'),mini=monitorPlot(loss,'Live training loss preview',true);
    preview.replaceChildren(make('span',mini?'Loss':'Loss · waiting'));if(mini)preview.append(mini);
    if(el('graph-monitor').hidden)return;
    const title=el('graph-monitor-title'),field=el('graph-monitor-node-field'),select=el('graph-monitor-node'),charts=el('graph-monitor-charts');
    title.textContent=row?(workflows.find(w=>w.id===row.workflow_id)?.name||'Workflow')+' · '+(row.status==='pending'?'Running':row.status)+' · '+(entry?.[1].label||'Waiting for training'):'No recorded training yet.';
    field.hidden=entries.length<2;
    const options=entries.map(([k,n])=>[k,n.label||k]);
    if(JSON.stringify([...select.options].map(o=>[o.value,o.textContent]))!==JSON.stringify(options)){
      select.replaceChildren(...options.map(([k,label])=>{const o=make('option',label);o.value=k;return o}));
    }
    select.value=monitorNode||'';
    const scroll=el('graph-monitor').scrollTop,focus=document.activeElement?.dataset?.series;
    charts.replaceChildren();
    for(const [metric,label,empty] of [['loss','Loss','No loss samples recorded yet.'],['speed','Throughput · tokens/s','No throughput samples recorded yet.'],['memory','Torch accelerator allocation · GiB','No measured accelerator allocation for this job.']]){
      const series=monitorSeries(report,metric),box=make('section',null,'graph-monitor-chart');
      box.append(make('h4',label));
      const plot=monitorPlot(series,label);
      box.append(plot||make('p',series.length?'All curves hidden.':empty,'small muted'));
      if(metric==='loss'&&!series.some(x=>x.dashed))box.append(make('p','Held-out validation appears only after a measured evaluation.','small muted'));
      if(series.length){
        const legend=make('div',null,'graph-monitor-legend');
        for(const line of series){
          const toggle=button('',()=>{monitorHidden.has(line.id)?monitorHidden.delete(line.id):monitorHidden.add(line.id);renderMonitor()},'subtle');
          toggle.dataset.series=line.id;toggle.setAttribute('aria-pressed',String(!monitorHidden.has(line.id)));
          const swatch=make('span',null,'graph-monitor-swatch'+(line.dashed?' validation':''));swatch.style.color=line.color;
          toggle.append(swatch,make('span',line.label+' · '+Number(line.points.at(-1)[1].toPrecision(5))));legend.append(toggle)
        }
        box.append(legend)
      }
      charts.append(box)
    }
    el('graph-monitor').scrollTop=scroll;if(focus)[...charts.querySelectorAll('button[data-series]')].find(x=>x.dataset.series===focus)?.focus({preventScroll:true});
  }
  async function refreshMonitor(){
    if(!openNow()||monitorFetching)return;
    monitorFetching=true;
    try{
      let row=runInfo;
      const target=activeGraph||(monitorRow?.status==='pending'?monitorRow:null);
      if(target?.event_id&&target.event_id!==row?.event_id){
        const r=await api('/api/graph?'+new URLSearchParams({view:'run',workflow:target.workflow_id,event_id:target.event_id}));
        row=r.run;
      }
      if(!row||(!trainingNodes(row).length&&!activeGraph&&monitorRow))row=monitorRow;
      if(!row){renderMonitor();return}
      const entries=trainingNodes(row),eventChanged=monitorEvent!==row.event_id;
      if(eventChanged){monitorEvent=row.event_id;monitorHidden.clear();monitorNode=null;monitorPinned=false}
      if(!monitorPinned||!entries.some(([k])=>k===monitorNode))monitorNode=(entries.find(([,n])=>n.status==='running')||entries.at(-1))?.[0]||null;
      monitorRow=row;renderMonitor();
      const entry=entries.find(([k])=>k===monitorNode);
      if(entry)await fetchMetrics(row,...entry);
    }catch{}finally{monitorFetching=false}
  }
  function refreshCatalog(){
    catalog=Object.create(null);libraryOwners=Object.create(null);
    const include=g=>{for(const def of g.library||[]){catalog[def.id]=def;libraryOwners[def.id]=g}};
    let g=rootGraph;include(g);
    for(const step of trail){g=g.nodes.find(n=>n.id===step.id).graph;include(g)}
  }
  function restorePath(){
    graph=rootGraph;
    let valid=0;
    for(const step of trail){const n=graph.nodes.find(n=>n.id===step.id&&n.kind==='subgraph');if(!n)break;graph=n.graph;valid++}
    trail=trail.slice(0,valid);refreshCatalog();
  }
  function breadcrumb(){
    const box=el('graph-breadcrumb');box.replaceChildren();box.hidden=!trail.length;
    if(!trail.length)return;
    box.append(button(rootGraph.name,()=>backTo(0)));
    let level=rootGraph;
    trail.forEach((step,i)=>{const n=level.nodes.find(n=>n.id===step.id);if(!n)return;level=n.graph;box.append(make('span','›'),button(n.label,()=>backTo(i+1)))})
  }
  function clearSelection(){closeContext();closeWireMenu();selected=null;compactInspector=false;pending=null;multi.clear()}
  function openSubgraph(n){
    if(n.kind!=='subgraph'||gesture||busy)return;
    trail.push({id:n.id,panX,panY,zoom});graph=n.graph;refreshCatalog();palette();clearSelection();render();inspector();breadcrumb();fit()
  }
  function backTo(depth){
    if(depth>=trail.length||busy||gesture)return;
    const camera=trail[depth];trail=trail.slice(0,depth);restorePath();
    palette();clearSelection();panX=camera.panX;panY=camera.panY;zoom=camera.zoom;render();inspector();breadcrumb()
  }
  function accept(r){
    closeContext();closeWireMenu();
    const changed=workflowId!==r.workflow_id;
    revision=r.revision;workflowId=r.workflow_id;updateWorkflows(r.workflows||[]);rootGraph=copy(r.graph);coreCatalog=r.core_catalog||coreCatalog;pluginRevision=r.plugin_revision??pluginRevision;catalog=r.catalog||{};dirty=false;remoteRevision=null;pending=null;invalidFields.clear();
    if(changed){trail=[];clearSelection();panX=panY=0;zoom=1;executionErrors=[];runInfo=null;watchedEvent=null;closeHistory()}
    restorePath();
    if(selected?.kind==='node'&&!nodeBy(selected.id))clearSelection();
    if(selected?.kind==='edge'&&!graph.edges.some(e=>e.id===selected.id))clearSelection();
    multi=new Set([...multi].filter(n=>nodeBy(n)));
    closePreflight();workflowMenu();loadWorkflowPreviews();palette();render();inspector();breadcrumb();
    if(changed&&graph.nodes.length)fit()
    msg('Saved revision '+revision.slice(0,10)+' · '+rootGraph.name+' · '+rootGraph.nodes.length+' nodes · '+rootGraph.edges.length+' connections');
  }
  async function switchWorkflow(action,target=null,nameOverride=null){
    if(busy||!rootGraph||gesture)return;
    if(action==='open'&&target===workflowId)return;
    if(action!=='save_as'&&dirty&&!confirm('Discard unsaved changes in this workflow? Save it or save a copy first.'))return;
    if(action==='save_as'&&invalidFields.size){msg('Fix invalid fields before saving a copy.');return}
    const name=nameOverride??el('graph-new-name').value.trim();
    if(action!=='open'&&!name){msg('Enter a workflow name first.');el('graph-new-name').focus();return}
    busy=true;lockEditor(true);
    try{
      const payload=action==='open'?{action,id:target}:{action,name,...(action==='save_as'?{graph:rootGraph}:{})};
      accept(await api('/api/graph?view=full',payload));el('graph-new-name').value='';showNewWorkflow(false)
    }catch(e){msg(e.message)}
    finally{busy=false;lockEditor(false)}
  }
  async function deleteWorkflow(w){
    if(busy||gesture||!w.revision)return;
    const active=w.id===workflowId;
    const warning='Delete workflow "'+w.name+'"? This removes its saved graph and custom definitions. Models, checkpoints, training data and other workflows are kept.'+(active&&dirty?' Your unsaved draft will also be lost.':'');
    if(!confirm(warning))return;
    busy=true;lockEditor(true);
    try{
      const r=await api('/api/graph?view=full',{action:'delete',id:w.id,revision:w.revision,confirm:true});
      workflowPreviews.delete(w.id);
      if(active||!dirty)accept(r);
      else{
        updateWorkflows(r.workflows);workflowMenu();loadWorkflowPreviews();
        if(r.workflow_id!==workflowId||r.revision!==revision){remoteRevision=r.revision;msg('Conflict: the saved graph changed. Export your draft or reload before applying.')}
      }
    }catch(e){el('graph-workflow-status').textContent=e.message}
    finally{busy=false;lockEditor(false)}
  }
  async function load(){
    if(fetching)return;
    fetching=true;lockEditor(true);
    try{accept(await api('/api/graph'));}finally{fetching=false;lockEditor(false)}
  }
  async function refresh(force=false){
    if(busy||fetching||gesture||(!force&&Date.now()-lastCheck<(openNow()?3000:8000)))return;
    lastCheck=Date.now();
    const r=await api('/api/graph?view=status');if(busy||gesture)return;if(updateWorkflows(r.workflows||workflows)){workflowMenu();loadWorkflowPreviews()}
    if(openNow()&&r.revision!==revision){
      if(dirty){remoteRevision=r.revision;msg('Conflict: the agent or another browser saved a newer revision. Export your draft or reload.')}
      else await load();
    }
    if(openNow()&&r.plugin_revision!==pluginRevision&&!busy&&!gesture){
      const full=await api('/api/graph');coreCatalog=full.core_catalog||coreCatalog;pluginRevision=full.plugin_revision;palette();render();inspector()
    }
    if(openNow())await refreshRun();
  }
  async function open(){el('graph-library-toggle').hidden=el('graph-workflows-toggle').hidden=false;if(!graph){await load();if(graph?.nodes.length)fit();await refreshRun()}else{await refresh(true);render();inspector()}}
  function paletteOpen(){return el('graph-library-toggle').getAttribute('aria-expanded')==='true'}
  function workflowsOpen(){return el('graph-workflows-toggle').getAttribute('aria-expanded')==='true'}
  function leftDrawer(kind,open,restoreFocus=false){
    open=!!open&&openNow();
    const library=kind==='library',drawer=el(library?'graph-palette':'graph-workflow-drawer'),toggle=el(library?'graph-library-toggle':'graph-workflows-toggle'),editor=drawer.closest('.graph-editor');
    if(open){
      leftDrawer(library?'workflows':'library',false);
      wireDrag?.cancel?.();closeContext();closeWireMenu()
    }
    if(!open&&!library)closeWorkflowActions();
    if(!open&&drawer.contains(document.activeElement))document.activeElement.blur();
    editor.classList.toggle(library?'library-open':'workflows-open',open);
    drawer.inert=!open;drawer.setAttribute('aria-hidden',String(!open));toggle.setAttribute('aria-expanded',String(open));
    if(open&&library){
      palette();
      const focusSearch=()=>{if(paletteOpen()&&!toggle.disabled&&(document.activeElement===toggle||document.activeElement===document.body))el('graph-search').focus({preventScroll:true})};
      requestAnimationFrame(focusSearch);setTimeout(focusSearch,200)
    }else if(open){
      workflowMenu();loadWorkflowPreviews(true)
    }else if(restoreFocus&&!toggle.hidden)toggle.focus({preventScroll:true});
  }
  function setPalette(open,restoreFocus=false){leftDrawer('library',open,restoreFocus)}
  function setWorkflows(open,restoreFocus=false){leftDrawer('workflows',open,restoreFocus)}
  function closeLeftDrawers(){setPalette(false);setWorkflows(false)}
  function leaveGraph(){
    wireDrag?.cancel?.();closeContext();closeWireMenu();closeLeftDrawers();closePreflight();closeHistory();setJobsOpen(false);setMonitorOpen(false);
    el('graph-library-toggle').hidden=el('graph-workflows-toggle').hidden=true
  }
  function newNode(kind,x,y,native=false){
    if(native){const spec=coreCatalog[kind];return {id:id('node'),kind:'core',operation:kind,label:spec.label,x,y,params:copy(spec.params)}}
    const spec=catalog[kind];if(!spec)return null;
    return {id:id('node'),kind:'python',definition_id:spec.id,entrypoint:spec.entrypoint,label:spec.label,x,y,params:copy(spec.params||{}),inputs:copy(spec.inputs),outputs:copy(spec.outputs),code:spec.code};
  }
  function add(kind,native=false,params=null){
    if(!graph||busy)return;
    const viewport=el('graph-scroll'),spec=(native?coreCatalog:catalog)[kind];if(!spec)return;
    const w=196,h=90+35*(Object.keys(spec.inputs||{}).length+Object.keys(spec.outputs||{}).length);
    const origin={x:Math.round((70-panX)/zoom),y:Math.round((75-panY)/zoom)};
    const taken=graph.nodes.map(n=>nodeRect(n));
    const cols=Math.max(1,Math.floor((viewport.clientWidth/zoom-90)/240));
    const clamp=v=>Math.max(-100000,Math.min(100000,v));
    let x,y,found=false;
    // Search successive rows, never wrap back onto existing nodes.
    for(let i=0;i<=graph.nodes.length+cols&&!found;i++){
      x=clamp(origin.x+(i%cols)*240);y=clamp(origin.y+Math.floor(i/cols)*(h+45));
      found=!taken.some(r=>x<r.x+r.w+20&&x+w+20>r.x&&y<r.y+r.h+20&&y+h+20>r.y);
    }
    if(!found){const b=bounds();x=clamp(b.right+45);y=clamp(b.top)}
    const n=newNode(kind,x,y,native);if(!n)return;if(params)n.params={...n.params,...copy(params)};
    // Keep an inserted node reachable even when every visible slot is occupied.
    if(x*zoom+panX<0||y*zoom+panY<0|| (x+w)*zoom+panX>viewport.clientWidth|| (y+h)*zoom+panY>viewport.clientHeight){
      panX=viewport.clientWidth/2-(x+w/2)*zoom;panY=viewport.clientHeight/2-(y+h/2)*zoom;
    }
    graph.nodes.push(n);multi.clear();selected={kind:'node',id:n.id};compactInspector=false;pending=null;setPalette(false);mark();render();inspector();return n;
  }
  function palette(){
    const box=el('graph-palette-list');box.replaceChildren();
    const q=el('graph-search').value.trim().toLowerCase();
    const matches=lib=>Object.entries(lib).filter(([kind,spec])=>!spec.hidden&&!spec.legacy&&(kind+' '+spec.label+' '+spec.category).toLowerCase().includes(q));
    const grouped=entries=>{
      const groups=new Map();
      for(const row of entries){const category=row[1].category;if(!groups.has(category))groups.set(category,[]);groups.get(category).push(row)}
      return groups
    };
    for(const [category,rows] of grouped(matches(coreCatalog))){
      box.append(make('div','Native · '+category,'graph-palette-group'));
      for(const [kind,spec] of rows){const b=button(spec.label,()=>add(kind,true));b.dataset.core=kind;box.append(b)}
    }
    const definitions=matches(catalog);
    if(!definitions.length)box.append(make('p',Object.keys(catalog).length?'No matching custom nodes.':'No custom Python nodes yet. Generate one or ask the agent.','small muted'));
    for(const [category,rows] of grouped(definitions)){
      box.append(make('div',category,'graph-palette-group'));
      for(const [kind,spec] of rows){
        const row=make('div',null,'graph-library-row'),b=button(spec.label,()=>add(kind));b.dataset.kind=kind;
        const remove=button('×',()=>{if(!confirm('Remove this generated definition? existing node instances stay unchanged.'))return;const owner=libraryOwners[kind];owner.library=owner.library.filter(d=>d.id!==kind);refreshCatalog();mark();palette()});
        remove.setAttribute('aria-label','Remove definition '+spec.label);row.append(b,remove);box.append(row)
      }
    }
  }
  async function generate(){
    if(!graph||busy)return;
    const status=el('graph-definition-status'),code=el('graph-definition-code').value,idValue=el('graph-definition-id').value.trim(),entry=el('graph-definition-entry').value.trim();
    if(!idValue||!code.trim()){status.textContent='Provide a definition ID and Python source.';return}
    const definition={id:idValue,code,...(entry?{entrypoint:entry}:{})};
    el('graph-definition-generate').disabled=true;
    try{
      const r=await api('/api/graph',{action:'generate',definition});
      const d=r.definition;
      if(catalog[d.id]&&!confirm('Replace this library definition? Existing instances retain their pinned source.'))return;
      const owner=libraryOwners[d.id]||rootGraph;
      owner.library=(owner.library||[]).filter(x=>x.id!==d.id).concat(d);
      refreshCatalog();
      mark();palette();status.textContent='Generated '+d.label+'. Apply to share this definition with the agent.';
      el('graph-definition-form').hidden=true
    }catch(e){status.textContent=e.message}
    finally{el('graph-definition-generate').disabled=false}
  }
  function nodeRect(n){
    const box=document.getElementById('graph-node-'+n.id);
    return {x:n.x,y:n.y,w:box?.offsetWidth||196,h:box?.offsetHeight||220};
  }
  function bounds(){
    if(!graph?.nodes.length)return {left:0,top:0,right:300,bottom:240};
    let left=Infinity,top=Infinity,right=-Infinity,bottom=-Infinity;
    for(const n of graph.nodes){const r=nodeRect(n);left=Math.min(left,r.x);top=Math.min(top,r.y);right=Math.max(right,r.x+r.w);bottom=Math.max(bottom,r.y+r.h)}
    return {left,top,right,bottom};
  }
  function canvasSize(){
    const surface=el('graph-surface'),viewport=el('graph-scroll');if(viewport.clientWidth&&viewport.clientHeight)viewportSize={w:viewport.clientWidth,h:viewport.clientHeight};
    // Camera translation lives in viewport pixels, independently of world
    // coordinates. No scroll extent or minimum graph coordinate limits panning.
    surface.style.transform='translate('+panX+'px,'+panY+'px) scale('+zoom+')';
    const spacing=18*zoom;
    viewport.style.backgroundSize=spacing+'px '+spacing+'px';
    viewport.style.backgroundPosition=panX+'px '+panY+'px';
    el('graph-zoom-label').textContent=Math.round(zoom*100)+'%';queueMap();
  }
  function queueMap(){if(!mapFrame)mapFrame=requestAnimationFrame(()=>{mapFrame=0;updateMap()})}
  function updateMap(){
    const map=el('graph-map'),svg=el('graph-minimap'),viewport=el('graph-scroll');
    if(!graph?.nodes.length||!viewport.clientWidth){map.hidden=true;return}
    const b=bounds(),v={x:-panX/zoom,y:-panY/zoom,w:viewport.clientWidth/zoom,h:viewport.clientHeight/zoom};
    const outside=b.left<v.x||b.top<v.y||b.right>v.x+v.w||b.bottom>v.y+v.h;
    map.hidden=!outside;if(!outside)return;
    const left=Math.min(b.left,v.x),top=Math.min(b.top,v.y),right=Math.max(b.right,v.x+v.w),bottom=Math.max(b.bottom,v.y+v.h),pad=Math.max(right-left,bottom-top)*.035+1;
    svg.setAttribute('viewBox',[left-pad,top-pad,right-left+pad*2,bottom-top+pad*2].join(' '));
    svg.replaceChildren();
    const rect=(x,y,w,h,fill,stroke)=>{
      const r=document.createElementNS('http://www.w3.org/2000/svg','rect');
      for(const [k,val] of Object.entries({x,y,width:w,height:h,fill,stroke,'stroke-width':1,'vector-effect':'non-scaling-stroke'}))r.setAttribute(k,val);
      svg.append(r)
    };
    for(const n of graph.nodes){const r=nodeRect(n);rect(r.x,r.y,r.w,r.h,'var(--accent-soft)','var(--accent)')}
    rect(v.x,v.y,v.w,v.h,'none','var(--muted)');
  }
  function changeZoom(next,anchorX,anchorY){
    if(!graph||gesture)return;closeContext();closeWireMenu();
    const viewport=el('graph-scroll'),cx=anchorX??viewport.clientWidth/2,cy=anchorY??viewport.clientHeight/2;
    const x=(cx-panX)/zoom,y=(cy-panY)/zoom;
    zoom=Math.max(.001,Math.min(2,next));panX=cx-x*zoom;panY=cy-y*zoom;
    canvasSize();
  }
  function fit(){
    if(!graph||gesture||!openNow())return;
    const viewport=el('graph-scroll');if(!viewport.clientWidth||!viewport.clientHeight)return;
    closeContext();closeWireMenu();
    const b=bounds(),w=b.right-b.left,h=b.bottom-b.top,padding=55;
    const inspectorWidth=el('graph-inspector').hidden?0:el('graph-inspector').offsetWidth+25;
    const available=Math.max(viewport.clientWidth*.55,viewport.clientWidth-inspectorWidth);
    zoom=Math.max(.001,Math.min(1,(available-2*padding)/w,(viewport.clientHeight-2*padding)/h));
    panX=available/2-(b.left+b.right)/2*zoom;panY=viewport.clientHeight/2-(b.top+b.bottom)/2*zoom;
    canvasSize();
  }
  // The same type, single-input replacement and acyclic checks govern click,
  // drag and auto-insert. The server independently validates the saved draft.
  function compatibleTypes(a,b){const canonical=x=>({DatasetRef:'RawDataset',TokenDataset:'PreparedDataset'})[x]||x;return a!==undefined&&b!==undefined&&(canonical(a)===canonical(b)||a==='any'||b==='any')}
  function connectionPlan(from,to){
    const src=nodeBy(from.node),dst=nodeBy(to.node);
    if(!src||!dst)return {error:'Connection endpoint no longer exists.'};
    if(src.id===dst.id)return {error:'Cannot connect a node to itself.'};
    const a=portMap(src,'out')[from.port],b=portMap(dst,'in')[to.port];
    if(!compatibleTypes(a,b))return {error:'Incompatible port types: '+a+' → '+b};
    const oldEdge=graph.edges.find(e=>e.to.node===to.node&&e.to.port===to.port);
    const reachable=new Set([dst.id]),queue=[dst.id];
    while(queue.length){const k=queue.pop();for(const e of graph.edges){if(e.from.node===k&&e!==oldEdge&&!reachable.has(e.to.node)){reachable.add(e.to.node);queue.push(e.to.node)}}}
    if(reachable.has(src.id))return {error:'This connection would create a cycle.'};
    return {oldEdge};
  }
  function connectPorts(from,to,selectNode=null){
    const result=connectionPlan(from,to);
    if(result.error){msg(result.error);return false}
    const edge={id:result.oldEdge?.id||id('edge'),from:copy(from),to:copy(to)};
    graph.edges=graph.edges.filter(x=>x!==result.oldEdge).concat(edge);
    pending=null;multi.clear();selected=selectNode?{kind:'node',id:selectNode}:{kind:'edge',id:edge.id};
    closeWireMenu();mark();render();
    if(selectNode)el('graph-inspector').hidden=true;else inspector();return true
  }
  function outputClick(n,port){
    if(busy)return;
    multi.clear();pending=pending?.node===n.id&&pending?.port===port?null:{node:n.id,port};
    selected={kind:'node',id:n.id};compactInspector=false;render();inspector();
    msg(pending?'Select an input to connect '+n.label+' · '+port:(dirty?'Unsaved draft':'Connection cancelled'));
  }
  function inputClick(n,port){
    if(busy)return;
    if(!pending){multi.clear();selected={kind:'node',id:n.id};compactInspector=false;render();inspector();return}
    if(!connectPorts(pending,{node:n.id,port}))render()
  }
  function portEndpoint(p){return {node:p.closest('.graph-node').dataset.node,port:p.dataset.port}}
  function wirePair(origin,dir,target){return dir==='out'?[origin,target]:[target,origin]}
  function wirePlan(origin,dir,p){
    if(p.dataset.direction===dir)return {error:'Connect an output to an input.'};
    return connectionPlan(...wirePair(origin,dir,portEndpoint(p)))
  }
  function clearWireHighlights(){
    el('graph-nodes').querySelectorAll('.graph-port').forEach(p=>p.classList.remove('wire-compatible','wire-target','wire-invalid','pending','incompatible'));
    el('graph-scroll').classList.remove('wiring')
  }
  function highlightWire(origin,dir){
    clearWireHighlights();
    for(const p of el('graph-nodes').querySelectorAll('.graph-port')){
      const ep=portEndpoint(p);
      if(ep.node===origin.node&&ep.port===origin.port&&p.dataset.direction===dir)p.classList.add('pending');
      else if(!wirePlan(origin,dir,p).error)p.classList.add('wire-compatible');
      else p.classList.add('incompatible')
    }
    el('graph-scroll').classList.add('wiring')
  }
  function dropTarget(point){
    return document.elementFromPoint(point.x,point.y)
  }
  function worldPoint(point){
    const r=el('graph-surface').getBoundingClientRect();
    return {x:(point.x-r.left)/zoom,y:(point.y-r.top)/zoom}
  }
  function wireMove(ev){
    const w=wireDrag;if(!w)return;
    w.point={x:ev.clientX,y:ev.clientY};
    if(!w.dragged&&Math.hypot(w.point.x-w.start.x,w.point.y-w.start.y)<4)return;
    if(!w.dragged){
      w.dragged=true;closeWireMenu();closeContext();pending=null;multi.clear();selected=null;
      el('graph-inspector').hidden=true;
      el('graph-nodes').querySelectorAll('.graph-node.selected').forEach(box=>box.classList.remove('selected'));
      highlightWire(w.origin,w.dir);msg('Drop onto a compatible port or empty canvas')
    }
    w.target?.classList.remove('wire-target','wire-invalid');
    w.target=dropTarget(w.point)?.closest('.graph-port')||null;
    const valid=w.target&&!wirePlan(w.origin,w.dir,w.target).error;
    w.target?.classList.add(valid?'wire-target':'wire-invalid');
    updateWirePreview()
  }
  function startWire(e,n,port,dir){
    if(e.button!==0||busy||gesture)return;
    e.preventDefault();e.stopPropagation();
    const origin={node:n.id,port},point={x:e.clientX,y:e.clientY},control=e.currentTarget;
    const w={origin,dir,start:point,point,dragged:false,target:null};
    wireDrag=w;
    w.cancel=pointerGesture(control,e,'wire',wireMove,ev=>{
      if(ev.type==='pointerup')wireMove(ev);
      wireDrag=null;
      clearWireHighlights();
      updateWirePreview();
      if(ev.type!=='pointerup'||busy){render();msg('Connection cancelled');return}
      if(!w.dragged){
        if(dir==='out')outputClick(n,port);else inputClick(n,port);
        return
      }
      const target=dropTarget(w.point);
      const p=target?.closest('.graph-port');
      if(p){
        const result=wirePlan(origin,dir,p);
        if(result.error){msg(result.error);render();return}
        connectPorts(...wirePair(origin,dir,portEndpoint(p)));return
      }
      if(target?.closest('#graph-scroll')&&!target.closest('.graph-node,.graph-edge-hit')){
        openWireMenu(origin,dir,w.point);
      }else{msg('Connection cancelled');render()}
    })
  }
  function wireSuggestions(){
    if(!wireMenu)return [];
    const {origin,dir}=wireMenu,n=nodeBy(origin.node);if(!n)return [];
    const expected=portMap(n,dir)[origin.port],ports=dir==='out'?'inputs':'outputs',items=[];
    for(const [native,lib] of [[true,coreCatalog],[false,catalog]]){
      for(const [kind,spec] of Object.entries(lib)){
        if(spec.hidden||spec.legacy)continue;
        for(const [port,type] of Object.entries(spec[ports]||{})){
          if(compatibleTypes(expected,type))items.push({native,kind,spec,port,type,exact:expected===type})
        }
      }
    }
    return items.sort((a,b)=>Number(b.exact)-Number(a.exact)||Number(b.native)-Number(a.native)||a.spec.label.localeCompare(b.spec.label)||a.port.localeCompare(b.port))
  }
  function placeWireMenu(){
    if(!wireMenu)return;
    const menu=el('graph-wire-menu'),r=document.querySelector('.graph-canvas').getBoundingClientRect();
    menu.style.left=Math.max(6,Math.min(wireMenu.point.x-r.left+8,r.width-menu.offsetWidth-6))+'px';
    menu.style.top=Math.max(6,Math.min(wireMenu.point.y-r.top+8,r.height-menu.offsetHeight-6))+'px'
  }
  function renderWireOptions(){
    const list=el('graph-wire-options');list.replaceChildren();
    const query=el('graph-wire-search').value.toLowerCase().trim();
    const items=wireSuggestions().filter(x=>(x.kind+' '+x.spec.label+' '+x.spec.category+' '+x.port+' '+x.type).toLowerCase().includes(query));
    for(const item of items){
      const b=button(null,()=>insertConnected(item));
      b.dataset.kind=item.kind;b.dataset.native=String(item.native);b.dataset.port=item.port;
      b.append(make('strong',item.spec.label),make('span',(item.native?'Core':'Python · design-only')+' · '+item.spec.category+' · '+item.port+' : '+item.type,'graph-wire-detail'));
      list.append(b)
    }
    if(!items.length)list.append(make('p',query?'No matching compatible nodes.':'No compatible node types in the library.','small muted'));
    placeWireMenu()
  }
  function openWireMenu(origin,dir,point){
    const src=nodeBy(origin.node);if(!src)return;
    closeContext();
    wireMenu={origin,dir,point,world:worldPoint(point)};
    el('graph-wire-heading').textContent=(dir==='out'?'Connect to input · ':'Connect from output · ')+portMap(src,dir)[origin.port];
    el('graph-wire-search').value='';el('graph-wire-menu').hidden=false;
    renderWireOptions();updateWirePreview();
    el('graph-wire-search').focus({preventScroll:true});
  }
  function closeWireMenu(){
    if(!wireMenu)return;
    wireMenu=null;el('graph-wire-menu').hidden=true;
    updateWirePreview()
  }
  function insertConnected(item){
    if(!wireMenu||busy)return;
    const {origin,dir,world}=wireMenu,src=nodeBy(origin.node);
    if(!src){closeWireMenu();return}
    const spec=(item.native?coreCatalog:catalog)[item.kind],targetPorts=dir==='out'?spec?.inputs:spec?.outputs;
    if(!compatibleTypes(portMap(src,dir)[origin.port],targetPorts?.[item.port])){closeWireMenu();msg('Node definition changed; drag the connection again.');return}
    const w=196,h=90+35*(Object.keys(spec.inputs||{}).length+Object.keys(spec.outputs||{}).length);
    const clamp=v=>Math.max(-100000,Math.min(100000,Math.round(v)));
    const taken=graph.nodes.map(nodeRect);
    let x=clamp(world.x+(dir==='out'?12:-w-12)),y=clamp(world.y-75);
    // Keep the new node near the drop origin and avoid covering existing nodes.
    const collision=(a,b)=>taken.some(r=>a<r.x+r.w+12&&a+w+12>r.x&&b<r.y+r.h+12&&b+h+12>r.y);
    if(collision(x,y)){
      let found=false;const base=y;
      for(let i=1;i<=graph.nodes.length+1&&!found;i++){
        for(const sign of [1,-1]){const next=clamp(base+sign*i*(h+20));if(!collision(x,next)){y=next;found=true;break}}
      }
      if(!found){const b=bounds();x=clamp(b.right+45);y=clamp(b.top)}
    }
    const n=newNode(item.kind,x,y,item.native);if(!n)return;
    graph.nodes.push(n);
    const ok=connectPorts(...wirePair(origin,dir,{node:n.id,port:item.port}),n.id);
    if(!ok){graph.nodes.pop();closeWireMenu();render();return}
    const view=el('graph-scroll').getBoundingClientRect(),placed=el('graph-node-'+n.id).getBoundingClientRect(),pad=16;
    // At an edge of the viewport pan only as far as needed to reveal the new
    // node, rather than snapping the camera back to the palette origin.
    panX+=placed.width>view.width-2*pad?view.left+view.width/2-(placed.left+placed.width/2):
      placed.left<view.left+pad?view.left+pad-placed.left:placed.right>view.right-pad?view.right-pad-placed.right:0;
    panY+=placed.height>view.height-2*pad?view.top+view.height/2-(placed.top+placed.height/2):
      placed.top<view.top+pad?view.top+pad-placed.top:placed.bottom>view.bottom-pad?view.bottom-pad-placed.bottom:0;
    canvasSize();drawEdges()
  }
  function pointerGesture(target,e,kind,move,end){
    if(gesture)return;
    const pid=e.pointerId;gesture=kind;
    target.setPointerCapture(pid);
    function onMove(ev){if(ev.pointerId===pid)move(ev)}
    function finish(ev){
      if(ev.pointerId!==pid)return;
      target.removeEventListener('pointermove',onMove);target.removeEventListener('pointerup',finish);
      target.removeEventListener('pointercancel',finish);target.removeEventListener('lostpointercapture',finish);
      if(target.hasPointerCapture(pid))target.releasePointerCapture(pid);
      gesture=null;end(ev);
    }
    target.addEventListener('pointermove',onMove);target.addEventListener('pointerup',finish);
    target.addEventListener('pointercancel',finish);target.addEventListener('lostpointercapture',finish);
    return ()=>finish({pointerId:pid,type:'pointercancel'});
  }
  function drag(e,n,box){
    if(e.button!==0||busy||gesture)return;
    e.preventDefault();e.stopPropagation();closeWireMenu();
    if(e.shiftKey){
      if(selected?.kind==='node'&&!multi.size&&!['boundary_in','boundary_out'].includes(nodeBy(selected.id)?.kind))multi.add(selected.id);
      if(!['boundary_in','boundary_out'].includes(n.kind)){if(multi.has(n.id))multi.delete(n.id);else multi.add(n.id)}
      selected=multi.size?{kind:'node',id:[...multi].at(-1)}:null;pending=null;render();inspector();return
    }
    multi.clear();selected={kind:'node',id:n.id};pending=null;compactInspector=true;
    el('graph-nodes').querySelectorAll('.graph-port.pending,.graph-port.incompatible').forEach(x=>x.classList.remove('pending','incompatible'));
    el('graph-nodes').querySelectorAll('.graph-node').forEach(x=>x.classList.toggle('selected',x===box));
    inspector();const head=e.currentTarget,ox=n.x,oy=n.y,sx=e.clientX,sy=e.clientY;
    let moved=false;
    pointerGesture(head,e,'node',ev=>{
      const x=Math.max(-100000,Math.min(100000,ox+(ev.clientX-sx)/zoom)),y=Math.max(-100000,Math.min(100000,oy+(ev.clientY-sy)/zoom));
      if(Math.abs(x-ox)+Math.abs(y-oy)>2)moved=true;
      if(moved){n.x=Math.round(x);n.y=Math.round(y);box.style.left=n.x+'px';box.style.top=n.y+'px';drawEdges();queueMap()}
    },()=>{if(moved)mark();drawEdges();queueMap();inspector()});
  }
  function removeNode(n){
    if(!nodeBy(n.id)||n.kind.startsWith('boundary_')||busy)return;
    const prefix=trail.map(x=>x.id).join('/')+'/'+n.id;
    for(const k of invalidFields.keys())if(k.startsWith(prefix+':')||k.startsWith(prefix+'/'))invalidFields.delete(k);
    graph.nodes=graph.nodes.filter(x=>x.id!==n.id);
    graph.edges=graph.edges.filter(e=>e.from.node!==n.id&&e.to.node!==n.id);
    setExpanded(n,false);clearSelection();mark();render();inspector()
  }
  function disconnectNode(n,dir){
    if(!nodeBy(n.id)||busy)return;
    graph.edges=graph.edges.filter(e=>!(dir==='in'&&e.to.node===n.id)&&!(dir==='out'&&e.from.node===n.id)&&!(dir==='all'&&(e.to.node===n.id||e.from.node===n.id)));
    clearSelection();selected={kind:'node',id:n.id};mark();render();inspector()
  }
  function centerNode(n){
    if(!nodeBy(n.id))return;
    const r=nodeRect(n),v=el('graph-scroll'),w=el('graph-inspector').hidden?v.clientWidth:Math.max(v.clientWidth*.55,v.clientWidth-el('graph-inspector').offsetWidth-25);
    panX=w/2-(r.x+r.w/2)*zoom;panY=v.clientHeight/2-(r.y+r.h/2)*zoom;canvasSize()
  }
  function duplicateNode(n){
    if(!nodeBy(n.id)||n.kind.startsWith('boundary_')||busy)return;
    if(graph.nodes.length>=200){msg('Node limit reached in this graph.');return}
    const prefix=trail.map(x=>x.id).join('/')+'/'+n.id;
    if([...invalidFields.keys()].some(k=>k.startsWith(prefix+':')||k.startsWith(prefix+'/'))){msg('Fix invalid fields before duplicating this node.');return}
    const clone=copy(n),r=nodeRect(n),taken=graph.nodes.map(nodeRect);
    clone.id=id('node');clone.label=n.label.slice(0,115)+' copy';
    const free=(x,y)=>Math.abs(x)<=100000&&Math.abs(y)<=100000&&!taken.some(a=>x<a.x+a.w+20&&x+r.w+20>a.x&&y<a.y+a.h+20&&y+r.h+20>a.y);
    let found=false;
    for(let i=1;i<=graph.nodes.length+1&&!found;i++){
      for(const [x,y] of [[r.x+i*(r.w+44),r.y],[r.x,r.y+i*(r.h+44)],[r.x-i*(r.w+44),r.y],[r.x,r.y-i*(r.h+44)]]){
        if(free(x,y)){clone.x=x;clone.y=y;found=true;break}
      }
    }
    if(!found){msg('No space for a duplicate within the canvas coordinate limits.');return}
    // Internal subgraph wiring is part of the node. External wires are not
    // duplicated; silently attaching them would violate one-input contracts.
    graph.nodes.push(clone);clearSelection();selected={kind:'node',id:clone.id};mark();render();inspector();centerNode(clone)
  }
  function editNodeFromMenu(n,field=null,keepMulti=false){
    if(!nodeBy(n.id))return;
    if(!keepMulti)multi.clear();
    selected={kind:'node',id:n.id};pending=null;
    if(keepMulti&&multi.size>1){render();inspector();el('graph-inspector-content').querySelector('[data-group-name]')?.focus();return}
    selectNode(n);
    const editor=isExpanded(n)?el('graph-node-'+n.id)?.querySelector('.graph-inline-editor'):el('graph-inspector-content');
    if(field==='label')editor?.querySelector('label input')?.focus({preventScroll:true});
    else if(field==='group')editor?.querySelector('[data-group-name]')?.focus();
    else editor?.querySelector('input,textarea,select,button')?.focus({preventScroll:true})
  }
  function closeContext(restoreFocus=false){
    const target=contextNode;contextNode=null;
    const menu=el('graph-context-menu');if(menu)menu.hidden=true;
    if(target){const box=el('graph-node-'+target);box?.classList.remove('context-target');if(restoreFocus)box?.querySelector('.graph-node-head')?.focus()}
  }
  async function forkNativeNode(n){
    const name=prompt('New custom package ID (the native graph node remains unchanged)',n.operation.replace(/^tns-/,'')+'-custom');
    if(!name)return;
    try{
      const selected=Object.fromEntries((coreCatalog[n.operation].fork_parameters||[]).filter(k=>k in n.params).map(k=>[k,copy(n.params[k])]));
      const row=await api('/api/custom-nodes',{action:'fork',package:name.trim(),operation:n.operation,params:selected});
      msg('Fork created: '+row.package+' · review and trust locally before use');
      if(window.openCustomNodeDevelopment)window.openCustomNodeDevelopment(row);
    }catch(e){msg(e.message)}
  }
  function contextMenu(e,n){
    e.preventDefault();e.stopPropagation();
    if(!graph||busy||gesture||!nodeBy(n.id))return;
    closeContext();closeWireMenu();contextNode=n.id;pending=null;
    // The menu itself is the current editor. Do not leave an unrelated
    // inspector or selected edge on screen; preserve an intentional multi-selection.
    if(!multi.has(n.id)||multi.size<2){multi.clear();selected=null;compactInspector=false}
    el('graph-inspector').hidden=true;
    el('graph-nodes').querySelectorAll('.graph-node').forEach(box=>box.classList.toggle('selected',multi.has(box.dataset.node)));
    el('graph-nodes').querySelectorAll('.graph-port.pending,.graph-port.incompatible').forEach(p=>p.classList.remove('pending','incompatible'));
    drawEdges();
    el('graph-node-'+n.id)?.classList.add('context-target');
    const menu=el('graph-context-menu');menu.replaceChildren();menu.hidden=false;
    const heading=make('div',n.label,'context-heading');heading.setAttribute('role','presentation');menu.append(heading);
    const boundary=n.kind.startsWith('boundary_');
    const action=(label,fn,disabled=false,danger=false)=>{
      const b=button(label,()=>{closeContext();fn()},danger?'danger-action':'subtle');
      b.setAttribute('role','menuitem');b.disabled=disabled;menu.append(b)
    };
    const sep=()=>{const line=make('div',null,'context-separator');line.setAttribute('role','separator');menu.append(line)};
    if(n.kind==='subgraph')action('Open subgraph',()=>openSubgraph(n));
    action(boundary?'Inspect interface':'Edit node',()=>editNodeFromMenu(n));
    if(isExpanded(n))action('Collapse node',()=>toggleExpanded(n,false));
    if(!boundary)action('Rename',()=>editNodeFromMenu(n,'label'));
    action('Center in canvas',()=>centerNode(n));
    if(!boundary){sep();action('Duplicate node',()=>duplicateNode(n));
      if(n.kind==='core'&&coreCatalog[n.operation]?.forkable)action('Fork as Custom Node',()=>forkNativeNode(n));
      const keep=multi.size>1&&multi.has(n.id);
      action(keep?'Group selected nodes':'Group into subgraph',()=>editNodeFromMenu(n,'group',keep))
    }
    sep();
    const hasIn=graph.edges.some(x=>x.to.node===n.id),hasOut=graph.edges.some(x=>x.from.node===n.id);
    action('Disconnect inputs',()=>disconnectNode(n,'in'),!hasIn);
    action('Disconnect outputs',()=>disconnectNode(n,'out'),!hasOut);
    action('Disconnect all',()=>disconnectNode(n,'all'),!hasIn&&!hasOut);
    if(!boundary){sep();action('Delete node',()=>{if(n.kind!=='subgraph'||confirm('Delete this subgraph and all its inner nodes from the draft?'))removeNode(n)},false,true)}
    const editor=document.querySelector('.graph-canvas'),r=editor.getBoundingClientRect(),target=el('graph-node-'+n.id).getBoundingClientRect();
    const x=(e.type==='keydown'?target.left+20:e.clientX)-r.left,y=(e.type==='keydown'?target.top+20:e.clientY)-r.top;
    menu.style.left=Math.max(6,Math.min(x,editor.clientWidth-menu.offsetWidth-6))+'px';
    menu.style.top=Math.max(6,Math.min(y,editor.clientHeight-menu.offsetHeight-6))+'px';
    menu.querySelector('button:not(:disabled)')?.focus({preventScroll:true})
  }
  function titleNode(n,head){
    head.querySelector('strong').textContent=n.label+(n.kind==='core'&&n.params.implementation?' · '+n.params.implementation:'');
    head.setAttribute('aria-label',n.label+' node actions');
    const toggle=head.querySelector('.graph-node-toggle');
    toggle.setAttribute('aria-label',(isExpanded(n)?'Collapse ':'Expand ')+n.label)
  }
  function portsNode(n,list){
    list.replaceChildren();
    for(const dir of ['in','out'])for(const [port,type] of Object.entries(portMap(n,dir))){
      const b=button((dir==='out'?type+' · '+port:port+' · '+type),e=>{if(e.detail===0){if(dir==='out')outputClick(n,port);else inputClick(n,port)}},'graph-port');
      b.onpointerdown=e=>startWire(e,n,port,dir);
      b.dataset.direction=dir;b.dataset.port=port;
      const optional=dir==='in'&&optionalInput(n,port);
      b.title=(dir==='out'?'Output ':'Input ')+port+': '+type+(optional?' (optional)':'')+' · Drag to connect';
      b.classList.toggle('optional',!!optional);
      b.classList.toggle('pending',dir==='out'&&pending?.node===n.id&&pending.port===port);
      b.classList.toggle('connected',dir==='in'&&graph.edges.some(e=>e.to.node===n.id&&e.to.port===port));
      if(pending&&dir==='in'){const from=nodeBy(pending.node),t=from&&portMap(from,'out')[pending.port];b.classList.toggle('incompatible',n.id===pending.node||!compatibleTypes(t,type))}
      list.append(b)
    }
  }
  function refreshInline(n){
    const box=el('graph-node-'+n.id),body=box?.querySelector('.graph-inline-editor');if(!body){if(selected?.kind==='node'&&selected.id===n.id&&compactInspector)inspector();return}
    const y=body.scrollTop;body.replaceChildren();nodeFields(body,n);body.scrollTop=y;drawEdges();queueMap()
  }
  function render(){
    if(!graph)return;
    closeContext();closeWireMenu();const container=el('graph-nodes');
    const oldScroll=new Map([...container.querySelectorAll('.graph-inline-editor')].map(e=>[e.closest('.graph-node').dataset.node,e.scrollTop]));
    container.replaceChildren();
    for(const n of graph.nodes){
      const expanded=isExpanded(n);
      const box=make('article',null,'graph-node '+n.kind+(expanded?' expanded':'')+((selected?.kind==='node'&&selected.id===n.id)||multi.has(n.id)?' selected':''));
      box.id='graph-node-'+n.id;box.dataset.node=n.id;box.style.left=n.x+'px';box.style.top=n.y+'px';
      const h=make('div',null,'graph-node-head');h.append(make('span',n.kind==='subgraph'?'Subgraph · '+(n.graph.nodes.length-2)+' nodes':n.kind.startsWith('boundary_')?'Interface':n.kind==='core'?coreCatalog[n.operation]?.category||'Core':catalog[n.definition_id]?.category||'Python','graph-node-kind'),make('strong',''));
      const toggle=button(expanded?'▴':'▾',()=>toggleExpanded(n),'graph-node-toggle');
      toggle.title=expanded?'Collapse node':'Expand node';toggle.setAttribute('aria-expanded',String(expanded));
      toggle.setAttribute('aria-controls','graph-fields-'+n.id);toggle.onpointerdown=e=>e.stopPropagation();
      h.append(toggle);titleNode(n,h);
      h.onpointerdown=e=>{if(!e.target.closest('button'))drag(e,n,box)};h.tabIndex=0;
      box.oncontextmenu=e=>{if(!e.target.closest('input,textarea,select'))contextMenu(e,n)};
      h.onkeydown=e=>{if(e.target!==h)return;if(e.key==='ContextMenu'||(e.shiftKey&&e.key==='F10'))contextMenu(e,n);else if(e.key==='Enter'){e.preventDefault();selectNode(n)}else if(e.key===' '){e.preventDefault();toggleExpanded(n)}};
      h.ondblclick=e=>{if(!e.target.closest('button'))toggleExpanded(n)};
      const list=make('div',null,'graph-port-list');portsNode(n,list);
      box.append(h,list);if(n.kind==='subgraph')box.append(button('Open subgraph',()=>openSubgraph(n),'subtle graph-node-open'));
      if(expanded){
        const body=make('div',null,'graph-inline-editor');body.id='graph-fields-'+n.id;
        body.setAttribute('aria-label','Parameters for '+n.label);
        box.append(body);nodeFields(body,n);
        // Select without recreating editors; typing, selections and open dropdowns
        // must not be disrupted by clicks inside an expanded node.
        body.onpointerdown=e=>{if(e.button===0&&(multi.size||selected?.id!==n.id||selected?.kind!=='node'))selectNode(n)};
        body.onfocusin=()=>{if(multi.size||selected?.id!==n.id||selected?.kind!=='node')selectNode(n)}
      }
      container.append(box);
      if(expanded)box.querySelector('.graph-inline-editor').scrollTop=oldScroll.get(n.id)||0;
    }
    canvasSize();paintExecution();drawEdges();
  }
  function anchor(endpoint,dir){
    const box=document.getElementById('graph-node-'+endpoint.node);if(!box)return null;
    const port=[...box.querySelectorAll('.graph-port')].find(p=>p.dataset.direction===dir&&p.dataset.port===endpoint.port);if(!port)return null;
    const b=port.getBoundingClientRect(),s=el('graph-surface').getBoundingClientRect();
    return {x:((dir==='out'?b.right:b.left)-s.left)/zoom,y:(b.top+b.height/2-s.top)/zoom}
  }
  function wirePath(a,b){
    const d=Math.max(45,Math.abs(a.x-b.x)*.5);
    return 'M '+a.x+' '+a.y+' C '+(a.x+d)+' '+a.y+' '+(b.x-d)+' '+b.y+' '+b.x+' '+b.y
  }
  function updateWirePreview(){
    const w=wireDrag?.dragged?wireDrag:wireMenu;
    let line=el('graph-wire-preview');
    if(!w){line?.remove();return}
    const fixed=anchor(w.origin,w.dir);
    if(!fixed){line?.remove();return}
    const invalid=w.target&&wirePlan(w.origin,w.dir,w.target).error;
    const other=w.target&&!invalid?anchor(portEndpoint(w.target),w.target.dataset.direction):worldPoint(w.point);
    if(!other)return;
    if(!line){line=document.createElementNS('http://www.w3.org/2000/svg','path');line.id='graph-wire-preview';el('graph-edges').append(line)}
    line.setAttribute('d',w.dir==='out'?wirePath(fixed,other):wirePath(other,fixed));
    line.setAttribute('class','graph-wire-preview'+(invalid?' invalid':''))
  }
  function drawEdges(){
    const svg=el('graph-edges');svg.replaceChildren();
    const ns='http://www.w3.org/2000/svg';
    for(const e of graph?.edges||[]){
      const a=anchor(e.from,'out'),b=anchor(e.to,'in');if(!a||!b)continue;
      const path=wirePath(a,b);
      const line=document.createElementNS(ns,'path');line.setAttribute('d',path);line.setAttribute('class','graph-edge'+(selected?.kind==='edge'&&selected.id===e.id?' selected':''));
      const hit=document.createElementNS(ns,'path');hit.setAttribute('d',path);hit.setAttribute('class','graph-edge-hit');hit.dataset.edge=e.id;hit.onclick=ev=>{ev.stopPropagation();closeWireMenu();multi.clear();selected={kind:'edge',id:e.id};pending=null;drawEdges();inspector()};
      svg.append(line,hit)
    }
    updateWirePreview()
  }
  async function groupSelected(label){
    const ids=multi.size?[...multi]:selected?.kind==='node'?[selected.id]:[];
    if(!label.trim()||!ids.length||busy||invalidFields.size)return;
    const groupId=id('group');
    let op={op:'group',ids,id:groupId,label:label.trim()};
    for(const step of [...trail].reverse())op={op:'edit_subgraph',id:step.id,operations:[op]};
    busy=true;lockEditor(true);
    try{
      const r=await api('/api/graph',{action:'transform',graph:rootGraph,operations:[op]});
      rootGraph=copy(r.graph);restorePath();palette();multi.clear();selected={kind:'node',id:groupId};pending=null;mark();render();inspector();breadcrumb()
    }catch(e){msg(e.message)}
    finally{busy=false;lockEditor(false)}
  }
  function groupControls(box,defaultName='Subgraph',n=null){
    const name=input('Subgraph name',defaultName,()=>{});name.querySelector('input').dataset.groupName='true';box.append(name,button('Group into subgraph',()=>{if(n)selectNode(n);groupSelected(name.querySelector('input').value)},'primary'))
  }
  function coreFields(box,n){
    const spec=coreCatalog[n.operation]||{},p=n.params;
    const field=(title,value,set,choices=null)=>{
      const label=make('label',title);
      let i;
      if(choices){i=make('select');for(const opt of choices){const o=make('option',typeof opt==='string'?opt:opt.label);o.value=typeof opt==='string'?opt:opt.value;i.append(o)}if(![...i.options].some(o=>o.value===String(value))){const o=make('option',String(value));o.value=String(value);i.append(o)}i.value=String(value);i.onchange=()=>set(i.value)}
      else if(typeof value==='boolean'){i=make('input');i.type='checkbox';i.checked=value;i.onchange=()=>set(i.checked)}
      else{i=make('input');i.type=typeof value==='number'?'number':'text';i.value=String(value??'');if(i.type==='number')i.step='any';i.onchange=()=>set(i.type==='number'?Number(i.value):i.value)}
      i.setAttribute('aria-label',title);label.append(i);box.append(label);return i
    };
    if(spec.custom_package){
      box.append(make('p','Custom package '+spec.custom_package+' · '+spec.custom_version+' · '+(spec.custom_ready?'locally trusted':'unavailable or not trusted'),'small muted'));
      for(const [k,v] of Object.entries(p)){
        const schema=spec.parameter_schema?.[k]||{};
        const set=x=>{p[k]=x;mark()};
        if(schema.choices){
          const label=make('label',k),i=make('select');i.setAttribute('aria-label',k);
          schema.choices.forEach((value,index)=>{const o=make('option',JSON.stringify(value));o.value=String(index);i.append(o)});
          i.value=String(schema.choices.findIndex(x=>JSON.stringify(x)===JSON.stringify(v)));
          i.onchange=()=>set(copy(schema.choices[Number(i.value)]));label.append(i);box.append(label);
        }else if(schema.type==='array'||schema.type==='object'){
          const key=trail.map(x=>x.id).join('/')+'/'+n.id+':custom:'+k;
          const holder=input(k,invalidFields.get(key)??JSON.stringify(v,null,2),()=>{},{area:true,rows:4});
          const area=holder.querySelector('textarea');area.setAttribute('aria-invalid',String(invalidFields.has(key)));
          area.onchange=()=>{try{const value=JSON.parse(area.value);if(schema.type==='array'?!Array.isArray(value):!value||Array.isArray(value)||typeof value!=='object')throw Error('Use a JSON '+schema.type);invalidFields.delete(key);area.setAttribute('aria-invalid','false');set(value)}catch(e){invalidFields.set(key,area.value);area.setAttribute('aria-invalid','true');mark();msg(e.message)}};
          box.append(holder);
        }else{
          const control=field(k,v,set);
          if(schema.type==='integer')control.step='1';
          if(schema.minimum!==undefined)control.min=schema.minimum;
          if(schema.maximum!==undefined)control.max=schema.maximum;
        }
      }
      return
    }
    box.append(make('p','Native operation · '+spec.role,'small muted'));
    if(spec.variants){
      field('Implementation',p.implementation,v=>{p.implementation=v;p.options=copy(spec.variants[v]?.defaults||{});mark();render();inspector()},Object.keys(spec.variants));
      const variant=spec.variants[p.implementation];
      if(variant){
        for(const k of variant.parameters){
          const value=p.options[k]??variant.defaults[k];
          if(typeof value==='number'||typeof value==='boolean'||typeof value==='string'){
            field(k,value,v=>{p.options[k]=v;mark();refreshInline(n)});
          }else if(variant.required.includes(k)){
            field(k,value??'',v=>{try{p.options[k]=JSON.parse(v)}catch{p.options[k]=v}mark();refreshInline(n)})
          }
        }
        // Array/optional constructor args and missing required options remain
        // editable without inventing parameter semantics.
        const token=trail.map(x=>x.id).join('/')+'/'+n.id+':options';
        const raw=input('Options (JSON)',invalidFields.get(token)??JSON.stringify(p.options,null,2),()=>{},{area:true});
        raw.querySelector('textarea').onchange=e=>{try{const v=JSON.parse(e.target.value);if(!v||Array.isArray(v)||typeof v!=='object')throw Error('Use an object');p.options=v;invalidFields.delete(token);mark();refreshInline(n)}catch(e2){invalidFields.set(token,e.target.value);e.target.setAttribute('aria-invalid','true');mark();msg(e2.message)}};
        raw.querySelector('textarea').setAttribute('aria-invalid',String(invalidFields.has(token)));box.append(raw);
        if(variant.required.length)box.append(make('p','Required options: '+variant.required.join(', '),'small muted'))
      }
      return
    }
    for(const [k,v] of Object.entries(p)){
      if(n.operation==='tns-dataset'&&['token_budget','token_budget_mode','validation_fraction','seed'].includes(k))continue;
      if(n.operation==='tns-prepared-dataset'&&k==='preparation_sha256')continue;
      if(n.operation==='tns-posttrain-data'&&p.objective==='sft'&&k==='token_budget_mode')continue;
      if(n.operation==='tns-posttrain-update'&&p.update==='full'&&['rank','alpha','dropout','target_modules'].includes(k))continue;
      if(n.operation==='tns-model'&&p.architecture!=='flexolmo'&&['specialist_count','flex_top_k'].includes(k))continue;
      if(n.operation==='tns-distribution'&&p.strategy!=='flexolmo'&&['reference_worker','expert_workers'].includes(k))continue;
      if(n.operation==='tns-train'&&['expert_steps','expert_batch_size'].includes(k)){
        const link=graph.edges.find(e=>e.to.node===n.id&&e.to.port==='model'),model=graph.nodes.find(x=>x.id===link?.from.node);
        if(model?.operation==='tns-model'&&model.params.architecture!=='flexolmo')continue;
      }
      if(n.operation==='tns-acquire-data'&&p.resume_id&&['source_id','target_bytes','download_bytes','unlimited'].includes(k))continue;
      if(n.operation==='tns-acquire-data'&&p.unlimited&&['target_bytes','download_bytes'].includes(k))continue;
      if(k==='preparation_id'&&n.operation==='tns-prepared-dataset'){
        const rows=[];
        const i=field('Saved prepared dataset',v,x=>{
          const selected=rows.find(row=>row.id===x);
          p.preparation_id=x;p.preparation_sha256=selected?.result_sha256||'';
          mark();render();inspector()
        },[{value:'',label:'Select verified preparation'}]);
        api('/api/data/preprocessing?view=library').then(r=>{
          if(!i.isConnected)return;
          rows.push(...(r.preparations||[]));
          for(const row of rows){
            const r=row.library_recipe||{};
            const label=(r.ref||'Dataset')+' · '+Number(row.tokens||0).toLocaleString()+' tokens · '+(r.tokenizer_type||'')+' '+(r.vocab_size||'')+' · ctx '+(r.context_length||'?')+' · '+row.id.slice(0,8);
            const prior=[...i.options].find(o=>o.value===row.id);
            if(prior)prior.textContent=label;else{const o=make('option',label);o.value=row.id;i.append(o)}
          }
          i.value=p.preparation_id
        }).catch(()=>{});
        box.append(make('p',p.preparation_sha256?'Pinned preparation SHA-256: '+p.preparation_sha256.slice(0,16)+'…':'The exact saved token shards and their original tokenizer are verified by Preflight.','small muted'));
      }else if(k==='token_budget_mode'){
        field('Budget behavior',v,x=>{p[k]=x;mark()},[{value:'up_to',label:'Up to budget'},{value:'exact',label:'Require exact budget'}]);
      }else if(k==='tokenizer_type'&&n.operation==='tns-prepare-data'){
        field('Tokenizer',v,x=>{p[k]=x;if(x==='byte')p.vocab_size=256;else if(Number(p.vocab_size)<258)p.vocab_size=8192;mark();render();inspector()},spec.choices?.[k]||['byte','bpe']);
      }else if(k==='source_id'&&n.operation==='tns-acquire-data'){
        const i=field('Saved dataset source',v,x=>{p[k]=x;mark()},[{value:'',label:'Select source'}]);
        api('/api/data/sources').then(r=>{if(!i.isConnected)return;for(const f of r.sources||[]){if([...i.options].some(o=>o.value===f.id))continue;const o=make('option',f.name||f.id);o.value=f.id;i.append(o)}i.value=p[k]}).catch(()=>{});
      }else if(k==='resume_id'&&n.operation==='tns-acquire-data'){
        const i=field('Resume pinned acquisition',v,x=>{p[k]=x;mark();render();inspector()},[{value:'',label:'Start a new acquisition'}]);
        api('/api/data/builder').then(r=>{if(!i.isConnected)return;for(const f of r.builds||[]){if(!['failed','interrupted','cancelled','underfilled'].includes(f.status)||[...i.options].some(o=>o.value===f.id))continue;const o=make('option',f.id+' · '+f.status);o.value=f.id;i.append(o)}i.value=p[k]}).catch(()=>{});
      }else if(k==='unlimited'&&n.operation==='tns-acquire-data'){
        field('Entire file list (no aggregate limit)',v,x=>{p[k]=x;mark();render();inspector()});
      }else if(k==='target_bytes'&&n.operation==='tns-acquire-data'){
        field('Stored original files (bytes)',v,x=>{p[k]=x;mark()});
      }else if(k==='download_bytes'&&n.operation==='tns-acquire-data'){
        field('Download budget bytes (0 = automatic)',v,x=>{p[k]=x;mark()});
      }else if(k==='specialist_count'&&n.operation==='tns-prepare-data'){
        field('Independent specialists (0 = dense)',v,x=>{p[k]=x;mark()});
      }else if(k==='ref'){
        const i=field('Dataset',v,x=>{p[k]=x;mark()},[{value:'',label:'Select dataset'}]);
        api('/api/data/library').then(r=>{if(!i.isConnected)return;for(const f of r.files||[]){if(f.graph_selectable===false||f.ref==='current')continue;if([...i.options].some(o=>o.value===f.ref))continue;const o=make('option',f.display_name||f.filename||f.ref);o.value=f.ref;i.append(o)}i.value=p[k]}).catch(()=>{});
      }else if(k==='adapter_run'){
        const i=field('Saved LoRA adapter',v,x=>{p[k]=x;mark()},[{value:'',label:'Select adapter'}]);
        api('/api/inference/adapters').then(r=>{if(!i.isConnected)return;for(const m of r.adapters||[]){if([...i.options].some(o=>o.value===m.run_id))continue;const o=make('option',m.run_id+' · '+m.base_run);o.value=m.run_id;i.append(o)}i.value=p[k]}).catch(()=>{});
      }else if(k==='model_ref'){
        const resume=n.operation==='tns-load-training-checkpoint';
        const i=field(resume?'Training checkpoint':'Saved model',v,x=>{p[k]=x;mark()},[{value:'',label:resume?'Select a graph training checkpoint':'Select a saved model'}]);
        if(resume)box.append(make('p','Exact continuation requires a protocol 15 graph checkpoint. Preflight verifies eligibility.','small muted'));
        api('/api/inference/models').then(r=>{if(!i.isConnected)return;for(const m of r.data||[]){if(!(resume?m.variant==='trunk':['merged','trunk'].includes(m.variant))||m.id!==m.run_id+':'+m.variant||[...i.options].some(o=>o.value===m.id))continue;const o=make('option',m.run_id+' · '+m.variant);o.value=m.id;i.append(o)}i.value=p[k]}).catch(()=>{});
      }else if(k==='prompt'){
        const f=input('Prompt',v,x=>{p[k]=x;mark()},{area:true,rows:4});box.append(f);
      }else if(k==='target_modules'&&Array.isArray(v)){
        const label=make('label','LoRA target modules');const i=make('textarea');i.setAttribute('aria-label','LoRA target modules');i.rows=3;i.value=v.join('\n');i.onchange=()=>{p[k]=i.value.split(/[\n,]/).map(s=>s.trim()).filter(Boolean);mark()};label.append(i);box.append(label);
      }else if(k==='workers'&&Array.isArray(v)){
        workerPoolField(box,n,p,k);
      }else if(k==='reference_worker'){
        box.append(make('label','Public reference worker'));
        box.append(registeredWorkerSelect(v,x=>{p[k]=x;mark()},'Public reference worker'));
      }else if(k==='expert_workers'&&Array.isArray(v)){
        expertWorkersField(box,p,k);
      }else{
        const opts=spec.choices?.[k]||(k==='type'?['byte','bpe']:k==='architecture'?['qwen3','modern']:k==='format'?['safetensors','checkpoint']:null);
        field(k,v,x=>{p[k]=x;if(k==='objective'&&x==='sft'&&n.operation==='tns-posttrain-data')p.token_budget_mode='up_to';mark();if((k==='update'&&n.operation==='tns-posttrain-update')||k==='architecture'||k==='strategy'||k==='objective'){render();inspector()}},opts)
      }
    }
  }
  function registeredWorkerSelect(value,changed,title){
    const select=make('select');select.setAttribute('aria-label',title);
    const add=(name,label=name)=>{if([...select.options].some(o=>o.value===name))return;const o=make('option',label);o.value=name;select.append(o)};
    add('','Select worker');add('local');if(value)add(value);select.value=value||'';
    select.onchange=()=>changed(select.value);
    api('/api/state?include_curves=0').then(r=>{
      if(!select.isConnected)return;
      for(const [name,info] of Object.entries(r.nodes||{})){
        add(name,name+(info.online===false?' (offline)':'')+(info.enabled===false?' (disabled)':''));
      }
    }).catch(()=>{});
    return select
  }
  function expertWorkersField(box,p,k){
    const list=make('div',null,'graph-worker-list');
    const draw=()=>{
      list.replaceChildren();
      p[k].forEach((worker,i)=>{
        const title='Specialist '+i+' worker',row=make('div',null,'graph-worker-row');
        const select=registeredWorkerSelect(worker,x=>{p[k][i]=x;mark()},title);
        const remove=button('×',()=>{p[k].splice(i,1);mark();draw()});
        remove.setAttribute('aria-label','Remove specialist '+i);
        row.append(make('span','Specialist '+i),select,remove);list.append(row)
      });
      if(!p[k].length)list.append(make('p','No specialists assigned','small muted'));
    };
    box.append(make('label','Specialist assignments'),make('p','Match the model specialist count. Each selected worker must belong to the connected pool. A worker can train multiple slots sequentially.','small muted'),list,
      button('Add specialist assignment',()=>{if(p[k].length<64){p[k].push('');mark();draw()}}));
    draw()
  }
  function workerPoolField(box,n,p,k){
    const holder=make('div',null,'graph-worker-pool'),list=make('div',null,'graph-worker-list');
    const add=make('select');add.setAttribute('aria-label','Available worker');
    const addButton=button('Add worker',()=>{if(add.value&&!p[k].includes(add.value)){p[k].push(add.value);changed()}});
    const addRow=make('div',null,'graph-worker-row');addRow.append(add,addButton);
    function changed(){mark();drawList();queueMap()}
    function drawList(){
      list.replaceChildren();
      if(!p[k].length)list.append(make('p','Automatic: use an eligible worker','small muted'));
      p[k].forEach((worker,i)=>{
        const row=make('div',null,'graph-worker-row');
        const up=button('↑',()=>{[p[k][i-1],p[k][i]]=[p[k][i],p[k][i-1]];changed()});
        const down=button('↓',()=>{[p[k][i+1],p[k][i]]=[p[k][i],p[k][i+1]];changed()});
        const remove=button('×',()=>{p[k].splice(i,1);changed()});
        up.disabled=i===0;down.disabled=i===p[k].length-1;
        up.setAttribute('aria-label','Move '+worker+' up');down.setAttribute('aria-label','Move '+worker+' down');remove.setAttribute('aria-label','Remove '+worker);
        row.append(make('span',worker),up,down,remove);list.append(row)
      });
      [...add.options].forEach(o=>{o.disabled=p[k].includes(o.value)});if(add.selectedOptions[0]?.disabled)add.value='';
    }
    holder.append(make('label','Workers in priority order'),list,addRow);box.append(holder);
    const first=make('option','Select worker');first.value='';add.append(first);
    const local=make('option','local');local.value='local';add.append(local);
    drawList();
    api('/api/state?include_curves=0').then(r=>{if(!add.isConnected)return;for(const name of Object.keys(r.nodes||{})){if([...add.options].some(o=>o.value===name))continue;const o=make('option',name);o.value=name;add.append(o)}drawList()}).catch(()=>{});
  }
  function runResult(key){
    return runInfo?.revision===revision&&!dirty?runInfo.node_results?.[key]:null
  }
  async function downloadArtifact(key,control){
    const query=new URLSearchParams({view:'download',workflow:workflowId,event_id:runInfo.event_id,node:key});
    control.disabled=true;
    try{
      const response=await fetch('/api/graph?'+query,{headers:{'X-Token':token}});
      if(!response.ok){const error=await response.json();throw Error(error.error||'Download failed')}
      const url=URL.createObjectURL(await response.blob()),a=make('a');
      a.href=url;a.download=(runResult(key)?.download?.run_id||'tensornets')+(runResult(key)?.download?.kind==='adapter'?'-lora.zip':'-model.zip');a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
    }catch(e){msg(e.message)}
    finally{control.disabled=false}
  }
  function playground(box,n){
    const key=[...trail.map(x=>x.id),n.id].join('/'),result=runResult(key);
    if(!result?.input_artifact||result.status!=='completed')return;
    const prompt=input('Try another prompt',n.params.prompt,()=>{},{area:true,rows:4});
    const output=make('pre',result.inference?.continuation||'(No generated tokens)','graph-playground-result');
    const generate=button('Generate from saved model',async()=>{
      generate.disabled=true;output.textContent='Generating…';
      try{
        const r=await api('/api/graph',{action:'playground',workflow:workflowId,event_id:runInfo.event_id,node:key,
          params:{...n.params,prompt:prompt.querySelector('textarea').value}});
        output.textContent=r.continuation||'(No generated tokens)';
      }catch(e){output.textContent=e.message}
      finally{generate.disabled=false}
    },'primary');
    box.append(make('p','Saved artifact: '+result.input_artifact.model_ref,'small muted'),prompt,generate,output);
  }
  function progressBar(label,done,total){
    const row=make('div',null,'graph-node-progress-row');
    row.append(make('span',label));
    const bar=make('progress');bar.setAttribute('aria-label',label);
    if(Number.isFinite(done)&&done>=0&&Number.isFinite(total)&&total>0){
      bar.max=total;bar.value=Math.min(done,total);
    }
    row.append(bar);return row
  }
  function trainingProgress(stage,fallback,worker){
    const job=stage?.job||{},p=job.progress||fallback||{},phase=job.phase||stage?.latest_phase||'';
    const name=[stage?.label,job.node||worker].filter(Boolean).join(' · ');
    const prefix=name?name+' · ':'';
    const transfer=stage?.transfer;
    if(job.status==='running'&&transfer&&/upload|wire_receive|transfer/i.test(phase)&&Number.isFinite(transfer.bytes_total)&&transfer.bytes_total>0&&Number.isFinite(transfer.bytes_done)){
      return progressBar(prefix+'Transfer '+(transfer.bytes_done/1e6).toFixed(1)+' / '+(transfer.bytes_total/1e6).toFixed(1)+' MB',transfer.bytes_done,transfer.bytes_total)
    }
    if(Number.isFinite(p.step)&&Number.isFinite(p.total)&&p.total>0){
      const parts=['Step '+p.step+'/'+p.total];
      if(Number.isFinite(p.loss))parts.push('loss '+p.loss.toFixed(3));
      if(Number.isFinite(p.eta_s)&&p.eta_s>=0&&p.step<p.total)parts.push('ETA '+jobDuration(p.eta_s));
      if(p.step>=p.total&&job.status!=='completed')parts.push('steps done · '+(phase?phase.replaceAll('_',' '):'awaiting checkpoint'));
      return progressBar(prefix+parts.join(' · '),p.step,p.total)
    }
    return progressBar(prefix+(job.status==='queued'?'Queued':phase?phase.replaceAll('_',' '):'Running · waiting for measurements'))
  }
  function paintExecution(){
    const path=trail.map(x=>x.id).join('/');
    for(const n of graph?.nodes||[]){
      const eln=el('graph-node-'+n.id);if(!eln)continue;
      const key=(path?path+'/':'')+n.id;
      const visible=runInfo&&runInfo.revision===revision&&!dirty;
      const entries=visible?Object.entries(runInfo.node_results||{}).filter(([id])=>id===key||id.startsWith(key+'/')):[];
      const result=runResult(key);
      const failures=entries.filter(([,v])=>['failed','stopped','interrupted'].includes(v.status));
      const errors=executionErrors.filter(x=>x.node===key||x.node?.startsWith(key+'/'));
      eln.classList.toggle('invalid',errors.length>0||failures.length>0);
      eln.querySelector('.graph-node-error')?.remove();
      if(errors.length||failures.length)eln.append(make('div',errors[0]?.message||failures[0][1].message||'Execution stopped','graph-node-error'));
      const running=runInfo?.status==='pending'&&entries.some(([,v])=>v.status==='running');
      const done=entries.length>0&&entries.every(([,v])=>v.status==='completed');
      eln.classList.toggle('executing',!!running);eln.classList.toggle('done',!!done);
      eln.querySelector('.graph-node-progress')?.remove();
      if(running){
        const wrap=make('div',null,'graph-node-progress'),data=result?.acquisition||result?.preparation;
        if(data){
          if(result.acquisition){
            const bytes=data.stored_bytes??data.clean_bytes;
            const label=(data.phase||'Acquiring')+' · '+(Number.isFinite(bytes)?(bytes/1e6).toFixed(2)+' MB stored · ':'')+(data.files_done??0)+' / '+(data.files_total??'—')+' files';
            if(Number.isFinite(data.target_bytes)&&data.target_bytes>0)wrap.append(progressBar(label,bytes,data.target_bytes));
            else wrap.append(progressBar(label,data.files_done,data.files_total));
          }else{
            const label=(data.phase||data.status||'Preparing')+(Number.isFinite(data.shards_total)?' · '+(data.shards_done??0)+' / '+data.shards_total+' shards':'');
            wrap.append(progressBar(label,data.shards_done,data.shards_total));
          }
        }else if(['tns-train','tns-posttrain'].includes(result?.operation)){
          const report=metricCache.get(runInfo.event_id+'/'+key)?.data;
          if(report?.stages?.length){
            for(const stage of report.stages.filter(s=>s.job?.status!=='completed'))wrap.append(trainingProgress(stage,null,stage.job?.node));
            if(!wrap.childNodes.length)wrap.append(progressBar('Worker stages finished · awaiting verification'));
          }else wrap.append(trainingProgress(report?.available?report:null,runInfo.current_node===key?runInfo.progress:null,result.worker));
        }else if(n.kind==='subgraph'){
          const count=entries.filter(([,v])=>v.status==='completed').length;
          wrap.append(progressBar(count+' / '+entries.length+' operations completed',count,entries.length));
        }else wrap.append(progressBar(result?.operation==='tns-save-model'?'Evaluating / saving model…':'Running…'));
        eln.append(wrap);
      }else if(result?.status==='completed'){
        const progress=make('div',null,'graph-node-progress');
        if(result.worker)progress.append(make('div','Executed on '+result.worker,'small muted'));
        if(result.download){
          const download=button(result.download.kind==='adapter'?'Download adapter ZIP':'Download model ZIP',()=>downloadArtifact(key,download),'subtle graph-node-download');
          progress.append(make('span',result.download.filename),download);
        }else if(result.inference){
          progress.append(make('pre',result.inference.continuation||'(No generated tokens)','graph-playground-result'),make('span','Open node to try another prompt.'));
        }else if(result.acquisition){
          progress.append(make('span','Stored dataset · '+result.dataset_ref));
          progress.append(make('span',(result.acquisition.files_done||0)+' files · '+((result.acquisition.stored_bytes||0)/1e6).toFixed(2)+' MB'));
        }else if(result.preparation){
          progress.append(make('span','Prepared dataset · '+result.dataset_ref));
          if(result.preparation_id)progress.append(make('span',result.preparation_id.slice(0,12)));
        }else if(coreCatalog[n.operation]?.custom_package&&result.outputs){
          progress.append(make('pre',JSON.stringify(result.outputs,null,2).slice(0,2000),'graph-playground-result'));
        }else if(result.outputs?.adapter){
          progress.append(make('span',result.outputs.adapter.filename+' · '+result.outputs.adapter.run_id));
        }else if(result.outputs?.prepared){
          progress.append(make('span','Verified preparation · '+result.outputs.prepared.recipe_id.slice(0,12)));
        }else if(result.outputs?.artifact||result.outputs?.checkpoint){
          const artifact=result.outputs.artifact||result.outputs.checkpoint;
          progress.append(make('span',artifact.filename+' · '+artifact.model_ref));
        }
        if(progress.childNodes.length)eln.append(progress);
      }
      eln.querySelector('.graph-node-metrics')?.remove();
      if(['tns-train','tns-posttrain'].includes(result?.operation)){
        const report=metricCache.get(runInfo.event_id+'/'+key)?.data;
        if(report?.available){const wrap=make('div',null,'graph-node-metrics');wrap.append(metricsView(report));eln.append(wrap)}
      }
    }
  }
  async function refreshRun(){
    const expected=workflowId,event=watchedEvent;const query=new URLSearchParams({view:'run'});if(expected)query.set('workflow',expected);if(event)query.set('event_id',event);const r=await api('/api/graph?'+query);if(expected!==workflowId||event!==watchedEvent)return;
    activeGraph=r.active;updateLiveBadge();
    const old=runInfo;runInfo=r.run;
    if(JSON.stringify(old)!==JSON.stringify(runInfo)&&!gesture){
      paintExecution();drawEdges();queueMap();
      for(const n of graph?.nodes||[]){
        if(n.operation!=='tns-inference'||(!isExpanded(n)&&!(compactInspector&&selected?.id===n.id)))continue;
        const key=[...trail.map(x=>x.id),n.id].join('/');
        if(JSON.stringify(old?.node_results?.[key])!==JSON.stringify(runInfo?.node_results?.[key]))refreshInline(n)
      }
    }
    if(runInfo&&runInfo.revision===revision&&!dirty&&!executionErrors.length&&!remoteRevision)msg('Run '+(runInfo.run_id||'workflow')+' · '+runInfo.status+(runInfo.stage?' · '+runInfo.stage:'')+(runInfo.message?' · '+runInfo.message:''));
    el('graph-run').disabled=busy||!!activeGraph||runInfo?.status==='pending';refreshMetrics();refreshJobs();refreshMonitor();
  }
  async function executeGraph(run){
    if(busy||!rootGraph||gesture)return;
    if(!run)openPreflight();
    if(invalidFields.size){openPreflight();renderPreflight({ready:false,errors:[{message:'Fix invalid node fields before validating.'}]});msg('Fix invalid node fields before validating.');return}
    if(run&&dirty){await save();if(dirty)return}
    if(run)watchedEvent=null;
    if(!run){el('graph-diag-count').textContent='Checking…';el('graph-diagnostic-list').textContent='Validating workflow without starting training.'}
    busy=true;lockEditor(true);executionErrors=[];
    try{
      const p=await api('/api/graph',{action:'preflight',revision,...(!run&&dirty?{graph:rootGraph}:{})});
      executionErrors=p.errors||[];
      if(!p.ready){openPreflight();renderPreflight(p);msg('Cannot run: '+executionErrors.map(e=>e.message).join(' · '));paintExecution();drawEdges();return}
      if(!run){renderPreflight(p);msg('Ready: '+(p.order?.length||0)+' operations · '+p.worker);paintExecution();drawEdges();return}
      closePreflight();
      const result=await api('/api/graph',{action:'run',revision});runInfo=result.run;activeGraph={workflow_id:workflowId,event_id:result.event_id,worker:runInfo.worker};updateLiveBadge();
      msg('Run '+(runInfo.run_id||'workflow')+(runInfo.worker?' · '+runInfo.worker:' · started'));paintExecution()
    }catch(e){openPreflight();renderPreflight({ready:false,errors:[{message:e.message}]});msg(e.message)}
    finally{busy=false;lockEditor(false);el('graph-run').disabled=!!activeGraph||runInfo?.status==='pending'}
  }
  function inspector(){
    const box=el('graph-inspector-content'),panel=el('graph-inspector'),title=el('graph-inspector-title');box.replaceChildren();
    const n=selected?.kind==='node'?nodeBy(selected.id):null;
    const compact=!!n&&!isExpanded(n)&&compactInspector&&multi.size<2;
    panel.hidden=!(multi.size>1||selected?.kind==='edge'||compact);
    title.textContent=compact?'Node editor':'Selection actions';
    panel.setAttribute('aria-label',title.textContent);
    if(multi.size>1){box.append(make('p',multi.size+' nodes selected. All crossing connections will be retained.','small muted'));groupControls(box);return}
    if(selected?.kind==='edge'){
      setJobsOpen(false);setMonitorOpen(false);const e=graph.edges.find(x=>x.id===selected.id);if(!e){selected=null;return inspector()}
      box.append(make('p',nodeBy(e.from.node).label+' · '+e.from.port+' → '+nodeBy(e.to.node).label+' · '+e.to.port),button('Remove connection',()=>{graph.edges=graph.edges.filter(x=>x.id!==e.id);selected=null;mark();render();inspector()},'subtle danger-action'));return
    }
    if(compact){setJobsOpen(false);setMonitorOpen(false);nodeFields(box,n)}
  }
  function nodeFields(box,n){
    if(n.kind.startsWith('boundary_')){box.append(make('p','Subgraph interface. Its typed ports correspond to the parent node. Connect the ports to inner operations.','small muted'));return}
    if(n.kind==='subgraph')box.append(button('Open subgraph',()=>openSubgraph(n),'primary'));
    box.append(make('p',n.kind==='subgraph'?'Nested workflow':n.kind==='core'?coreCatalog[n.operation]?.label:catalog[n.definition_id]?.label||'Python operation','small muted'));
    function editJson(title,key,{ports=false}={}){
      const token=trail.map(x=>x.id).join('/')+'/'+n.id+':'+key,raw=invalidFields.get(token)??JSON.stringify(n[key],null,2);
      const field=input(title,raw,()=>{},{area:true,cls:ports?'graph-port-edit':''});
      const textarea=field.querySelector('textarea');
      function update(){
        const v=textarea.value;
        try{
          const obj=JSON.parse(v,(_k,x)=>{if(typeof x==='number'&&!Number.isFinite(x))throw Error('Use finite numbers');return x});
          if(!obj||Array.isArray(obj)||typeof obj!=='object')throw Error('Use a JSON object');
          if(ports&&Object.entries(obj).some(([a,b])=>!/^[A-Za-z][A-Za-z0-9_.-]{0,63}$/.test(a)||typeof b!=='string'||!/^[A-Za-z][A-Za-z0-9_.-]{0,63}$/.test(b)))throw Error('Use name: type strings');
          invalidFields.delete(token);n[key]=obj;textarea.setAttribute('aria-invalid','false');mark();if(ports){const list=el('graph-node-'+n.id)?.querySelector('.graph-port-list');if(list)portsNode(n,list);drawEdges();queueMap()}
        }catch(e){invalidFields.set(token,v);textarea.setAttribute('aria-invalid','true');mark();msg('Invalid '+title+': '+e.message)}
      }
      textarea.setAttribute('aria-invalid',String(invalidFields.has(token)));
      textarea.addEventListener('input',update);return field
    }
    const label=input('Label',invalidFields.get(trail.map(x=>x.id).join('/')+'/'+n.id+':label')??n.label,()=>{});
    label.querySelector('input').addEventListener('input',e=>{
      const v=e.target.value,token=trail.map(x=>x.id).join('/')+'/'+n.id+':label';
      if(!v.trim()||v.length>120){invalidFields.set(token,v);e.target.setAttribute('aria-invalid','true');mark();return}
      invalidFields.delete(token);e.target.setAttribute('aria-invalid','false');n.label=v;const head=el('graph-node-'+n.id)?.querySelector('.graph-node-head');if(head)titleNode(n,head);mark();drawEdges();queueMap()
    });
    box.append(label);if(n.kind==='core'){coreFields(box,n);if(n.operation==='tns-inference')playground(box,n)}else box.append(editJson('Parameters (JSON)','params'));
    if(n.kind==='python'){
      box.append(make('p','Custom ports are objects mapping name to type, e.g. {"model":"model"}. Python remains inert until a future executor.','small muted'));
      box.append(editJson('Inputs','inputs',{ports:true}),editJson('Outputs','outputs',{ports:true}));
      const code=input('Python source',n.code||'',v=>{n.code=v;mark()},{area:true,cls:'graph-code'});
      code.querySelector('textarea').addEventListener('input',e=>{n.code=e.target.value;mark()});box.append(code)
    }
    const connections=graph.edges.filter(e=>e.from.node===n.id||e.to.node===n.id);
    if(connections.length){
      box.append(make('h3','Connections','graph-inspector-connections'));
      for(const e of connections){
        const row=make('div',null,'graph-connection-row');
        row.append(make('span',nodeBy(e.from.node).label+' · '+e.from.port+' → '+nodeBy(e.to.node).label+' · '+e.to.port,'small'),button('Remove',()=>{graph.edges=graph.edges.filter(x=>x.id!==e.id);mark();render();inspector()},'subtle danger-action'));
        box.append(row)
      }
    }
    const remove=button('Remove node',()=>{if(n.kind!=='subgraph'||confirm('Delete this subgraph and all its inner nodes from the draft?'))removeNode(n)},'subtle danger-action');
    box.append(make('p','ID: '+n.id,'small muted'),remove);groupControls(box,n.label,n)

  }
  async function save(){
    if(!dirty||busy||gesture||invalidFields.size)return;
    if(remoteRevision){msg('Saved revision changed. Export the draft or reload; no overwrite.');return}
    busy=true;lockEditor(true);
    try{
      const r=await api('/api/graph?view=full',{action:'apply',revision,operations:[{op:'replace',graph:rootGraph}]});
      accept(r)
    }catch(e){msg(e.message)}
    finally{busy=false;lockEditor(false)}
  }
  document.addEventListener('pointerdown',e=>{if(workflowMenuTarget&&!e.target.closest('#graph-workflow-menu,.graph-workflow-more'))closeWorkflowActions();if(contextNode&&!e.target.closest('#graph-context-menu'))closeContext();if(wireMenu&&!e.target.closest('#graph-wire-menu'))closeWireMenu()},true);
  el('graph-workflow-drawer').querySelector('.graph-library-body').addEventListener('scroll',()=>closeWorkflowActions(),{passive:true});
  window.addEventListener('keydown',e=>{
    if(!workflowMenuTarget)return;
    if(e.key==='Escape'){e.preventDefault();e.stopPropagation();closeWorkflowActions(true);return}
    if(!['ArrowDown','ArrowUp','Home','End','Tab'].includes(e.key))return;
    e.preventDefault();e.stopPropagation();
    const items=[...el('graph-workflow-menu').querySelectorAll('button:not(:disabled)')],i=items.indexOf(document.activeElement);
    const next=e.key==='Home'?0:e.key==='End'?items.length-1:e.key==='ArrowUp'||(e.key==='Tab'&&e.shiftKey)?(i-1+items.length)%items.length:(i+1)%items.length;
    items[next]?.focus()
  },true);
  document.addEventListener('keydown',e=>{
    if(!contextNode||el('graph-context-menu').hidden)return;
    const menu=el('graph-context-menu'),items=[...menu.querySelectorAll('button:not(:disabled)')];
    if(e.key==='Escape'){e.preventDefault();e.stopPropagation();closeContext(true);return}
    if(!['ArrowDown','ArrowUp','Home','End','Tab'].includes(e.key))return;
    e.preventDefault();e.stopPropagation();
    const i=items.indexOf(document.activeElement);
    const next=e.key==='Home'?0:e.key==='End'?items.length-1:e.key==='ArrowUp'||(e.key==='Tab'&&e.shiftKey)?(i-1+items.length)%items.length:(i+1)%items.length;
    items[next]?.focus()
  },true);
  function resize(){
    closeContext();closeWireMenu();
    if(!openNow()||!graph)return;
    const w=el('graph-scroll').clientWidth,h=el('graph-scroll').clientHeight;
    if(!w||!h)return;
    if(viewportSize&&!gesture){panX+=(w-viewportSize.w)/2;panY+=(h-viewportSize.h)/2}
    viewportSize={w,h};canvasSize();drawEdges()
  }
  el('graph-run').onclick=()=>executeGraph(true);el('graph-preflight').onclick=()=>executeGraph(false);el('graph-preflight-close').onclick=closePreflight;
  el('graph-monitor-toggle').onclick=()=>setMonitorOpen(el('graph-monitor').hidden);
  el('graph-monitor-close').onclick=()=>{setMonitorOpen(false);el('graph-monitor-toggle').focus()};
  el('graph-monitor-node').onchange=e=>{monitorNode=e.target.value;monitorPinned=true;renderMonitor();refreshMonitor()};
  el('graph-stop').onclick=stopGraph;
  el('graph-jobs-toggle').onclick=()=>setJobsOpen(el('graph-jobs').hidden);
  el('graph-jobs-close').onclick=()=>{setJobsOpen(false);el('graph-jobs-toggle').focus()};
  el('graph-jobs-latest').onclick=()=>{jobsCursor=null;jobsSignature=null;jobsEpoch++;jobsFetching=false;refreshJobs()};
  el('graph-jobs-older').onclick=()=>{if(jobsNext!=null){jobsCursor=jobsNext;jobsSignature=null;jobsEpoch++;jobsFetching=false;refreshJobs()}};
  el('graph-history-close').onclick=()=>{closeHistory();refreshRun().catch(()=>{})};
  el('graph-history-more').onclick=()=>readHistory(true);
  el('graph-history-latest').onclick=()=>{watchedEvent=null;historySelected=null;readHistory(false);refreshRun().catch(()=>{})};
  el('graph-zoom-in').onclick=()=>changeZoom(zoom*1.25);
  el('graph-zoom-out').onclick=()=>changeZoom(zoom/1.25);
  el('graph-zoom-fit').onclick=fit;
  const viewport=el('graph-scroll');
  viewport.addEventListener('wheel',e=>{
    const editor=e.target.closest('.graph-inline-editor');if(editor&&!e.ctrlKey&&!e.metaKey&&editor.scrollHeight>editor.clientHeight)return;
    e.preventDefault();const rect=viewport.getBoundingClientRect();
    changeZoom(zoom*(e.deltaY<0?1.12:1/1.12),e.clientX-rect.left,e.clientY-rect.top)
  },{passive:false});
  viewport.addEventListener('pointerdown',e=>{
    if(!graph||busy||gesture||!(e.button===1||(e.button===0&&!e.target.closest('.graph-node,.graph-edge-hit'))))return;
    e.preventDefault();closeWireMenu();
    const sx=e.clientX,sy=e.clientY,px=panX,py=panY,button=e.button;
    let moved=false;
    viewport.classList.add('panning');
    pointerGesture(viewport,e,'pan',ev=>{
      const dx=ev.clientX-sx,dy=ev.clientY-sy;
      if(Math.abs(dx)+Math.abs(dy)>2)moved=true;
      if(moved){panX=px+dx;panY=py+dy;canvasSize()}
    },ev=>{
      viewport.classList.remove('panning');
      if(!moved&&button===0&&ev.type==='pointerup'){clearSelection();render();inspector()}
    });
  });
  el('graph-new-workflow').onclick=()=>switchWorkflow('new');
  el('graph-add-workflow').onclick=()=>showNewWorkflow(el('graph-new-form').hidden);
  el('graph-new-name').onkeydown=e=>{if(e.key==='Enter'){e.preventDefault();switchWorkflow('new')}};
  el('graph-locate').onclick=fit;
  el('graph-minimap').onclick=e=>{const svg=el('graph-minimap'),ctm=svg.getScreenCTM();if(!ctm)return;const p=new DOMPoint(e.clientX,e.clientY).matrixTransform(ctm.inverse());panX=viewport.clientWidth/2-p.x*zoom;panY=viewport.clientHeight/2-p.y*zoom;canvasSize()};
  el('graph-library-toggle').onclick=()=>setPalette(!paletteOpen(),true);
  el('graph-palette-close').onclick=()=>setPalette(false,true);
  el('graph-workflows-toggle').onclick=()=>setWorkflows(!workflowsOpen(),true);
  el('graph-workflows-close').onclick=()=>setWorkflows(false,true);
  window.addEventListener('keydown',e=>{if(e.key==='Escape'&&(paletteOpen()||workflowsOpen())&&e.target.closest('.graph-canvas,#graph-palette,#graph-library-toggle,#graph-workflow-drawer,#graph-workflows-toggle')&&!wireMenu&&!wireDrag&&!contextNode){e.preventDefault();e.stopPropagation();if(paletteOpen())setPalette(false,true);else setWorkflows(false,true)}},true);
  el('graph-search').oninput=palette;
  el('graph-wire-search').oninput=renderWireOptions;
  el('graph-wire-close').onclick=closeWireMenu;
  el('graph-wire-menu').onkeydown=e=>{
    if(!wireMenu)return;
    const items=[...el('graph-wire-options').querySelectorAll('button')],search=el('graph-wire-search'),i=items.indexOf(document.activeElement);
    if(e.key==='Escape'){e.preventDefault();e.stopPropagation();closeWireMenu();el('graph-scroll').focus({preventScroll:true});return}
    if(e.key==='Enter'&&document.activeElement===search){e.preventDefault();items[0]?.click();return}
    if(e.key==='ArrowDown'||e.key==='ArrowUp'){
      e.preventDefault();const next=e.key==='ArrowDown'?i+1:i<0?items.length-1:i-1;
      if(next<0||next>=items.length)search.focus();else items[next].focus()
    }
  };
  el('graph-create-def').onclick=()=>{el('graph-definition-form').hidden=!el('graph-definition-form').hidden};
  el('graph-definition-generate').onclick=generate;
  el('graph-inspector-close').onclick=()=>{clearSelection();render();inspector()};
  window.addEventListener('keydown',e=>{if(openNow()&&(e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='s'){e.preventDefault();save()}if(openNow()&&e.key==='Escape'){wireDrag?.cancel?.();closeLeftDrawers();closePreflight();closeHistory();setJobsOpen(false);setMonitorOpen(false);clearSelection();render();inspector()}if(openNow()&&e.key.toLowerCase()==='f'&&!e.ctrlKey&&!e.metaKey&&!e.altKey&&!e.target.closest('input,textarea,select,[contenteditable]')){e.preventDefault();fit()}});
  el('graph-import').onclick=()=>el('graph-import-file').click();
  el('graph-import-file').onchange=async e=>{
    const f=e.target.files?.[0];e.target.value='';if(!f||!graph||busy)return;
    if(dirty&&!confirm('Discard unsaved changes in this workflow before opening the imported copy?'))return;
    busy=true;lockEditor(true);
    try{
      if(f.size>2*1024**2)throw Error('Document too large');
      const d=JSON.parse(await f.text());
      const r=await api('/api/graph?view=full',{action:'save_as',name:d.name,graph:d});
      accept(r)
    }catch(err){msg(err.message);el('graph-workflow-status').textContent=err.message}
    finally{busy=false;lockEditor(false)}
  };
  window.addEventListener('resize',resize);
  window.addEventListener('blur',()=>wireDrag?.cancel?.());
  if(typeof ResizeObserver==='function'){const observer=new ResizeObserver(resize);observer.observe(viewport)};
  window.addEventListener('beforeunload',e=>{if(dirty){e.preventDefault();e.returnValue=''}});
  if(openNow())open().catch(e=>msg(e.message));
  async function addDataset(recipe){
    if(!recipe?.ref||recipe.ref==='current')throw Error('Select an exact library dataset.');
    page('graph');await open();
    if(!graph||busy||gesture)throw Error('Graph is busy; try again.');
    if(graph.nodes.length>=200)throw Error('Graph node limit reached.');
    if(recipe.objective==='pretraining'&&recipe.preparation_id){
      const r=await api('/api/data/preprocessing?view=library');
      const chosen=(r.preparations||[]).find(x=>x.id===recipe.preparation_id);
      if(!chosen)throw Error('The saved preparation is no longer available. Refresh and prepare again.');
      const n=add('tns-prepared-dataset',true,{preparation_id:chosen.id,preparation_sha256:chosen.result_sha256});
      if(!n)throw Error('Could not insert prepared dataset.');
      msg('Exact prepared dataset and tokenizer added · Ctrl+S to save.');
      return n.id;
    }
    const params={};for(const k of Object.keys(coreCatalog['tns-dataset'].params))if(k in recipe)params[k]=recipe[k];
    const n=add('tns-dataset',true,params);if(!n)throw Error('Could not insert dataset.');
    if(recipe.objective==='pretraining'){
      // An unmaterialized/legacy byte recipe needs an explicit preparation;
      // never invent a prepared reference or a second tokenizer config.
      if(graph.nodes.length>=200)throw Error('Graph node limit reached.');
      const prepare={};for(const k of Object.keys(coreCatalog['tns-prepare-data'].params))if(k in recipe)prepare[k]=recipe[k];
      const p=add('tns-prepare-data',true,prepare);
      if(p){graph.edges.push({id:id('edge'),from:{node:n.id,port:'dataset'},to:{node:p.id,port:'dataset'}});mark();render();inspector()}
      msg('Original dataset and explicit preparation added · Ctrl+S to save.');
    }else msg('Original dataset added to the draft · Ctrl+S to save.');
    return n.id;
  }
  return {open,refresh,closeContext:leaveGraph,resize,addDataset};
})();
