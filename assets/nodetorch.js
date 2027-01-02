/* NodeTorch visualizes actual runtime observations. Nothing on the canvas is
   an editable execution contract. Python files are edited in the source pane. */
(()=>{
  const E=id=>document.getElementById(id);
  const el=(tag,text,cls)=>{const x=document.createElement(tag);if(text!=null)x.textContent=text;if(cls)x.className=cls;return x};
  const svg=(tag,attrs={})=>{const x=document.createElementNS('http://www.w3.org/2000/svg',tag);for(const [k,v] of Object.entries(attrs))x.setAttribute(k,String(v));return x};
  const collapsedModules=new Set();
  let project=null,projectList=[],file='main.py',dirty=false,active=null,eventId='',lastTrace=null,zoom=1,lastKey='',busy=false,review=null;
  const source=()=>E('python-source').value;
  const setStatus=m=>{E('graph-status').textContent=m};
  function discard(){return !dirty||confirm('Discard unsaved Python source changes?')}
  async function get(url){return api(url)}
  async function post(body){return api('/api/workflows',body)}
  function showProject(p){
    project=p;dirty=false;
    const names=Object.keys(p.files);
    if(!names.includes(file))file=names.includes('main.py')?'main.py':names[0];
    E('python-file').replaceChildren(...names.map(n=>new Option(n,n)));
    E('python-file').value=file||'';E('python-source').value=p.files[file]||'';
    E('python-save').disabled=true;
    setStatus(p.name+' · revision '+p.revision.slice(0,12));
  }
  async function loadProject(){
    const data=await get('/api/workflows');
    projectList=data.projects||[];
    E('python-project').replaceChildren(...projectList.map(p=>new Option(p.name,p.id)));
    E('python-project').value=data.project.id;
    if(!dirty)showProject(data.project);
    await refresh();
  }
  const action=fn=>async()=>{if(busy)return;busy=true;try{await fn()}catch(err){setStatus(err.message)}finally{busy=false}};
  E('python-source').addEventListener('input',()=>{dirty=true;E('python-save').disabled=false;setStatus('Unsaved Python source')});
  E('python-source').addEventListener('keydown',e=>{
    if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='s'){e.preventDefault();E('python-save').click()}
    if(e.key==='Tab'){e.preventDefault();const x=e.target;let start=x.selectionStart,end=x.selectionEnd;x.setRangeText('    ',start,end,'end');x.dispatchEvent(new Event('input'))}
  });
  async function save(){
    const r=await post({action:'save',id:project.id,revision:project.revision,file,source:source()});showProject(r.project);
  }
  E('python-save').onclick=action(save);
  E('python-file').onchange=()=>{
    if(!discard()){E('python-file').value=file;return}
    file=E('python-file').value;showProject(project);
  };
  E('python-project').onchange=action(async()=>{
    if(!discard()){E('python-project').value=project.id;return}
    const r=await post({action:'open',id:E('python-project').value});
    showProject(r.project);eventId='';lastKey='';await refresh();
  });
  E('python-new').onclick=action(async()=>{
    if(!discard())return;const name=prompt('Python project name','New workflow');if(!name)return;
    const r=await post({action:'new',name});dirty=false;showProject(r.project);eventId='';await loadProject();
  });
  E('python-qwen').onclick=action(async()=>{
    if(!discard())return;const r=await post({action:'new',name:'Qwen3 pretraining example',example:'qwen3'});dirty=false;showProject(r.project);eventId='';await loadProject();
  });
  E('python-import-source').onclick=()=>E('python-import-file').click();
  E('python-import-file').onchange=action(async()=>{
    const f=E('python-import-file').files[0];E('python-import-file').value='';
    if(!f||!discard())return;
    if(f.size>512*1024)throw Error('Python source exceeds size limit');
    E('python-source').value=await f.text();dirty=true;E('python-save').disabled=false;
    setStatus('Imported into current editor; review and save before execution.');
  });
  E('python-clone').onclick=action(async()=>{
    if(dirty)throw Error('Save source before duplicating');const name=prompt('Copy as',project.name+' copy');if(!name)return;
    const r=await post({action:'clone',id:project.id,revision:project.revision,name});showProject(r.project);eventId='';await loadProject();
  });
  E('python-delete').onclick=action(async()=>{
    if(!discard()||!confirm('Remove this Python project from the workspace? Its source and run outputs remain on disk.'))return;
    await post({action:'delete',id:project.id,revision:project.revision,confirmed:true});dirty=false;eventId='';await loadProject();
  });
  E('python-add-file').onclick=action(async()=>{
    if(!discard())return;const name=prompt('Relative Python file name','module.py');if(!name)return;
    if(Object.hasOwn(project.files,name))throw Error('This file already exists');
    const r=await post({action:'save',id:project.id,revision:project.revision,file:name,source:''});file=name;showProject(r.project);
  });
  E('python-export').onclick=action(async()=>{
    if(dirty)throw Error('Save source before exporting');
    const r=await fetch('/api/workflows?view=export&id='+encodeURIComponent(project.id),{headers:{'X-Token':token}});
    if(!r.ok)throw Error('Source export failed');
    const u=URL.createObjectURL(await r.blob()),a=el('a');a.href=u;a.download=project.id+'.zip';a.click();setTimeout(()=>URL.revokeObjectURL(u),1000);
  });
  E('python-editor-toggle').onclick=()=>{E('python-editor').hidden=!E('python-editor').hidden};
  E('python-preflight').onclick=action(async()=>{
    if(dirty)await save();
    const r=await post({action:'preflight',id:project.id,revision:project.revision});
    setStatus(r.ready?'Syntax valid. Runtime dependencies and device fit are checked only during execution.':r.errors.map(e=>e.file+': '+e.message).join(' · '));
  });
  E('python-jobs').onclick=action(async()=>{
    const r=await api('/api/jobs?limit=20');const target=E('python-job-list');target.replaceChildren();
    for(const [title,rows] of [['Active',r.active||[]],['Finished',r.finished||[]]]){
      target.append(el('h4',title));
      for(const row of rows)target.append(el('p',[row.kind,row.node,row.status,row.event_id?.slice(-8),row.message].filter(Boolean).join(' · '),'small'));
      if(!rows.length)target.append(el('p','No jobs.','small muted'));
    }
    E('python-jobs-dialog').showModal()
  });
  E('python-jobs-close').onclick=()=>E('python-jobs-dialog').close();
  E('python-run').onclick=action(async()=>{
    if(dirty)await save();
    const r=await post({action:'run',id:project.id,revision:project.revision});
    if(!r.ready)throw Error(r.errors.map(e=>e.file+': '+e.message).join(' · '));
    eventId=r.event_id;await refresh();await reviewExecution(eventId);
  });
  E('python-stop').onclick=action(async()=>{
    if(!active||!confirm('Stop this exact Python execution? Already written files will remain.'))return;
    await post({action:'stop',event_id:active.event_id});await refresh();
  });
  E('python-review').onclick=action(async()=>{if(active)await reviewExecution(active.event_id)});
  async function reviewExecution(id){
    review=await get('/api/operator/workflow-approval?event_id='+encodeURIComponent(id));
    E('python-review-revision').textContent=review.name+' · '+review.revision;
    E('python-review-source').textContent=Object.entries(review.files).map(([n,s])=>'--- '+n+' ---\n'+s).join('\n\n');
    if(!E('python-review-dialog').open)E('python-review-dialog').showModal();
  }
  async function approve(yes){
    if(!review)return;
    const r=review;await api('/api/operator/workflow-approval',{event_id:r.event_id,revision:r.revision,approve:yes});
    E('python-review-dialog').close();review=null;eventId=r.event_id;await refresh();
  }
  E('python-review-confirm').onclick=action(()=>approve(true));
  E('python-review-decline').onclick=action(()=>approve(false));
  E('python-review-close').onclick=()=>{E('python-review-dialog').close();review=null};
  E('python-execution').onchange=()=>{eventId=E('python-execution').value;lastKey='';refresh().catch(e=>setStatus(e.message))};
  E('python-mode').onchange=()=>{lastKey='';draw(lastTrace)};
  function describe(row){
    const box=E('python-detail');box.hidden=false;box.replaceChildren(el('strong',row.name||row.op||row.class));
    const details={...row};delete details.id;delete details.parent;
    box.append(el('pre',JSON.stringify(details,null,2)));
    const close=el('button','×','subtle');close.onclick=()=>box.hidden=true;box.append(close)
  }
  function draw(t){
    lastTrace=t;
    const view=E('python-mode').value,graph=E('python-svg');
    let rows=t?(view==='modules'?t.modules||[]:t.operations||[]):[];
    if(view==='modules'){
      const all=new Map(rows.map(r=>[r.id,r]));
      rows=rows.filter(r=>{let p=r.parent,seen=new Set();while(p&&all.has(p)&&!seen.has(p)){if(collapsedModules.has(p))return false;seen.add(p);p=all.get(p).parent}return true});
    }
    const edges=t?(view==='modules'?rows.filter(r=>r.parent).map(r=>[r.parent,r.id]):t.edges||[]):[];
    const fingerprint=JSON.stringify([view,rows,edges,zoom]);
    if(fingerprint===lastKey)return;lastKey=fingerprint;
    graph.replaceChildren();E('python-empty').hidden=rows.length>0;
    if(!rows.length){graph.setAttribute('width','1');graph.setAttribute('height','1');graph.style.width='1px';graph.style.height='1px';return}
    const byId=new Map(rows.map(r=>[r.id,r])),incoming=new Map(rows.map(r=>[r.id,[]]));
    for(const e of edges){if(byId.has(e[0])&&byId.has(e[1])&&e[0]!==e[1])incoming.get(e[1]).push(e[0])}
    const levels=new Map(),visiting=new Set();
    function level(id){if(levels.has(id))return levels.get(id);if(visiting.has(id))return 0;visiting.add(id);const l=Math.min(100,Math.max(-1,...incoming.get(id).map(level))+1);visiting.delete(id);levels.set(id,l);return l}
    const cols=new Map(),positions=new Map();
    for(const r of rows){const depth=level(r.id),index=cols.get(depth)||0;cols.set(depth,index+1);positions.set(r.id,{x:30+depth*220,y:30+index*100})}
    const width=260+Math.max(...[...positions.values()].map(p=>p.x)),height=140+Math.max(...[...positions.values()].map(p=>p.y));
    graph.setAttribute('viewBox','0 0 '+width+' '+height);graph.setAttribute('width',width*zoom);graph.setAttribute('height',height*zoom);graph.style.width=(width*zoom)+'px';graph.style.height=(height*zoom)+'px';
    for(const edge of edges){const a=positions.get(edge[0]),b=positions.get(edge[1]);if(!a||!b)continue;const d='M '+(a.x+180)+' '+(a.y+35)+' C '+(a.x+205)+' '+(a.y+35)+' '+(b.x-25)+' '+(b.y+35)+' '+b.x+' '+(b.y+35);graph.append(svg('path',{d,fill:'none',stroke:'#55967f','stroke-width':1.5}))}
    for(const r of rows){
      const p=positions.get(r.id),g=svg('g',{transform:'translate('+p.x+' '+p.y+')',tabindex:'0',role:'button','aria-label':r.name||r.op||r.class});
      g.append(svg('rect',{width:180,height:74,rx:9,class:'python-trace-node'}));
      const title=svg('text',{x:10,y:22,class:'python-trace-name'});title.textContent=(collapsedModules.has(r.id)&&view==='modules'?'▸ ':'')+String(r.name||r.op||r.class).slice(0,24);g.append(title);
      const desc=svg('text',{x:10,y:41,class:'python-trace-sub'});desc.textContent=view==='modules'?((r.class||'').slice(0,20)+' · '+r.parameters+' param'):((r.outputs?.[0]?.shape||[]).join(' × ')||'Observed operator');g.append(desc);
      const small=svg('text',{x:10,y:59,class:'python-trace-sub'});small.textContent=view==='modules'?r.calls+' calls':(r.host_ms??'')+' ms host';g.append(small);
      g.addEventListener('dblclick',e=>{if(view==='modules'){e.preventDefault();if(collapsedModules.has(r.id))collapsedModules.delete(r.id);else collapsedModules.add(r.id);lastKey='';draw(t)}});g.addEventListener('click',()=>describe(r));g.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();describe(r)}});graph.append(g);
    }
  }
  function metricView(t){
    E('python-metrics').replaceChildren();
    for(const [name,points] of Object.entries(t?.metrics||{})){
      if(!Array.isArray(points)||!points.length)continue;
      const item=el('div',null,'python-metric'),last=points.at(-1)?.[1];
      item.append(el('span',name+': '+(typeof last==='number'?Number(last.toPrecision(5)):last)));
      if(points.length>1){
        const values=points.map(p=>Number(p[1])).filter(Number.isFinite),min=Math.min(...values),max=Math.max(...values);
        const spark=svg('svg',{viewBox:'0 0 120 30',width:120,height:30});
        const line=values.map((v,i)=>[i*120/Math.max(1,values.length-1),28-(v-min)*26/Math.max(1e-12,max-min)].join(',')).join(' ');
        spark.append(svg('polyline',{points:line,fill:'none',stroke:'#137f5d','stroke-width':1.5}));item.append(spark)
      }
      E('python-metrics').append(item)
    }
  }
  let polling=false;
  async function refresh(){
    if(polling)return;polling=true;
    try{
      const data=await get('/api/workflows?view=status');active=data.active||null;
      E('python-review').hidden=active?.phase!=='awaiting_approval';
      E('python-stop').hidden=!active;E('python-run').disabled=!!active;
      const rows=data.executions||[];
      if(!eventId)eventId=active?.event_id||rows.find(r=>r.workflow_id===project?.id)?.event_id||rows[0]?.event_id||'';
      const selector=E('python-execution'),old=selector.value;
      selector.replaceChildren(new Option('No execution',''),...rows.map(r=>new Option((r.workflow_id===project?.id?'This project':'Python')+' · '+(r.event_id||'').slice(-8)+' · '+r.status,r.event_id)));
      selector.value=eventId;
      if(!eventId){E('python-live').textContent='No execution';draw(null);metricView(null);return}
      const r=await get('/api/workflows?view=trace&event_id='+encodeURIComponent(eventId));
      const t=r.trace,status=active?.event_id===eventId?active.phase:r.receipt?.status;
      E('python-live').textContent=status+(t?' · '+t.total_observed_ops+' observed ops':'')+(t?.sample_capped?' · sampled':'');
      E('python-outputs').replaceChildren(...(r.outputs||[]).map(x=>{
        const b=el('button',x.name+' ('+x.bytes+' bytes)','subtle');
        b.onclick=async()=>{try{const reply=await fetch('/api/workflows?view=output&event_id='+encodeURIComponent(eventId)+'&name='+encodeURIComponent(x.name),{headers:{'X-Token':token}});if(!reply.ok)throw Error('Output download failed');const u=URL.createObjectURL(await reply.blob()),a=el('a');a.href=u;a.download=x.name.split('/').at(-1);a.click();setTimeout(()=>URL.revokeObjectURL(u),1000)}catch(e){setStatus(e.message)}};
        return b;
      }));
      draw(t);metricView(t);
    }finally{polling=false}
  }
  function setZoom(z){zoom=Math.max(.2,Math.min(3,z));draw(lastTrace)}
  E('python-zoom-in').onclick=()=>setZoom(zoom*1.25);E('python-zoom-out').onclick=()=>setZoom(zoom/1.25);
  E('python-fit').onclick=()=>{const v=E('python-svg').viewBox.baseVal,c=E('python-canvas');if(v.width&&v.height)setZoom(Math.min(c.clientWidth/v.width,c.clientHeight/v.height,1.3));c.scrollTo(0,0)};
  const canvas=E('python-canvas');let drag=null;
  canvas.addEventListener('pointerdown',e=>{if(e.target.closest('[role=button]'))return;drag={x:e.clientX,y:e.clientY,left:canvas.scrollLeft,top:canvas.scrollTop};canvas.setPointerCapture(e.pointerId)});
  canvas.addEventListener('pointermove',e=>{if(drag){canvas.scrollLeft=drag.left-(e.clientX-drag.x);canvas.scrollTop=drag.top-(e.clientY-drag.y)}});
  canvas.addEventListener('pointerup',()=>drag=null);canvas.addEventListener('pointercancel',()=>drag=null);
  canvas.addEventListener('wheel',e=>{if(e.ctrlKey){e.preventDefault();setZoom(zoom*(e.deltaY<0?1.1:.91))}},{passive:false});
  window.NodeTorch={open:loadProject,refresh,closeContext:()=>{},review:reviewExecution};
  if(!E("page-graph").hidden)loadProject().catch(e=>setStatus(e.message));
  setInterval(()=>{if(!E('page-graph').hidden)refresh().catch(e=>setStatus(e.message))},1500);
})();
