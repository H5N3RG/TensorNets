/* Python source is the workflow. All graph interactions are presentation-only. */
(()=>{
  const E=id=>document.getElementById(id);
  const el=(tag,text,cls)=>{const x=document.createElement(tag);if(text!=null)x.textContent=text;if(cls)x.className=cls;return x};
  const svg=(tag,attrs={})=>{const x=document.createElementNS('http://www.w3.org/2000/svg',tag);for(const [k,v] of Object.entries(attrs))x.setAttribute(k,String(v));return x};
  const workspace=E('python-workspace'),canvas=E('python-canvas'),surface=E('python-surface'),nodes=E('python-nodes'),graph=E('python-svg');
  let project=null,projectList=[],file='main.py',dirty=false,active=null,eventId='',lastTrace=null,lastKey='',busy=false,review=null,executions=[],drawer='',selected='',lastScope='',jobKey='',galleryKey='',galleryGeneration=0;
  const collapsed=new Set(),expanded=new Set(),positions=new Map(),nodeElements=new Map(),thumbnails=new Map();
  let visibleRows=[],visibleEdges=[],tx=0,ty=0,zoom=1,drag=null,autoFit=true,manualLayout=false,cameraTouched=false,sampleWindow=null,lastTopology='',followLive=true,indexSyncAt=0;
  const source=()=>E('python-source').value;
  const setStatus=m=>{E('graph-status').textContent=m};
  const mode=()=>E('python-mode').value;
  function discard(){return !dirty||confirm('Discard unsaved Python source changes?')}
  async function get(url){return api(url)}
  async function post(body){return api('/api/workflows',body)}
  const action=fn=>async(...args)=>{if(busy)return;busy=true;try{await fn(...args)}catch(err){setStatus(err.message)}finally{busy=false}};
  function selectEvent(id){if(id===eventId)return;eventId=id;lastKey='';lastScope='';autoFit=true;selected='';E('python-detail').hidden=true;E('python-context').hidden=true;}
  function showProject(p){
    const changed=project?.id!==p.id;project=p;dirty=false;
    if(changed){file='main.py';followLive=true;selectEvent('');}
    const names=Object.keys(p.files);if(!names.includes(file))file=names.includes('main.py')?'main.py':names[0];
    E('python-file').replaceChildren(...names.map(n=>new Option(n,n)));E('python-file').value=file||'';E('python-source').value=p.files[file]||'';
    E('python-project-name').textContent=p.name;E('python-source-state').textContent='Saved revision '+p.revision.slice(0,12);E('python-save').disabled=true;
    const entry=projectList.find(x=>x.id===p.id);if(entry)Object.assign(entry,{revision:p.revision,name:p.name});galleryKey='';
    setStatus(p.name+' · revision '+p.revision.slice(0,12));
  }
  async function loadProject(){
    const data=await get('/api/workflows');projectList=data.projects||[];
    if(!dirty)showProject(data.project);
    await refresh();if(drawer==='workflows')renderGallery();
  }
  function setDrawer(next){
    drawer=next;workspace.classList.toggle('editor-open',next==='editor');workspace.classList.toggle('workflows-open',next==='workflows');
    for(const [name,id,toggle] of [['editor','python-editor','python-editor-toggle'],['workflows','python-workflows','python-workflows-toggle']]){
      const open=next===name;E(id).inert=!open;E(id).setAttribute('aria-hidden',String(!open));E(toggle).setAttribute('aria-expanded',String(open));
    }
    E('python-workflow-menu').hidden=true;
    if(next==='workflows'){renderGallery();get('/api/workflows?view=list').then(r=>{projectList=r.projects||[];renderGallery()}).catch(e=>setStatus(e.message));}
  }
  E('python-editor-toggle').onclick=()=>setDrawer(drawer==='editor'?'':'editor');
  E('python-workflows-toggle').onclick=()=>setDrawer(drawer==='workflows'?'':'workflows');
  E('python-editor-close').onclick=E('python-workflows-close').onclick=()=>setDrawer('');
  E('python-empty-edit').onclick=()=>setDrawer('editor');
  E('python-source').addEventListener('input',()=>{dirty=true;E('python-save').disabled=false;E('python-source-state').textContent='Unsaved changes';setStatus('Unsaved Python source')});
  E('python-source').addEventListener('keydown',e=>{
    if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='s'){e.preventDefault();E('python-save').click()}
    if(e.key==='Tab'){e.preventDefault();const x=e.target;let start=x.selectionStart,end=x.selectionEnd;x.setRangeText('    ',start,end,'end');x.dispatchEvent(new Event('input'))}
  });
  async function save(){const r=await post({action:'save',id:project.id,revision:project.revision,file,source:source()});showProject(r.project);if(drawer==='workflows')renderGallery()}
  E('python-save').onclick=action(save);
  E('python-file').onchange=()=>{if(!discard()){E('python-file').value=file;return}file=E('python-file').value;showProject(project)};
  const openProject=action(async p=>{if(p.id===project?.id){setDrawer('');return}if(!discard())return;const r=await post({action:'open',id:p.id});showProject(r.project);setDrawer('');await refresh();});
  async function create(example){if(!discard())return;const name=example?'Qwen3 pretraining example':prompt('Python project name','New workflow');if(!name)return;const r=await post({action:'new',name,...(example?{example}:{})});showProject(r.project);await loadProject();setDrawer('editor')}
  E('python-new').onclick=action(()=>create());E('python-qwen').onclick=action(()=>create('qwen3'));
  E('python-import-source').onclick=()=>E('python-import-file').click();
  E('python-import-file').onchange=action(async()=>{const f=E('python-import-file').files[0];E('python-import-file').value='';if(!f||!discard())return;if(f.size>512*1024)throw Error('Python source exceeds size limit');E('python-source').value=await f.text();E('python-source').dispatchEvent(new Event('input'));setStatus('Imported into current editor; review and save before execution.')});
  E('python-add-file').onclick=action(async()=>{if(!discard())return;const name=prompt('Relative Python file name','module.py');if(!name)return;if(Object.hasOwn(project.files,name))throw Error('This file already exists');const r=await post({action:'save',id:project.id,revision:project.revision,file:name,source:''});file=name;showProject(r.project)});
  const cloneProject=action(async p=>{if(dirty&&!discard())return;const name=prompt('Copy as',p.name+' copy');if(!name)return;const r=await post({action:'clone',id:p.id,revision:p.revision,name});showProject(r.project);await loadProject();setDrawer('editor')});
  const deleteProject=action(async p=>{if(!discard()||!confirm('Remove '+p.name+' from the workspace? Its source and run outputs remain on disk.'))return;await post({action:'delete',id:p.id,revision:p.revision,confirmed:true});dirty=false;selectEvent('');await loadProject();setDrawer('workflows')});
  async function download(url,name){const r=await fetch(url,{headers:{'X-Token':token}});if(!r.ok)throw Error('Download failed');const u=URL.createObjectURL(await r.blob()),a=el('a');a.href=u;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(u),1000)}
  const exportProject=action(async p=>{if(p.id===project?.id&&dirty)throw Error('Save source before exporting');await download('/api/workflows?view=export&id='+encodeURIComponent(p.id),p.name+'.zip')});
  function popover(id,toggle,open){E(id).hidden=!open;if(toggle)E(toggle).setAttribute('aria-expanded',String(open))}
  function closePanels(except=''){for(const [id,toggle] of [['python-preflight-report','python-preflight'],['python-monitor','python-monitor-toggle'],['python-jobs-panel','python-jobs'],['python-detail',null]])if(id!==except)popover(id,toggle,false)}
  E('python-preflight').onclick=action(async()=>{closePanels('python-preflight-report');popover('python-preflight-report','python-preflight',true);if(dirty)await save();const r=await post({action:'preflight',id:project.id,revision:project.revision});E('python-preflight-message').textContent=r.ready?'Syntax valid. Runtime dependencies and device fit are checked only during execution.':r.errors.map(e=>e.file+': '+e.message).join(' · ');setStatus(r.ready?'Python syntax valid':'Python syntax errors')});
  E('python-preflight-close').onclick=()=>popover('python-preflight-report','python-preflight',false);
  E('python-monitor-toggle').onclick=()=>{const open=E('python-monitor').hidden;closePanels('python-monitor');popover('python-monitor','python-monitor-toggle',open);if(open)metricView(lastTrace)};
  E('python-monitor-close').onclick=()=>popover('python-monitor','python-monitor-toggle',false);
  E('python-jobs').onclick=action(async()=>{const open=E('python-jobs-panel').hidden;closePanels('python-jobs-panel');popover('python-jobs-panel','python-jobs',open);if(open){jobKey='';await loadJobs()}});
  E('python-jobs-close').onclick=()=>popover('python-jobs-panel','python-jobs',false);
  E('python-run').onclick=action(async()=>{if(!project)return;if(dirty)await save();const r=await post({action:'run',id:project.id,revision:project.revision});if(!r.ready)throw Error(r.errors.map(e=>e.file+': '+e.message).join(' · '));followLive=true;selectEvent(r.event_id);await refresh();await reviewExecution(r.event_id)});
  E('python-stop').onclick=action(async()=>{if(!active||!confirm('Stop this exact Python execution? Already written files will remain.'))return;await post({action:'stop',event_id:active.event_id});await refresh()});
  E('python-review').onclick=action(async()=>{if(active)await reviewExecution(active.event_id)});
  async function reviewExecution(id){review=await get('/api/operator/workflow-approval?event_id='+encodeURIComponent(id));E('python-review-revision').textContent=review.name+' · '+review.revision;E('python-review-source').textContent=Object.entries(review.files).map(([n,s])=>'--- '+n+' ---\n'+s).join('\n\n');if(!E('python-review-dialog').open)E('python-review-dialog').showModal()}
  async function approve(yes){if(!review)return;const r=review;await api('/api/operator/workflow-approval',{event_id:r.event_id,revision:r.revision,approve:yes});E('python-review-dialog').close();review=null;selectEvent(r.event_id);await refresh()}
  E('python-review-confirm').onclick=action(()=>approve(true));E('python-review-decline').onclick=action(()=>approve(false));E('python-review-close').onclick=()=>{E('python-review-dialog').close();review=null};
  E('python-execution').onchange=()=>{const value=E('python-execution').value;followLive=value==='__live__'||value===active?.event_id;if(value!=='__live__')selectEvent(value);refresh().catch(e=>setStatus(e.message))};
  E('python-mode').onchange=()=>{lastScope='';autoFit=true;draw(lastTrace)};
  // The graph layout is inferred exclusively from observed containment or real
  // tensor-object dependency edges. It never writes to the workflow source.
  function layout(rows,edges){
    const incoming=new Map(rows.map(r=>[r.id,[]]));for(const [a,b] of edges)if(incoming.has(a)&&incoming.has(b)&&a!==b)incoming.get(b).push(a);
    const levels=new Map(),visiting=new Set(),cols=new Map(),out=new Map();
    function level(id){if(levels.has(id))return levels.get(id);if(visiting.has(id))return 0;visiting.add(id);const l=Math.min(100,Math.max(-1,...incoming.get(id).map(level))+1);visiting.delete(id);levels.set(id,l);return l}
    for(const r of rows){const depth=level(r.id),index=cols.get(depth)||0;cols.set(depth,index+1);out.set(r.id,{x:depth*290,y:index*166});}return out;
  }
  function content(t,view,applyCollapse=true){
    let rows=t?(view==='modules'?t.modules||[]:t.operations||[]):[];const all=new Map(rows.map(r=>[r.id,r]));
    if(view==='modules'&&applyCollapse)rows=rows.filter(r=>{let p=r.parent,seen=new Set();while(p&&all.has(p)&&!seen.has(p)){if(collapsed.has(p))return false;seen.add(p);p=all.get(p).parent}return true});
    const ids=new Set(rows.map(r=>r.id));const edges=(t?(view==='modules'?rows.filter(r=>r.parent).map(r=>[r.parent,r.id]):t.edges||[]):[]).filter(([a,b])=>ids.has(a)&&ids.has(b)&&a!==b);
    return {rows,edges,all};
  }
  const shapeText=xs=>Array.isArray(xs)&&xs.length?xs.map(x=> (Array.isArray(x.shape)?(x.shape.length?x.shape.join(' × '):'scalar'):'tensor')+' · '+String(x.dtype||'').replace('torch.','')+(x.device?' · '+x.device:'')).join('\n'):'Not observed';
  function observation(row){const list=el('dl',null,'graph-observation-details');const pair=(n,v)=>{list.append(el('dt',n),el('dd',v==null?'Not observed':String(v)))};
    pair('Observed '+(mode()==='modules'?'module':'operator'),row.class||row.op||row.name);if(mode()==='modules'){pair('Direct parameters',row.parameters);pair('Calls',row.calls)}else{pair('Host dispatch time (ms)',row.host_ms);pair('Module context',row.module||'Not reported')}
    pair('Input tensors',shapeText(row.inputs));pair('Output tensors',shapeText(row.outputs));if(row.gradients){const g=Object.entries(row.gradients);pair('Observed parameter gradients',g.length?g.map(([name,meta])=>name+': '+shapeText([meta])).join('\n'):'Not observed')}
    const pre=el('pre',JSON.stringify(row,null,2));const raw=el('details');raw.append(el('summary','Raw observation'),pre);list.append(raw);return list;
  }
  function inspect(row){selected=row.id;for(const [id,n] of nodeElements)n.classList.toggle('selected',id===selected);if(expanded.has(row.id)){E('python-detail').hidden=true;return}closePanels('python-detail');const box=E('python-detail');box.hidden=false;const head=el('div',null,'graph-popover-head'),close=el('button','×','subtle');close.setAttribute('aria-label','Close node details');close.onclick=()=>{box.hidden=true;selected='';for(const n of nodeElements.values())n.classList.remove('selected')};head.append(el('h3',row.name||row.op||row.class),close);box.replaceChildren(head,observation(row));}
  function toggleExpanded(row){if(expanded.has(row.id))expanded.delete(row.id);else expanded.add(row.id);selected=row.id;E('python-detail').hidden=true;lastKey='';draw(lastTrace);if(!expanded.has(row.id))inspect(row)}
  function toggleChildren(row){if(collapsed.has(row.id))collapsed.delete(row.id);else collapsed.add(row.id);selected=row.id;lastKey='';draw(lastTrace)}
  function context(row,e,hasChildren){e.preventDefault();e.stopPropagation();const menu=E('python-context');menu.replaceChildren();let items=[['Inspect observation',()=>inspect(row)],[expanded.has(row.id)?'Compact node':'Expand node',()=>toggleExpanded(row)],['Center node',()=>centerNode(row.id)]];if(hasChildren)items.push([collapsed.has(row.id)?'Show child modules':'Hide child modules',()=>toggleChildren(row)]);for(const [label,fn] of items){const b=el('button',label);b.setAttribute('role','menuitem');b.onclick=()=>{menu.hidden=true;fn()};menu.append(b)};const bounds=E('python-viewport').getBoundingClientRect();menu.hidden=false;menu.style.left=Math.max(6,Math.min(e.clientX-bounds.left,bounds.width-menu.offsetWidth-6))+'px';menu.style.top=Math.max(6,Math.min(e.clientY-bounds.top,bounds.height-menu.offsetHeight-6))+'px';}
  function draw(t){
    lastTrace=t;const view=mode(),scope=eventId+':'+view;
    if(scope!==lastScope){lastScope=scope;collapsed.clear();expanded.clear();positions.clear();selected='';manualLayout=false;cameraTouched=false;sampleWindow=null;lastTopology='';lastKey='';autoFit=true;E('python-detail').hidden=true}
    if(view==='operators'&&sampleWindow!==t?.sample_window){sampleWindow=t?.sample_window;expanded.clear();positions.clear();selected='';manualLayout=false;lastKey='';E('python-detail').hidden=true;}
    const {rows,edges,all}=content(t,view),fingerprint=JSON.stringify([view,rows,edges,[...expanded],[...collapsed]]);
    if(fingerprint===lastKey)return;if(drag?.node)return;lastKey=fingerprint;visibleRows=rows;visibleEdges=edges;
    const topology=JSON.stringify([rows.map(r=>r.id),edges,[...expanded]]),topologyChanged=topology!==lastTopology;lastTopology=topology;
    if(topologyChanged&&!cameraTouched)autoFit=true;
    const keepInline=new Map([...nodeElements].map(([id,n])=>[id,{scroll:n.querySelector('.graph-inline-observation')?.scrollTop||0,raw:n.querySelector('details')?.open||false}]));
    graph.replaceChildren();nodes.replaceChildren();nodeElements.clear();E('python-empty').hidden=rows.length>0;
    if(!rows.length){E('python-map').hidden=true;E('python-detail').hidden=true;return}
    const generated=layout(rows,edges);for(const r of rows)if(!positions.has(r.id)||!manualLayout)positions.set(r.id,generated.get(r.id));
    const incoming=new Map(rows.map(r=>[r.id,0])),outgoing=new Map(rows.map(r=>[r.id,0]));for(const [a,b] of edges){incoming.set(b,incoming.get(b)+1);outgoing.set(a,outgoing.get(a)+1)}
    for(const r of rows){const p=positions.get(r.id),n=el('article',null,'graph-node');n.dataset.id=r.id;n.style.left=p.x+'px';n.style.top=p.y+'px';n.classList.toggle('expanded',expanded.has(r.id));n.classList.toggle('selected',selected===r.id);n.tabIndex=0;n.setAttribute('role','group');n.setAttribute('aria-label',r.class?(r.class+' '+(r.name||'')):(r.op||r.name));
      const head=el('div',null,'graph-node-head'),hasChildren=view==='modules'&&[...all.values()].some(child=>child.parent===r.id),title=(view==='modules'?(r.name&&r.class&&r.name!==r.class?r.class+' · '+r.name:r.class||r.name):(r.op||r.name));head.append(el('span',view==='modules'?'MODULE':'TORCH OPERATOR','graph-node-kind'),el('strong',title));
      const toggle=el('button',expanded.has(r.id)?'▴':'▾','graph-node-toggle');toggle.type='button';toggle.title=expanded.has(r.id)?'Compact observation':'Expand observation';toggle.setAttribute('aria-label',toggle.title);toggle.setAttribute('aria-expanded',String(expanded.has(r.id)));toggle.onclick=e=>{e.stopPropagation();toggleExpanded(r)};head.append(toggle);n.append(head);
      const ports=el('div',null,'graph-port-list');for(const [dir,count] of [['in',incoming.get(r.id)],['out',outgoing.get(r.id)]]){if(!count)continue;const label=view==='modules'?(dir==='in'?'Parent module':count+' child module'+(count===1?'':'s')):(count+' observed '+(dir==='in'?'input':'output')+' link'+(count===1?'':'s'));const port=el('div',label,'graph-port connected');port.dataset.direction=dir;ports.append(port)}
      if(!ports.childNodes.length)ports.append(el('span',view==='modules'?'Observed module':'Observed operator','small muted'));n.append(ports);
      const summary=el('div',view==='modules'?(Number(r.parameters||0).toLocaleString()+' params · '+r.calls+' calls'):(shapeText(r.outputs).split('\n')[0]+' · '+(r.host_ms??'')+' ms host'),'graph-node-summary');n.append(summary);
      if(hasChildren){const b=el('button',collapsed.has(r.id)?'Show child modules':'Hide child modules','subtle');b.style.cssText='font-size:10px;margin:3px 6px 6px;width:calc(100% - 12px);padding:4px';b.onclick=e=>{e.stopPropagation();toggleChildren(r)};n.append(b)}
      if(expanded.has(r.id)){const inline=el('div',null,'graph-inline-observation');inline.append(observation(r));if(keepInline.get(r.id)?.raw)inline.querySelector('details').open=true;n.append(inline)}
      n.addEventListener('click',e=>{if(e.target.closest('button,details,.graph-inline-observation'))return;if(!dragMoved)inspect(r)});n.addEventListener('keydown',e=>{if(e.target===n&&(e.key==='Enter'||e.key===' ')){e.preventDefault();inspect(r)}});n.addEventListener('dblclick',e=>{if(!e.target.closest('button,.graph-inline-observation')&&hasChildren)toggleChildren(r)});n.addEventListener('contextmenu',e=>context(r,e,hasChildren));
      head.addEventListener('pointerdown',e=>{if(e.button!==0||e.target.closest('button'))return;e.stopPropagation();dragMoved=false;const start=positions.get(r.id);drag={node:r.id,x:e.clientX,y:e.clientY,px:start.x,py:start.y,pointer:e.pointerId};canvas.setPointerCapture(e.pointerId)});
      nodes.append(n);nodeElements.set(r.id,n);if(keepInline.has(r.id)&&expanded.has(r.id))n.querySelector('.graph-inline-observation').scrollTop=keepInline.get(r.id).scroll;
    }
    if(!manualLayout){
      // Account for actual compact/expanded card sizes in each level.
      const columns=new Map();for(const r of rows){const depth=generated.get(r.id).x;const col=columns.get(depth)||[];col.push(r);columns.set(depth,col)}
      let x=0;for(const [,col] of [...columns].sort((a,b)=>a[0]-b[0])){let y=0,maxWidth=196;for(const r of col){const n=nodeElements.get(r.id),p={x,y};positions.set(r.id,p);n.style.left=x+'px';n.style.top=y+'px';y+=n.offsetHeight+32;maxWidth=Math.max(maxWidth,n.offsetWidth)}x+=maxWidth+94}
    }
    if(selected&&!nodeElements.has(selected)){selected='';E('python-detail').hidden=true}
    else if(selected&&!E('python-detail').hidden){const r=rows.find(x=>x.id===selected),box=E('python-detail'),scroll=box.scrollTop,raw=box.querySelector('details')?.open;inspect(r);if(raw)box.querySelector('details').open=true;box.scrollTop=scroll}
    renderEdges();E('python-map').hidden=false;if(autoFit&&canvas.clientWidth){autoFit=false;fit()}else updateMap();
  }
  function endpoint(id,dir){const p=positions.get(id),n=nodeElements.get(id),port=n?.querySelector('[data-direction='+dir+']');if(!p||!n)return null;const top=port? (port.getBoundingClientRect().top-n.getBoundingClientRect().top)/zoom+port.offsetHeight/2 : n.offsetHeight/2;return {x:p.x+(dir==='out'?n.offsetWidth:0),y:p.y+top}}
  function renderEdges(){graph.replaceChildren();for(const [a,b] of visibleEdges){const x=endpoint(a,'out'),y=endpoint(b,'in');if(!x||!y)continue;const bend=Math.max(35,Math.abs(y.x-x.x)*.5);graph.append(svg('path',{d:`M ${x.x} ${x.y} C ${x.x+bend} ${x.y} ${y.x-bend} ${y.y} ${y.x} ${y.y}`,class:'graph-edge'+(mode()==='modules'?' containment':'')}))}}
  function bounds(){if(!nodeElements.size)return null;const rects=[...nodeElements].map(([id,n])=>({...positions.get(id),w:n.offsetWidth,h:n.offsetHeight}));return {l:Math.min(...rects.map(p=>p.x)),t:Math.min(...rects.map(p=>p.y)),r:Math.max(...rects.map(p=>p.x+p.w)),b:Math.max(...rects.map(p=>p.y+p.h)),rects}}
  function transform(){surface.style.transform=`translate(${tx}px,${ty}px) scale(${zoom})`;E('python-zoom-level').textContent=Math.round(zoom*100)+'%';canvas.style.backgroundSize=18*zoom+'px '+18*zoom+'px';canvas.style.backgroundPosition=tx+'px '+ty+'px';updateMap()}
  function setZoom(z,anchorX=canvas.clientWidth/2,anchorY=canvas.clientHeight/2){z=Math.max(.035,Math.min(3,z));const ratio=z/zoom;tx=anchorX-(anchorX-tx)*ratio;ty=anchorY-(anchorY-ty)*ratio;zoom=z;autoFit=false;cameraTouched=true;transform()}
  function fit(){const b=bounds();if(!b||!canvas.clientWidth)return;const w=Math.max(100,canvas.clientWidth-70),h=Math.max(100,canvas.clientHeight-190);zoom=Math.max(.035,Math.min(1.15,w/(b.r-b.l||1),h/(b.b-b.t||1)));tx=(canvas.clientWidth-(b.r+b.l)*zoom)/2;ty=110+(h-(b.b+b.t)*zoom)/2;autoFit=false;cameraTouched=false;transform()}
  function centerNode(id){const p=positions.get(id),n=nodeElements.get(id);if(!p||!n)return;tx=canvas.clientWidth/2-(p.x+n.offsetWidth/2)*zoom;ty=canvas.clientHeight/2-(p.y+n.offsetHeight/2)*zoom;cameraTouched=true;transform()}
  function updateMap(){const b=bounds(),map=E('python-minimap');if(!b||!canvas.clientWidth)return;const vl=-tx/zoom,vt=-ty/zoom,vr=vl+canvas.clientWidth/zoom,vb=vt+canvas.clientHeight/zoom;const l=Math.min(b.l,vl),top=Math.min(b.t,vt),r=Math.max(b.r,vr),bottom=Math.max(b.b,vb),pad=Math.max(15,(r-l)*.025);map.setAttribute('viewBox',`${l-pad} ${top-pad} ${r-l+2*pad} ${bottom-top+2*pad}`);map.replaceChildren(...b.rects.map(p=>svg('rect',{x:p.x,y:p.y,width:p.w,height:p.h,fill:'var(--accent-soft)',stroke:'var(--accent)','stroke-width':Math.max(1,(r-l)/180)})),svg('rect',{x:vl,y:vt,width:vr-vl,height:vb-vt,fill:'none',stroke:'var(--muted)','stroke-width':Math.max(1,(r-l)/130)}));}
  E('python-minimap').addEventListener('pointerdown',e=>{const map=e.currentTarget,m=map.getScreenCTM();if(!m)return;const p=new DOMPoint(e.clientX,e.clientY).matrixTransform(m.inverse());tx=canvas.clientWidth/2-p.x*zoom;ty=canvas.clientHeight/2-p.y*zoom;cameraTouched=true;transform()});
  E('python-zoom-in').onclick=()=>setZoom(zoom*1.25);E('python-zoom-out').onclick=()=>setZoom(zoom/1.25);E('python-fit').onclick=E('python-locate').onclick=fit;
  let dragMoved=false;
  canvas.addEventListener('pointerdown',e=>{if(e.button!==0||e.target.closest('.graph-node,button,.python-empty'))return;E('python-context').hidden=true;dragMoved=false;drag={x:e.clientX,y:e.clientY,tx,ty,pointer:e.pointerId};canvas.classList.add('panning');canvas.setPointerCapture(e.pointerId)});
  canvas.addEventListener('pointermove',e=>{if(!drag||e.pointerId!==drag.pointer)return;const dx=e.clientX-drag.x,dy=e.clientY-drag.y;dragMoved=dragMoved||Math.abs(dx)+Math.abs(dy)>4;if(drag.node){const p=positions.get(drag.node),n=nodeElements.get(drag.node);if(!p||!n)return;p.x=drag.px+dx/zoom;p.y=drag.py+dy/zoom;n.style.left=p.x+'px';n.style.top=p.y+'px';if(dragMoved){manualLayout=true;cameraTouched=true}renderEdges();updateMap()}else{tx=drag.tx+dx;ty=drag.ty+dy;autoFit=false;cameraTouched=true;transform()}});
  function endDrag(e){if(!drag)return;const node=drag.node,moved=dragMoved;drag=null;canvas.classList.remove('panning');if(node&&!moved){const row=visibleRows.find(r=>r.id===node);if(row)inspect(row)}setTimeout(()=>dragMoved=false,0)}
  canvas.addEventListener('pointerup',endDrag);canvas.addEventListener('pointercancel',e=>{drag=null;canvas.classList.remove('panning')});
  canvas.addEventListener('wheel',e=>{if(e.target.closest('.graph-inline-observation'))return;e.preventDefault();const rect=canvas.getBoundingClientRect();setZoom(zoom*Math.exp(-e.deltaY*.0015),e.clientX-rect.left,e.clientY-rect.top)},{passive:false});
  canvas.addEventListener('keydown',e=>{if(e.key.toLowerCase()==='f'){e.preventDefault();fit()}});
  document.addEventListener('pointerdown',e=>{if(!e.target.closest('#python-context,.graph-node'))E('python-context').hidden=true;if(!e.target.closest('#python-workflow-menu,.graph-workflow-more'))E('python-workflow-menu').hidden=true});
  document.addEventListener('keydown',e=>{if(e.key==='Escape'){E('python-context').hidden=true;E('python-workflow-menu').hidden=true;}if(!E('page-graph').hidden&&e.key.toLowerCase()==='f'&&!e.target.closest('input,textarea,select,button')&&!e.ctrlKey&&!e.metaKey){e.preventDefault();fit()}});
  new ResizeObserver(()=>{if(autoFit&&nodeElements.size&&canvas.clientWidth)fit();else updateMap()}).observe(canvas);
  function miniTrace(t){const {rows,edges}=content(t,'modules',false);if(!rows.length)return null;const pos=layout(rows,edges),w=Math.max(...[...pos.values()].map(p=>p.x))+196,h=Math.max(...[...pos.values()].map(p=>p.y))+104,picture=svg('svg',{viewBox:`-35 -35 ${w+70} ${h+70}`,'aria-label':'Latest observed module graph'});for(const [a,b] of edges){const x=pos.get(a),y=pos.get(b);picture.append(svg('path',{d:`M ${x.x+196} ${x.y+52} L ${y.x} ${y.y+52}`,stroke:'var(--accent)','stroke-width':4,fill:'none'}))}for(const p of pos.values())picture.append(svg('rect',{x:p.x,y:p.y,width:196,height:104,rx:10,fill:'var(--accent-soft)',stroke:'var(--accent)','stroke-width':4}));return picture}
  function renderGallery(){if(drawer!=='workflows')return;const key=JSON.stringify([projectList,project?.id,executions.map(r=>[r.event_id,r.status])]);if(key===galleryKey)return;galleryKey=key;const generation=++galleryGeneration,target=E('python-workflow-list');target.replaceChildren();
    for(const p of projectList){const card=el('article',null,'graph-workflow-card'+(p.id===project?.id?' active':'')),open=el('button',null,'graph-workflow-tab'),preview=el('div','No recorded execution','graph-workflow-preview'),caption=el('div',null,'graph-workflow-caption');open.type='button';open.setAttribute('aria-label','Open '+p.name);caption.append(el('strong',p.name),el('span','Python · '+p.revision.slice(0,8),'small muted'));open.append(preview,caption);open.onclick=()=>openProject(p);card.append(open);
      const more=el('button','⋮','graph-workflow-more');more.setAttribute('aria-label','Actions for '+p.name);more.onclick=e=>{e.stopPropagation();const menu=E('python-workflow-menu');menu.replaceChildren();for(const [label,fn] of [['Open editor',async()=>{if(p.id!==project?.id){await openProject(p);if(project?.id!==p.id)return}setDrawer('editor')}],['Duplicate',()=>cloneProject(p)],['Export Python ZIP',()=>exportProject(p)]]){const b=el('button',label);b.onclick=()=>{menu.hidden=true;fn()};menu.append(b)}menu.hidden=false;const bounds=E('python-workflows').getBoundingClientRect(),at=more.getBoundingClientRect();menu.style.left=Math.max(6,Math.min(at.left-bounds.left-170,bounds.width-menu.offsetWidth-6))+'px';menu.style.top=Math.max(6,Math.min(at.bottom-bounds.top,bounds.height-menu.offsetHeight-6))+'px'};const del=el('button','⌫','graph-workflow-delete');del.setAttribute('aria-label','Remove '+p.name);del.title='Remove workflow';del.onclick=()=>deleteProject(p);card.append(more,del);target.append(card);
      const recent=executions.find(x=>x.workflow_id===p.id);if(recent){preview.textContent='Loading observed preview…';const eid=recent.event_id,cache=recent.status!=='pending'&&recent.status!=='running'&&recent.status!=='queued';const promise=thumbnails.has(eid)?Promise.resolve(thumbnails.get(eid)):get('/api/workflows?view=trace&event_id='+encodeURIComponent(eid)).then(r=>{if(cache){if(thumbnails.size>=40)thumbnails.delete(thumbnails.keys().next().value);thumbnails.set(eid,r.trace)}return r.trace});promise.then(t=>{if(generation!==galleryGeneration)return;const pic=miniTrace(t);if(pic)preview.replaceChildren(pic);else preview.textContent='No observed modules'}).catch(()=>{if(generation===galleryGeneration)preview.textContent='Preview unavailable'})}
    }
  }
  const colors=['#137f5d','#dd9b29','#527acc','#b35ba1','#b75b46'];
  function chart(series,width=520,height=140){
    const s=svg('svg',{viewBox:`0 0 ${width} ${height}`}),valid=series.map(x=>x.points.filter(p=>Number.isFinite(p[0])&&Number.isFinite(p[1]))),points=valid.flat();if(!points.length)return s;
    const min=Math.min(...points.map(p=>p[1])),max=Math.max(...points.map(p=>p[1])),start=Math.min(...points.map(p=>p[0])),end=Math.max(...points.map(p=>p[0])),pad=width>100?23:2;
    const coord=p=>[pad+(p[0]-start)*(width-2*pad)/Math.max(1e-12,end-start),height-pad-(p[1]-min)*(height-2*pad)/Math.max(1e-12,max-min)];
    if(width>100){s.append(svg('path',{d:`M ${pad} ${pad} V ${height-pad} H ${width-pad}`,stroke:'var(--line)',fill:'none'}));const label=svg('text',{x:width-pad,y:height-3,'text-anchor':'end',fill:'var(--muted)','font-size':10});label.textContent=end.toFixed(2)+' s elapsed';s.append(label)}
    valid.forEach((pts,i)=>{if(!pts.length)return;const color=colors[i%colors.length];s.append(svg('polyline',{points:pts.map(p=>coord(p).join(',')).join(' '),fill:'none',stroke:color,'stroke-width':width>100?2:1.5}));if(pts.length===1){const [x,y]=coord(pts[0]);s.append(svg('circle',{cx:x,cy:y,r:3,fill:color}))}});return s;
  }
  function metricView(t){const all=Object.entries(t?.metrics||{}).filter(([,p])=>Array.isArray(p)&&p.length).map(([name,points])=>({name,points}));const losses=all.filter(x=>/loss/i.test(x.name)),first=losses.length?losses:all.slice(0,1);const preview=E('python-monitor-preview');preview.replaceChildren(el('span',losses.length?'Loss':all.length?'Metrics':'Metrics · waiting'));if(first.length)preview.append(chart(first,78,29));if(E('python-monitor').hidden)return;const target=E('python-metrics');target.replaceChildren();if(!all.length){target.append(el('p','No scalar metrics reported yet.','small muted'));return}const groups=[...(losses.length?[losses]:[]),...all.filter(x=>!losses.includes(x)).map(x=>[x])];for(const series of groups){const box=el('div',null,'graph-monitor-chart');box.append(el('h4',series===losses?'Loss':series[0].name),chart(series));const legend=el('div',null,'graph-monitor-legend');series.forEach((v,i)=>{const label=el('span',v.name+': '+Number(v.points.at(-1)[1]).toPrecision(5));const sw=el('span',null,'graph-monitor-swatch');sw.style.color=colors[i%colors.length];label.prepend(sw);legend.append(label)});box.append(legend);target.append(box)}}
  async function loadJobs(){const r=await get('/api/jobs?limit=30'),key=JSON.stringify([r,eventId]);E('python-jobs-badge').hidden=!(r.active||[]).length;E('python-jobs-badge').textContent=(r.active||[]).length;if(E('python-jobs-panel').hidden||key===jobKey)return;jobKey=key;const target=E('python-job-list');target.replaceChildren();const activeRows=r.active||[];for(const [title,rows] of [['Running',activeRows.filter(x=>x.status!=='queued')],['Queue',activeRows.filter(x=>x.status==='queued')],['Finished',r.finished||[]]]){const group=el('div',null,'graph-job-group'),h=el('h4',title);h.append(el('span',rows.length,'pill'));group.append(h);if(!rows.length)group.append(el('p','No jobs.','small muted'));for(const row of rows){const b=el(row.kind==='python'?'button':'div',null,'graph-job-entry'),head=el('div',null,'graph-job-entry-head');head.append(el('strong',projectList.find(x=>x.id===row.workflow_id)?.name||row.kind),el('span',row.status,'pill'));b.append(head,el('span',[row.node,row.event_id?.slice(-8),row.message].filter(Boolean).join(' · '),'small muted'));if(row.kind==='python'){b.setAttribute('aria-current',String(eventId===row.event_id));b.onclick=()=>{followLive=row.event_id===active?.event_id;selectEvent(row.event_id);refresh().catch(e=>setStatus(e.message))}}group.append(b)}target.append(group)}}
  // The agent edits the same plain Python project. Refresh clean editors from
  // the revision index, without discarding local unsaved edits or changing the
  // viewed historical execution on an ordinary source update.
  async function syncIndex(){
    if(busy||Date.now()-indexSyncAt<4000||E('page-graph').hidden)return;indexSyncAt=Date.now();
    const data=await get('/api/workflows?view=list');projectList=data.projects||[];
    if(dirty||busy)return;const p=projectList.find(x=>x.id===data.active);
    if(p&&(p.id!==project?.id||p.revision!==project?.revision)){
      const current=await get('/api/workflows?id='+encodeURIComponent(p.id));if(!dirty&&!busy)showProject(current.project);
    }
  }
  let polling=false;
  async function refresh(){if(polling)return;polling=true;try{
      await syncIndex();const data=await get('/api/workflows?view=status');active=data.active||null;executions=data.executions||[];E('python-review').hidden=active?.phase!=='awaiting_approval';E('python-stop').hidden=!active;E('python-run').disabled=!!active||!project;
      if(followLive&&project)selectEvent((active?.workflow_id===project.id?active.event_id:executions.find(r=>r.workflow_id===project.id)?.event_id)||'');
      const selector=E('python-execution'),options=[new Option('Follow latest','__live__'),new Option('No execution',''),...executions.map(r=>new Option((projectList.find(p=>p.id===r.workflow_id)?.name||'Python')+' · '+(r.event_id||'').slice(-8)+' · '+r.status,r.event_id))];if(selector.dataset.key!==JSON.stringify(executions.map(r=>[r.event_id,r.status]))){selector.dataset.key=JSON.stringify(executions.map(r=>[r.event_id,r.status]));selector.replaceChildren(...options)}selector.value=followLive?'__live__':eventId;
      if(!eventId){E('python-live').textContent='No execution';E('python-outputs').replaceChildren();draw(null);metricView(null)}else{const requested=eventId,r=await get('/api/workflows?view=trace&event_id='+encodeURIComponent(requested));if(requested===eventId){const t=r.trace,status=active?.event_id===requested?active.phase:r.receipt?.status;E('python-live').textContent=(status||'Unknown')+(t?' · '+t.total_observed_ops+' observed ops':'')+(t?.sample_capped?' · sampled':'');E('python-outputs').replaceChildren(...(r.outputs||[]).map(x=>{const b=el('button',x.name+' ('+x.bytes+' bytes)','subtle');b.onclick=()=>download('/api/workflows?view=output&event_id='+encodeURIComponent(requested)+'&name='+encodeURIComponent(x.name),x.name.split('/').at(-1)).catch(e=>setStatus(e.message));return b}));if(r.outputs?.length)E('python-outputs').prepend(el('strong','Execution outputs'));draw(t);metricView(t)}}
      if(drawer==='workflows')renderGallery();await loadJobs();
    }finally{polling=false}}
  window.NodeTorch={open:loadProject,refresh,closeContext:()=>{setDrawer('');closePanels();E('python-context').hidden=true},review:reviewExecution,resize:updateMap};
  if(!E('page-graph').hidden)loadProject().catch(e=>setStatus(e.message));setInterval(()=>{if(!E('page-graph').hidden)refresh().catch(e=>setStatus(e.message))},1500);
})();
