/* Shared revisioned workflow editor. Source code is inert text, never evaluated. */
window.NodeTorch=(()=>{
  const el=id=>document.getElementById(id);
  const copy=x=>JSON.parse(JSON.stringify(x));
  let enabled=false,revision=null,graph=null,catalog={},legacy={},selected=null,pending=null,dirty=false,busy=false,fetching=false,lastCheck=0,remoteRevision=null,zoom=1,modeEpoch=0,panX=0,panY=0,gesture=null;
  const invalidFields=new Map();
  const openNow=()=>!el('page-graph').hidden;
  function msg(text){el('graph-status').textContent=text}
  function lockEditor(value){
    document.querySelector('.graph-editor').inert=value;
    el('graph-name').disabled=value||!graph;
    for(const key of ['graph-import','graph-reload','graph-definition-generate'])el(key).disabled=value;
    el('graph-save').disabled=value||!dirty||!enabled||invalidFields.size>0
  }
  function mode(value){
    enabled=value===true;el('graph-mode-enabled').checked=enabled;el('graph-mode-enabled').disabled=false;
    el('graph-nav').hidden=!enabled;el('graph-open').hidden=!enabled;
    el('graph-mode-pill').textContent=enabled?'Enabled · Experimental':'Classic mode';
    if(!enabled&&openNow())page('settings');
  }
  function mark(){
    dirty=true;el('graph-save').disabled=busy||!enabled||invalidFields.size>0;
    el('graph-diag-count').textContent='Draft';
    el('graph-diagnostic-list').textContent='Apply the current draft to validate it.';
    msg(remoteRevision?'Conflict: the saved graph changed. Export this draft or reload before applying.':invalidFields.size?'Fix invalid inspector fields before applying.':'Unsaved draft');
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
  function portMap(n,dir){return n.kind==='python'?(n[dir==='in'?'inputs':'outputs']||{}):(legacy[n.kind]?.[dir==='in'?'inputs':'outputs']||{})}
  function nodeBy(nid){return graph?.nodes.find(n=>n.id===nid)}
  function showDiagnostics(r){
    const box=el('graph-diagnostic-list');box.replaceChildren();
    const issues=r.diagnostics||[];el('graph-diag-count').textContent=issues.length?issues.length+' draft notes':'Structurally valid';
    if(issues.length){const ul=make('ul');for(const issue of issues)ul.append(make('li',(nodeBy(issue.node)?.label||issue.node)+': '+issue.message));box.append(ul)}
    else box.append(make('p','No missing connections or Python syntax issues. This is a draft check, not execution validation.'));
    if(r.order?.length){const p=make('p','Topological order: '+r.order.map(n=>nodeBy(n)?.label||n).join(' → '));box.append(p)}
  }
  function accept(r){
    mode(r.enabled);revision=r.revision;graph=copy(r.graph);catalog=r.catalog||{};legacy=r.legacy_ports||{};dirty=false;remoteRevision=null;pending=null;invalidFields.clear();
    if(selected?.kind==='node'&&!nodeBy(selected.id))selected=null;
    if(selected?.kind==='edge'&&!graph.edges.some(e=>e.id===selected.id))selected=null;
    el('graph-name').value=graph.name;el('graph-name').disabled=false;el('graph-save').disabled=true;
    palette();render();inspector();showDiagnostics(r);
    msg('Saved revision '+revision.slice(0,10)+' · '+graph.nodes.length+' nodes · '+graph.edges.length+' connections');
  }
  async function load(){
    if(fetching)return;
    fetching=true;lockEditor(true);
    try{accept(await api('/api/graph'));}finally{fetching=false;lockEditor(false)}
  }
  async function refresh(force=false){
    if(busy||fetching||gesture||(!force&&Date.now()-lastCheck<(openNow()?3000:8000)))return;
    lastCheck=Date.now();
    const epoch=modeEpoch,r=await api('/api/graph?view=status');if(busy||gesture||epoch!==modeEpoch)return;mode(r.enabled);
    if(openNow()&&r.revision!==revision){
      if(dirty){remoteRevision=r.revision;msg('Conflict: the agent or another browser saved a newer revision. Export your draft or reload.')}
      else await load();
    }
  }
  async function open(){if(!graph){await load();if(graph?.nodes.length)fit()}else{await refresh(true);render();inspector()}}
  async function setMode(){
    const want=el('graph-mode-enabled').checked;modeEpoch++;el('graph-mode-enabled').disabled=true;busy=true;
    try{const r=await api('/api/graph',{action:'mode',enabled:want});mode(r.enabled);el('graph-mode-status').textContent=want?'Graph workspace enabled.':'Graph workspace hidden; saved workflow retained.'}
    catch(e){mode(enabled);el('graph-mode-status').textContent=e.message}
    finally{busy=false}
  }
  function setPalette(open){
    el('graph-palette').hidden=!open;el('graph-plus').setAttribute('aria-expanded',String(open));
    if(open){palette();el('graph-search').focus()}
  }
  function newNode(kind,x,y){
    const spec=catalog[kind];if(!spec)return null;
    return {id:id('node'),kind:'python',definition_id:spec.id,entrypoint:spec.entrypoint,label:spec.label,x,y,params:copy(spec.params||{}),inputs:copy(spec.inputs),outputs:copy(spec.outputs),code:spec.code};
  }
  function add(kind){
    if(!graph||busy)return;
    const viewport=el('graph-scroll'),spec=catalog[kind];if(!spec)return;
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
    const n=newNode(kind,x,y);if(!n)return;
    // Keep an inserted node reachable even when every visible slot is occupied.
    if(x*zoom+panX<0||y*zoom+panY<0|| (x+w)*zoom+panX>viewport.clientWidth|| (y+h)*zoom+panY>viewport.clientHeight){
      panX=viewport.clientWidth/2-(x+w/2)*zoom;panY=viewport.clientHeight/2-(y+h/2)*zoom;
    }
    graph.nodes.push(n);selected={kind:'node',id:n.id};pending=null;setPalette(false);mark();render();inspector();
  }
  function palette(){
    const box=el('graph-palette-list');box.replaceChildren();let group=null;
    const q=el('graph-search').value.trim().toLowerCase();
    const definitions=Object.entries(catalog).filter(([kind,spec])=>(kind+' '+spec.label+' '+spec.category).toLowerCase().includes(q));
    if(!definitions.length)box.append(make('p',Object.keys(catalog).length?'No matching nodes.':'Library empty. Generate a Python node or ask the agent to create one.','small muted'));
    for(const [kind,spec] of definitions){
      if(group!==spec.category){group=spec.category;box.append(make('div',group,'graph-palette-group'))}
      const row=make('div',null,'graph-library-row'),b=button(spec.label,()=>add(kind));b.dataset.kind=kind;
      const remove=button('×',()=>{if(!confirm('Remove this generated definition? existing node instances stay unchanged.'))return;graph.library=graph.library.filter(d=>d.id!==kind);catalog=Object.fromEntries(graph.library.map(d=>[d.id,d]));mark();palette()});
      remove.setAttribute('aria-label','Remove definition '+spec.label);row.append(b,remove);box.append(row)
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
      graph.library=(graph.library||[]).filter(x=>x.id!==d.id).concat(d);
      catalog=Object.fromEntries(graph.library.map(x=>[x.id,x]));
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
    const surface=el('graph-surface'),viewport=el('graph-scroll');
    // Camera translation lives in viewport pixels, independently of world
    // coordinates. No scroll extent or minimum graph coordinate limits panning.
    surface.style.transform='translate('+panX+'px,'+panY+'px) scale('+zoom+')';
    const spacing=18*zoom;
    viewport.style.backgroundSize=spacing+'px '+spacing+'px';
    viewport.style.backgroundPosition=panX+'px '+panY+'px';
    el('graph-zoom-label').textContent=Math.round(zoom*100)+'%';
  }
  function changeZoom(next,anchorX,anchorY){
    if(!graph||gesture)return;
    const viewport=el('graph-scroll'),cx=anchorX??viewport.clientWidth/2,cy=anchorY??viewport.clientHeight/2;
    const x=(cx-panX)/zoom,y=(cy-panY)/zoom;
    zoom=Math.max(.15,Math.min(2,next));panX=cx-x*zoom;panY=cy-y*zoom;
    canvasSize();
  }
  function fit(){
    if(!graph||gesture)return;
    const b=bounds(),viewport=el('graph-scroll'),w=b.right-b.left,h=b.bottom-b.top,padding=55;
    zoom=Math.max(.15,Math.min(1,(viewport.clientWidth-2*padding)/w,(viewport.clientHeight-2*padding)/h));
    panX=viewport.clientWidth/2-(b.left+b.right)/2*zoom;panY=viewport.clientHeight/2-(b.top+b.bottom)/2*zoom;
    canvasSize();
  }
  function outputClick(n,port){
    if(busy)return;
    pending=pending?.node===n.id&&pending?.port===port?null:{node:n.id,port};
    selected={kind:'node',id:n.id};render();inspector();
    msg(pending?'Select an input to connect '+n.label+' · '+port:(dirty?'Unsaved draft':'Connection cancelled'));
  }
  function inputClick(n,port){
    if(busy)return;
    if(!pending){selected={kind:'node',id:n.id};render();inspector();return}
    const from=nodeBy(pending.node),a=portMap(from,'out')[pending.port],b=portMap(n,'in')[port];
    if(from.id===n.id){msg('Cannot connect a node to itself.');return}
    if(a!==b&&a!=='any'&&b!=='any'){msg('Incompatible port types: '+a+' → '+b);return}
    if(graph.edges.some(e=>e.to.node===n.id&&e.to.port===port)){msg('Input already connected. Select its connection and remove it first.');return}
    const reachable=new Set([n.id]),queue=[n.id];while(queue.length){const k=queue.pop();for(const e of graph.edges.filter(e=>e.from.node===k)){if(!reachable.has(e.to.node)){reachable.add(e.to.node);queue.push(e.to.node)}}}
    if(reachable.has(from.id)){msg('This connection would create a cycle.');return}
    const e={id:id('edge'),from:copy(pending),to:{node:n.id,port}};graph.edges.push(e);pending=null;selected={kind:'edge',id:e.id};mark();render();inspector()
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
  }
  function drag(e,n,box){
    if(e.button!==0||busy||gesture)return;
    e.preventDefault();e.stopPropagation();
    selected={kind:'node',id:n.id};pending=null;
    el('graph-nodes').querySelectorAll('.graph-node').forEach(x=>x.classList.toggle('selected',x===box));
    inspector();const head=e.currentTarget,ox=n.x,oy=n.y,sx=e.clientX,sy=e.clientY;
    let moved=false;
    pointerGesture(head,e,'node',ev=>{
      const x=Math.max(-100000,Math.min(100000,ox+(ev.clientX-sx)/zoom)),y=Math.max(-100000,Math.min(100000,oy+(ev.clientY-sy)/zoom));
      if(Math.abs(x-ox)+Math.abs(y-oy)>2)moved=true;
      if(moved){n.x=Math.round(x);n.y=Math.round(y);box.style.left=n.x+'px';box.style.top=n.y+'px';drawEdges()}
    },()=>{if(moved)mark();render();inspector()});
  }
  function render(){
    if(!graph)return;
    const container=el('graph-nodes');container.replaceChildren();
    for(const n of graph.nodes){
      const box=make('article',null,'graph-node'+(selected?.kind==='node'&&selected.id===n.id?' selected':''));
      box.id='graph-node-'+n.id;box.dataset.node=n.id;box.style.left=n.x+'px';box.style.top=n.y+'px';
      const h=make('div',null,'graph-node-head');h.append(make('span',catalog[n.definition_id]?.category||legacy[n.kind]?.category||'Python','graph-node-kind'),make('strong',n.label));
      h.onpointerdown=e=>drag(e,n,box);
      const list=make('div',null,'graph-port-list');
      for(const dir of ['in','out'])for(const [port,type] of Object.entries(portMap(n,dir))){
        const b=button((dir==='out'?type+' · '+port:port+' · '+type),()=>dir==='out'?outputClick(n,port):inputClick(n,port),'graph-port');
        b.dataset.direction=dir;b.dataset.port=port;b.title=dir==='out'?'Output '+port+': '+type:'Input '+port+': '+type;
        b.classList.toggle('pending',dir==='out'&&pending?.node===n.id&&pending.port===port);
        b.classList.toggle('connected',dir==='in'&&graph.edges.some(e=>e.to.node===n.id&&e.to.port===port));list.append(b)
      }
      box.append(h,list);container.append(box)
    }
    canvasSize();drawEdges();
  }
  function anchor(endpoint,dir){
    const box=document.getElementById('graph-node-'+endpoint.node);if(!box)return null;
    const port=[...box.querySelectorAll('.graph-port')].find(p=>p.dataset.direction===dir&&p.dataset.port===endpoint.port);if(!port)return null;
    const b=port.getBoundingClientRect(),s=el('graph-surface').getBoundingClientRect();
    return {x:((dir==='out'?b.right:b.left)-s.left)/zoom,y:(b.top+b.height/2-s.top)/zoom}
  }
  function drawEdges(){
    const svg=el('graph-edges');svg.replaceChildren();
    const ns='http://www.w3.org/2000/svg';
    for(const e of graph?.edges||[]){
      const a=anchor(e.from,'out'),b=anchor(e.to,'in');if(!a||!b)continue;
      const d=Math.max(45,Math.abs(a.x-b.x)*.5),path='M '+a.x+' '+a.y+' C '+(a.x+d)+' '+a.y+' '+(b.x-d)+' '+b.y+' '+b.x+' '+b.y;
      const line=document.createElementNS(ns,'path');line.setAttribute('d',path);line.setAttribute('class','graph-edge'+(selected?.kind==='edge'&&selected.id===e.id?' selected':''));
      const hit=document.createElementNS(ns,'path');hit.setAttribute('d',path);hit.setAttribute('class','graph-edge-hit');hit.dataset.edge=e.id;hit.onclick=ev=>{ev.stopPropagation();selected={kind:'edge',id:e.id};pending=null;drawEdges();inspector()};
      svg.append(line,hit)
    }
  }
  function inspector(){
    const box=el('graph-inspector-content');box.replaceChildren();el('graph-inspector').hidden=!selected;
    if(selected?.kind==='edge'){
      const e=graph.edges.find(x=>x.id===selected.id);if(!e){selected=null;return inspector()}
      box.append(make('p',nodeBy(e.from.node).label+' · '+e.from.port+' → '+nodeBy(e.to.node).label+' · '+e.to.port),button('Remove connection',()=>{graph.edges=graph.edges.filter(x=>x.id!==e.id);selected=null;mark();render();inspector()},'subtle danger-action'));return
    }
    const n=selected?.kind==='node'?nodeBy(selected.id):null;
    if(!n){box.append(make('p','Select a node or connection.','small muted'));return}
    box.append(make('p',catalog[n.definition_id]?.label||legacy[n.kind]?.label||'Python operation','small muted'));
    function editJson(title,key,{ports=false}={}){
      const token=n.id+':'+key,raw=invalidFields.get(token)??JSON.stringify(n[key],null,2);
      const field=input(title,raw,()=>{},{area:true,cls:ports?'graph-port-edit':''});
      const textarea=field.querySelector('textarea');
      function update(){
        const v=textarea.value;
        try{
          const obj=JSON.parse(v,(_k,x)=>{if(typeof x==='number'&&!Number.isFinite(x))throw Error('Use finite numbers');return x});
          if(!obj||Array.isArray(obj)||typeof obj!=='object')throw Error('Use a JSON object');
          if(ports&&Object.entries(obj).some(([a,b])=>!/^[A-Za-z][A-Za-z0-9_.-]{0,63}$/.test(a)||typeof b!=='string'||!/^[A-Za-z][A-Za-z0-9_.-]{0,63}$/.test(b)))throw Error('Use name: type strings');
          invalidFields.delete(token);n[key]=obj;textarea.setAttribute('aria-invalid','false');mark();if(ports)render()
        }catch(e){invalidFields.set(token,v);textarea.setAttribute('aria-invalid','true');mark();msg('Invalid '+title+': '+e.message)}
      }
      textarea.setAttribute('aria-invalid',String(invalidFields.has(token)));
      textarea.addEventListener('input',update);return field
    }
    const label=input('Label',invalidFields.get(n.id+':label')??n.label,()=>{});
    label.querySelector('input').addEventListener('input',e=>{
      const v=e.target.value,token=n.id+':label';
      if(!v.trim()||v.length>120){invalidFields.set(token,v);e.target.setAttribute('aria-invalid','true');mark();return}
      invalidFields.delete(token);e.target.setAttribute('aria-invalid','false');n.label=v;mark();render()
    });
    box.append(label,editJson('Parameters (JSON)','params'));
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
    const remove=button('Remove node',()=>{for(const k of invalidFields.keys())if(k.startsWith(n.id+':'))invalidFields.delete(k);graph.nodes=graph.nodes.filter(x=>x.id!==n.id);graph.edges=graph.edges.filter(e=>e.from.node!==n.id&&e.to.node!==n.id);selected=null;pending=null;mark();render();inspector()},'subtle danger-action');
    box.append(make('p','ID: '+n.id,'small muted'),remove)
  }
  async function save(){
    if(!dirty||busy||!enabled||invalidFields.size)return;
    if(remoteRevision){msg('Saved revision changed. Export the draft or reload; no overwrite.');return}
    busy=true;lockEditor(true);
    try{
      const r=await api('/api/graph?view=full',{action:'apply',revision,operations:[{op:'replace',graph}]});
      accept(r)
    }catch(e){msg(e.message)}
    finally{busy=false;lockEditor(false)}
  }
  function replaceDraft(d){graph=copy(d);catalog=Object.fromEntries((graph.library||[]).map(x=>[x.id,x]));palette();selected=null;pending=null;invalidFields.clear();el('graph-name').value=graph.name;mark();render();inspector()}
  el('graph-zoom-in').onclick=()=>changeZoom(zoom*1.25);
  el('graph-zoom-out').onclick=()=>changeZoom(zoom/1.25);
  el('graph-zoom-fit').onclick=fit;
  const viewport=el('graph-scroll');
  viewport.addEventListener('wheel',e=>{
    e.preventDefault();const rect=viewport.getBoundingClientRect();
    changeZoom(zoom*(e.deltaY<0?1.12:1/1.12),e.clientX-rect.left,e.clientY-rect.top)
  },{passive:false});
  viewport.addEventListener('pointerdown',e=>{
    if(!graph||busy||gesture||!(e.button===1||(e.button===0&&!e.target.closest('.graph-node,.graph-edge-hit'))))return;
    e.preventDefault();
    const sx=e.clientX,sy=e.clientY,px=panX,py=panY,button=e.button;
    let moved=false;
    viewport.classList.add('panning');
    pointerGesture(viewport,e,'pan',ev=>{
      const dx=ev.clientX-sx,dy=ev.clientY-sy;
      if(Math.abs(dx)+Math.abs(dy)>2)moved=true;
      if(moved){panX=px+dx;panY=py+dy;canvasSize()}
    },ev=>{
      viewport.classList.remove('panning');
      if(!moved&&button===0&&ev.type==='pointerup'){selected=null;pending=null;render();inspector()}
    });
  });
  el('graph-mode-enabled').onchange=setMode;
  el('graph-name').oninput=e=>{if(graph){graph.name=e.target.value;mark()}};
  el('graph-save').onclick=save;
  el('graph-plus').onclick=()=>setPalette(el('graph-palette').hidden);
  el('graph-palette-close').onclick=()=>setPalette(false);
  el('graph-search').oninput=palette;
  el('graph-create-def').onclick=()=>{el('graph-definition-form').hidden=!el('graph-definition-form').hidden};
  el('graph-definition-generate').onclick=generate;
  el('graph-inspector-close').onclick=()=>{selected=null;pending=null;render();inspector()};
  window.addEventListener('keydown',e=>{if(openNow()&&(e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='s'){e.preventDefault();save()}if(openNow()&&e.key==='Escape'){setPalette(false);selected=null;pending=null;render();inspector()}});
  el('graph-reload').onclick=async()=>{if(dirty&&!confirm('Discard unsaved graph changes and reload?'))return;try{await load()}catch(e){msg(e.message)}};
  el('graph-import').onclick=()=>el('graph-import-file').click();
  el('graph-import-file').onchange=async e=>{
    const f=e.target.files?.[0];e.target.value='';if(!f||!graph)return;
    if((dirty||graph.nodes.length)&&!confirm('Replace the current draft with imported JSON?'))return;
    try{
      if(f.size>2*1024**2)throw Error('Document too large');
      const d=JSON.parse(await f.text());
      // Validate the imported file through the same server schema, but preserve
      // the saved version until the operator explicitly applies the draft.
      if(!enabled)throw Error('Enable Graph Mode first');
      const r=await api('/api/graph',{action:'validate',graph:d});
      legacy=r.legacy_ports||{};replaceDraft(r.graph)
    }catch(err){msg(err.message)}
  };
  el('graph-export').onclick=()=>{if(!graph)return;if(invalidFields.size){msg('Fix invalid fields before exporting; invalid JSON cannot be represented in a workflow.');return}const u=URL.createObjectURL(new Blob([JSON.stringify(graph,null,2)],{type:'application/json'})),a=make('a');a.href=u;a.download='nodetorch-workflow.json';a.click();setTimeout(()=>URL.revokeObjectURL(u),1000)};
  window.addEventListener('resize',()=>{if(openNow()&&graph){canvasSize();drawEdges()}});
  window.addEventListener('beforeunload',e=>{if(dirty){e.preventDefault();e.returnValue=''}});
  refresh(true).catch(e=>{el('graph-mode-status').textContent=e.message});
  return {enabled:()=>enabled,open,refresh};
})();
