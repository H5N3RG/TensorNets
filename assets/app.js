let token=localStorage.tn||prompt('Token printed in the server terminal')||'';localStorage.tn=token;
const $=i=>document.getElementById(i),esc=s=>String(s??'').replace(/[&<>"']/g,c=>'&#'+c.charCodeAt(0)+';');
/* ui-perf-helpers-start */
function setHtmlIfChanged(el, html) {
  if (!el) return false;
  const next = String(html ?? '');
  if (el._lastHtml === next) return false;
  el._lastHtml = next;
  el.innerHTML = next;
  return true;
}
function curveBounds(cur) {
  let count = 0, maxX = 1, minY = Infinity, maxY = -Infinity;
  const names = Object.keys(cur || {});
  for (let i = 0; i < names.length; i++) {
    const pts = cur[names[i]];
    if (!Array.isArray(pts)) continue;
    for (let j = 0; j < pts.length; j++) {
      const p = pts[j];
      if (!p || p.length < 2) continue;
      const x = p[0], y = p[1];
      count++;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    }
  }
  if (!count) return { count: 0, maxX: 1, minY: 0, maxY: 1 };
  return { count, maxX, minY, maxY: maxY + 0.01 };
}
function downsampleCurve(pts, maxPoints) {
  if (!Array.isArray(pts) || pts.length <= maxPoints || maxPoints < 4) return pts || [];
  const out = [pts[0]];
  const innerCount = pts.length - 2;
  const buckets = Math.max(1, Math.floor((maxPoints - 2) / 2));
  const step = innerCount / buckets;
  for (let b = 0; b < buckets; b++) {
    const start = 1 + Math.floor(b * step);
    const end = Math.min(pts.length - 1, 1 + Math.floor((b + 1) * step));
    if (start >= end) continue;
    let minIdx = start, maxIdx = start;
    let minY = pts[start][1], maxY = pts[start][1];
    for (let k = start + 1; k < end; k++) {
      const y = pts[k][1];
      if (y < minY) { minY = y; minIdx = k; }
      if (y > maxY) { maxY = y; maxIdx = k; }
    }
    if (minIdx === maxIdx) {
      out.push(pts[minIdx]);
    } else if (minIdx < maxIdx) {
      out.push(pts[minIdx], pts[maxIdx]);
    } else {
      out.push(pts[maxIdx], pts[minIdx]);
    }
  }
  out.push(pts[pts.length - 1]);
  return out;
}
function curvesSignature(cur, width, height) {
  const names = Object.keys(cur || {});
  const parts = [String(width || 0), String(height || 0), String(names.length)];
  for (let i = 0; i < names.length; i++) {
    const n = names[i];
    const pts = cur[n];
    const len = Array.isArray(pts) ? pts.length : 0;
    const first = len ? pts[0] : null;
    const last = len ? pts[len - 1] : null;
    parts.push(n + ':' + len + ':' + (first ? first[0] + ',' + first[1] : '') + ':' + (last ? last[0] + ',' + last[1] : ''));
  }
  return parts.join('|');
}
const TOOL_RESULT_PREVIEW_LIMIT = 2000;
function formatToolResultPreview(tc, limit) {
  const cap = typeof limit === 'number' && limit > 0 ? limit : TOOL_RESULT_PREVIEW_LIMIT;
  if (!tc) return { preview: '', full: '', truncated: false, totalChars: 0 };
  if (tc.error) {
    const full = 'Error: ' + String(tc.error);
    return { preview: full, full, truncated: false, totalChars: full.length };
  }
  const raw = tc.result != null
    ? (typeof tc.result === 'string' ? tc.result : JSON.stringify(tc.result, null, 2))
    : String(tc.summary || '');
  if (raw.length <= cap) {
    return { preview: raw, full: raw, truncated: false, totalChars: raw.length };
  }
  return {
    preview: raw.slice(0, cap) + '\n… [truncated, ' + raw.length + ' chars total]',
    full: raw,
    truncated: true,
    totalChars: raw.length,
  };
}
function agentSessionSignature(sess, hasEnabledProvider) {
  if (!sess) return 'none|' + (hasEnabledProvider ? '1' : '0');
  const msgs = Array.isArray(sess.messages) ? sess.messages : [];
  const last = msgs.length ? msgs[msgs.length - 1] : null;
  const lastTcs = last && Array.isArray(last.tool_calls) ? last.tool_calls : [];
  const tcSig = lastTcs.map(tc => [
    tc.id || tc.name || '',
    tc.status || '',
    tc.duration_ms ?? '',
    tc.error ? 'E' : '',
    tc.result != null ? 'R' : '',
  ].join(':')).join(',');
  const pa = sess.pending_approval;
  const paSig = pa ? [pa.id || '', pa.tool || '', pa.command || ''].join(':') : '';
  return [
    sess.id || '',
    sess.status || '',
    sess.updated_at ?? '',
    sess.error || '',
    msgs.length,
    last ? (last.role || '') + ':' + String(last.content || '').length + ':' + tcSig : '',
    paSig,
    JSON.stringify(sess.job_wake || {}),
    msgs.length ? '' : (hasEnabledProvider ? '1' : '0'),
  ].join('|');
}
/* ui-perf-helpers-end */
/* markdown-renderer-start */
// Zero-dependency, XSS-safe Markdown renderer for assistant chat bubbles.
// All raw input is HTML-escaped before any Markdown transform runs, and the
// only tags emitted are the ones generated below.
function mdEscape(s){
  return String(s??'').replace(/[&<>"']/g,c=>'&#'+c.charCodeAt(0)+';');
}
function mdSafeUrl(url){
  // Input is already escaped; decode numeric entities to inspect the real scheme.
  const decoded=String(url).replace(/&#(\d+);/g,(_,n)=>String.fromCharCode(Number(n))).trim();
  if(!/^https?:\/\/[^\s]+$/i.test(decoded))return null;
  if(/[\u0000-\u001f\u007f]/.test(decoded))return null;
  return mdEscape(decoded);
}
function mdEmphasis(s){
  s=s.replace(/\*\*(?=\S)([\s\S]*?\S)\*\*/g,'<strong>$1</strong>');
  s=s.replace(/(^|[^_\w])__(?=\S)([\s\S]*?\S)__(?!_)/g,'$1<strong>$2</strong>');
  s=s.replace(/(^|[^*\w])\*(?=[^\s*])([^*\n]*?[^\s*]|[^\s*])\*(?!\*)/g,'$1<em>$2</em>');
  return s;
}
function mdInline(escaped){
  const codes=[];
  let s=escaped.replace(/\u0000/g,'');
  // Protect inline code spans first so their contents are never formatted.
  s=s.replace(/(`+)([\s\S]*?[^`])\1(?!`)/g,(m,ticks,code)=>{
    if(ticks.length>1&&code.startsWith('`'))return m;
    codes.push('<code class="md-code">'+code.replace(/^ (.*) $/,'$1')+'</code>');
    return '\u0000C'+(codes.length-1)+'\u0000';
  });
  // Links: only http(s) targets become anchors; anything else keeps the label only.
  s=s.replace(/!?\[([^\]\n]*)\]\(\s*(?:&lt;)?((?:[^\s()]|\([^\s()]*\))*?)(?:&gt;)?(?:\s+(?:&#34;[\s\S]*?&#34;|&#39;[\s\S]*?&#39;))?\s*\)/g,(m,label,url)=>{
    const safe=mdSafeUrl(url);
    const text=mdEmphasis(label);
    if(!safe)return text||mdEscape(m);
    return '<a href="'+safe+'" target="_blank" rel="noopener noreferrer">'+text+'</a>';
  });
  // Bare autolinks written as <https://...> (escaped form).
  s=s.replace(/&#60;(https?:\/\/[^\s]+?)&#62;/gi,(m,url)=>{
    const safe=mdSafeUrl(url);
    return safe?'<a href="'+safe+'" target="_blank" rel="noopener noreferrer">'+url+'</a>':m;
  });
  s=mdEmphasis(s);
  return s.replace(/\u0000C(\d+)\u0000/g,(_,i)=>codes[Number(i)]??'');
}
function mdSplitRow(line){
  let t=line.trim();
  if(t.startsWith('|'))t=t.slice(1);
  if(t.endsWith('|')&&!t.endsWith('\\|'))t=t.slice(0,-1);
  const cells=[];let cur='';
  for(let i=0;i<t.length;i++){
    const ch=t[i];
    if(ch==='\\'&&t[i+1]==='|'){cur+='|';i++;continue}
    if(ch==='`'){
      // Keep pipes inside inline code spans.
      const end=t.indexOf('`',i+1);
      if(end>i){cur+=t.slice(i,end+1);i=end;continue}
    }
    if(ch==='|'){cells.push(cur.trim());cur='';continue}
    cur+=ch;
  }
  cells.push(cur.trim());
  return cells;
}
function mdIsTableSep(line){
  if(!line||!line.includes('-')||!line.includes('|')&&!/^\s*:?-+:?\s*$/.test(line))return false;
  const cells=mdSplitRow(line);
  return cells.length>0&&cells.every(c=>/^:?-+:?$/.test(c));
}
function mdAlign(cell){
  const l=cell.startsWith(':'),r=cell.endsWith(':');
  return l&&r?' style="text-align:center"':r?' style="text-align:right"':l?' style="text-align:left"':'';
}
function renderMarkdown(text){
  const src=String(text??'').replace(/\r\n?/g,'\n').replace(/\u0000/g,'');
  const lines=src.split('\n');
  const out=[];
  let i=0;
  const isFence=l=>/^\s{0,3}(`{3,}|~{3,})/.test(l);
  const isHr=l=>/^\s{0,3}([-*_])(\s*\1){2,}\s*$/.test(l);
  const heading=l=>/^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$/.exec(l);
  const ulItem=l=>/^\s{0,3}[-*+]\s+(.*)$/.exec(l);
  const olItem=l=>/^\s{0,3}(\d{1,9})[.)]\s+(.*)$/.exec(l);
  const isTableStart=k=>k+1<lines.length&&lines[k].includes('|')&&mdIsTableSep(lines[k+1])&&mdSplitRow(lines[k]).length===mdSplitRow(lines[k+1]).length;
  const startsBlock=k=>{
    const l=lines[k];
    return !l.trim()||isFence(l)||isHr(l)||!!heading(l)||!!ulItem(l)||!!olItem(l)||/^\s{0,3}>/.test(l)||isTableStart(k);
  };
  while(i<lines.length){
    const line=lines[i];
    if(!line.trim()){i++;continue}
    const fence=/^\s{0,3}(`{3,}|~{3,})\s*([^\s`]*)/.exec(line);
    if(fence){
      const marker=fence[1][0],len=fence[1].length,lang=fence[2]||'';
      const buf=[];i++;
      const close=new RegExp('^\\s{0,3}'+(marker==='`'?'`':'~')+'{'+len+',}\\s*$');
      while(i<lines.length&&!close.test(lines[i])){buf.push(lines[i]);i++}
      if(i<lines.length)i++;
      const cls=lang?' class="language-'+mdEscape(lang.replace(/[^\w+#.-]/g,''))+'"':'';
      out.push('<pre class="md-pre"><code'+cls+'>'+mdEscape(buf.join('\n'))+'</code></pre>');
      continue;
    }
    if(isHr(line)){out.push('<hr class="md-hr">');i++;continue}
    const h=heading(line);
    if(h){
      const lvl=h[1].length;
      const tag=lvl<=1?'h3':lvl===2?'h4':'h5';
      out.push('<'+tag+' class="md-h">'+mdInline(mdEscape(h[2]))+'</'+tag+'>');
      i++;continue;
    }
    if(isTableStart(i)){
      const head=mdSplitRow(line),aligns=mdSplitRow(lines[i+1]).map(mdAlign);
      i+=2;
      const rows=[];
      while(i<lines.length&&lines[i].trim()&&lines[i].includes('|')&&!isFence(lines[i])){rows.push(mdSplitRow(lines[i]));i++}
      let html='<div class="md-table-wrap"><table class="md-table"><thead><tr>';
      head.forEach((c,k)=>{html+='<th'+(aligns[k]||'')+'>'+mdInline(mdEscape(c))+'</th>'});
      html+='</tr></thead><tbody>';
      for(const r of rows){
        html+='<tr>';
        for(let k=0;k<head.length;k++)html+='<td'+(aligns[k]||'')+'>'+mdInline(mdEscape(r[k]??''))+'</td>';
        html+='</tr>';
      }
      out.push(html+'</tbody></table></div>');
      continue;
    }
    if(/^\s{0,3}>/.test(line)){
      const buf=[];
      while(i<lines.length&&/^\s{0,3}>/.test(lines[i])){buf.push(lines[i].replace(/^\s{0,3}>\s?/,''));i++}
      out.push('<blockquote class="md-quote">'+renderMarkdown(buf.join('\n'))+'</blockquote>');
      continue;
    }
    const ul=ulItem(line),ol=olItem(line);
    if(ul||ol){
      const ordered=!ul;
      const start=ordered?Number(ol[1]):1;
      const items=[];
      const itemOf=l=>ordered?(ulItem(l)?null:olItem(l)):ulItem(l);
      while(i<lines.length){
        const m=itemOf(lines[i]);
        if(!m)break;
        let content=ordered?m[2]:m[1];
        i++;
        while(i<lines.length&&lines[i].trim()&&/^\s{2,}/.test(lines[i])&&!ulItem(lines[i])&&!olItem(lines[i])&&!isFence(lines[i])){
          content+='\n'+lines[i].trim();i++;
        }
        items.push('<li>'+content.split('\n').map(x=>mdInline(mdEscape(x))).join('<br>')+'</li>');
        if(i<lines.length&&!lines[i].trim()){
          let j=i;while(j<lines.length&&!lines[j].trim())j++;
          if(j===i+1&&j<lines.length&&itemOf(lines[j])){i=j;continue}
          break;
        }
      }
      const tag=ordered?'ol':'ul';
      out.push('<'+tag+' class="md-list"'+(ordered&&start!==1?' start="'+start+'"':'')+'>'+items.join('')+'</'+tag+'>');
      continue;
    }
    const buf=[line];i++;
    while(i<lines.length&&!startsBlock(i)){buf.push(lines[i]);i++}
    out.push('<p>'+buf.map(x=>mdInline(mdEscape(x.replace(/\s+$/,'')))).join('<br>')+'</p>');
  }
  // Keep literal handler-looking text inert and ensure the serialized HTML never
  // contains raw event-handler attributes such as onerror=.
  return out.join('\n').replace(/\bon([a-z]+)\s*=/gi,'on$1&#61;');
}
/* markdown-renderer-end */
let configLoaded=false,currentRemoteServer=null,lastState=null,lastRolesData=null,lastRadarData=null,ticking=false,inferRunning=false,modelKey="";
const drafts=new Map();
const dirtyForms=new Set();
function trackDirtyForm(formId){const f=$(formId);if(!f)return;const mark=()=>dirtyForms.add(formId);f.addEventListener('input',mark);f.addEventListener('change',mark);}
function isEditingForm(formId){if(dirtyForms.has(formId))return true;const f=$(formId);return Boolean(f&&document.activeElement&&f.contains(document.activeElement));}
function clearDirtyForm(formId){dirtyForms.delete(formId);}
['roles-form','network-form','checkpoint-upload-form','private-swarm-form','radar-fw-form','fed-config-form','remote-form'].forEach(trackDirtyForm);
const workerLabel=n=>n.replace(/ \(lokal\)$/, ' (local)');
const titles={instance:'Instance roles',overview:'Overview',training:'Training Configuration',workers:'Workers',network:'Network',federation:'Federation',data:'Training data',inference:'Inference',agent:'Agent'};
let userNavigated=false,initialRoleRouted=false;
function openNetDialog(kind,expandTokens=false){
  const id=kind==='firewall'?'dialog-firewall':'dialog-address';
  const dlg=$(id);
  if(!dlg)return;
  if(kind==='address'){
    loadConfig(false).catch(()=>{});
    loadFederation(false).catch(()=>{});
    if(expandTokens&&$('security-advanced-tokens'))$('security-advanced-tokens').open=true;
  } else if(kind==='firewall'){
    loadRadar(false).catch(()=>{});
  }
  if(typeof dlg.showModal==='function'){if(!dlg.open)dlg.showModal();}else{dlg.setAttribute('open','');}
}
function closeNetDialog(id){
  const dlg=$(id);
  if(!dlg)return;
  if(typeof dlg.close==='function'){if(dlg.open)dlg.close();}else{dlg.removeAttribute('open');}
}
function setNetTab(target){
  page('network');
  if(target==='firewall')openNetDialog('firewall');
  else if(target==='address'||target==='security'||target==='bind')openNetDialog('address');
}
function page(p) {
  if(p==='architecture')p='training'; // Legacy navigation alias, not a second editor.
  if(p==='federation') {
    page('network');
    return
  }
  if(!titles[p])return;
  document.querySelectorAll('.page').forEach(e=>e.hidden=e.id!=='page-'+p);
  document.querySelectorAll('nav button').forEach(e=>{if(e.dataset.page===p)e.setAttribute('aria-current','page');else e.removeAttribute('aria-current')});
  $('page-title').textContent=titles[p];
  if(p==='overview'&&lastState)draw(lastState.curves);
  if(p==='network') {
    loadRadar(true).catch(()=>{});
    loadConfig(false).catch(e=>{if($('network-info'))$('network-info').textContent=e.message});
    loadFederation(false).catch(e=>{if($('fed-config-msg'))$('fed-config-msg').textContent=e.message});
    loadBrokerIndex().catch(()=>{});
  }
if(p==='training')loadTraining().catch(e=>archStatus(e.message,true));
if(p==='data'){loadSamples().catch(()=>{});loadHfDataPanel().catch(()=>{});loadCorpusBuilds().catch(()=>{});}if(p==='instance')loadRoles().catch(e=>$('role-message').textContent=e.message);if(p==='agent')loadAgentConfig().catch(e=>$('ac-msg').textContent=e.message);
  if(p==='inference')loadInferenceCatalog(true).catch(()=>{});
  requestAnimationFrame(refreshVisibleTileGrids)
}
document.addEventListener('click',e=>{
  const closeBtn=e.target.closest('[data-close-dialog]');
  if(closeBtn){closeNetDialog(closeBtn.dataset.closeDialog);return}
  const dlgBtn=e.target.closest('[data-net-dialog]');
  if(dlgBtn){userNavigated=true;if($('page-network').hidden)page('network');openNetDialog(dlgBtn.dataset.netDialog,dlgBtn.dataset.expandTokens==='1');return}
  const jump=e.target.closest('[data-net-tab-jump]');
  if(jump){userNavigated=true;setNetTab(jump.dataset.netTabJump);return}
  const el=e.target.closest('[data-page]');
  if(el){userNavigated=true;page(el.dataset.page)}
});
['dialog-firewall','dialog-address'].forEach(id=>{const d=$(id);if(d)d.addEventListener('click',e=>{if(e.target===d)closeNetDialog(id);});});
async function api(path,body,method) {
  const m=method||(body===undefined?'GET':'POST');
  const r=await fetch(path,{method:m,headers:{'X-Token':token},body:body===undefined?undefined:JSON.stringify(body)});
  const j=await r.json();
  if(!r.ok) {
    if(r.status===403)delete localStorage.tn;
    throw Error(j.error||'HTTP '+r.status)
  }
  return j
}
$('login').onclick=()=>{const t=prompt('Token printed during setup',token);if(t!==null){token=t;localStorage.tn=t;configLoaded=false;dirtyForms.clear();tick()}};
function updateRoleFields() {
  const active=$('role-worker').checked;
  $('role-target').disabled=!active;
  $('role-device').disabled=!active;
  if(!$('role-coordinator').checked&&active&&$('role-target').value==='local')$('role-target').value='remote'
}
$('role-coordinator').onchange=updateRoleFields;$('role-worker').onchange=updateRoleFields;
function ensureOption(sel,value){if(value&&![...sel.options].some(o=>o.value===value)){const o=document.createElement('option');o.value=value;o.textContent=value;sel.appendChild(o)}}
function hardwareLine(c) {
  if(!c)return'';
  const mem=[c.vram_gb!=null?`VRAM ${c.vram_gb} GB`:null,c.ram_gb!=null?`RAM ${c.ram_gb} GB`:null].filter(Boolean).join(' · ');
  return `This coordinator: ${String(c.backend||'?').toUpperCase()} · ${c.device_name||c.device||'?'}${mem?' · '+mem:''} · precision ${(c.precision_supported||[]).join('/')||'fp32'} · torch ${c.torch_version||'?'}`
}
async function loadRoles(force=false) {
  const c=await api('/api/roles'),r=c.roles,w=c.worker_runtime,hw=c.hardware||{};
  lastRolesData=c;
  if(c.instance) {
    if($('instance-id-pill'))$('instance-id-pill').textContent=c.instance.id||'instance';
  }
  if(force||!isEditingForm('roles-form')) {
    if(c.instance&&$('instance-name'))$('instance-name').value=c.instance.name||'';
    $('role-coordinator').checked=r.coordinator;
    $('role-worker').checked=r.worker;
    $('role-broker').checked=!!r.broker;
    $('role-target').value=r.target;
    ensureOption($('role-device'),r.device);
    $('role-device').value=r.device;
    if(hw.precision) $('role-precision').value=hw.precision;
    if(hw.merge_device) {
      ensureOption($('role-merge-device'),hw.merge_device);
      $('role-merge-device').value=hw.merge_device;
    }
    updateRoleFields();
  }
  $('coordinator-hardware').textContent=hardwareLine(c.capabilities);
  $('role-summary').textContent=[r.coordinator?'Coordinator':null,r.worker?'Worker':null,r.broker?'Broker':null].filter(Boolean).join(' + ')||'Panel only';
  $('runtime-state').textContent='Worker process: '+({running:'running',draining:'finishing current job before switching',waiting_pair:'waiting for connection',disabled:'disabled',starting:'starting',error:'Startup error'}[w.phase]||w.phase)+(w.target?' · '+w.target:'');
  if($('remote-coordinator-link-card'))$('remote-coordinator-link-card').hidden=!r.worker||r.target!=='remote';
  if(force||!isEditingForm('remote-form')) {
    if($('remote-address'))$('remote-address').value=c.remote_address||'';
  }
  currentRemoteServer=c.remote_server;
  if($('remote-status'))$('remote-status').textContent=c.remote_server?'Saved connection: '+c.remote_server:c.remote_address?'Configured target: '+c.remote_address:'No coordinator selected';
  if($('own-address'))$('own-address').textContent='This instance: '+location.host;
}
$('roles-form').onsubmit=async e=> {
  e.preventDefault();
  try {
    await api('/api/roles',{instance_name:$('instance-name')?$('instance-name').value.trim():'',coordinator:$('role-coordinator').checked,worker:$('role-worker').checked,broker:$('role-broker').checked,target:$('role-target').value,device:$('role-device').value,precision:$('role-precision').value,merge_device:$('role-merge-device').value});
    clearDirtyForm('roles-form');
    $('role-message').textContent='Applied';
    await loadRoles(true);
    tick()
  }
  catch(e) {
    $('role-message').textContent=e.message
  }
};
$('remote-form').onsubmit=async e=> {
  e.preventDefault();
  const tok=$('remote-token').value,address=$('remote-address').value.trim();
  if(!tok&&currentRemoteServer!=='http://'+address) {
    $('remote-message').textContent='Enter the coordinator cluster token to join for the first time.';
    return
  }
  $('remote-message').textContent='Connecting …';
  try {
    await api('/api/remote',{address,token:tok});
    $('remote-token').value='';
    clearDirtyForm('remote-form');
    await loadRoles(true);
    await loadRadar(false).catch(()=>{});
    $('remote-message').textContent='Registration confirmed.'
  }
  catch(e) {
    $('remote-message').textContent=e.message;
    $('remote-token').value=''
  }
};
async function loadConfig(force=false) {
  const c=await api('/api/config'),n=c.network;
  configLoaded=true;
  if(force||!isEditingForm('network-form')) {
    $('bind-host').value=n.bind_host;
    $('port').value=n.port;
    $('advertise-host').value=n.advertise_host;
    $('wan-ip').value=n.wan_ip;
  }
  if($('checkpoint-upload-limit')&&(force||!isEditingForm('checkpoint-upload-form'))) {
    $('checkpoint-upload-limit').value=Number(n.checkpoint_upload_limit_bytes??8000000000)/1000000;
  }
  if($('private-swarm')&&(force||!isEditingForm('private-swarm-form'))) $('private-swarm').checked=!!n.private_swarm;
  if($('private-swarm-package')) $('private-swarm-package').textContent=c.swarm_package_available?'BitTorrent package installed':'BitTorrent package not installed; HTTP/source fallback only.';
  $('network-info').textContent=`LAN: ${c.local_ip} · Tailscale: ${c.tailnet_ip||'not detected'} · Active bind: ${c.active.bind_host}:${c.active.port}${c.restart_required?' · Restart required':''}`;
  $('server-pill').textContent=c.active.bind_host+':'+c.active.port;
  $('join').textContent=`TN_TOKEN=<Token> python node.py http://${n.advertise_host}:${n.port}`;
}
$('network-form').onsubmit=async e=> {
  e.preventDefault();
  try {
    await api('/api/config',{bind_host:$('bind-host').value.trim(),port:Number($('port').value),advertise_host:$('advertise-host').value.trim(),wan_ip:$('wan-ip').value.trim()});
    clearDirtyForm('network-form');
    $('config-status').textContent='Saved';
    await loadConfig(true)
  }
  catch(e) {
    $('config-status').textContent=e.message
  }
};
$('checkpoint-upload-form').onsubmit=async e=> {
  e.preventDefault();
  try {
    const raw=$('checkpoint-upload-limit').value.trim();
    const bytes=Math.round(Number(raw)*1000000);
    if(!raw||!Number.isSafeInteger(bytes)||bytes<1000000||bytes>64000000000) {
      throw Error('Checkpoint upload limit must be between 1 and 64000 MB.');
    }
    await api('/api/config',{checkpoint_upload_limit_bytes:bytes});
    clearDirtyForm('checkpoint-upload-form');
    $('checkpoint-upload-status').textContent='Saved · active now';
    await loadConfig(true);
  }
  catch(e) {
    $('checkpoint-upload-status').textContent=e.message;
  }
};
$('private-swarm-form').onsubmit=async e=> {
  e.preventDefault();
  try {
    await api('/api/config',{private_swarm:$('private-swarm').checked});
    clearDirtyForm('private-swarm-form');
    $('private-swarm-status').textContent='Saved';
    await loadConfig(true);
  } catch(e) { $('private-swarm-status').textContent=e.message; }
};
$('upload-corpus').onclick=async()=> {
  if(hfPanelState.dirty){$('sample-status').textContent='Save or discard data configuration before uploading.';return;}
  const f=$('corpus-file').files[0];
  if(!f)return alert('Select a file');
  if(lastState?.corpus_ready&&!confirm('Replace existing corpus?'))return;
  try {
    const r=await fetch('/api/corpus-upload'+(lastState?.corpus_ready?'?replace=yes':''),{method:'POST',headers:{'X-Token':token,'X-Filename':encodeURIComponent(f.name)},body:f});
    const j=await r.json();
    if(!r.ok)throw Error(j.error);
    $('corpus-file').value='';
    if(j.upload_id&&$('sample-status'))$('sample-status').textContent=`Corpus uploaded (${Number(j.bytes||0).toLocaleString('en-US')} bytes, ${j.upload_id}).`;
    await loadHfDataPanel(true);tick()
  }
  catch(e) {
    alert(e.message)
  }
};
function stepsOverride() {
  const el=$('steps-override');
  const raw=el?el.value.trim():'';
  if(!raw)return null;
  const v=Number(raw);
  if(!Number.isInteger(v)||v<1||v>500000)throw Error('Steps override must be an integer between 1 and 500,000');
  return v
}
function renderRunControls(s){
  const select=$('run-worker');
  if(!select)return;
  const previous=select.value;
  const workers=Object.entries(s.nodes||{}).filter(([,v])=>v.online&&v.enabled&&v.slot!==null&&!v.busy&&!v.corpus_busy);
  // Use registered names to identify queued work (not a worker-supplied label).
  const available=workers.filter(([n])=>!s.queued[n]);
  setHtmlIfChanged(select,available.length?available.map(([n,v])=>`<option value="${esc(n)}">${esc(workerLabel(n))} · slot ${esc(v.slot)}</option>`).join(''):'<option value="">No eligible worker</option>');
  if(available.some(([n])=>n===previous))select.value=previous;
  const active=!!(s.roles?.coordinator&&s.corpus_ready&&!s.merge_running&&s.pipeline?.status!=='running');
  for(const btn of document.querySelectorAll('[data-training-stage]')){
    const stage=btn.dataset.trainingStage;
    btn.disabled=!active||!select.value||(stage==='expert'&&!s.files.includes('trunk'));
  }
  $('merge').disabled=!active||!s.files.includes('trunk')||Object.keys(s.queued).length>0||Object.values(s.nodes).some(v=>v.busy);
  $('run-context').textContent=(s.run_id?'Active run: '+s.run_id:'No active run')+(s.corpus_ready?' · Data ready':' · Configure training data first')+(s.run_id&&recipeAppliesToNextRun?' · Updated recipe applies to the next new run.':'');
}
async function start(type,node) {
  const status=$('run-status');
  try {
    if((typeof trainingDirty!=='undefined'&&trainingDirty)||(typeof archStudio!=='undefined'&&archStudio.busy))
      throw Error('Apply or discard your training configuration changes before launching a job.');
    if(hfPanelState.dirty)throw Error('Save or discard your data configuration changes before launching a job.');
    const body={type};
    if(type!=='merge'){
      if(!node)throw Error('Select an available worker.');
      body.node=node;
      const steps=stepsOverride();
      if(steps!==null)body.steps=steps;
      if($('resume-active-run').checked)body.resume=true;
    }
    const result=await api('/api/start',body);
    status.textContent='Submitted '+type+(result.run_id?' · '+result.run_id:'')+'.';
    tick()
  }catch(e){status.textContent=e.message}
}
$('merge').onclick=()=>start('merge');
$('run-worker').onchange=()=>{if(lastState)renderRunControls(lastState)};
document.querySelectorAll('[data-training-stage]').forEach(btn=>btn.onclick=()=>start(btn.dataset.trainingStage,$('run-worker').value));
$('nodes').onchange=e=> {
  const row=e.target.closest('.worker');
  if(!row)return;
  drafts.set(row.dataset.name,{slot:row.querySelector('select').value===''?null:Number(row.querySelector('select').value),enabled:row.querySelector('input').checked})
};
$('nodes').onclick=async e=> {
  const d=e.target.dataset;
  if(d.save!==undefined) {
    const row=e.target.closest('.worker'),name=row.dataset.name,p=drafts.get(name)||{slot:row.querySelector('select').value===''?null:Number(row.querySelector('select').value),enabled:row.querySelector('input').checked
  };
  try {
    await api('/api/worker',{name,...p});
    drafts.delete(name);
    tick()
  }
  catch(e) {
    alert(e.message)
  }
}
};
let inferChatHistory = [];
let inferOpenaiModels = [];
let inferFederatedModels = [];
let inferCatalog = [];

function inferParams() {
  return {
    temperature: Number($('infer-temp').value),
    max_tokens: Number($('infer-length').value),
    top_k: Number($('infer-topk').value),
    seed: Number($('infer-seed').value),
    system: ($('infer-system').value || '').trim(),
  };
}

function inferGenerationOptions(params) {
  const {temperature, max_tokens, top_k, seed} = params;
  return {temperature, max_tokens, top_k, seed};
}

function selectedInferModel() {
  return inferCatalog.find(m => m.id === $('infer-model').value);
}

function shellQuote(value) {
  return "'" + String(value).replaceAll("'", "'\"'\"'") + "'";
}

function updateInferConfigSummary() {
  const p = inferParams();
  const model = selectedInferModel();
  const shortModel = model?.variant || 'No model';
  $('infer-cfg-pill').textContent = shortModel + ' · T=' + p.temperature.toFixed(1) + ' · max ' + p.max_tokens;
  $('infer-temp-val').textContent = p.temperature.toFixed(1);
  $('infer-length-val').textContent = String(p.max_tokens);
  const remote = model?.source === 'federated';
  const endpoint = remote ? model.base_url + '/chat/completions' : window.location.origin + '/v1/chat/completions';
  $('infer-api-url').textContent = endpoint;
  $('infer-api-note').textContent = remote
    ? 'Discovered remote Coordinator. Connect directly using its own token. The local playground and local token are not forwarded.'
    : 'Connect an OpenAI-compatible client (Open WebUI, curl, Python SDK) to this Coordinator using its server token.';
  $('infer-api-curl').textContent = [
    'curl -s ' + shellQuote(endpoint) + ' \\',
    '  -H "Authorization: Bearer $' + (remote ? 'REMOTE_TENSORNETS_TOKEN' : 'TENSORNETS_TOKEN') + '" \\',
    '  -H "Content-Type: application/json" \\',
    '  -d ' + shellQuote(JSON.stringify({
      model: model?.apiModel || 'tensornets:merged',
      messages: [
        ...(p.system ? [{ role: 'system', content: p.system }] : []),
        { role: 'user', content: 'Once upon a time' }
      ],
      ...inferGenerationOptions(p),
    }))
  ].join('\n');
}

// Active variants and the historical /v1 catalogue share one selection list.
// The active alias is never duplicated beside its run-qualified model ID.
function buildInferCatalog(s) {
  const selectedRun = $('infer-run-select').value || 'active';
  const activeRun = s?.run_id;
  const items = [];
  const seen = new Set();
  const add = m => {
    if (!m.id || seen.has(m.id)) return;
    seen.add(m.id);
    items.push(m);
  };

  if (selectedRun === 'active' || selectedRun === 'all' || selectedRun === activeRun) {
    for (const m of s?.inference_models || []) {
      const qualified = activeRun ? activeRun + ':' + m.id : 'tensornets:' + m.id;
      const shape = s?.training?.model;
      add({
        id: qualified,
        apiModel: qualified,
        label: (m.label || m.id) + ' · active',
        run_id: activeRun || 'active',
        variant: m.id,
        source: 'local',
        arch: shape ? shape.d_model + 'd · ' + shape.n_layers + 'L · ' + (s.training.experts || []).length + ' exp' : 'Local run',
      });
    }
  }

  for (const m of inferOpenaiModels) {
    // /v1/models advertises an alias and a concrete ID for each active model.
    // Use the concrete ID only, including when there is currently no active run.
    if (!m.run_id || m.id !== m.run_id + ':' + m.variant) continue;
    if (selectedRun === 'active' && m.run_id !== activeRun) continue;
    if (selectedRun !== 'active' && selectedRun !== 'all' && m.run_id !== selectedRun) continue;
    add({
      id: m.id,
      apiModel: m.id,
      label: m.variant + ' (' + m.run_id + ')',
      run_id: m.run_id,
      variant: m.variant,
      source: 'checkpoint',
      arch: m.arch_hash ? ('arch ' + String(m.arch_hash).slice(0, 8)) : 'Saved checkpoint',
    });
  }

  for (const m of inferFederatedModels) add(m);
  return items;
}

function readFederatedCatalog(response) {
  const entries = [];
  for (const net of Array.isArray(response?.networks) ? response.networks : []) {
    let endpoint;
    try {
      const url = new URL(net.base_url);
      if (!['http:', 'https:'].includes(url.protocol) || url.username || url.password || url.search || url.hash) continue;
      endpoint = url.href.replace(/\/+$/, '');
      if (!endpoint.endsWith('/v1') || endpoint === window.location.origin + '/v1') continue;
    } catch { continue; }
    for (const model of Array.isArray(net.models) ? net.models : []) {
      const modelId = typeof model === 'string' ? model : model?.id;
      if (!modelId || typeof modelId !== 'string') continue;
      entries.push({
        id: 'remote:' + JSON.stringify([net.network_id || endpoint, modelId]),
        apiModel: modelId,
        label: modelId + ' · ' + (net.network_name || net.network_id || endpoint) + ' (remote)',
        run_id: model?.run_id || '',
        variant: model?.variant || modelId,
        source: 'federated',
        arch: net.network_name || net.network_id || endpoint,
        base_url: endpoint,
      });
    }
  }
  return entries;
}

async function loadInferenceCatalog(silent) {
  try {
    const [mRes, fRes] = await Promise.all([
      api('/v1/models').catch(() => ({ data: [] })),
      api('/api/federation/inference/models').catch(() => ({ networks: [] })),
    ]);
    inferOpenaiModels = Array.isArray(mRes.data) ? mRes.data : [];
    inferFederatedModels = readFederatedCatalog(fRes);
    if (lastState) modelControls(lastState);
  } catch (e) {
    if (!silent) $('infer-status').textContent = e.message;
  }
}

function updateInferSelection(s) {
  const allowed = !!s?.roles?.coordinator && !s.merge_running;
  const localModels = s?.inference_models || [];
  const has = id => localModels.some(m => m.id === id);
  const model = selectedInferModel();
  const remote = model?.source === 'federated';
  $('infer-model').disabled = inferRunning || !inferCatalog.length;
  $('infer-run-select').disabled = inferRunning;
  $('infer-button').disabled = inferRunning || !model || remote || !allowed;
  $('compare-button').disabled = inferRunning || !allowed || !has('trunk') || !has('merged');
  $('download-model').disabled = !allowed || !has('merged');
  $('infer-play-pill').textContent = inferRunning ? 'Generating…' : (remote ? 'Remote API only' : (model ? (allowed ? 'Ready' : 'Coordinator busy') : 'No model'));
  $('infer-model-info').textContent = !model ? 'No model in this view. Check saved runs or train a run.' :
    (remote ? model.label + ' · ' + model.base_url + ' · use the API example below.' :
      model.label + ' · run ' + model.run_id + ' · ' + model.arch);
  updateInferConfigSummary();
}

function modelControls(s) {
  const runs = s.runs || [];
  const runSel = $('infer-run-select');
  const prevRun = runSel.value || 'active';
  const runOpts = ['<option value="active">Active run' + (s.run_id ? ' (' + esc(s.run_id) + ')' : '') + '</option>'];
  if (runs.length) runOpts.push('<option value="all">All saved runs (' + runs.length + ')</option>');
  for (const r of runs) {
    const rid = r.run_id || '';
    if (!rid) continue;
    runOpts.push('<option value="' + esc(rid) + '">' + esc(rid) + (r.arch_summary ? ' · ' + esc(r.arch_summary) : '') + '</option>');
  }
  const runKey = runOpts.join('');
  if (runSel.dataset.optKey !== runKey) {
    runSel.innerHTML = runKey;
    runSel.dataset.optKey = runKey;
    if (Array.from(runSel.options).some(o => o.value === prevRun)) runSel.value = prevRun;
  }

  inferCatalog = buildInferCatalog(s);
  const key = JSON.stringify(inferCatalog.map(m => [m.id, m.label]));
  const selector = $('infer-model');
  if (key !== modelKey) {
    const previous = selector.value;
    selector.innerHTML = inferCatalog.map(m => '<option value="' + esc(m.id) + '">' + esc(m.label) + '</option>').join('') || '<option value="">No model available</option>';
    if (inferCatalog.some(m => m.id === previous)) selector.value = previous;
    modelKey = key;
  }
  updateInferSelection(s);
}

function renderInferChat() {
  const box = $('infer-chat-messages');
  if (!inferChatHistory.length) {
    box.innerHTML = '<div class="infer-empty-state">'
      + '<h3>Inference Playground</h3>'
      + '<p class="small">Send a prompt to test your trained TensorNets model interactively. Select a model above, and adjust generation settings in the Configuration card.</p>'
      + '<div class="infer-quick-chips">'
      + '<button type="button" class="infer-chip" data-infer-prompt="Once upon a time ">Once upon a time</button>'
      + '<button type="button" class="infer-chip" data-infer-prompt="The future of distributed AI is ">Distributed AI</button>'
      + '<button type="button" class="infer-chip" data-infer-prompt="def hello_world():\n    ">Code continuation</button>'
      + '</div></div>';
    return;
  }

  box.replaceChildren();
  for (const entry of inferChatHistory) {
    const div = document.createElement('div');
    div.className = 'infer-msg ' + (entry.role === 'user' ? 'user' : (entry.role === 'error' ? 'error' : 'assistant'));

    if (entry.role !== 'user') {
      const head = document.createElement('div');
      head.className = 'infer-msg-head';
      const badge = document.createElement('span');
      badge.className = 'infer-model-badge';
      badge.textContent = entry.modelLabel || entry.model || (entry.role === 'error' ? 'Error' : 'Assistant');
      head.appendChild(badge);

      if (entry.role === 'assistant') {
        const copyBtn = document.createElement('button');
        copyBtn.type = 'button';
        copyBtn.className = 'subtle infer-copy-btn';
        copyBtn.textContent = 'Copy';
        copyBtn.onclick = async () => {
          try {
            await navigator.clipboard.writeText(entry.content || '');
            copyBtn.textContent = 'Copied';
            setTimeout(() => { copyBtn.textContent = 'Copy'; }, 1200);
          } catch {
            copyBtn.textContent = 'Failed';
          }
        };
        head.appendChild(copyBtn);
      }
      div.appendChild(head);
    }

    const body = document.createElement('div');
    if (entry.role === 'assistant') {
      body.className = 'md-body';
      body.innerHTML = renderMarkdown(entry.content || '');
    } else {
      body.textContent = entry.content || '';
    }
    div.appendChild(body);

    if (entry.meta) {
      const meta = document.createElement('div');
      meta.className = 'infer-msg-meta';
      meta.textContent = entry.meta;
      div.appendChild(meta);
    }
    box.appendChild(div);
  }
  box.scrollTop = box.scrollHeight;
}

async function runInference(models) {
  if (inferRunning) return;
  const promptText = ($('infer-prompt').value || '').trim();
  if (!promptText) {
    $('infer-form').reportValidity();
    return;
  }
  const targets = (models || []).filter(Boolean);
  if (!targets.length) {
    $('infer-status').textContent = 'Select a trained model first.';
    return;
  }

  inferRunning = true;
  if (lastState) modelControls(lastState);
  $('infer-status').textContent = 'Generating …';

  inferChatHistory.push({ role: 'user', content: promptText });
  $('infer-prompt').value = '';
  renderInferChat();

  const p = inferParams();
  const isCompare = targets.length > 1;

  try {
    for (const id of targets) {
      const t0 = performance.now();
      const label = inferCatalog.find(m => m.apiModel === id)?.label || id;
      let replyText = '';
      let metaText = '';

      if (isCompare) {
        const r = await api('/api/infer', {
          prompt: promptText,
          model: id,
          ...inferGenerationOptions(p),
        });
        const sec = Number(r.seconds) || Math.max(0.001, (performance.now() - t0) / 1000);
        const generated = r.generated_tokens ?? r.generated_bytes;
        const speed = (generated / sec).toFixed(1);
        replyText = r.continuation || '';
        metaText = generated + ' tokens · ' + sec.toFixed(2) + ' s (' + speed + ' tok/s) · seed ' + r.seed
          + (r.expert_slots && r.expert_slots.length ? ' · experts ' + r.expert_slots.join(', ') : '')
          + (r.prompt_truncated ? ' · prompt truncated to ' + r.context_bytes + ' B' : '');
      } else {
        const msgs = [];
        if (p.system) msgs.push({ role: 'system', content: p.system });
        for (const h of inferChatHistory) {
          if (h.role === 'user' || h.role === 'assistant') {
            msgs.push({ role: h.role, content: h.content });
          }
        }
        const r = await api('/v1/chat/completions', {
          model: id,
          messages: msgs,
          ...inferGenerationOptions(p),
        });
        const sec = Math.max(0.001, (performance.now() - t0) / 1000);
        const choice = r.choices && r.choices[0];
        replyText = (choice && choice.message && choice.message.content) || '';
        const ct = r.usage ? Number(r.usage.completion_tokens || 0) : replyText.length;
        const tps = (ct / sec).toFixed(1);
        metaText = ct + ' tokens · ' + sec.toFixed(2) + ' s (' + tps + ' tok/s) · T=' + p.temperature + ' · seed ' + p.seed;
      }

      inferChatHistory.push({ role: 'assistant', model: id, modelLabel: label, content: replyText, meta: metaText });
      renderInferChat();
    }
    $('infer-status').textContent = 'Done.';
  } catch (e) {
    inferChatHistory.push({ role: 'error', modelLabel: 'Inference error', content: e.message || String(e) });
    renderInferChat();
    $('infer-status').textContent = e.message || String(e);
  } finally {
    inferRunning = false;
    if (lastState) modelControls(lastState);
  }
}

function submitInference() {
  const model = selectedInferModel();
  if (!model || model.source === 'federated' || $('infer-button').disabled) return;
  runInference([model.apiModel]);
}

$('infer-form').onsubmit = e => {
  e.preventDefault();
  submitInference();
};
$('compare-button').onclick = () => runInference(['trunk', 'merged']);
$('infer-prompt').addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    submitInference();
  }
});
$('infer-chat-clear').onclick = () => {
  inferChatHistory = [];
  renderInferChat();
  $('infer-status').textContent = 'Chat cleared.';
};
$('infer-chat-messages').addEventListener('click', e => {
  const chip = e.target.closest('[data-infer-prompt]');
  if (!chip) return;
  $('infer-prompt').value = chip.dataset.inferPrompt;
  $('infer-prompt').focus();
});
$('infer-model').onchange = () => updateInferSelection(lastState);
$('infer-run-select').onchange = () => {
  modelKey = '';
  if (lastState) modelControls(lastState);
};
$('infer-models-refresh').onclick = () => loadInferenceCatalog(false);

$('infer-temp-range').oninput = () => {
  $('infer-temp').value = $('infer-temp-range').value;
  updateInferConfigSummary();
};
$('infer-temp').oninput = () => {
  $('infer-temp-range').value = $('infer-temp').value;
  updateInferConfigSummary();
};
$('infer-length-range').oninput = () => {
  $('infer-length').value = $('infer-length-range').value;
  updateInferConfigSummary();
};
$('infer-length').oninput = () => {
  $('infer-length-range').value = $('infer-length').value;
  updateInferConfigSummary();
};
['infer-topk', 'infer-seed', 'infer-system'].forEach(id => {
  $(id).oninput = () => updateInferConfigSummary();
});
$('infer-seed-rand').onclick = () => {
  $('infer-seed').value = String(Math.floor(Math.random() * 1000000));
  updateInferConfigSummary();
};
$('infer-cfg-reset').onclick = () => {
  $('infer-temp').value = '0.8';
  $('infer-temp-range').value = '0.8';
  $('infer-length').value = '128';
  $('infer-length-range').value = '128';
  $('infer-topk').value = '40';
  $('infer-seed').value = '42';
  $('infer-system').value = '';
  updateInferConfigSummary();
};
$('infer-api-copy').onclick = async () => {
  try {
    await navigator.clipboard.writeText($('infer-api-curl').textContent || '');
    $('infer-api-copy').textContent = 'Copied';
    setTimeout(() => { $('infer-api-copy').textContent = 'Copy curl'; }, 1200);
  } catch {
    $('infer-api-copy').textContent = 'Failed';
  }
};
$('download-model').onclick = async () => {
  try {
    const r = await fetch('/api/model', { headers: { 'X-Token': token } });
    if (!r.ok) throw Error((await r.json()).error);
    const url = URL.createObjectURL(await r.blob()), a = document.createElement('a');
    a.href = url;
    a.download = 'tensornets-merged.safetensors';
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  } catch (e) {
    $('infer-status').textContent = e.message;
  }
};
renderInferChat();
updateInferConfigSummary();
let logOpen=false,logPaused=false,logBusy=false,logEpoch='',logCursor=0,logEntries=[],logDropped=0;
function logVisible(e){
  const level=$('log-filter').value,cat=$('log-category').value,query=$('log-search').value.toLowerCase().trim();
  return (level==='all'||e.level===level)&&(cat==='all'||(e.category||'system')===cat)&&
    (!query||[e.source,e.message,e.code,e.run_id,e.job_id,JSON.stringify(e.details||{})].join(' ').toLowerCase().includes(query))
}
function formatLogDetails(e){
  return Object.entries(e.details||{}).map(([k,v])=>{
    if(v===null||v===undefined)return '';
    if(k==='bytes_s')return 'rate='+Number(v/1e6).toFixed(2)+' MB/s';
    if(k==='bytes_done'||k==='bytes_total'||k==='peer_bytes')return k+'='+Number(v).toLocaleString('en-GB')+' B';
    if(k==='eta_s'||k==='elapsed_s')return k.replace('_s','')+'='+v+' s';
    return k+'='+v;
  }).filter(Boolean).join(' · ')
}
function syncLogRuns(){
  const select=$('log-run'),selected=select.value;
  const ids=(Array.isArray(lastState?.runs)?lastState.runs:[]).map(r=>r.run_id).filter(Boolean);
  if(lastState?.run_id&&!ids.includes(lastState.run_id))ids.unshift(lastState.run_id);
  if(selected&&!ids.includes(selected))ids.unshift(selected);
  const old=Array.from(select.options).map(o=>o.value);
  if(JSON.stringify(old)===JSON.stringify(['',...ids]))return;
  select.replaceChildren(new Option('Live stream',''),...ids.map(id=>new Option(id,id)));
  select.value=selected;
}
function buildLogRow(e) {
  const row=document.createElement('div');
  row.className='log-line '+e.level;
  for(const [cls,t] of [['clock',new Date(e.time).toLocaleTimeString('en-GB',{hour12:false})+' '],['level',e.level.padEnd(5,' ')+' '],['source','['+workerLabel(e.source)+'] '],['category',e.category&&e.category!=='system'?'['+e.category+'] ':''],['message',e.message]]) {
    const span=document.createElement('span');
    span.className=cls;
    span.textContent=t;
    row.append(span);
  }
  const details=formatLogDetails(e);
  if(e.code||details){const extra=document.createElement('div');extra.className='log-details';extra.textContent=[e.code,e.job_id,details].filter(Boolean).join(' · ');row.append(extra)}
  return row;
}
function redrawLog() {
  const body=$('log-body'),scroll=$('log-scroll').checked,previous=body.scrollTop;
  const frag=document.createDocumentFragment();
  if(logDropped) {
    const w=document.createElement('p');
    w.textContent=`… ${logDropped} older events no longer in the buffer …`;
    w.className='log-line WARN log-dropped-banner';
    frag.append(w);
  }
  for(const e of logEntries) {
    if(logVisible(e))frag.append(buildLogRow(e));
  }
  body.replaceChildren();
  if(frag.childNodes.length)body.append(frag);
  else body.textContent='No events yet.';
  body.scrollTop=scroll?body.scrollHeight:previous;
}
function appendLogEvents(events) {
  const body=$('log-body'),scroll=$('log-scroll').checked,previous=body.scrollTop;
  const visible=events.filter(logVisible);
  if(!visible.length)return;
  if(body.childNodes.length===1&&body.firstChild.nodeType===3)body.replaceChildren();
  const frag=document.createDocumentFragment();
  for(const e of visible)frag.append(buildLogRow(e));
  body.append(frag);
  const maxDom=5000+(logDropped?1:0);
  while(body.children.length>maxDom) {
    const first=body.firstElementChild;
    if(first&&first.classList.contains('log-dropped-banner')) {
      if(first.nextElementSibling)first.nextElementSibling.remove();
      else break;
    } else if(first) {
      first.remove();
    } else break;
  }
  body.scrollTop=scroll?body.scrollHeight:previous;
}
async function readLog() {
  if(!logOpen||logPaused||logBusy||document.hidden)return;
  logBusy=true;
  try {
    syncLogRuns();
    const run=$('log-run').value;
    const data=await api(run?'/api/logs?run_id='+encodeURIComponent(run)+'&limit=5000':'/api/logs?after='+logCursor+'&epoch='+encodeURIComponent(logEpoch));
    if(run!==$('log-run').value)return;
    if(run){const archive=data.events||[];if(archive.length!==logEntries.length||archive.at(-1)?.time!==logEntries.at(-1)?.time){logEntries=archive;logDropped=0;redrawLog();}$('log-state').textContent='Run archive · '+logEntries.length+' events';return}
    const epochChanged=logEpoch!==data.epoch;
    if(epochChanged) {
      logEntries=[];
      logDropped=0;
      logCursor=0;
    }
    logEpoch=data.epoch;
    const prevDropped=logDropped;
    logDropped+=data.dropped||0;
    logEntries.push(...data.events);
    if(logEntries.length>5000)logEntries.splice(0,logEntries.length-5000);
    logCursor=data.cursor;
    if(epochChanged||data.reset||logDropped!==prevDropped)redrawLog();
    else if(data.events.length)appendLogEvents(data.events);
    $('log-state').textContent='Live · '+logEntries.length+' events · '+new Date().toLocaleTimeString('en-GB')
  }
  catch(e) {
    $('log-state').textContent='Connection: '+e.message
  }
  finally {
    logBusy=false
  }
}
function setLog(open) {
  logOpen=open;
  document.body.classList.toggle('console-open',open);
  $('log-toggle').setAttribute('aria-expanded',String(open));
  $('log-drawer').setAttribute('aria-hidden',String(!open));
  syncWorkspaceDrawers(open?'log':null);
  if(open) {
    $('log-close').focus();
    readLog()
  }
  else {
    $('log-toggle').focus();
    $('log-state').textContent='Console closed'
  }
}
$('log-toggle').onclick=()=>setLog(!logOpen);
$('log-close').onclick=()=>setLog(false);
$('log-filter').onchange=redrawLog;
$('log-category').onchange=redrawLog;
$('log-search').oninput=redrawLog;
$('log-run').onchange=()=>{logEntries=[];logCursor=0;logEpoch='';logDropped=0;redrawLog();readLog()};
$('log-pause').onclick=()=> {
  logPaused=!logPaused;
  $('log-pause').textContent=logPaused?'Resume':'Pause';
  $('log-state').textContent=logPaused?'Display paused – training continues':'Live';
  if(!logPaused)readLog()
};
$('log-clear').onclick=()=> {
  logEntries=[];
  logDropped=0;
  redrawLog()
};
$('log-save').onclick=()=> {
  const text=logEntries.filter(logVisible).map(e=>`${e.time} ${e.level} [${workerLabel(e.source)}] [${e.category||'system'}] ${e.message} ${formatLogDetails(e)}`).join('\n');
  const url=URL.createObjectURL(new Blob([text],{type:'text/plain;charset=utf-8'})),a=document.createElement('a');
  a.href=url;
  a.download='tensornets-log.txt';
  a.click();
  setTimeout(()=>URL.revokeObjectURL(url),1000)
};
$('log-json').onclick=async()=>{
  try{
    const run=$('log-run').value;
    const entries=run?(await api('/api/logs?run_id='+encodeURIComponent(run))).events:logEntries;
    const content=entries.map(e=>JSON.stringify(e)).join('\n')+'\n';
    const url=URL.createObjectURL(new Blob([content],{type:'application/x-ndjson'})),a=document.createElement('a');
    a.href=url;a.download='tensornets-'+(run||'live')+'.jsonl';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
  }catch(e){$('log-state').textContent='Export: '+e.message}
};
setInterval(readLog,1500);
function draw(cur) {
  const cv=$('c');
  if(!cv||cv.offsetParent===null)return;
  const w=cv.width||800,h=cv.height||240;
  const sig=curvesSignature(cur,w,h);
  if(cv._lastCurveSig===sig)return;
  cv._lastCurveSig=sig;
  const x=cv.getContext('2d'),names=Object.keys(cur||{});
  x.clearRect(0,0,w,h);
  const bounds=curveBounds(cur);
  if(!bounds.count) {
    setHtmlIfChanged($('leg'),'No measurements yet. Train the trunk first.');
    return;
  }
  const X=bounds.maxX,lo=bounds.minY,hi=bounds.maxY;
  const span=hi-lo||0.01;
  const maxPts=Math.max(w*2,400);
  const cols=['#19a36a','#d29a35','#3b7dd8','#b4519a','#d45a4a','#7a8a84'];
  for(let i=0;i<names.length;i++) {
    const n=names[i],pts=downsampleCurve(cur[n],maxPts);
    if(!pts.length)continue;
    x.strokeStyle=cols[i%6];
    x.lineWidth=2.5;
    x.beginPath();
    for(let k=0;k<pts.length;k++) {
      const p=pts[k];
      const px=10+(w-20)*p[0]/X;
      const py=(h-15)-(h-30)*(p[1]-lo)/span;
      if(k)x.lineTo(px,py);else x.moveTo(px,py);
    }
    x.stroke();
  }
  setHtmlIfChanged($('leg'),names.map((n,i)=>`<span style="color:${cols[i%6]};margin-right:12px">${esc(n)}: ${cur[n].at(-1)?.[1]}</span>`).join(''));
}
function render(s) {
  modelControls(s);
  const list=Object.entries(s.nodes);
  $('status').textContent=s.result.status;
  $('connection-dot').classList.add('online');
  const activeRoleNames=[s.roles?.coordinator?'Coordinator':null,s.roles?.worker?'Worker':null,s.roles?.broker?'Broker':null].filter(Boolean);
  $('connection-status').textContent=(activeRoleNames.length?activeRoleNames.join(' + '):'Instance')+' reachable';
  const roleBanner=$('role-mode-banner');
  if(roleBanner) {
    const isCoord=Boolean(s.roles?.coordinator);
    const wasHidden=roleBanner.hidden;
    roleBanner.hidden=isCoord;
    if(!isCoord) {
      const modeLabel=activeRoleNames.length?activeRoleNames.join(' + ')+' mode':'Panel-only mode';
      $('role-mode-title').textContent=modeLabel;
      const netBtn=$('role-mode-net-btn');
      if(s.roles?.worker&&!s.roles?.broker) {
        $('role-mode-desc').textContent='Coordinator training controls are disabled on this instance. Connect to a remote coordinator under Network → Outgoing connections.';
        if(netBtn){netBtn.dataset.page='network';netBtn.textContent='Open Network';}
      } else if(s.roles?.broker&&!s.roles?.worker) {
        $('role-mode-desc').textContent='Coordinator training controls are disabled on this instance. Manage federation networks and broker settings under Network.';
        if(netBtn){netBtn.dataset.page='network';netBtn.textContent='Open Network';}
      } else if(s.roles?.worker&&s.roles?.broker) {
        $('role-mode-desc').textContent='Coordinator training controls are disabled on this instance. Manage outgoing connections and broker federation under Network.';
        if(netBtn){netBtn.dataset.page='network';netBtn.textContent='Open Network';}
      } else {
        $('role-mode-desc').textContent='Coordinator training controls are disabled on this instance. Enable a role under Instance roles.';
        if(netBtn){netBtn.dataset.page='network';netBtn.textContent='Open Network';}
      }
      if(!initialRoleRouted&&!userNavigated) {
        initialRoleRouted=true;
        if(s.roles?.broker&&!s.roles?.worker){page('network');}
        else{page('instance');}
      }
    } else if(!wasHidden) {
      requestAnimationFrame(refreshVisibleTileGrids);
    }
    if(wasHidden!==roleBanner.hidden) requestAnimationFrame(refreshVisibleTileGrids);
  }
  const localData=s.roles?.coordinator&&(s.training?.data_provider||'local')==='local';
  if($('upload-corpus'))$('upload-corpus').disabled=!localData;
  if($('load-sample'))$('load-sample').disabled=!localData||!!(samplesInfo&&!samplesInfo.samples?.[0]?.usable);
  $('metric-online').textContent=list.filter(([,v])=>v.online).length;
  $('metric-total').textContent=list.length+' registered';
  $('metric-selected').textContent=list.filter(([,v])=>v.enabled).length;
  $('metric-jobs').textContent=Object.keys(s.queued).length+list.filter(([,v])=>v.busy||v.corpus_busy).length+(s.merge_running?1:0);
  $('metric-corpus').textContent=s.corpus_ready?'Ready':'Missing';
  $('corpus-info').textContent=s.corpus_ready?'Training data ready':'No training corpus yet. Upload a UTF-8 text file larger than 20 KB or switch to Hugging Face Hub.';
  $('worker-count').textContent=list.length+' workers';
  renderRunControls(s);
  renderArchitecture(s);
  trainingFromState(s);
  draw(s.curves);
setHtmlIfChanged($('quick-workers'),list.map(([n,v])=>`<div style="display:flex;justify-content:space-between;border-top:1px solid var(--line);padding:10px 0"><b>${esc(workerLabel(n))}</b><span class="pill ${v.online?'good':(v.radar_approved?'warn':'')}">${v.online?'Online':(v.radar_approved?'Approved · awaiting poll':'Offline')} · ${esc(v.capabilities?.backend?String(v.capabilities.backend).toUpperCase():(v.device||'–'))}</span></div>`).join('')||'No workers yet. Remote workers appear here automatically after registration.');
if(!$('nodes').contains(document.activeElement)||document.activeElement.tagName==='BUTTON')setHtmlIfChanged($('nodes'),list.map(([n,v])=>{const pref=drafts.get(n)||v;const busy=Boolean(v.busy||v.corpus_busy||s.queued[n]);const srcLabel=v.local_worker?'Local · Coordinator':(v.radar_approved?(v.endpoint?'Radar approved · '+v.endpoint:'Radar approved'):(v.endpoint||'Manually connected'));return `<article class="worker" data-name="${esc(n)}"><div><h3>${esc(workerLabel(n))}</h3><div class="small muted">${esc(srcLabel)} · ${esc(v.device||'–')}</div><div class="worker-hw">${workerHardware(v)}</div><span class="pill ${v.online?'good':(v.radar_approved?'warn':'')}">${v.online?'Online':(v.radar_approved?'Approved · awaiting poll':'Offline')}</span> <span class="pill ${busy?'warn':''}">${busy?esc(workerPhase(v)):v.enabled?'Enabled':'Disabled'}</span>${v.error?`<p class="error small">${esc(v.error)}</p>`:''}</div><div class="controls"><select aria-label="Expert slot" ${(v.busy||v.corpus_busy)?'disabled':''}><option value="" ${pref.slot===null?'selected':''}>No slot</option>${slotOptions(s,pref.slot)}</select><label><input type="checkbox" ${pref.enabled?'checked':''} ${(v.busy||v.corpus_busy)?'disabled':''}> Enable</label><button data-save="1" ${(v.busy||v.corpus_busy)?'disabled':''}>Save</button></div></article>`}).join('')||'<div class="empty">No workers yet. Enable the worker role on another machine and connect it to this coordinator.</div>');
const r=s.result;
setHtmlIfChanged($('res'),(r.gate||[]).map(g=>`<div>Expert ${g.slot}: ${g.ohne.toFixed(3)} without, ${g.mit.toFixed(3)} with, <b>${g.ok?'accepted':'rejected'}</b></div>`).join('')+['stamm','merged','baseline'].filter(k=>r[k]!==undefined).map(k=>`<div><b>${{stamm:'Trunk only',merged:'Merged',baseline:'Centrally trained baseline'}[k]}:</b> ${r[k].toFixed(3)}</div>`).join('')||'Available after merging.');
  const onlineCount=list.filter(([,v])=>v.online).length;
  $('overview-workers-pill').textContent=onlineCount+'/'+list.length+' online';
  $('overview-workers-pill').className='pill '+(onlineCount>0?'good':'');
  const curveNames=Object.keys(s.curves||{}).filter(k=>(s.curves[k]||[]).length);
  const lastCurve=curveNames.length?s.curves[curveNames[0]].at(-1):null;
  $('overview-loss-pill').textContent=lastCurve?(curveNames[0]+' '+lastCurve[1]):'No curves';
  const hasRes=Boolean((r.gate&&r.gate.length)||r.merged!==undefined||r.stamm!==undefined||r.baseline!==undefined);
  $('overview-res-pill').textContent=r.merged!==undefined?('Merged '+r.merged.toFixed(3)):(hasRes?'Ready':'Pending');
  $('overview-res-pill').className='pill '+(hasRes?'good':'');
}
function workerPhase(v){
  if(v.corpus_busy){const c=v.corpus_busy;return 'Corpus · '+(c.phase||'assigned').replaceAll('_',' ')+(c.download_total?' · '+Math.min(100,Math.round(100*(c.downloaded_bytes||0)/c.download_total))+'%':'')}
  const job=v.busy;
  if(!job||!job.phase)return 'Busy';
  const labels={train_start:'Training',optimizer_cpu_start:'Copying optimizer',optimizer_cpu_done:'Optimizer ready',weights_cpu_start:'Copying weights',weights_cpu_done:'Weights ready',serialize_start:'Serializing checkpoint',serialize_done:'Checkpoint ready',upload_start:'Uploading checkpoint',upload_sent:'Uploading checkpoint',upload_ack:'Checkpoint accepted',shard_start:'Preparing dataset',shard_ready:'Dataset ready',http_download_start:'Downloading artifact',peer_download_start:'Peer download',peer_progress:'Peer download'};
  const d=job.phase_details||{},p=d.bytes_total>0&&d.bytes_done!=null?' · '+Math.min(100,Math.round(100*d.bytes_done/d.bytes_total))+'%':'';
  return (labels[job.phase]||job.phase.replaceAll('_',' '))+p
}
function workerHardware(v){const c=v&&v.capabilities;if(!c)return `<span class="small muted">Hardware: ${esc(v&&v.device||'not reported')}</span>`;
const mem=[c.vram_gb!=null?`VRAM ${esc(c.vram_gb)} GB`:null,c.ram_gb!=null?`RAM ${esc(c.ram_gb)} GB`:null].filter(Boolean).join(' · ');
return `<span class="pill hw-backend" title="Backend">${esc(String(c.backend||'?').toUpperCase())}</span> <span class="small">${esc(c.device_name||c.device||'')}</span>${mem?` <span class="small muted">· ${mem}</span>`:''}${(c.precision_supported||[]).length?` <span class="small muted">· ${esc(c.precision_supported.join('/'))}</span>`:''}`}
// ---- Applied training state and starter corpus ----
let schema=null,presetsList=[],trainingSaved=null,trainingRecipe=null,trainingDirty=false,trainingLoading=false,draftPreset=null,samplesInfo=null;
let recipeAppliesToNextRun=false;
const clone=o=>JSON.parse(JSON.stringify(o));
function slotOptions(s,selected) {
  const ex=(s.training&&s.training.experts)||(trainingSaved&&trainingSaved.training.experts)||[];
  return ex.map((e,i)=>`<option value="${i}" ${selected===i?'selected':''}>${i} · ${esc(e.name)} · width ${esc(e.width)}</option>`).join('')
}
function renderArchitecture(s){const ex=(s.training&&s.training.experts)||[];const n=ex.length;const g=$('arch-experts');
const parts=['trunk',...ex.map((_,i)=>'expert'+i)];
$('trunk').classList.toggle('done',s.files.includes('trunk'));
$('model-count').textContent=parts.filter(f=>s.files.includes(f)).length+'/'+(n+1)+' weights';
$('arch-diagram').setAttribute('aria-label','Trunk and '+n+' expert'+(n===1?'':'s'));
const maxW=Math.max(1,...ex.map(e=>e.width));const key=JSON.stringify(ex);
if(g.dataset.key!==key){g.dataset.key=key;const fs=n>8?8:11;
g.innerHTML=ex.map((e,i)=>{const x=n===1?200:36+328*i/(n-1);const y=n>1&&i%2===1?44:30;const sw=(3+17*e.width/maxW).toFixed(1);
const cx=(200+x)/2;const d=Math.abs(x-200)<1?`M200 112V${y+8}`:`M200 112Q${cx.toFixed(1)} 66 ${x.toFixed(1)} ${y+8}`;
const label=n>6?`${i}`:`${i} · ${esc(e.name)}`;
return `<path id="expert${i}" class="br" stroke-width="${sw}" d="${d}"><title>Slot ${i} · ${esc(e.name)} · width ${esc(e.width)}</title></path><text x="${x.toFixed(1)}" y="${y-8}" fill="currentColor" font-size="${fs}" text-anchor="middle">${label}</text>`+(n>6?'':`<text x="${x.toFixed(1)}" y="${y+2}" fill="currentColor" font-size="9" text-anchor="middle" opacity=".7">width ${esc(e.width)}</text>`)}).join('')}
ex.forEach((_,i)=>{const el=$('expert'+i);if(el)el.classList.toggle('done',s.files.includes('expert'+i))});
if(s.training) {
  const m=s.training.model;
  $('arch-summary').textContent=`Preset ${s.training.preset} · d_model ${m.d_model} · ${m.n_layers} layers · ${n} expert${n===1?'':'s'} · arch ${String(s.arch_hash||'').slice(0,12)}`
}
}
function trainingSpec(t){
  return structuralSpec({schema_version:1,backend:'tns-native',topology:'trunk-expert',model:clone(t.model||{}),tokenizer:clone(t.tokenizer||{}),experts:clone(t.experts||[])})
}
function recipeFromTraining(t){
  const hyperparameters=clone(t.hyperparameters||{});
  // Dataset ownership: an architecture or training preset cannot replace split.
  delete hyperparameters.train_val_split;
  return {hyperparameters,model:{grad_checkpointing:!!t.model?.grad_checkpointing}}
}
function trainingFingerprint(t){return JSON.stringify([trainingSpec(t),recipeFromTraining(t),t.preset])}
function renderTrainingSavedSummary(){
  const t=trainingSaved?.training;
  $('training-saved-hash').textContent=trainingSaved?.arch_hash?.slice(0,12)||'–';
  const binding=t?.tokenizer?.path?' · Tokenizer file selected':' · Automatic tokenizer';
  $('training-data-summary').textContent=t?('Data: '+(t.data_provider==='huggingface'?'Remote datasets':(t.corpus?.source||'Local'))+binding+(lastState?(lastState.corpus_ready?' · Ready':' · Not ready'):'')):'Loading data binding…';
  $('training-dirty').hidden=!trainingDirty;
}
function trainingFromState(s){
  if(!s.training)return;
  const previous=trainingSaved?.training;
  const modified=!previous||trainingFingerprint(previous)!==trainingFingerprint(s.training);
  trainingSaved={training:clone(s.training),arch_hash:s.arch_hash};
  renderTrainingSavedSummary();
  if(modified&&archStudio.draft&&!trainingDirty&&!trainingLoading&&!archStudio.busy)loadTraining().catch(()=>{});
}
function fieldByKey(k){return schema?.fields?.find(f=>f.key===k)}
function recipePath(key){return key.replace(/^training\./,'')}
function trainingInputFor(f,value,shortLabel){
  const id='tf-'+f.key.replace(/\./g,'-'),title=esc(f.help||'');
  let ctl;
  if(f.type==='boolean')ctl=`<input id="${id}" data-key="${esc(f.key)}" type="checkbox" ${value?'checked':''}>`;
  else if(f.type==='choice')ctl=`<select id="${id}" data-key="${esc(f.key)}">${f.choices.map(c=>`<option value="${esc(c)}" ${c===value?'selected':''}>${esc(c)}</option>`).join('')}</select>`;
  else{
    const attrs=[f.min!==undefined?`min="${f.min}"`:'',f.max!==undefined?`max="${f.max}"`:''].join(' ');
    ctl=`<input id="${id}" data-key="${esc(f.key)}" type="number" ${attrs} step="${f.type==='integer'?'1':'any'}" value="${value==null?'':esc(value)}" ${f.nullable?'placeholder="auto"':'required'}>`;
  }
  return `<label class="field" title="${title}">${esc(shortLabel||f.label)}${ctl}<span class="small muted">${title}</span></label>`
}
function renderRecipe(){
  if(!schema||!trainingRecipe)return;
  const fields=(schema.fields||[]).filter(f=>(f.section==='hyperparameters'&&f.key!=='training.hyperparameters.train_val_split')||f.key==='training.model.grad_checkpointing');
  const stages=['trunk','expert','router','baseline'];
  const stageKeys=new Set();
  $('training-stage-fields').innerHTML=stages.map(stage=>{
    const row=['steps','lr','batch_size'].map(key=>{
      const f=fieldByKey('training.hyperparameters.'+key+'.'+stage);
      if(!f)return '';
      stageKeys.add(f.key);return trainingInputFor(f,archGet(trainingRecipe,recipePath(f.key)),{steps:'Steps',lr:'Learning rate',batch_size:'Batch size'}[key])
    }).join('');
    return `<fieldset class="training-stage"><legend>${stage[0].toUpperCase()+stage.slice(1)}</legend><div class="arch-field-grid">${row}</div></fieldset>`
  }).join('');
  $('training-hyper').innerHTML=fields.filter(f=>!stageKeys.has(f.key)).map(f=>trainingInputFor(f,archGet(trainingRecipe,recipePath(f.key)))).join('');
  archRenderButtons()
}
function renderPresets(){
  const sel=$('training-preset'),selection=draftPreset||'';
  sel.replaceChildren(new Option('Select a preset…',''));
  for(const p of presetsList){
    const option=new Option(p.name+(p.valid?'':' (invalid)'),p.name);
    option.disabled=!p.valid;sel.append(option);
  }
  sel.value=selection;
  const preset=presetsList.find(p=>p.name===selection);
  $('training-preset-info').textContent=preset?.description||'A preset fills the architecture and learning parameters in the draft; data and hardware settings stay unchanged.';
}
function markTrainingDirty(){
  trainingDirty=true;renderTrainingSavedSummary();if(archStudio.analysis)$('arch-draft-pill').textContent='Analyzed draft';archRenderButtons();
}
$('training-recipe').onsubmit=e=>e.preventDefault();
$('training-recipe').addEventListener('input',e=>{
  const el=e.target,f=fieldByKey(el.dataset.key);if(!f||!trainingRecipe)return;
  const value=el.type==='checkbox'?el.checked:el.value.trim()===''?(f.nullable?null:NaN):Number(el.value);
  archSet(trainingRecipe,recipePath(f.key),value);markTrainingDirty();
});
$('training-preset').onchange=()=>{
  const preset=presetsList.find(p=>p.name===$('training-preset').value&&p.valid&&p.training);
  if(!preset){renderPresets();return}
  if(trainingDirty&&!confirm('Replace the unapplied architecture and training parameters with '+preset.name+'?')){renderPresets();return}
  archRun(async()=>{
    const spec=trainingSpec(preset.training);
    const detail=await archRequest('validate',{spec});
    draftPreset=preset.name;trainingRecipe=recipeFromTraining(preset.training);renderRecipe();
    archStudio.selected=null;archStudio.revision=null;$('arch-save-id').value='';
    markTrainingDirty();archAcceptAnalysis(detail,{apply:true,dirty:false});archRenderRegistry();renderPresets();
    archStatus('Loaded '+preset.name+' into the draft. Apply to confirm.')
  })
};
async function loadTraining(force=false,discard=false){
  if(trainingLoading||archStudio.busy)return;
  trainingLoading=true;archStudio.busy=true;archRenderButtons();
  try{
    if(!schema||force)schema=await api('/api/schema');
    const [current,presets]=await Promise.all([api('/api/training'),api('/api/presets')]);
    trainingSaved={training:clone(current.training),arch_hash:current.arch_hash};recipeAppliesToNextRun=!!current.recipe_applies_to_next_run;presetsList=presets.presets||[];
    if(!archStudio.registry||force)await archRefreshList();
    // Never discard a dirty draft because the user navigated, the data panel saved,
    // or a background refresh noticed a changed server configuration.
    if(discard||!trainingDirty||!trainingRecipe){
      trainingRecipe=recipeFromTraining(current.training);trainingDirty=false;draftPreset=null;
      archStudio.selected=null;archStudio.revision=null;$('arch-save-id').value='';
      const detail=await archRequest('validate',{spec:trainingSpec(current.training)});
      archAcceptAnalysis(detail,{apply:true,dirty:false});archRenderRegistry();renderRecipe();
      archStatus(discard?'Draft discarded. Loaded active configuration.':'Training configuration loaded.');
    }
    renderPresets();renderTrainingSavedSummary();
  }finally{trainingLoading=false;archStudio.busy=false;archRenderButtons()}
}
async function loadSamples(){samplesInfo=await api('/api/samples');const sm=(samplesInfo.samples||[])[0];
$('sample-info').textContent=sm?`Starter corpus: ${sm.file} · ${sm.bytes.toLocaleString('en-US')} bytes · ${sm.license}. ${sm.description}`:'No bundled sample corpus found.';
$('load-sample').disabled=!sm||!sm.usable||(lastState?.training?.data_provider||'local')!=='local'}
$('load-sample').onclick=async()=>{if(hfPanelState.dirty){$('sample-status').textContent='Save or discard data configuration before loading a sample.';return;}const sm=samplesInfo?.samples?.[0];const replace=!!lastState?.corpus_ready;if(replace&&!confirm('Replace existing corpus with the starter corpus?'))return;
try {
  const r=await api('/api/corpus/sample'+(replace?'?replace=yes':''),{id:sm?sm.id:'starter_corpus',replace});
  $('sample-status').textContent=`Starter corpus loaded (${r.bytes.toLocaleString('en-US')} bytes).`;
  await loadHfDataPanel(true);tick()
}
catch(e) {
  $('sample-status').textContent=e.message
}
};


let bidxData=null,bidxLoading=false;
function brokerIndexVisible(){const pg=$('page-network'),card=$('bidx-card');return !!pg&&!pg.hidden&&(!card||card.classList.contains('is-expanded'))&&!document.hidden}
function bidxTime(ts){const n=Number(ts);if(!n)return '–';const d=new Date(n*1000),age=Math.max(0,Math.round(Date.now()/1000-n));const rel=age<60?age+' s ago':(age<3600?Math.round(age/60)+' min ago':Math.round(age/3600)+' h ago');return d.toLocaleString()+' ('+rel+')'}
function bidxHardware(n){const h=n.hardware||{},parts=[];const b=(h.backends||[]).map(x=>String(x).toUpperCase());if(b.length)parts.push(b.join('/'));if(h.total_vram_gb)parts.push(h.total_vram_gb+' GB VRAM');if(h.total_ram_gb)parts.push(h.total_ram_gb+' GB RAM');if((h.precisions||[]).length)parts.push((h.precisions||[]).join(', '));return parts.join(' · ')||'–'}
function bidxRunsText(n){return (n.runs||[]).map(r=>[r.label,r.run_id,r.status,r.model_size,r.slots_occupied+'/'+r.slots_total].join(' ')).join(' ')}
function bidxRunsHtml(n){const runs=n.runs||[];if(!runs.length)return '<span class="muted">No open or running runs</span>';return runs.map(r=>'<div class="bidx-run"><span class="pill '+(r.status==='running'?'warn':'')+'">'+esc(r.status)+'</span> <b>'+esc(r.label||'Run')+'</b> <span class="small muted">'+esc(r.run_id)+'</span><div class="small">'+esc(r.model_size||'unknown')+' · slots '+esc(r.slots_occupied??0)+' occupied / '+esc(r.slots_free??0)+' free ('+esc(r.slots_total??0)+' total)</div></div>').join('')}
function renderBrokerIndex(){
  const d=bidxData;if(!d)return;
  const st=d.state||'unreachable',idx=d.index||{},nets=idx.networks||[],sum=idx.summary||{};
  const pill=$('bidx-state-pill'),msg=$('bidx-state'),box=$('bidx-table');
  pill.className='pill '+(st==='ok'?'good':(st==='empty'?'':'warn'));
  pill.textContent={ok:'Broker reachable',empty:'Broker reachable · empty',no_broker:'No broker configured',unreachable:'Broker unreachable'}[st]||st;
  const reason=d.reason||'';
  if(st==='no_broker'||st==='unreachable'){
    const titleMap={
      coordinator_off:'Coordinator role disabled',
      approval_pending:'Broker approval pending',
      no_credentials:'Broker credentials required',
      disconnected:'Broker disconnected',
      remote_broker_disabled:'Remote Broker role disabled',
      unreachable:'Broker unreachable',
      no_broker:'No Broker connected'
    };
    const title=titleMap[reason]||(st==='no_broker'?'No Broker connected':'Broker unreachable');
    const btns=[];
    if(reason==='coordinator_off'){
      btns.push('<button type="button" class="primary" data-bidx-fix="enable-coordinator">Enable Coordinator role</button>');
      btns.push('<button type="button" class="subtle" data-page="instance">Open Instance roles</button>');
    } else if(reason==='disconnected'&&d.can_activate_broker){
      btns.push('<button type="button" class="primary" data-bidx-fix="activate-broker">Activate Broker</button>');
    } else if(reason==='approval_pending'){
      btns.push('<button type="button" class="primary" data-bidx-fix="poll-pending">Check approval now</button>');
    } else if(reason==='no_credentials'){
      btns.push('<button type="button" class="primary" data-bidx-fix="focus-broker-connect">Connect Broker</button>');
      btns.push('<button type="button" class="subtle" data-net-dialog="address" data-expand-tokens="1">Token setup</button>');
    } else if(st==='unreachable'){
      btns.push('<button type="button" class="primary" data-bidx-fix="retry">Retry</button>');
    } else {
      btns.push('<button type="button" class="primary" data-bidx-fix="focus-broker-connect">Connect a Broker</button>');
    }
    msg.textContent=d.message||title;
    setHtmlIfChanged(box,'<div class="bidx-empty"><b>'+esc(title)+'</b><div class="small muted" style="margin-top:4px">'+esc(d.message||'')+'</div><div class="bidx-fix-actions">'+btns.join('')+'</div></div>');
    return;
  }
  if(st==='empty'||!nets.length){msg.textContent=d.message||'The Broker index is empty.';setHtmlIfChanged(box,'<div class="bidx-empty"><b>Index is empty</b><div class="small muted">The Broker is reachable, but no networks are registered yet.</div></div>');return}
  const q=($('bidx-search').value||'').trim().toLowerCase();
  const rows=nets.filter(n=>!q||[n.network_name,n.status,bidxHardware(n),bidxRunsText(n),String(n.worker_count??'')].join(' ').toLowerCase().includes(q));
  msg.textContent=(sum.online_networks??0)+' online / '+(sum.total_networks??nets.length)+' networks · '+(sum.total_workers??0)+' online workers'+(d.source==='local_broker'?' · served by this instance\'s Broker':'')+(q?' · '+rows.length+' matching "'+q+'"':'');
  if(!rows.length){setHtmlIfChanged(box,'<div class="bidx-empty muted">No networks match your search.</div>');return}
  setHtmlIfChanged(box,'<table class="bidx-table"><thead><tr><th>Network</th><th>Status</th><th>Last seen</th><th>Workers</th><th>Hardware</th><th>Open / running runs</th></tr></thead><tbody>'+rows.map(n=>'<tr><td><b>'+esc(n.network_name)+'</b></td><td><span class="pill '+(n.online?'good':'warn')+'">'+esc(n.online?'online':'offline')+'</span></td><td class="small">'+esc(bidxTime(n.last_seen))+'</td><td>'+esc(n.online_workers??0)+' online / '+esc(n.worker_count??0)+'</td><td class="small">'+esc(bidxHardware(n))+'</td><td>'+bidxRunsHtml(n)+'</td></tr>').join('')+'</tbody></table>')
}
async function loadBrokerIndex(){
  if(bidxLoading)return;
  bidxLoading=true;
  try{
    bidxData=await api('/api/federation/index');
  }catch(e){
    bidxData={state:'unreachable',message:'Could not load the Broker index from this Coordinator: '+e.message,index:{networks:[]}}
  }finally{bidxLoading=false}
  renderBrokerIndex();
  $('bidx-updated').textContent='Updated '+new Date().toLocaleTimeString()
}
$('bidx-refresh').onclick=()=>loadBrokerIndex();
$('bidx-search').oninput=()=>renderBrokerIndex();
$('bidx-table').addEventListener('click',async e=>{
  const fixBtn=e.target.closest('[data-bidx-fix]');
  if(!fixBtn)return;
  const act=fixBtn.dataset.bidxFix;
  try{
    if(act==='retry'){await loadBrokerIndex();return;}
    if(act==='focus-broker-connect'){if($('broker-connect-target'))$('broker-connect-target').focus();return;}
    if(act==='enable-coordinator'){
      const cur=lastRolesData||(await api('/api/roles'));
      const r=cur.roles||{},hw=cur.hardware||{};
      await api('/api/roles',{instance_name:(cur.instance&&cur.instance.name)||'',coordinator:true,worker:!!r.worker,broker:!!r.broker,target:r.target||'local',device:r.device||'auto',precision:hw.precision||'auto',merge_device:hw.merge_device||'auto'});
      await loadRoles(true);
      await loadBrokerIndex();
      await loadFederation(true).catch(()=>{});
      return;
    }
    if(act==='activate-broker'){
      const rd=lastRadarData||(await loadRadar(false));
      const conns=(rd&&rd.connections)||[];
      const cand=conns.find(c=>c.role==='broker'&&c.can_activate)||conns.find(c=>c.role==='broker');
      if(cand){
        const res=await api('/api/connections/activate',{url:cand.url,role:'broker'});
        if(res.state)renderRadar(res.state);
        await loadFederation(true).catch(()=>{});
        await loadBrokerIndex();
      } else if($('broker-connect-target')) {
        $('broker-connect-target').focus();
      }
      return;
    }
    if(act==='poll-pending'){
      const rd=lastRadarData||(await loadRadar(false));
      const pend=((rd&&rd.outbound)||[]).find(l=>l.status==='pending');
      if(pend){
        const res=await api('/api/radar/outbound/'+encodeURIComponent(pend.key)+'/poll',{});
        if(res.state)renderRadar(res.state);
      }
      await loadFederation(true).catch(()=>{});
      await loadBrokerIndex();
    }
  }catch(err){$('bidx-state').textContent=err.message}
});
document.addEventListener('visibilitychange',()=>{
  if(document.hidden){
    clearTimeout(agentPollTimer);
    agentPollTimer=null;
    return;
  }
  tick().catch(()=>{});
  if(logOpen&&!logPaused)readLog().catch(()=>{});
  if(agentOpen&&agentSessionId)pollAgentSession().catch(()=>{});
  if(brokerIndexVisible())loadBrokerIndex().catch(()=>{});
});
async function loadFederation(force){
const d=await api('/api/federation/status'),bc=d.broker_config||{},cl=d.client||{};
if(force||!isEditingForm('fed-config-form')){
$('fed-network-name').value=bc.network_name||'';
$('fed-share-capacity').checked=bc.share_capacity!==false;
$('fed-max-leases').value=bc.max_concurrent_leases??2;
$('fed-auto-accept').checked=!!bc.auto_accept_leases;
}
$('fed-reg-pill').textContent=cl.registered?'Registered ('+cl.network_id+')':(cl.configured?'Active':'Standalone');
$('fed-client-status').textContent=cl.registered?('Connected to '+cl.broker_url+' · Network '+cl.network_name+' ('+cl.network_id+')'+(cl.last_error?' · Last error: '+cl.last_error:'')):(cl.last_error?'Last error: '+cl.last_error:(cl.configured?('Active Broker: '+cl.broker_url+' (awaiting registration)'):'Not connected to a Broker.'));
$('fed-broker-card').hidden=!d.broker_role_enabled;
if($('fed-broker-token-box'))$('fed-broker-token-box').hidden=!d.broker_role_enabled;
if(d.broker_role_enabled){
if($('fed-broker-token'))$('fed-broker-token').value=d.broker_token||'';
const bn=d.broker_networks||{networks:[],aggregate:{}};
const agg=bn.aggregate||{};
$('fed-broker-summary').textContent=(agg.online_networks||0)+' online / '+(agg.total_networks||0)+' networks · '+(agg.online_workers||0)+' workers · '+(agg.total_vram_gb||0)+' GB VRAM';
setHtmlIfChanged($('fed-networks-list'),(bn.networks||[]).length?'<table style="width:100%;border-collapse:collapse;font-size:13px"><thead><tr><th align="left">Network</th><th align="left">Status</th><th align="left">Workers</th><th align="left">Backends</th><th align="left">VRAM / RAM</th><th align="left">Leases</th></tr></thead><tbody>'+bn.networks.map(n=>'<tr><td><b>'+esc(n.name)+'</b><div class="small muted">'+esc(n.network_id)+'</div></td><td>'+esc(n.status)+'</td><td>'+esc(n.capabilities?.online_workers??0)+' / '+esc(n.capabilities?.worker_count??0)+'</td><td>'+esc((n.capabilities?.backends||[]).join(', ')||'–')+'</td><td>'+esc(n.capabilities?.total_vram_gb??0)+' / '+esc(n.capabilities?.total_ram_gb??0)+' GB</td><td>'+esc(n.active_leases??0)+' / '+esc(n.max_concurrent_leases??0)+'</td></tr>').join('')+'</tbody></table>':'No networks registered yet.');
const br=(d.broker_runs&&d.broker_runs.runs)||[];
setHtmlIfChanged($('fed-broker-runs-list'),br.length?br.map(r=>'<div class="worker"><div><b>'+esc(r.run_id)+'</b> · <span class="pill">'+esc(r.status)+'</span><div class="small muted">arch '+esc(String(r.arch_hash||'').slice(0,12))+' · '+(r.leases||[]).length+' lease(s) · '+(r.artifacts||[]).length+' artifact(s)</div></div></div>').join(''):'No federated runs yet.');
}
const allLeases=[...(cl.pending_leases||[]),...(cl.active_leases||[])];
$('fed-lease-count').textContent=allLeases.length+' lease'+(allLeases.length===1?'':'s');
setHtmlIfChanged($('fed-leases-list'),allLeases.length?allLeases.map(l=>'<div class="worker"><div><b>'+esc(l.lease_id)+'</b> · Run '+esc(l.run_id)+' · Slot '+esc(l.slot)+' · <span class="pill">'+esc(l.status)+'</span></div><div class="controls">'+(l.status==='pending'?'<button type="button" class="primary" data-lease-accept="'+esc(l.lease_id)+'">Accept</button><button type="button" class="subtle" data-lease-decline="'+esc(l.lease_id)+'">Decline</button>':'')+'</div></div>').join(''):'No pending or active leases.');
const reqRuns=cl.requested_runs||[];
setHtmlIfChanged($('fed-requested-runs'),reqRuns.length?'<b>Requested runs:</b> '+reqRuns.map(r=>esc(r.run_id)+' ('+esc(r.status)+', '+(r.leases||[]).length+' leases)').join(' · '):'');
}
$('fed-copy-broker-token').onclick=()=>{const v=$('fed-broker-token').value;if(v&&navigator.clipboard)navigator.clipboard.writeText(v).catch(()=>{})};
$('fed-config-form').onsubmit=async e=>{e.preventDefault();try{
await api('/api/federation/config',{network_name:$('fed-network-name').value.trim(),share_capacity:$('fed-share-capacity').checked,max_concurrent_leases:Number($('fed-max-leases').value||0),auto_accept_leases:$('fed-auto-accept').checked});
clearDirtyForm('fed-config-form');
$('fed-config-msg').textContent='Saved';await loadFederation(true);
}catch(err){$('fed-config-msg').textContent=err.message}};
$('adv-broker-token-form').onsubmit=async e=>{e.preventDefault();$('adv-broker-msg').textContent='Connecting …';try{
const cUrl=$('adv-broker-url').value.trim(),cTok=$('adv-broker-token').value.trim();
await api('/api/federation/config',{connect_url:cUrl,token:cTok,enabled:true});
$('adv-broker-token').value='';
$('adv-broker-msg').textContent='Broker connected & activated.';
await loadRadar(false).catch(()=>{});
await loadFederation(true).catch(()=>{});
if(brokerIndexVisible())await loadBrokerIndex();
}catch(err){$('adv-broker-msg').textContent=err.message}};
$('fed-register-btn').onclick=async()=> {
  $('fed-config-msg').textContent='Registering …';
  try {
    await api('/api/federation/register',{});
    $('fed-config-msg').textContent='Registered';
    await loadFederation(false)
  }
  catch(err) {
    $('fed-config-msg').textContent=err.message
  }
};
$('fed-run-form').onsubmit=async e=>{e.preventDefault();$('fed-run-msg').textContent='Submitting …';try{
const body={include_requester:$('fed-req-include-self').checked};
const sl=$('fed-req-slots').value.trim();if(sl)body.requested_slots=Number(sl);
const reqs={};const vr=$('fed-req-vram').value.trim();if(vr)reqs.min_vram_gb=Number(vr);
const bk=$('fed-req-backend').value;if(bk)reqs.backend=bk;
if(Object.keys(reqs).length)body.resource_requirements=reqs;
const res=await api('/api/federation/runs/request',body);
$('fed-run-msg').textContent='Run '+res.run_id+' ('+res.status+')';await loadFederation(false);
}catch(err){$('fed-run-msg').textContent=err.message}};
$('fed-leases-list').onclick=async e=>{const acc=e.target.dataset.leaseAccept,dec=e.target.dataset.leaseDecline;try{
if(acc){await api('/api/federation/leases/'+encodeURIComponent(acc)+'/accept',{});await loadFederation(false)}
if(dec){await api('/api/federation/leases/'+encodeURIComponent(dec)+'/decline',{reason:'Declined in panel'});await loadFederation(false)}
}catch(err){alert(err.message)}};
async function tick() {
  if(ticking||document.hidden)return;
  ticking=true;
  try {
    const s=await api('/api/state');
    lastState=s;
    render(s);
    if(!configLoaded||!$('page-network').hidden)await loadConfig(false);
    await loadRoles(false);
    await loadRadar(false).catch(()=>{});
    if(!$('page-network').hidden)await loadFederation(false);
    if(brokerIndexVisible())await loadBrokerIndex();
  }
  catch(e) {
    $('status').textContent=e.message;
    $('connection-status').textContent='Connection failed';
    $('connection-dot').classList.remove('online')
  }
  finally {
    ticking=false
  }
}
tick();
setInterval(tick,2500);

// --- Phase 7: Built-in Agent Harness (Slide-in Chat Drawer + Left-Sidebar Config) ---
let agentOpen=false,agentSessionId=null,agentPollTimer=null,agentProviders=[],agentConfig=null,agentTools=[],agentAuthTarget=null,agentDrawerMode='ask';

const PROVIDER_PRESETS={
  openai:{name:'openai',type:'openai_compatible',auth_mode:'api_key_env',base_url:'https://api.openai.com/v1',model:'gpt-6.1-terra',api_key_env:'OPENAI_API_KEY'},
  openrouter:{name:'openrouter',type:'openai_compatible',auth_mode:'api_key_env',base_url:'https://openrouter.ai/api/v1',model:'anthropic/claude-sonnet-5.6',api_key_env:'OPENROUTER_API_KEY'},
  ollama:{name:'local-ollama',type:'openai_compatible',auth_mode:'none',base_url:'http://127.0.0.1:11434/v1',model:'llama3.1',api_key_env:''},
  vllm:{name:'local-vllm',type:'openai_compatible',auth_mode:'none',base_url:'http://127.0.0.1:8000/v1',model:'default',api_key_env:''},
  openwebui:{name:'open-webui',type:'openai_compatible',auth_mode:'api_key_env',base_url:'http://127.0.0.1:3000/api/v1',model:'llama3.1',api_key_env:'OWUI_API_KEY'},
  tensornets:{name:'local-tensornets',type:'openai_compatible',auth_mode:'none',base_url:location.origin+'/v1',model:'tensornets:merged',api_key_env:''},
  custom:{name:'custom-openai',type:'openai_compatible',auth_mode:'api_key_env',base_url:'http://127.0.0.1:8080/v1',model:'my-model',api_key_env:'CUSTOM_API_KEY'},
  anthropic:{name:'anthropic',type:'anthropic',auth_mode:'api_key_env',base_url:'https://api.anthropic.com',model:'claude-sonnet-5-6',api_key_env:'ANTHROPIC_API_KEY'},
  chatgpt_oauth:{name:'chatgpt',type:'chatgpt_oauth',auth_mode:'oauth',base_url:'https://api.openai.com/v1',model:'gpt-6.2-sol',api_key_env:'',client_id:''},
};

function scheduleAgentPoll(delayMs){
  clearTimeout(agentPollTimer);
  agentPollTimer=null;
  if(!agentOpen||document.hidden||!agentSessionId)return;
  agentPollTimer=setTimeout(()=>pollAgentSession().catch(()=>{}),delayMs);
}
function setAgentDrawer(open){
  agentOpen=open;
  document.body.classList.toggle('agent-open',open);
  $('agent-toggle').setAttribute('aria-expanded',String(open));
  $('agent-drawer').setAttribute('aria-hidden',String(!open));
  syncWorkspaceDrawers(open?'agent':null);
  if(open){
    loadAgentConfig().then(()=>{
      if(!agentSessionId)return restoreAgentSession();
      return pollAgentSession().then(()=>refreshAgentSessionList());
    }).catch(e=>{$('agent-turn-state').textContent=e.message});
    $('agent-input').focus();
  }else{
    clearTimeout(agentPollTimer);
    agentPollTimer=null;
    $('agent-toggle').focus();
  }
}

$('agent-toggle').onclick=()=>setAgentDrawer(!agentOpen);
$('agent-close').onclick=()=>setAgentDrawer(false);
$('agent-open-drawer-from-cfg').onclick=()=>setAgentDrawer(true);


function updateModePill(){
  const p=$('agent-mode-pill');
  p.textContent=agentDrawerMode==='auto'?'Mode: Auto':'Mode: Ask';
  p.classList.toggle('auto',agentDrawerMode==='auto');
}

$('agent-mode-pill').onclick=()=>{
  agentDrawerMode=agentDrawerMode==='ask'?'auto':'ask';
  updateModePill();
};

function authBadge(a){
  if(!a)return '<span class="pill">Unknown</span>';
  if(a.auth_type==='none')return '<span class="pill good">No auth</span>';
  if(a.plan_usage_enabled===false)return '<span class="pill warn">ChatGPT plan usage not granted</span>';
  if(a.authenticated){
    const lbl=a.auth_type==='api_key_env'?'Env var set':(a.auth_type==='oauth'?'Signed in (ChatGPT)':'Token stored');
    return '<span class="pill good">'+esc(lbl)+(a.masked_preview?' · '+esc(a.masked_preview):'')+'</span>';
  }
  if(a.expired)return '<span class="pill warn">Token expired</span>';
  if(a.auth_type==='api_key_env')return '<span class="pill warn">Env '+esc(a.env_var||'')+' unset</span>';
  return '<span class="pill warn">Not signed in</span>';
}

function renderProviderSelects(){
  const enabled=agentProviders.filter(p=>p.enabled);
  const drawerSel=$('agent-drawer-provider');
  const prevDrawer=drawerSel.value;
  drawerSel.innerHTML=enabled.length
    ? enabled.map(p=>'<option value="'+esc(p.name)+'">'+esc(p.name)+' · '+esc(p.model)+'</option>').join('')
    : '<option value="">No provider configured</option>';
  if(prevDrawer&&enabled.some(p=>p.name===prevDrawer))drawerSel.value=prevDrawer;
  else if(agentConfig&&agentConfig.default_provider&&enabled.some(p=>p.name===agentConfig.default_provider))drawerSel.value=agentConfig.default_provider;

  const defSel=$('ac-default-provider');
  defSel.innerHTML='<option value="">Auto (first enabled provider)</option>'+agentProviders.map(p=>'<option value="'+esc(p.name)+'">'+esc(p.name)+' ('+esc(p.model)+')</option>').join('');
  if(agentConfig)defSel.value=agentConfig.default_provider||'';
}

function renderProvidersList(){
  const box=$('agent-provider-list');
  const pill=$('agent-providers-pill');
  if(pill){
    const n=agentProviders.length;
    pill.textContent=n+(n===1?' provider':' providers');
    pill.className='pill '+(n>0?'good':'');
  }
  if(!agentProviders.length){
    box.innerHTML='<div class="empty">No providers configured yet. Add an OpenAI-compatible endpoint, Anthropic API (API key), or Sign in with ChatGPT below.</div>';
    return;
  }
  box.innerHTML=agentProviders.map(p=>{
    const needsAuth=p.auth_mode==='oauth'||p.auth_mode==='stored_token'||p.type==='chatgpt_oauth';
    return '<div class="provider-row" data-pid="'+esc(p.name)+'">'
      +'<div class="provider-row-head">'
      +'<div><b>'+esc(p.name)+'</b> <span class="pill">'+esc(p.type)+'</span> '+(p.enabled?'':'<span class="pill warn">Disabled</span> ')+authBadge(p.auth)+'</div>'
      +'<div class="provider-actions">'
      +'<button type="button" data-p-test="'+esc(p.name)+'">Test</button>'
      +(needsAuth?'<button type="button" data-p-auth="'+esc(p.name)+'">'+(p.type==='chatgpt_oauth'?'Continue with ChatGPT':'Sign In / Auth')+'</button>':'')
      +'<button type="button" class="subtle" data-p-edit="'+esc(p.name)+'">Edit</button>'
      +'<button type="button" class="subtle" data-p-del="'+esc(p.name)+'">Delete</button>'
      +'</div></div>'
      +'<div class="small muted">'+esc(isOauthProviderType(p.type)&&p.base_url==='https://api.openai.com/v1'?'OpenAI Responses API (https://api.openai.com/v1)':p.base_url)+' · model <code>'+esc(p.model)+'</code>'+(p.api_key_env&&!isOauthProviderType(p.type)?' · env <code>'+esc(p.api_key_env)+'</code>':'')+(p.client_id?' · client_id <code>'+esc(p.client_id)+'</code>':'')+'</div>'
      +'<div class="small muted" id="ptest-'+esc(p.name)+'"></div>'
      +'</div>';
  }).join('');
}

function renderToolsGrid(){
  const grid=$('agent-tools-grid');
  if(!agentTools.length){grid.innerHTML='';return}
  grid.innerHTML=agentTools.map(t=>{
    const modeLabel=t.mode==='read'?'READ':(t.mode==='write'?'WRITE':'READ / WRITE');
    return '<label class="tool-check"><span><input type="checkbox" data-tool-name="'+esc(t.name)+'" '+(t.enabled?'checked':'')+'> <code>'+esc(t.name)+'</code></span><span class="badge '+esc(t.mode)+'">'+esc(modeLabel)+'</span></label>';
  }).join('');
}

async function loadAgentConfig(){
  const [cfgRes,toolsRes]=await Promise.all([api('/api/agent/config'),api('/api/agent/tools')]);
  agentConfig=cfgRes.agent;
  agentProviders=cfgRes.providers||[];
  agentTools=toolsRes.tools||[];
  if(!agentSessionId)agentDrawerMode=agentConfig.autonomy_mode||'ask';
  updateModePill();
  renderProviderSelects();
  renderProvidersList();
  renderToolsGrid();
  $('ac-autonomy').value=agentConfig.autonomy_mode||'ask';
  $('ac-max-steps').value=agentConfig.max_steps||8;
  $('ac-temperature').value=agentConfig.temperature??0.3;
  $('ac-max-tokens').value=agentConfig.max_tokens||1024;
  $('ac-system-prompt').value=agentConfig.system_prompt||'';
  const mcpObj={mcpServers:{tensornets:{command:cfgRes.mcp_command.command,args:cfgRes.mcp_command.args,env:{TENSORNETS_URL:location.origin,TN_TOKEN:'<your-coordinator-token>'}}}};
  $('agent-mcp-snippet').textContent=JSON.stringify(mcpObj,null,2);
}


const MODEL_SUGGESTIONS={
  chatgpt_oauth:['gpt-6.2-sol','gpt-6.3-astra','gpt-6.1-terra','gpt-6-luna'],
  openai_compatible:['gpt-6.1-terra','gpt-6.2-sol','gpt-6.3-astra','gpt-6-luna'],
  anthropic:['claude-sonnet-5-6','claude-opus-5-6','claude-haiku-5-5'],
};
const OAUTH_ENDPOINT_DEFAULTS={
  chatgpt_oauth:'https://api.openai.com/v1',
};
const OAUTH_ENDPOINT_LABELS={
  chatgpt_oauth:'OpenAI Responses API (https://api.openai.com/v1)',
};
let agentAuthPollTimer=null;

function isOauthProviderType(t){return t==='chatgpt_oauth'}

function fillModelSuggestions(type,models){
  const list=(models&&models.length)?models:(MODEL_SUGGESTIONS[type]||MODEL_SUGGESTIONS.openai_compatible);
  $('ap-model-suggestions').innerHTML=list.slice(0,50).map(m=>'<option value="'+esc(m)+'"></option>').join('');
}

function syncProviderFormForType(){
  const t=$('ap-type').value;
  const oauth=isOauthProviderType(t);
  $('ap-base-url-field').hidden=oauth;
  $('ap-oauth-endpoint').hidden=!oauth;
  $('ap-api-key-env-field').hidden=oauth;
  if(oauth){
    const def=OAUTH_ENDPOINT_DEFAULTS[t];
    const cur=$('ap-base-url').value.trim();
    if(!cur||(t==='chatgpt_oauth'&&/^https:\/\/chatgpt\.com\//.test(cur))){
      $('ap-base-url').value=def;
    }
    $('ap-oauth-endpoint-summary').textContent=OAUTH_ENDPOINT_LABELS[t];
    $('ap-base-url-override').value=$('ap-base-url').value;
    $('ap-api-key-env').value='';
  }
  fillModelSuggestions(t);
}

$('ap-type').onchange=()=>{
  const t=$('ap-type').value;
  if(isOauthProviderType(t)){
    $('ap-auth-mode').value='oauth';
    $('ap-base-url').value=OAUTH_ENDPOINT_DEFAULTS[t];
    if(!$('ap-model').value.trim()){
      $('ap-model').value='gpt-6.2-sol';
    }
  }
  syncProviderFormForType();
};

$('ap-base-url-override').oninput=()=>{$('ap-base-url').value=$('ap-base-url-override').value.trim()};

$('ap-fetch-models').onclick=async()=>{
  const pid=$('ap-name').value.trim();
  const msg=$('ap-models-msg');
  if(!pid){msg.textContent='Enter and save a provider name first.';return}
  if(!agentProviders.some(p=>p.name===pid)){msg.textContent='Save the provider first, then fetch its models.';return}
  msg.textContent='Fetching models …';
  try{
    const r=await api('/api/agent/providers/'+encodeURIComponent(pid)+'/models');
    const models=r.models||[];
    if(models.length){
      fillModelSuggestions($('ap-type').value,models);
      msg.textContent=models.length+' model'+(models.length===1?'':'s')+' available. Pick one from the Model ID suggestions.';
    }else{
      msg.textContent=r.error||'No models returned by this provider.';
    }
  }catch(err){msg.textContent=err.message}
};

function stopAuthPolling(){
  if(agentAuthPollTimer){clearInterval(agentAuthPollTimer);agentAuthPollTimer=null}
  const el=$('agent-auth-poll');
  if(el)el.hidden=true;
}

function startAuthPolling(pid){
  stopAuthPolling();
  const el=$('agent-auth-poll');
  el.hidden=false;
  el.textContent='Waiting for the browser sign-in to finish on the local callback …';
  agentAuthPollTimer=setInterval(async()=>{
    if(!agentAuthTarget||agentAuthTarget.name!==pid){stopAuthPolling();return}
    try{
      const res=await api('/api/agent/auth/'+encodeURIComponent(pid)+'/status');
      const a=res.auth||{};
      if(a.authenticated&&a.callback_completed){
        stopAuthPolling();
        $('agent-auth-status').innerHTML=authBadge(a);
        $('agent-auth-msg').textContent='Signed in. Credentials stored securely in .tensornets/agent_auth.json.';
        await loadAgentConfig();
        setTimeout(()=>{if(agentAuthTarget&&agentAuthTarget.name===pid){$('agent-auth-panel').hidden=true;agentAuthTarget=null}},1200);
        return;
      }
      if(a.callback_error){
        el.textContent=a.callback_error;
      }else if(!a.callback_listening&&!a.callback_completed){
        el.textContent='The local callback listener is no longer active. Paste the callback URL or code below if sign-in did not complete.';
        stopAuthPolling();
        el.hidden=false;
      }
    }catch(err){el.textContent=err.message}
  },1500);
}

$('ap-preset').onchange=()=>{
  const p=PROVIDER_PRESETS[$('ap-preset').value];
  if(!p)return;
  $('ap-name').value=p.name;
  $('ap-type').value=p.type;
  $('ap-auth-mode').value=p.auth_mode;
  $('ap-base-url').value=p.base_url;
  $('ap-model').value=p.model;
  $('ap-api-key-env').value=p.api_key_env;
  $('ap-client-id').value=p.client_id||'';
  $('ap-enabled').checked=true;
  syncProviderFormForType();
};

$('ap-reset').onclick=()=>{$('agent-provider-form').reset();$('ap-client-id').value='';$('ap-enabled').checked=true;$('ap-msg').textContent='';$('ap-models-msg').textContent='';syncProviderFormForType()};

$('agent-provider-form').onsubmit=async e=>{
  e.preventDefault();
  $('ap-msg').textContent='Saving …';
  try{
    const body={
      name:$('ap-name').value.trim(),
      type:$('ap-type').value,
      auth_mode:$('ap-auth-mode').value,
      base_url:$('ap-base-url').value.trim(),
      model:$('ap-model').value.trim(),
      api_key_env:$('ap-api-key-env').value.trim(),
      client_id:$('ap-client-id').value.trim(),
      enabled:$('ap-enabled').checked,
    };
    const saved=await api('/api/agent/providers',body);
    $('ap-msg').textContent='Saved provider '+body.name;
    await loadAgentConfig();
    const savedProv=(saved&&saved.provider)||agentProviders.find(p=>p.name===body.name);
    if(isOauthProviderType(body.type)&&savedProv&&!(savedProv.auth&&savedProv.auth.authenticated)){
      openAuthPanel(savedProv.name);
      $('agent-auth-panel').scrollIntoView({behavior:'smooth',block:'nearest'});
    }
  }catch(err){$('ap-msg').textContent=err.message}
};

function openAuthPanel(pid){
  const prov=agentProviders.find(p=>p.name===pid);
  if(!prov)return;
  agentAuthTarget=prov;
  $('agent-auth-title').textContent='Sign-In / Auth · '+prov.name+' ('+prov.type+')';
  $('agent-auth-status').innerHTML=authBadge(prov.auth);
  $('agent-oauth-box').hidden=true;
  $('agent-auth-code').value='';
  $('agent-auth-token').value='';
  $('agent-auth-msg').textContent='';
  $('agent-auth-start').textContent=prov.type==='chatgpt_oauth'?'Continue with ChatGPT':'Start Sign-In';
  stopAuthPolling();
  $('agent-auth-panel').hidden=false;
}

$('agent-auth-close').onclick=()=>{$('agent-auth-panel').hidden=true;agentAuthTarget=null;stopAuthPolling()};

$('agent-auth-start').onclick=async()=>{
  if(!agentAuthTarget)return;
  $('agent-auth-msg').textContent='Starting sign-in …';
  try{
    const res=await api('/api/agent/auth/'+encodeURIComponent(agentAuthTarget.name)+'/start',{});
    $('agent-oauth-instructions').textContent=res.instructions||'';
    if(res.auth_url){
      $('agent-oauth-url').value=res.auth_url;
      $('agent-oauth-open').href=res.auth_url;
      $('agent-oauth-box').hidden=false;
      if(res.callback_listening){
        $('agent-auth-msg').textContent='Sign-in URL ready. Open it in your browser; TensorNets completes the sign-in automatically when the browser returns.';
        startAuthPolling(agentAuthTarget.name);
      }else{
        stopAuthPolling();
        $('agent-auth-msg').textContent='Sign-in URL ready. Open it, sign in, then paste the callback URL or code below.';
      }
    }else{
      $('agent-oauth-box').hidden=true;
      $('agent-auth-msg').textContent=res.instructions||'Paste your token below.';
    }
  }catch(err){$('agent-auth-msg').textContent=err.message}
};

$('agent-oauth-copy').onclick=()=>{navigator.clipboard?.writeText($('agent-oauth-url').value).then(()=>{$('agent-auth-msg').textContent='OAuth URL copied.'})};

$('agent-auth-complete-form').onsubmit=async e=>{
  e.preventDefault();
  if(!agentAuthTarget)return;
  const codeOrUrl=$('agent-auth-code').value.trim();
  const tok=$('agent-auth-token').value.trim();
  const payload={};
  if(tok)payload.token=tok;
  else if(codeOrUrl.startsWith('http://')||codeOrUrl.startsWith('https://'))payload.callback_url=codeOrUrl;
  else if(codeOrUrl)payload.code=codeOrUrl;
  $('agent-auth-msg').textContent='Completing sign-in …';
  try{
    const res=await api('/api/agent/auth/'+encodeURIComponent(agentAuthTarget.name)+'/complete',payload);
    $('agent-auth-code').value='';
    $('agent-auth-token').value='';
    $('agent-auth-status').innerHTML=authBadge(res.auth);
    $('agent-auth-msg').textContent='Authenticated and stored securely in .tensornets/agent_auth.json.';
    stopAuthPolling();
    await loadAgentConfig();
  }catch(err){$('agent-auth-msg').textContent=err.message}
};

$('agent-auth-signout').onclick=async()=>{
  if(!agentAuthTarget)return;
  try{
    const res=await api('/api/agent/auth/'+encodeURIComponent(agentAuthTarget.name),undefined,'DELETE');
    $('agent-auth-status').innerHTML=authBadge(res.auth);
    $('agent-auth-msg').textContent='Signed out.';
    await loadAgentConfig();
  }catch(err){$('agent-auth-msg').textContent=err.message}
};

$('agent-provider-list').onclick=async e=>{
  const tBtn=e.target.closest('[data-p-test]');
  const aBtn=e.target.closest('[data-p-auth]');
  const eBtn=e.target.closest('[data-p-edit]');
  const dBtn=e.target.closest('[data-p-del]');
  if(tBtn){
    const pid=tBtn.dataset.pTest;
    const out=$('ptest-'+pid);
    if(out)out.textContent='Testing connection …';
    try{
      const r=await api('/api/agent/providers/'+encodeURIComponent(pid)+'/test',{});
      if(out){
        if(r.ok){
          const mInfo=r.available_models&&r.available_models.length?(' · '+r.available_models.length+' models listed'+(r.model_found===false?' (configured model not in list)':'')):'';
          out.textContent='✓ Connected ('+r.latency_ms+' ms)'+mInfo+(r.error?' · '+r.error:'');
        }else{
          out.textContent='✗ '+(r.error||'Connection failed');
        }
      }
    }catch(err){if(out)out.textContent='✗ '+err.message}
  }else if(aBtn){
    openAuthPanel(aBtn.dataset.pAuth);
  }else if(eBtn){
    const prov=agentProviders.find(p=>p.name===eBtn.dataset.pEdit);
    if(prov){
      $('ap-name').value=prov.name;
      $('ap-type').value=prov.type;
      $('ap-auth-mode').value=prov.auth_mode;
      $('ap-base-url').value=prov.base_url;
      $('ap-model').value=prov.model;
      $('ap-api-key-env').value=prov.api_key_env||'';
      $('ap-client-id').value=prov.client_id||'';
      $('ap-enabled').checked=!!prov.enabled;
      $('ap-msg').textContent='Editing '+prov.name;
      syncProviderFormForType();
    }
  }else if(dBtn){
    const pid=dBtn.dataset.pDel;
    try{await api('/api/agent/providers/'+encodeURIComponent(pid),undefined,'DELETE');await loadAgentConfig()}catch(err){alert(err.message)}
  }
};

$('agent-config-form').onsubmit=async e=>{
  e.preventDefault();
  $('ac-msg').textContent='Saving …';
  try{
    const checks=[...document.querySelectorAll('[data-tool-name]')];
    const checked=checks.filter(c=>c.checked).map(c=>c.dataset.toolName);
    const enabled_tools=checked.length===checks.length?['*']:(checked.length?checked:['get_status']);
    await api('/api/agent/config',{
      default_provider:$('ac-default-provider').value,
      autonomy_mode:$('ac-autonomy').value,
      max_steps:Number($('ac-max-steps').value),
      temperature:Number($('ac-temperature').value),
      max_tokens:Number($('ac-max-tokens').value),
      system_prompt:$('ac-system-prompt').value,
      enabled_tools,
    });
    $('ac-msg').textContent='Saved';
    await loadAgentConfig();
  }catch(err){$('ac-msg').textContent=err.message}
};

$('agent-copy-mcp').onclick=()=>{navigator.clipboard?.writeText($('agent-mcp-snippet').textContent)};

let lastAgentRenderSig='',lastAgentRenderedSid=null;
const agentToolFullOutputs=new Map();
function renderAgentSession(sess){
  const stream=$('agent-stream');
  const hasEnabledProv=agentProviders.some(p=>p.enabled);
  const sig=agentSessionSignature(sess,hasEnabledProv);
  if(sig===lastAgentRenderSig)return;
  const sid=sess&&sess.id||null;
  const sessionSwitched=sid!==lastAgentRenderedSid;
  lastAgentRenderSig=sig;
  lastAgentRenderedSid=sid;

  const openDetails=new Set();
  if(!sessionSwitched){
    stream.querySelectorAll('details.tool-card[open]').forEach(d=>{if(d.dataset.tcKey)openDetails.add(d.dataset.tcKey)});
  }
  const nearBottom=sessionSwitched||(stream.scrollHeight-stream.scrollTop-stream.clientHeight)<80;
  agentToolFullOutputs.clear();

  const msgs=sess&&sess.messages?sess.messages:[];
  if(!msgs.length){
    const noProv=!hasEnabledProv;
    stream.innerHTML='<div class="card" style="margin:0"><h3 style="margin-bottom:6px">TensorNets Training Agent</h3>'
      +'<p class="small muted">Inspect workers, logs, presets, federation, and orchestrate runs with live tool traces. Write actions ask for approval in <b>Ask</b> mode.</p>'
      +(noProv?'<p class="small" style="color:var(--warn)">No LLM provider configured yet. <button type="button" data-page="agent" style="padding:4px 9px;font-size:12px">Configure Agent</button></p>':'')
      +'<div class="agent-chips">'
      +'<button type="button" class="agent-chip" data-quick-prompt="Check node and training status">Check node &amp; training status</button>'
      +'<button type="button" class="agent-chip" data-quick-prompt="Recommend a training preset for my current hardware">Recommend preset for my hardware</button>'
      +'<button type="button" class="agent-chip" data-quick-prompt="Inspect recent coordinator logs for any warnings or errors">Inspect recent logs</button>'
      +'</div></div>';
  }else{
    stream.innerHTML=msgs.map((m,mIdx)=>{
      const tcHtml=(m.tool_calls||[]).length?'<div class="tool-list">'+(m.tool_calls||[]).map((tc,tcIdx)=>{
        const tcKey=mIdx+':'+tcIdx;
        const dur=tc.duration_ms!=null?(' · '+tc.duration_ms+' ms'):'';
        const cmdLabel=tc.command||(tc.args&&tc.args.command)||tc.name;
        const modeText=(tc.mode||'read').toUpperCase();
        const argsStr=tc.name==='tns'&&tc.args&&tc.args.command?tc.args.command:JSON.stringify(tc.args||{},null,2);
        const fmtOut=formatToolResultPreview(tc,TOOL_RESULT_PREVIEW_LIMIT);
        if(fmtOut.truncated)agentToolFullOutputs.set(tcKey,fmtOut.full);
        const expandBtn=fmtOut.truncated?('\n<button type="button" class="subtle tool-expand-btn" data-tc-expand="'+tcKey+'" style="margin-top:6px;padding:3px 8px;font-size:11px">Show full output ('+fmtOut.totalChars+' chars)</button>'):'';
        const isOpen=openDetails.has(tcKey)?' open':'';
        return '<details class="tool-card" data-tc-key="'+tcKey+'"'+isOpen+'><summary><span><code>'+esc(cmdLabel)+'</code> <span class="badge '+esc(tc.mode)+'">'+esc(modeText)+'</span></span><span class="badge '+esc(tc.status)+'">'+esc(tc.status)+esc(dur)+'</span></summary>'
          +'<div class="tool-card-body"><b>Command:</b>\n'+esc(argsStr)+(fmtOut.preview?'\n\n<b>Output:</b>\n<span class="tool-output-text">'+esc(fmtOut.preview)+'</span>'+expandBtn:'')+'</div></details>';
      }).join('')+'</div>':'';
      const body=m.content?(m.role==='assistant'?'<div class="md-body">'+renderMarkdown(m.content)+'</div>':esc(m.content)):(m.tool_calls&&m.tool_calls.length?'<span class="small muted">Running tool calls …</span>':'');
      return '<div class="agent-msg '+esc(m.role)+'">'+body+tcHtml+(m.model?'<div class="agent-meta">'+esc(m.model)+(m.latency_ms!=null?' · '+m.latency_ms+' ms':'')+'</div>':'')+'</div>';
    }).join('');
    if(nearBottom)stream.scrollTop=stream.scrollHeight;
  }

  const pa=sess&&sess.pending_approval;
  $('agent-approval').hidden=!pa;
  if(pa){
    const paMode=(pa.mode||'write').toLowerCase();
    const badge=$('agent-approval-badge');
    if(badge){badge.className='badge '+paMode;badge.textContent=paMode.toUpperCase()}
    const cmdText=pa.command||(pa.args&&pa.args.command)||'';
    $('agent-approval-desc').textContent=pa.description||('Execute '+pa.tool);
    $('agent-approval-args').textContent=cmdText?cmdText:JSON.stringify(pa.args||{},null,2);
  }

  const running=sess&&sess.status==='running';
  $('agent-send').hidden=running;
  const wake=sess&&sess.job_wake;
  const waiting=sess&&sess.status==='waiting_for_jobs';
  const awaitingApproval=sess&&sess.status==='awaiting_approval';
  $('agent-stop').hidden=!(running||waiting||awaitingApproval);
  $('agent-job-wake').checked=wake?wake.enabled:true;
  $('agent-job-wake').disabled=!sess;
  const stMap={idle:'Ready',running:'Thinking / executing tools …',awaiting_approval:'Paused — awaiting your approval',stopped:'Stopped',error:'Error: '+(sess&&sess.error||'')};
  stMap.waiting_for_jobs='Waiting for '+((wake&&wake.pending||[]).filter(e=>e.status==='pending').length||'terminal')+' job event(s) · wakes automatically';
  const note=wake&&wake.suspended?' · Job wake suspended (send a message to resume)':'';
  $('agent-turn-state').textContent=sess?(stMap[sess.status]||sess.status)+note:'Ready';
}

function agentSessionLabel(item){
  const title=(item&&item.title&&item.title!=='New chat')?item.title:'New chat';
  const when=item&&item.updated_at?new Date(item.updated_at*1000):null;
  const stamp=when&&!isNaN(when.getTime())?when.toLocaleString([], {month:'short',day:'numeric',hour:'2-digit',minute:'2-digit'}):'';
  const count=item&&item.message_count?(' · '+item.message_count+' msg'):'';
  return title+(stamp?' · '+stamp:'')+count;
}

async function refreshAgentSessionList(){
  const sel=$('agent-session-select');
  if(!sel)return [];
  const res=await api('/api/agent/sessions');
  const list=res.sessions||[];
  sel.innerHTML=list.length?list.map(it=>'<option value="'+esc(it.id)+'">'+esc(agentSessionLabel(it))+'</option>').join(''):'<option value="">No saved chats</option>';
  if(agentSessionId&&list.some(it=>it.id===agentSessionId))sel.value=agentSessionId;
  const del=$('agent-delete-chat');
  if(del)del.disabled=!agentSessionId;
  return list;
}

async function openAgentSession(sid){
  clearTimeout(agentPollTimer);
  agentPollTimer=null;
  const res=await api('/api/agent/sessions/'+encodeURIComponent(sid));
  agentSessionId=res.session.id;
  renderAgentSession(res.session);
  if(['running','waiting_for_jobs'].includes(res.session.status))scheduleAgentPoll(1000);
  await refreshAgentSessionList();
  return res.session;
}

async function restoreAgentSession(){
  const list=await refreshAgentSessionList();
  if(list.length)return openAgentSession(list[0].id);
  return createAgentSession();
}

async function createAgentSession(){
  const res=await api('/api/agent/sessions',{provider:$('agent-drawer-provider').value,autonomy_mode:agentDrawerMode});
  agentSessionId=res.session.id;
  renderAgentSession(res.session);
  refreshAgentSessionList().catch(()=>{});
  return res.session;
}

async function pollAgentSession(){
  if(!agentSessionId||!agentOpen||document.hidden)return;
  const res=await api('/api/agent/sessions/'+encodeURIComponent(agentSessionId));
  renderAgentSession(res.session);
  if(['running','waiting_for_jobs'].includes(res.session.status)){
    scheduleAgentPoll(res.session.status==='waiting_for_jobs'?2500:1000);
  }else{
    clearTimeout(agentPollTimer);
    agentPollTimer=null;
    refreshAgentSessionList().catch(()=>{});
  }
}

async function sendAgentPrompt(text){
  const msg=String(text||'').trim();
  if(!msg)return;
  if(!agentSessionId)await createAgentSession();
  $('agent-input').value='';
  $('agent-turn-state').textContent='Sending …';
  try{
    const res=await api('/api/agent/sessions/'+encodeURIComponent(agentSessionId)+'/message',{
      content:msg,
      provider:$('agent-drawer-provider').value,
      autonomy_mode:agentDrawerMode,
    });
    renderAgentSession(res.session);
    refreshAgentSessionList().catch(()=>{});
    scheduleAgentPoll(750);
  }catch(err){$('agent-turn-state').textContent='Error: '+err.message}
}

$('agent-send').onclick=()=>sendAgentPrompt($('agent-input').value);
$('agent-input').addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();sendAgentPrompt($('agent-input').value)}});
$('agent-new-chat').onclick=()=>{clearTimeout(agentPollTimer);createAgentSession().catch(e=>{$('agent-turn-state').textContent=e.message})};
$('agent-session-select').onchange=()=>{
  const sid=$('agent-session-select').value;
  if(sid&&sid!==agentSessionId)openAgentSession(sid).catch(e=>{$('agent-turn-state').textContent=e.message});
};
$('agent-delete-chat').onclick=async()=>{
  if(!agentSessionId)return;
  if(!confirm('Delete this chat session? This cannot be undone.'))return;
  clearTimeout(agentPollTimer);
  const sid=agentSessionId;
  try{
    await api('/api/agent/sessions/'+encodeURIComponent(sid),undefined,'DELETE');
    agentSessionId=null;
    const list=await refreshAgentSessionList();
    if(list.length)await openAgentSession(list[0].id);
    else await createAgentSession();
  }catch(err){$('agent-turn-state').textContent=err.message}
};
$('agent-job-wake').onchange=async()=>{
  if(!agentSessionId)return;
  try{
    const r=await api('/api/agent/sessions/'+encodeURIComponent(agentSessionId)+'/job-wake',{enabled:$('agent-job-wake').checked});
    renderAgentSession(r.session);
    scheduleAgentPoll(750);
  }catch(err){$('agent-turn-state').textContent=err.message;pollAgentSession().catch(()=>{})}
};
$('agent-stop').onclick=async()=>{
  if(!agentSessionId)return;
  try{const r=await api('/api/agent/sessions/'+encodeURIComponent(agentSessionId)+'/stop',{});renderAgentSession(r.session)}catch(err){$('agent-turn-state').textContent=err.message}
};
$('agent-approve-btn').onclick=async()=>{
  if(!agentSessionId)return;
  try{
    const r=await api('/api/agent/sessions/'+encodeURIComponent(agentSessionId)+'/approve',{approve:true});
    renderAgentSession(r.session);
    scheduleAgentPoll(750);
  }catch(err){$('agent-turn-state').textContent=err.message}
};
$('agent-deny-btn').onclick=async()=>{
  if(!agentSessionId)return;
  try{
    const r=await api('/api/agent/sessions/'+encodeURIComponent(agentSessionId)+'/approve',{approve:false});
    renderAgentSession(r.session);
    scheduleAgentPoll(750);
  }catch(err){$('agent-turn-state').textContent=err.message}
};
$('agent-stream').addEventListener('click',e=>{
  const expandBtn=e.target.closest('[data-tc-expand]');
  if(expandBtn){
    const key=expandBtn.dataset.tcExpand;
    const full=agentToolFullOutputs.get(key);
    const body=expandBtn.closest('.tool-card-body');
    const outEl=body&&body.querySelector('.tool-output-text');
    if(full!=null&&outEl){
      outEl.textContent=full;
      expandBtn.remove();
    }
    return;
  }
  const chip=e.target.closest('[data-quick-prompt]');
  if(chip)sendAgentPrompt(chip.dataset.quickPrompt);
});
syncProviderFormForType();

// --- Phase 8: Direct IP Peer Networking, Instance Radar & Firewall ---
function _fmtRoles(r){if(!r)return 'peer';const out=[];if(r.broker)out.push('Broker');if(r.coordinator)out.push('Coordinator');if(r.worker)out.push('Worker');return out.length?out.join(' + '):'Peer'}
function _fmtCaps(c) {
  if(!c||!Object.keys(c).length)return '';
  const parts=[];
  if(c.backend)parts.push(c.backend.toUpperCase());
  if(c.device_name)parts.push(c.device_name);
  if(c.vram_gb)parts.push(c.vram_gb+' GB VRAM');
  return parts.join(' · ')
}
function _fmtAgo(ts){if(!ts)return '–';const s=Math.max(0,Math.round(Date.now()/1000-ts));if(s<60)return s+'s ago';if(s<3600)return Math.floor(s/60)+'m ago';return Math.floor(s/3600)+'h ago'}
function _statusPill(st){const cls=st==='approved'?'pill-ok':(st==='pending'?'pill-warn':'pill-err');return '<span class="pill '+cls+'">'+esc(st)+'</span>'}

function _connStatePill(st){
  const cls=st==='connected'?'pill-ok':(st==='pending'?'pill-warn':(st==='failing'?'pill-err':''));
  const label={connected:'Connected',pending:'Pending',failing:'Failing',disconnected:'Disconnected'}[st]||st;
  return '<span class="pill '+cls+'">'+esc(label)+'</span>';
}
function _connRolePill(role){
  const label=role==='broker'?'Broker':(role==='coordinator'?'Coordinator':'Unresolved');
  return '<span class="pill">'+esc(label)+'</span>';
}
function renderRadar(d,forceForm=false){
  if(!d)return;
  lastRadarData=d;
  const inst=d.instance||{},fw=d.firewall||{},cnt=d.counts||{};
  const pCount=cnt.pending||0;
  const pb=$('radar-pending-badge');if(pb){pb.textContent=String(pCount);pb.hidden=(pCount===0);}
  if($('radar-identity-pill'))$('radar-identity-pill').textContent=(inst.name||'instance')+' · '+(inst.id||'');
  if($('radar-fw-mode-pill'))$('radar-fw-mode-pill').textContent=fw.mode||'manual';
  if($('radar-pending-count'))$('radar-pending-count').textContent=pCount+' pending';
  if($('radar-approved-count'))$('radar-approved-count').textContent=(cnt.approved||0)+' approved';
  if($('radar-banned-count'))$('radar-banned-count').textContent=String(cnt.rejected_or_banned||0);

  if(forceForm||!isEditingForm('radar-fw-form')){
    $('fw-mode').value=fw.mode||'manual';
    $('fw-max-peers').value=fw.max_peers??32;
    $('fw-max-workers').value=fw.max_workers??16;
    $('fw-max-coordinators').value=fw.max_coordinators??8;
    $('fw-max-brokers').value=fw.max_brokers??4;
    $('fw-lan-discovery').checked=fw.lan_discovery!==false;
    $('fw-lan-port').value=fw.lan_discovery_port??8709;
    $('fw-allowlist').value=(fw.allowlist||[]).join('\n');
    $('fw-denylist').value=(fw.denylist||[]).join('\n');
  }

  const pend=d.pending||[];
  setHtmlIfChanged($('radar-pending-list'),pend.length?pend.map(p=>{
    const caps=_fmtCaps(p.capabilities);
    return '<div class="radar-item"><div class="radar-meta"><div><b>'+esc(p.name)+'</b> <span class="small muted">('+esc(p.instance_id)+')</span> '+_statusPill('pending')+'</div><div class="small muted">IP '+esc(p.remote_ip||'?')+' · Role: '+esc(p.requested_role)+' ('+esc(_fmtRoles(p.roles))+')'+(caps?' · '+esc(caps):'')+'</div></div><div class="radar-actions"><button type="button" class="primary" data-radar-act="approve" data-peer-id="'+esc(p.instance_id)+'">Approve</button><button type="button" class="subtle" data-radar-act="reject" data-peer-id="'+esc(p.instance_id)+'">Reject</button><button type="button" class="subtle" data-radar-act="ban" data-peer-id="'+esc(p.instance_id)+'">Ban</button></div></div>';
  }).join(''):'No pending knocks.');

  const appr=d.approved||[];
  setHtmlIfChanged($('radar-approved-list'),appr.length?appr.map(p=>{
    const caps=_fmtCaps(p.capabilities);
    return '<div class="radar-item"><div class="radar-meta"><div><b>'+esc(p.name)+'</b> <span class="small muted">('+esc(p.instance_id)+')</span> '+_statusPill('approved')+'</div><div class="small muted">IP '+esc(p.remote_ip||'?')+' · Role: '+esc(p.requested_role)+' · Last seen '+esc(_fmtAgo(p.last_seen))+(caps?' · '+esc(caps):'')+'</div></div><div class="radar-actions"><button type="button" class="subtle" data-radar-act="revoke" data-peer-id="'+esc(p.instance_id)+'">Revoke</button><button type="button" class="subtle" data-radar-act="ban" data-peer-id="'+esc(p.instance_id)+'">Ban</button></div></div>';
  }).join(''):'No approved peers yet.');

  const ban=d.rejected_or_banned||[];
  setHtmlIfChanged($('radar-banned-list'),ban.length?ban.map(p=>{
    const unbanBtn=p.status==='banned'?'<button type="button" class="subtle" data-radar-act="unban" data-peer-id="'+esc(p.instance_id)+'">Unban</button>':'';
    return '<div class="radar-item"><div class="radar-meta"><div><b>'+esc(p.name)+'</b> <span class="small muted">('+esc(p.instance_id)+')</span> '+_statusPill(p.status)+'</div><div class="small muted">IP '+esc(p.remote_ip||'?')+' · Seen '+esc(_fmtAgo(p.last_seen))+'</div></div><div class="radar-actions">'+unbanBtn+'</div></div>';
  }).join(''):'None.');

  const conns=d.connections||[];
  if($('connections-count'))$('connections-count').textContent=conns.length+' connection'+(conns.length===1?'':'s');
  const renderConnRow=c=>{
    const nextRole=c.role==='broker'?'coordinator':'broker';
    const switchLabel=nextRole==='broker'?'Use as Broker':'Use as Coordinator';
    const acts=[];
    if(c.state==='pending')acts.push('<button type="button" class="subtle" data-radar-poll="'+esc(c.url)+'">Poll</button>');
    if(c.can_activate)acts.push('<button type="button" class="primary" data-conn-activate="'+esc(c.url)+'" data-conn-role="'+esc(c.role)+'">Activate</button>');
    if(c.can_switch_role)acts.push('<button type="button" class="subtle" data-conn-switch="'+esc(c.url)+'" data-conn-next-role="'+esc(nextRole)+'">'+esc(switchLabel)+'</button>');
    if(c.can_disconnect)acts.push('<button type="button" class="subtle" data-conn-disconnect="'+esc(c.url)+'">Disconnect</button>');
    if(c.can_remove)acts.push('<button type="button" class="subtle" data-conn-remove="'+esc(c.url)+'">Remove</button>');
    return '<div class="radar-item"><div class="radar-meta"><div><b>'+esc(c.name||c.url)+'</b> <span class="small muted">'+esc(c.url)+'</span> '+_connStatePill(c.state)+'</div><div class="small muted">'+esc(c.state_detail||c.source||'')+'</div></div><div class="radar-actions">'+acts.join('')+'</div></div>';
  };
  const brkConns=conns.filter(c=>c.role!=='coordinator');
  const coordConns=conns.filter(c=>c.role==='coordinator');
  if($('broker-connections-list'))setHtmlIfChanged($('broker-connections-list'),brkConns.length?brkConns.map(renderConnRow).join(''):'No Broker connections yet.');
  if($('coord-connections-count'))$('coord-connections-count').textContent=coordConns.length+' coordinator'+(coordConns.length===1?'':'s');
  if($('coord-connections-list'))setHtmlIfChanged($('coord-connections-list'),coordConns.length?coordConns.map(renderConnRow).join(''):'No remote Coordinator connections yet.');

  const lr=d.lan_radar||{};
  if($('radar-lan-status')){
    $('radar-lan-status').textContent=lr.running?('UDP :'+lr.port+' active'):(lr.error?('UDP error: '+lr.error):'UDP stopped');
    $('radar-lan-status').className='pill '+(lr.running?'good':(lr.error?'warn':''));
  }
  if($('radar-loopback-warn'))$('radar-loopback-warn').hidden=!d.loopback_only;

  const disc=d.discovered||[];
  setHtmlIfChanged($('radar-discovered-list'),disc.length?disc.map(p=>{
    const caps=_fmtCaps(p.capabilities);
    return '<div class="radar-item"><div class="radar-meta"><div><b>'+esc(p.name)+'</b> <span class="small muted">'+esc(p.address)+'</span></div><div class="small muted">'+esc(_fmtRoles(p.roles))+(caps?' · '+esc(caps):'')+' · Seen '+esc(_fmtAgo(p.last_seen))+'</div></div><div class="radar-actions"><button type="button" class="primary" data-radar-quick-connect="'+esc(p.address)+'" data-quick-role="broker">As Broker</button><button type="button" class="subtle" data-radar-quick-connect="'+esc(p.address)+'" data-quick-role="coordinator">As Coordinator</button></div></div>';
  }).join(''):'No LAN peers discovered yet.');
}

async function loadRadar(force){
  const d=await api(force?'/api/radar/state?scan=1':'/api/radar/state');
  renderRadar(d,false);
  return d;
}

$('radar-refresh-btn').onclick=async()=>{
  $('radar-connect-msg').textContent='Scanning LAN …';
  try{
    const d=await loadRadar(true);
    const disc=(d.discovered||[]).length,appr=(d.approved||[]).length;
    $('radar-connect-msg').textContent='Radar refreshed ('+disc+' LAN peer'+(disc===1?'':'s')+', '+appr+' approved)';
  }catch(err){$('radar-connect-msg').textContent=err.message}
};

async function connectPeerWithRole(address,role,msgEl){
  if(msgEl)msgEl.textContent='Connecting …';
  try{
    const res=await api('/api/radar/connect',{address:String(address||'').trim(),role});
    const st=res.link?res.link.status:'done';
    if(msgEl)msgEl.textContent=st==='approved'?'Connected & approved!':(st==='pending'?'Knock sent — awaiting approval on remote instance':'Status: '+st);
    if(res.state)renderRadar(res.state);
    await loadRoles(false).catch(()=>{});
    await loadFederation(false).catch(()=>{});
    if(brokerIndexVisible())await loadBrokerIndex().catch(()=>{});
  }catch(err){if(msgEl)msgEl.textContent=err.message;}
}
$('broker-connect-form').onsubmit=async e=>{
  e.preventDefault();
  await connectPeerWithRole($('broker-connect-target').value,'broker',$('broker-connect-msg'));
};
$('coord-connect-form').onsubmit=async e=>{
  e.preventDefault();
  await connectPeerWithRole($('coord-connect-target').value,'coordinator',$('coord-connect-msg'));
};

$('radar-fw-form').onsubmit=async e=>{
  e.preventDefault();
  $('radar-fw-msg').textContent='Saving …';
  try{
    const linesOf=id=>$(id).value.split(/\r?\n/).map(s=>s.trim()).filter(Boolean);
    const d=await api('/api/radar/firewall',{
      mode:$('fw-mode').value,
      max_peers:Number($('fw-max-peers').value),
      max_workers:Number($('fw-max-workers').value),
      max_coordinators:Number($('fw-max-coordinators').value),
      max_brokers:Number($('fw-max-brokers').value),
      lan_discovery:$('fw-lan-discovery').checked,
      lan_discovery_port:Number($('fw-lan-port').value),
      allowlist:linesOf('fw-allowlist'),
      denylist:linesOf('fw-denylist'),
    });
    clearDirtyForm('radar-fw-form');
    renderRadar(d,true);
    $('radar-fw-msg').textContent='Firewall policy saved';
  }catch(err){$('radar-fw-msg').textContent=err.message}
};

$('page-network').addEventListener('click',async e=>{
  const actBtn=e.target.closest('[data-radar-act]');
  if(actBtn){
    try{
      const res=await api('/api/radar/peers/'+encodeURIComponent(actBtn.dataset.peerId)+'/'+actBtn.dataset.radarAct,{});
      if(res.state)renderRadar(res.state);
      tick();
    }catch(err){alert(err.message)}
    return;
  }
  const pollBtn=e.target.closest('[data-radar-poll]');
  if(pollBtn){
    try{
      const res=await api('/api/radar/outbound/'+encodeURIComponent(pollBtn.dataset.radarPoll)+'/poll',{});
      if(res.state)renderRadar(res.state);
      if(brokerIndexVisible())loadBrokerIndex().catch(()=>{});
    }catch(err){alert(err.message)}
    return;
  }
  const connAct=e.target.closest('[data-conn-activate]');
  if(connAct){
    try{
      const res=await api('/api/connections/activate',{url:connAct.dataset.connActivate,role:connAct.dataset.connRole});
      if(res.state)renderRadar(res.state);
      await loadRoles(false).catch(()=>{});
      await loadFederation(false).catch(()=>{});
      if(brokerIndexVisible())await loadBrokerIndex().catch(()=>{});
    }catch(err){alert(err.message)}
    return;
  }
  const connSw=e.target.closest('[data-conn-switch]');
  if(connSw){
    try{
      const res=await api('/api/connections/switch-role',{url:connSw.dataset.connSwitch,role:connSw.dataset.connNextRole});
      if(res.state)renderRadar(res.state);
      await loadRoles(false).catch(()=>{});
      await loadFederation(false).catch(()=>{});
      if(brokerIndexVisible())await loadBrokerIndex().catch(()=>{});
    }catch(err){alert(err.message)}
    return;
  }
  const connDisc=e.target.closest('[data-conn-disconnect]');
  if(connDisc){
    try{
      const res=await api('/api/connections/disconnect',{url:connDisc.dataset.connDisconnect,remove:false});
      if(res.state)renderRadar(res.state);
      await loadRoles(false).catch(()=>{});
      await loadFederation(false).catch(()=>{});
      if(brokerIndexVisible())await loadBrokerIndex().catch(()=>{});
    }catch(err){alert(err.message)}
    return;
  }
  const connRem=e.target.closest('[data-conn-remove]');
  if(connRem){
    try{
      const res=await api('/api/connections/disconnect',{url:connRem.dataset.connRemove,remove:true});
      if(res.state)renderRadar(res.state);
      await loadRoles(false).catch(()=>{});
      await loadFederation(false).catch(()=>{});
      if(brokerIndexVisible())await loadBrokerIndex().catch(()=>{});
    }catch(err){alert(err.message)}
    return;
  }
  const qcBtn=e.target.closest('[data-radar-quick-connect]');
  if(qcBtn){
    const role=qcBtn.dataset.quickRole||'auto';
    connectPeerWithRole(qcBtn.dataset.radarQuickConnect,role,$('radar-connect-msg'));
  }
});

// ── Phase 9: Hardware Audit & First-Run Setup Wizard ────────────────────────
let wizardData=null,wizardStep=1,wizardSelectedPreset='laptop-cpu',wizardCheckedOnce=false;

function renderAuditInto(audit,gridEl,reasonsEl){
  if(!audit||!gridEl)return;
  const cpu=audit.cpu||{},ram=audit.ram||{},disk=audit.disk||{},rec=audit.recommendation||{},gpus=audit.gpus||{};
  const gpuNames=[];
  (gpus.nvidia&&gpus.nvidia.gpus||[]).forEach(g=>gpuNames.push('NVIDIA '+g.name+(g.vram_mib?' ('+(g.vram_mib/1024).toFixed(1)+' GB)':'')));
  (gpus.amd&&gpus.amd.gpus||[]).forEach(g=>gpuNames.push('AMD '+g.name+(g.vram_mib?' ('+(g.vram_mib/1024).toFixed(1)+' GB)':'')));
  if(gpus.apple_mps&&gpus.apple_mps.available)gpuNames.push('Apple Silicon MPS');
  (gpus.intel_vulkan&&gpus.intel_vulkan.intel_gpus||[]).forEach(n=>gpuNames.push('Intel '+n));
  const items=[
    ['OS / Arch',(audit.os&&audit.os.distro||'Unknown')+' ('+(audit.os&&audit.os.arch||'?')+')'],
    ['CPU',(cpu.model||'Unknown')+' · '+(cpu.logical_cores||'?')+' threads'],
    ['RAM',(ram.total_gib||0).toFixed(1)+' GB total ('+(ram.available_gib||0).toFixed(1)+' GB free)'],
    ['Disk Free',(disk.free_gib||0).toFixed(1)+' GB free'],
    ['GPU(s)',gpuNames.length?gpuNames.join('; '):'None detected (CPU only)'],
    ['Recommended Backend',(rec.backend||'cpu').toUpperCase()+' (~'+(rec.wheel_size_mb||250)+' MB)'+(rec.vulkan_available?' · Vulkan':'')],
    ['Recommended Preset',(rec.preset||'laptop-cpu')+' (role: '+(rec.role||'coordinator')+')'],
  ];
  gridEl.innerHTML=items.map(([k,v])=>'<div class="audit-kv"><div class="k">'+esc(k)+'</div><div class="v">'+esc(v)+'</div></div>').join('');
  if(reasonsEl){
    const lines=[...(rec.reasons||[]).map(r=>'• '+r),...(rec.warnings||[]).map(w=>'⚠ '+w)];
    reasonsEl.innerHTML=lines.map(l=>'<div>'+esc(l)+'</div>').join('');
  }
}

async function loadHardwareAudit(){
  try{
    const audit=await api('/api/hardware/audit');
    renderAuditInto(audit,$('hw-audit-grid'),$('hw-audit-reasons'));
  }catch(e){
    if($('hw-audit-grid'))$('hw-audit-grid').textContent='Hardware audit unavailable: '+e.message;
  }
}

function updateWizardStepUI(){
  for(let i=1;i<=5;i++){
    const el=$('wiz-step-'+i);
    if(el)el.hidden=(i!==wizardStep);
    const pill=document.querySelector('[data-wiz-pill="'+i+'"]');
    if(pill){
      pill.classList.toggle('active',i===wizardStep);
      pill.classList.toggle('done',i<wizardStep);
    }
  }
  $('wiz-back').hidden=(wizardStep===1);
  $('wiz-next').hidden=(wizardStep===5);
  $('wiz-finish').hidden=(wizardStep!==5);
}

function renderWizardPresets(presets,recommended){
  const grid=$('wiz-preset-grid');
  if(!grid)return;
  const list=Array.isArray(presets)?presets:[];
  grid.innerHTML=list.map(p=>{
    const name=p.name||p.id||'';
    const isRec=(name===recommended);
    const sel=(name===wizardSelectedPreset);
    const desc=p.description||'';
    const params=p.summary&&p.summary.total_params?((p.summary.total_params/1e6).toFixed(2)+'M params'):'';
    const mem=p.summary&&p.summary.est_ram_mb?('~'+Math.round(p.summary.est_ram_mb)+' MB'):'';
    return '<button type="button" class="wiz-preset-card'+(sel?' selected':'')+'" data-wiz-preset="'+esc(name)+'">'
      +'<div style="display:flex;justify-content:space-between;align-items:center;gap:6px"><b>'+esc(name)+'</b>'+(isRec?'<span class="pill">Recommended</span>':'')+'</div>'
      +'<div class="small muted" style="margin-top:4px">'+esc(desc)+'</div>'
      +(params||mem?'<div class="small" style="margin-top:6px;opacity:.85">'+esc([params,mem].filter(Boolean).join(' · '))+'</div>':'')
      +'</button>';
  }).join('');
}

async function openWizard(force=false){
  try{
    wizardData=await api('/api/wizard');
  }catch(e){return}
  if(!force&&wizardData.setup_completed)return;
  const rec=(wizardData.hardware_audit&&wizardData.hardware_audit.recommendation)||{};
  wizardStep=1;
  wizardSelectedPreset=wizardData.preset||rec.preset||'laptop-cpu';
  renderAuditInto(wizardData.hardware_audit,$('wiz-hw-grid'),$('wiz-hw-reasons'));
  $('wiz-instance-name').value=(wizardData.instance&&wizardData.instance.name)||'';
  const r=wizardData.roles||{};
  $('wiz-role').value=(r.broker&&!r.coordinator)?'broker':((r.worker&&!r.coordinator)?'worker':'coordinator');
  $('wiz-device').value=(wizardData.hardware&&wizardData.hardware.device)||rec.device_pref||'auto';
  renderWizardPresets(wizardData.presets,rec.preset);
  const fw=wizardData.firewall||{};
  $('wiz-fw-mode').value=fw.mode||'manual';
  $('wiz-fw-max-peers').value=fw.max_peers!=null?fw.max_peers:32;
  $('wiz-fw-lan').checked=fw.lan_discovery!==false;
  $('wiz-agent-mode').value='skip';
  updateWizardAgentFields();
  $('wiz-status').textContent='';
  updateWizardStepUI();
  $('wizard-modal').hidden=false;
}

function closeWizard(){if($('wizard-modal'))$('wizard-modal').hidden=true}

function updateWizardAgentFields(){
  const m=$('wiz-agent-mode').value;
  const show=(m==='openai_compatible'||m==='anthropic');
  ['wiz-ag-f1','wiz-ag-f2','wiz-ag-f3','wiz-ag-f4'].forEach(id=>{if($(id))$(id).hidden=!show});
  if($('wiz-ag-f3'))$('wiz-ag-f3').hidden=(m!=='openai_compatible');
}

if($('wiz-agent-mode'))$('wiz-agent-mode').onchange=updateWizardAgentFields;
if($('wiz-preset-grid'))$('wiz-preset-grid').addEventListener('click',e=>{
  const card=e.target.closest('[data-wiz-preset]');
  if(!card)return;
  wizardSelectedPreset=card.dataset.wizPreset;
  const rec=(wizardData&&wizardData.hardware_audit&&wizardData.hardware_audit.recommendation&&wizardData.hardware_audit.recommendation.preset)||'';
  renderWizardPresets(wizardData?wizardData.presets:[],rec);
});
if($('wiz-back'))$('wiz-back').onclick=()=>{if(wizardStep>1){wizardStep--;updateWizardStepUI()}};
if($('wiz-next'))$('wiz-next').onclick=()=>{if(wizardStep<5){wizardStep++;updateWizardStepUI()}};
if($('wiz-close-x'))$('wiz-close-x').onclick=closeWizard;
if($('open-wizard-btn'))$('open-wizard-btn').onclick=()=>openWizard(true);
if($('hw-open-wizard'))$('hw-open-wizard').onclick=()=>openWizard(true);
if($('hw-audit-refresh'))$('hw-audit-refresh').onclick=()=>loadHardwareAudit();

if($('wiz-skip'))$('wiz-skip').onclick=async()=>{
  $('wiz-status').textContent='Skipping …';
  try{await api('/api/wizard/complete',{skip:true});closeWizard()}catch(e){$('wiz-status').textContent=e.message}
};

if($('wiz-finish'))$('wiz-finish').onclick=async()=>{
  $('wiz-status').textContent='Saving setup …';
  const agMode=$('wiz-agent-mode').value;
  const payload={
    instance_name:$('wiz-instance-name').value.trim(),
    role:$('wiz-role').value,
    device:$('wiz-device').value,
    preset:wizardSelectedPreset,
    firewall:{
      mode:$('wiz-fw-mode').value,
      max_peers:Number($('wiz-fw-max-peers').value)||32,
      lan_discovery:$('wiz-fw-lan').checked,
    },
    agent:agMode==='skip'||agMode==='chatgpt_oauth'?{skip:true}:{
      provider_type:agMode,
      provider_name:$('wiz-agent-name').value.trim(),
      model:$('wiz-agent-model').value.trim(),
      base_url:$('wiz-agent-url').value.trim(),
      api_key_env:$('wiz-agent-key-env').value.trim(),
    },
  };
  try{
    await api('/api/wizard/complete',payload);
    closeWizard();
    rolesLoaded=false;
    loadRoles().catch(()=>{});
    loadHardwareAudit().catch(()=>{});
    if(typeof loadTraining==='function')loadTraining().catch(()=>{});
    if(typeof tick==='function')tick();
  }catch(e){$('wiz-status').textContent=e.message}
};

// Trigger hardware audit & first-run wizard check once authenticated
setTimeout(()=>{
  if(!wizardCheckedOnce){
    wizardCheckedOnce=true;
    loadHardwareAudit().catch(()=>{});
    openWizard(false).catch(()=>{});
  }
},600);


// ---- Corpus Builder ----
let cbBusy=false,cbSelected=null,ocBusy=false,ocReport=null,ocMix=[];
function renderOpenMix(){
  const box=$('oc-mix');box.replaceChildren();
  if(!ocMix.length){box.textContent='No new sources selected.';}
  ocMix.forEach((entry,i)=>{
    const row=document.createElement('div');row.className='controls';
    const name=document.createElement('span');name.textContent=entry.title+' · '+(entry.spec.download_hosts||['dumps.wikimedia.org']).join(', ');name.style.flex='1';row.append(name);
    const weight=document.createElement('input');weight.type='number';weight.min='0.001';weight.max='1000';weight.step='any';weight.value=entry.spec.weight;weight.style.width='90px';weight.setAttribute('aria-label','Weight for '+entry.title);
    weight.onchange=()=>{entry.spec.weight=Number(weight.value)};row.append(weight);
    const remove=document.createElement('button');remove.type='button';remove.textContent='Remove';remove.onclick=()=>{ocMix.splice(i,1);renderOpenMix()};row.append(remove);box.append(row);
  });
  $('oc-build').disabled=ocBusy||!ocMix.length||!!cbSelected&&cbSelected.status==='running';
}
async function inspectOpen(url){
  if(ocBusy)return;
  ocBusy=true;$('oc-inspect').disabled=true;$('oc-status').textContent='Reading public catalogue metadata…';
  $('oc-results').replaceChildren();ocReport=null;
  try{
    const r=await api('/api/data/builder',{action:'inspect',url,query:$('oc-query').value.trim(),text_field:$('oc-field').value.trim()||'text'});
    ocReport=r;const box=$('oc-results');
    if(r.kind==='source-index'){
      $('oc-status').textContent=r.notice+' (Last checked '+r.checked_on+')';
      for(const d of r.sources){
        const bt=document.createElement('button');bt.type='button';bt.textContent=d.title+' · '+d.note;bt.style.display='block';bt.style.margin='6px 0';
        bt.onclick=()=>{$('oc-url').value=d.index_url;$('oc-query').value=d.query||'';inspectOpen(d.index_url)};box.append(bt);
      }
    }else if(r.kind==='ckan-search'){
      $('oc-status').textContent=(r.count||0)+' matches · choose a dataset ('+r.datasets.length+' on this page)';
      for(const d of r.datasets){
        const bt=document.createElement('button');bt.type='button';bt.textContent=d.title+' · '+d.license;bt.style.display='block';bt.style.margin='6px 0';
        bt.onclick=()=>{$('oc-url').value=d.index_url;inspectOpen(d.index_url)};box.append(bt);
      }
      for(const [label,url] of [['Previous page',r.previous_url],['Next page',r.next_url]]){
        if(!url)continue;
        const b=document.createElement('button');b.type='button';b.textContent=label;b.onclick=()=>inspectOpen(url);box.append(b);
      }
    }else{
      $('oc-status').textContent=r.title+' · '+r.eligible_count+' eligible resources'+(r.truncated?' · showing first '+r.files.length:'');
      for(const f of r.files){
        const label=document.createElement('label');label.className='controls';label.style.margin='6px 0';
        const chk=document.createElement('input');chk.type='checkbox';chk.value=f.id;chk.disabled=!f.eligible;chk.setAttribute('data-resource','1');label.append(chk);
        const info=document.createElement('span');info.textContent=[f.title,f.format,f.license,f.language||"language unspecified",f.host,f.size_bytes!=null?cbGB(f.size_bytes):'size unknown',f.reason].filter(Boolean).join(' · ');
        label.append(info);box.append(label);
      }
      const add=document.createElement('button');add.type='button';add.textContent='Add checked resources to mix';add.disabled=!r.eligible_count;
      add.onclick=()=>{
        const ids=new Set([...box.querySelectorAll('input[data-resource]:checked')].map(e=>e.value));
        const picked=r.files.filter(f=>f.eligible&&ids.has(f.id));
        if(!picked.length){$('oc-status').textContent='Select at least one eligible resource.';return;}
        const spec={kind:'open',index_url:r.index_url,selection:Object.fromEntries(picked.map(f=>[f.id,f.pin])),text_field:picked[0].item.text_field,download_hosts:[...new Set(picked.map(f=>f.host))],weight:1};
        if(spec.download_hosts.length>24||ocMix.length>=32){$('oc-status').textContent='Too many hosts or sources; narrow the selection.';return;}
        ocMix.push({title:r.title+' ('+picked.length+' files)',spec});renderOpenMix();
        $('oc-status').textContent='Source added. Prepare the mix when ready.';
      };box.append(add);
    }
  }catch(e){$('oc-status').textContent=e.message}
  finally{ocBusy=false;$('oc-inspect').disabled=false;renderOpenMix()}
}
$('oc-inspect').onclick=()=>inspectOpen($('oc-url').value.trim());
$('oc-directory').onclick=()=>inspectOpen('');
$('oc-wiki').onclick=()=>{
  const wiki=$('cb-wiki').value.trim()||'dewiki',language=$('cb-language').value.trim()||'de';
  if(ocMix.length>=32)return;
  ocMix.push({title:'Wikimedia '+wiki,spec:{kind:'wikimedia',wiki,language,date:$('cb-date').value.trim()||'latest',weight:1}});renderOpenMix()
};
$('oc-build').onclick=()=>{
  try{
    if(!ocMix.length)return;
    const tokens=Math.round(Number($('hf-budget-m').value)*1e6);
    const target=$('cb-target').value?Math.round(Number($('cb-target').value)*1e9):Math.min(64e9,Math.max(4e6,tokens*8));
    const max=$('cb-download').value?Math.round(Number($('cb-download').value)*1e9):Math.min(64*1024**3,Math.max(512*1024**2,target*8));
    const sources=ocMix.map(entry=>entry.spec);
    if(sources.some(s=>!Number.isFinite(s.weight)||s.weight<=0||s.weight>1000))throw Error('Invalid source weights.');
    corpusAction('start',{spec:{target_bytes:target,max_download_bytes:max,language:$('oc-language').value.trim(),worker:$('cb-worker').value||null,preserve_mix:true,sources}});
  }catch(e){$('oc-status').textContent=e.message}
};
renderOpenMix();
const cbGB=n=>(Number(n||0)/1e9).toFixed(3)+' GB';
function cbSpec(){
  const target=Number($('cb-target').value||4);
  if(!Number.isFinite(target)||target<0.000001024||target>64)throw Error('Clean corpus target must be up to 64 GB.');
  const language=$('cb-language').value.trim(),custom=$('cb-sources').value.trim();
  const sources=custom?JSON.parse(custom):[{kind:'wikimedia',wiki:$('cb-wiki').value.trim(),date:$('cb-date').value.trim()||'latest',language:language}];
  if(!Array.isArray(sources)||!sources.length)throw Error('Provide a JSON array of sources.');
  const spec={target_bytes:Math.round(target*1e9),language,sources,worker:$('cb-worker').value||null};
  spec.max_download_bytes=$('cb-download').value?Math.round(Number($('cb-download').value)*1e9):Math.min(64*1024**3,Math.max(512*1024**2,spec.target_bytes*8));
  return spec
}
function renderCorpusBuilds(rows){
  const job=$('cb-jobs'),previous=job.value;
  const worker=$('cb-worker'),selected=worker.value;
  const names=Object.entries(lastState?.nodes||{}).filter(([,v])=>v.enabled&&v.online).map(([n])=>n);
  if(JSON.stringify([...worker.options].map(o=>o.value))!==JSON.stringify(['',...names])){
    worker.replaceChildren(new Option('Automatic · enabled workers',''),...names.map(n=>new Option(n,n)));
    if(names.includes(selected))worker.value=selected;
  }
  const ids=rows.map(r=>r.id);
  const old=Array.from(job.options).map(o=>o.value);
  const next=ids.length?ids:[''];
  if(JSON.stringify(old)!==JSON.stringify(next)){
    job.replaceChildren(...(rows.length?rows.map(r=>new Option(r.id+' · '+r.status,r.id)):[new Option('No builds','')]));
    if(ids.includes(previous))job.value=previous;
  }else if(rows.length){
    rows.forEach((r,i)=>{const label=r.id+' · '+r.status;if(job.options[i].textContent!==label)job.options[i].textContent=label});
  }
  cbSelected=rows.find(r=>r.id===job.value)||null;
  const s=cbSelected,running=rows.some(r=>r.status==='running');
  $('cb-start').disabled=running;
  $('oc-build').disabled=running||ocBusy||!ocMix.length;
  $('cb-prepare').disabled=running;
  $('cb-cancel').disabled=!s||s.status!=='running';
  $('cb-resume').disabled=!s||running||!['interrupted','cancelled','failed','underfilled'].includes(s.status)||(s.status==='underfilled'&&s.execution==='distributed');
  $('cb-activate').disabled=!s||!['complete','underfilled'].includes(s.status)||(s.status==='underfilled'&&!$('cb-partial').checked);
  if(!s){$('cb-status').textContent='No build selected.';$('cb-details').textContent='';$('cb-progress').value=0;return;}
  $('cb-progress').value=Math.min(1,(s.clean_bytes||0)/(s.target_bytes||1));
  $('cb-status').textContent=s.status+' · '+s.phase+' · '+cbGB(s.clean_bytes)+' / '+cbGB(s.target_bytes)+' clean text · '+(s.documents||0).toLocaleString()+' records · '+(s.tiles||0)+' tiles'+(s.message?' · '+s.message:'');
  $('cb-details').textContent=[s.source,s.url,s.downloaded_bytes!=null?'Current raw download: '+cbGB(s.downloaded_bytes)+(s.download_total?' / '+cbGB(s.download_total):''):'',s.download_rate?'Rate: '+(s.download_rate/1e6).toFixed(2)+' MB/s':'',s.duplicates!=null?'Exact duplicate records removed: '+s.duplicates:'',...(s.tasks||[]).map(t=>[t.id,t.worker||'awaiting worker',t.status,t.phase,cbGB(t.clean_bytes)+' / '+cbGB(t.target_bytes),t.download_total?'raw '+cbGB(t.downloaded_bytes)+' / '+cbGB(t.download_total):'',t.message].filter(Boolean).join(' · '))].filter(Boolean).join(' · ');
}
async function loadCorpusBuilds(){
  if(cbBusy||!$('cb-jobs'))return;
  cbBusy=true;
  try{const r=await api('/api/data/builder');renderCorpusBuilds(r.builds||[])}
  catch(e){$('cb-details').textContent=e.message}
  finally{cbBusy=false}
}
async function corpusAction(action,extra={}){
  $('cb-details').textContent='Submitting '+action+'…';
  try{
    const response=await api('/api/data/builder',{action,...extra});
    await loadCorpusBuilds();
    if(response.id&&['start','prepare'].includes(action)){$('cb-jobs').value=response.id;await loadCorpusBuilds();}
    if(action==='activate'){await loadHfDataPanel(true);$('cb-details').textContent='Prepared corpus activated. Start a new training run when ready.';}
  }catch(e){$('cb-details').textContent=e.message}
}
$('cb-start').onclick=()=>{try{corpusAction('start',{spec:cbSpec()})}catch(e){$('cb-details').textContent=e.message}};
$('cb-prepare').onclick=()=>{
  if(hfPanelState.dirty){$('cb-details').textContent='Save the source mix first.';return;}
  const extra={};
  if($('cb-worker').value)extra.worker=$('cb-worker').value;
  if($('cb-target').value)extra.target_bytes=Math.round(Number($('cb-target').value)*1e9);
  if($('cb-download').value)extra.max_download_bytes=Math.round(Number($('cb-download').value)*1e9);
  corpusAction('prepare',extra);
};
$('cb-refresh').onclick=loadCorpusBuilds;
$('cb-jobs').onchange=loadCorpusBuilds;
$('cb-partial').onchange=loadCorpusBuilds;
$('cb-resume').onclick=()=>corpusAction('resume',{id:$('cb-jobs').value});
$('cb-cancel').onclick=()=>corpusAction('cancel',{id:$('cb-jobs').value});
$('cb-activate').onclick=()=>{
  const budget=Math.round(Number($('hf-budget-m').value)*1e6);
  if(!Number.isSafeInteger(budget)||budget<1024){$('cb-details').textContent='Invalid token budget';return;}
  try{const data=readDataConfig(); if(!confirm('Activate this immutable prepared corpus for the next training run?'))return; corpusAction('activate',{id:$('cb-jobs').value,token_budget:budget,val_ratio:data.hf_dataset.val_ratio,seed:data.hf_dataset.seed,tokenizer_path:data.tokenizer.path,allow_partial:$('cb-partial').checked})}catch(e){$('cb-details').textContent=e.message}
};
$('cb-default').onclick=()=>{$('cb-sources').value=''};
$('cb-template').onclick=()=>{$('cb-sources').value=JSON.stringify([{kind:'json',index_url:'https://example.org/catalog.json',items_path:'/items',next_path:'/next',fields:{url:'url',size_bytes:'size',sha256:'sha256',license:'license',language:'language',id:'id'},defaults:{format:'jsonl.gz',text_field:'text'},download_hosts:[],weight:1}],null,2)};
setInterval(()=>{if(!document.hidden&&!$('page-data')?.hidden)loadCorpusBuilds()},3000);

// ---- Modular Hugging Face Data Provider UI ----
const HF_MIX_COLORS=['#147952','#2b6cb0','#b7791f','#805ad5','#c53030','#2c7a7b','#d69e2e','#3182ce'];
let hfPanelState={
  loaded:false,
  dataProvider:'local',
  presets:[],
  recommendation:null,
  modelParams:0,
  hf:{mode:'distributed',token_budget:80000000,seed:42,val_ratio:0.05,hf_token_env:'HF_TOKEN',sources:[]},
  lastManifest:null,
  localCorpus:null,localValRatio:0.05,tokenizerPath:'',tokenizerType:'byte',saved:null,dirty:false,
};

function setDataProviderTab(dp){
  const active=(dp==='huggingface')?'huggingface':'local';
  hfPanelState.dataProvider=active;
  const isHf=active==='huggingface';
  if($('data-panel-local'))$('data-panel-local').hidden=isHf;
  if($('data-panel-hf'))$('data-panel-hf').hidden=!isHf;
  $('data-remote-budget').hidden=!isHf;
  $('hf-val-ratio').max=isHf?'0.20':'0.95';
  $('hf-val-ratio').value=isHf?hfPanelState.hf.val_ratio:hfPanelState.localValRatio;
  $('data-split-hint').textContent=isHf?'Remote dataset manifest split (0.01–0.20).':'Local corpus split (0.01–0.95).';
  if($('dp-active-pill'))$('dp-active-pill').textContent=isHf?'Remote datasets':'Local';
  if($('dp-tab-local'))$('dp-tab-local').setAttribute('aria-selected',isHf?'false':'true');
  if($('dp-tab-hf'))$('dp-tab-hf').setAttribute('aria-selected',isHf?'true':'false');
  if(typeof refreshVisibleTileGrids==='function')requestAnimationFrame(refreshVisibleTileGrids);
}

function fmtUint32Size(tokens){
  const bytes=Math.max(0,Number(tokens)||0)*4;
  const mb=bytes/(1024*1024);
  if(mb>=1024)return (mb/1024).toFixed(2)+' GB';
  return mb.toFixed(1)+' MB';
}

function updateHfBudgetEstimate(){
  const el=$('hf-budget-estimate');
  if(!el)return;
  const tok=Math.round(Number($('hf-budget-m')?.value)*1e6);
  if(!Number.isSafeInteger(tok)||tok<1024||tok>10000000000000){el.textContent='Token budget must be 1,024–10 trillion tokens.';return;}
  hfPanelState.hf.token_budget=tok;
  const rec=hfPanelState.recommendation;
  const recTxt=rec?(' · Auto 20× recommendation for '+hfPanelState.modelParams.toLocaleString('en-US')+' params: '+(rec.recommended_tokens/1e6).toFixed(2)+'M tokens ('+fmtUint32Size(rec.recommended_tokens)+')'):'';
  el.textContent='Estimated uint32 tokenized size: '+fmtUint32Size(tok)+' ('+tok.toLocaleString('en-US')+' tokens)'+recTxt;
  renderHfMixer();
}

function renderHfPresets(){
  const el=$('hf-presets');
  if(!el)return;
  el.innerHTML=(hfPanelState.presets||[]).map((p,i)=>`<div class="hf-preset-card">
    <div class="hf-preset-head"><b>${esc(p.label||p.repo_id)}</b><span class="hf-badges"><span class="pill">${esc(p.license||'unknown')}</span>${p.gated?'<span class="pill hf-gated">gated</span>':''}</span></div>
    <div class="small muted">${esc(p.repo_id)} · ${esc(p.config||'default')} / ${esc(p.split||'train')}</div>
    <div class="small">${esc(p.description||'')}</div>
    <div style="margin-top:6px"><button type="button" data-hf-add-preset="${i}">+ Add to mix</button></div>
  </div>`).join('')||'<span class="muted">No curated presets available.</span>';
}

function renderHfMixer(){
  const bar=$('hf-mix-bar');
  const list=$('hf-mix-list');
  const sum=$('hf-mixer-summary');
  const warn=$('hf-gated-warn');
  if(!bar||!list)return;
  const srcs=hfPanelState.hf.sources||[];
  if(!srcs.length){
    bar.innerHTML='<div class="hf-mix-empty">No dataset sources selected</div>';
    list.innerHTML='<p class="small muted">Add a curated source, search the Hub, or import a bulk manifest.</p>';
    if(sum)sum.textContent='No datasets selected';
    if(warn)warn.hidden=true;
    return;
  }
  const totalW=srcs.reduce((a,s)=>a+Math.max(0.01,Number(s.weight)||1),0)||1;
  const budgetM=(hfPanelState.hf.token_budget||0)/1e6;
  bar.innerHTML=srcs.map((s,i)=>{
    const pct=(Math.max(0.01,Number(s.weight)||1)/totalW)*100;
    const col=HF_MIX_COLORS[i%HF_MIX_COLORS.length];
    return `<div class="hf-mix-seg" style="width:${pct.toFixed(2)}%;background:${col}" title="${esc(s.origin_repo||s.repo_id)}: ${pct.toFixed(1)}%"></div>`;
  }).join('');
  list.innerHTML=srcs.map((s,i)=>{
    const frac=Math.max(0.01,Number(s.weight)||1)/totalW;
    const pct=(frac*100).toFixed(1);
    const shareM=(budgetM*frac).toFixed(2);
    const col=HF_MIX_COLORS[i%HF_MIX_COLORS.length];
    return `<div class="hf-mix-row">
      <div class="hf-mix-info">
        <span class="hf-swatch" style="background:${col}"></span>
        <div>
          <b>${esc(s.origin_repo||s.repo_id)}</b> <span class="small muted">(${esc(s.origin_config||s.config||'default')} · ${esc(s.split||'train')} · field: ${esc(s.text_field||'text')})</span>
          <div class="small muted">${pct}% sampling weight · ~${shareM}M target tokens</div>
          <div class="controls" style="margin-top:4px">
            ${s.provider==='bulk'?'<span class="pill">'+(s.tiles||[]).length+' verified tiles</span>':`<label class="small">Revision <input data-hf-revision="${i}" value="${esc(s.revision||'main')}" size="10"></label>`}
            <label class="small">License allowlist <input data-hf-filter="license" data-hf-index="${i}" placeholder="public-domain, cc0" value="${esc((s.filters?.license||[]).join(', '))}"></label>
            <label class="small">Language allowlist <input data-hf-filter="language" data-hf-index="${i}" placeholder="de, en" value="${esc((s.filters?.language||[]).join(', '))}"></label>
          </div>
        </div>
      </div>
      <div class="hf-mix-controls">
        <input type="range" min="1" max="100" step="1" value="${Math.max(1,Math.round((Number(s.weight)||1)*10))}" data-hf-weight="${i}" aria-label="Weight for ${esc(s.repo_id)}">
        <button type="button" data-hf-remove="${i}" title="Remove dataset">✕</button>
      </div>
    </div>`;
  }).join('');
  if(sum)sum.textContent=srcs.length+' dataset'+(srcs.length===1?'':'s')+' · '+budgetM.toFixed(2)+'M tokens total';
  const gatedRepos=srcs.filter(s=>(hfPanelState.presets||[]).some(p=>p.repo_id===s.repo_id&&p.gated)||s.gated).map(s=>s.repo_id);
  if(warn){
    if(gatedRepos.length){
      warn.hidden=false;
      warn.textContent='Gated dataset selected ('+gatedRepos.join(', ')+'): the new prepared Hub importer currently accepts public datasets only.';
    }else{
      warn.hidden=true;
    }
  }
}

function addHfSource(src){
  const existing=(hfPanelState.hf.sources||[]).find(s=>s.repo_id===src.repo_id&&(s.config||'')===(src.config||''));
  if(existing){
    $('hf-save-status').textContent=src.repo_id+' is already in the corpus mix.';
    return;
  }
  markDataDirty();
  hfPanelState.hf.sources.push({
    repo_id:src.repo_id,
    config:src.config||'default',
    split:src.split||'train',
    text_field:src.text_field||'text',
    weight:Number(src.weight)||1.0,
    revision:src.revision||'main',
    provider:src.provider||'huggingface',
    ...(src.tiles?{tiles:clone(src.tiles)}:{}),
    ...(src.filters?{filters:clone(src.filters)}:{}),
  });
  renderHfMixer();
  refreshHfManifest().catch(()=>{});
}

async function refreshHfManifest(){
  const pre=$('hf-manifest-preview');
  if(!pre)return;
  if(!(hfPanelState.hf.sources||[]).length){
    hfPanelState.lastManifest=null;
    pre.textContent='Add at least one dataset source to generate a manifest.';
    return;
  }
  try{
    const r=await api('/api/data/hf/manifest',{hf_dataset:hfPanelState.hf});
    hfPanelState.lastManifest=r.manifest;
    pre.textContent=JSON.stringify(r.manifest,null,2);
    if($('hf-gated-warn')&&r.gated_warning){
      $('hf-gated-warn').hidden=false;
      $('hf-gated-warn').textContent=r.gated_warning;
    }
  }catch(err){
    hfPanelState.lastManifest=null;
    pre.textContent='Manifest error: '+err.message;
  }
}

async function loadHfDataPanel(force=false){
  if(hfPanelState.dirty&&!force)return;
  const [r,t]=await Promise.all([api('/api/data/hf/presets'),api('/api/training')]);
  const tr=t.training;
  hfPanelState.presets=r.presets||[];
  hfPanelState.recommendation=r.token_budget_recommendation||null;
  hfPanelState.modelParams=r.model_params||0;
  hfPanelState.hf=clone(tr.hf_dataset||r.hf_dataset||r.default_hf_dataset);
  hfPanelState.localCorpus=clone(tr.corpus);
  hfPanelState.localValRatio=Number((1-tr.hyperparameters.train_val_split).toFixed(8));
  hfPanelState.tokenizerPath=tr.tokenizer.path||'';
  hfPanelState.tokenizerType=tr.tokenizer.type;
  hfPanelState.loaded=true;
  hfPanelState.dirty=false;
  setDataProviderTab(tr.data_provider||'local');
  $('hf-budget-m').value=hfPanelState.hf.token_budget/1e6;
  $('hf-seed').value=hfPanelState.hf.seed??42;
  $('hf-token-env').value=hfPanelState.hf.hf_token_env??'HF_TOKEN';
  $('data-tokenizer-path').value=hfPanelState.tokenizerPath;
  $('data-tokenizer-path').disabled=tr.tokenizer.type!=='bpe';
  $('data-tokenizer-hint').textContent=tr.tokenizer.type==='bpe'?'Coordinator path to tokenizer.json; leave blank to resolve or train automatically.':'Byte tokenizer is built in; change type under Training Configuration.';
  $('data-corpus-source').value=tr.corpus.source;
  $('data-corpus-path').value=tr.corpus.path;
  $('data-shards-dir').value=tr.corpus.shards_dir;
  $('data-min-bytes').value=tr.corpus.min_bytes;
  $('data-max-bytes').value=tr.corpus.max_bytes;
  document.querySelectorAll('input[name="hf-mode"]').forEach(el=>{el.checked=(el.value===(hfPanelState.hf.mode||'distributed'));});
  hfPanelState.saved=clone({data_provider:tr.data_provider, hf_dataset:hfPanelState.hf,corpus:tr.corpus,tokenizer:{path:tr.tokenizer.path},hyperparameters:{train_val_split:tr.hyperparameters.train_val_split}});
  renderHfPresets();updateHfBudgetEstimate();await refreshHfManifest();
}
function markDataDirty(){if(hfPanelState.loaded)hfPanelState.dirty=true}
function readDataConfig(){
  const local=hfPanelState.dataProvider==='local';
  const ratio=Number($('hf-val-ratio').value);
  if(!Number.isFinite(ratio)||ratio<0.01||ratio>(local?0.95:0.20))throw Error('Invalid validation split.');
  const path=$('data-tokenizer-path').value.trim();
  const data={data_provider:hfPanelState.dataProvider,tokenizer:{path: hfPanelState.tokenizerType==='bpe'?path:hfPanelState.tokenizerPath}};
  if(local){
    data.corpus={source:$('data-corpus-source').value,path:$('data-corpus-path').value.trim(),shards_dir:$('data-shards-dir').value.trim(),min_bytes:Number($('data-min-bytes').value),max_bytes:Number($('data-max-bytes').value)};
    if(!Number.isSafeInteger(data.corpus.min_bytes)||!Number.isSafeInteger(data.corpus.max_bytes)||data.corpus.min_bytes<64||data.corpus.max_bytes<data.corpus.min_bytes)throw Error('Invalid local corpus limits.');
    data.hyperparameters={train_val_split:Number((1-ratio).toFixed(8))};
  }else{
    const budget=Math.round(Number($('hf-budget-m').value)*1e6),seed=Number($('hf-seed').value);
    if(!Number.isSafeInteger(budget)||budget<1024||budget>10000000000000)throw Error('Invalid token budget.');
    if(!Number.isSafeInteger(seed)||seed<0||seed>2147483647)throw Error('Invalid dataset seed.');
    data.hf_dataset={...clone(hfPanelState.hf),mode:'prepared',token_budget:budget,val_ratio:ratio,seed,hf_token_env:$('hf-token-env').value.trim()};
  }
  return data;
}
function dataPatch(next,saved){
  const patch={};
  for(const [k,v] of Object.entries(next)){
    if(v&&typeof v==='object'&&!Array.isArray(v)){
      const child=dataPatch(v,saved?.[k]);if(Object.keys(child).length)patch[k]=child;
    }else if(JSON.stringify(v)!==JSON.stringify(saved?.[k]))patch[k]=v;
  }
  return patch
}
function chooseDataProvider(dp){
  if(!hfPanelState.loaded)return;
  setDataProviderTab(dp);markDataDirty()
}
$('dp-tab-local').onclick=()=>chooseDataProvider('local');
$('dp-tab-hf').onclick=()=>chooseDataProvider('huggingface');
$('data-discard').onclick=()=>loadHfDataPanel(true).then(()=>$('hf-save-status').textContent='Data draft discarded.').catch(e=>$('hf-save-status').textContent=e.message);
$('page-data').addEventListener('input',e=>{if(e.target.matches('input,select,textarea')&&!e.target.closest('#corpus-builder-card')&&e.target.type!=='file'&&e.target.type!=='search')markDataDirty()});
if($('hf-presets'))$('hf-presets').onclick=e=>{
  const btn=e.target.closest('[data-hf-add-preset]');
  if(!btn)return;
  const p=hfPanelState.presets[Number(btn.dataset.hfAddPreset)];
  if(p)addHfSource(p);
};

if($('hf-mix-list')){
  $('hf-mix-list').addEventListener('input',e=>{
    const inp=e.target.closest('[data-hf-weight]');
    if(!inp)return;
    const idx=Number(inp.dataset.hfWeight);
    if(hfPanelState.hf.sources[idx]){
      hfPanelState.hf.sources[idx].weight=Math.max(0.1,Number(inp.value)/10);
      renderHfMixer();
    }
  });
  $('hf-mix-list').addEventListener('change',e=>{
    const f=e.target.closest('[data-hf-filter]');
    const rev=e.target.closest('[data-hf-revision]');
    if(f){
      const src=hfPanelState.hf.sources[Number(f.dataset.hfIndex)];
      if(src){
        src.filters=src.filters||{};
        const values=f.value.split(',').map(x=>x.trim()).filter(Boolean);
        if(values.length)src.filters[f.dataset.hfFilter]=values;else delete src.filters[f.dataset.hfFilter];
        src.provider=src.provider||'huggingface';
      }
    }
    if(rev){
      const src=hfPanelState.hf.sources[Number(rev.dataset.hfRevision)];
      if(src){src.revision=rev.value.trim()||'main';src.provider=src.provider||'huggingface';}
    }
    if(f||rev||e.target.closest('[data-hf-weight]'))refreshHfManifest().catch(()=>{});
  });
  $('hf-mix-list').onclick=e=>{
    const btn=e.target.closest('[data-hf-remove]');
    if(!btn)return;
    markDataDirty();hfPanelState.hf.sources.splice(Number(btn.dataset.hfRemove),1);
    renderHfMixer();
    refreshHfManifest().catch(()=>{});
  };
}

if($('hf-budget-m'))$('hf-budget-m').addEventListener('input',updateHfBudgetEstimate);
if($('hf-budget-m'))$('hf-budget-m').addEventListener('change',()=>refreshHfManifest().catch(()=>{}));
if($('hf-val-ratio'))$('hf-val-ratio').addEventListener('input',()=>{const v=Number($('hf-val-ratio').value);if(hfPanelState.dataProvider==='local')hfPanelState.localValRatio=v;else hfPanelState.hf.val_ratio=v;});
$('hf-val-ratio').addEventListener('change',()=>{if(hfPanelState.dataProvider==='huggingface')refreshHfManifest().catch(()=>{})});
if($('hf-seed'))$('hf-seed').addEventListener('change',()=>{hfPanelState.hf.seed=Math.max(0,Math.round(Number($('hf-seed').value)||0));refreshHfManifest().catch(()=>{});});
if($('hf-token-env'))$('hf-token-env').addEventListener('change',()=>{hfPanelState.hf.hf_token_env=$('hf-token-env').value.trim();});
document.querySelectorAll('input[name="hf-mode"]').forEach(el=>{
  el.addEventListener('change',()=>{if(el.checked){hfPanelState.hf.mode=el.value;refreshHfManifest().catch(()=>{});}});
});

if($('hf-budget-auto'))$('hf-budget-auto').onclick=()=>{
  const rec=hfPanelState.recommendation;
  if(!rec)return;
  const m=rec.recommended_tokens/1e6;markDataDirty();
  if($('hf-budget-m'))$('hf-budget-m').value=m;
  hfPanelState.hf.token_budget=rec.recommended_tokens;
  updateHfBudgetEstimate();
  refreshHfManifest().catch(()=>{});
};

async function runHfSearch(){
  const q=($('hf-search-input')?.value||'').trim();
  const st=$('hf-search-status');
  const box=$('hf-search-results');
  if(!box)return;
  if(st)st.textContent='Searching Hugging Face Hub…';
  try{
    const r=await api('/api/data/hf/search?q='+encodeURIComponent(q)+'&limit=10');
    const items=r.results||[];
    if(st)st.textContent=items.length?(items.length+' dataset(s) found'):'No matching datasets found.';
    box.innerHTML=items.map((it,i)=>`<div class="hf-result-row">
      <div>
        <b>${esc(it.repo_id)}</b>
        <span class="hf-badges"><span class="pill">${esc(it.license||'unknown')}</span>${it.gated?'<span class="pill hf-gated">gated</span>':''}<span class="small muted">↓ ${(it.downloads||0).toLocaleString('en-US')}</span></span>
        <div class="small muted">${esc(it.description||'')}</div>
      </div>
      <button type="button" data-hf-add-result="${esc(it.repo_id)}">+ Add</button>
    </div>`).join('');
  }catch(err){
    if(st)st.textContent='Hugging Face Hub unreachable: '+err.message;
    box.innerHTML='';
  }
}

if($('hf-search-btn'))$('hf-search-btn').onclick=()=>{runHfSearch();};
if($('hf-search-input'))$('hf-search-input').addEventListener('keydown',e=>{if(e.key==='Enter'){e.preventDefault();runHfSearch();}});
if($('hf-search-results'))$('hf-search-results').onclick=async e=>{
  const btn=e.target.closest('[data-hf-add-result]');
  if(!btn)return;
  const rid=btn.dataset.hfAddResult;
  btn.disabled=true;
  try{
    const info=await api('/api/data/hf/info?repo_id='+encodeURIComponent(rid));
    addHfSource({
      repo_id:rid,
      config:info.suggested_config||'default',
      split:info.suggested_split||'train',
      text_field:info.suggested_text_field||'text',
      gated:!!info.gated,
      revision:info.revision||'main',
    });
  }catch(_){
    addHfSource({repo_id:rid,config:'default',split:'train',text_field:'text'});
  }finally{
    btn.disabled=false;
  }
};

if($('bulk-manifest-add'))$('bulk-manifest-add').onclick=async()=>{
  const status=$('bulk-manifest-status');const file=$('bulk-manifest-file')?.files?.[0];
  if(!file){status.textContent='Select a JSON manifest first.';return;}
  if(file.size>2*1024*1024){status.textContent='Manifest exceeds 2 MB.';return;}
  try{
    const input=JSON.parse(await file.text());
    const sources=Array.isArray(input)?input:(input.sources||[input]);
    if(!Array.isArray(sources)||sources.length<1||sources.some(s=>s.provider!=='bulk'))throw new Error('Expected bulk source objects.');
    // Validate via the same manifest endpoint before modifying the panel's mix.
    const candidate=clone(hfPanelState.hf);
    candidate.sources=[...candidate.sources,...sources];
    await api('/api/data/hf/manifest',{hf_dataset:candidate});
    for(const src of sources)addHfSource(src);
    status.textContent='Manifest added. Review the mix and save.';
  }catch(err){status.textContent='Import failed: '+err.message;}
};

if($('hf-manifest-refresh'))$('hf-manifest-refresh').onclick=()=>{refreshHfManifest();};
if($('hf-manifest-copy'))$('hf-manifest-copy').onclick=async()=>{
  if(!hfPanelState.lastManifest)return;
  try{
    await navigator.clipboard.writeText(JSON.stringify(hfPanelState.lastManifest,null,2));
    $('hf-save-status').textContent='Manifest copied to clipboard.';
  }catch(_){
    $('hf-save-status').textContent='Copy failed; select text in the preview box.';
  }
};

if($('hf-save-btn'))$('hf-save-btn').onclick=async()=>{
  const st=$('hf-save-status');
  if(st)st.textContent='Saving data provider…';
  try{
    if(!hfPanelState.loaded)throw Error('Data configuration is not loaded.');
    const next=readDataConfig(),patch=dataPatch(next,hfPanelState.saved);
    if(Object.keys(patch).length)await api('/api/training',{training:patch});
    await loadHfDataPanel(true);
    if(typeof loadTraining==='function')await loadTraining(false);
    if(typeof tick==='function')tick();
    if(st)st.textContent='Saved data configuration ('+next.data_provider+').';
  }catch(err){
    if(st)st.textContent='Save failed: '+err.message;
  }
};

// --- Relational Space-Filling Tiling Grid Engine ---
const TILE_STORAGE_PREFIX = 'tn.tileLayout.v2:';
const TILE_GRID_COLS = 12;
const TILE_GRID_GAP = 10;
const TILE_MIN_COLS = 2;
const TILE_COLLAPSED_HEIGHT = 56;
const TILE_MIN_HEIGHT = 56;
const TILE_MAX_HEIGHT = 1600;
const TILE_MIN_EXPANDED_ROW_HEIGHT = 176;
const tileLayouts = new Map();
let tileResizeObserver = null;
let tileDragState = null;

function tileGridId(grid, idx) {
  if (grid.dataset.gridId) return grid.dataset.gridId;
  const pageEl = grid.closest('.page');
  const id = (pageEl ? pageEl.id : 'grid') + '-' + (idx || 0);
  grid.dataset.gridId = id;
  return id;
}

function tileCardId(card, idx) {
  if (card.dataset.collapsible) return card.dataset.collapsible;
  if (card.id) return card.id;
  const id = 'tile-' + idx;
  card.dataset.collapsible = id;
  return id;
}

function tileThresholds(card) {
  // Compact auto-hide thresholds: only genuinely small/shrunk tiles hide body content.
  // Default stretched tiles in the filled grid always exceed these thresholds.
  const rawW = Number(card.dataset.minW);
  const rawH = Number(card.dataset.minH);
  const minW = rawW ? Math.min(rawW, 210) : 180;
  const minH = rawH ? Math.min(rawH, 125) : 112;
  const minArea = Math.round(minW * minH * 0.85);
  return { minW, minH, minArea };
}

function loadGridState(gid) {
  if (tileLayouts.has(gid)) return tileLayouts.get(gid);
  let state = { order: [], tiles: {} };
  try {
    const raw = localStorage.getItem(TILE_STORAGE_PREFIX + gid);
    if (raw) {
      const parsed = JSON.parse(raw);
      if (parsed && typeof parsed === 'object') {
        state = {
          order: Array.isArray(parsed.order) ? parsed.order : [],
          tiles: parsed.tiles && typeof parsed.tiles === 'object' ? parsed.tiles : {},
        };
      }
    }
  } catch {}
  tileLayouts.set(gid, state);
  return state;
}

function saveGridState(grid) {
  const gid = grid.dataset.gridId;
  if (!gid) return;
  const state = loadGridState(gid);
  const cards = Array.from(grid.querySelectorAll(':scope > .collapsible-card'));
  state.order = cards.map((c, i) => tileCardId(c, i));
  try {
    localStorage.setItem(TILE_STORAGE_PREFIX + gid, JSON.stringify(state));
  } catch {}
}

function applySavedOrder(grid) {
  const gid = grid.dataset.gridId;
  const state = loadGridState(gid);
  if (!state.order || !state.order.length) return;
  const cards = Array.from(grid.querySelectorAll(':scope > .collapsible-card'));
  const byId = new Map(cards.map((c, i) => [tileCardId(c, i), c]));
  const ordered = [];
  for (const id of state.order) {
    if (byId.has(id)) {
      ordered.push(byId.get(id));
      byId.delete(id);
    }
  }
  for (const remaining of byId.values()) ordered.push(remaining);
  for (const card of ordered) grid.appendChild(card);
}

function defaultColsForCount(count, gridWidth) {
  if (count <= 1) return 12;
  if (count === 2) return 6;
  if (count === 3) return gridWidth >= 980 ? 4 : 6;
  if (count === 4) return 6;
  if (count <= 6) return gridWidth >= 980 ? 4 : 6;
  return gridWidth >= 1180 ? 3 : 4;
}

function normalizeRowSpans(desiredSpans) {
  const total = desiredSpans.reduce((a, b) => a + b, 0);
  if (!desiredSpans.length) return [];
  if (total === TILE_GRID_COLS) return desiredSpans.slice();
  const scale = TILE_GRID_COLS / Math.max(total, 1);
  const raw = desiredSpans.map(s => Math.max(TILE_MIN_COLS, s * scale));
  const floored = raw.map(v => Math.floor(v));
  let sum = floored.reduce((a, b) => a + b, 0);
  const remainders = raw.map((v, i) => ({ i, rem: v - floored[i] }));
  if (sum < TILE_GRID_COLS) {
    remainders.sort((a, b) => b.rem - a.rem);
    let idx = 0;
    while (sum < TILE_GRID_COLS) {
      floored[remainders[idx % remainders.length].i]++;
      sum++;
      idx++;
    }
  } else if (sum > TILE_GRID_COLS) {
    remainders.sort((a, b) => a.rem - b.rem);
    let guard = 0;
    while (sum > TILE_GRID_COLS && guard < 48) {
      for (const r of remainders) {
        if (sum <= TILE_GRID_COLS) break;
        if (floored[r.i] > TILE_MIN_COLS) {
          floored[r.i]--;
          sum--;
        }
      }
      guard++;
    }
  }
  return floored;
}

function fireTileRevealHooks(card, isResize) {
  const key = card.dataset.collapsible || '';
  if (key === 'overview-loss' && lastState) {
    requestAnimationFrame(() => draw(lastState.curves || {}));
  } else if (!isResize && key === 'net-index') {
    loadBrokerIndex().catch(() => {});
  } else if (!isResize && key.startsWith('agent-') && !agentConfig) {
    loadAgentConfig().catch(() => {});
  }
}

function evaluateTileScore(card, width, height) {
  const { minW, minH, minArea } = tileThresholds(card);
  const isMobile = window.innerWidth <= 760;
  const grid = card.closest('.card-grid');
  const gid = grid ? grid.dataset.gridId : '';
  const tid = card.dataset.collapsible || card.id || '';
  const saved = gid ? (loadGridState(gid).tiles[tid] || null) : null;
  const manuallyCollapsed = !!(saved && saved.expanded === false);

  let visible;
  let score = 0;
  if (manuallyCollapsed) {
    visible = false;
    score = 0.0;
  } else if (isMobile) {
    visible = true;
    score = 1.0;
  } else {
    if (width <= 0 || height <= 0) return;
    const wRatio = width / minW;
    const hRatio = height / minH;
    const areaRatio = (width * height) / minArea;
    score = Math.min(wRatio, hRatio);
    visible = score >= 1.0 && areaRatio >= 1.0;
  }

  const prevVisible = card.classList.contains('content-visible');
  card.dataset.sizeScore = score.toFixed(2);
  card.classList.toggle('content-visible', visible);
  card.classList.toggle('is-expanded', visible);

  const hdr = card.querySelector(':scope > .card-header');
  if (hdr) hdr.setAttribute('aria-expanded', String(visible));

  const hint = card.querySelector(':scope > .card-header .tile-size-hint');
  if (hint) {
    if (card.classList.contains('is-resizing')) {
      hint.textContent = Math.round(width) + '×' + Math.round(height) + (visible ? ' · open' : ' · compact');
    } else {
      hint.textContent = visible ? '' : 'Expand or drag ↘';
    }
  }

  if (visible && !prevVisible) {
    fireTileRevealHooks(card, false);
  } else if (visible && prevVisible && (card.dataset.collapsible === 'overview-loss')) {
    fireTileRevealHooks(card, true);
  }
}

function layoutTileGrid(grid) {
  if (!grid || grid._layingOut) return;
  if (grid.offsetParent === null || grid.closest('.page[hidden]')) return;
  grid._layingOut = true;
  try {
    const gid = grid.dataset.gridId || tileGridId(grid, 0);
    const state = loadGridState(gid);
    const allCards = Array.from(grid.querySelectorAll(':scope > .collapsible-card'));
    const visibleCards = allCards.filter(c => !c.hidden && getComputedStyle(c).display !== 'none');
    if (!visibleCards.length) return;

    const isMobile = window.innerWidth <= 760;
    const gridRect = grid.getBoundingClientRect();
    const gridWidth = gridRect.width || window.innerWidth || 1024;
    const fallbackCols = defaultColsForCount(visibleCards.length, gridWidth);

    if (isMobile) {
      for (const card of visibleCards) {
        card.style.gridColumn = 'span 12';
        card.style.gridRow = '';
        card.style.height = '';
        card.style.minHeight = '';
        card.style.alignSelf = '';
        evaluateTileScore(card, gridWidth, card.getBoundingClientRect().height || 0);
      }
      return;
    }

    const bodyEl = grid.closest('.workspace-body');
    const padBottom = bodyEl ? (parseFloat(getComputedStyle(bodyEl).paddingBottom) || 16) : 16;
    const availHeight = Math.max(300, Math.floor(window.innerHeight - gridRect.top - padBottom));

    // Determine desired span and expansion state for each visible tile (expanded by default)
    const specs = visibleCards.map((card, i) => {
      const tid = tileCardId(card, i);
      const saved = state.tiles[tid] || {};
      const defaultCols = Number(card.dataset.defaultCols) || fallbackCols;
      const defaultExpanded = card.dataset.defaultExpanded !== 'false';
      const isExpanded = saved.expanded !== undefined ? !!saved.expanded : defaultExpanded;
      const hasCustomHeight = typeof saved.heightPx === 'number' && saved.heightPx > 0;
      const hasCustomCols = typeof saved.colSpan === 'number' && saved.colSpan >= TILE_MIN_COLS;

      let desiredCols;
      if (hasCustomCols) {
        desiredCols = Math.max(TILE_MIN_COLS, Math.min(TILE_GRID_COLS, Math.round(saved.colSpan)));
      } else {
        desiredCols = Math.max(TILE_MIN_COLS, Math.min(TILE_GRID_COLS, defaultCols));
      }

      const heightPx = hasCustomHeight
        ? Math.max(TILE_MIN_HEIGHT, Math.min(TILE_MAX_HEIGHT, Math.round(saved.heightPx)))
        : null;

      return { card, tid, desiredCols, heightPx, hasCustomHeight, isExpanded };
    });

    // Pack tiles into rows whose desired spans fit in 12 columns, then normalize every row to sum to 12
    const rows = [];
    let currentRow = [];
    let currentSum = 0;
    for (const spec of specs) {
      if (currentRow.length > 0 && currentSum + spec.desiredCols > TILE_GRID_COLS) {
        rows.push(currentRow);
        currentRow = [spec];
        currentSum = spec.desiredCols;
      } else {
        currentRow.push(spec);
        currentSum += spec.desiredCols;
      }
    }
    if (currentRow.length > 0) rows.push(currentRow);

    // Compute row heights so default expanded rows stretch edge-to-edge vertically,
    // and shrink proportionally when many tiles share the area.
    const totalGaps = Math.max(0, rows.length - 1) * TILE_GRID_GAP;
    let fixedHeightSum = totalGaps;
    const rowMeta = rows.map(row => {
      const allCustom = row.every(s => s.hasCustomHeight);
      const anyExpanded = row.some(s => s.isExpanded);
      if (allCustom) {
        const h = Math.max(...row.map(s => s.heightPx));
        fixedHeightSum += h;
        return { kind: 'fixed', height: h };
      }
      if (!anyExpanded && row.every(s => !s.hasCustomHeight)) {
        fixedHeightSum += TILE_COLLAPSED_HEIGHT;
        return { kind: 'collapsed', height: TILE_COLLAPSED_HEIGHT };
      }
      const customMin = row.reduce((m, s) => (s.hasCustomHeight ? Math.max(m, s.heightPx) : m), 0);
      return { kind: 'flex', minHeight: customMin, height: 0 };
    });

    const flexIndices = rowMeta.map((m, idx) => (m.kind === 'flex' ? idx : -1)).filter(idx => idx >= 0);
    if (flexIndices.length > 0) {
      const remaining = availHeight - fixedHeightSum;
      const baseH = Math.max(TILE_MIN_EXPANDED_ROW_HEIGHT, Math.floor(remaining / flexIndices.length));
      let extra = remaining > baseH * flexIndices.length ? (remaining - baseH * flexIndices.length) : 0;
      for (const idx of flexIndices) {
        let h = baseH + (extra > 0 ? 1 : 0);
        if (extra > 0) extra--;
        if (rowMeta[idx].minHeight > h) h = rowMeta[idx].minHeight;
        rowMeta[idx].height = h;
      }
    }

    const sigParts = [String(Math.round(gridWidth)), String(Math.round(availHeight))];
    let layoutMutated = false;
    for (let rIdx = 0; rIdx < rows.length; rIdx++) {
      const row = rows[rIdx];
      const rHeight = rowMeta[rIdx].height;
      const spans = normalizeRowSpans(row.map(s => s.desiredCols));
      for (let i = 0; i < row.length; i++) {
        const s = row[i];
        const colVal = 'span ' + spans[i];
        const rowVal = '';
        let tileH;
        let alignVal = '';
        if (s.hasCustomHeight) {
          tileH = s.heightPx;
        } else if (!s.isExpanded) {
          tileH = TILE_COLLAPSED_HEIGHT;
          alignVal = 'start';
        } else {
          tileH = rHeight;
        }
        const hVal = tileH + 'px';
        const minHVal = tileH + 'px';
        sigParts.push(s.tid + ':' + colVal + ':' + hVal + ':' + alignVal);
        if (s.card.style.gridColumn !== colVal) { s.card.style.gridColumn = colVal; layoutMutated = true; }
        if (s.card.style.gridRow !== rowVal) { s.card.style.gridRow = rowVal; layoutMutated = true; }
        if (s.card.style.height !== hVal) { s.card.style.height = hVal; layoutMutated = true; }
        if (s.card.style.minHeight !== minHVal) { s.card.style.minHeight = minHVal; layoutMutated = true; }
        if (s.card.style.alignSelf !== alignVal) { s.card.style.alignSelf = alignVal; layoutMutated = true; }
        const actualStr = String(spans[i]);
        if (s.card.dataset.actualCols !== actualStr) { s.card.dataset.actualCols = actualStr; layoutMutated = true; }
      }
    }
    const layoutSig = sigParts.join('|');
    if (!layoutMutated && grid._lastLayoutSig === layoutSig) return;
    grid._lastLayoutSig = layoutSig;

    // Re-evaluate scores after layout settles
    requestAnimationFrame(() => {
      if (grid.offsetParent === null) return;
      for (const s of specs) {
        const rect = s.card.getBoundingClientRect();
        if (rect.width > 0 && rect.height > 0) {
          evaluateTileScore(s.card, rect.width, rect.height);
        }
      }
    });
  } finally {
    grid._layingOut = false;
  }
}

function toggleCollapsibleCard(card, force) {
  if (!card) return;
  const grid = card.closest('.card-grid');
  if (!grid) return;
  const gid = grid.dataset.gridId || tileGridId(grid, 0);
  const tid = card.dataset.collapsible || card.id || '';
  const state = loadGridState(gid);
  const currentlyOpen = card.classList.contains('content-visible') || card.classList.contains('is-expanded');
  const expand = typeof force === 'boolean' ? force : !currentlyOpen;
  const { minH } = tileThresholds(card);
  const prev = state.tiles[tid] || {};

  if (expand) {
    const targetHeight = prev.heightPx && prev.heightPx >= minH ? prev.heightPx : null;
    state.tiles[tid] = {
      ...prev,
      expanded: true,
      colSpan: prev.colSpan || null,
      heightPx: targetHeight,
    };
  } else {
    state.tiles[tid] = { ...prev, expanded: false, heightPx: null };
  }

  grid._lastLayoutSig = '';
  layoutTileGrid(grid);
  saveGridState(grid);
}

function attachTileResize(card, handle, axis) {
  handle.addEventListener('pointerdown', e => {
    if (e.button !== 0) return;
    const grid = card.closest('.card-grid');
    if (!grid || window.innerWidth <= 760) return;
    e.preventDefault();
    e.stopPropagation();

    const gid = grid.dataset.gridId || tileGridId(grid, 0);
    const tid = card.dataset.collapsible || card.id || '';
    const state = loadGridState(gid);
    const startRect = card.getBoundingClientRect();
    const gridRect = grid.getBoundingClientRect();
    const colWidth = Math.max(gridRect.width / TILE_GRID_COLS, 24);
    const startColSpan = Number(card.dataset.actualCols) || Math.max(TILE_MIN_COLS, Math.round(startRect.width / colWidth));
    const startX = e.clientX;
    const startY = e.clientY;
    const startH = startRect.height;

    handle.setPointerCapture(e.pointerId);
    card.classList.add('is-resizing');
    document.body.classList.add('tile-dragging-resize');

    const onMove = ev => {
      const dx = ev.clientX - startX;
      const dy = ev.clientY - startY;
      const nextCols = Math.max(TILE_MIN_COLS, Math.min(TILE_GRID_COLS, Math.round(startColSpan + dx / colWidth)));
      const nextH = axis === 'x'
        ? (state.tiles[tid]?.heightPx ?? (card.classList.contains('content-visible') ? Math.round(startH) : null))
        : Math.max(TILE_MIN_HEIGHT, Math.min(TILE_MAX_HEIGHT, Math.round(startH + dy)));

      const { minH } = tileThresholds(card);
      const nextExpanded = nextH !== null ? nextH >= minH : card.classList.contains('content-visible');
      state.tiles[tid] = {
        ...(state.tiles[tid] || {}),
        colSpan: nextCols,
        heightPx: nextH,
        expanded: nextExpanded,
      };
      grid._lastLayoutSig = '';
      layoutTileGrid(grid);
      const rect = card.getBoundingClientRect();
      evaluateTileScore(card, rect.width, rect.height);
    };

    const onUp = () => {
      handle.removeEventListener('pointermove', onMove);
      handle.removeEventListener('pointerup', onUp);
      handle.removeEventListener('pointercancel', onUp);
      card.classList.remove('is-resizing');
      document.body.classList.remove('tile-dragging-resize');
      saveGridState(grid);
      const rect = card.getBoundingClientRect();
      evaluateTileScore(card, rect.width, rect.height);
    };

    handle.addEventListener('pointermove', onMove);
    handle.addEventListener('pointerup', onUp);
    handle.addEventListener('pointercancel', onUp);
  });
}

function attachTileDnd(card, grid) {
  const hdr = card.querySelector(':scope > .card-header');
  if (!hdr) return;
  hdr.setAttribute('draggable', 'true');

  hdr.addEventListener('dragstart', e => {
    if (e.target.closest('button, a, input, select, textarea, label, .tile-resize-handle, .tile-resize-edge-r')) {
      e.preventDefault();
      return;
    }
    tileDragState = { card, grid };
    card.classList.add('is-dragging');
    try {
      e.dataTransfer.effectAllowed = 'move';
      e.dataTransfer.setData('text/plain', card.dataset.collapsible || card.id || 'tile');
    } catch {}
  });

  hdr.addEventListener('dragend', () => {
    card.classList.remove('is-dragging');
    grid.querySelectorAll(':scope > .collapsible-card').forEach(c => {
      c.classList.remove('is-drop-before', 'is-drop-after');
    });
    tileDragState = null;
  });

  card.addEventListener('dragover', e => {
    if (!tileDragState || tileDragState.grid !== grid || tileDragState.card === card) return;
    e.preventDefault();
    const rect = card.getBoundingClientRect();
    const before = (e.clientX - rect.left) < rect.width * 0.5;
    card.classList.toggle('is-drop-before', before);
    card.classList.toggle('is-drop-after', !before);
  });

  card.addEventListener('dragleave', () => {
    card.classList.remove('is-drop-before', 'is-drop-after');
  });

  card.addEventListener('drop', e => {
    if (!tileDragState || tileDragState.grid !== grid || tileDragState.card === card) return;
    e.preventDefault();
    const before = card.classList.contains('is-drop-before');
    card.classList.remove('is-drop-before', 'is-drop-after');
    if (before) {
      grid.insertBefore(tileDragState.card, card);
    } else {
      grid.insertBefore(tileDragState.card, card.nextSibling);
    }
    grid._lastLayoutSig = '';
    layoutTileGrid(grid);
    saveGridState(grid);
  });
}

function enhanceTileCard(card, grid, idx) {
  if (card.dataset.tileEnhanced === '1') return;
  card.dataset.tileEnhanced = '1';
  tileCardId(card, idx);

  const main = card.querySelector(':scope > .card-header .card-header-main');
  if (main && !main.querySelector('.tile-drag-grip')) {
    const grip = document.createElement('span');
    grip.className = 'tile-drag-grip';
    grip.setAttribute('aria-hidden', 'true');
    grip.title = 'Drag header to reorder tile';
    grip.textContent = '⋮⋮';
    main.insertBefore(grip, main.firstChild);
  }

  const meta = card.querySelector(':scope > .card-header .card-header-meta');
  if (meta && !meta.querySelector('.tile-size-hint')) {
    const hint = document.createElement('span');
    hint.className = 'tile-size-hint';
    hint.setAttribute('aria-hidden', 'true');
    meta.appendChild(hint);
  }

  if (!card.querySelector(':scope > .tile-resize-edge-r')) {
    const edgeR = document.createElement('div');
    edgeR.className = 'tile-resize-edge-r';
    edgeR.setAttribute('aria-hidden', 'true');
    card.appendChild(edgeR);
    attachTileResize(card, edgeR, 'x');
  }

  if (!card.querySelector(':scope > .tile-resize-handle')) {
    const corner = document.createElement('div');
    corner.className = 'tile-resize-handle';
    corner.title = 'Drag corner to resize tile';
    corner.setAttribute('aria-hidden', 'true');
    card.appendChild(corner);
    attachTileResize(card, corner, 'xy');
  }

  attachTileDnd(card, grid);
  if (tileResizeObserver) tileResizeObserver.observe(card);
}

function ensureGridToolbar(grid) {
  const prev = grid.previousElementSibling;
  if (prev && prev.classList.contains('tile-grid-toolbar')) return;
  const bar = document.createElement('div');
  bar.className = 'tile-grid-toolbar';
  const hint = document.createElement('span');
  hint.className = 'tile-grid-hint';
  hint.textContent = 'Drag header to reorder · Drag corner to resize · Click header to collapse';
  const resetBtn = document.createElement('button');
  resetBtn.type = 'button';
  resetBtn.className = 'subtle tile-reset-btn';
  resetBtn.textContent = 'Reset layout';
  resetBtn.addEventListener('click', () => {
    const gid = grid.dataset.gridId;
    if (gid) {
      try { localStorage.removeItem(TILE_STORAGE_PREFIX + gid); } catch {}
      tileLayouts.set(gid, { order: [], tiles: {} });
    }
    const orig = grid._origTileOrder || [];
    for (const c of orig) {
      if (c.parentElement === grid) grid.appendChild(c);
    }
    grid._lastLayoutSig = '';
    layoutTileGrid(grid);
  });
  bar.appendChild(hint);
  bar.appendChild(resetBtn);
  grid.parentNode.insertBefore(bar, grid);
}

function refreshVisibleTileGrids() {
  document.querySelectorAll('.card-grid').forEach(grid => {
    if (grid.offsetParent !== null) layoutTileGrid(grid);
  });
}

function initTileGrids() {
  if (typeof ResizeObserver === 'function' && !tileResizeObserver) {
    tileResizeObserver = new ResizeObserver(entries => {
      for (const entry of entries) {
        const card = entry.target;
        if (card.classList && card.classList.contains('collapsible-card')) {
          const rect = entry.contentRect;
          evaluateTileScore(card, rect.width, rect.height);
        }
      }
    });
  }

  const grids = Array.from(document.querySelectorAll('.card-grid'));
  grids.forEach((grid, gIdx) => {
    tileGridId(grid, gIdx);
    const cards = Array.from(grid.querySelectorAll(':scope > .collapsible-card'));
    grid._origTileOrder = cards.slice();
    ensureGridToolbar(grid);
    applySavedOrder(grid);
    cards.forEach((card, cIdx) => enhanceTileCard(card, grid, cIdx));

    if (typeof MutationObserver === 'function') {
      const observeCardHidden = card => {
        if (!card || card._hiddenObserved) return;
        card._hiddenObserved = true;
        cardMo.observe(card, { attributes: true, attributeFilter: ['hidden'] });
      };
      const cardMo = new MutationObserver(() => {
        grid._lastLayoutSig = '';
        layoutTileGrid(grid);
      });
      cards.forEach(observeCardHidden);
      const mo = new MutationObserver(muts => {
        let changed = false;
        for (const m of muts) {
          if (m.type === 'childList' && m.target === grid) {
            m.addedNodes.forEach((n, idx) => {
              if (n.nodeType === 1 && n.classList.contains('collapsible-card')) {
                enhanceTileCard(n, grid, idx + 100);
                observeCardHidden(n);
                changed = true;
              }
            });
            m.removedNodes.forEach(n => {
              if (n.nodeType === 1 && n.classList.contains('collapsible-card')) changed = true;
            });
          } else if (m.type === 'attributes' && m.target === grid) {
            changed = true;
          }
        }
        if (changed) {
          grid._lastLayoutSig = '';
          layoutTileGrid(grid);
        }
      });
      mo.observe(grid, { childList: true, subtree: false, attributes: true, attributeFilter: ['hidden'] });
    }

    layoutTileGrid(grid);
  });

  window.addEventListener('resize', () => refreshVisibleTileGrids());
}

document.addEventListener('click', e => {
  const hdr = e.target.closest('.collapsible-card > .card-header');
  if (!hdr) return;
  if (e.target.closest('button, a, input, select, textarea, label, .tile-resize-handle, .tile-resize-edge-r')) return;
  toggleCollapsibleCard(hdr.closest('.collapsible-card'));
});

document.addEventListener('keydown', e => {
  if (e.key !== 'Enter' && e.key !== ' ') return;
  const hdr = e.target.closest('.collapsible-card > .card-header');
  if (!hdr || e.target !== hdr) return;
  e.preventDefault();
  toggleCollapsibleCard(hdr.closest('.collapsible-card'));
});

initTileGrids();

// Independent workbench panes; dimensions are measured from main, not viewport
// percentages, so both panes can grow exactly to the sidebar/workspace edge.
function drawerSizes(available, showAgent, showLog, preferredAgent, preferredLog, priority) {
  const count=Number(showAgent)+Number(showLog);
  const min=count?Math.min(280,Math.floor(available/count)):0;
  const max=Math.max(min,available-min*(count-1));
  const clamp=value=>Math.min(max,Math.max(min,Math.round(value)));
  let agent=showAgent?clamp(preferredAgent):0;
  let log=showLog?clamp(preferredLog):0;
  if(agent+log>available){
    if(priority==='agent')log=available-agent;
    else agent=available-log;
  }
  return {agent,log,min,max};
}

function storedDrawerSize(key, fallback){
  try{
    const v=Number(localStorage.getItem('tn.drawer.'+key));
    return Number.isFinite(v)&&v>0?v:fallback;
  }catch{return fallback}
}
const drawerPrefs={
  agent:storedDrawerSize('agent',460),
  log:storedDrawerSize('log',640),
  stack:Math.min(1,Math.max(0,storedDrawerSize('stack',.5)))
};
let drawerPriority='log', drawerGeometry=null, drawerRefreshFrame=0;

function syncWorkspaceDrawers(priority=null){
  if(priority)drawerPriority=priority;
  const main=document.querySelector('.layout > main');
  const dock=document.querySelector('.workspace-dock');
  if(!main||!dock)return;
  const width=Math.max(0,Math.floor(main.getBoundingClientRect().width));
  const top=Math.max(0,Math.min(window.innerHeight,Math.round(dock.getBoundingClientRect().bottom)));
  const height=Math.max(0,window.innerHeight-top);
  const stacked=width<620;
  const size=drawerSizes(width,agentOpen,logOpen,drawerPrefs.agent,drawerPrefs.log,drawerPriority);
  const both=agentOpen&&logOpen;
  // Both panels still remain visible on narrow/mobile displays. The splitter
  // becomes a horizontal divider between the two panels.
  const stackMin=Math.min(200,Math.floor(height/2));
  const stackMax=Math.max(stackMin,height-stackMin);
  const stackLog=logOpen?(both?Math.min(stackMax,Math.max(stackMin,Math.round(height*drawerPrefs.stack))):height):0;
  const used=stacked?(agentOpen||logOpen?width:0):size.agent+size.log;
  const body=document.body;
  body.classList.toggle('drawers-stacked',stacked);
  const covered=used>0&&width-used<=1;
  body.classList.toggle('drawers-cover-workspace',covered);
  const props={
    '--drawer-top':top+'px',
    '--drawer-space-width':width+'px',
    '--agent-pane-width':size.agent+'px',
    '--log-pane-width':size.log+'px',
    '--log-pane-offset':size.log+'px',
    '--drawer-used':used+'px',
    '--stack-log-height':stackLog+'px',
    '--stack-log-offset':stackLog+'px'
  };
  Object.entries(props).forEach(([key,value])=>body.style.setProperty(key,value));
  const layoutChanged=!drawerGeometry||drawerGeometry.width!==width||drawerGeometry.used!==used;
  drawerGeometry={...size,width,top,height,stacked,stackMin,stackMax,stackLog,used};
  for(const kind of ['agent','log']){
    const h=$(kind+'-resize');
    const vertical=stacked&&kind==='log';
    h.setAttribute('aria-orientation',vertical?'horizontal':'vertical');
    h.setAttribute('aria-valuemin',String(vertical?stackMin:size.min));
    h.setAttribute('aria-valuemax',String(vertical?stackMax:size.max));
    h.setAttribute('aria-valuenow',String(vertical?stackLog:size[kind]));
  }
  // Existing tile engine uses the available central width; refresh it once per
  // animation frame rather than running a layout for every pointer event.
  if(layoutChanged&&!drawerRefreshFrame&&!covered){
    drawerRefreshFrame=requestAnimationFrame(()=>{
      drawerRefreshFrame=0;
      refreshVisibleTileGrids();
    });
  }
}
function persistDrawerSizes(){
  try{for(const key of ['agent','log','stack'])localStorage.setItem('tn.drawer.'+key,String(drawerPrefs[key]))}catch{}
}
function resizeWorkspaceDrawer(kind,value,persist=false){
  const g=drawerGeometry;
  if(!g)return;
  if(g.stacked){
    if(kind!=='log'||!agentOpen||!logOpen||!g.height)return;
    const px=Math.max(g.stackMin,Math.min(g.stackMax,value));
    drawerPrefs.stack=px/g.height;
  }else{
    drawerPrefs[kind]=Math.max(g.min,Math.min(g.max,value));
  }
  syncWorkspaceDrawers(kind);
  if(persist)persistDrawerSizes();
}
function initWorkspaceDrawers(){
  for(const kind of ['agent','log']){
    const handle=$(kind+'-resize');
    let drag=null;
    handle.addEventListener('pointerdown',e=>{
      if(e.button!==0||!drawerGeometry)return;
      e.preventDefault();
      const g=drawerGeometry;
      drag={id:e.pointerId,x:e.clientX,y:e.clientY,size:g.stacked?g.stackLog:g[kind],stacked:g.stacked};
      handle.setPointerCapture(e.pointerId);
      handle.classList.add('is-resizing');
      document.body.classList.add('drawer-resizing');
    });
    handle.addEventListener('pointermove',e=>{
      if(!drag||drag.id!==e.pointerId)return;
      resizeWorkspaceDrawer(kind,drag.size+(drag.stacked?drag.y-e.clientY:drag.x-e.clientX));
    });
    const finish=e=>{
      if(!drag||drag.id!==e.pointerId)return;
      drag=null;
      persistDrawerSizes();
      handle.classList.remove('is-resizing');
      document.body.classList.remove('drawer-resizing');
    };
    for(const evt of ['pointerup','pointercancel','lostpointercapture'])handle.addEventListener(evt,finish);
    handle.addEventListener('keydown',e=>{
      const g=drawerGeometry;
      if(!g)return;
      const more=g.stacked?'ArrowUp':'ArrowLeft';
      const less=g.stacked?'ArrowDown':'ArrowRight';
      const current=g.stacked?g.stackLog:g[kind];
      const min=g.stacked?g.stackMin:g.min,max=g.stacked?g.stackMax:g.max;
      if(![more,less,'Home','End'].includes(e.key))return;
      e.preventDefault();
      resizeWorkspaceDrawer(kind,e.key==='Home'?min:e.key==='End'?max:current+(e.key===more?32:-32),true);
    });
  }
  document.addEventListener('keydown',e=>{
    if(e.key!=='Escape'||e.defaultPrevented)return;
    if(e.target.closest('#agent-drawer')&&agentOpen)setAgentDrawer(false);
    else if(e.target.closest('#log-drawer')&&logOpen)setLog(false);
    else if(drawerPriority==='agent'&&agentOpen)setAgentDrawer(false);
    else if(logOpen)setLog(false);
    else if(agentOpen)setAgentDrawer(false);
  });
  const sync=()=>syncWorkspaceDrawers();
  window.addEventListener('resize',sync);
  window.addEventListener('scroll',sync,{passive:true});
  if(typeof ResizeObserver==='function'){
    const observer=new ResizeObserver(sync);
    observer.observe(document.querySelector('.workspace-dock'));
  }
  sync();
}
initWorkspaceDrawers();

// ---- Training Configuration: server-owned resolver, one structural draft ----
// Editing fields does not validate or estimate a model locally. Every analysis,
// registry operation goes through /api/arch; unified Apply uses /api/training.
const archStudio={draft:null,selected:null,revision:null,registry:null,analysis:null,analyzed:null,busy:false,dirty:false};
const archComponents=[
  ['normalization','Normalization',['layernorm','rmsnorm']],
  ['activation','FFN activation',['gelu','swiglu','relu','silu']],
  ['position_encoding','Position encoding',['learned','rope','none']],
  ['attention','Attention projections',['fused_qkv','gqa']],
  ['norm_eps','Normalization epsilon','number'],
  ['ffn_hidden','FFN hidden dimension','number'],
  ['attention_bias','Attention projection bias',['true','false']],
  ['ffn_bias','FFN projection bias',['true','false']],
  ['rope_theta','RoPE theta','number'],
  ['rope_scale','RoPE scale','number'],
  ['embedding_std','Embedding init std','number'],
  ['expert_normalization','Expert normalization',['layernorm','rmsnorm']],
  ['expert_activation','Expert activation',['gelu','swiglu','relu','silu']],
  ['expert_bias','Expert projection bias',['true','false']],
  ['expert_zero_init','Zero initialize expert output',['true','false']],
  ['router_bias','Router bias',['true','false']],
];
function archNode(tag,text,cls){
  const n=document.createElement(tag);if(text!==undefined&&text!==null)n.textContent=String(text);if(cls)n.className=cls;return n;
}
function archGet(obj,path){return path.split('.').reduce((value,k)=>value&&typeof value==='object'?value[k]:undefined,obj)}
function archSet(obj,path,value){
  const parts=path.split('.');let cur=obj;
  for(const key of parts.slice(0,-1)){if(!cur[key]||typeof cur[key]!=='object'||Array.isArray(cur[key]))cur[key]={};cur=cur[key]}
  const key=parts[parts.length-1];
  if(value===undefined)delete cur[key];else cur[key]=value;
}
function archStatus(text,error=false){
  const p=$('arch-status');p.textContent=text;p.classList.toggle('error',error);
}
function structuralSpec(value){
  const spec=structuredClone(value);
  // Exclude non-architecture binding/runtime settings even when old exported JSON
  // contains them. Architecture hashes and manifests already exclude them.
  if(spec.model&&typeof spec.model==='object')delete spec.model.grad_checkpointing;
  if(spec.tokenizer&&typeof spec.tokenizer==='object')delete spec.tokenizer.path;
  return spec
}
function archReadDraft(){
  let value;
  try{value=JSON.parse($('arch-json').value)}catch(e){throw Error('Invalid JSON: '+e.message)}
  if(!value||Array.isArray(value)||typeof value!=='object')throw Error('Specification must be a JSON object.');
  return structuralSpec(value);
}
function archWriteDraft(value){archStudio.draft=structuralSpec(value);$('arch-json').value=JSON.stringify(archStudio.draft,null,2);archRenderFields()}
function archDraftFingerprint(value){return JSON.stringify(value)}
function archSetDraftDirty(){
  archStudio.dirty=true;archStudio.analysis=null;archStudio.analyzed=null;markTrainingDirty();archRenderAnalysis();
}
function archCurrentSaved(){
  const target=$('arch-save-id').value.trim();
  return (archStudio.registry?.saved||[]).find(x=>x.id===target);
}
function archRenderButtons(){
  const draft=Boolean(archStudio.draft),saving=Boolean($('arch-save-id').value.trim()),saved=Boolean(archCurrentSaved());
  const current=archStudio.analysis&&archStudio.analyzed===archDraftFingerprint(archStudio.draft);
  for(const id of ['arch-load-active','arch-refresh-registry'])$(id).disabled=archStudio.busy;
  for(const id of ['arch-analyze','arch-export','arch-read-json','arch-import-file'])$(id).disabled=archStudio.busy||!draft;
  $('arch-create').disabled=archStudio.busy||!draft||!saving||saved;
  $('arch-edit').disabled=archStudio.busy||!draft||!saving||!saved;
  $('arch-use').disabled=archStudio.busy||!trainingRecipe||!current||archStudio.analysis?.valid!==true||archStudio.analysis?.plan?.trainable!==true;
  $('arch-add-expert').disabled=archStudio.busy||!draft||archStudio.draft?.backend!=='tns-native'||(archStudio.draft.experts?.length||0)>=64;
  $('training-preset').disabled=archStudio.busy;
  $('training-recipe').querySelectorAll('input,select').forEach(el=>el.disabled=archStudio.busy||!trainingRecipe);
  $('arch-save-info').textContent=saved?'Saved profile '+saved.id+(saved.revision!=null?' · revision '+saved.revision:'')+'. Save new revision to preserve past versions.':'Choose an unused registry ID to save an architecture (including an imported JSON draft). This does not apply the configuration.';
  $('arch-registry').querySelectorAll('button').forEach(b=>b.disabled=archStudio.busy);
  $('arch-load-revision').disabled=archStudio.busy;
  $('page-training').querySelectorAll('[data-arch-path]').forEach(el=>{
    const native=archStudio.draft?.backend==='tns-native';
    const custom=archStudio.draft?.model?.arch_type==='custom';
    const component=el.dataset.archPath.startsWith('model.components.');
    el.disabled=archStudio.busy||!draft||((el.dataset.archPath.startsWith('model.')||el.dataset.archPath.startsWith('tokenizer.'))&&!native)||(component&&!custom)||(el.dataset.archPath==='tokenizer.vocab_size'&&archStudio.draft?.tokenizer?.type==='byte');
  });
  $('arch-json').disabled=archStudio.busy;
  $('arch-save-id').disabled=archStudio.busy;
  $('arch-studio-experts').querySelectorAll('input,button').forEach(el=>el.disabled=archStudio.busy||archStudio.draft?.backend!=='tns-native'||(el.tagName==='BUTTON'&&archStudio.draft?.topology==='trunk-expert'&&archStudio.draft?.experts?.length<=1));
}
function archRenderCatalog(){
  const container=$('arch-catalog-body');container.replaceChildren();
  const catalog=archStudio.registry?.components||{};
  for(const [name,value] of Object.entries(catalog)){
    const row=archNode('div',null,'arch-catalog-row');
    row.append(archNode('strong',name.replaceAll('_',' ')),archNode('div',Array.isArray(value)?value.map(x=>typeof x==='object'?JSON.stringify(x):String(x)).join(' · '):typeof value==='object'?JSON.stringify(value):String(value)));
    container.append(row)
  }
  if(!container.children.length)container.append(archNode('p','No component catalog returned.'))
}
function archRenderRegistry(){
  const container=$('arch-registry');container.replaceChildren();
  let total=0;
  for(const [group,entries] of [['Built-in profiles',archStudio.registry?.profiles||[]],['Saved architectures',archStudio.registry?.saved||[]]]){
    container.append(archNode('div',group,'arch-registry-heading'));
    if(!entries.length)container.append(archNode('span','None yet','small muted'));
    for(const entry of entries){
      if(!entry||!entry.id)continue;
      total++;
      const b=archNode('button');b.type='button';b.dataset.archProfile=entry.id;
      b.setAttribute('aria-pressed',String(archStudio.selected===entry.id));
      b.append(archNode('span',entry.label||entry.id),archNode('span',[entry.backend,entry.topology,entry.revision!=null?'rev '+entry.revision:null,entry.trainable===true?'Trainable':entry.trainable===false?'Preview only':null].filter(Boolean).join(' · ')));
      b.onclick=()=>archLoadProfile(entry.id);
      container.append(b)
    }
  }
  $('arch-registry-empty').hidden=total>0;
  if(!total)$('arch-registry-empty').textContent='No registry profiles available.';
  archRenderCatalog();
  const selected=(archStudio.registry?.saved||[]).find(e=>e.id===archStudio.selected);
  $('arch-revision-panel').hidden=!selected||!selected.revision;
  if(selected?.revision){$('arch-revision').max=selected.revision;$('arch-revision').value=archStudio.revision??selected.revision;}
  archRenderButtons()
}
function archRenderFields(){
  if(!archStudio.draft)return;
  for(const el of $('page-training').querySelectorAll('[data-arch-path]')){
    const value=archGet(archStudio.draft,el.dataset.archPath);
    if(el.type==='checkbox')el.checked=value===true;
    else if(el.tagName==='SELECT'){
      if(value!=null)ensureOption(el,String(value));el.value=value==null?'':String(value)
    }else el.value=value==null?'':String(value);
  }
  $('arch-component-hint').textContent=archStudio.draft.model?.arch_type==='custom'?'Component values are independent. Empty values use the server resolver defaults. Set per-layer layer_overrides in Source JSON.':'Select Custom components to edit the component choices independently.';
  $('arch-backend-hint').textContent=archStudio.draft.backend==='tns-native'?'Execution is enabled only when the server confirms strategy compatibility.':'External-backend specifications can be inspected and saved. They will be rejected for training until a compatible backend/strategy is registered.';
  archRenderExperts();
  archRenderButtons()
}
function archRenderExperts(){
  const container=$('arch-studio-experts');container.replaceChildren();
  const experts=Array.isArray(archStudio.draft?.experts)?archStudio.draft.experts:[];
  if(!experts.length)container.append(archNode('p','No expert modules defined.','small muted'));
  experts.forEach((entry,index)=>{
    const row=archNode('div',null,'arch-expert-row');
    for(const [key,type,label] of [['name','text','Name'],['width','number','Hidden width']]){
      const lab=archNode('label',label),input=archNode('input');
      input.type=type;if(type==='number')input.step='1';
      input.value=entry?.[key]??'';
      input.setAttribute('aria-label','Expert '+(index+1)+' '+label);
      input.onchange=()=>{
        try{
          const draft=archReadDraft();
          if(!Array.isArray(draft.experts)||!draft.experts[index])throw Error('Read JSON into fields before editing expert rows.');
          const value=type==='number'?(input.value===''?undefined:Number(input.value)):input.value;
          if(value===undefined)delete draft.experts[index][key];else draft.experts[index][key]=value;
          archWriteDraft(draft);archSetDraftDirty();archStatus('Expert draft changed. Analyze to validate.')
        }catch(e){archStatus(e.message,true)}
      };
      lab.append(input);row.append(lab)
    }
    const remove=archNode('button','Remove');remove.type='button';remove.setAttribute('aria-label','Remove expert '+(index+1));
    remove.onclick=()=>{
      try{const draft=archReadDraft();draft.experts.splice(index,1);archWriteDraft(draft);archSetDraftDirty();archStatus('Expert removed from the draft.')}catch(e){archStatus(e.message,true)}
    };
    row.append(remove);container.append(row)
  })
}
function archCount(value){return typeof value==='number'&&Number.isFinite(value)?value.toLocaleString(undefined,{maximumFractionDigits:0}):'Not estimated'}
function archBytes(value){
  if(typeof value!=='number'||!Number.isFinite(value))return 'Not estimated';
  const unit=['B','KiB','MiB','GiB','TiB'];let n=value,i=0;while(n>=1024&&i<unit.length-1){n/=1024;i++}
  return n.toLocaleString(undefined,{maximumFractionDigits:i===0?0:2})+' '+unit[i]
}
function archRenderTopology(plan){
  const graph=$('arch-topology-graph');graph.replaceChildren();
  const stages=Array.isArray(plan?.stages)?plan.stages:[];
  if(!stages.length){graph.append(archNode('p','No executable stages resolved.','small muted'));return}
  // The graph is drawn only from the actual plan, including explicit dependencies.
  const remaining=stages.slice(),shown=new Set();
  while(remaining.length){
    let layer=remaining.filter(stage=>(stage.depends_on||[]).every(parent=>shown.has(parent)));
    if(!layer.length)layer=remaining.slice(); // defensive view of an unresolved/cyclic plan
    for(const stage of layer){
      const deps=(stage.depends_on||[]).map(String);
      if(deps.length)graph.append(archNode('div','↓ '+deps.join(' + '),'arch-dep'));
      const tile=archNode('div',null,'arch-stage');
      tile.append(archNode('strong',stage.id||stage.type||'Stage'));
      tile.append(archNode('small',[stage.type,stage.artifact||stage.output,stage.placement||stage.worker||stage.assignment,stage.optional?'optional':null].filter(x=>typeof x==='string').join(' · ')||'Training stage'));
      if(typeof stage.parameters==='number')tile.append(archNode('div',archCount(stage.parameters)+' parameters','small'));
      if(Array.isArray(stage.trainable_modules)&&stage.trainable_modules.length)tile.append(archNode('div','Train: '+stage.trainable_modules.join(', '),'small muted'));
      if(Array.isArray(stage.frozen_modules)&&stage.frozen_modules.length)tile.append(archNode('div','Frozen: '+stage.frozen_modules.join(', '),'small muted'));
      graph.append(tile);shown.add(stage.id);remaining.splice(remaining.indexOf(stage),1)
    }
  }
}
function archRenderAnalysis(){
  const result=archStudio.analysis,estimate=result?.estimate||{},plan=result?.plan||{},manifest=result?.manifest||{};
  const pill=$('arch-draft-pill'),compatible=$('arch-compatible');
  pill.textContent=result?(trainingDirty?'Analyzed draft':'Resolved specification'):(trainingDirty?'Unapplied · not analyzed':'Not analyzed');
  pill.className='pill '+(result?'good':'warn');
  compatible.textContent=result?(plan.trainable===true?'Trainable':plan.trainable===false?'Preview only':'Not evaluated'):'Not analyzed';
  compatible.className='pill '+(result&&plan.trainable===true?'good':'warn');
  $('arch-plan-reason').textContent=result?(plan.reason||result.reason||(plan.trainable?'Validated against the registered strategy.':'No compatible training strategy registered.')):'Analyze a specification to see compatibility and parameter estimates.';
  $('arch-estimates').replaceChildren();
  $('arch-resource-note').textContent=estimate.resource_note||'Memory figures are parameter/optimizer estimates, not measured peak usage; activation memory and buffers may add substantially.';
  if(result){
    const cards=[['Total',archCount(estimate.total)],['Trunk',archCount(estimate.trunk)],['Router',archCount(estimate.router)],['FP32 weights',archBytes(estimate.fp32_bytes)],['AdamW FP32 estimate',archBytes(estimate.adamw_fp32_bytes)]];
    if(Array.isArray(estimate.experts))estimate.experts.forEach((n,i)=>cards.push([archStudio.draft?.experts?.[i]?.name||('Expert '+(i+1)),archCount(n)]));
    for(const [key,value] of Object.entries(estimate.vram_estimate_gb||{})){cards.push([key.replaceAll('_',' ')+' (VRAM est.)',typeof value==='number'&&Number.isFinite(value)?value.toLocaleString(undefined,{maximumFractionDigits:2})+' GiB':'Not estimated']);}
    for(const [name,value] of cards){const dl=archNode('dl',null,'arch-estimate');dl.append(archNode('dt',name),archNode('dd',value));$('arch-estimates').append(dl)}
  }
  $('arch-hashes').replaceChildren();
  for(const [label,value] of [['Architecture hash',manifest.architecture_hash||result?.architecture_hash],['Manifest SHA-256',manifest.manifest_sha256||result?.manifest_sha256]]){
    if(value){$('arch-hashes').append(archNode('dt',label),archNode('dd',value))}
  }
  $('arch-strategy').textContent=result?(plan.strategy||'No compatible strategy'):'A validated plan will appear here.';
  archRenderTopology(plan);
  $('arch-plan-json').textContent=result?JSON.stringify({manifest,plan},null,2):'No resolved plan';
  archRenderButtons()
}
function archAcceptAnalysis(result,{apply=false,dirty=archStudio.dirty}={}){
  if(apply&&result?.spec)archWriteDraft(result.spec);
  archStudio.analysis=result;archStudio.analyzed=archDraftFingerprint(archStudio.draft);archStudio.dirty=dirty;archRenderAnalysis();
}
async function archRequest(action,payload={}){
  return api('/api/arch',{action,...payload});
}
async function archRun(task){
  if(archStudio.busy)return;
  archStudio.busy=true;archRenderButtons();archStatus('Working…');
  try{await task()}catch(e){archStatus(e.message||String(e),true)}
  finally{archStudio.busy=false;archRenderButtons()}
}
async function archRefreshList(){
  archStudio.registry=await archRequest('list');
  if(!archStudio.draft&&archStudio.registry.active){
    archWriteDraft(archStudio.registry.active);archStudio.dirty=false;archStudio.analysis=null;archRenderAnalysis();
  }
  archRenderComponentControls();archRenderFields();archRenderRegistry()
}
async function archLoadProfile(id){
  if(!id){
    if(trainingDirty&&!confirm('Discard all unapplied training configuration changes?'))return;
    return loadTraining(true,true).catch(e=>archStatus(e.message,true));
  }
  if(archStudio.dirty&&!confirm('Replace the current unapplied architecture? Training parameters stay unchanged.'))return;
  await archRun(async()=>{
    const detail=await archRequest('inspect',{id});
    const profile=id.split('@')[0];archStudio.selected=profile;archStudio.revision=detail.revision??null;
    markTrainingDirty();archAcceptAnalysis(detail,{apply:true,dirty:false});
    $('arch-save-id').value=(archStudio.registry?.saved||[]).some(e=>e.id===profile)?profile:'';
    archRenderRegistry();archStatus('Loaded '+id+'.')
  })
}
function archRenderComponentControls(){
  const fields=$('arch-component-fields');fields.replaceChildren();
  // Prefer registry metadata to maintain a single catalog. The initial local
  // fallback is only for rendering before the registry response arrives.
  const defaults=Object.fromEntries(archComponents.map(([key,label,options])=>[key,{label,options}]));
  const catalog=archStudio.registry?.components||{};
  const keys=Object.keys(catalog).length?Object.keys(catalog):Object.keys(defaults);
  for(const key of keys){
    const definition=catalog[key],fallback=defaults[key];
    let options;
    if(Array.isArray(definition)&&definition.every(x=>typeof x==='string'||typeof x==='boolean'))options=definition.map(String);
    else if(definition&&typeof definition==='object'&&'min' in definition&&'max' in definition)options='number';
    else if(!Object.keys(catalog).length)options=fallback?.options;
    else if(fallback)options=fallback.options;
    if(!options)continue;
    const lab=archNode('label',fallback?.label||key.replaceAll('_',' '));let input;
    if(Array.isArray(options)){
      input=archNode('select');input.append(new Option('Resolver default',''));
      for(const v of options)input.append(new Option(v,v))
    }else{
      input=archNode('input');input.type='number';input.step='any';input.placeholder='Resolver default';
      if(definition&&typeof definition==='object')input.title='Resolver range: '+definition.min+' … '+definition.max;
    }
    input.dataset.archPath='model.components.'+key;lab.append(input);fields.append(lab)
  }
}
archRenderComponentControls();
$('page-training').addEventListener('change',e=>{
  const el=e.target.closest('[data-arch-path]');if(!el)return;
  try{
    const draft=archReadDraft(),path=el.dataset.archPath,old=archGet(draft,path);
    let value=el.type==='checkbox'?el.checked:el.value;
    if(el.type==='number')value=el.value===''?undefined:Number(el.value);
    else if(path.startsWith('model.components.')&&value==='')value=undefined;
    else if(path.startsWith('model.components.')&&['true','false'].includes(value))value=value==='true';
    if(path==='model.arch_type'){
      if(value==='custom'&&old!=='custom'){
        // Ask the resolver for effective legacy defaults before switching. Doing
        // this against the current draft preserves dimension-dependent FFN sizes.
        archRun(async()=>{
          const detail=await archRequest('resolve',{spec:draft});
          const m=detail?.manifest||{};
          const components=m.resolved_components||m.components||m.model?.components;
          if(!components||typeof components!=='object')throw Error('Resolver did not return effective components for the profile. Edit custom components in Source JSON.');
          archSet(draft,'model.components',structuredClone(components));archSet(draft,path,value);
          archWriteDraft(draft);archSetDraftDirty();archStatus('Switched to custom; existing profile components preserved.')
        }).finally(()=>archRenderFields());
        return;
      }else if(value!=='custom')archSet(draft,'model.components',undefined);
    }
    archSet(draft,path,value);
    // One vocabulary control drives both tokenizer and embedding dimensions.
    if(path==='tokenizer.type'){
      const vocab=value==='byte'?256:((draft.tokenizer?.vocab_size||0)>=258?draft.tokenizer.vocab_size:32000);
      archSet(draft,'tokenizer.vocab_size',vocab);archSet(draft,'model.vocab_size',vocab);
    }else if(path==='tokenizer.vocab_size'){archSet(draft,'model.vocab_size',value)}
    archWriteDraft(draft);archSetDraftDirty();archStatus('Specification changed. Analyze to validate.')
  }catch(err){archStatus(err.message,true)}
});
$('arch-json').addEventListener('input',()=>{
  try{archStudio.draft=archReadDraft()}catch{/* keep last valid form, never treat it as analyzed */}
  archSetDraftDirty();archStatus('JSON draft changed. Read into fields or analyze.')
});
$('arch-read-json').onclick=()=>{
  try{archWriteDraft(archReadDraft());archSetDraftDirty();archStatus('JSON draft loaded into fields. Analyze to validate.')}catch(e){archStatus(e.message,true)}
};
$('arch-import-file').onchange=async e=>{
  const file=e.target.files?.[0];e.target.value='';if(!file)return;
  if(archStudio.dirty&&!confirm('Replace the unsaved specification with this JSON file?'))return;
  try{
    if(file.size>1_000_000)throw Error('JSON file exceeds the 1 MB import limit.');
    const data=JSON.parse(await file.text());
    if(!data||typeof data!=='object'||Array.isArray(data))throw Error('JSON must contain an object.');
    archWriteDraft(data);archStudio.selected=null;archSetDraftDirty();$('arch-json-details').open=true;archStatus('Local JSON loaded. Enter a registry ID and choose Save new profile.')
  }catch(err){archStatus(err.message,true)}
};
$('arch-add-expert').onclick=()=>{
  try{const draft=archReadDraft();if(!Array.isArray(draft.experts))draft.experts=[];draft.experts.push({name:'expert'+draft.experts.length,width:128});archWriteDraft(draft);archSetDraftDirty();archStatus('Added an expert to the draft.')}catch(e){archStatus(e.message,true)}
};
$('arch-save-id').addEventListener('input',archRenderButtons);
$('arch-load-active').onclick=()=>archLoadProfile(null);
$('arch-load-revision').onclick=()=>{const r=$('arch-revision').value;if(archStudio.selected&&r)archLoadProfile(archStudio.selected+'@'+r)};
$('arch-refresh-registry').onclick=()=>archRun(async()=>{await archRefreshList();archStatus('Registry refreshed; current draft kept.')});
$('arch-analyze').onclick=()=>archRun(async()=>{
  const spec=archReadDraft();archStudio.draft=spec;
  archStudio.analysis=null;archStudio.analyzed=null;archRenderAnalysis();
  const detail=await archRequest('validate',{spec});
  archAcceptAnalysis(detail,{apply:true});archRenderFields();archStatus(detail?.plan?.trainable?'Architecture valid and trainable.':'Architecture resolved for inspection only; review planner compatibility.')
});
for(const [id,action] of [['arch-create','create'],['arch-edit','edit']]){
  $(id).onclick=()=>archRun(async()=>{
    const profile=$('arch-save-id').value.trim(),detail=await archRequest(action,{id:profile,spec:archReadDraft()});
    archStudio.selected=profile;archStudio.revision=detail.revision??null;archAcceptAnalysis(detail,{apply:true,dirty:false});
    await archRefreshList();archStatus(action==='edit'?'Saved a new revision of '+profile+'.':'Saved '+profile+'.')
  })
}
$('arch-export').onclick=()=>archRun(async()=>{
  const detail=await archRequest('export',{spec:archReadDraft()});
  if(!detail.spec)throw Error('Server did not return an exportable specification.');
  const url=URL.createObjectURL(new Blob([JSON.stringify(structuralSpec(detail.spec),null,2)+'\n'],{type:'application/json'}));
  const a=archNode('a');a.href=url;a.download=($('arch-save-id').value.trim()||'architecture').replace(/[^a-zA-Z0-9._-]/g,'_')+'.json';
  document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),1000);archStatus('Architecture JSON exported.')
});
$('arch-use').onclick=()=>{
  // Report required or out-of-range numeric fields before making the request. The
  // coordinator is still the authoritative validator for both contracts.
  const invalid=$('training-recipe').querySelector(':invalid');
  if(invalid){const details=invalid.closest('details');if(details)details.open=true;}
  if(!$('training-recipe').reportValidity()){archStatus('Review the training parameter values.',true);return}
  return archRun(async()=>{
    const spec=archReadDraft(),training=structuredClone(trainingRecipe);
    if(draftPreset)training.preset=draftPreset;
    const current=await api('/api/training',{architecture:spec,training});
    trainingSaved={training:clone(current.training),arch_hash:current.arch_hash};
    recipeAppliesToNextRun=!!current.recipe_applies_to_next_run;
    trainingRecipe=recipeFromTraining(current.training);
    // Keep the architecture registry selection and analysis, but synchronize the
    // displayed draft to the server-normalized applied training configuration.
    archWriteDraft(trainingSpec(current.training));
    if(current.architecture_manifest&&archStudio.analysis)archStudio.analysis={...archStudio.analysis,manifest:current.architecture_manifest};
    archStudio.analyzed=archDraftFingerprint(archStudio.draft);
    trainingDirty=false;archStudio.dirty=false;renderRecipe();renderTrainingSavedSummary();archRenderAnalysis();
    archStatus('Configuration applied. No job started.'+(recipeAppliesToNextRun?' Existing run retains its pinned recipe; changes apply to the next new run.':''));
    if(typeof tick==='function')tick().catch(()=>{});
  })
};
archRenderButtons();
