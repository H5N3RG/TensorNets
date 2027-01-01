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
const titles={overview:'Jobs & saved runs',training:'Classic pretraining',posttraining:'Classic posttraining',network:'Network',data:'Training data',inference:'Model Gallery',settings:'Settings',graph:'Graph','custom-nodes':'Custom nodes'};
const compatibilityPages={overview:'All instances and historical execution receipts; managed independently of the current graph.',training:'Compatibility editor for existing direct training configurations. Create new training workflows in Graph.',posttraining:'Compatibility editor for direct posttraining. New workflows use the corresponding Graph nodes.'};
let userNavigated=false,initialRoleRouted=false;
let settingsView='providers';
function showSettingsView(view){
  if(!['providers','harness','mcp','workspace'].includes(view))return;
  settingsView=view;
  document.querySelectorAll('[data-settings-view]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.settingsView===view)));
  document.querySelectorAll('[data-settings-panel]').forEach(p=>p.hidden=p.dataset.settingsPanel!==view);
}
document.querySelectorAll('[data-settings-view]').forEach(b=>b.onclick=()=>showSettingsView(b.dataset.settingsView));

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
  boardView('local');
  if(target==='firewall')openNetDialog('firewall');
  else if(target==='address'||target==='security'||target==='bind')openNetDialog('address');
}
function page(p) {
  if(!titles[p])return;
  window.currentAttentionTab=p;window.renderOperatorAttention?.(p);
  document.querySelectorAll('.page').forEach(e=>e.hidden=e.id!=='page-'+p);
  const navPage=compatibilityPages[p]?'settings':p;
  document.querySelectorAll('#primary-navigation button[data-page]').forEach(e=>{if(e.dataset.page===navPage)e.setAttribute('aria-current','page');else e.removeAttribute('aria-current')});
  $('page-title').textContent=titles[p];
  $('legacy-page-notice').hidden=!compatibilityPages[p];
  if(compatibilityPages[p]){$('legacy-page-title').textContent=titles[p];$('legacy-page-description').textContent=compatibilityPages[p]}
  if(p!=='graph')window.NodeTorch?.closeContext?.();
  if(p==='overview'&&lastState)refreshOverview();
  if(p==='network') {
    loadBoard().catch(()=>{});
    loadRoles().catch(e=>$('role-message').textContent=e.message);
    loadRadar(true).catch(()=>{});
    loadConfig(false).catch(e=>{if($('network-info'))$('network-info').textContent=e.message});
    loadFederation(false).catch(e=>{if($('fed-config-msg'))$('fed-config-msg').textContent=e.message});
    if(brokerIndexVisible())loadBrokerIndex().catch(()=>{});
  }
if(p==='training'){loadTraining().catch(e=>archStatus(e.message,true));loadDataPanel().catch(e=>$('data-save-status').textContent=e.message);}
if(p==='data'){loadDatasetLibrary().catch(e=>$('data-library-message').textContent=e.message);loadCorpusBuilds().catch(()=>{});loadPreparation().catch(()=>{});}if(p==='settings'){showSettingsView(settingsView);$('settings-status').textContent='';loadAgentConfig().catch(e=>$('settings-status').textContent=e.message);window.NodeTorch?.refresh(true).catch(()=>{});}
  if(p==='graph')window.NodeTorch?.open().catch(e=>$('graph-status').textContent=e.message);
  if(p==='custom-nodes')loadCustomNodes().catch(e=>customStatus(e.message));
  if(p==='inference'){renderGalleryLibrary();loadInferenceCatalog(false).catch(()=>{});loadModelImports().catch(e=>$('model-import-status').textContent=e.message);}
  if(p==='posttraining')loadPosttraining().catch(e=>$('post-status').textContent=e.message);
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
  if(el){userNavigated=true;if(el.dataset.settingsJump)showSettingsView(el.dataset.settingsJump);page(el.dataset.page)}
});
['dialog-firewall','dialog-address'].forEach(id=>{const d=$(id);if(d)d.addEventListener('click',e=>{if(e.target===d)closeNetDialog(id);});});
async function api(path,body,method) {
  const m=method||(body===undefined?'GET':'POST');
  const r=await fetch(path,{method:m,headers:{'X-Token':token},body:body===undefined?undefined:JSON.stringify(body)});
  const j=await r.json();
  if(!r.ok) {
    if(r.status===403)delete localStorage.tn;
    throw Error(j.error?.message||j.error||'HTTP '+r.status)
  }
  return j
}
$('login').onclick=()=>{const t=prompt('Token printed during setup',token);if(t!==null){token=t;localStorage.tn=t;configLoaded=false;dirtyForms.clear();tick()}};
function updateRoleFields() {
  const worker=$('role-worker').checked,coordinator=$('role-coordinator').checked,broker=$('role-broker').checked;
  $('network-worker-fields').hidden=!worker;
  $('network-coordinator-fields').hidden=!coordinator;
  $('network-broker-fields').hidden=!broker;
  $('role-target').disabled=!worker;
  $('role-device').disabled=!worker;
  $('role-precision').disabled=!worker;
  $('role-merge-device').disabled=!coordinator;
  $('role-target').querySelector('option[value="local"]').disabled=!coordinator;
  if(!coordinator&&worker&&$('role-target').value==='local')$('role-target').value='remote';
  $('remote-status').hidden=!worker||$('role-target').value!=='remote';
}
['role-worker','role-coordinator','role-broker','role-target'].forEach(id=>$(id).onchange=updateRoleFields);
function renderNetworkRoles(r){
  // Live controls reflect applied roles, not an unsaved role draft.
  $('network-worker-roster').hidden=!r.coordinator;
  $('fed-settings-details').hidden=!r.coordinator;
  $('fed-leases-details').hidden=!r.coordinator;
  $('bidx-card').hidden=!r.coordinator&&!r.broker;
  $('fed-broker-card').hidden=!r.broker;
}
function ensureOption(sel,value){if(value&&![...sel.options].some(o=>o.value===value)){const o=document.createElement('option');o.value=value;o.textContent=value;sel.appendChild(o)}}
function computeSelection(c) {
  if(!c)return 'Not reported';
  const pref=c.device_preference||'unknown';
  const available=(c.available_backends||[]).map(b=>String(b).toUpperCase()).join(', ');
  const selection=c.device_error?'Unavailable: '+c.device_error:((c.backend||c.device)?String(c.backend||c.device).toUpperCase()+(c.device?' ('+c.device+')':''):'Unknown');
  return 'Configured: '+pref+' · Resolved: '+selection+(available?' · Usable: '+available:'')
}
function hardwareLine(c) {
  if(!c)return'';
  const mem=[c.vram_gb!=null?`VRAM ${c.vram_gb} GB`:null,c.ram_gb!=null?`RAM ${c.ram_gb} GB`:null].filter(Boolean).join(' · ');
  return 'Local compute selection: '+computeSelection(c)+(c.device_error?'':(' · '+(c.device_name||c.device||'?')+(mem?' · '+mem:'')+' · precision '+((c.precision_supported||[]).join('/')||'fp32')))+(c.torch_version?' · torch '+c.torch_version:'')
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
  $('coordinator-hardware').hidden=!r.coordinator&&!r.worker;
  $('role-summary').textContent=[r.coordinator?'Coordinator':null,r.worker?'Worker':null,r.broker?'Broker':null].filter(Boolean).join(' + ')||'Panel only';
  $('runtime-state').textContent='Worker process: '+({running:'running',draining:'finishing current job before switching',waiting_pair:'waiting for connection',disabled:'disabled',starting:'starting',error:'Startup error'}[w.phase]||w.phase)+(w.target?' · '+w.target:'');
  renderNetworkRoles(r);
  if(force||!isEditingForm('remote-form')) {
    if($('remote-address'))$('remote-address').value=c.remote_address||'';
  }
  currentRemoteServer=c.remote_server;
  if($('remote-status'))$('remote-status').textContent=c.remote_server?'Saved connection: '+c.remote_server:c.remote_address?'Configured target: '+c.remote_address:'No coordinator selected';
  if(!$('own-address').textContent)$('own-address').textContent='Panel: '+location.host;
}
$('roles-form').onsubmit=async e=> {
  e.preventDefault();
  try {
    await api('/api/roles',{instance_name:$('instance-name')?$('instance-name').value.trim():'',coordinator:$('role-coordinator').checked,worker:$('role-worker').checked,broker:$('role-broker').checked,target:$('role-target').value,device:$('role-device').value,precision:$('role-precision').value,merge_device:$('role-merge-device').value});
    clearDirtyForm('roles-form');
    $('role-message').textContent='Applied';
    await loadRoles(true);
    loadHardwareAudit().catch(()=>{});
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
  $('own-address').textContent='Advertised: '+n.advertise_host+':'+n.port+' · LAN: '+c.local_ip+(c.restart_required?' · Restart required':'');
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
$('upload-corpus').onclick=()=>$('corpus-file').click();
$('corpus-file').onchange=async()=>{
  const files=[...$('corpus-file').files];
  if(!files.length)return;
  const btn=$('upload-corpus'),msg=$('sample-status');btn.disabled=true;
  const results=[];
  try{
    for(const f of files){
      msg.textContent='Uploading '+f.name+'…';
      try{
        const r=await fetch('/api/corpus-upload?store_only=yes',{method:'POST',headers:{'X-Token':token,'X-Filename':encodeURIComponent(f.name)},body:f});
        const j=await r.json();if(!r.ok)throw Error(j.error||r.statusText);
        results.push(f.name+' added');
      }catch(e){results.push(f.name+': '+e.message)}
    }
    await loadDatasetLibrary();showDataView('library');
    msg.textContent=results.join(' · ');
  }catch(e){msg.textContent=e.message}
  finally{$('corpus-file').value='';btn.disabled=false}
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
  const dense=s.training?.experts?.length===0;
  const flex=s.training?.model?.arch_type==='flexolmo';
  const reference=flex||s.training?.model?.arch_type==='qwen3';
  const workers=Object.entries(s.nodes||{}).filter(([,v])=>v.online&&v.enabled&&(dense||v.slot!==null)&&!v.busy&&!v.corpus_busy&&(!reference||((v.protocol||v.capabilities?.protocol)>=(flex?9:8)&&v.capabilities?.transformers_version==='5.27.1'&&!String(v.device).startsWith('vulkan')&&v.capabilities?.backend!=='vulkan')));
  // Use registered names to identify queued work (not a worker-supplied label).
  const available=workers.filter(([n])=>!s.queued[n]);
  setHtmlIfChanged(select,available.length?available.map(([n,v])=>`<option value="${esc(n)}">${esc(workerLabel(n))}${dense?' · Dense':' · slot '+esc(v.slot)}</option>`).join(''):'<option value="">No eligible worker</option>');
  if(available.some(([n])=>n===previous))select.value=previous;
  const ready=s.training_data_ready??s.corpus_ready;
  const active=!!(s.roles?.coordinator&&ready&&!s.merge_running&&s.pipeline?.status!=='running');
  for(const btn of document.querySelectorAll('[data-training-stage]')){
    const stage=btn.dataset.trainingStage;
    btn.hidden=(dense&&stage!=='trunk')||(flex&&stage==='baseline');
    if(stage==='trunk')btn.textContent=dense?'Train dense model':flex?'Train public reference':'Train trunk';
    btn.disabled=btn.hidden||!active||!select.value||(stage==='expert'&&!s.files.includes('trunk'));
  }
  $('merge').textContent=dense?'Evaluate & export Safetensors':'Evaluate & merge experts';
  $('merge').disabled=!active||!s.files.includes('trunk')||Object.keys(s.queued).length>0||Object.values(s.nodes).some(v=>v.busy);
  $('run-context').textContent=(s.run_id?'Active run: '+s.run_id:'No active run')+(ready?' · Data ready':s.preprocessing_required?' · Prepare token shards in Training Data':' · Configure training data first')+(s.run_id&&recipeAppliesToNextRun?' · Updated recipe applies to the next new run.':'');
}
async function start(type,node) {
  if(lastState?.training?.experts?.length===0){if(type==='trunk')type='dense';else if(type==='merge')type='export'}
  const status=$('run-status');
  try {
    if((typeof trainingDirty!=='undefined'&&trainingDirty)||(typeof archStudio!=='undefined'&&archStudio.busy))
      throw Error('Apply or discard your training configuration changes before launching a job.');
    if(dataPanelState.dirty)throw Error('Save or discard your data configuration changes before launching a job.');
    const body={type};
    if(type!=='merge'&&type!=='export'){
      if(!node)throw Error('Select an available worker.');
      body.node=node;
      const steps=stepsOverride();
      if(steps!==null)body.steps=steps;
      if($('resume-active-run').checked)body.resume=true;
    }
    status.textContent='Submitting '+type+'…';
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
    top_p: Number($('infer-topp').value),
    min_p: Number($('infer-minp').value),
    repetition_penalty: Number($('infer-repeat').value),
    frequency_penalty: Number($('infer-frequency').value),
    presence_penalty: Number($('infer-presence').value),
    stop: $('infer-stop').value.split(/\r?\n/).filter(Boolean),
    seed: Number($('infer-seed').value),
    system: ($('infer-system').value || '').trim(),
  };
}

function inferGenerationOptions(params) {
  const {system, ...sampling} = params;
  return sampling;
}

function selectedInferModel() {
  return inferCatalog.find(m => m.id === $('infer-model').value);
}

let inferDetailKey = null;
let inferDeleteDetails = null;
let inferDeleting = false;
const inferRemoved = new Set();
let inferDetailsRequest = 0;
let inferApiSettings = null;
let inferApiSaving = false;

function updateInferConfigSummary() {
  const p = inferParams();
  const model = selectedInferModel();
  $('infer-cfg-pill').textContent = (model?.variant || 'No model') + ' · T=' + p.temperature.toFixed(1) + ' · max ' + p.max_tokens;
  $('infer-temp-val').textContent = p.temperature.toFixed(1);
  $('infer-length-val').textContent = String(p.max_tokens);
}

// The Gallery uses one authoritative inference selection and an independent
// adapter selection (adapters are assets, not callable models).
let galleryAdapter=null,galleryListKey='';
const galleryFormats = {safetensors:'Safetensors (.safetensors)',checkpoint:'Checkpoints (.pt)',adapter:'LoRA adapters (.zip)',remote:'Remote / unspecified'};
const galleryFamilies = {causal_lm:'Causal language model',unknown:'Unknown task'};
const galleryOrigins = {trained:'Local training',imported:'Imported',remote:'Remote',unknown:'Unknown origin'};
function setGalleryView(view) {
  if (!['library','inference','api'].includes(view)) return;
  document.querySelectorAll('[data-gallery-panel]').forEach(x=>x.hidden=x.dataset.galleryPanel!==view);
  document.querySelectorAll('[data-gallery-view]').forEach(x=>x.setAttribute('aria-pressed',String(x.dataset.galleryView===view)));
  if(view==='api')renderInferApiSettings();
  if(view==='library')renderGalleryLibrary();
}
document.querySelectorAll('[data-gallery-view]').forEach(b=>b.onclick=()=>setGalleryView(b.dataset.galleryView));
function localModelAsset(variant,metadata,architecture) {
  return {
    format:variant==='merged'?'safetensors':'checkpoint',
    filename:variant==='merged'?'merged.safetensors':variant+'.pt',
    family:'causal_lm',architecture:architecture||'',origin:'unknown',...metadata,
  };
}
function galleryItems() {
  const localRun=$('infer-run-select').value || 'all',active=lastState?.run_id;
  return [
    ...inferCatalog.map(m=>({...m,kind:'model',asset:m.asset||{format:'remote',family:'unknown',origin:'remote'}})),
    ...adapterRows.filter(a=>localRun==='all'||a.run_id===(localRun==='active'?active:localRun)).map(a=>({
      id:'adapter:'+a.run_id,kind:'adapter',label:'LoRA adapter · '+a.run_id,run_id:a.run_id,
      asset:a.asset||{format:'adapter',filename:'adapter.zip',family:'causal_lm',origin:'trained'},adapter:a,
    })),
  ];
}
function renderGalleryLibrary() {
  if($('page-inference').hidden) return;
  const items=galleryItems();
  if(galleryAdapter&&!items.some(x=>x.kind==='adapter'&&x.run_id===galleryAdapter))galleryAdapter=null;
  const model=selectedInferModel(),selected=galleryAdapter?'adapter:'+galleryAdapter:model?.id;
  const currentAdapter=galleryAdapter?adapterRows.find(x=>x.run_id===galleryAdapter):null;
  const term=$('gallery-search').value.trim().toLowerCase();
  const format=$('gallery-format').value,family=$('gallery-family').value,origin=$('gallery-origin').value;
  const shown=items.filter(m=> (!format||m.asset.format===format)&&(!family||m.asset.family===family)&&(!origin||m.asset.origin===origin)&&
    (!term||[m.label,m.id,m.run_id,m.asset.filename,m.asset.architecture,galleryFormats[m.asset.format],galleryFamilies[m.asset.family],galleryOrigins[m.asset.origin]].filter(Boolean).join(' ').toLowerCase().includes(term)));
  $('gallery-count').textContent=String(items.length);
  const html=Object.entries(galleryFormats).map(([key,title])=>{
    const group=shown.filter(x=>x.asset.format===key).sort((a,b)=>a.label.localeCompare(b.label));
    if(!group.length)return '';
    return '<h4 class="gallery-group-heading">'+esc(title)+' <span class="small muted">'+group.length+'</span></h4>'+group.map(x=>
      '<button type="button" class="gallery-asset-row" data-gallery-asset="'+esc(x.id)+'" aria-pressed="'+String(selected===x.id)+'">'+
      '<strong>'+esc(x.label)+'</strong><span>'+esc([x.asset.filename,galleryFamilies[x.asset.family]||'Unknown task',galleryOrigins[x.asset.origin]||'Unknown origin',x.asset.architecture].filter(Boolean).join(' · '))+'</span></button>').join('');
  }).join('') || '<p class="small muted">No matching model assets.</p>';
  if(galleryListKey!==html){$('gallery-list').innerHTML=html;galleryListKey=html}
  const visibleSelection=shown.some(x=>x.id===selected);
  $('gallery-empty').hidden=visibleSelection;
  $('gallery-model-detail').hidden=!visibleSelection||!model||!!currentAdapter;
  $('adapter-panel').hidden=!visibleSelection||!currentAdapter;
  if(currentAdapter){
    $('adapter-select').value=currentAdapter.run_id;
    $('gallery-adapter-meta').textContent=currentAdapter.run_id+' · base '+currentAdapter.base_run+
      (Number.isFinite(currentAdapter.bytes)?' · '+(currentAdapter.bytes/1048576).toFixed(2)+' MiB':'')+
      (currentAdapter.base_available?'':' · exact base unavailable; cannot compose');
    updateAdapterControls();
  }
  if(model){
    $('gallery-model-title').textContent=model.label;
    $('gallery-model-format').textContent=galleryFormats[model.asset?.format]||'Unspecified';
    $('gallery-model-id').value=model.apiModel;
    $('gallery-test-model').disabled=model.source==='federated'||inferRunning||inferDeleting||!lastState?.roles?.coordinator||!!lastState?.merge_running;
    $('gallery-model-capability').textContent=model.source==='federated'?
      'Remote endpoint only. Use its own credentials; local inference and deletion are unavailable.':
      model.variant==='merged'?'Supported for local text inference, Safetensors download and protected deletion.':
        'Supported for local text inference and protected deletion. Export to Safetensors through a Graph workflow for portable download.';
  }
}
$('gallery-list').onclick=e=>{
  const id=e.target.closest('[data-gallery-asset]')?.dataset.galleryAsset;
  if(!id||inferRunning||inferDeleting)return;
  const item=galleryItems().find(x=>x.id===id);if(!item)return;
  galleryAdapter=item.kind==='adapter'?item.run_id:null;
  if(item.kind==='model'){$('infer-model').value=item.id;updateInferSelection(lastState)}
  renderGalleryLibrary();
};
['gallery-search','gallery-format','gallery-family','gallery-origin'].forEach(id=>$(id).addEventListener(id==='gallery-search'?'input':'change',renderGalleryLibrary));
$('gallery-test-model').onclick=()=>{if(!$('gallery-test-model').disabled){setGalleryView('inference');$('infer-prompt').focus()}};
function renderInferApiSettings() {
  const field = $('infer-api-enabled');
  field.checked = inferApiSettings?.enabled === true;
  field.disabled = inferApiSaving || !inferApiSettings || !lastState?.roles?.coordinator;
  $('infer-api-status').textContent = !inferApiSettings ? 'Unavailable' : inferApiSettings.available ? 'On' : inferApiSettings.enabled ? 'Coordinator inactive' : 'Off';
  $('infer-api-status').className = 'pill ' + (inferApiSettings?.available ? 'good' : '');
  const base=window.location.origin + '/v1';
  $('infer-api-url').textContent=base;
  $('gallery-models-url').textContent=base+'/models';
  $('gallery-chat-url').textContent=base+'/chat/completions';
  $('gallery-completions-url').textContent=base+'/completions';
  const model=selectedInferModel(),local=!!model&&model.source!=='federated';
  $('gallery-api-model').value=local?model.apiModel:'';
  $('gallery-api-model-note').textContent=local?'The selected ID identifies this model precisely.':model?'Remote models are not exposed through this Coordinator.':'Select a local model in Library or Inference.';

}
async function loadInferApiSettings() {
  if (inferApiSaving) return;
  try { const settings = await api('/api/inference/settings'); if (!inferApiSaving) inferApiSettings = settings; }
  catch { if (!inferApiSaving) inferApiSettings = null; }
  renderInferApiSettings();
}
$('infer-api-enabled').onchange = async () => {
  const enabled = $('infer-api-enabled').checked;
  inferApiSaving = true;
  $('infer-api-enabled').disabled = true;
  try {
    inferApiSettings = await api('/api/inference/settings', {enabled});
    $('infer-api-note').textContent = 'External clients only. The local chat remains available.';
  } catch (e) {
    $('infer-api-note').textContent = e.message;
  } finally {
    inferApiSaving = false;
    renderInferApiSettings();
  }
};

function renderInferDetails(data) {
  $('infer-topk').max=String(Math.max(256,Number(data.vocab_size)||0));
  const fields = [
    ['Architecture',data.architecture],['Width',data.d_model],['Layers',data.layers],
    ['Attention heads',data.heads],['Context tokens',data.context],['Vocabulary',data.vocab_size],
    ['Tokenizer',data.tokenizer],['Configured experts',data.configured_experts],
    ['Model parameters',data.parameters == null ? null : Number(data.parameters).toLocaleString()],
    ['Included experts',(data.included_expert_slots||[]).length ? data.included_expert_slots.join(', ') : 'None'],
    ['Planned run parameters',data.planned_parameters == null ? null : Number(data.planned_parameters).toLocaleString()],
    ['Artifact size',data.artifact_bytes == null ? null : (data.artifact_bytes/1048576).toFixed(2)+' MiB'],
    ['Architecture hash',data.arch_hash],['Run created',data.created_at],['Parent model',data.posttraining?.base_run],['Objective',data.posttraining?.objective],['Weight update',data.posttraining?.update],['Training sequence length',data.posttraining?.sequence_length],['Imported model',data.imported?'Yes':null]
  ];
  $('infer-model-details').innerHTML = '<dl class="infer-details-list">'+fields.filter(([,v])=>v!=null&&v!=='').map(([k,v])=>'<dt>'+esc(k)+'</dt><dd>'+esc(String(v))+'</dd>').join('')+'</dl>';
  const entries = Object.entries(data.history || {});
  const val = Object.entries(data.validation_losses || {}).filter(([,v])=>typeof v==='number');
  const loss = v => typeof v==='number'?v.toFixed(4):'—';
  $('infer-history-content').innerHTML = (entries.map(([stage,m])=>'<div class="infer-history-stage"><strong>'+esc(stage)+'</strong><br>Steps '+esc(String(m.first_step))+'–'+esc(String(m.last_step))+' · '+esc(String(m.points))+' samples<br>Loss '+loss(m.first_loss)+' → '+loss(m.last_loss)+' · min '+loss(m.min_loss)+'</div>').join('') || '<p>No recorded training metrics for this run.</p>')+
    (val.length?'<div class="infer-history-stage"><strong>Validation loss</strong>'+(typeof data.before_validation_loss==='number'?'<div>Before posttraining: '+loss(data.before_validation_loss)+'</div>':'')+val.map(([k,v])=>'<div>'+esc(k)+': '+loss(v)+'</div>').join('')+'</div>':'');
}
async function loadInferDetails(force=false) {
  if ($('page-inference').hidden) return;
  const model = selectedInferModel();
  const key = model?.id || '';
  if (!force && key===inferDetailKey) return;
  inferDetailKey=key;
  const requestId=++inferDetailsRequest;
  $('infer-model-details').textContent='';
  $('infer-history-content').textContent='Select a trained model.';
  inferDeleteDetails=null;
  updateInferDelete();
  if (!model) return;
  if (model.source==='federated') {
    $('infer-model-details').textContent='Remote endpoint: '+model.base_url;
    $('infer-history-content').textContent='Training records are managed by the remote Coordinator.';
    return;
  }
  $('infer-model-details').textContent='Loading model details…';
  try {
    const data=await api('/api/inference/details?model='+encodeURIComponent(model.apiModel));
    if(requestId===inferDetailsRequest) {
      renderInferDetails(data);
      inferDeleteDetails={id:key,revision:data.delete_revision,blocked:data.delete_blocked};
      updateInferDelete();
    }
  } catch(e) {
    if(requestId===inferDetailsRequest) {
      $('infer-model-details').textContent='Model details unavailable: '+e.message;
      $('infer-history-content').textContent='No history available.';
    }
  }
}

// Active variants and the historical /v1 catalogue share one selection list.
// The active alias is never duplicated beside its run-qualified model ID.
function buildInferCatalog(s) {
  const selectedRun = $('infer-run-select').value || 'all';
  const activeRun = s?.run_id;
  const items = [];
  const seen = new Set();
  const add = m => {
    if (!m.id || seen.has(m.id) || inferRemoved.has(m.id)) return;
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
        asset:localModelAsset(m.id,inferOpenaiModels.find(x=>x.id===qualified)?.asset,shape?.arch_type),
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
      arch: m.asset?.architecture || (m.arch_hash ? ('arch ' + String(m.arch_hash).slice(0, 8)) : 'Saved checkpoint'),
      asset:localModelAsset(m.variant,m.asset),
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
        asset:{format:'remote',family:'unknown',origin:'remote'},
      });
    }
  }
  return entries;
}

let inferCatalogLoading=false;
async function loadInferenceCatalog(silent) {
  if(inferCatalogLoading)return;
  inferCatalogLoading=true;
  $('infer-models-refresh').disabled=true;
  try {
    const catalog=await api('/api/inference/catalog');
    inferOpenaiModels=Array.isArray(catalog.local_models)?catalog.local_models:[];
    if (!inferDeleting) for (const id of inferRemoved) {
      if (inferOpenaiModels.some(m=>m.id===id)) inferRemoved.delete(id);
    }
    inferFederatedModels=readFederatedCatalog(catalog.federated);
    applyAdapters(catalog.adapters||[]);
    $('gallery-status').textContent=catalog.federated?.error?'Remote catalog unavailable: '+catalog.federated.error:'';
    if (lastState) modelControls(lastState);
    await Promise.all([loadInferApiSettings(),loadInferDetails(true)]);
  } catch (e) {
    $('gallery-status').textContent='Model catalog unavailable: '+e.message;
    if (!silent) $('infer-status').textContent=e.message;
  } finally {
    inferCatalogLoading=false;
    $('infer-models-refresh').disabled=false;
  }
}

function updateInferDelete() {
  const model = selectedInferModel();
  const button = $('infer-model-delete');
  const details = inferDeleteDetails?.id === model?.id ? inferDeleteDetails : null;
  const remote = model?.source === 'federated';
  const busy = inferRunning || inferDeleting || lastState?.merge_running ||
    lastState?.pipeline?.status==='running' || Object.keys(lastState?.queued||{}).length>0 ||
    Object.values(lastState?.nodes||{}).some(n=>n.busy);
  button.hidden = !!remote;
  button.disabled = !model || remote || busy || !lastState?.roles?.coordinator ||
    !details?.revision || !!details?.blocked || model.apiModel!==model.run_id+':'+model.variant;
  const reason=details?.blocked || (model&&!remote&&busy ? 'Wait for jobs and inference to finish.' : '');
  button.title = reason || 'Permanently remove this checkpoint file.';
  $('infer-model-delete-reason').textContent=reason;
}
$('infer-model-delete').onclick = async () => {
  const model=selectedInferModel();
  const details=inferDeleteDetails;
  if($('infer-model-delete').disabled || !model || details?.id!==model.id) return;
  if(!confirm('Permanently delete '+model.apiModel+'? This removes the selected checkpoint file. Other models, datasets and training history are kept.')) return;
  inferDeleting=true;
  $('infer-model-delete-status').textContent='Deleting…';
  if(lastState) modelControls(lastState);
  try {
    const result=await api('/api/inference/models',{model:model.apiModel,revision:details.revision},'DELETE');
    inferRemoved.add(model.id);
    inferOpenaiModels=inferOpenaiModels.filter(m=>m.id!==model.id);
    if(lastState?.run_id===result.run_id) {
      lastState.inference_models=result.remaining||[];
      lastState.files=(lastState.files||[]).filter(f=>f!==result.variant);
    }
    inferDetailKey=null;
    modelKey='';
    if(lastState) modelControls(lastState);
    await loadInferenceCatalog(false);
    $('infer-model-delete-status').textContent='Deleted '+result.deleted+'.';
  } catch(e) {
    $('infer-model-delete-status').textContent=e.message;
    await loadInferDetails(true);
  } finally {
    inferDeleting=false;
    if(lastState) modelControls(lastState);
    else updateInferDelete();
  }
};

function updateInferSelection(s) {
  const allowed = !!s?.roles?.coordinator && !s.merge_running;
  const localModels = s?.inference_models || [];
  const has = id => !inferRemoved.has(s?.run_id+':'+id) && localModels.some(m => m.id === id);
  const model = selectedInferModel();
  const remote = model?.source === 'federated';
  $('infer-model').disabled = inferRunning || inferDeleting || !inferCatalog.length;
  $('gallery-list').inert=inferRunning||inferDeleting;
  $('infer-run-select').disabled = inferRunning || inferDeleting;
  $('infer-button').disabled = inferRunning || inferDeleting || !model || remote || !allowed;
  $('compare-button').hidden=lastState?.training?.experts?.length===0;
  $('compare-button').disabled = inferRunning || inferDeleting || !allowed || !has('trunk') || !has('merged');
  $('download-model').disabled = inferDeleting || !allowed || !model || remote || model.variant !== 'merged';
  $('infer-play-pill').textContent = inferRunning ? 'Generating…' : (remote ? 'Remote API only' : (model ? (allowed ? 'Ready' : 'Coordinator busy') : 'No model'));
  $('infer-model-info').textContent = !model ? 'No model in this view. Check saved runs or train a run.' :
    (remote ? model.label + ' · connect directly using the remote instance token.' :
      model.label + ' · run ' + model.run_id + ' · ' + model.arch);
  updateInferConfigSummary();
  renderInferApiSettings();
  loadInferDetails().catch(()=>{});
  updateInferDelete();
  renderGalleryLibrary();
}

function modelControls(s) {
  const runs = s.runs || [];
  const runSel = $('infer-run-select');
  const prevRun = runSel.value || 'all';
  const runOpts = ['<option value="all">All saved runs (' + runs.length + ')</option>', '<option value="active">Active run' + (s.run_id ? ' (' + esc(s.run_id) + ')' : '') + '</option>'];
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
      + '<p class="small">Send a prompt to test your trained TensorNets model interactively. Select a model above, and adjust generation settings beside the chat.</p>'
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
  for (const input of document.querySelectorAll('.infer-config-card input, .infer-config-card textarea')) {
    if (!input.reportValidity()) return;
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
        const r = await api('/api/inference/chat', {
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
$('infer-model').onchange = () => {galleryAdapter=null;updateInferSelection(lastState)};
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
['infer-topk', 'infer-topp', 'infer-minp', 'infer-repeat', 'infer-frequency', 'infer-presence', 'infer-stop', 'infer-seed', 'infer-system'].forEach(id => {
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
  $('infer-topp').value = '1';
  $('infer-minp').value = '0';
  $('infer-repeat').value = '1';
  $('infer-frequency').value = '0';
  $('infer-presence').value = '0';
  $('infer-stop').value = '';
  $('infer-seed').value = '42';
  $('infer-system').value = '';
  updateInferConfigSummary();
};
$('download-model').onclick = async () => {
  try {
    const model = selectedInferModel();
    if (!model || model.source==='federated' || model.variant!=='merged') return;
    const r = await fetch('/api/inference/download?model='+encodeURIComponent(model.apiModel), { headers: { 'X-Token': token } });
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
// Overview: execution identity, not run/model name, owns the detail panel.
let jobBoard={selected:null,listing:null,cursors:[null],page:0,listGeneration:0,detailGeneration:0,busy:false,lastDetail:null,deleting:false};
const jobTerminal=j=>!['queued','running','pending'].includes(j.status);
function jobTitle(j){
  if(j.kind==='corpus')return 'Corpus acquisition';
  if(j.kind==='preprocessing')return j.type==='posttraining_data'?'Posttraining data preparation':'Data preparation';
  if(j.type==='posttrain')return 'Posttraining';
  if(j.kind==='graph')return 'Graph workflow';
  if(j.kind==='pipeline')return j.experts_only?'Expert pipeline':'Training pipeline';
  if(j.kind==='merge')return j.dense?'Evaluate & export':'Evaluate & merge';
  if(j.type==='expert')return 'Expert '+j.slot;
  if(j.type==='trunk')return j.dense?'Dense training':'Train trunk';
  if(j.type==='baseline')return 'Baseline training';
  return j.type||j.kind||'Job';
}
const jobStateLabels={queued:'Queued',pending:'Pending',running:'Running',completed:'Completed',failed:'Failed',cancelled:'Cancelled',stopped:'Stopped',interrupted:'Interrupted',underfilled:'Underfilled'};
function jobPill(j){return '<span class="pill '+(j.status==='completed'?'good':j.status==='running'||j.status==='queued'?'warn':jobTerminal(j)?'job-error':'')+'">'+esc(jobStateLabels[j.status]||j.status)+'</span>'}
const jobNumber=x=>typeof x==='number'&&Number.isFinite(x);
const jobFmt=(x,d=3)=>jobNumber(x)?x.toLocaleString('en-US',{maximumFractionDigits:d}):'—';
function jobBytes(n){if(!jobNumber(n))return '—';return n>=1e9?jobFmt(n/1e9,2)+' GB':n>=1e6?jobFmt(n/1e6,2)+' MB':jobFmt(n,0)+' B'}
function jobDate(t){return jobNumber(t)?new Date(t*1000).toLocaleString():''}
function jobDuration(t){if(!jobNumber(t)||t<0)return '—';const s=Math.floor(t);return (s>=3600?Math.floor(s/3600)+'h ':'')+(s>=60?Math.floor(s%3600/60)+'m ':'')+(s%60)+'s'}
function jobProgress(j){
  const p=j.progress||j;
  if(j.kind==='training'&&jobNumber(p.step)&&jobNumber(p.total))return jobFmt(p.step,0)+' / '+jobFmt(p.total,0)+' steps'+(j.status==='running'&&j.phase&&j.phase!=='train_start'?' · '+workerPhase({busy:j}):'');
  if(j.kind==='training'&&j.steps!=null)return jobFmt(j.steps,0)+' requested steps';
  if(['pipeline','graph'].includes(j.kind)&&jobNumber(j.completed_stages)&&jobNumber(j.total_stages))return j.completed_stages+' / '+j.total_stages+' stages';
  if(j.kind==='preprocessing'&&j.shards_total!=null)return (j.shards_done||0)+' / '+j.shards_total+' token shards';
  if(j.kind==='corpus'&&jobNumber(j.stored_bytes??j.clean_bytes))return jobBytes(j.stored_bytes??j.clean_bytes)+(j.target_bytes!=null?' / '+jobBytes(j.target_bytes):j.text_mode==='original-v1'?' original files':' text');
  return j.phase?String(j.phase).replaceAll('_',' '):'';
}
function jobRow(j){
  const selected=jobBoard.selected===j.event_id;
  const meta=[j.node?workerLabel(j.node):null,j.run_id||j.corpus_id,jobDate(j.finished_at||j.created_at)].filter(Boolean).join(' · ');
  return `<button type="button" class="job-row ${selected?'selected':''}" data-job-id="${esc(j.event_id)}" aria-expanded="${selected}" aria-controls="job-detail-card"><span class="job-row-left"><strong>${esc(jobTitle(j))}${j.resume?' <span class="small muted">(resume)</span>':''}</strong><span class="small muted job-row-meta">${esc(meta)}</span></span><span class="job-row-progress small">${esc(jobProgress(j))}${j.status==='running'&&j.online===false?' <span class="job-error">Worker offline</span>':''}</span>${jobPill(j)}<span aria-hidden="true" class="job-chevron">${selected?'▾':'›'}</span></button>`;
}
function renderJobBoard(){
  const data=jobBoard.listing;if(!data)return;
  const groups=[['Running',data.active.filter(j=>j.status==='running')],['Queued',data.active.filter(j=>j.status!=='running')],['Finished',data.finished]];
  const focus=document.activeElement?.dataset?.jobId;
  const changed=setHtmlIfChanged($('job-list'),groups.map(([name,jobs])=>`<section class="job-group"><div class="job-group-heading"><h3>${name}</h3><span class="pill">${jobs.length}</span></div>${jobs.length?'<div class="job-group-rows">'+jobs.map(jobRow).join('')+'</div>':'<p class="small muted job-empty">No '+name.toLowerCase()+' jobs.</p>'}</section>`).join(''));
  if(changed&&focus){const btn=[...$('job-list').querySelectorAll('[data-job-id]')].find(e=>e.dataset.jobId===focus);btn?.focus({preventScroll:true})}
  $('job-newer').disabled=jobBoard.page===0;
  $('job-older').disabled=data.next_cursor==null;
  $('job-clear-history').disabled=jobBoard.deleting||!data.finished.length;
  $('job-page-label').textContent='Finished history · page '+(jobBoard.page+1);
  $('job-list-status').textContent='';
}
async function refreshJobList(force=false){
  if($('page-overview').hidden||jobBoard.deleting||(!force&&jobBoard.busy))return;
  const gen=++jobBoard.listGeneration;jobBoard.busy=true;
  const before=jobBoard.cursors[jobBoard.page];
  try{
    const data=await api('/api/jobs?limit=15'+(before?'&before='+encodeURIComponent(before):''));
    if(gen!==jobBoard.listGeneration)return;
    if(!Array.isArray(data.active)||!Array.isArray(data.finished))throw Error('Job history not available');
    jobBoard.listing=data;renderJobBoard();
  }catch(e){if(gen===jobBoard.listGeneration)$('job-list-status').textContent=e.message}
  finally{if(gen===jobBoard.listGeneration)jobBoard.busy=false}
}
function jobStageModel(j,d){
  const codes=new Set(d.observed||[]),phase=j.phase||d.latest_phase||'',done=j.status==='completed',queued=j.status==='queued'||j.status==='pending';
  let labels=[],index=0,skip=[];
  if(j.type==='posttrain'){
    labels=['Queued','Load base & tokens','Baseline validation','Train','Validate & export','Transfer & verify','Finished'];
    const rank=c=>c==='job_completed'?6:/^(upload|wire_receive|commit_)/.test(c)?5:/^(post_validation|post_export)/.test(c)?4:/^(step|train_start)/.test(c)?3:c==='post_baseline'?2:/^(job_started|job_config|prepared_|peer_|http_download)/.test(c)?1:0;
    index=Math.max(j.status==='running'?1:0,rank(phase),...[...codes].map(rank));
    if(j.checkpoint_committed)index=Math.max(index,5);
  }else if(j.kind==='training'){
    labels=['Queued','Prepare','Train','Checkpoint','Transfer','Verify','Finished'];
    const rank=c=>c==='job_completed'?6:/^(upload_ack|disk_stage|validate_|commit_)/.test(c)?5:/^(upload|wire_receive)/.test(c)?4:/^(optimizer_cpu|weights_cpu|serialize)/.test(c)?3:/^(step|train_start)/.test(c)?2:/^(job_started|job_config|shard|http_download|peer_|prepared_)/.test(c)?1:0;
    index=Math.max(j.status==='running'?1:0,rank(phase),...[...codes].map(rank));
    if(j.checkpoint_committed)index=Math.max(index,5);
  }else if(j.kind==='merge'){
    const coordinated=codes.has('assembly')||j.strategy==='tns-flexolmo-coordinated-v1';
    labels=['Evaluate experts',coordinated?'Assemble experts':'Router (if needed)','Validate','Export','Finished'];
    if(j.dense)labels=['Prepare','Validate','Export','Finished'];
    const m=j.dense?{evaluation_start:0,validation_start:1,export_start:2,export_done:3}:{evaluation_start:0,expert_gate:0,router_start:1,assembly:1,step:1,validation_start:2,export_start:3,export_done:4};
    index=Math.max(0,...[...codes].map(c=>m[c]??0),/export/i.test(phase)?labels.length-2:/validat/i.test(phase)?labels.length-3:/router/i.test(phase)&&!j.dense?1:0);
    if(!j.dense&&!coordinated&&!codes.has('router_start')&&index>1)skip=[1];
  }else if(j.kind==='pipeline'){
    labels=[...(!j.experts_only?[j.dense?'Dense training':'Trunk training']:[]),...(j.experts||j.experts_only||phase==='experts'?['Experts'+(j.experts?' ('+j.experts+')':'')]:[]),...(!j.no_merge?['Evaluate & export']:[]),'Finished'];
    if(phase==='experts')index=labels.findIndex(l=>l.startsWith('Experts'));
    else if(phase==='merge')index=labels.findIndex(l=>l.startsWith('Evaluate'));
    else if(phase==='done')index=labels.length-1;
    index=Math.max(0,index);
  }else if(j.kind==='corpus'){
    labels=['Plan sources','Await workers',j.text_mode==='original-v1'?'Download & verify':'Acquire & prepare','Ready'];
    index=phase==='waiting_workers'?1:phase==='acquiring'||phase==='retry_wait'?2:phase==='ready'?3:0;
  }else labels=['Queued','Running','Finished'],index=queued?0:1;
  if(done)index=labels.length-1;
  const failed=jobTerminal(j)&&!done;
  return {labels,index,skip,failed,queued,done};
}
function jobProcess(j,d){
  const {labels,index,skip,failed,queued,done}=jobStageModel(j,d);
  return `<ol class="job-process" aria-label="Execution process">${labels.map((l,i)=>{
    const state=skip.includes(i)?'skipped':i<index||done?'done':i===index?(failed?'failed':queued?'waiting':'current'):'waiting';
    const mark=state==='done'?'✓':state==='failed'?'!':state==='skipped'?'–':i+1;
    return `<li class="job-stage ${state}" ${state==='current'?'aria-current="step"':''}><span class="job-stage-dot">${mark}</span><span>${esc(l)}</span><span class="small muted">${state==='done'?'Done':state==='current'?'In progress':state==='failed'?'Stopped here':state==='skipped'?'Skipped':'Waiting'}</span></li>`;
  }).join('')}</ol>`;
}
function jobBar(label,done,total,unit=''){
  if(!jobNumber(done)||!jobNumber(total)||total<=0)return '';
  const pct=Math.max(0,Math.min(100,done/total*100));
  const value=unit==='bytes'?jobBytes(done)+' / '+jobBytes(total):jobFmt(done,0)+' / '+jobFmt(total,0);
  return `<div class="job-bar"><div><strong>${esc(label)}</strong><span class="small muted">${esc(value)} · ${jobFmt(pct,1)}%</span></div><progress aria-label="${esc(label)}" max="100" value="${pct}"></progress></div>`;
}
function jobChart(title,points,unit){
  const pts=downsampleCurve((points||[]).filter(p=>jobNumber(p[0])&&jobNumber(p[1])),400);
  if(!pts.length)return '';
  const w=540,h=190,pad=43,r=14,t=14,b=31;
  const xs=pts.map(p=>p[0]),ys=pts.map(p=>p[1]),xmin=Math.min(...xs),xmax=Math.max(...xs);let lo=Math.min(...ys),hi=Math.max(...ys);if(lo===hi){const delta=Math.max(.01,Math.abs(lo)*.05);lo-=delta;hi+=delta}
  const x=v=>pad+(w-pad-r)*(v-xmin)/(xmax-xmin||1),y=v=>t+(h-t-b)*(hi-v)/(hi-lo||1);
  const path=pts.map((p,i)=>(i?'L':'M')+x(p[0]).toFixed(2)+' '+y(p[1]).toFixed(2)).join(' ');
  const ticks=[hi,(hi+lo)/2,lo].map(v=>`<line x1="${pad}" y1="${y(v)}" x2="${w-r}" y2="${y(v)}" class="job-gridline"/><text x="${pad-5}" y="${y(v)+4}" text-anchor="end">${esc(jobFmt(v,2))}</text>`).join('');
  return `<figure class="job-chart"><figcaption><strong>${esc(title)}</strong><span>${esc(jobFmt(pts.at(-1)[1],3))} ${esc(unit)}</span></figcaption><svg viewBox="0 0 ${w} ${h}" role="img" aria-label="${esc(title)} over training steps">${ticks}<path d="${path}" class="job-chart-line"/><circle cx="${x(pts.at(-1)[0])}" cy="${y(pts.at(-1)[1])}" r="3" class="job-chart-point"/><text x="${pad}" y="${h-10}">${esc(jobFmt(xmin,0))}</text><text x="${w-r}" y="${h-10}" text-anchor="end">${esc(jobFmt(xmax,0))}</text><text x="${w/2}" y="${h-10}" text-anchor="middle">Step</text></svg></figure>`;
}
function jobResults(j,d){
  const rows=[['Before posttraining',j.before_loss],['After posttraining',j.after_loss],['Dense model',j.dense?j.merged_loss:null],['Trunk',!j.dense?j.trunk_loss:null],['Merged',!j.dense?j.merged_loss:null],['Baseline',j.baseline_loss]].filter(([,v])=>jobNumber(v));
  if(!rows.length&&!(d.gate||[]).length)return j.kind==='merge'&&jobTerminal(j)?'<p class="muted small">No execution-specific validation metrics recorded.</p>':'';
  const max=Math.max(0.01,...rows.map(([,v])=>v));
  return '<h3>Validation results</h3><p class="small muted">Validation loss · lower is better</p><div class="job-result-bars">'+rows.map(([name,v])=>`<div class="job-result-row"><span>${esc(name)}</span><span class="job-result-track"><span style="width:${Math.max(0,v/max*100).toFixed(2)}%"></span></span><strong>${esc(jobFmt(v,4))}</strong></div>`).join('')+'</div>'+
    ((d.gate||[]).length?'<div class="job-gates">'+d.gate.map(g=>`<p class="small">Expert ${esc(g.slot)} · ${esc(jobFmt(g.without,4))} → ${esc(jobFmt(g.with,4))} · <strong>${g.accepted?'Accepted':'Rejected'}</strong></p>`).join('')+'</div>':'');
}
function renderJobDetail(d){
  const j=d.job,p=j.progress||{};
  $('job-detail-remove').hidden=!jobTerminal(j);
  $('job-detail-remove').disabled=jobBoard.deleting;
  $('job-detail-title').textContent=jobTitle(j);
  $('job-detail-meta').textContent=[j.node?workerLabel(j.node):null,j.run_id||j.corpus_id,j.job_id||j.event_id].filter(Boolean).join(' · ');
  $('job-detail-status').textContent='';
  const bars=jobBar('Training steps',p.step,p.total)+jobBar('Stages completed',j.completed_stages,j.total_stages)+jobBar(j.text_mode==='original-v1'?'Original files':'Text data',j.stored_bytes??j.clean_bytes,j.target_bytes,'bytes')+jobBar(j.text_mode==='original-v1'?'File entries checked':'Files processed',j.files_done,j.files_total);
  const phaseDetail=j.phase_details||{}, tr=d.transfer&&String(d.transfer.phase).startsWith('wire_receive')?d.transfer:jobNumber(phaseDetail.bytes_done)&&jobNumber(phaseDetail.bytes_total)?{...phaseDetail,phase:j.phase}:d.transfer;
  const transfer=tr?jobBar('Transfer · '+String(tr.phase||'').replaceAll('_',' '),tr.bytes_done,tr.bytes_total,'bytes'):'';
  const tasks=(j.tasks||[]).filter(t=>t.worker&&t.status!=='complete').map(t=>'<div class="job-task"><strong>'+esc(workerLabel(t.worker))+'</strong> <span class="small muted">'+esc(t.phase||t.status)+'</span>'+jobBar('Download',t.downloaded_bytes,t.download_total,'bytes')+'</div>').join('');
  const stats=[['Training loss',p.loss],['Tokens / s',p.tokens_s],['ETA (training)',jobNumber(p.eta_s)?jobDuration(p.eta_s):null],['Elapsed',jobNumber(j.created_at)?jobDuration((j.finished_at||Date.now()/1000)-j.created_at):null],['Documents',j.documents],[j.text_mode==='original-v1'?'Original files':'Tiles',j.tiles],['Raw data',jobNumber(j.raw_bytes)?jobBytes(j.raw_bytes):null],['Stored originals',jobNumber(j.stored_bytes)?jobBytes(j.stored_bytes):null],['Text data',jobNumber(j.clean_bytes)?jobBytes(j.clean_bytes):null]].filter(([,v])=>v!=null);
  const charts=jobChart(j.kind==='merge'?'Router training loss':'Training loss',d.loss,'')+jobChart('Throughput',d.speed,'tokens/s');
  const finalNote=j.kind==='training'&&j.status==='completed'?(j.message||'Execution completed')+'. Training loss is not validation loss.':j.message||'';
  const recentOpen=$('job-detail-content').querySelector('.job-recent')?.open;
  const recent=(d.recent||[]).map(e=>`<li><span class="small muted">${esc(e.time?new Date(e.time).toLocaleTimeString():'')}</span><span>${esc(e.message)}</span></li>`).join('');
  setHtmlIfChanged($('job-detail-content'),`<div class="job-detail-heading">${jobPill(j)}<span class="small muted">${esc(!jobTerminal(j)&&(d.latest_phase||j.phase)?String(d.latest_phase||j.phase).replaceAll('_',' '):jobDate(j.finished_at||j.created_at))}</span></div>${jobProcess(j,d)}${j.status==='running'&&j.online===false?'<p class="job-error">Worker heartbeat expired. The job remains running until the coordinator receives a terminal result.</p>':''}${bars}${transfer}${tasks}${stats.length?'<div class="job-stats">'+stats.map(([k,v])=>`<div><span class="small muted">${esc(k)}</span><strong>${esc(typeof v==='number'?jobFmt(v,4):v)}</strong></div>`).join('')+'</div>':''}${charts?'<div class="job-charts">'+charts+'</div>':j.kind==='training'?'<p class="small muted">No execution-specific training measurements recorded yet.</p>':''}${jobResults(j,d)}${finalNote?`<p class="job-outcome ${jobTerminal(j)&&j.status!=='completed'?'job-error':''}">${esc(finalNote)}</p>`:''}${recent?'<details class="job-recent"><summary>Recent execution events</summary><ul>'+recent+'</ul></details>':''}`);
  if(recentOpen&&$('job-detail-content').querySelector('.job-recent'))$('job-detail-content').querySelector('.job-recent').open=true;
}
async function refreshJobDetail(force=false){
  const id=jobBoard.selected;if(!id||$('page-overview').hidden)return;
  if(!force&&(jobBoard.detailBusy||(jobBoard.lastDetail&&jobTerminal(jobBoard.lastDetail.job))))return;
  const gen=++jobBoard.detailGeneration;jobBoard.detailBusy=true;
  try{
    const data=await api('/api/jobs/'+encodeURIComponent(id));
    if(gen!==jobBoard.detailGeneration||id!==jobBoard.selected)return;
    jobBoard.lastDetail=data;renderJobDetail(data);
  }catch(e){if(gen===jobBoard.detailGeneration&&id===jobBoard.selected)$('job-detail-status').textContent=e.message}
  finally{if(gen===jobBoard.detailGeneration)jobBoard.detailBusy=false}
}
function selectJob(id){
  jobBoard.selected=id;jobBoard.detailGeneration++;jobBoard.detailBusy=false;jobBoard.lastDetail=null;
  $('job-detail-card').hidden=!id;$('job-detail-remove').hidden=true;
  renderJobBoard();
  if(id){$('job-detail-title').textContent='Job details';$('job-detail-meta').textContent='';$('job-detail-status').textContent='Loading execution…';setHtmlIfChanged($('job-detail-content'),'');refreshJobDetail(true)}
}
$('job-list').addEventListener('click',e=>{const btn=e.target.closest('[data-job-id]');if(btn){selectJob(jobBoard.selected===btn.dataset.jobId?null:btn.dataset.jobId);if(jobBoard.selected)requestAnimationFrame(()=>$('job-detail-card').scrollIntoView({block:'nearest',behavior:'smooth'}))}});
$('job-detail-close').onclick=()=>selectJob(null);
async function removeJobHistory(all=false){
  if(jobBoard.deleting)return;
  const id=jobBoard.selected;
  if(!all&&(!id||!jobBoard.lastDetail||!jobTerminal(jobBoard.lastDetail.job)))return;
  if(!confirm((all?'Remove all finished jobs from Overview (all pages)?':'Remove this finished job from Overview?')+
     '\nRunning jobs, checkpoints, logs and agent wake receipts are retained.'))return;
  jobBoard.deleting=true;jobBoard.listGeneration++;
  $('job-clear-history').disabled=true;$('job-detail-remove').disabled=true;
  try{
    const result=await api(all?'/api/jobs?finished=yes':'/api/jobs/'+encodeURIComponent(id),undefined,'DELETE');
    if((!all&&jobBoard.selected===id)||(all&&(jobBoard.lastDetail&&jobTerminal(jobBoard.lastDetail.job)||jobBoard.listing?.finished.some(j=>j.event_id===jobBoard.selected))))selectJob(null);
    jobBoard.page=0;jobBoard.cursors=[null];jobBoard.deleting=false;
    await refreshJobList(true);
    $('job-list-status').textContent=result.removed+' finished '+(result.removed===1?'job':'jobs')+' removed from Overview.';
  }catch(e){$('job-list-status').textContent=e.message}
  finally{jobBoard.deleting=false;jobBoard.busy=false;
    $('job-clear-history').disabled=!jobBoard.listing?.finished.length;
    $('job-detail-remove').disabled=false;
  }
}
$('job-detail-remove').onclick=()=>removeJobHistory(false);
$('job-clear-history').onclick=()=>removeJobHistory(true);
$('job-refresh').onclick=()=>{refreshJobList(true);refreshJobDetail(true)};
$('job-older').onclick=()=>{if(jobBoard.listing?.next_cursor!=null){jobBoard.cursors[++jobBoard.page]=jobBoard.listing.next_cursor;refreshJobList(true)}};
$('job-newer').onclick=()=>{if(jobBoard.page>0){jobBoard.page--;refreshJobList(true)}};
// Saved runs are independent of the paginated execution-history board.
let savedRuns=[],savedRunLoading=false,savedRunDeleting=false;
function renderSavedRun(){
  const item=savedRuns.find(x=>x.run_id===$('saved-run-select').value);
  $('saved-run-delete').disabled=savedRunDeleting||!item?.delete_revision||!!item.delete_blocker;
  $('saved-run-meta').textContent=!item?'Select a saved run to inspect its deletion status.':
    (item.delete_blocker||((item.checkpoints?.length||0)+' checkpoint(s) · '+(item.unreadable?'Unreadable run metadata · ':'')+'Deletes this run only; datasets and other runs are kept.'));
}
async function loadSavedRuns(){
  if(savedRunLoading||savedRunDeleting||!$('saved-runs').open)return;
  savedRunLoading=true;
  try{
    const response=await api('/api/runs');savedRuns=response.runs||[];
    const select=$('saved-run-select'),previous=select.value;
    const options=[['','Select a saved run'],...savedRuns.map(r=>[r.run_id,r.run_id+(response.active_run_id===r.run_id?' · active selection':'')])];
    if(JSON.stringify([...select.options].map(o=>[o.value,o.text]))!==JSON.stringify(options)){
      select.replaceChildren(...options.map(([id,label])=>new Option(label,id)));
      if(savedRuns.some(r=>r.run_id===previous))select.value=previous;
    }
    renderSavedRun();
  }catch(e){$('saved-run-meta').textContent=e.message;$('saved-run-delete').disabled=true}
  finally{savedRunLoading=false}
}
$('saved-runs').ontoggle=()=>{if($('saved-runs').open)loadSavedRuns()};
$('saved-run-select').onchange=renderSavedRun;
$('saved-run-delete').onclick=async()=>{
  const item=savedRuns.find(r=>r.run_id===$('saved-run-select').value);
  if(!item?.delete_revision||item.delete_blocker||savedRunDeleting)return;
  if(!confirm('Permanently delete run '+item.run_id+' and all its '+(item.checkpoints?.length||0)+' checkpoints, metadata and local logs?\nDatasets, other runs and agent completion receipts stay intact.'))return;
  savedRunDeleting=true;renderSavedRun();
  try{
    const result=await api('/api/runs/'+encodeURIComponent(item.run_id)+'?revision='+encodeURIComponent(item.delete_revision),undefined,'DELETE');
    if(jobBoard.lastDetail?.job?.run_id===item.run_id)selectJob(null);
    savedRunDeleting=false;
    await loadSavedRuns();
    await refreshJobList(true);
    $('saved-run-meta').textContent=result.cleanup_warning||('Deleted run '+item.run_id+'.');
  }catch(e){savedRunDeleting=false;renderSavedRun();$('saved-run-meta').textContent=e.message}
  finally{savedRunDeleting=false}
};
function refreshOverview(){if(!$('page-overview').hidden){refreshJobList();refreshJobDetail();loadSavedRuns()}}
function render(s) {
  modelControls(s);
  const list=Object.entries(s.nodes).sort(([a,x],[b,y])=>Number(!!y.local_worker)-Number(!!x.local_worker)||a.localeCompare(b));
  $('status').textContent=s.result.status;
  $('connection-dot').classList.add('online');
  const activeRoleNames=[s.roles?.coordinator?'Coordinator':null,s.roles?.worker?'Worker':null,s.roles?.broker?'Broker':null].filter(Boolean);
  $('connection-status').textContent=(activeRoleNames.length?activeRoleNames.join(' + '):'Instance')+' reachable';
  $('connection-dot').parentElement.title=$('connection-status').textContent;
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
        $('role-mode-desc').textContent='Coordinator training controls are disabled on this instance. Connect to a remote coordinator under Network → Connect node.';
        if(netBtn){netBtn.dataset.page='network';netBtn.textContent='Open Network';}
      } else if(s.roles?.broker&&!s.roles?.worker) {
        $('role-mode-desc').textContent='Coordinator training controls are disabled on this instance. Manage federation networks and broker settings under Network.';
        if(netBtn){netBtn.dataset.page='network';netBtn.textContent='Open Network';}
      } else if(s.roles?.worker&&s.roles?.broker) {
        $('role-mode-desc').textContent='Coordinator training controls are disabled on this instance. Manage outgoing connections and broker federation under Network.';
        if(netBtn){netBtn.dataset.page='network';netBtn.textContent='Open Network';}
      } else {
        $('role-mode-desc').textContent='Coordinator training controls are disabled on this instance. Enable a role under Network.';
        if(netBtn){netBtn.dataset.page='network';netBtn.textContent='Open Network';}
      }
      if(!initialRoleRouted&&!userNavigated) {
        initialRoleRouted=true;
        page('network');
      }
    } else if(!wasHidden) {
      requestAnimationFrame(refreshVisibleTileGrids);
    }
    if(wasHidden!==roleBanner.hidden) requestAnimationFrame(refreshVisibleTileGrids);
  }
  $('job-overview-meta').textContent=list.filter(([,v])=>v.online).length+'/'+list.length+' workers online · '+((s.training_data_ready??s.corpus_ready)?'Data ready':s.preprocessing_required?'Data preparation required':'Data missing');
  if(s.roles)renderNetworkRoles(s.roles);
  $('worker-count').textContent=list.length+' workers';
  const classicSlots=Boolean(s.training?.experts?.length);$('network-legacy-slot-label').hidden=!classicSlots;$('network-legacy-slots').disabled=!classicSlots;
  renderRunControls(s);
  trainingFromState(s);
if(!$('nodes').contains(document.activeElement)||document.activeElement.tagName==='BUTTON')setHtmlIfChanged($('nodes'),list.map(([n,v])=>{const pref=drafts.get(n)||v;const busy=Boolean(v.busy||v.corpus_busy||s.queued[n]);const srcLabel=v.local_worker?'Local · Coordinator':(v.radar_approved?(v.endpoint?'Radar approved · '+v.endpoint:'Radar approved'):(v.endpoint||'Manually connected'));return `<article class="worker" data-name="${esc(n)}"><div><h3>${esc(workerLabel(n))}</h3><div class="small muted">${esc(srcLabel)} · ${esc(v.device||'–')}</div><div class="worker-hw">${workerHardware(v)}</div><span class="pill ${v.online?'good':(v.radar_approved?'warn':'')}">${v.online?'Online':(v.radar_approved?'Approved · awaiting poll':'Offline')}</span> <span class="pill ${busy?'warn':''}">${busy?esc(workerPhase(v)):v.enabled?'Enabled':'Disabled'}</span>${v.error?`<p class="error small">${esc(v.error)}</p>`:''}</div><div class="controls"><select class="legacy-slot-control" aria-label="Classic expert slot" ${(v.busy||v.corpus_busy||s.training?.experts?.length===0)?'disabled':''}><option value="" ${pref.slot===null?'selected':''}>${s.training?.experts?.length===0?'Dense · no slot required':'No slot'}</option>${slotOptions(s,pref.slot)}</select><label><input type="checkbox" ${pref.enabled?'checked':''} ${(v.busy||v.corpus_busy)?'disabled':''}> Enable</label><button data-save="1" ${(v.busy||v.corpus_busy)?'disabled':''}>Save</button>${v.radar_approved&&v.peer_id?`<button type="button" class="subtle" data-radar-act="revoke" data-peer-id="${esc(v.peer_id)}">Revoke</button><button type="button" class="subtle" data-radar-act="ban" data-peer-id="${esc(v.peer_id)}">Ban</button>`:''}</div></article>`}).join('')||'<div class="empty">No workers yet. Enable the worker role on another machine and connect it to this coordinator.</div>');
  refreshOverview();
}
function workerPhase(v){
  if(v.corpus_busy){const c=v.corpus_busy;return (c.preparation_id?'Preprocessing · ':'Corpus · ')+(c.phase||'assigned').replaceAll('_',' ')+(c.download_total?' · '+Math.min(100,Math.round(100*(c.downloaded_bytes||0)/c.download_total))+'%':'')}
  const job=v.busy;
  if(!job||!job.phase)return 'Busy';
  const labels={train_start:'Training',optimizer_cpu_start:'Copying optimizer',optimizer_cpu_done:'Optimizer ready',weights_cpu_start:'Copying weights',weights_cpu_done:'Weights ready',serialize_start:'Serializing checkpoint',serialize_done:'Checkpoint ready',upload_start:'Uploading checkpoint',upload_sent:'Uploading checkpoint',upload_ack:'Checkpoint accepted',shard_start:'Preparing dataset',shard_ready:'Dataset ready',http_download_start:'Downloading artifact',peer_download_start:'Peer download',peer_progress:'Peer download'};
  const d=job.phase_details||{},p=d.bytes_total>0&&d.bytes_done!=null?' · '+Math.min(100,Math.round(100*d.bytes_done/d.bytes_total))+'%':'';
  return (labels[job.phase]||job.phase.replaceAll('_',' '))+p
}
function workerHardware(v){const c=v&&v.capabilities;if(!c)return `<span class="small muted">Hardware: ${esc(v&&v.device||'not reported')}</span>`;
if(c.device_error)return `<span class="pill warn">Device unavailable</span> <span class="small">${esc(c.device_error)}</span>`;
const mem=[c.vram_gb!=null?`VRAM ${esc(c.vram_gb)} GB`:null,c.ram_gb!=null?`RAM ${esc(c.ram_gb)} GB`:null].filter(Boolean).join(' · ');
const avail=(c.available_backends||[]).map(b=>String(b).toUpperCase()).join(', ');
return `<span class="pill hw-backend" title="${v.online?'Reported worker backend':'Last known / configured backend'}">${esc(String(c.backend||'?').toUpperCase())}</span> <span class="small">${esc(c.device_name||c.device||'')}</span>${mem?` <span class="small muted">· ${mem}</span>`:''}${(c.precision_supported||[]).length?` <span class="small muted">· ${esc(c.precision_supported.join('/'))}</span>`:''}${avail?`<div class="small muted">Usable: ${esc(avail)}${c.device_preference?' · Configured: '+esc(c.device_preference):''}</div>`:''}`}
// ---- Applied training state and starter corpus ----
let schema=null,presetsList=[],trainingSaved=null,trainingRecipe=null,trainingDirty=false,trainingLoading=false,draftPreset=null;
let recipeAppliesToNextRun=false;
const clone=o=>JSON.parse(JSON.stringify(o));
function slotOptions(s,selected) {
  const ex=(s.training&&s.training.experts)||(trainingSaved&&trainingSaved.training.experts)||[];
  return ex.map((e,i)=>`<option value="${i}" ${selected===i?'selected':''}>${i} · ${esc(e.name)} · width ${esc(e.width)}</option>`).join('')
}
function trainingSpec(t){
  return structuralSpec({schema_version:1,backend:['qwen3','flexolmo'].includes(t.model?.arch_type)?'transformers':'tns-native',topology:t.model?.arch_type==='flexolmo'?'layer-moe':t.experts?.length===0?'dense':'trunk-expert',model:clone(t.model||{}),tokenizer:clone(t.tokenizer||{}),experts:clone(t.experts||[])})
}
function recipeFromTraining(t){
  const hyperparameters=clone(t.hyperparameters||{});
  // Dataset ownership: an architecture or training preset cannot replace split.
  delete hyperparameters.train_val_split;delete hyperparameters.seed;
  return {hyperparameters,model:{grad_checkpointing:!!t.model?.grad_checkpointing}}
}
function trainingFingerprint(t){return JSON.stringify([trainingSpec(t),recipeFromTraining(t),t.preset])}
function renderTrainingSavedSummary(){
  const t=trainingSaved?.training;
  $('training-saved-hash').textContent=trainingSaved?.arch_hash?.slice(0,12)||'–';
  const binding=t?.tokenizer?.path?' · Tokenizer file selected':' · Automatic tokenizer';
  const activeDataset=datasetLibrary.files.find(x=>x.ref===datasetLibrary.active_ref);
  $('training-data-summary').textContent=t?('Data: '+((activeDataset?datasetLabel(activeDataset):null)||t.corpus?.source||'Local')+binding+(lastState?((lastState.training_data_ready??lastState.corpus_ready)?' · Ready':lastState.preprocessing_required?' · Preparation required':' · Not ready'):'')):'Loading data binding…';
  $('training-dirty').hidden=!trainingDirty;
}
function trainingFromState(s){
  if(!s.training)return;
  const previous=trainingSaved?.training;
  const modified=!previous||trainingFingerprint(previous)!==trainingFingerprint(s.training);
  trainingSaved={training:clone(s.training),arch_hash:s.arch_hash};
  renderTrainingSavedSummary();
  if(dataPanelState.loaded&&!dataPanelState.dirty&&!$('page-training').hidden&&
     JSON.stringify([s.training.corpus,s.training.tokenizer.path,s.training.tokenizer.type,s.training.hyperparameters.seed,s.training.hyperparameters.train_val_split])!==
     JSON.stringify([dataPanelState.saved.corpus,dataPanelState.saved.tokenizer.path,dataPanelState.saved.tokenizer.type,dataPanelState.saved.hyperparameters.seed,dataPanelState.saved.hyperparameters.train_val_split]))
    loadDataPanel().catch(e=>$('data-save-status').textContent=e.message);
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
  const fields=(schema.fields||[]).filter(f=>(f.section==='hyperparameters'&&!['training.hyperparameters.train_val_split','training.hyperparameters.seed'].includes(f.key))||f.key==='training.model.grad_checkpointing');
  const dense=archStudio.draft?.topology==='dense'&&['tns-native','transformers'].includes(archStudio.draft?.backend);
  const flex=archStudio.draft?.model?.arch_type==='flexolmo';
  if(flex)trainingRecipe.model.grad_checkpointing=false;
  const stages=dense?['trunk']:flex?['trunk','expert']:['trunk','expert','router','baseline'];
  const stageKeys=new Set();
  $('training-stage-fields').innerHTML=stages.map(stage=>{
    const row=['steps','lr','batch_size'].map(key=>{
      const f=fieldByKey('training.hyperparameters.'+key+'.'+stage);
      if(!f)return '';
      stageKeys.add(f.key);return trainingInputFor(f,archGet(trainingRecipe,recipePath(f.key)),{steps:'Steps',lr:'Learning rate',batch_size:'Batch size'}[key])
    }).join('');
    return `<fieldset class="training-stage"><legend>${dense?'Dense pretraining':stage[0].toUpperCase()+stage.slice(1)}</legend><div class="arch-field-grid">${row}</div></fieldset>`
  }).join('');
  $('training-hyper').innerHTML=fields.filter(f=>(!flex||f.key!=='training.model.grad_checkpointing')&&!stageKeys.has(f.key)&&!/^training\.hyperparameters\.(steps|lr|batch_size)\./.test(f.key)).map(f=>trainingInputFor(f,archGet(trainingRecipe,recipePath(f.key)))).join('');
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



let bidxData=null,bidxLoading=false;
function brokerIndexVisible(){const pg=$('page-network'),card=$('bidx-card');return !!pg&&!pg.hidden&&(!card||(!card.hidden&&card.open))&&!document.hidden}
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
      btns.push('<button type="button" class="subtle" data-bidx-fix="edit-coordinator">Manage Coordinator role</button>');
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
$('bidx-card').addEventListener('toggle',()=>{if(brokerIndexVisible())loadBrokerIndex().catch(()=>{})});
$('bidx-refresh').onclick=()=>loadBrokerIndex();
$('bidx-search').oninput=()=>renderBrokerIndex();
$('bidx-table').addEventListener('click',async e=>{
  const fixBtn=e.target.closest('[data-bidx-fix]');
  if(!fixBtn)return;
  const act=fixBtn.dataset.bidxFix;
  try{
    if(act==='retry'){await loadBrokerIndex();return;}
    if(act==='focus-broker-connect'){focusBrokerConnect();return;}
    if(act==='edit-coordinator'){
      $('role-coordinator').focus();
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
      } else {
        focusBrokerConnect();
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
    const s=await api('/api/state?include_curves=0');
    lastState=s;
    render(s);
    window.NodeTorch?.refresh().catch(()=>{});
    if(!configLoaded||!$('page-network').hidden)await loadConfig(false);
    await loadRoles(false);
    await loadRadar(false).catch(()=>{});
    if(!$('page-network').hidden)await loadFederation(false);
    if(brokerIndexVisible())await loadBrokerIndex();
  }
  catch(e) {
    $('status').textContent=e.message;
    $('connection-status').textContent='Connection failed';
    $('connection-dot').parentElement.title='Connection failed';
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

$('ap-reset').onclick=()=>{$('agent-provider-form').reset();$('ap-client-id').value='';$('ap-enabled').checked=true;$('ap-msg').textContent='';$('ap-models-msg').textContent='';$('provider-editor-title').textContent='Add / edit provider';syncProviderFormForType()};
$('provider-new').onclick=()=>{$('ap-reset').click();$('ap-name').focus()};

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
      $('provider-editor-title').textContent='Edit provider · '+prov.name;
      syncProviderFormForType();
      $('agent-provider-form').scrollIntoView({block:'nearest'});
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

  const openDetails=new Set(),openTrajectories=new Set();
  if(!sessionSwitched){
    stream.querySelectorAll('details.tool-trajectory[open]').forEach(d=>{if(d.dataset.trajectoryKey)openTrajectories.add(d.dataset.trajectoryKey)});
    stream.querySelectorAll('details.tool-card[open]').forEach(d=>{if(d.dataset.tcKey)openDetails.add(d.dataset.tcKey)});
  }
  const nearBottom=sessionSwitched||(stream.scrollHeight-stream.scrollTop-stream.clientHeight)<80;
  agentToolFullOutputs.clear();

  const msgs=sess&&sess.messages?sess.messages:[];
  if(!msgs.length){
    const noProv=!hasEnabledProv;
    stream.innerHTML='<div class="card" style="margin:0"><h3 style="margin-bottom:6px">TensorNets Training Agent</h3>'
      +'<p class="small muted">Inspect workers, logs, presets, federation, and orchestrate runs with live tool traces. Write actions ask for approval in <b>Ask</b> mode.</p>'
      +(noProv?'<p class="small" style="color:var(--warn)">No LLM provider configured yet. <button type="button" data-page="settings" data-settings-jump="providers" style="padding:4px 9px;font-size:12px">Configure Agent</button></p>':'')
      +'<div class="agent-chips">'
      +'<button type="button" class="agent-chip" data-quick-prompt="Check node and training status">Check node &amp; training status</button>'
      +'<button type="button" class="agent-chip" data-quick-prompt="Recommend a training preset for my current hardware">Recommend preset for my hardware</button>'
      +'<button type="button" class="agent-chip" data-quick-prompt="Inspect recent coordinator logs for any warnings or errors">Inspect recent logs</button>'
      +'</div></div>';
  }else{
    stream.innerHTML=msgs.map((m,mIdx)=>{
      const calls=m.tool_calls||[];
      const trajectoryKey=String(mIdx);
      const trajectoryOpen=openTrajectories.has(trajectoryKey)?' open':'';
      const tcHtml=calls.length?'<details class="tool-trajectory" data-trajectory-key="'+trajectoryKey+'"'+trajectoryOpen+'><summary>'+calls.length+' Tool calls</summary><div class="tool-list">'+calls.map((tc,tcIdx)=>{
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
      }).join('')+'</div></details>':'';
      const body=m.content?(m.role==='assistant'?'<div class="md-body">'+renderMarkdown(m.content)+'</div>':esc(m.content)):'';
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
  const fw=d.firewall||{},cnt=d.counts||{};
  const pCount=cnt.pending||0;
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

  const workerPeerIds=new Set(lastState?.roles?.coordinator?[...$('nodes').querySelectorAll('[data-radar-act="revoke"]')].map(btn=>btn.dataset.peerId):[]);
  const appr=(d.approved||[]).filter(p=>!workerPeerIds.has(p.instance_id));
  setHtmlIfChanged($('radar-approved-list'),appr.length?appr.map(p=>{
    const caps=_fmtCaps(p.capabilities);
    return '<div class="radar-item"><div class="radar-meta"><div><b>'+esc(p.name)+'</b> <span class="small muted">('+esc(p.instance_id)+')</span> '+_statusPill('approved')+'</div><div class="small muted">IP '+esc(p.remote_ip||'?')+' · Role: '+esc(p.requested_role)+' · Last seen '+esc(_fmtAgo(p.last_seen))+(caps?' · '+esc(caps):'')+'</div></div><div class="radar-actions"><button type="button" class="subtle" data-radar-act="revoke" data-peer-id="'+esc(p.instance_id)+'">Revoke</button><button type="button" class="subtle" data-radar-act="ban" data-peer-id="'+esc(p.instance_id)+'">Ban</button></div></div>';
  }).join(''):(workerPeerIds.size?'Registered workers are listed above.':'No approved peers yet.'));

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
$('node-connect-form').onsubmit=async e=>{
  e.preventDefault();
  await connectPeerWithRole($('node-connect-target').value,$('node-connect-role').value,$('node-connect-msg'));
};
function focusBrokerConnect(){
  $('node-connect-role').value='broker';
  $('node-connect-target').focus();
}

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
  (gpus.intel_vulkan?.vulkan_details||[]).filter(d=>d.training_candidate&&d.name).forEach(d=>{
    if(!gpuNames.some(n=>n.toLowerCase().includes(d.name.toLowerCase())))gpuNames.push(d.name+' (Vulkan '+(d.api_version||'?')+')');
  });
  const items=[
    ['OS / Arch',(audit.os&&audit.os.distro||'Unknown')+' ('+(audit.os&&audit.os.arch||'?')+')'],
    ['CPU',(cpu.model||'Unknown')+' · '+(cpu.logical_cores||'?')+' threads'],
    ['RAM',(ram.total_gib||0).toFixed(1)+' GB total ('+(ram.available_gib||0).toFixed(1)+' GB free)'],
    ['Disk Free',(disk.free_gib||0).toFixed(1)+' GB free'],
    ['GPU(s)',gpuNames.length?gpuNames.join('; '):'No physical GPU detected'],
    ['Vulkan driver',gpus.intel_vulkan?.vulkan_training_candidate?'Physical GPU detected':rec.vulkan_available?'Loader only / no eligible GPU':'Not detected'],
    ['Recommended Backend',(rec.backend||'cpu').toUpperCase()+' (~'+(rec.wheel_size_mb||250)+' MB)'],
    ...(audit.runtime_selection?[['Local compute selection',computeSelection(audit.runtime_selection)]]:[]),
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


// ---- One data workspace, shared by Graph and the classic configuration ----
let dataView='library';
function showDataView(view){
  if(!['library','sources','preparation','jobs'].includes(view))return;
  dataView=view;
  document.querySelectorAll('[data-data-view]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.dataView===view)));
  document.querySelectorAll('[data-data-panel]').forEach(p=>p.hidden=p.dataset.dataPanel!==view);
  if(view==='preparation'){if($('prep-pipeline').value==='library'&&$('prep-objective').value!=='pretraining'){prepBaseLoaded=false;loadPrepBases().catch(()=>{})}loadPreparation().catch(()=>{});loadPrepVariants().catch(()=>{})}
  if(view==='sources'||view==='jobs')loadCorpusBuilds().catch(()=>{});
}
document.querySelectorAll('[data-data-view]').forEach(b=>b.onclick=()=>showDataView(b.dataset.dataView));

// ---- Corpus Builder ----
let cbBusy=false,sourceRows=[],sourceSelected=null,sourceLoaded=false,sourceLoading=false;
function sourceFields(){
  return {id:$('source-id').value.trim(),name:$('source-name').value.trim()||$('source-id').value.trim(),
    description:$('source-description').value.trim(),manifest_url:$('cb-manifest').value.trim(),
    download_hosts:$('cb-hosts').value.split(',').map(h=>h.trim().toLowerCase()).filter(Boolean).sort(),
    contains:$('cb-contains').value.trim(),direct_file:$('source-direct').checked};
}
function sourceDraftMatches(){
  if(!sourceSelected)return false;
  const draft=sourceFields();
  return Object.keys(draft).every(k=>JSON.stringify(draft[k])===JSON.stringify(sourceSelected[k]));
}
function renderSources(){
  setHtmlIfChanged(document.querySelector('.data-source-list'),
    sourceRows.map(r=>`<button type="button" data-source="${esc(r.id)}" data-filter="${esc(r.contains)}" aria-pressed="${sourceSelected?.id===r.id}"><strong>${esc(r.name)}</strong><span>${esc(r.description||r.manifest_url)}</span></button>`).join('')+
    `<button type="button" data-source="custom" aria-pressed="${!sourceSelected}"><strong>Custom / new source</strong><span>Public HTTPS URL list or single data file</span></button>`);
  $('source-check').disabled=!sourceSelected||!sourceDraftMatches();
  $('source-delete').disabled=!sourceSelected;
}
function selectSource(row,open=true){
  sourceSelected=row||null;
  $('source-id').value=row?.id||'';$('source-id').readOnly=!!row;
  $('source-name').value=row?.name||'';$('source-description').value=row?.description||'';
  $('cb-manifest').value=row?.manifest_url||'';$('cb-hosts').value=(row?.download_hosts||[]).join(', ');
  $('cb-contains').value=row?.contains||'';$('source-direct').checked=!!row?.direct_file;
  renderSources();
  if(open)showDataView('sources');
}
async function loadSources(){
  if(sourceLoading)return;
  sourceLoading=true;
  try{
    const r=await api('/api/data/sources');
    sourceRows=r.sources||[];
    if(!sourceLoaded){sourceLoaded=true;selectSource(sourceRows[0],false)}
    else if(sourceSelected&&!sourceRows.some(x=>x.id===sourceSelected.id&&x.revision===sourceSelected.revision)){
      $('source-message').textContent='Source changed in another client. Reselect it before saving or acquiring.';
    }
    renderSources();
  }finally{sourceLoading=false}
}
$('source-new').onclick=()=>selectSource(null);
$('source-refresh').onclick=()=>loadSources().catch(e=>$('source-message').textContent=e.message);
document.querySelector('.data-source-list').onclick=e=>{
  const button=e.target.closest('[data-source]');if(!button)return;
  selectSource(button.dataset.source==='custom'?null:sourceRows.find(x=>x.id===button.dataset.source));
  $('source-message').textContent='';
};
for(const id of ['source-id','source-name','source-description','cb-manifest','cb-hosts','cb-contains','source-direct']){
  $(id).addEventListener('input',renderSources);
}
$('source-save').onclick=async()=>{
  const btn=$('source-save');btn.disabled=true;
  try{
    const source=sourceFields();
    if(source.id==='custom')throw Error('Choose a different source ID.');
    const saved=await api('/api/data/sources',{action:'set',source,revision:sourceSelected?.revision||null});
    await loadSources();selectSource(saved);$('source-message').textContent='Source saved.';
  }catch(e){$('source-message').textContent=e.message}finally{btn.disabled=false}
};
$('source-delete').onclick=async()=>{
  if(!sourceSelected||!confirm('Remove this source endpoint? Existing data and jobs remain.'))return;
  try{
    await api('/api/data/sources',{action:'delete',id:sourceSelected.id,revision:sourceSelected.revision});
    selectSource(null);await loadSources();$('source-message').textContent='Source removed; datasets kept.';
  }catch(e){$('source-message').textContent=e.message}
};
$('source-check').onclick=async()=>{
  if(!sourceSelected||!sourceDraftMatches())return;
  $('source-check').disabled=true;$('source-message').textContent='Checking public endpoint…';
  try{
    const r=await api('/api/data/sources',{action:'check',id:sourceSelected.id});
    $('source-message').textContent=`Checked: ${r.files} file(s), first HTTP ${r.first_http_status}. ${r.notice}`;
  }catch(e){$('source-message').textContent=e.message}finally{renderSources()}
};
const cbGB=n=>(Number(n||0)/1e9).toFixed(3)+' GB';
// The same placement controls are used for independent acquisition/preparation.
function dataWorkerPlacement(prefix){
  if(!$(prefix+'-pool-enabled').checked)return {worker:$(prefix+'-worker').value||null};
  const workers=[...$(prefix+'-pool').querySelectorAll('input:checked')].map(e=>e.value);
  if(!workers.length)throw Error('Select at least one worker for the explicit pool.');
  return {worker:null,workers};
}
function renderDataWorkers(prefix,nodes){
  const single=$(prefix+'-worker'),selected=single.value,pool=$(prefix+'-pool');
  const checked=[...pool.querySelectorAll('input:checked')].map(e=>e.value);
  const names=[...new Set([...Object.keys(nodes).filter(n=>nodes[n].enabled),...checked,...(selected?[selected]:[])])].sort();
  const rows=names.map(n=>[n,n+(nodes[n]?.enabled?(nodes[n].online?'':' (offline)'):' (not enabled)')]);
  const options=[['','Automatic · enabled workers'],...rows];
  if(JSON.stringify([...single.options].map(o=>[o.value,o.text]))!==JSON.stringify(options)){
    single.replaceChildren(...options.map(([value,label])=>new Option(label,value)));
    single.value=selected;
  }
  const signature=JSON.stringify(rows);
  if(pool.dataset.signature!==signature){
    pool.replaceChildren();pool.dataset.signature=signature;
    for(const [name,label] of rows){
      const line=document.createElement('label'),input=document.createElement('input');
      input.type='checkbox';input.value=name;input.checked=checked.includes(name);
      line.append(input,document.createTextNode(label));pool.append(line);
    }
    if(!rows.length)pool.textContent='No enabled workers registered.';
  }
}
function toggleDataPool(prefix){
  const enabled=$(prefix+'-pool-enabled').checked;
  $(prefix+'-pool').hidden=!enabled;$(prefix+'-worker').disabled=enabled;
}
for(const prefix of ['cb','prep'])$(prefix+'-pool-enabled').onchange=()=>toggleDataPool(prefix);

function cbSpec(){
  const draft=sourceFields();
  if(!draft.manifest_url)throw Error('Enter a public HTTPS file-list or data-file URL.');
  const unlimited=$('cb-unlimited').checked;
  const target=unlimited?null:Math.round(Number($('cb-target').value)*1e9);
  const max=unlimited?null:($('cb-download').value?Math.round(Number($('cb-download').value)*1e9):Math.max(512*1024**2,target*8));
  if(!unlimited&&(!Number.isSafeInteger(target)||target<1024||!Number.isSafeInteger(max)||max<1048576))throw Error('Invalid original-file target or download budget');
  const spec={target_bytes:target,max_download_bytes:max,...dataWorkerPlacement('cb')};
  if(sourceDraftMatches()){
    if(!sourceRows.some(r=>r.id===sourceSelected.id&&r.revision===sourceSelected.revision))throw Error('Source changed; reselect before acquiring.');
    return {source_id:sourceSelected.id,source_revision:sourceSelected.revision,spec};
  }
  return {spec:{...spec,manifest_url:draft.manifest_url,contains:draft.contains,download_hosts:draft.download_hosts,direct_file:draft.direct_file}};
}
$('cb-unlimited').onchange=()=>{$('cb-target').disabled=$('cb-unlimited').checked;$('cb-download').disabled=$('cb-unlimited').checked};
function renderCorpusBuilds(rows){
  const job=$('cb-jobs'),previous=job.value;
  for(const prefix of ['cb','prep'])renderDataWorkers(prefix,lastState?.nodes||{});
  const opts=rows.length?rows.map(r=>new Option(r.id+' · '+r.status,r.id)):[new Option('No builds','')];
  if(JSON.stringify([...job.options].map(o=>[o.value,o.text]))!==JSON.stringify(opts.map(o=>[o.value,o.text]))){
    job.replaceChildren(...opts);if(rows.some(r=>r.id===previous))job.value=previous;
  }
  const s=rows.find(r=>r.id===job.value)||null, running=rows.some(r=>r.status==='running');
  $('cb-start').disabled=running;
  $('cb-cancel').disabled=!s||s.status!=='running';
  $('cb-resume').disabled=!s||running||s.text_mode!=='original-v1'||!['interrupted','cancelled','failed','underfilled'].includes(s.status)||(s.status==='underfilled'&&s.execution==='distributed');
  $('data-job-count').textContent=rows.filter(r=>r.status==='running').length?String(rows.filter(r=>r.status==='running').length):'';
  const progress=$('cb-job-progress');
  $('cb-job-status').textContent=s?[s.status,s.message,cbGB(s.stored_bytes??s.clean_bytes)+' stored',cbGB(s.raw_bytes)+' received',s.files_total!=null?'Files '+(s.files_done||0)+' / '+s.files_total:null,s.workers?.length?'Pool: '+s.workers.join(', '):'Automatic worker placement'].filter(Boolean).join(' · '):'No acquisition selected.';
  progress.hidden=!s||!s.target_bytes;progress.max=Math.max(1,s?.target_bytes||1);progress.value=Math.min(progress.max,s?.stored_bytes??s?.clean_bytes??0);
  const tasks=$('cb-job-tasks');
  setHtmlIfChanged(tasks,(s?.tasks||[]).map(t=>'<div class="small muted">'+esc(t.id)+' · '+esc(t.worker||'Awaiting worker')+' · '+esc(t.status)+(t.files_total!=null?' · files '+Number(t.files_done||0)+' / '+Number(t.files_total):'')+'</div>').join(''));

  const signature=JSON.stringify(rows.filter(r=>['complete','underfilled'].includes(r.status)).map(r=>[r.id,r.status]));
  if(signature!==cbLibrarySignature){cbLibrarySignature=signature;loadDatasetLibrary().catch(()=>{})}
}
let cbLibrarySignature='';
async function loadCorpusBuilds(){
  if(cbBusy||!$('cb-jobs'))return;
  cbBusy=true;
  try{await loadSources();const r=await api('/api/data/builder');renderCorpusBuilds(r.builds||[])}
  catch(e){$('cb-details').textContent=e.message}
  finally{cbBusy=false}
}
async function corpusAction(action,extra={}){
  $('cb-details').textContent='Submitting '+action+'…';
  try{
    const response=await api('/api/data/builder',{action,...extra});
    await loadCorpusBuilds();
    if(response.id&&action==='start'){$('cb-jobs').value=response.id;showDataView('jobs')}
    $('cb-details').textContent=action==='cancel'?'Acquisition cancelled; cached data retained.':'Acquisition scheduled. Progress is in Acquisition jobs.';
  }catch(e){$('cb-details').textContent=e.message}
}
$('cb-start').onclick=()=>{try{corpusAction('start',cbSpec())}catch(e){$('cb-details').textContent=e.message}};
$('cb-refresh').onclick=loadCorpusBuilds;
$('cb-jobs').onchange=loadCorpusBuilds;
$('cb-resume').onclick=()=>corpusAction('resume',{id:$('cb-jobs').value});
$('cb-cancel').onclick=()=>corpusAction('cancel',{id:$('cb-jobs').value});
setInterval(()=>{if(!document.hidden&&!$('page-data')?.hidden)loadCorpusBuilds()},3000);

// ---- Dataset library (acquisition/storage only) ----
let datasetLibrary={files:[],active_ref:null},librarySelected=null,libraryPending=null,libraryDeleting=false;
const datasetKind=x=>x.kind==='prepared'&&x.text_mode==='original-v1'?'Acquired · distributed files':({upload:'Device upload',sample:'Bundled sample',file:'Local text',shards:'Token shards',prepared:'Prepared · distributed tiles',current:'Configured local file'}[x.kind]||x.kind);
function datasetLabel(x){return x.display_name||x.filename||x.ref}
function datasetMeta(x){
  const size=x.bytes==null?'':(x.bytes/1e6).toFixed(2)+' MB';
  return [datasetKind(x),size,x.tokens!=null?Number(x.tokens).toLocaleString()+' tokens':'',x.tiles!=null?x.tiles+(x.text_mode==='original-v1'?' files':' tiles'):'',x.kind==='prepared'&&!x.complete?'Underfilled':'',x.delete_blockers?.length?'In use · '+x.delete_blockers.length+' blocker(s)':'',x.delete_warnings?.length?'Historical references':'',x.kind==='prepared'?(x.text_mode==='original-v1'?'Publisher bytes unchanged':x.text_mode==='verbatim-v1'?'Legacy repacked text':'Legacy normalization'):''].filter(Boolean).join(' · ')
}
const graphDatasets=()=>datasetLibrary.files.filter(x=>x.graph_selectable!==false&&x.ref!=='current');
function renderDatasetLibrary(){
  $('data-library-count').textContent=String(graphDatasets().length);
  const q=$('data-library-filter').value.trim().toLowerCase();
  const files=graphDatasets().filter(x=>(datasetLabel(x)+' '+x.filename+' '+x.ref+' '+datasetKind(x)).toLowerCase().includes(q));
  setHtmlIfChanged($('data-library-list'),files.length?files.map(x=>`<button type="button" data-library-ref="${esc(x.ref)}" aria-pressed="${x.ref===librarySelected}"><strong>${esc(datasetLabel(x))}</strong><span>${esc(datasetMeta(x))}</span></button>`).join(''):'<p class="small muted">No matching datasets. Upload a text file or acquire a dataset.</p>');
}
function renderDatasetDelete(){
  const item=datasetLibrary.files.find(x=>x.ref===librarySelected);
  const btn=$('data-library-delete'),note=$('data-library-delete-note');
  const supported=item&&['upload','file','shards','prepared'].includes(item.kind);
  const blockers=item?.delete_blockers||[],warnings=item?.delete_warnings||[];
  btn.hidden=!supported;btn.disabled=libraryDeleting||librarySelected===datasetLibrary.active_ref||blockers.length>0;
  btn.textContent=warnings.length?'Force delete':item?.kind==='prepared'?'Remove prepared dataset':'Delete dataset';
  note.textContent=!item?'':!supported?'This source is read-only.':blockers.length?('Deletion blocked: '+blockers.join(' ')):librarySelected===datasetLibrary.active_ref?
    'Selected for training. Select another dataset before deleting.':warnings.length?'Historical references: '+warnings.join(' ')+' Force delete keeps model weights, but resuming or evaluating may require restoring data.':item.kind==='prepared'?
    'Removes the acquisition manifest and plan. Shared worker caches are retained.':'Deletes the stored dataset files. Active runs remain protected.';
}
$('data-library-delete').onclick=async()=>{
  const item=datasetLibrary.files.find(x=>x.ref===librarySelected);
  if(!item||libraryDeleting||$('data-library-delete').disabled||$('data-library-delete').hidden)return;
  const wording=item.kind==='prepared'?'Remove this prepared dataset and its acquisition plan? Shared cache files are retained.':'Permanently delete the stored dataset '+datasetLabel(item)+'?';
  const force=!!item.delete_warnings?.length;
  if(!confirm(wording+(force?'\n\nHistorical dependencies: '+item.delete_warnings.join(' ')+'\nContinue anyway? Model weights remain; resume/evaluation may require data restoration.':'')))return;
  libraryDeleting=true;renderDatasetDelete();
  try{
    const result=await api('/api/data/library?ref='+encodeURIComponent(item.ref)+(force?'&force=true':''),undefined,'DELETE');
    if(librarySelected===item.ref){librarySelected=null;$('data-library-detail').hidden=true;$('data-library-empty').hidden=false}
    if(libraryPending)await libraryPending.catch(()=>{});
    await loadDatasetLibrary();
    if(dataPanelState.loaded&&$('data-dataset').value===item.ref){
      renderDatasetChoices(dataPanelState.activeRef||'current');
      if(dataPanelState.dirty)$('data-save-status').textContent='The removed dataset was in the draft; review the restored selection.';
    }
    await loadCorpusBuilds();
    $('data-library-message').textContent=result.cleanup_warning||(result.cache_retained?'Prepared dataset removed. Shared cached files retained.':'Dataset deleted.');
  }catch(e){$('data-library-message').textContent=e.message;await loadDatasetLibrary().catch(()=>{})}
  finally{libraryDeleting=false;renderDatasetDelete()}
};
function loadDatasetLibrary(){
  if(libraryPending)return libraryPending;
  libraryPending=api('/api/data/library').then(result=>{
    datasetLibrary=result;renderDatasetLibrary();renderPreparationDatasets();
    if(librarySelected&&!datasetLibrary.files.some(x=>x.ref===librarySelected)){librarySelected=null;$('data-library-detail').hidden=true;$('data-library-empty').hidden=false}
    renderDatasetDelete();
    if(dataPanelState.loaded)renderDatasetChoices($('data-dataset').value||dataPanelState.activeRef);
    renderTrainingSavedSummary();
    return result;
  }).finally(()=>{libraryPending=null});
  return libraryPending
}
$('data-library-refresh').onclick=()=>loadDatasetLibrary().catch(e=>$('data-library-message').textContent=e.message);
$('data-library-filter').oninput=renderDatasetLibrary;
$('data-library-list').onclick=async e=>{
  const b=e.target.closest('[data-library-ref]');if(!b)return;
  librarySelected=b.dataset.libraryRef;
  const x=datasetLibrary.files.find(x=>x.ref===librarySelected);if(!x)return;
  renderDatasetLibrary();$('data-library-detail').hidden=false;$('data-library-empty').hidden=true;
  $('data-library-title').textContent=datasetLabel(x);
  $('data-library-reference').value=x.ref;$('data-library-graph-badge').textContent=x.kind==='prepared'&&!x.complete?'Partial acquisition':'DatasetRef';
  $('data-library-graph').disabled=false;$('data-library-graph').title='Add an exact Original Dataset Library source to the current graph';
  $('data-library-prepare').disabled=x.kind==='shards';$('data-library-prepare').title=x.kind==='shards'?'This dataset already contains token shards':'';
  $('data-library-preview-empty').hidden=false;
  $('data-library-meta').textContent=[datasetMeta(x),x.ref,x.description,x.source].filter(Boolean).join(' · ');
  $('data-library-preview').hidden=true;$('data-library-message').textContent='';renderDatasetDelete();
  try{
    const r=await api('/api/data/library?ref='+encodeURIComponent(x.ref));
    if(librarySelected!==x.ref)return;
    $('data-library-preview').hidden=r.text==null;$('data-library-preview-empty').hidden=r.text!=null;
    $('data-library-preview').textContent=r.text==null?'':r.text+(r.truncated?'\n…':'');
  }catch(e){if(librarySelected===x.ref)$('data-library-message').textContent=e.message}
};

$('data-library-prepare').onclick=()=>{
  if(!librarySelected)return;
  $('prep-pipeline').value='library';$('prep-ref').value=librarySelected;prepModeChanged();showDataView('preparation');
};
$('data-library-graph').onclick=async()=>{
  try{await window.NodeTorch.addDataset({ref:librarySelected})}catch(e){$('data-library-message').textContent=e.message}
};

// ---- Training Configuration: dataset selection and preprocessing ----
let dataPanelState={loaded:false,saved:null,dirty:false,activeRef:'current'},dataPanelLoading=null;
function renderDatasetChoices(selected){
  const sel=$('data-dataset');
  const options=[new Option('Current / custom local source','current'),...datasetLibrary.files.filter(x=>x.ref!=='current').map(x=>new Option(datasetLabel(x)+' · '+datasetKind(x)+(x.kind==='prepared'&&!x.complete?' (underfilled)':''),x.ref))];
  if(selected&&!options.some(o=>o.value===selected))options.push(new Option(selected+' (saved selection)',selected));
  if(JSON.stringify([...sel.options].map(o=>[o.value,o.text]))!==JSON.stringify(options.map(o=>[o.value,o.text])))sel.replaceChildren(...options);
  sel.value=selected||'current';updateDatasetMode();
}
function updateDatasetMode(){
  const ref=$('data-dataset').value,prepared=ref.startsWith('prepared:');
  $('data-remote-budget').hidden=false;$('data-local-advanced').hidden=prepared;
  ['data-custom-source','data-custom-path','data-custom-shards'].forEach(id=>$(id).hidden=ref!=='current');
  const item=datasetLibrary.files.find(x=>x.ref===ref);
  $('cb-partial-label').hidden=!prepared||!item||item.complete||ref===dataPanelState.activeRef;
  updateBudget()
}
function updateBudget(){
  const n=Math.round(Number($('corpus-budget-m').value)*1e6);
  $('data-budget-estimate').textContent=Number.isSafeInteger(n)&&n>=1024?n.toLocaleString('en-US')+' tokens · '+(n*4/1e9).toFixed(3)+' GB uint32 storage':'Invalid token budget';
}
async function loadDataPanel(force=false){
  if(dataPanelState.dirty&&!force)return;
  if(dataPanelLoading&&!force)return dataPanelLoading;
  if(dataPanelLoading)await dataPanelLoading.catch(()=>{});
  if(dataPanelState.dirty&&!force)return;
  dataPanelLoading=(async()=>{
    const [{training:t}]=await Promise.all([api('/api/training'),loadDatasetLibrary()]);
    if(dataPanelState.dirty&&!force)return;
    const ref=t.corpus.source==='prepared'?'prepared:'+t.corpus.build_id:datasetLibrary.active_ref||'current';
    dataPanelState={loaded:true,saved:clone(t),dirty:false,activeRef:ref};
    $('data-val-ratio').value=Number((1-t.hyperparameters.train_val_split).toFixed(8));
    $('data-seed').value=t.hyperparameters.seed;$('corpus-budget-m').value=t.corpus.token_budget/1e6;$('data-budget-mode').value=t.corpus.token_budget_mode||'up_to';
    $('data-tokenizer-path').value=t.tokenizer.path||'';$('data-tokenizer-path').disabled=t.tokenizer.type!=='bpe';
    $('data-corpus-source').value=t.corpus.source==='prepared'?'path':t.corpus.source;
    for(const [el,key] of [['data-corpus-path','path'],['data-shards-dir','shards_dir'],['data-min-bytes','min_bytes'],['data-max-bytes','max_bytes']])$(el).value=t.corpus[key];
    $('cb-partial').checked=false;renderDatasetChoices(ref);
  })();
  try{await dataPanelLoading}finally{dataPanelLoading=null}
}
function markDataDirty(){if(dataPanelState.loaded)dataPanelState.dirty=true}
function readDataConfig(){
  const ratio=Number($('data-val-ratio').value),seed=Number($('data-seed').value),ref=$('data-dataset').value;
  if(!Number.isFinite(ratio)||ratio<0.01||ratio>0.95||!Number.isSafeInteger(seed)||seed<0)throw Error('Invalid validation settings');
  const c={token_budget:Math.round(Number($('corpus-budget-m').value)*1e6),token_budget_mode:$('data-budget-mode').value};
  if(!ref.startsWith('prepared:'))Object.assign(c,{min_bytes:Number($('data-min-bytes').value),max_bytes:Number($('data-max-bytes').value)});
  if(ref==='current')Object.assign(c,{source:$('data-corpus-source').value,path:$('data-corpus-path').value.trim(),shards_dir:$('data-shards-dir').value.trim()});
  if(!Number.isSafeInteger(c.token_budget)||c.token_budget<1024)throw Error('Invalid token budget');
  return {corpus:c,hyperparameters:{train_val_split:Number((1-ratio).toFixed(8)),seed},tokenizer:{path:$('data-tokenizer-path').value.trim()}};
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
$('data-dataset').onchange=()=>{updateDatasetMode();markDataDirty()};
$('data-discard').onclick=()=>loadDataPanel(true).then(()=>$('data-save-status').textContent='Data draft discarded.').catch(e=>$('data-save-status').textContent=e.message);
$('training-data-binding').addEventListener('input',e=>{if(e.target.matches('input,select'))markDataDirty()});
$('corpus-budget-m').addEventListener('input',updateBudget);
$('data-save-btn').onclick=async()=>{
  const st=$('data-save-status');st.textContent='Saving data configuration…';
  try{
    if(!dataPanelState.loaded)throw Error('Data configuration is not loaded.');
    const ref=$('data-dataset').value,next=readDataConfig(),patch=dataPatch(next,dataPanelState.saved);
    if(ref.startsWith('prepared:')&&ref!==dataPanelState.activeRef){
      await api('/api/data/builder',{action:'activate',id:ref.slice(9),token_budget:next.corpus.token_budget,token_budget_mode:next.corpus.token_budget_mode,val_ratio:1-next.hyperparameters.train_val_split,seed:next.hyperparameters.seed,tokenizer_path:next.tokenizer.path,allow_partial:$('cb-partial').checked});
    }else if(ref!=='current'&&!ref.startsWith('prepared:')&&ref!==dataPanelState.activeRef){
      await api('/api/data/library',{ref,training:next});
    }else if(Object.keys(patch).length)await api('/api/training',{training:patch});
    await loadDataPanel(true);await loadTraining(false);tick();
    st.textContent='Saved data configuration.';
  }catch(err){st.textContent='Save failed: '+err.message}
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
  if (!isResize && key === 'net-index') {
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
  if(!main)return;
  const width=Math.max(0,Math.floor(main.getBoundingClientRect().width));
  const top=Math.max(0,Math.min(window.innerHeight,Math.round(main.getBoundingClientRect().top)));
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
    observer.observe(document.querySelector('.layout > main'));
    observer.observe(document.querySelector('.sidebar'));
  }
  sync();
}
initWorkspaceDrawers();

// Compact navigation preference is local to the panel, not training settings.
const sidebarMedia=window.matchMedia('(max-width:720px)');
let sidebarPreference=null;
try{sidebarPreference=localStorage.getItem('tn.sidebar.compact')}catch{}
function applySidebarPreference(){
  const compact=sidebarPreference===null?sidebarMedia.matches:sidebarPreference==='1';
  document.querySelector('.layout').classList.toggle('sidebar-compact',compact);
  const control=$('sidebar-toggle'),label=compact?'Expand navigation':'Collapse navigation';
  control.setAttribute('aria-expanded',String(!compact));control.setAttribute('aria-label',label);control.title=label;
  control.firstElementChild.textContent=compact?'»':'«';
  syncWorkspaceDrawers();window.NodeTorch?.resize?.()
}
$('sidebar-toggle').onclick=()=>{
  sidebarPreference=document.querySelector('.layout').classList.contains('sidebar-compact')?'0':'1';
  try{localStorage.setItem('tn.sidebar.compact',sidebarPreference)}catch{}
  applySidebarPreference()
};
sidebarMedia.addEventListener('change',applySidebarPreference);
applySidebarPreference();

// ---- Training Configuration: server-owned resolver, one structural draft ----
// Editing fields does not validate or estimate a model locally. Every analysis,
// registry operation goes through /api/arch; unified Apply uses /api/training.
const archStudio={draft:null,selected:null,revision:null,registry:null,analysis:null,analyzed:null,busy:false,dirty:false};
const archDiagramPreview={timer:null,epoch:0};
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
function archWriteDraft(value,render=true){archStudio.draft=structuralSpec(value);$('arch-json').value=JSON.stringify(archStudio.draft,null,2);if(render)archRenderFields()}
function archDraftFingerprint(value){return JSON.stringify(value)}
function archSetDraftDirty(){
  archStudio.dirty=true;archStudio.analysis=null;archStudio.analyzed=null;markTrainingDirty();archRenderAnalysis({keepDiagram:true});archScheduleLiveDiagram();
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
  $('arch-add-expert').disabled=archStudio.busy||!draft||(archStudio.draft?.backend!=='tns-native'&&archStudio.draft?.model?.arch_type!=='flexolmo')||archStudio.draft?.topology==='dense'||(archStudio.draft.experts?.length||0)>=64;
  $('training-preset').disabled=archStudio.busy;
  $('training-recipe').querySelectorAll('input,select').forEach(el=>el.disabled=archStudio.busy||!trainingRecipe);
  $('arch-save-info').textContent=saved?'Saved profile '+saved.id+(saved.revision!=null?' · revision '+saved.revision:'')+'. Save new revision to preserve past versions.':'Choose an unused registry ID to save an architecture (including an imported JSON draft). This does not apply the configuration.';
  $('arch-registry').querySelectorAll('button').forEach(b=>b.disabled=archStudio.busy);
  $('arch-load-revision').disabled=archStudio.busy;
  $('page-training').querySelectorAll('[data-arch-path]').forEach(el=>{
    const native=archStudio.draft?.backend==='tns-native';
    const reference=archStudio.draft?.backend==='transformers';
    const custom=archStudio.draft?.model?.arch_type==='custom';
    const component=el.dataset.archPath.startsWith('model.components.');
    el.disabled=archStudio.busy||!draft||((el.dataset.archPath.startsWith('model.')||el.dataset.archPath.startsWith('tokenizer.'))&&!native&&!reference)||(reference&&['topology','model.arch_type'].includes(el.dataset.archPath))||(component&&!custom)||(el.dataset.archPath==='tokenizer.vocab_size'&&archStudio.draft?.tokenizer?.type==='byte');
  });
  $('arch-json').disabled=archStudio.busy;
  $('arch-save-id').disabled=archStudio.busy;
  $('arch-studio-experts').querySelectorAll('input,button').forEach(el=>el.disabled=archStudio.busy||(archStudio.draft?.backend!=='tns-native'&&archStudio.draft?.model?.arch_type!=='flexolmo')||(el.tagName==='BUTTON'&&['trunk-expert','layer-moe'].includes(archStudio.draft?.topology)&&archStudio.draft?.experts?.length<=1)||(archStudio.draft?.model?.arch_type==='flexolmo'&&el.type==='number'));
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
  for(const [group,entries] of [['Reference architectures',(archStudio.registry?.profiles||[]).filter(p=>p.backend==='transformers')],['Saved architectures',archStudio.registry?.saved||[]],['Native / preview',(archStudio.registry?.profiles||[]).filter(p=>p.backend!=='transformers')]]){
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
  const flex=archStudio.draft.model?.arch_type==='flexolmo';
  $('flex-top-k-field').hidden=!flex;
  $('arch-backend-hint').textContent=flex?'FlexOlmo: train one public reference, then one independent expert per shard. Router rows merge without global training. Expert FFN width follows the reference.':archStudio.draft.backend==='transformers'?'Official Qwen3 implementation, randomly initialized; standalone dense training. Dimensions and tokenizer are editable.':archStudio.draft.backend==='tns-native'?'Execution is enabled only when the server confirms strategy compatibility.':'External-backend specifications can be inspected and saved. They will be rejected for training until a compatible backend/strategy is registered.';
  $('arch-expert-details').hidden=archStudio.draft.backend==='transformers'&&!flex;
  $('arch-component-details').hidden=archStudio.draft.backend==='transformers';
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
      input.oninput=()=>{
        try{
          const draft=archReadDraft();
          if(!Array.isArray(draft.experts)||!draft.experts[index])throw Error('Read JSON into fields before editing expert rows.');
          const value=type==='number'?(input.value===''?null:Number(input.value)):input.value;
          if(value===undefined)delete draft.experts[index][key];else draft.experts[index][key]=value;
          archWriteDraft(draft,false);archSetDraftDirty();archStatus('Expert draft changed. Analyze to validate.')
        }catch(e){archStatus(e.message,true)}
      };
      lab.append(input);row.append(lab)
    }
    const remove=archNode('button','Remove');remove.type='button';remove.setAttribute('aria-label','Remove expert '+(index+1));
    remove.onclick=()=>{
      try{const draft=archReadDraft();draft.experts.splice(index,1);if(draft.model?.arch_type==='flexolmo')draft.model.flex_top_k=Math.min(draft.model.flex_top_k,draft.experts.length+1);archWriteDraft(draft);archSetDraftDirty();archStatus('Expert removed from the draft.')}catch(e){archStatus(e.message,true)}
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
      tile.append(archNode('strong',stage.label||stage.id||stage.type||'Stage'));
      tile.append(archNode('small',[stage.type,stage.artifact||stage.output,stage.placement||stage.worker||stage.assignment,stage.optional?'optional':null].filter(x=>typeof x==='string').join(' · ')||'Training stage'));
      if(typeof stage.parameters==='number')tile.append(archNode('div',archCount(stage.parameters)+' parameters','small'));
      if(Array.isArray(stage.trainable_modules)&&stage.trainable_modules.length)tile.append(archNode('div','Train: '+stage.trainable_modules.join(', '),'small muted'));
      if(Array.isArray(stage.frozen_modules)&&stage.frozen_modules.length)tile.append(archNode('div','Frozen: '+stage.frozen_modules.join(', '),'small muted'));
      graph.append(tile);shown.add(stage.id);remaining.splice(remaining.indexOf(stage),1)
    }
  }
}
function archCancelLiveDiagram(){
  archDiagramPreview.epoch++;
  clearTimeout(archDiagramPreview.timer);
  archDiagramPreview.timer=null;
}
function archScheduleLiveDiagram(){
  archCancelLiveDiagram();
  const epoch=archDiagramPreview.epoch;
  const host=$('arch-model-diagram'),note=$('arch-diagram-note');
  host.setAttribute('aria-busy','true');host.classList.add('is-updating');
  $('arch-download-svg').disabled=true;
  note.textContent='Updating live diagram from the current draft…';
  // Resolve only after a short pause. This is read-only and deliberately does
  // not set archStudio.analysis or enable Apply: explicit validation owns that.
  archDiagramPreview.timer=setTimeout(async()=>{
    archDiagramPreview.timer=null;
    let fingerprint=null;
    const current=()=>{
      if(epoch!==archDiagramPreview.epoch)return false;
      if(fingerprint===null)return true;
      try{return archDraftFingerprint(archReadDraft())===fingerprint}catch{return false}
    };
    try{
      const spec=archReadDraft();fingerprint=archDraftFingerprint(spec);
      const result=await archRequest('validate',{spec});
      if(!current())return;
      archRenderModelDiagram(result);
      if($('arch-model-diagram').querySelector('svg'))
        note.textContent='Live draft preview · generated from resolved parameters. Apply remains explicit.';
    }catch(e){
      if(!current())return;
      archRenderModelDiagram(null);
      note.textContent='No valid live diagram: '+e.message;
    }
  },260);
}
function archRenderModelDiagram(result){
  const host=$('arch-model-diagram'),button=$('arch-download-svg'),note=$('arch-diagram-note');
  host.replaceChildren();host.classList.remove('is-updating');host.setAttribute('aria-busy','false');button.disabled=true;
  const manifest=result?.manifest,m=manifest?.spec?.model;
  const q=manifest?.implementation?.config,c=manifest?.resolved_components,flex=m?.arch_type==='flexolmo';
  if(!m || (!q&&!c) || !manifest?.plan?.trainable){
    note.textContent=result?'Only validated executable graphs have structural diagrams. Preview metadata is not an implemented model.':'Live diagram updates when architecture parameters change.';
    return;
  }
  const ns='http://www.w3.org/2000/svg',svg=document.createElementNS(ns,'svg'),W=360,X=180;
  const el=(name,attrs={},label)=>{const n=document.createElementNS(ns,name);for(const [k,v] of Object.entries(attrs))n.setAttribute(k,String(v));if(label!=null)n.textContent=String(label);return n};
  svg.setAttribute('xmlns',ns);svg.setAttribute('role','img');svg.setAttribute('aria-label','Resolved model architecture');
  svg.setAttribute('font-family','system-ui,sans-serif');
  svg.append(el('title',{},'Resolved '+(flex?'FlexOlmo':q?'Qwen3':'TNS '+m.arch_type)+' model architecture'));
  const defs=el('defs');const mk=el('marker',{id:'tns-model-arrow',markerWidth:6,markerHeight:6,refX:5,refY:3,orient:'auto'});mk.append(el('path',{d:'M0 0 L6 3 L0 6 Z',fill:'#52645e'}));defs.append(mk);svg.append(defs);
  const bg=el('rect',{x:0,y:0,width:W,rx:14,fill:'#f7faf8'});svg.append(bg);
  let y=18;
  function label(x,y,t,size=12,weight=500,anchor='middle'){svg.append(el('text',{x,y,'text-anchor':anchor,fill:'#19332c','font-size':size,'font-weight':weight},t))}
  function line(x1,y1,x2,y2,arrow=true){svg.append(el('line',{x1,y1,x2,y2,stroke:'#52645e','stroke-width':1.4,...(arrow?{'marker-end':'url(#tns-model-arrow)'}:{})}))}
  function box(title,detail,fill='#e8f4ec',w=252){const top=y,h=detail?43:32;svg.append(el('rect',{x:X-w/2,y:top,width:w,height:h,rx:7,fill,stroke:'#9cafaa','stroke-width':1}));label(X,top+(detail?17:20),title,12,650);if(detail)label(X,top+33,detail,10);y+=h;return top}
  function arrow(gap=14){line(X,y,X,y+gap);y+=gap}
  function residual(start){const yy=y+11;svg.append(el('path',{d:`M ${X} ${start} H 26 V ${yy} H ${X-11}`,fill:'none',stroke:'#60736c','stroke-width':1.4,'marker-end':'url(#tns-model-arrow)'}));line(X,y,X,yy-9,false);svg.append(el('circle',{cx:X,cy:yy,r:9,fill:'#ffffff',stroke:'#60736c'}));label(X,yy+4,'+',12,700);y=yy+9}
  const human=n=>Number(n).toLocaleString('en-US');
  const normName=v=>v==='rmsnorm'?'RMSNorm':'LayerNorm';
  box(flex?'FlexOlmo · coordinated layer MoE':q?'Qwen3 Dense · official':'TNS '+m.arch_type+' · '+manifest.spec.topology,null,'#d9ebdf',310);arrow();
  box('Input token IDs','Context ≤ '+human(m.ctx_len));arrow();
  box('Token embeddings',human(m.vocab_size)+' × '+human(m.d_model),'#e1e9fa');arrow();
  if(c?.position_encoding==='learned'){box('Learned position embeddings','Add '+human(m.ctx_len)+' × '+human(m.d_model),'#f8ead2');arrow()}
  const groups=[];
  for(let i=0;i<m.n_layers;i++){
    const layer=q?{normalization:'rmsnorm',attention:'gqa',activation:'swiglu',ffn_hidden:q.intermediate_size}: {...c,...(c.layer_overrides?.[String(i)]||{})};
    const key=JSON.stringify([layer.normalization,layer.attention,layer.activation,layer.ffn_hidden,layer.norm_eps,layer.attention_bias,layer.ffn_bias]);
    const prev=groups.at(-1);if(prev?.key===key)prev.count++;else groups.push({first:i+1,count:1,key,layer});
  }
  for(const g of groups){
    const l=g.layer,top=y,frame=el('rect',{x:12,y:top,width:W-24,rx:10,fill:'none',stroke:'#789188','stroke-dasharray':'5 4'});
    svg.append(frame);y+=21;label(X,y,'Layer '+g.first+(g.count>1?'–'+(g.first+g.count-1)+'  × '+g.count:''),12,700);y+=10;
    const skip1=y;if(!flex){box(normName(l.normalization),null,'#f8ead2');arrow()}
    const kv=q?q.num_key_value_heads:l.attention==='fused_qkv'?m.n_heads:m.n_kv_heads||m.n_heads;
    box(l.attention==='fused_qkv'?'Fused QKV projection':'Q / K / V projections','Q '+m.n_heads+' heads · K/V '+kv+' · head '+(m.d_model/m.n_heads),'#e1e9fa');arrow();
    if(q){box(flex?'Q/K projection RMSNorm':'Q/K headwise RMSNorm',null,'#f8ead2');arrow()}
    if(q||c?.position_encoding==='rope'){box('RoPE on Q and K',q?'θ '+human(q.rope_parameters.rope_theta):'θ '+human(c.rope_theta)+' · scale '+c.rope_scale,'#f8ead2');arrow()}
    box(kv===m.n_heads?'Causal self-attention':'Grouped-query causal attention','SDPA · output projection','#f5eecf');if(flex){arrow();box('Post-attention RMSNorm',null,'#f8ead2')}residual(skip1);arrow();
    const skip2=y;if(!flex){box(normName(l.normalization),null,'#f8ead2');arrow()}else{box('Token router','Frozen public row + specialist rows','#f5eecf');arrow()}
    box(flex?'Public FFN + '+manifest.spec.experts.length+' specialist FFNs':l.activation==='swiglu'?'SwiGLU gated MLP':String(l.activation).toUpperCase()+' MLP',human(m.d_model)+' → '+human(l.ffn_hidden)+' → '+human(m.d_model),'#e5e3fa');if(flex){arrow();box('Top-'+m.flex_top_k+' weighted experts','Post-feedforward RMSNorm','#f8ead2')}residual(skip2);
    y+=12;frame.setAttribute('height',y-top);arrow();
  }
  box(q?'Final RMSNorm':normName(c.normalization),null,'#f8ead2');arrow();
  const experts=manifest.spec.experts||[];
  if(experts.length&&!flex){
    const widths=experts.map(e=>e.width);
    box('Residual expert branches',experts.length+' × MLP · width '+(widths.length>4?Math.min(...widths)+'–'+Math.max(...widths):widths.join(', ')),'#e5e3fa');arrow();
    box(experts.length>1?'Softmax router + residual sum':'Expert residual addition','All accepted experts evaluated','#f5eecf');arrow();
  }
  box(q?'Untied LM head':'Tied embedding projection',human(m.d_model)+' → '+human(m.vocab_size),'#e1e9fa');arrow();
  box('Next-token logits',human(m.vocab_size)+' classes','#d9ebdf');y+=18;
  bg.setAttribute('height',y);svg.setAttribute('viewBox','0 0 '+W+' '+y);svg.setAttribute('width',W);svg.setAttribute('height',y);
  host.append(svg);button.disabled=false;
  note.textContent='Generated from the resolved configuration. Repeated identical layers are grouped; residual paths and tensor dimensions are shown.';
}
$('arch-download-svg').onclick=()=>{
  const svg=$('arch-model-diagram').querySelector('svg');if(!svg||$('arch-download-svg').disabled)return;
  const url=URL.createObjectURL(new Blob([new XMLSerializer().serializeToString(svg)],{type:'image/svg+xml'}));
  const link=document.createElement('a');link.href=url;link.download='tensornets-model-architecture.svg';link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
};
function archRenderAnalysis({keepDiagram=false}={}){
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
    const cards=[['Total',archCount(estimate.total)],...(result?.spec?.backend==='transformers'?[]:[['Trunk',archCount(estimate.trunk)],['Router',archCount(estimate.router)]]),['FP32 weights',archBytes(estimate.fp32_bytes)],['AdamW FP32 estimate',archBytes(estimate.adamw_fp32_bytes)]];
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
  if(!keepDiagram)archRenderModelDiagram(result);
  $('arch-plan-json').textContent=result?JSON.stringify({manifest,plan},null,2):'No resolved plan';
  archRenderButtons()
}
function archAcceptAnalysis(result,{apply=false,dirty=archStudio.dirty}={}){
  archCancelLiveDiagram();
  if(apply&&result?.spec)archWriteDraft(result.spec);
  renderRecipe();archStudio.analysis=result;archStudio.analyzed=archDraftFingerprint(archStudio.draft);archStudio.dirty=dirty;archRenderAnalysis();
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
function archUpdateNumberDraft(el){
  const draft=archReadDraft(),path=el.dataset.archPath;
  const optional=path==='model.n_kv_heads'||path.startsWith('model.components.');
  const value=el.value===''?(optional?undefined:null):Number(el.value);
  if(archGet(draft,path)===value)return;
  archSet(draft,path,value);
  if(path==='tokenizer.vocab_size')archSet(draft,'model.vocab_size',value);
  if(draft.model?.arch_type==='flexolmo'&&['model.d_model','model.ffn_mult'].includes(path)){
    for(const expert of draft.experts)expert.width=draft.model.d_model*draft.model.ffn_mult;
    for(const cell of $('arch-studio-experts').querySelectorAll('input[type="number"]'))cell.value=draft.model.d_model*draft.model.ffn_mult;
  }
  archWriteDraft(draft,false);
  archSetDraftDirty();archStatus('Specification changed. Analyze to validate.');
}
$('page-training').addEventListener('input',e=>{
  const el=e.target.closest('input[type="number"][data-arch-path]');
  if(!el)return;
  try{archUpdateNumberDraft(el)}catch(err){archStatus(err.message,true)}
});
$('page-training').addEventListener('change',e=>{
  const el=e.target.closest('[data-arch-path]');if(!el)return;
  try{
    if(el.type==='number'){archUpdateNumberDraft(el);return}
    const draft=archReadDraft(),path=el.dataset.archPath,old=archGet(draft,path);
    let value=el.type==='checkbox'?el.checked:el.value;
    if(path.startsWith('model.components.')&&value==='')value=undefined;
    else if(path.startsWith('model.components.')&&['true','false'].includes(value))value=value==='true';
    if(path==='backend'&&value==='transformers'){
      draft.topology='dense';draft.experts=[];draft.model.arch_type='qwen3';delete draft.model.components;delete draft.model.flex_top_k;
    }else if(path==='backend'&&value==='tns-native'&&['qwen3','flexolmo'].includes(draft.model.arch_type)){
      draft.model.arch_type='modern';draft.topology=draft.experts.length?'trunk-expert':'dense';delete draft.model.flex_top_k;
    }else if(path==='model.arch_type'&&value==='qwen3'){
      draft.backend='transformers';draft.topology='dense';draft.experts=[];delete draft.model.components;
    }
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
    if(path==='topology'&&draft.backend==='tns-native'){
      if(value==='dense')draft.experts=[];
      if(value==='trunk-expert'&&!draft.experts?.length)draft.experts=[{name:'expert0',width:128}];
    }
    // One vocabulary control drives both tokenizer and embedding dimensions.
    if(path==='tokenizer.type'){
      const vocab=value==='byte'?256:((draft.tokenizer?.vocab_size||0)>=258?draft.tokenizer.vocab_size:32000);
      archSet(draft,'tokenizer.vocab_size',vocab);archSet(draft,'model.vocab_size',vocab);
    }else if(path==='tokenizer.vocab_size'){archSet(draft,'model.vocab_size',value)}
    archWriteDraft(draft);renderRecipe();archSetDraftDirty();archStatus('Specification changed. Analyze to validate.')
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
  try{const draft=archReadDraft();if(!Array.isArray(draft.experts))draft.experts=[];draft.experts.push({name:'expert'+draft.experts.length,width:draft.model?.arch_type==='flexolmo'?draft.model.d_model*draft.model.ffn_mult:128});archWriteDraft(draft);archSetDraftDirty();archStatus('Added an expert to the draft.')}catch(e){archStatus(e.message,true)}
};
$('arch-save-id').addEventListener('input',archRenderButtons);
$('arch-load-active').onclick=()=>archLoadProfile(null);
$('arch-load-revision').onclick=()=>{const r=$('arch-revision').value;if(archStudio.selected&&r)archLoadProfile(archStudio.selected+'@'+r)};
$('arch-refresh-registry').onclick=()=>archRun(async()=>{await archRefreshList();archStatus('Registry refreshed; current draft kept.')});
$('arch-analyze').onclick=()=>archRun(async()=>{
  archCancelLiveDiagram();
  archStudio.analysis=null;archStudio.analyzed=null;archRenderAnalysis();
  try{
    const spec=archReadDraft();archStudio.draft=spec;
    const detail=await archRequest('validate',{spec});
    archAcceptAnalysis(detail,{apply:true});archRenderFields();archStatus(detail?.plan?.trainable?'Architecture valid and trainable.':'Architecture resolved for inspection only; review planner compatibility.')
  }catch(e){
    archRenderModelDiagram(null);
    $('arch-diagram-note').textContent='No valid live diagram: '+e.message;throw e;
  }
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

// Library recipes are independent of both classic pipeline configurations.
let prepGeneration=0,prepStatus=null,prepBaseLoaded=false,prepVariantGeneration=0;
function renderPreparationDatasets(){
  const sel=$('prep-ref'),selected=sel.value,opts=[new Option('Select an exact dataset…',''),...graphDatasets().map(x=>new Option(datasetLabel(x),x.ref))];
  if(JSON.stringify([...sel.options].map(x=>[x.value,x.text]))!==JSON.stringify(opts.map(x=>[x.value,x.text])))sel.replaceChildren(...opts);
  if(opts.some(o=>o.value===selected))sel.value=selected;
}
function prepRecipe(){
  return {ref:$('prep-ref').value,objective:$('prep-objective').value,base_model:$('prep-base-model').value,
    tokenizer_type:$('prep-tokenizer-type').value,vocab_size:Number($('prep-vocab').value),context_length:Number($('prep-context').value),
    specialist_count:$('prep-objective').value==='pretraining'?Number($('prep-specialists').value):0,token_budget:Number($('prep-token-budget').value),token_budget_mode:$('prep-objective').value==='sft'?'up_to':$('prep-budget-mode').value,validation_fraction:Number($('prep-validation').value),seed:Number($('prep-seed').value),allow_partial:$('prep-allow-partial').checked};
}
async function loadPrepBases(){
  if(prepBaseLoaded)return;
  const r=await api('/api/posttraining');const sel=$('prep-base-model'),old=sel.value;
  sel.replaceChildren(new Option('Select a saved model…',''),...(r.base_models||[]).map(x=>new Option(x.id+' · '+x.architecture,x.id)));
  if([...sel.options].some(o=>o.value===old))sel.value=old;prepBaseLoaded=true;
}
function prepModeChanged(){
  const mode=$('prep-pipeline').value,library=mode==='library',post=mode==='posttraining',adapt=library&&$('prep-objective').value!=='pretraining';
  $('prep-library-options').hidden=!library;$('prep-pretraining-options').hidden=post;
  $('prep-go-config').hidden=library;$('prep-go-config').dataset.page=post?'posttraining':'training';$('prep-go-config').textContent=post?'Posttraining Configuration':'Pretraining Configuration';
  $('prep-budget-mode-field').hidden=$('prep-objective').value==='sft';if($('prep-objective').value==='sft')$('prep-budget-mode').value='up_to';
  $('prep-base-field').hidden=!adapt;$('prep-tokenizer-field').hidden=adapt;$('prep-vocab-field').hidden=adapt;$('prep-specialist-field').hidden=adapt;if(adapt)$('prep-specialists').value=0;
  $('prep-context').min=adapt?'0':'8';$('prep-dedup').disabled=adapt;
  if(adapt){$('prep-dedup').checked=false;loadPrepBases().catch(e=>$('prep-status').textContent=e.message)}else if(library){$('prep-base-model').value='';$('prep-context').value=Math.max(8,Number($('prep-context').value)||128)}
  $('prep-graph').hidden=!library;
  if(library&&$('prep-tokenizer-type').value==='byte'){$('prep-vocab').value=256;$('prep-vocab').disabled=true}else $('prep-vocab').disabled=false;
  if(dataView==='preparation'){loadPreparation().catch(()=>{});loadPrepVariants().catch(()=>{})}
}
async function loadPrepVariants(){
  const gen=++prepVariantGeneration,box=$('prep-variants'),ref=$('prep-ref').value;
  if($('prep-pipeline').value!=='library'||!ref){box.textContent='Select a library dataset to browse its stored recipes.';return}
  try{
    const r=await api('/api/data/preprocessing?ref='+encodeURIComponent(ref));if(gen!==prepVariantGeneration)return;
    box.replaceChildren();
    for(const row of r.preparations||[]){
      const p=row.library_recipe;if(!p)continue;
      const b=document.createElement('button');b.type='button';b.dataset.recipeId=row.id;b.textContent=(p.objective==='pretraining'?'Pretraining':p.objective==='sft'?'SFT':'Continued pretraining')+' · '+p.tokenizer_type+' '+p.vocab_size+' · context '+(p.context_length||'auto')+(p.specialist_count?' · FlexOlmo '+p.specialist_count+' specialists':'');
      const sub=document.createElement('span');sub.textContent=(row.tokens!=null?Number(row.tokens).toLocaleString()+' actual / ':'')+Number(p.token_budget).toLocaleString()+' budget · '+(p.token_budget_mode==='exact'?'exact':'up to')+' · '+row.status+(row.deduplicate?' · dedup requested':'')+' · '+row.id.slice(0,10);b.append(sub);
      b.onclick=async()=>{
        $('prep-objective').value=p.objective;
        if(p.base_model)await loadPrepBases().catch(()=>{});
        for(const [id,key] of [['prep-ref','ref'],['prep-base-model','base_model'],['prep-tokenizer-type','tokenizer_type'],['prep-vocab','vocab_size'],['prep-context','context_length'],['prep-token-budget','token_budget'],['prep-validation','validation_fraction'],['prep-seed','seed']])$(id).value=p[key];
        $('prep-specialists').value=p.specialist_count??0;$('prep-budget-mode').value=p.token_budget_mode||'up_to';$('prep-allow-partial').checked=!!p.allow_partial;$('prep-dedup').checked=!!row.deduplicate;prepModeChanged();
      };box.append(b)
    }
    if(!box.children.length)box.textContent='No saved library preparations for this dataset.';
  }catch(e){if(gen===prepVariantGeneration)box.textContent=e.message}
}
async function loadPreparation(){
  const output=$('prep-status'),gen=++prepGeneration,mode=$('prep-pipeline').value,library=mode==='library',post=mode==='posttraining';
  const recipe=library?prepRecipe():null;
  $('prep-start').disabled=$('prep-cancel').disabled=$('prep-graph').disabled=true;
  if(library&&(!recipe.ref||(recipe.objective!=='pretraining'&&!recipe.base_model))){output.textContent='Select a dataset and complete the recipe.';$('prep-start').disabled=$('prep-cancel').disabled=$('prep-graph').disabled=true;$('prep-progress').hidden=true;return}
  try{
    const r=library?await api('/api/data/preprocessing',{action:'status',recipe,deduplicate:$('prep-dedup').checked}):post?(await api('/api/posttraining')).preparation:await api('/api/data/preprocessing?deduplicate='+String($('prep-dedup').checked));
    if(gen!==prepGeneration)return;
    prepStatus=r;output.textContent=[r.status,({'unknown-or-partial':'Source curation unknown or partial','provider-filtered':'Provider-filtered source'})[r.source_curation]||r.source_curation,r.curation?'Curation '+r.curation:'',r.message,r.worker,r.tokens!=null?Number(r.tokens).toLocaleString()+' actual tokens':null,r.underfilled?'Below budget (valid under up-to policy)':null,r.shards_total!=null?'Shards '+(r.shards_done||0)+' / '+r.shards_total:null].filter(Boolean).join(' · ');
    const busy=['queued','running'].includes(r.status);$('prep-cancel').disabled=!busy;$('prep-start').disabled=busy||['already_tokenized','not_ready'].includes(r.status);
    const progress=$('prep-progress');progress.hidden=!r.shards_total;progress.max=Math.max(1,r.shards_total||1);progress.value=r.shards_done||0;
    $('prep-graph').disabled=!library||!['complete','already_tokenized'].includes(r.status);
    if(library){const p=r.library_recipe||recipe;$('prep-graph-hint').textContent=p.objective==='pretraining'?'Graph: the Prepared Dataset Library node loads this exact verified preparation and its tokenizer. Context '+p.context_length+'.'+(p.specialist_count?' Match the FlexOlmo model with '+p.specialist_count+' specialists.':''):'Graph: select the same base model and objective in Prepare Posttraining Data. The original tokenizer is preserved.'}
  }catch(e){if(gen!==prepGeneration)return;output.textContent=e.message;$('prep-start').disabled=library;$('prep-cancel').disabled=true;$('prep-graph').disabled=true}
}
$('prep-refresh').onclick=()=>{prepBaseLoaded=false;if($('prep-objective').value!=='pretraining')loadPrepBases().catch(()=>{});loadPreparation();loadPrepVariants()};
$('prep-pipeline').onchange=prepModeChanged;
$('prep-objective').onchange=()=>{if($('prep-objective').value!=='pretraining')$('prep-context').value=0;prepModeChanged()};
$('prep-tokenizer-type').onchange=()=>{if($('prep-tokenizer-type').value==='bpe'&&Number($('prep-vocab').value)<258)$('prep-vocab').value=8192;prepModeChanged()};
for(const id of ['prep-ref','prep-base-model','prep-vocab','prep-context','prep-specialists','prep-token-budget','prep-budget-mode','prep-validation','prep-seed','prep-allow-partial'])$(id).onchange=()=>{loadPreparation();if(id==='prep-ref')loadPrepVariants()};
$('prep-dedup').onchange=()=>loadPreparation();
$('prep-start').onclick=async()=>{
  $('prep-start').disabled=true;
  try{const mode=$('prep-pipeline').value;if(mode==='posttraining')await api('/api/posttraining',{action:'prepare'});else await api('/api/data/preprocessing',{action:'prepare',...dataWorkerPlacement('prep'),deduplicate:$('prep-dedup').checked,...(mode==='library'?{recipe:prepRecipe()}:{})});await loadPreparation();await loadPrepVariants()}
  catch(e){$('prep-status').textContent=e.message;$('prep-start').disabled=false}
};
$('prep-cancel').onclick=async()=>{
  try{const mode=$('prep-pipeline').value;await api(mode==='posttraining'?'/api/posttraining':'/api/data/preprocessing',{action:'cancel',deduplicate:$('prep-dedup').checked,...(mode==='library'?{recipe:prepRecipe()}:{})});await loadPreparation();await loadPrepVariants()}
  catch(e){$('prep-status').textContent=e.message}
};
$('prep-graph').onclick=async()=>{
  try{await window.NodeTorch.addDataset({... (prepStatus?.library_recipe||prepRecipe()),preparation_id:prepStatus?.status==='complete'?prepStatus.id:null})}catch(e){$('prep-status').textContent=e.message}
};
setInterval(()=>{if(!$('page-data').hidden&&dataView==='preparation'){loadPreparation().catch(()=>{});loadPrepVariants().catch(()=>{})}},5000);

// Independent posttraining configuration; shared data library and job board.
let postSaved=null,postDirty=false,postBusy=false;
const postFields=()=>Array.from($('post-config').querySelectorAll('[data-post]'));
function postDraft(){
  const out={};
  for(const el of postFields()){
    const k=el.dataset.post;out[k]=el.type==='checkbox'?el.checked:el.type==='number'?Number(el.value):k==='target_modules'?el.value.split(',').map(x=>x.trim()).filter(Boolean):el.value;
  }
  return out;
}
function postMode(){
  $('post-lora').hidden=$('post-update').value!=='lora';
  $('post-budget-mode-field').hidden=$('post-objective').value==='sft';if($('post-objective').value==='sft')$('post-token_budget_mode').value='up_to';
  $('post-objective-note').textContent=$('post-objective').value==='sft'?'JSONL messages / prompt-completion / instruction-output; only assistant response tokens contribute to loss.':'Causal next-token training on the selected text corpus using the base tokenizer.';
  $('post-preflight').disabled=postDirty||postBusy||!postSaved;
  $('post-start').disabled=postDirty||postBusy||!postSaved;
  $('post-to-prep').disabled=postDirty||!postSaved;
}
function postSelect(el,rows,empty,selected){
  el.replaceChildren(new Option(empty,''),...rows.map(([id,label])=>new Option(label,id)));
  if(selected&&!rows.some(([id])=>id===selected))el.append(new Option(selected+' (unavailable)',selected));
  el.value=selected||'';
}
async function loadPosttraining(force=false){
  if(postBusy||postDirty&&!force)return;
  const [r,lib]=await Promise.all([api('/api/posttraining'),api('/api/data/library')]);
  const d=r.config;
  postSelect($('post-base_model'),(r.base_models||[]).map(x=>[x.id,x.id+' · '+x.architecture+' · '+Number(x.parameters).toLocaleString()]),'Select exported base model',d.base_model);
  postSelect($('post-dataset'),(lib.files||[]).filter(x=>!['shards','current'].includes(x.kind)).map(x=>[x.ref,x.filename+' · '+x.kind]),'Select dataset',d.dataset);
  postSelect($('post-worker'),Object.entries(lastState?.nodes||{}).filter(([,n])=>n.online&&n.enabled).map(([id])=>[id,workerLabel(id)]),'Automatic · compatible worker',d.worker);
  for(const el of postFields()){
    const v=d[el.dataset.post];if(v===undefined)continue;
    if(el.type==='checkbox')el.checked=!!v;
    else if(el.dataset.post==='target_modules')el.value=v.join(', ');
    else el.value=v;
  }
  postSaved=d;postDirty=false;postMode();
  $('post-prep-status').textContent=[r.preparation?.status,r.preparation?.message].filter(Boolean).join(' · ');
}
$('post-config').addEventListener('input',()=>{postDirty=true;postMode();$('post-status').textContent='Save changes before preparing or starting.'});
$('post-config').addEventListener('change',()=>{postDirty=true;postMode()});
$('post-refresh').onclick=()=>loadPosttraining(true).catch(e=>$('post-status').textContent=e.message);
$('post-config').onsubmit=async e=>{
  e.preventDefault();if(postBusy)return;
  postBusy=true;postMode();
  try{postSaved=await api('/api/posttraining',{action:'config',patch:postDraft()});postDirty=false;$('post-status').textContent='Posttraining configuration saved.'}
  catch(e){$('post-status').textContent=e.message}
  finally{postBusy=false;postMode();if(!postDirty)loadPosttraining().catch(()=>{})}
};
$('post-to-prep').onclick=()=>{if(postDirty)return;$('prep-pipeline').value='posttraining';prepModeChanged();page('data');showDataView('preparation')};
for(const [id,action] of [['post-preflight','preflight'],['post-start','start']]){
  $(id).onclick=async()=>{
    if(postDirty||postBusy)return;
    postBusy=true;postMode();
    try{
      const r=await api('/api/posttraining',{action});
      $('post-status').textContent=action==='preflight'?(r.ready?'Ready · '+r.worker+' · '+Number(r.parameters).toLocaleString()+' parameters':(r.blockers||[]).join(' · ')):'Queued posttraining run '+r.run_id+' on '+r.node+'. See Settings → Jobs & saved runs.';
    }catch(e){$('post-status').textContent=e.message}
    finally{postBusy=false;postMode()}
  };
}

let importFolders=[],adapterRows=[];
async function loadModelImports(){
  const r=await api('/api/inference/imports');importFolders=r.folders||[];
  const sel=$('model-import-folder'),previous=sel.value;
  sel.replaceChildren(new Option('Select staged folder',''),...importFolders.map(x=>new Option(x.folder+' · '+x.format,x.folder)));
  if(importFolders.some(x=>x.folder===previous))sel.value=previous;
  $('model-import-start').disabled=!sel.value;
}
$('model-import-folder').onchange=()=>$('model-import-start').disabled=!$('model-import-folder').value;
$('model-import-refresh').onclick=()=>loadModelImports().catch(e=>$('model-import-status').textContent=e.message);
$('model-import-start').onclick=async()=>{
  const btn=$('model-import-start');btn.disabled=true;
  try{
    const r=await api('/api/inference/imports',{folder:$('model-import-folder').value});
    $('model-import-status').textContent='Import scheduled: '+r.run_id+'. See Settings → Jobs & saved runs; the new model will appear in All saved runs.';
  }catch(e){$('model-import-status').textContent=e.message}
  finally{btn.disabled=!$('model-import-folder').value}
};
function selectedAdapter(){return adapterRows.find(x=>x.run_id===$('adapter-select').value)}
function updateAdapterControls(){
  const a=selectedAdapter();
  $('adapter-download').disabled=!a;$('adapter-compose').disabled=!a||!a.base_available;$('adapter-delete').disabled=!a;
}
async function loadAdapters(){
  const r=await api('/api/inference/adapters');applyAdapters(r.adapters||[]);
}
function applyAdapters(rows){
  adapterRows=rows;
  const sel=$('adapter-select'),previous=sel.value;
  sel.replaceChildren(new Option('Select saved adapter',''),...adapterRows.map(a=>new Option(a.run_id+' · base '+a.base_run,a.run_id)));
  if(adapterRows.some(x=>x.run_id===previous))sel.value=previous;
  updateAdapterControls();
  renderGalleryLibrary();
}
$('adapter-select').onchange=updateAdapterControls;
$('adapter-download').onclick=async()=>{
  const a=selectedAdapter();if(!a)return;
  try{
    const r=await fetch('/api/inference/adapters?run_id='+encodeURIComponent(a.run_id),{headers:{'X-Token':token}});
    if(!r.ok)throw Error((await r.json()).error||r.statusText);
    const url=URL.createObjectURL(await r.blob()),el=document.createElement('a');el.href=url;el.download=a.run_id+'-lora.zip';el.click();setTimeout(()=>URL.revokeObjectURL(url),2000);
  }catch(e){$('adapter-status').textContent=e.message}
};
$('adapter-compose').onclick=async()=>{
  const a=selectedAdapter();if(!a||!a.base_available)return;
  try{const r=await api('/api/inference/adapters',{run_id:a.run_id});$('adapter-status').textContent='Composition scheduled: '+r.run_id+'. See Settings → Jobs & saved runs.'}
  catch(e){$('adapter-status').textContent=e.message}
};
$('adapter-delete').onclick=async()=>{
  const a=selectedAdapter();if(!a||!confirm('Delete only this LoRA adapter? Merged weights remain.'))return;
  try{await api('/api/inference/adapters',{run_id:a.run_id,revision:a.revision},'DELETE');await loadAdapters();$('gallery-status').textContent='Adapter removed; merged model kept.'}
  catch(e){$('adapter-status').textContent=e.message}
};
$('infer-models-refresh').addEventListener('click',()=>{loadModelImports().catch(e=>$('model-import-status').textContent=e.message)});

// Optional broker bulletin board: no network request until explicit membership.
let boardState=null,boardBusy=false,boardWorkflows=[];
function boardView(name){
  document.querySelectorAll('[data-network-view]').forEach(x=>x.setAttribute('aria-pressed',String(x.dataset.networkView===name)));
  document.querySelectorAll('[data-network-panel]').forEach(x=>x.hidden=x.dataset.networkPanel!==name);
  if(name!=='local')loadBoard();
  if(name==='offers')loadBoardWorkflows();
}
document.querySelectorAll('[data-network-view]').forEach(x=>x.addEventListener('click',()=>boardView(x.dataset.networkView)));
function boardReqHtml(rows){return (rows||[]).map(r=>'<p class="small"><b>'+esc(r.architecture)+'</b> · '+esc(Number(r.parameters).toLocaleString())+' parameters · Context '+esc(r.context)+' · Batch '+esc(r.batch_size)+' · Steps '+esc(r.steps)+' · Coordinator precision '+esc(r.precision)+(r.specialists?' · '+esc(r.specialists)+' specialists':'')+' · '+esc((r.weight_bytes_lower_bound/1024**3).toFixed(3))+' GiB full-model 16-bit weights (lower bound, not GPU fit)</p>').join('')}
function boardButton(action,id,label,cls='subtle'){return '<button type="button" class="'+cls+'" data-board-action="'+esc(action)+'" data-board-id="'+esc(id)+'">'+esc(label)+'</button>'}
function renderBoard(){
  const s=boardState||{},b=s.board||s.host||{},m=b.member||{},roles=m.roles||[],offers=b.offers||[],apps=b.applications||[];
  $('board-enabled').textContent=s.enabled?(s.error?'Board unavailable':'Board joined'):(s.host?'Broker host · no membership':'Standalone');$('board-enabled').className='pill '+(s.enabled&&!s.error?'good':'');
  $('board-join-form').hidden=!!s.enabled;$('board-joined').hidden=!s.enabled;
  $('board-joined-meta').textContent=s.enabled?('Broker: '+s.broker_url+' · '+(roles.length?roles.join(' + '):'awaiting broker')+(s.error?' · Unable to contact board; if the host restarted, leave and rejoin.':'')):'';
  for(const r of ['worker','coordinator']){
    const el=$('board-'+r);el.disabled=!(s.local_allowed_roles||[]).includes(r);if(el.disabled)el.checked=false;
  }
  $('board-local-capabilities').textContent='Local hardware report: '+[s.local_capabilities?.backend,s.local_capabilities?.ram_gb!=null?s.local_capabilities.ram_gb+' GiB RAM':'',s.local_capabilities?.vram_gb!=null?s.local_capabilities.vram_gb+' GiB VRAM':''].filter(Boolean).join(' · ');
  $('board-publish').disabled=!roles.includes('coordinator')||!!s.error;
  $('board-preview').disabled=!(s.local_allowed_roles||[]).includes('coordinator');
  const q=$('board-offer-filter').value.toLowerCase(),visible=offers.filter(o=>[o.title,o.coordinator,...(o.requirements||[]).map(r=>r.architecture)].some(x=>String(x).toLowerCase().includes(q)));
  setHtmlIfChanged($('board-offers'),visible.length?visible.map(o=>{
    const mine=o.owner===m.id,applied=apps.some(a=>a.offer_id===o.id&&a.worker===m.id);
    return '<div class="board-entry"><h4>'+esc(o.title)+' <span class="pill '+(o.open?'good':'')+'">'+esc(o.open?'Open':o.status==='open'?'Unavailable':o.status)+'</span></h4><p>'+esc(o.coordinator)+' · '+esc(o.accepted)+' / '+esc(o.slots)+' accepted · until '+esc(new Date(o.expires_at*1000).toLocaleString())+'</p><p class="small muted">Revision '+esc(o.revision.slice(0,12))+'</p>'+boardReqHtml(o.requirements)+'<div class="controls">'+(mine&&o.status==='open'?boardButton('withdraw',o.id,'Withdraw offer','subtle danger-action'):!mine&&!applied&&o.open&&o.accepted<o.slots&&roles.includes('worker')?boardButton('apply',o.id,'Apply','primary'):'')+'</div></div>'
  }).join(''):'<p class="muted small">'+(s.enabled||s.host?'No matching advertised jobs.':'Join a Broker board first.')+'</p>');
  setHtmlIfChanged($('board-applications'),apps.length?apps.map(a=>{
    const mine=a.worker===m.id;
    return '<div class="board-entry"><b>'+esc(a.title)+'</b> · '+esc(mine?a.coordinator:a.worker_name)+' <span class="pill">'+esc(a.status)+'</span><div class="controls">'+(!mine&&a.status==='pending'&&roles.includes('coordinator')?boardButton('accept',a.id,'Accept','primary')+boardButton('decline',a.id,'Decline'):'')+(mine&&['pending','accepted'].includes(a.status)?boardButton('cancel',a.id,'Withdraw application'):'')+'</div>'+(a.contact_url&&mine&&a.status==='accepted'?'<p class="small muted">Accepted board assignment. Direct access still requires independent Coordinator approval. Contact: '+esc(a.contact_url)+'</p><button type="button" class="subtle" data-board-contact="'+esc(a.contact_url)+'">Prepare direct connection</button>':'')+'</div>'
  }).join(''):'No applications.');
  const members=b.members||[];
  setHtmlIfChanged($('board-members'),members.length?members.map(x=>'<div class="board-entry"><b>'+esc(x.name)+'</b> <span class="pill '+(x.online?'good':'')+'">'+esc(x.online?'Online':'Offline')+'</span><p>Can · '+esc(x.capabilities?.backend||'Unknown backend')+' · '+esc(x.capabilities?.ram_gb??'–')+' GiB RAM · '+esc(x.capabilities?.vram_gb??'–')+' GiB VRAM <span class="small muted">(self-reported)</span></p><p>May · '+esc((x.roles||[]).join(' + ')||'No board roles')+'</p><p>Does · '+esc(x.accepted_assignments??0)+' accepted board assignments; execution not verified</p><p class="small muted">Reliability · No signed certificate</p></div>').join(''):'No board members.');
}
async function loadBoard(){
  if(boardBusy||$('page-network').hidden)return;
  boardBusy=true;
  try{boardState=await api('/api/network/board');renderBoard();if(boardState.error)$('board-message').textContent=boardState.error+' · leave and rejoin if the Broker restarted.'}
  catch(e){$('board-message').textContent=e.message}
  finally{boardBusy=false}
}
async function boardWrite(body){
  if(boardBusy)return;
  boardBusy=true;
  try{
    const res=await api('/api/network/board',body);
    boardState=res;renderBoard();$('board-message').textContent=res.warning||'Board updated.';
  }catch(e){$('board-message').textContent=e.message}
  finally{boardBusy=false}
}
async function loadBoardWorkflows(){
  const selector=$('board-workflow');
  if(lastState?.roles&&!lastState.roles.coordinator){boardWorkflows=[];selector.replaceChildren();return}
  try{
    const data=await api('/api/graph?view=status');boardWorkflows=data.workflows||[];
    const previous=selector.value;
    setHtmlIfChanged(selector,boardWorkflows.map(x=>'<option value="'+esc(x.id)+'">'+esc(x.name)+' · '+esc(x.revision.slice(0,12))+'</option>').join(''));
    if(boardWorkflows.some(x=>x.id===previous))selector.value=previous;
  }catch(e){boardWorkflows=[];selector.replaceChildren();}
}
function selectedBoardGraph(){const r=boardWorkflows.find(x=>x.id===$('board-workflow').value);if(!r)throw Error('Select a saved workflow');return{workflow:r.id,revision:r.revision}}
$('board-join-form').addEventListener('submit',async e=>{
  e.preventDefault();const roles=['worker','coordinator'].filter(r=>$('board-'+r).checked);
  if(!roles.length){$('board-message').textContent='Select at least one authorized membership role.';return}
  if(!confirm('Join this Broker board and advertise your selected roles and hardware? No training is started.'))return;
  const token=$('board-token').value;$('board-token').value='';
  await boardWrite({action:'join',url:$('board-url').value,roles,...(token?{token}:{})})
});
$('board-leave').onclick=()=>{if(confirm('Leave Broker board and withdraw its active assignments? Direct local connections stay intact.'))boardWrite({action:'leave'})};
$('board-preview').onclick=async()=>{try{const r=await api('/api/network/board',{action:'preview',...selectedBoardGraph()});$('board-requirements').innerHTML=boardReqHtml(r.requirements)}catch(e){$('board-requirements').textContent=e.message}};
$('board-workflow').onchange=()=>{$('board-requirements').textContent=''};
$('board-publish-form').onsubmit=async e=>{
  e.preventDefault();try{
    const graph=selectedBoardGraph(),preview=await api('/api/network/board',{action:'preview',...graph});
    $('board-requirements').innerHTML=boardReqHtml(preview.requirements);
    if(!confirm('Publish the selected saved graph’s workload metadata and public title? This does not start training.'))return;
    await boardWrite({action:'publish',...graph,title:$('board-title').value,slots:Number($('board-slots').value),ttl_hours:Number($('board-hours').value)});
  }catch(e){$('board-message').textContent=e.message}
};
$('board-refresh').onclick=()=>{loadBoard();if(!$('board-workflow').closest('[data-network-panel]').hidden)loadBoardWorkflows()};
$('board-offer-filter').oninput=renderBoard;
$('page-network').addEventListener('click',e=>{
  const contact=e.target.closest('[data-board-contact]');
  if(contact){boardView('local');$('node-connect-target').value=contact.dataset.boardContact;$('node-connect-role').value='coordinator';$('node-connect-target').focus();return}
  const btn=e.target.closest('[data-board-action]');if(!btn)return;
  const a=btn.dataset.boardAction,id=btn.dataset.boardId;
  if(!confirm(a==='accept'?'Accept application? This only records the offer assignment; direct worker approval is still separate.':a==='apply'?'Apply voluntarily to this offer? No work starts automatically.':a==='decline'?'Decline application?':'Withdraw this offer or application?'))return;
  if(a==='accept'||a==='decline')boardWrite({action:'decide',application_id:id,accept:a==='accept'});
  else if(a==='cancel')boardWrite({action:a,application_id:id});
  else boardWrite({action:a,offer_id:id});
});
setInterval(()=>{if(!$('page-network').hidden&&!document.hidden)loadBoard()},10000);


// Local custom-node development. Metadata and editable source are inert;
// operator approval is distinct from agent-accessible development actions.
let customSelected=null,customDirty=false,customBusy=false;
function customStatus(text){$('custom-status').textContent=text||''}
function customAllowDiscard(){return !customDirty||confirm('Discard unsaved custom-node edits?')}
function showCustomNode(row){
  customSelected=row;customDirty=false;
  $('custom-editor').hidden=!row;$('custom-empty').hidden=!!row;$('custom-preview').hidden=!row;
  if(!row)return;
  $('custom-title').textContent=row.package;
  $('custom-trust-status').textContent=row.ready?'Trusted · ready':row.trusted?'Trusted · dependencies missing':row.review_declined?'Revoked':'Not trusted';
  $('custom-validation').textContent=row.error||('SDK manifest valid · version '+row.manifest.version+(row.missing_dependencies?.length?' · missing: '+row.missing_dependencies.join(', '):''));
  $('custom-contract-preview').textContent=row.manifest?JSON.stringify({role:row.manifest.role,inputs:row.manifest.inputs,outputs:row.manifest.outputs,parameters:row.manifest.parameters,dependencies:row.manifest.dependencies,planner:row.manifest.planner},null,2):'Invalid contract';
  $('custom-test').disabled=!row.ready||row.graph_example;
  $('custom-export').disabled=!!row.error;
  $('custom-source').value=row.files[$('custom-file').value]||'';
  $('custom-trust-command').value=row.error?'Fix validation errors first':'tns approve '+row.package;
  $('custom-revoke-command').value='tns custom-node revoke '+row.package;
  updateCustomApprovals();
  $('custom-test-result').textContent=row.graph_example?'Run this example in Graph with real reference inputs.':'';
}
async function loadCustomNodes(){
  if(customBusy)return;
  const r=await api('/api/custom-nodes');
  if(customSelected&&!customDirty&&!(r.packages||[]).some(x=>x.package===customSelected.package))showCustomNode(null);
  const box=$('custom-list');box.replaceChildren();
  for(const entry of r.packages||[]){
    const b=document.createElement('button');b.type='button';b.className='custom-package-row';
    b.textContent=entry.package+' · '+(entry.manifest?.version||'Draft')+' · '+(entry.ready?'Trusted':entry.error?'Invalid draft':'Not ready');
    b.setAttribute('aria-pressed',String(customSelected?.package===entry.package));
    b.addEventListener('click',async()=>{
      if(customBusy||!customAllowDiscard())return;
      try{showCustomNode(await api('/api/custom-nodes?package='+encodeURIComponent(entry.package)));customStatus('');await loadCustomNodes()}catch(e){customStatus(e.message)}
    });box.append(b);
  }
  if(!(r.packages||[]).length){const p=document.createElement('p');p.className='small muted';p.textContent='No local packages yet.';box.append(p)}
}
$('custom-file').addEventListener('change',()=>{
  if(!customSelected)return;
  if(!customAllowDiscard()){$('custom-file').value=$('custom-file').dataset.last||'node.py';return}
  $('custom-file').dataset.last=$('custom-file').value;
  $('custom-source').value=customSelected.files[$('custom-file').value]||'';customDirty=false;
  $('custom-test').disabled=!customSelected.ready||customSelected.graph_example;
  $('custom-export').disabled=!!customSelected.error;updateCustomApprovals();
});
$('custom-source').addEventListener('input',()=>{customDirty=true;$('custom-test').disabled=true;$('custom-export').disabled=true;updateCustomApprovals();customStatus('Unsaved draft')});
async function customAction(fn){
  if(customBusy)return;customBusy=true;
  const controls=['custom-create','custom-save','custom-refresh','custom-test','custom-export','custom-approve','custom-revoke','custom-delete'];
  controls.forEach(id=>$(id).disabled=true);
  try{await fn()}catch(e){customStatus(e.message)}finally{
    customBusy=false;controls.forEach(id=>$(id).disabled=false);
    $('custom-test').disabled=customDirty||!customSelected?.ready||customSelected?.graph_example;
    $('custom-export').disabled=customDirty||!customSelected||!!customSelected.error;
    updateCustomApprovals();await loadCustomNodes().catch(e=>customStatus(e.message));window.refreshOperatorAttention?.();
  }
}
$('custom-refresh').addEventListener('click',()=>{if(customAllowDiscard())customAction(async()=>{if(customSelected)showCustomNode(await api('/api/custom-nodes?package='+encodeURIComponent(customSelected.package)));customStatus('Refreshed')})});
$('custom-create').addEventListener('click',()=>{if(customAllowDiscard())customAction(async()=>{
  showCustomNode(await api('/api/custom-nodes',{action:'scaffold',package:$('custom-package').value.trim(),role:$('custom-role').value}));
  $('custom-package').value='';customStatus('Scaffold created. Review and approve the exact revision.')
})});
$('custom-save').addEventListener('click',()=>customAction(async()=>{
  if(!customSelected)return;
  showCustomNode(await api('/api/custom-nodes',{action:'save',package:customSelected.package,file:$('custom-file').value,content:$('custom-source').value,digest:customSelected.digest}));
  customStatus(customSelected.error?'Draft saved; correct the validation error.':'Saved and validated. Review and approve changed code.')
}));
$('custom-test').addEventListener('click',()=>customAction(async()=>{
  if(!customSelected?.ready)return;
  $('custom-test-result').textContent='Running approved example…';
  try{const result=await api('/api/custom-nodes',{action:'test',package:customSelected.package,digest:customSelected.digest});
    $('custom-test-result').textContent=JSON.stringify(result.outputs,null,2);customStatus('Example passed')}catch(e){$('custom-test-result').textContent='Example failed';throw e}
}));

window.openCustomNodeDevelopment=row=>{if(customAllowDiscard()){page('custom-nodes');showCustomNode(row);loadCustomNodes().catch(e=>customStatus(e.message));customStatus('Native operation forked. Review and approve the package revision.')}};

$('custom-export').addEventListener('click',()=>customAction(async()=>{
  if(customDirty||!customSelected||customSelected.error)return;
  const {package:pkg,digest}=customSelected,query=new URLSearchParams({export:'zip',package:pkg,digest});
  const response=await fetch('/api/custom-nodes?'+query,{headers:{'X-Token':token}});
  if(!response.ok){const error=await response.json();throw Error(error.error||'Export failed')}
  const url=URL.createObjectURL(await response.blob()),a=document.createElement('a');
  a.href=url;a.download=pkg+'-'+digest.slice(0,12)+'.zip';a.click();setTimeout(()=>URL.revokeObjectURL(url),2000);
  customStatus('Exported exact package revision; no trust or application state is included')
}));

function updateCustomApprovals(){
  $('custom-approve').disabled=customBusy||customDirty||!customSelected||!!customSelected.error||customSelected.trusted;
  $('custom-revoke').disabled=customBusy||customDirty||!customSelected?.trusted;
  $('custom-delete').disabled=customBusy||customDirty||!customSelected?.digest;
}
let pendingCustomReview=null;
const customApprovalRoute='/api/operator/custom-node-approval';
$('custom-approve').onclick=()=>customAction(async()=>{
  if(!customSelected||customDirty)return;
  const {package:pkg,digest}=customSelected;
  const result=await api(customApprovalRoute,{action:'review',package:pkg,digest});
  pendingCustomReview={package:pkg,digest,challenge:result.challenge};
  const review=result.review||result;
  $('custom-approval-files').textContent=pkg+' · '+(review.version||review.manifest?.version||'')+'\nSHA-256: '+digest+'\n\n'+JSON.stringify(review.review_files||[],null,2);
  $('custom-approval-dialog').showModal();
});
$('custom-approval-cancel').onclick=()=>{$('custom-approval-dialog').close();pendingCustomReview=null};
$('custom-approval-confirm').onclick=()=>customAction(async()=>{
  if(!pendingCustomReview)return;
  const review=pendingCustomReview;pendingCustomReview=null;$('custom-approval-dialog').close();
  try{await api(customApprovalRoute,{action:'approve',...review,reviewed:true});customStatus('Package revision approved');}
  finally{showCustomNode(await api('/api/custom-nodes?package='+encodeURIComponent(review.package)));window.NodeTorch?.refresh(true).catch(()=>{})}
});
$('custom-revoke').onclick=()=>customAction(async()=>{
  if(!customSelected?.trusted)return;
  const {package:pkg,digest}=customSelected;
  await api(customApprovalRoute,{action:'revoke',package:pkg,digest});
  showCustomNode(await api('/api/custom-nodes?package='+encodeURIComponent(pkg)));customStatus('Approval revoked');window.NodeTorch?.refresh(true).catch(()=>{});
});
let pendingCustomDelete=null;
$('custom-delete').onclick=()=>customAction(async()=>{
  if(!customSelected?.digest||customDirty)return;
  const {package:pkg,digest}=customSelected;
  const result=await api(customApprovalRoute,{action:'delete-preview',package:pkg,digest});
  pendingCustomDelete={package:pkg,digest,challenge:result.challenge};
  $('custom-delete-summary').textContent='Permanently remove '+pkg+' and its local execution approval?';
  const list=$('custom-delete-workflows');list.replaceChildren();
  for(const workflow of result.workflows||[]){const li=document.createElement('li');li.textContent=workflow.name+' — '+workflow.nodes.map(n=>n.label+' ('+n.id+')').join(', ');list.append(li)}
  if(!list.children.length){const li=document.createElement('li');li.textContent='No saved workflow references found.';list.append(li)}
  $('custom-delete-blockers').textContent=(result.blockers||[]).join(' · ');
  $('custom-delete-confirm').disabled=!!result.blockers?.length;
  $('custom-delete-dialog').showModal();
});
$('custom-delete-cancel').onclick=()=>{$('custom-delete-dialog').close();pendingCustomDelete=null};
$('custom-delete-confirm').onclick=()=>customAction(async()=>{
  if(!pendingCustomDelete)return;
  const reviewed=pendingCustomDelete;pendingCustomDelete=null;$('custom-delete-dialog').close();
  await api(customApprovalRoute,{action:'delete',...reviewed,confirmed:true});
  showCustomNode(null);customStatus('Deleted '+reviewed.package+'; saved workflows, data and models preserved.');
  window.NodeTorch?.refresh(true).catch(()=>{});
});
let attentionState={tabs:{},counts:{}},attentionBusy=false;
function attentionAction(row){
  if(row.tab==='agent'){setAgentDrawer(true);openAgentSession(row.target).catch(()=>{});return}
  page(row.tab);
  if(row.tab==='custom-nodes'&&customAllowDiscard())api('/api/custom-nodes?package='+encodeURIComponent(row.target)).then(showCustomNode).catch(e=>customStatus(e.message));
  else if(row.tab==='data'){showDataView(row.kind==='acquisition'?'jobs':'preparation');if(row.kind==='acquisition')api('/api/data/builder').then(r=>{renderCorpusBuilds(r.builds||[]);$('cb-jobs').value=row.target;renderCorpusBuilds(r.builds||[])}).catch(()=>{})}
  else if(row.tab==='settings')showSettingsView('providers');
  else if(row.tab==='inference'){setGalleryView('library');const panel=$('model-import-panel');if(panel)panel.open=true;loadModelImports().then(()=>{$('model-import-folder').value=row.target}).catch(()=>{});}
  else if(row.tab==='network'){boardView('local');$('radar-pending-list')?.scrollIntoView({block:'center'})}
  else if(row.tab==='graph'&&row.kind==='preflight')$('graph-preflight')?.click();
}
function attentionList(box,rows){
  if(!box)return;box.hidden=!rows.length;
  const fingerprint=JSON.stringify(rows);if(box.dataset.fingerprint===fingerprint)return;
  box.dataset.fingerprint=fingerprint;box.replaceChildren();if(!rows.length)return;
  const title=document.createElement('strong');title.textContent='Needs attention';box.append(title);
  for(const row of rows){const line=document.createElement('div');line.className='attention-row';const info=document.createElement('span');info.textContent=row.title+' · '+row.message;line.append(info);
    const go=document.createElement('button');go.type='button';go.className='subtle';go.textContent='Review';go.onclick=()=>attentionAction(row);line.append(go);
    if(row.dismissible){const dismiss=document.createElement('button');dismiss.type='button';dismiss.className='subtle';dismiss.textContent='Dismiss';dismiss.onclick=async()=>{try{attentionState=await api('/api/attention',{action:'dismiss',id:row.id});renderAttention()}catch(e){dismiss.title=e.message}};line.append(dismiss)}box.append(line);
  }
}
function renderAttention(tab=window.currentAttentionTab||'graph'){
  document.querySelectorAll('[data-attention-tab]').forEach(x=>{const n=attentionState.counts?.[x.dataset.attentionTab]||0;x.textContent=n;x.hidden=n===0;x.setAttribute('aria-label',n+' items need attention')});
  attentionList($('attention-panel'),attentionState.tabs?.[tab]||[]);attentionList($('agent-attention-list'),attentionState.tabs?.agent||[]);
}
async function refreshAttention(){if(attentionBusy)return;attentionBusy=true;try{attentionState=await api('/api/attention');renderAttention()}catch(e){attentionState={tabs:{},counts:{}};renderAttention()}finally{attentionBusy=false}}
window.renderOperatorAttention=renderAttention;window.refreshOperatorAttention=refreshAttention;
setInterval(()=>{if(!document.hidden)refreshAttention()},5000);refreshAttention();
