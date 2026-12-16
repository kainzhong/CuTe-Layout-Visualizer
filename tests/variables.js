// Global Variables drawer: real controller, in-memory browser APIs, and the
// existing CuTeDSL oracle for result extraction. No external DOM dependency.
'use strict';
const fs=require('fs');
const path=require('path');
const {loadVisualizer,ROOT}=require('./harness');
const V=loadVisualizer();
const cases=JSON.parse(fs.readFileSync(path.join(__dirname,'cases.json'),'utf8'));
const refs=JSON.parse(fs.readFileSync(path.join(__dirname,'reference.json'),'utf8'));
const results={pass:0,fail:0,failures:[]};
function check(label,condition) { if(condition) results.pass++; else {results.fail++;results.failures.push(label);} }
async function test(label,fn) {try{await fn();}catch(e){results.fail++;results.failures.push(`${label}: ${e.message}`);} }
const key=(feature,...inputs)=>`?key=${encodeURIComponent([feature,...inputs].join('-'))}`;
const same=(label,actual,expected)=>check(label,String(actual).replace(/\s+/g,'')===String(expected).replace(/\s+/g,''));

async function main() {
  Object.assign(V,{TextEncoder,TextDecoder,CompressionStream,DecompressionStream,Blob,atob,btoa});
  await test('compressed table round trip preserves all object types and Unicode names',async()=>{
    const tma=cases.tma_atom[0], gemm=cases.gemm[0];
    const inputs=[
      '(16,16):(1,16)','Sw<2,4,3> o (16,16):(16,1)',
      key('make_mma_atom','wg_f16bf16','half_t','float',16,24,'SMEM','K','K','half_t'),
      key('make_copy_atom','universal',32,'half_t'),
      key('make_tiled_mma',...V.GEMM_DEFAULT_MMA),
      key('make_tiled_copy','universal',32,'half_t','(4,2):(1,4)','(4,2)'),
      key('tv','2','(4,8):(8,1)','(2,2):(1,2)'),key('swizzle','(8,8):(1,8)','3,3,3'),
      key('make_tiled_tma_atom',tma.dtype,tma.gmem,tma.swizzle,tma.smem,tma.tiler),
      key('gemm',...gemm.mma,gemm.a,gemm.b,gemm.c,'same',0),
    ];
    const rows=inputs.map((input,i)=>({id:100+i,name:`变量 ${i} 🧮`,...V.variablesClipboardChoices(input)[0]}));
    const encoded=await V.variablesEncodeTable(rows), decoded=await V.variablesDecodeTable(encoded);
    check('share string is versioned and URL-safe',/^CVT1\.[A-Za-z0-9_-]+$/.test(encoded));
    same('all names, types and payloads round trip',JSON.stringify(decoded.map(({name,type,value})=>({name,type,value}))),JSON.stringify(rows.map(({name,type,value})=>({name,type,value}))));
    same('line-wrapped strings can be imported',JSON.stringify(await V.variablesDecodeTable(encoded.match(/.{1,40}/g).join('\n'))),JSON.stringify(decoded));
    same('empty table round trips',(await V.variablesDecodeTable(await V.variablesEncodeTable([]))).length,0);
    check('repeated table data benefits from compression',encoded.length<JSON.stringify(rows).length);
    const invalidPayload=raw=>'CVT1.'+require('zlib').gzipSync(Buffer.from(raw)).toString('base64url');
    for(const raw of ['bad','CVT2.abc',encoded.slice(0,encoded.length>>1),invalidPayload('null'),
      invalidPayload(JSON.stringify([['x','Layout','invalid']])),
      invalidPayload(JSON.stringify([['x','Layout','4:1'],['x','Layout','4:1']])),
      invalidPayload(' '.repeat(V.VARIABLES_SHARE_MAX_BYTES+1)),
    ]) {
      let rejected=false;try{await V.variablesDecodeTable(raw);}catch(_){rejected=true;}
      check('invalid/corrupt/oversized tables reject',rejected);
    }
  });
  await test('Composed Layout variables retain constructors and signed offsets',()=>{
    for (const c of cases.composed_layout) {
      const query=V.encodeKeyParam('composed_layout',c.base,c.offset,c.kind,c.inner);
      const row=V.variablesClipboardChoices(query)[0];
      check('composed result is a compound type',row.type==='Composed Layout');
      const parsed=V.variablesVisualization(row);
      same('all constructor fields survive',JSON.stringify(parsed.inputs),JSON.stringify([c.base,c.offset,c.kind,c.inner]));
      check('preview uses the real computation',V.variablesPreviewText(row).includes(V.clCompute(...parsed.inputs).text));
      same('variable evaluates to oracle',JSON.stringify(V.clCompute(...parsed.inputs).values),JSON.stringify(refs.composed_layout[c.id].values));
    }
  });
  await test('raw layouts and compound types',()=>{
    for (const text of ['(4,8):(1,4)','((2,2,2)):((1,2,4))','(4,5):(1@0,1@1)','():()']) {
      const [r]=V.variablesClipboardChoices(text);
      check('raw Layout type',r.type==='Layout'); same('raw layout copied without a URL',r.value,text);
    }
    for (const [url,type] of [
      [key('tv','2','(4,8):(8,1)','(2,2):(1,2)'),'TV Layout'],
      [key('swizzle','(8,8):(1,8)','3,3,3'),'Swizzle'],
      [key('make_mma_atom','f16bf16','half_t','float',16),'MMAAtom'],
      [key('make_copy_atom','ldmatrix',128,'half_t',4,0),'CopyAtom'],
      [key('make_tiled_mma','f16bf16','half_t','float',16,'(2,2,1)','na'),'TiledMMA'],
      [key('make_tiled_copy','universal',32,'half_t','(4,2):(1,4)','(4,2)'),'TiledCopy'],
      [key('make_tiled_copy_tv','universal',32,'half_t','(4,1):(1,0)','(1,2):(0,1)'),'TiledCopy'],
      [key('make_tiled_copy','ldmatrix',128,'half_t','((4,8),((2,2,2),(1,1))):((32,1),((16,8,128),(0,0)))','(16,16)',4,0),'TiledCopy'],
      [key('make_tmem_copy','tmem_ld32x32b',8,'float','(128,32):(65536,1)'),'TiledCopy'],
    ]) {
      const [r]=V.variablesClipboardChoices(url);
      check(`type ${type}`,r.type===type);check('compound payload is a usable encoding URL',V.parsePastedKeyParam(r.value).feature===V.parsePastedKeyParam(url).feature);
    }
    // A TMEM TiledCopy previews with its own CuTeDSL-checked layouts.
    const tmem=V.variablesClipboardChoices(key('make_tmem_copy','tmem_ld16x256b',1,'float','(128,32):(65536,1)'))[0];
    check('make_tmem_copy preview shows the tiled layout',
          V.variablesPreviewText(tmem).includes(refs.tmem_copy['tmc-Ld16x256b-x1-f32'].tv.str));
  });
  await test('layout result extraction vs committed CuTeDSL oracle',()=>{
    for(const c of cases.index) same(`Index/${c.id}`,V.variablesClipboardChoices(key('index',c.a,c.index))[0].value,refs.index[c.id].layout.str);
    for(const c of cases.make_fragment_abc.filter(c=>!c.slice)) {
      const value=V.variablesClipboardChoices(key('make_fragment_abc',c.which,c.op,c.ab||'na',c.acc||'na',c.k,c.partition))[0];
      check('fragment is Layout',value.type==='Layout');same(`fragment/${c.id}`,value.value,refs.make_fragment_abc[c.id].str);
    }
    // A Shape registers as CuTe reads it, make_layout(shape): the oracle shape, column-major.
    for(const c of cases.partition_shape_abc.filter(c=>!c.expect_error)) {
      const value=V.variablesClipboardChoices(key('partition_shape_abc',c.which,c.op,c.ab||'na',c.acc||'na',c.k,c.atom_layout,c.perm||'na',c.shape))[0];
      const want=V.parseLayout(refs.partition_shape_abc[c.id].shape);
      check('partition shape is Layout',value.type==='Layout');
      same(`partition_shape/${c.id}`,value.value,V.formatLayoutStr(want.shape,want.stride));
    }
    for(const c of cases.retile) {
      const ref=refs.retile[c.id];
      same(`retile/${c.id}`,V.variablesClipboardChoices(key('retile',c.tv,`(${c.tile})`,ref.atom_values,c.dtype,c.input,0))[0].value,ref.str);
    }
    for(const c of cases.partition_abc) {
      const choice=V.variablesClipboardChoices(key('partition_abc',c.which,c.op,c.ab,c.acc,c.k,c.atom_layout,c.perm||'na',0,c.tensor))[0];
      same(`partition_abc/${c.id}`,choice.value,refs.partition_abc[c.id].layout.str);
    }
    for(const c of cases.partition_sd.filter(c=>c.copy_url)) {
      const nested=encodeURIComponent(c.copy_url).replace(/-/g,'%2D');
      same(`partition_sd/${c.id}`,V.variablesClipboardChoices(key('partition_sd','url',c.side,nested,0,c.tensor))[0].value,refs.partition_sd[c.id].layout.str);
    }
    for(const c of cases.local_tile) {
      same(`local_tile/${c.id}`,V.variablesClipboardChoices(key('local_tile',c.a,c.tiler,c.coord,c.proj||''))[0].value,(refs.local_tile[c.id].layout || refs.local_tile[c.id]).str);
    }
  });
  await test('SMEM utility results preserve composed layout and Swizzled Layout type',()=>{
    for(const c of cases.smem_layout) {
      const row=V.variablesClipboardChoices(key(`make_smem_layout_${c.kind}`,c.arch,c.layout_enum,c.tiler,c.dtype,c.stages,...(c.kind==='epi'?[c.target||'',c.order||'']:[])))[0];
      check('utility return type is Swizzled Layout',row.type==='Swizzled Layout');
      const sw=refs.smem_layout[c.id].swizzle.replace(/^S</,'Sw<');
      same('utility copied result matches CuTeDSL',row.value,`${sw} o ${refs.smem_layout[c.id].layout.str}`);
      const again=V.variablesClipboardChoices(row.value)[0];
      check('raw composed text retains type',again.type==='Swizzled Layout'&&again.value===row.value);
      check('composed variable can visualize',V.variablesVisualization(row).feature==='swizzle');
      check('composed preview preserves layout and swizzle',V.variablesPreviewText(row)===row.value);
    }
  });
  await test('inverse variables offer the oracle left and right inverses',()=>{
    for (const c of cases.layout_ops.filter(c=>c.op==='left_inverse' || c.op==='right_inverse')) {
      const rows=V.variablesClipboardChoices(V.encodeKeyParam('inverse',c.a)), ref=refs.layout_ops[c.id];
      const row=rows.find(r=>r.label===c.op);
      check(`inverse variables are Layouts: ${c.id}`,rows.every(r=>r.type==='Layout'));
      if (ref.error) check(`no left_inverse variable when CuTe raises: ${c.id}`,!row && rows.length===1);
      else same(`inverse variable matches oracle: ${c.id}`,row && row.value,ref.str);
    }
  });
  await test('domain_offset variables retain shifted tensor iterators',()=>{
    for(const c of cases.domain_offset) {
      const url=V.encodeKeyParam('domain_offset',c.tensor,c.coord), row=V.variablesClipboardChoices(url)[0];
      const r=V.domainOffsetCompute(c.tensor,c.coord);
      check('domain_offset result keeps Layout type',row.type==='Layout');
      same('shifted tensor copies layout and iterator',row.value,r.tensorText);
      const raw=V.variablesClipboardChoices(row.value)[0];
      same('raw tensor import preserves iterator',raw.value,row.value);
      const decoded=V.variablesVisualization(row);
      check('tensor variable reopens domain_offset',decoded.feature==='domain_offset');
      const reopened=V.domainOffsetCompute(...decoded.inputs);
      same('reopened tensor preserves iterator',JSON.stringify(reopened.shifted),JSON.stringify(refs.domain_offset[c.id].shifted));
    }
  });
  await test('multiple results have explicit choices',()=>{
    const z=V.variablesClipboardChoices(key('zipped_divide','(8,8):(1,8)','(2,2)'));
    check('zipped variants are separate Layout choices',z.length===3&&z.every(x=>x.type==='Layout'));
    const c=cases.tma_atom[0];
    const tma=V.variablesClipboardChoices(key('make_tiled_tma_atom',c.dtype,c.gmem,c.swizzle,c.smem,c.tiler));
    check('TMA atom and coordinate layout can be registered separately',tma.length===2&&tma[0].type==='CopyAtom (TMA)'&&tma[1].type==='Layout');
    for (const c of cases.tma_partition.slice(0,3)) {
      const r=refs.tma_partition[c.id];
      const out=V.variablesClipboardChoices(key('tma_partition',r.num_val,c.dtype,c.swizzle,r.smem_grouped.replace(/^S</,'Sw<').replace(/o/g,' o '),r.gmem_grouped));
      check('TMA partitions preserve memory layout types',out.length===2&&['Layout','Swizzled Layout'].includes(out[0].type)&&out[1].type==='Layout');
      same('TMA GMEM partition matches CuTeDSL',out[1].value,r.tAgA);
    }
  });

  await test('gemm has no returned variable layout',()=>{
    const c=cases.gemm[0];
    const url=key('gemm',...c.mma,c.a,c.b,c.c,'same',0);
    const rows=V.variablesClipboardChoices(url), row=rows[0];
    check('gemm type is None',rows.length===1&&row.type==='None');
    check('gemm preserves its invocation URL instead of extracting C',V.parsePastedKeyParam(row.value).feature==='gemm');
    check('gemm preview explains in-place output',V.variablesPreviewText(row).startsWith('Return type: None (gemm writes into D).'));
    check('gemm can still reopen the invocation',V.variablesVisualization(row).feature==='gemm');
  });
  await test('previews and TV import preserve exact mappings',()=>{
    const urls=[key('make_mma_atom','f16bf16','half_t','float',16),key('make_copy_atom','ldmatrix',128,'half_t',4,0),key('make_copy_atom','universal',32,'half_t',1,0),key('make_tiled_mma','f16bf16','half_t','float',16,'(2,2,1)','na'),key('make_tiled_copy','universal',32,'half_t','(4,2):(1,4)','(4,2)'),key('tv','2','(4,8):(8,1)','(2,2):(1,2)'),key('swizzle','(8,8):(1,8)','3,3,3')];
    for(const url of urls) {
      const row=V.variablesClipboardChoices(url)[0];
      const preview=V.variablesPreviewText(row);
      check(`${row.type} preview is text`,preview.length>20&&!preview.includes('<div'));
      check(`${row.type} visualization round trip`,V.variablesVisualization(row).feature===V.parsePastedKeyParam(url).feature);
    }
    const original=key('tv','2','(4,8):(8,1)','(2,2):(1,2)');
    const source=V.mtvDecodeThrVal(original);
    check('TV method 2 preserves original thr/val',source.thr==='(4,8):(8,1)'&&source.val==='(2,2):(1,2)');
    const direct=key('tv','1',V.formatLayoutStr(source.tv.shape,source.tv.stride),'(8,16)');
    const decoded=V.mtvDecodeThrVal(direct), rebuilt=V.make_layout_tv(V.variablesParseLayout(decoded.thr),V.variablesParseLayout(decoded.val));
    for(let t=0;t<32;t++)for(let v=0;v<4;v++)check('primitive TV factorization is pointwise exact',source.tv.call([t,v])===rebuilt.layout_tv.call([t,v]));
    let rejected=false;try{V.mtvDecodeThrVal(key('tv','1','(4,2):(0,1)','(4,2)'));}catch(_){rejected=true;}
    check('unrepresentable TV rejects instead of substituting a mapping',rejected);
    const sw=V.variablesVisualization({type:'Layout',value:'Sw<3,3,3> o (8,8):(1,8)'});
    check('composed Layout routes to a valid Swizzle visualization',!!V.swParse(sw.inputs[1]));
  });

  const html=fs.readFileSync(path.join(ROOT,'index.html'),'utf8');
  const nodes=new Map(), storage=new Map(), listeners={};
  let clipboard='', copied='', denied=false, quota=false, promptValue;
  function el(tag='div') {
    const classes=new Set();
    return {tagName:tag.toUpperCase(),children:[],listeners:{},dataset:{},value:'',textContent:'',hidden:false,disabled:false,
      classList:{toggle(c,on){if(on===undefined)on=!classes.has(c);on?classes.add(c):classes.delete(c);},contains:c=>classes.has(c)},
      appendChild(child){this.children.push(child);return child;},replaceChildren(...children){this.children=children;},
      addEventListener(type,fn){(this.listeners[type]||=([])).push(fn);},
      setAttribute(k,v){this[k]=v;},getAttribute(k){return this[k];},focus(){doc.activeElement=this;},select(){},
      fire(type,event={}){for(const fn of this.listeners[type]||[])fn({preventDefault(){},...event});}};
  }
  for(const m of html.matchAll(/<[^>]+\bid="([^"]+)"[^>]*>/g)) {const node=el();node.hidden=/\bhidden\b/.test(m[0]);nodes.set(m[1],node);}
  const doc={getElementById(id){if(!nodes.has(id))throw new Error(`undeclared ID ${id}`);return nodes.get(id);},createElement:el,
    addEventListener(type,fn){(listeners[type]||=([])).push(fn);},activeElement:null};
  V.document=doc;
  V.localStorage={getItem:k=>storage.get(k)||null,setItem(k,v){if(quota)throw new Error('quota');storage.set(k,v);}};
  V.navigator.clipboard={async readText(){return clipboard;},async writeText(text){if(denied)throw new Error('denied');copied=text;}};
  V.prompt=(message,value)=>{promptValue=value;return null;};
  const node=id=>doc.getElementById(id);
  const load=async(name,value)=>{node('variables-name').value=name;clipboard=value;await V.variablesLoadPasteboard();};
  const tick=()=>new Promise(resolve=>setImmediate(resolve));
  await test('initialization, open and close',()=>{
    V.initializeVariables();V.initializeVariables();
    check('panel starts closed',node('variables-panel').hidden);
    node('variables-toggle').fire('click');
    check('header button opens the right drawer',!node('variables-panel').hidden&&node('variables-toggle')['aria-expanded']==='true');
    check('name receives focus',doc.activeElement===node('variables-name'));
    for(const fn of listeners.keydown||[])fn({key:'Escape'});
    check('Escape closes drawer',node('variables-panel').hidden&&doc.activeElement===node('variables-toggle'));
    node('variables-toggle').fire('click');node('variables-close').fire('click');check('Close button works',node('variables-panel').hidden);
  });
  await test('load, copy and row actions',async()=>{
    await load('tCrA','((2,2,2),4,2):((1,2,4),16,8)');
    check('new row has Name / Layout / actions',node('variables-rows').children[0].children[0].textContent==='tCrA'&&node('variables-rows').children[0].children[1].textContent==='Layout');
    node('variables-rows').children[0].children[2].children[0].fire('click');await tick();
    same('Layout copy is plain shape:stride',copied,'((2,2,2),4,2):((1,2,4),16,8)');
    await load('mma',key('make_tiled_mma',...V.GEMM_DEFAULT_MMA));
    const row=V.variablesState.records.find(x=>x.name==='mma');await V.variablesCopy(row.id);
    check('TiledMMA copy decodes through existing API',V.mtmDecodeConstructor(V.parsePastedKeyParam(copied).inputs).tiled.warps===4);
    await load('mma','(2,2):(1,2)');check('duplicate names do not overwrite',V.variablesState.records.length===2&&node('variables-status').classList.contains('is-error'));
    const first=node('variables-rows').children[0];first.children[2].children[1].fire('click');
    const edit=node('variables-rows').children[0];edit.children[0].children[0].value='rA';edit.children[2].children[0].fire('click');
    check('Rename updates the named variable',V.variablesState.records[0].name==='rA');
    let rejected=false;try{V.variablesRename(row.id,'rA');}catch(_){rejected=true;}check('Rename rejects duplicate names',rejected);
    node('variables-rows').children[0].children[2].children[2].fire('click');check('Delete removes row and updates count',V.variablesState.records.length===1&&node('variables-count').textContent==='1');
  });
  await test('Visualize and Preview buttons',()=>{
    const row=V.variablesState.records[0];
    let applied, title;
    V.addOuterTab=()=> 'newtab';V.applyKeyParam=(id,p)=>{applied={id,p};};V.setOuterTabName=(id,name)=>{title=name;};
    const actions=node('variables-rows').children[0].children[2];
    actions.children[3].fire('click');
    check('Visualize opens a new app tab and populates it',applied.id==='newtab'&&applied.p.feature===V.variablesVisualization(row).feature&&title===row.name);
    check('Visualize closes the drawer',node('variables-panel').hidden);
    actions.children[4].children[0].fire('click');
    let anchor=node('variables-rows').children[0].children[2].children[4];
    check('Preview appears under its button with result text',anchor.children[1].children[0].textContent===V.variablesPreviewText(row));
    anchor.children[1].children[1].fire('click');
    anchor=node('variables-rows').children[0].children[2].children[4];
    check('Close preview removes popup',anchor.children.length===1);
  });
  await test('None type persists and copies the invocation URL',async()=>{
    const c=cases.gemm[0], before=V.variablesState.records.slice();
    await load('gemm_call',key('gemm',...c.mma,c.a,c.b,c.c,'same',0));
    const row=V.variablesState.records.at(-1);
    check('gemm row shows None',node('variables-rows').children.at(-1).children[1].textContent==='None');
    await V.variablesCopy(row.id);
    check('None copies the invocation URL',copied===row.value);
    V.variablesRestore();
    check('None type survives reload',V.variablesState.records.at(-1).type==='None');
    V.variablesState.records=before;V.variablesPersist();V.variablesRender();
  });
  await test('multiple outputs, malformed input and cancellation',async()=>{
    await load('parts',key('zipped_divide','(8,8):(1,8)','(2,2)'));
    check('ambiguous output needs a choice',!node('variables-output-group').hidden&&V.variablesState.records.length===1);
    node('variables-output').value='1';node('variables-add-output').fire('click');
    check('chosen layout registers as Layout',V.variablesState.records[1].type==='Layout'&&node('variables-output-group').hidden);
    const count=V.variablesState.records.length;
    await load('bad','not a layout');check('malformed paste adds no row',V.variablesState.records.length===count&&node('variables-status').classList.contains('is-error'));
    const realRead=V.readPasteboardText;V.readPasteboardText=async()=>null;
    await V.variablesLoadPasteboard();V.readPasteboardText=realRead;
    check('cancelled paste adds nothing and resets button',V.variablesState.records.length===count&&!node('variables-load').disabled);
  });
  await test('persistence, safe text, blocked browser APIs',async()=>{
    await load('<img src=x onerror=alert(1)>','((2,2,2)):((1,2,4))');
    const last=node('variables-rows').children.at(-1).children[0];
    check('names are plain text, not HTML',last.textContent==='<img src=x onerror=alert(1)>'&&last.children.length===0);
    const before=JSON.stringify(V.variablesState.records);V.variablesState.records=[];V.variablesRestore();
    check('reload restores names, types and payloads',JSON.stringify(V.variablesState.records)===before);
    denied=true;await V.variablesCopy(V.variablesState.records[0].id);denied=false;
    check('clipboard denial has a copyable fallback',promptValue===V.variablesState.records[0].value);
    quota=true;await load('session_only','(4,4):(1,4)');quota=false;
    check('storage denial keeps the variable in memory',V.variablesState.records.some(x=>x.name==='session_only')&&node('variables-status').textContent.includes('session'));
    storage.set(V.VARIABLES_STORAGE_KEY,'{broken');V.variablesRestore();check('corrupt storage does not crash',V.variablesState.storageWarning.length>0);
  });
  await test('table export/import uses clipboard, merges conflicts and leaves invalid imports untouched',async()=>{
    V.variablesState.records=[];
    await load('shared_layout','(4,4):(1,4)');
    await V.variablesExportTable();
    const exported=copied, original=JSON.stringify(V.variablesState.records);
    check('export reports actual encoded character count',node('variables-status').textContent.includes(exported.length.toLocaleString()+' characters'));
    clipboard=exported;await V.variablesImportTable();
    check('reimport skips identical variables',JSON.stringify(V.variablesState.records)===original&&node('variables-status').textContent.includes('already present'));
    V.variablesState.records=[];
    await load('shared_layout','(8,8):(1,8)');
    clipboard=exported;await V.variablesImportTable();
    check('name conflicts preserve both variables',V.variablesState.records.length===2&&V.variablesState.records[1].name==='shared_layout (2)'&&V.variablesState.records[1].value==='(4,4):(1,4)');
    const merged=JSON.stringify(V.variablesState.records);
    clipboard=exported;await V.variablesImportTable();
    check('reimport also skips previously renamed conflicts',JSON.stringify(V.variablesState.records)===merged);
    V.variablesRestore();check('imported table is persisted',JSON.stringify(V.variablesState.records)===merged);
    clipboard=exported.slice(0,20);await V.variablesImportTable();
    check('failed import is atomic',JSON.stringify(V.variablesState.records)===merged&&node('variables-status').classList.contains('is-error'));
    denied=true;await V.variablesExportTable();denied=false;
    check('export clipboard denial offers a copyable string',String(promptValue).startsWith('CVT1.'));
    check('table action buttons recover after completion',!node('variables-export-table').disabled&&!node('variables-import-table').disabled);
  });
  await test('Integer variables: register, update, actions, layout use, persistence and sharing',async()=>{
    V.variablesState.records=[];V.variablesRender();
    const register=(name,value)=>{node('variables-name').value=name;node('variables-integer-value').value=value;node('variables-integer-register').fire('click');};
    register('M','4');
    const row=V.variablesState.records[0];
    check('Register adds an Integer row',row&&row.name==='M'&&row.type==='Integer'&&row.value==='4');
    check('Integer row shows type Integer and its value',node('variables-rows').children[0].children[1].textContent==='Integer'&&node('variables-rows').children[0].children[0].children[0].textContent===' = 4');
    same('Integer actions are only Copy, Rename and Delete',node('variables-rows').children[0].children[2].children.map(b=>b.textContent).join('|'),'CopytoPasteboard|Rename|Delete');
    check('Register clears the name and value',node('variables-name').value===''&&node('variables-integer-value').value==='');
    node('variables-integer-value').value='16';node('variables-integer-value').fire('keydown',{key:'Enter'});
    check('Enter in the value box registers (here: rejects an empty name)',V.variablesState.records.length===1&&node('variables-status').classList.contains('is-error'));
    for (const [name,value] of [['M2','8'],['tile k','8'],['o','8'],['None','8'],['K','1.5'],['K','x'],['K',String(2**60)]]) {
      const before=JSON.stringify(V.variablesState.records);register(name,value);
      check(`invalid Integer ${name}=${value} is rejected`,JSON.stringify(V.variablesState.records)===before&&node('variables-status').classList.contains('is-error'));
    }
    register('N_k','-2');register('N_k','+8');
    check('registering an existing Integer name updates its value',V.variablesState.records.length===2&&V.variablesState.records[1].value==='8'&&node('variables-status').textContent.includes('Render again'));
    await load('L','(2,2):(1,2)');
    const count=V.variablesState.records.length;register('L','3');
    check('an Integer cannot replace a variable of another type',V.variablesState.records.length===count&&V.variablesState.records.at(-1).type==='Layout');
    // Parsing: every layout parser resolves the names at parse time.
    const p=V.parseLayout('(M,N_k):(1,M)');
    same('parseLayout substitutes Integers',JSON.stringify([p.shape,p.stride]),'[[4,8],[1,4]]');
    same('negated names and basis scales resolve',JSON.stringify(V.parseLayout('(M,N_k):(-M,M@1)',{basis:true}).stride),JSON.stringify([-4,{basis:true,k:4,axis:1}]));
    same('exact parser and tuple parsers resolve',V.formatLayoutStr(...Object.values(V.parseExactLayoutInput('(M,(2,N_k)):(1,(M,N_k))'))),'(4,(2,8)):(1,(4,8))');
    let error='';try{V.parseLayout('(M,Q):(1,M)');}catch(e){error=e.message;}
    check('an unknown name is reported by name',/Unknown variable "Q"/.test(error));
    error='';try{V.parseExactLayoutInput('(Q,4)');}catch(e){error=e.message;}
    check('regex-checked parsers report unknown names too',/Unknown variable "Q"/.test(error));
    same('composition and Sw<> syntax words are untouched',V.tmaParseSmemField('Sw<3,4,3> o (M,8):(8,1)').layoutStr,'(M,8):(8,1)');
    // A registered Layout is a snapshot; an object URL stays symbolic.
    await load('snap','(M,N_k):(1,M)');
    same('a Layout variable stores resolved values',V.variablesState.records.at(-1).value,'(4,8):(1,4)');
    const mtcUrl=key('make_tiled_copy','universal',32,'half_t','(4,M):(M,1)','(4,M)');
    await load('copy',mtcUrl);
    check('an object URL keeps Integer names',V.variablesState.records.at(-1).type==='TiledCopy'&&V.parsePastedKeyParam(V.variablesState.records.at(-1).value).inputs.includes('(4,M):(M,1)'));
    // Rename / copy.
    const m=V.variablesState.records.find(x=>x.name==='M');
    let rejected=false;try{V.variablesRename(m.id,'M 2');}catch(_){rejected=true;}
    check('Integer rename keeps the letters/underscores rule',rejected&&m.name==='M');
    await V.variablesCopy(m.id);same('Copy to Pasteboard copies the value',copied,'4');
    // Persistence: an Integer listed after the row that uses it still resolves.
    const ordered=V.variablesState.records.slice().reverse();
    storage.set(V.VARIABLES_STORAGE_KEY,JSON.stringify({version:1,records:ordered}));
    V.variablesState.records=[];V.variablesState.storageWarning='';V.variablesRestore();
    check('restore validates rows against Integers saved later in the table',V.variablesState.records.length===ordered.length&&!V.variablesState.storageWarning);
    // Deleting an Integer an object URL names must not lose the table on reload.
    V.variablesDelete(V.variablesState.records.find(x=>x.name==='M').id);
    V.variablesState.records=[];V.variablesRestore();
    check('restore keeps an object whose Integer was deleted',V.variablesState.records.some(x=>x.name==='copy')&&!V.variablesState.storageWarning);
    check('…and a stale object reports the missing name when used',(()=>{try{V.variablesClipboardChoices(V.variablesState.records.find(x=>x.name==='copy').value);return false;}catch(e){return /Unknown variable "M"/.test(e.message);}})());
    // Sharing: Integers travel with the table and keep valid names on conflict.
    register('M','4');
    const encoded=await V.variablesEncodeTable(V.variablesState.records);
    const decoded=await V.variablesDecodeTable(encoded);
    same('table round trip keeps Integer rows',JSON.stringify(decoded.filter(x=>x.type==='Integer').map(x=>[x.name,x.value])),JSON.stringify(V.variablesState.records.filter(x=>x.type==='Integer').map(x=>[x.name,x.value])));
    V.variablesState.records=[{id:1,name:'M',type:'Integer',value:'99'}];
    const {renamed}=V.variablesMergeTable(decoded);
    check('a conflicting Integer is renamed with an underscore',renamed>=1&&V.variablesState.records.some(x=>x.name==='M_'&&x.value==='4'));
    const copyValue=V.variablesClipboardChoices(mtcUrl)[0].value;
    V.variablesState.records=[];
    check('imported object URLs validate against imported Integers',(await V.variablesDecodeTable(await V.variablesEncodeTable([{name:'copy',type:'TiledCopy',value:copyValue},{name:'M',type:'Integer',value:'4'}]))).length===2);
    const bad=n=>'CVT1.'+require('zlib').gzipSync(Buffer.from(JSON.stringify([[n,'Integer','4']]))).toString('base64url');
    for (const n of ['M 2','none']) {let r=false;try{await V.variablesDecodeTable(bad(n));}catch(_){r=true;}check(`import rejects Integer name ${n}`,r);}
    V.variablesState.records=[];V.variablesPersist();V.variablesRender();
  });
  check('header says Show Variable Table',html.includes('>Show Variable Table <span'));
  check('header integration initializes library before restoring tabs',html.includes('src="variables.js"')&&html.includes('src="session.js"')&&html.indexOf('initializeVariables();')<html.indexOf('initializeTabSession();'));
  const css=fs.readFileSync(path.join(ROOT,'style.css'),'utf8');check('right drawer respects hidden and mobile sizing',css.includes('.variables-panel[hidden]')&&css.includes('width: min(560px, 100vw)'));
  return results;
}
module.exports = {runVariablesTests:main};
if (require.main === module) main().then(r => {
  for (const failure of r.failures) console.log(`FAIL ${failure}`);
  console.log(`${r.fail ? 'FAIL' : 'PASS'} ${r.pass}/${r.pass+r.fail} Variables checks`);
  process.exitCode = r.fail ? 1 : 0;
}).catch(e => { console.error(e); process.exitCode=1; });
