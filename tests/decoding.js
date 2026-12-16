// Pure JS integration tests: the production URL encoder -> consumer decoders
// -> API computations. No controls, clipboard, rendering, DOM shim, or GPU.
'use strict';
const {parseExact, evalAll, fmt}=require('./harness');
const cases=require('./cases.json');
const refs=require('./reference.json');

function runDecodingTests(V, T) {
  const {check,guard}=T;
  const json=x=>JSON.stringify(x);
  const layout=s=>parseExact(V,s);
  const exported=(feature,...args)=>'https://example.test/index.html'+V.encodeKeyParam(feature,...args);
  const decoded=url=>V.parsePastedKeyParam(url);
  const equalLayout=(id,actual,expected)=>{
    check(id,'layout',fmt(V,actual),expected.str);
    check(id,'size',actual.size(),expected.size);
    check(id,'cosize',actual.cosize(),expected.cosize);
    check(id,'every domain point',json(evalAll(V,actual,actual.size())),json(expected.eval));
  };
  const rejects=(id,fn)=>guard(id,()=>{
    let threw=false;try{fn();}catch(_){threw=true;}
    check(id,'rejects invalid input',threw,true);
  });

  // Enforce the test boundary: accidentally calling an importer that renders,
  // reads controls, or touches browser APIs must fail, even under the harness.
  const browserKeys=['document','navigator','localStorage'];
  const saved=browserKeys.map(k=>[k,Object.getOwnPropertyDescriptor(V,k)]);
  try {
    for(const k of browserKeys) Object.defineProperty(V,k,{configurable:true,get(){throw new Error(`${k} used by pure decoding test`);}});

    guard('export URL envelopes',()=>{
      const args=['f16bf16','half_t','float','16','(2, 2, 1)','(32, 32, 16)'];
      const query=V.encodeKeyParam('make_tiled_mma',...args);
      for(const text of [query,query.slice(1),'https://example.test/index.html'+query,'file:///Users/test/CuTe Layout/index.html'+query,'  '+query+'#ignored  ']) {
        const p=decoded(text);
        check('export URL envelopes','feature',p.feature,'make_tiled_mma');
        check('export URL envelopes','exact input strings',json(p.inputs),json(args));
      }
      const a='(8, 16):(1, 8)', b='2:1\n4:1';
      check('multiline input','lossless export/decode',json(decoded(exported('logical_divide',a,b)).inputs),json([a,b]));
    });

    for (const op of ['wg_f16bf16','wg_fp8','wg_int8']) guard(`WGMMA typed clipboard/${op}`,()=>{
      const c=cases.warpgroup_mma_atom.find(c=>c.op===op && c.n===24);
      const inputs=[c.op,c.ab_dtype,c.acc_dtype,String(c.k),String(c.n),c.a_src,c.a_major,c.b_major,c.b_dtype];
      const url=exported('make_mma_atom',...inputs);
      const parsed=decoded(url);
      check(op,'complete constructor survives URL',json(parsed.inputs),json(inputs));
      const atom=V.mmaDecodeAtomInputs(parsed.inputs).atom;
      const ref=refs.warpgroup_mma_atom[c.id];
      equalLayout(op+'/C',new V.Layout(atom.C.shape,atom.C.stride),refs.warpgroup_mma_atom._layouts[ref.C]);
      const choice=V.variablesClipboardChoices(url)[0];
      check(op,'typed clipboard classification',choice.type,'MMAAtom');
      check(op,'typed clipboard copies URL',choice.value,url);
      check(op,'preview uses decoded traits',V.variablesPreviewText(choice).includes(atom.C.str),true);
      rejects(op+'/TiledMMA without the WGMMA tail is incomplete',()=>V.mtmDecodeConstructor([...inputs.slice(0,4),'(1,1,1)','na']));
    });
    for (const tail of [[],['64'],['64','SMEM','K','K','half_t','extra']])
      rejects('WGMMA rejects incomplete or extra fields/'+tail.length,()=>V.mmaDecodeAtomInputs(['wg_f16bf16','half_t','float','16',...tail]));

    for (const id of ['bf16_major_n','mixed_fp8_register','mixed_int8']) guard(`WGMMA atom -> TiledMMA -> typed clipboard/${id}`,()=>{
      const c=cases.warpgroup_tiled_mma.find(c=>c.id===id);
      const atomInputs=[c.op,c.ab_dtype,c.acc_dtype,String(c.k),String(c.n),c.a_src,c.a_major,c.b_major,c.b_dtype];
      const atom=decoded(exported('make_mma_atom',...atomInputs)).inputs;
      const inputs=[...atom.slice(0,4),c.atom_layout,c.perm||'na',...atom.slice(4)];
      const url=exported('make_tiled_mma',...inputs);
      const parsed=decoded(url), mma=V.mtmDecodeConstructor(parsed.inputs);
      check(id,'all constructor parameters survive',json(parsed.inputs),json(inputs));
      check(id,'tile matches CuTeDSL',json(mma.tiled.tileMNK),json(refs.warpgroup_tiled_mma[id].tile_mnk));
      check(id,'thread layout matches CuTeDSL',fmt(V,mma.tiled.thrVmnk),refs.warpgroup_tiled_mma[id].thr_layout_vmnk);
      const choice=V.variablesClipboardChoices(url)[0];
      check(id,'typed clipboard classification',choice.type,'TiledMMA');
      check(id,'typed clipboard preserves URL',choice.value,url);
      check(id,'preview includes actual Op',V.variablesPreviewText(choice).includes(mma.atom.op.label),true);
      // Every MMA consumer decodes the constructor from its own URL position.
      const head=parsed.inputs.slice(0,6), tail=parsed.inputs.slice(6);
      for (const [feature,consumer,back] of [
        ['partition_abc',['A',...head,'0','(128,64)','na',...tail],a=>V.mtmJoinConstructor(a.slice(1,7),a.slice(10))],
        ['partition_shape_abc',['A',...head,'(128,64)',...tail],a=>V.mtmJoinConstructor(a.slice(1,7),a.slice(8))],
        ['gemm',[...head,'a','b','c','same','0','mk_nk_mn',...tail],a=>V.gemmConstructorFromURL(a)],
        ['make_tiled_copy_ab',['A',...head,'ldmatrix','4','0','16','warp','na','src_dst',...tail],a=>V.mcabConstructorFromURL(a)],
      ]) {
        const round=decoded(exported(feature,...consumer)).inputs;
        check(id,feature+' carries the complete TiledMMA',json(back(round)),json(parsed.inputs));
      }
    });

    // The atom exported by one API becomes a tiled constructor, whose exported
    // object is consumed by partition_A/B/C and make_fragment_A/B/C.
    for(const c of cases.partition_abc) guard(`MMAAtom -> TiledMMA -> partition_${c.which} -> fragment/${c.id}`,()=>{
      const atomURL=exported('make_mma_atom',c.op,c.ab||'na',c.acc||'na',c.k);
      const ap=decoded(atomURL), atom=V.mmaDecodeAtomInputs(ap.inputs).atom;
      const mmaURL=exported('make_tiled_mma',...ap.inputs,c.atom_layout,c.perm||'na');
      const mma=V.mtmDecodeConstructor(decoded(mmaURL).inputs);
      check(c.id,'atom shape survives constructor handoff',json(mma.atom.shapeMNK),json(atom.shapeMNK));
      const partition=V.pabcComputePartition(mma.atom,mma.atomLayout,mma.perm,c.which,layout(c.tensor),0).partition;
      equalLayout(c.id,partition,refs.partition_abc[c.id].layout);
      const partURL=exported('partition_abc',c.which,...decoded(mmaURL).inputs,0,c.tensor);
      const raw=V.variablesClipboardChoices(partURL)[0];
      check(c.id,'partition clipboard type',raw.type,'Layout');
      equalLayout(c.id+'/raw partition consumer',layout(raw.value),refs.partition_abc[c.id].layout);
      const fragment=V.mfragCompute(layout(raw.value),c.which,[c.op,c.ab||'na',c.acc||'na',String(c.k)]).fragment;
      equalLayout(c.id+'/fragment',fragment,refs.partition_abc[c.id].fragment);
      const fragURL=exported('make_fragment_abc',c.which,c.op,c.ab||'na',c.acc||'na',c.k,raw.value,0);
      equalLayout(c.id+'/fragment URL consumer',layout(V.variablesClipboardChoices(fragURL)[0].value),refs.partition_abc[c.id].fragment);
    });

    // Both typed constructors feed make_tiled_copy_A/B/C. Check the distinct SRC
    // and DST maps, so losing ldmatrix transpose/x1/x2/x4 cannot pass unnoticed.
    // FP8 entries in the math corpus have no standalone CopyAtom picker dtype;
    // only test atom exports the UI can produce. FP8 TiledCopy decoding remains
    // covered below by the partition corpus.
    // C copies the accumulator; its N-and-K-split TiledCopy is refused (see run.js).
    const copyDtype=c=>c.copy_dtype||(c.operand==='C'?c.acc_dtype:c.ab_dtype);
    const nkSplitC=c=>{const [,n,k]=c.atom_layout.split(':')[0].match(/\d+/g).map(Number);return c.operand==='C'&&n>1&&k>1;};
    for(const c of cases.make_tiled_copy_ab.filter(c=>V.DTYPE_BITS[copyDtype(c)]&&!nkSplitC(c))) guard(`CopyAtom + TiledMMA -> TiledCopy/${c.id}`,()=>{
      const mmaURL=exported('make_tiled_mma',c.op,c.ab_dtype,c.acc_dtype,c.k,c.atom_layout,c.perm||'na');
      const cpURL=exported('make_copy_atom',c.copy_op,c.bits,copyDtype(c),c.num_matrices,c.transpose?1:0);
      const cp=V.mcaDecodeAtomURL(cpURL), mp=decoded(mmaURL);
      // Operand C's own copy dtype is the optional field after the (empty) warp-MMA tail.
      const url=exported('make_tiled_copy_ab',c.operand,...mp.inputs,cp.opKey,cp.nm,cp.trans?1:0,cp.numBits,'warp','na','src_dst',...(c.copy_dtype?[c.copy_dtype]:[]));
      const copy=V.mtcDecodeURL(decoded(url));
      const r=refs.make_tiled_copy_ab[c.id];
      equalLayout(c.id+'/tiled TV',copy.tv,r.tv);
      equalLayout(c.id+'/SRC',V.mcabSideLayout(copy.tv,copy.tile,copy.copyAtom,'src'),r.src);
      equalLayout(c.id+'/DST',V.mcabSideLayout(copy.tv,copy.tile,copy.copyAtom,'dst'),r.dst);
      check(c.id,'dtype survives handoff',copy.dtype,copyDtype(c));
      check(c.id,'num_matrices survives handoff',cp.nm,c.num_matrices);
      check(c.id,'transpose survives handoff',cp.trans,c.transpose);
    });

    // Decode TiledCopy URLs with optional tails and nested URI encoding, then
    // partition both memory sides using the saved tensor/thread arguments.
    for(const c of cases.partition_sd.filter(c=>c.copy_url)) guard(`TiledCopy -> partition_${c.side}/${c.id}`,()=>{
      const original=decoded(c.copy_url);
      const copyURL=exported(original.feature,...original.inputs);
      const url=exported('partition_sd','url',c.side,V.encodeNestedKeyParam(copyURL),0,c.tensor);
      const p=decoded(url);
      check(c.id,'nested URL method',p.method,'url');
      const cp=V.mtcDecodeURL(decoded(decodeURIComponent(p.inputs[1])));
      const part=V.psdComputePartition(cp.tv,cp.tiler,layout(p.inputs[3]),cp.copyAtom,Number(p.inputs[2]),p.inputs[0]).partition;
      equalLayout(c.id,part,refs.partition_sd[c.id].layout);
      equalLayout(c.id+'/saved Layout',layout(V.variablesClipboardChoices(url)[0].value),refs.partition_sd[c.id].layout);
    });

    // TV Layout is a typed object, not an ordinary tensor layout. Its exported
    // thr/val inputs can be decoded and reused to construct a TiledCopy.
    for(const c of cases.make_layout_tv) guard(`TV Layout -> make_tiled_copy_tv/${c.id}`,()=>{
      const tvURL=exported('tv','2',c.thr,c.val);
      const tv=V.mtvDecodeThrVal(tvURL);
      check(c.id,'source thr exact',tv.thr,c.thr);
      check(c.id,'source val exact',tv.val,c.val);
      const copyURL=exported('make_tiled_copy_tv','universal',c.bits,c.dtype,tv.thr,tv.val);
      const copy=V.mtcDecodeURL(decoded(copyURL));
      equalLayout(c.id,copy.tv,refs.make_layout_tv[c.id].layout_tv);
      check(c.id,'tile survives handoff',json(copy.tile),json(tv.tile));
      const directURL=exported('make_tiled_copy','universal',c.bits,c.dtype,fmt(V,copy.tv),`(${copy.tile.join(',')})`);
      equalLayout(c.id+'/primitive constructor',V.mtcDecodeURL(decoded(directURL)).tv,refs.make_layout_tv[c.id].layout_tv);
    });

    // Layout results copy plain text, preserving hierarchy and zero strides
    // when used as another API's input (here, retile).
    for(const c of cases.retile) guard(`fragment Layout -> retile/${c.id}`,()=>{
      const input=layout(c.input);
      // Compact A/B inputs are also valid partitions for make_fragment. Feed
      // its actual exported result into retile, exactly like the clipboard UI.
      const sourceURL=/^[AB]_plain/.test(c.id)
        ? exported('make_fragment_abc',c.id[0],'f16bf16','half_t','float',16,c.input,0)
        : exported('layout',c.input);
      const raw=V.variablesClipboardChoices(sourceURL)[0];
      const n=refs.retile[c.id].atom_values;
      const url=exported('retile',c.tv,`(${c.tile.join(',')})`,n,c.dtype,raw.value,0);
      const p=decoded(url).inputs;
      const result=V.rtComputeRetile(layout(p[0]),V.parseValue(p[1]),Number(p[2]),layout(p[4])).layout;
      equalLayout(c.id,result,refs.retile[c.id]);
      check(c.id,'input layout unchanged',raw.value,fmt(V,input));
    });

    guard('Swizzle -> composed Layout input',()=>{
      const url=exported('swizzle','(8,64):(64,1)','3,3,3');
      const sw=V.variablesClipboardChoices(url)[0];
      check('Swizzle','typed clipboard payload',sw.type,'Swizzle');
      const p=decoded(sw.value), spec=V.swParse(p.inputs[1]);
      const raw=V.variablesSwizzledChoice(p.inputs[0],spec,'Layout').value;
      const consumer=V.tmaParseSmemField(raw);
      check('Swizzle','descriptor consumer swizzle',json(consumer.sw),json(spec));
      check('Swizzle','descriptor consumer layout',fmt(V,layout(consumer.layoutStr)),fmt(V,layout(p.inputs[0])));
    });

    rejects('CopyAtom rejects MMAAtom URL',()=>V.mcaDecodeAtomURL(exported('make_mma_atom','f16bf16','half_t','float',16)));
    rejects('TV Layout rejects TiledCopy URL',()=>V.mtvDecodeThrVal(exported('make_tiled_copy','universal',32,'half_t','(4,2):(1,4)','(4,2)')));
    rejects('TiledCopy rejects Layout URL',()=>V.mtcDecodeURL(decoded(exported('layout','(4,8):(1,4)'))));
    rejects('MMAAtom rejects incompatible dtype',()=>V.mmaDecodeAtomInputs(decoded(exported('make_mma_atom','f16bf16','bfloat16_t','half_t',16)).inputs));

    // tcgen05: a URL round-trips through the production encoder, and the
    // combinations CuTeDSL TRACES but SM100 rejects (gpu_check.py --tcgen05)
    // are refused. CuTeDSL cannot be the oracle for these: it accepts them.
    guard('tcgen05/URL round trip',()=>{
      const fields=['tc_f16bf16','bfloat16_t','float','16','128','SMEM','K','MN','bfloat16_t','256','2'];
      const p=decoded(exported('make_mma_atom',...fields));
      check('tcgen05','feature',p.feature,'make_mma_atom');
      check('tcgen05','fields survive',json(p.inputs),json(fields));
      const a=V.mmaDecodeAtomInputs(p.inputs,{tcgen05:true}).atom;
      check('tcgen05','C per CTA',a.C.str,'(2,(128,128)):(128,(1,256))');
    });
    const tc=(op,ab,acc,k,n,src,am,bm,b,m,cg)=>[op,ab,acc,String(k),String(n),src,am,bm,b,String(m),String(cg)];
    for(const [why,fields] of [
      ['bf16 with a half_t accumulator (illegal instruction)',tc('tc_f16bf16','bfloat16_t','half_t',16,64,'SMEM','K','K','bfloat16_t',128,1)],
      ['I8 1-CTA N = 40 (illegal instruction)',tc('tc_i8','int8_t','int32_t',32,40,'SMEM','K','K','int8_t',128,1)],
      ['I8 1-CTA N = 56 (illegal instruction)',tc('tc_i8','int8_t','int32_t',32,56,'SMEM','K','K','int8_t',128,1)],
      ['I8 with A in TMEM (si8 verification)',tc('tc_i8','int8_t','int32_t',32,64,'TMEM','K','K','int8_t',128,1)],
      ['2-CTA M = 128 with A in TMEM (withheld)',tc('tc_f16bf16','half_t','float',16,64,'TMEM','K','K','half_t',128,2)],
      ['A in TMEM must be K-major',tc('tc_f16bf16','half_t','float',16,64,'TMEM','MN','K','half_t',128,1)],
      ['8-bit MN-major B needs N % 16 with 1-CTA',tc('tc_f8f6f4','float_e4m3_t','float',32,8,'SMEM','K','MN','float_e4m3_t',128,1)],
      ['2-CTA M must be 128 or 256',tc('tc_f16bf16','half_t','float',16,64,'SMEM','K','K','half_t',64,2)],
      ['F8F6F4 sub-byte types are not offered',tc('tc_f8f6f4','float_e2m1_t','float',32,64,'SMEM','K','K','float_e4m3_t',128,1)],
      ['truncated tcgen05 URL',tc('tc_f16bf16','half_t','float',16,64,'SMEM','K','K','half_t',128,1).slice(0,9)],
    ]) rejects(`tcgen05 rejects ${why}`,()=>V.mmaDecodeAtomInputs(fields,{tcgen05:true}));
    const ok=tc('tc_f16bf16','half_t','float',16,64,'SMEM','K','K','half_t',128,1);
    rejects('tcgen05 refused by consumers that do not draw it yet',()=>V.mmaDecodeAtomInputs(ok));
    rejects('tcgen05 refused by make_tiled_mma',()=>V.mtmDecodeConstructor([...ok.slice(0,4),'(1,1,1)','na',...ok.slice(4)]));
    for(const text of ['?key=unknown-a-b','?key=make_tiled_mma-f16bf16-half_t','?key=tv-2-only-one-input-too-many']) guard(`malformed/${text}`,()=>check(text,'rejected before constructor decode',decoded(text),null));
  } finally {
    for(const [k,descriptor] of saved) {if(descriptor) Object.defineProperty(V,k,descriptor);else delete V[k];}
  }
}
module.exports={runDecodingTests};
