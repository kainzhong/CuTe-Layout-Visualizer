// make_mma_atom tab (MMA scope): build ONE warp or warpgroup MMA Atom and visualize
// its three operand fragments. Functions become globals on `window`.
//
// Mirrors `cute.make_mma_atom(op)` — the same two-step shape every atom in the
// DSL uses (python/CuTeDSL/cutlass/cute/atom.py:748):
//
//   op   = cute.nvgpu.warp.MmaF16BF16Op(Float16, Float32, (16,8,16))   <- step 1
//   atom = cute.make_mma_atom(op)                                      <- step 2
//
// Note `make_mma_atom` takes ONLY the op — no dtype argument, unlike
// make_copy_atom. An MMA's input and accumulator types are part of the
// instruction, so they live on the Op.
//
// An MMA Atom is the exact analogue of a Copy Atom, with one difference that
// drives this whole tab: a Copy Atom has two TV layouts (src, dst) over ONE
// tile, while an MMA Atom has THREE (A, B, C) over THREE tiles —
//
//   tv_layout_A  over  (M, K)
//   tv_layout_B  over  (N, K)
//   tv_layout_C  over  (M, N)
//
// because the instruction reads two operands and accumulates into a third.
//
// SCOPE: three dense warp Op families and three dense Hopper warpgroup
// families, registered together in MMA_ALL_OPS and offered by EVERY MMA tab
// (make_tiled_mma, partition_A/B/C, partition_shape_A/B/C, make_fragment_A/B/C,
// gemm, make_tiled_copy_A/B, and the MMA-derived TiledCopy editor). A new atom
// family must be supported by all of them in the same change.
// WGMMA uses separate traits and constructor controls, with SMEM operands
// displayed as uniform logical tiles instead of per-thread registers.
// Execution gate: tests/gpu_check.py --warpgroup (Hopper SM90a required).
//
// Deliberately excluded:
//   MmaF16BF16SparseOp — the fourth WarpMmaOp subclass. Structured (2:4)
//     sparsity is a niche path, and it does not fit the picture this tab draws:
//     `MmaAtom` exposes no metadata (E) layout, and its A layout is over the
//     LOGICAL (M,K) tile, so the compression that makes it sparse is invisible
//     in the only thing shown. A drawing that cannot show the distinguishing
//     feature is worse than no entry. It traces fine, so re-adding it is a
//     table entry plus a `sparse_metadata_format` control if wanted.
//   MmaMXF4Op / MmaMXF8Op / MmaMXF4NVF4Op / MmaMXF8F6F4Op — block-scaled, they
//     subclass `MmaOp` directly rather than `WarpMmaOp`, are sm_120-only, and
//     could not be traced to build an oracle. Absent rather than untested.

// ── The layouts are a TABLE, not a formula ────────────────────────────────
// CUTLASS defines these as hand-written `MMA_Traits` specializations — one
// per instruction, with the layouts spelled out as literal types. E.g.
// include/cute/atom/mma_traits_sm80.hpp:78 —
//
//   struct MMA_Traits<SM80_16x8x16_F16F16F16F16_TN> {
//     using Shape_MNK = Shape<_16,_8,_16>;
//     using ThrID   = Layout<_32>;
//     using ALayout = Layout<Shape <Shape < _4,_8>,Shape < _2,_2,  _2>>,
//                            Stride<Stride<_32,_1>,Stride<_16,_8,_128>>>;
//     using BLayout = ...;  using CLayout = SM80_16x8_Row;
//   };
//
// There is no derivation to port: an MMA atom IS the PTX register signature
// transcribed into layout form. So this table is a faithful port, and the
// differential tests (tests/cases.json, section `mma_atom`) check every entry
// against CuTeDSL rather than against a guess.
//
// Keyed by `<opKey>|<K>` because — verified across all 28 valid parameter
// combinations — the layouts depend ONLY on the Op family and K. Neither
// neither ab_dtype nor acc_dtype changes them: they are
// stated in units of ELEMENTS, and how many elements pack into a 32-bit
// register is fixed by the family.
const MMA_ATOM_TABLE = {
  'f16bf16|8':        { A: '((4,8),(2,2)):((32,1),(16,8))',
                        B: '((4,8),2):((16,1),8)' },
  'f16bf16|16':       { A: '((4,8),(2,2,2)):((32,1),(16,8,128))',
                        B: '((4,8),(2,2)):((16,1),(8,64))' },
  'tf32|4':           { A: '((4,8),2):((16,1),8)',
                        B: '((4,8),1):((8,1),0)' },
  'tf32|8':           { A: '((4,8),(2,2)):((16,1),(8,64))',
                        B: '((4,8),2):((8,1),32)' },
  'fp8|16':           { A: '((4,8),(4,2)):((64,1),(16,8))',
                        B: '((4,8),4):((32,1),8)' },
  'fp8|32':           { A: '((4,8),(4,2,2)):((64,1),(16,8,256))',
                        B: '((4,8),(4,2)):((32,1),(8,128))' },
};

// C is the SAME for every warp MMA here: a 16x8 accumulator, 4 values per
// lane, rows {t/4, t/4+8} x cols {2*(t%4), +1}. It does not vary with K or
// with acc_dtype — an f16 accumulator packs the same 4 values into 2
// registers instead of 4, which changes the register count, not the layout.
const MMA_C_LAYOUT = '((4,8),(2,2)):((32,1),(16,8))';

// The three dense `WarpMmaOp` subclasses. `params` drives which controls
// section 1 shows; `kDomain` / dtype domains are the `__post_init__` checks,
// mirrored so an out-of-domain control can never be selected.
const MMA_WARP_OPS = {
  f16bf16: {
    label: 'warp.MmaF16BF16Op',
    ctor:  'cute.nvgpu.warp.MmaF16BF16Op(ab_dtype, acc_dtype, shape_mnk)',
    params: ['ab_dtype', 'acc_dtype', 'shape_mnk'],
    ab: ['half_t', 'bfloat16_t'],
    acc: ['half_t', 'float'],
    kDomain: [8, 16],
    ptx: 'mma.sync.aligned.m16n8k{K}.row.col.{acc}.f16.f16.{acc}',
    note: 'The classic Ampere tensor-core MMA. bfloat16_t requires a float accumulator.',
  },
  tf32: {
    label: 'warp.MmaTF32Op',
    ctor:  'cute.nvgpu.warp.MmaTF32Op(shape_mnk)',
    params: ['shape_mnk'],
    ab: null, acc: null,               // implied: tf32 in, f32 out
    kDomain: [4, 8],
    ptx: 'mma.sync.aligned.m16n8k{K}.row.col.f32.tf32.tf32.f32',
    note: 'Takes no dtype parameters at all — tf32 in and f32 out are part of the instruction.',
  },
  fp8: {
    label: 'warp.MmaFP8Op',
    ctor:  'cute.nvgpu.warp.MmaFP8Op(ab_dtype, acc_dtype, shape_mnk)',
    params: ['ab_dtype', 'acc_dtype', 'shape_mnk'],
    ab: ['float_e4m3_t', 'float_e5m2_t'],
    acc: ['half_t', 'float'],
    kDomain: [16, 32],
    ptx: 'mma.sync.aligned.m16n8k{K}.row.col.{acc}.e4m3/e5m2...',
    note: 'SM89+ 8-bit tensor cores. Both FP8 encodings give identical layouts — they differ ' +
          'only in how the 8 bits are interpreted.',
  },
};

const MMA_M = 16, MMA_N = 8;   // every warp MMA here is m16n8k*

// WGMMA traits from CuTeDSL 4.8 / mma_traits_sm90_gmma.hpp. SMEM TV
// layouts broadcast the whole logical operand across the thread mode; they
// describe a descriptor operand, not 128 independent register fragments.
const MMA_WARPGROUP_OPS = {
  wg_f16bf16: { label: 'warpgroup.MmaF16BF16Op', ab: ['half_t', 'bfloat16_t'], acc: ['half_t', 'float'], kDomain: [16] },
  wg_fp8: { label: 'warpgroup.MmaF8Op', ab: ['float_e4m3_t', 'float_e5m2_t'], acc: ['half_t', 'float'], kDomain: [32] },
  wg_int8: { label: 'warpgroup.MmaI8Op', ab: ['int8_t', 'uint8_t'], acc: ['int32_t'], kDomain: [32] },
};
const MMA_WARPGROUP_A_RMEM = {
  16: '((4,8,4),(2,2,2)):((128,1,16),(64,8,512))',
  32: '((4,8,4),(4,2,2)):((256,1,16),(64,8,1024))',
};

// Blackwell tcgen05 MMA (SM100). One thread issues the instruction; the atom's
// "thread" mode is the CTA: size 1 for CtaGroup.ONE, 2 for CtaGroup.TWO, where
// the paired CTAs each own half of A's and C's rows and half of B's.
// The domains below are what tests/gpu_check.py --tcgen05 executed on SM100,
// which is STRICTER than CuTeDSL's trace-time checks in three places:
//   - bf16 with a half_t accumulator traces, but is an illegal instruction;
//   - I8 with CtaGroup.ONE traces N = 40, 56, ..., but above 32 the hardware
//     needs N % 16 == 0 (illegal instruction otherwise);
//   - I8 with A in TMEM fails `cute.gemm` verification (si8 vs signless i8 —
//     the same signedness limitation as WGMMA's INT8 register A).
// CtaGroup.TWO, M = 128 with A in TMEM is withheld: CuTeDSL gives each CTA a
// 128-lane A fragment for 64 rows, and the GPU check disagrees with it.
// F8F6F4 offers its 8-bit types only; F6/F4 operands are sub-byte and are not
// yet covered by the GPU check.
const MMA_TCGEN05_OPS = {
  tc_tf32: { label: 'tcgen05.MmaTF32Op', ab: null, acc: null, kDomain: [8],
    ctor: 'tcgen05.MmaTF32Op(instruction_shape, cta_group, a_src, a_major_mode, b_major_mode)' },
  tc_f16bf16: { label: 'tcgen05.MmaF16BF16Op', ab: ['half_t', 'bfloat16_t'], acc: ['half_t', 'float'], kDomain: [16],
    ctor: 'tcgen05.MmaF16BF16Op(ab_dtype, acc_dtype, instruction_shape, cta_group, a_src, a_major_mode, b_major_mode)' },
  tc_i8: { label: 'tcgen05.MmaI8Op', ab: ['int8_t', 'uint8_t'], acc: ['int32_t'], kDomain: [32],
    ctor: 'tcgen05.MmaI8Op(ab_dtype, instruction_shape, cta_group, a_src, a_major_mode, b_major_mode)' },
  tc_f8f6f4: { label: 'tcgen05.MmaF8F6F4Op', ab: ['float_e4m3_t', 'float_e5m2_t'], acc: ['half_t', 'float'], kDomain: [32],
    independentB: true,
    ctor: 'tcgen05.MmaF8F6F4Op(a_dtype, b_dtype, acc_dtype, instruction_shape, cta_group, a_src, a_major_mode, b_major_mode)' },
};

/** Editor prefixes of the tabs that draw tcgen05 atoms so far. The rest refuse
 *  one by name (mmaDecodeAtomInputs) until their support lands. */
const MMA_TCGEN05_TABS = ['mma'];

/** Accumulator dtypes a tcgen05 Op accepts for this A dtype. */
function mmaTcgen05AccDomain(opKey, ab) {
  const op = MMA_TCGEN05_OPS[opKey];
  if (!op || !op.acc) return [];
  return opKey === 'tc_f16bf16' && ab === 'bfloat16_t' ? ['float'] : op.acc;
}

/** Instruction M values for a CTA group (1 or 2). */
function mmaTcgen05Ms(cg) {
  return cg === 2 ? [128, 256] : [64, 128];
}

/** Where A may come from. TMEM A is withheld for I8 and for 2-CTA M = 128. */
function mmaTcgen05ASources(opKey, cg, m) {
  return opKey === 'tc_i8' || (cg === 2 && m === 128) ? ['SMEM'] : ['SMEM', 'TMEM'];
}

/** The legal N values: a step of 8 (1-CTA) or 16 (2-CTA), doubled for an
 *  8-bit MN-major B, and I8 1-CTA steps by 16 once N passes 32. */
function mmaTcgen05Ns(opKey, cg, bMajor) {
  let step = cg === 2 ? 16 : 8;
  if (bMajor === 'MN' && (opKey === 'tc_i8' || opKey === 'tc_f8f6f4')) step *= 2;
  const ns = [];
  for (let n = step; n <= 256; n += step)
    if (!(opKey === 'tc_i8' && cg === 1 && n > 32 && n % 16)) ns.push(n);
  return ns;
}

/** `make_mma_atom(op)` for a tcgen05 Op. The layouts are one closed form,
 *  checked against CuTeDSL for every accepted parameter combination (they
 *  depend only on M, N, K and the CTA group, never on dtype, A source or major
 *  modes):
 *    thr_id = cg : (cg == 1 ? 0 : 1)
 *    A = (cg,(M/cg, K)):(M/cg,(1, M))   over M x K
 *    B = (cg,(N/cg, K)):(N/cg,(1, N))   over N x K
 *    C = (cg,(M/cg, N)):(M/cg,(1, M))   over M x N
 *  so CTA v of a pair owns rows [v*M/2, (v+1)*M/2) of A and C and rows
 *  [v*N/2, (v+1)*N/2) of B. */
function mmaTcgen05Atom(opKey, ab, acc, k, n, aSrc, aMajor, bMajor, bDtype, m, cg) {
  const op = MMA_TCGEN05_OPS[opKey];
  if (!op) throw new Error(`Unknown tcgen05 MMA Op "${opKey}"`);
  if (op.ab) {
    if (!op.ab.includes(ab) || !op.ab.includes(bDtype)) throw new Error('Unsupported tcgen05 MMA dtype.');
    if (!op.independentB && bDtype !== ab) throw new Error(`${op.label} requires matching A/B types.`);
    if (!mmaTcgen05AccDomain(opKey, ab).includes(acc))
      throw new Error(ab === 'bfloat16_t' ? 'bfloat16_t requires a float accumulator (a half_t accumulator is an illegal instruction on SM100).'
                                         : 'Unsupported tcgen05 MMA accumulator dtype.');
  }
  if (!op.kDomain.includes(k)) throw new Error(`${op.label} has K = ${op.kDomain[0]}.`);
  if (cg !== 1 && cg !== 2) throw new Error('cta_group must be CtaGroup.ONE or CtaGroup.TWO.');
  if (!mmaTcgen05Ms(cg).includes(m))
    throw new Error(`CtaGroup.${cg === 2 ? 'TWO' : 'ONE'} requires M in {${mmaTcgen05Ms(cg).join(', ')}}.`);
  if (!['SMEM', 'TMEM'].includes(aSrc) || !['K', 'MN'].includes(aMajor) || !['K', 'MN'].includes(bMajor))
    throw new Error('Unsupported tcgen05 operand source or major mode.');
  if (!mmaTcgen05ASources(opKey, cg, m).includes(aSrc))
    throw new Error(opKey === 'tc_i8'
      ? 'I8 tcgen05 MMA supports SMEM A only (CuTeDSL register-signedness limitation for TMEM A).'
      : 'TMEM A is not offered for CtaGroup.TWO with M = 128.');
  if (aSrc === 'TMEM' && aMajor !== 'K') throw new Error('A read from TMEM is always K-major.');
  const ns = mmaTcgen05Ns(opKey, cg, bMajor);
  if (!ns.includes(n)) {
    const step = ns[1] - ns[0];
    throw new Error(opKey === 'tc_i8' && cg === 1 && bMajor === 'K'
      ? 'Illegal N: I8 with CtaGroup.ONE needs 8, 16, 24, 32, or a multiple of 16 up to 256.'
      : `Illegal N: this configuration needs a multiple of ${step} from ${ns[0]} through 256.`);
  }
  const mk = (str, rows, cols, space, major) => {
    const p = parseLayout(str);
    return { ...p, str, tile: {shape: [rows, cols], stride: [1, rows]},
      numVal: product(p.shape[1]), space, major };
  };
  return { opKey, op, k, n, m, cg, aSrc, aMajor, bMajor, bDtype: op.ab ? bDtype : 'tfloat32_t',
    abDtype: op.ab ? ab : 'tfloat32_t', accDtype: op.acc ? acc : 'float',
    tcgen05: true, shapeMNK: [m, n, k], thrId: {shape: cg, stride: cg === 1 ? 0 : 1},
    A: mk(`(${cg},(${m / cg},${k})):(${m / cg},(1,${m}))`, m, k, aSrc, aMajor),
    B: mk(`(${cg},(${n / cg},${k})):(${n / cg},(1,${n}))`, n, k, 'SMEM', bMajor),
    C: mk(`(${cg},(${m / cg},${n})):(${m / cg},(1,${m}))`, m, n, 'TMEM', 'MN') };
}

// Every MMA Op that any MMA tab offers. Consumers never keep their own subset:
// a new atom family is added here (with its traits and oracle cases) and every
// MMA tab's picker, decoder and URL picks it up. dom_smoke asserts that each
// MMA editor lists exactly these keys.
const MMA_ALL_OPS = { ...MMA_WARP_OPS, ...MMA_WARPGROUP_OPS, ...MMA_TCGEN05_OPS };

/** Operand dtypes named by atom URL fields: `[op, ab, acc, k, ...tail]`.
 *  TF32 spells its implied types `na`; WGMMA's B may differ from A. */
function mmaOperandDtypes(inputs) {
  const [opKey, ab, acc] = inputs;
  const a = ab === 'na' || !ab ? 'tfloat32_t' : ab;
  return { A: a, B: MMA_WARPGROUP_OPS[opKey] || MMA_TCGEN05_OPS[opKey] ? (inputs[8] && inputs[8] !== 'na' ? inputs[8] : a) : a,
           C: acc === 'na' || !acc ? 'float' : acc };
}

/** Element width, including the FP8 encodings DTYPE_BITS does not list. */
function mmaDtypeBits(dtype) {
  return DTYPE_BITS[dtype] || (/^float_e[45]m[23]_t$/.test(dtype) ? 8 : 0);
}

/** `MmaAtom.make_fragment_X` of a descriptor (SMEM) operand: CuTeDSL keeps the
 *  partition's Rest modes, recast to 128-bit descriptor units, and collapses the
 *  atom's value mode to `1:0`. One descriptor addresses the whole atom block.
 *  The recast uses ceil semantics without a divisibility check, as CuTeDSL 4.8
 *  does (e.g. a 3-element half_t stride becomes 1). */
function mmaDescriptorFragment(partition, bits) {
  if (!bits || 128 % bits) throw new Error(`Cannot address ${bits}-bit elements in 128-bit descriptor units.`);
  const factor = 128 / bits;
  const visit = (shape, stride) => {
    if (Array.isArray(shape)) {
      const parts = shape.map((sh, i) => visit(sh, stride[i]));
      return { shape: parts.map(p => p.shape), stride: parts.map(p => p.stride) };
    }
    if (stride === 0) return { shape, stride };
    const d = Math.abs(stride);
    return { shape: Math.ceil(shape / Math.ceil(factor / d)), stride: Math.sign(stride) * Math.ceil(d / factor) };
  };
  const rest = visit(partition.shape.slice(1), partition.stride.slice(1));
  return new Layout([1, ...rest.shape], [0, ...rest.stride]);
}

function mmaWarpgroupNs(opKey) {
  return Array.from({length: 32}, (_, i) => (i + 1) * 8)
    .filter(n => opKey !== 'wg_int8' || n === 8 || n === 24 || n % 16 === 0);
}

// CuTe shares the enum value MN; display the actual contiguous operand axis.
function mmaMajorLabel(operand, major) {
  return `${major === 'MN' ? (operand === 'A' ? 'M' : 'N') : 'K'}-major`;
}

function mmaWarpgroupAtom(opKey, ab, acc, k, n, aSrc, aMajor, bMajor, bDtype = ab) {
  const op = MMA_WARPGROUP_OPS[opKey];
  if (!op) throw new Error(`Unknown warpgroup MMA Op "${opKey}"`);
  if (!op.ab.includes(ab) || !op.ab.includes(bDtype) || !op.acc.includes(acc))
    throw new Error('Unsupported warpgroup MMA dtype.');
  if (opKey === 'wg_f16bf16' && (ab !== bDtype || (ab === 'bfloat16_t' && acc !== 'float')))
    throw new Error('F16/BF16 requires matching A/B types; bfloat16_t requires a float accumulator.');
  if (!op.kDomain.includes(k))
    throw new Error('Unsupported warpgroup MMA instruction shape.');
  if (!mmaWarpgroupNs(opKey).includes(n))
    throw new Error(opKey === 'wg_int8'
      ? 'Illegal N: INT8 WGMMA requires 8, 24, or a multiple of 16 from 16 through 256.'
      : 'Illegal N: WGMMA requires a multiple of 8 from 8 through 256.');
  if (!['SMEM', 'RMEM'].includes(aSrc) || !['K', 'MN'].includes(aMajor) || !['K', 'MN'].includes(bMajor))
    throw new Error('Unsupported warpgroup operand source or major mode.');
  // CuTeDSL 4.8 gemm verification rejects signed/unsigned register A as i8.
  if (opKey === 'wg_int8' && aSrc !== 'SMEM')
    throw new Error('INT8 WGMMA currently supports SMEM A only (CuTeDSL register signedness limitation).');
  if ((aSrc === 'RMEM' && aMajor !== 'K') || (opKey !== 'wg_f16bf16' && (aMajor !== 'K' || bMajor !== 'K')))
    throw new Error('This warpgroup MMA requires K-major operands (only SMEM F16/BF16 supports M-major A or N-major B).');
  const mk = (str, rows, cols, space, major) => {
    const p = parseLayout(str);
    return { ...p, str, tile: {shape: [rows, cols], stride: [1, rows]},
      numVal: product(p.shape[1]), space, major };
  };
  const c = n === 8 ? '((4,8,4),(2,2)):((128,1,16),(64,8))'
    : `((4,8,4),(2,2,${n / 8})):((128,1,16),(64,8,512))`;
  return { opKey, op, k, n, aSrc, aMajor, bMajor, bDtype, abDtype: ab, accDtype: acc,
    warpgroup: true, shapeMNK: [64, n, k], thrId: {shape: 128, stride: 1},
    A: mk(aSrc === 'RMEM' ? MMA_WARPGROUP_A_RMEM[k] : `(128,(64,${k})):(0,(1,64))`, 64, k, aSrc, aMajor),
    B: mk(`(128,(${n},${k})):(0,(1,${n}))`, n, k, 'SMEM', bMajor),
    C: mk(c, 64, n, 'RMEM', 'MN') };
}

/** The Atom produced by `make_mma_atom(op)`, DOM-free so tests/run.js can diff
 *  it against CuTeDSL (see tests/cases.json, section `mma_atom`).
 *
 *  Returns the three TV layouts with the tile each is stated over. The tiles
 *  come straight from shape_mnk — A is (M,K), B is (N,K), C is (M,N) — and
 *  every one is COL-major in its own codomain (flat = row + rows*col), so
 *  buildTVSVG's default `value` overlay is already the layout's output and no
 *  cellIndex override is needed. Verified: size == cosize == M*K / N*K / M*N
 *  for all 28 combinations, i.e. every cell is owned exactly once and the
 *  atom has no broadcast. */
function mmaWarpAtom(opKey, k) {
  const op = MMA_WARP_OPS[opKey];
  if (!op) throw new Error(`Unknown MMA Op "${opKey}"`);
  if (!op.kDomain.includes(k))
    throw new Error(
      `${op.label} accepts shape_mnk (16,8,K) with K in {${op.kDomain.join(', ')}} — ` +
      `got K = ${k}. __post_init__ rejects anything else.`);
  const t = MMA_ATOM_TABLE[`${opKey}|${k}`];
  if (!t) throw new Error(`No layout recorded for ${opKey} K=${k}`);

  const mk = (str, rows, cols) => {
    const p = parseLayout(str);
    return {
      shape: p.shape, stride: p.stride, str,
      // (rows, cols) col-major: flat = r + rows*c
      tile: { shape: [rows, cols], stride: [1, rows] },
      numVal: product(p.shape[1]),
    };
  };
  return {
    opKey, op, k,
    shapeMNK: [MMA_M, MMA_N, k],
    thrId: { shape: 32, stride: 1 },        // Layout<_32>; CuTeDSL prints 32:1
    A: { ...mk(t.A, MMA_M, k), space: 'RMEM' },
    B: { ...mk(t.B, MMA_N, k), space: 'RMEM' },
    C: { ...mk(MMA_C_LAYOUT, MMA_M, MMA_N), space: 'RMEM' },
  };
}

// ── Cell-label modes ──────────────────────────────────────────────────────
// The same picker make_tiled_mma has. Which unit owns a cell depends on the
// atom family: warp MMA threads (and their one warp), WGMMA threads, warps and
// its warpgroup, or — for tcgen05, where one thread issues the instruction —
// the CTA of the pair. A mode that names no unit of this atom is disabled.
const MMA_MODE_LABELS = { tv: 'Show TVs', warp: 'Show Warps', warpgroup: 'Show Warp Groups', cta: 'Show CTAs' };
const MMA_MODE_HINT =
  'Show TVs labels each thread and value slot. Show Warps groups by 32-thread warp. ' +
  'Show Warp Groups groups a WGMMA by its 128-thread warpgroup. Show CTAs is for tcgen05, ' +
  'whose thread mode is the CTA: one, or the two CTAs of a pair. Modes that do not apply to the Op are disabled.';
const MTM_FOCUS_TV_HINT_MMA =
  'Dim every cell that thread does not own. An id outside the atom warns and shows everything.';

/** The label modes an atom can be drawn in; the first is its default. */
function mmaAvailableModes(atom) {
  if (atom.tcgen05) return ['cta'];
  return atom.warpgroup ? ['tv', 'warp', 'warpgroup'] : ['tv', 'warp'];
}

/** How many units of `mode` the atom has: threads, warps, warpgroups or CTAs. */
function mmaUnitCount(atom, mode) {
  const threads = product(atom.thrId.shape);
  if (mode === 'cta') return atom.tcgen05 ? atom.cg : 1;
  if (mode === 'warpgroup') return Math.max(1, threads / 128);
  if (mode === 'warp') return Math.max(1, threads / MTM_ATOM_THREADS);
  return threads;
}

/** Read the focus box for `mode`. Same convention as the thread highlight it
 *  generalizes: an id outside the atom WARNS and everything stays shown. */
function mmaReadFocus(tabId, mode, limit) {
  const spec = MTM_FOCUS[mode] || MTM_FOCUS.tv;
  const raw = (document.getElementById(`${tabId}-mma-highlight-tid`).value || '').trim();
  if (raw === '') return { focus: null, warn: '' };
  const n = Number(raw);
  if (/^\d+$/.test(raw) && n < limit) return { focus: n, warn: '' };
  return { focus: null, warn: `Highlight ${spec.unit} id "${raw}" is out of range [0, ${limit}) — showing every ${spec.unit}.` };
}

function generateMakeMmaAtomTabContent(id) {
  // A and B sit side by side in the two columns `.comp-results` already
  // provides; C spans both, directly underneath, because it is the operand
  // over a different pair of axes (M x N, not M/N x K) and is what the
  // epilogue actually has to deal with.
  const vizItem = (side, label) => `
        <div class="comp-viz-item" data-q="${side}">
          <div class="comp-viz-header">
            <span class="comp-viz-title"><span class="comp-viz-label" id="${id}-mma-${side}-title">${label}</span>${memorySpaceBadge(`${id}-mma-${side}-space`, 'RMEM')}</span>
            <span style="display:flex;align-items:center;gap:4px">
              <button class="mode-btn" id="${id}-mma-${side}-val-btn" onclick="toggleMmaValue('${id}')">value</button>
              <button class="mode-btn" id="${id}-mma-${side}-svg-zoom" onclick="toggleZoom('${id}-mma-${side}-svg')">Zoom in</button>
            </span>
          </div>
          <div class="cuo-viz-desc" id="${id}-mma-${side}-desc"></div>
          <div class="viz-box"><div id="${id}-mma-${side}-svg"></div></div>
        </div>`;
  return `
    <!-- make_mma_atom panel -->
    <div id="${id}-tab-make_mma_atom" class="panel">
      <div class="controls">
        <h2>make_mma_atom ${guideLink('make_mma_atom')}</h2>

        <div class="form-group">
          <button class="view-toggle" id="${id}-mma-alt-btn" onclick="toggleMmaAltView('${id}')">
            <span class="view-toggle-icon">&#8862;</span>Alternative View
          </button>
        </div>

        <details class="cuo-section" open>
          <summary>1. MMAAtom</summary>
          <div class="cuo-section-body">
            ${mmaAtomEditorMarkup({id,p:'mma',render:'renderMakeMmaAtom',setOp:'setMmaOp'})}
            <div id="${id}-mma-op-params" class="cuo-result"></div>
          </div>
        </details>

        <details class="cuo-section" open>
          <summary>2. make_mma_atom(op)</summary>
          <div class="cuo-section-body">
            <div id="${id}-mma-atom-result" class="cuo-result"></div>
          </div>
        </details>

        <div class="form-group">
          <label>Cell labels ${infoIcon(MMA_MODE_HINT)}</label>
          <div class="seg-control" id="${id}-mma-mode-btns">
            ${Object.entries(MMA_MODE_LABELS).map(([mode, label]) =>
              `<button class="mode-btn${mode === 'tv' ? ' active' : ''}" onclick="setMmaMode('${id}', '${mode}')">${label}</button>`).join('')}
          </div>
        </div>

        <div class="form-group">
          <!-- The label TEXT is its own span, rewritten per mode; the input keeps
               its id so the highlight contract is the same in every mode. -->
          <label><span id="${id}-mma-focus-label">Highlight thread (empty = show all threads)</span>
            ${infoIcon(MTM_FOCUS_TV_HINT_MMA, `${id}-mma-focus-hint`)}</label>
          <input type="text" id="${id}-mma-highlight-tid" value="" placeholder="e.g. 5" oninput="setMmaHighlight('${id}')">
        </div>

        ${statusDivs(`${id}-mma`)}
        <button class="btn btn-render" onclick="renderMakeMmaAtom('${id}')">Render</button>
        <button class="btn btn-render" style="margin-top:6px;background:#111827" id="${id}-mma-export" onclick="exportMMA('${id}')">Export URL</button>

        <div class="presets">
          <h3>Presets</h3>
          <div class="preset-list">
            <button class="preset-btn" onclick="setMMA('${id}','f16bf16','half_t','float',16)">Warp MMA — m16n8k16 FP16 / FP32</button>
            <button class="preset-btn" onclick="setMMA('${id}','tf32',null,null,8)">Warp MMA — m16n8k8 TF32</button>
            <button class="preset-btn" onclick="setMMA('${id}','fp8','float_e4m3_t','float',32)">Warp MMA — m16n8k32 FP8</button>
            <button class="preset-btn" onclick="setMMA('${id}','wg_f16bf16','half_t','float',16,64,'SMEM','K','K')">WGMMA — m64n64k16 FP16, SMEM / SMEM</button>
            <button class="preset-btn" onclick="setMMA('${id}','wg_f16bf16','bfloat16_t','float',16,128,'SMEM','MN','MN')">WGMMA — m64n128k16 BF16, M-major A / N-major B</button>
            <button class="preset-btn" onclick="setMMA('${id}','wg_f16bf16','half_t','half_t',16,32,'RMEM','K','MN')">WGMMA — m64n32k16 FP16, register A</button>
            <button class="preset-btn" onclick="setMMA('${id}','wg_fp8','float_e4m3_t','float',32,64,'RMEM','K','K','float_e5m2_t')">WGMMA — m64n64k32 mixed FP8, register A</button>
            <button class="preset-btn" onclick="setMMA('${id}','wg_int8','int8_t','int32_t',32,24,'SMEM','K','K','uint8_t')">WGMMA — m64n24k32 signed / unsigned INT8</button>
            <button class="preset-btn" onclick="setMMA('${id}','tc_f16bf16','half_t','float',16,128,'SMEM','K','K','half_t',128,1)">tcgen05 — 1-CTA m128n128k16 FP16 / FP32</button>
            <button class="preset-btn" onclick="setMMA('${id}','tc_f16bf16','bfloat16_t','float',16,128,'SMEM','K','K','bfloat16_t',256,2)">tcgen05 — 2-CTA m256n128k16 BF16, CTA pair</button>
            <button class="preset-btn" onclick="setMMA('${id}','tc_f16bf16','half_t','float',16,64,'TMEM','K','MN','half_t',128,1)">tcgen05 — A from TMEM, N-major B</button>
            <button class="preset-btn" onclick="setMMA('${id}','tc_tf32',null,null,8,64,'SMEM','MN','K',null,64,1)">tcgen05 — m64n64k8 TF32, M-major A</button>
            <button class="preset-btn" onclick="setMMA('${id}','tc_f8f6f4','float_e4m3_t','float',32,128,'SMEM','K','K','float_e5m2_t',256,2)">tcgen05 — 2-CTA mixed FP8 (E4M3 × E5M2)</button>
            <button class="preset-btn" onclick="setMMA('${id}','tc_i8','int8_t','int32_t',32,48,'SMEM','K','K','int8_t',128,1)">tcgen05 — m128n48k32 INT8</button>
          </div>
        </div>

        <div class="hint">
          One MMA instruction's A, B and C/D fragments: 32 threads for a warp MMA,
          128 for a WGMMA warpgroup. Register operands show which thread and value own each element;
          shared-memory operands are one-color descriptor tiles. <b>Alternative View</b> always draws A as
          M&times;K, B as K&times;N and C as M&times;N, without changing the layouts.
        </div>
      </div>

      <div class="comp-results" id="${id}-mma-results">
        <div class="mma-group">
          <div class="mma-q-spacer"></div>
${vizItem('a', 'A')}
${vizItem('b', 'B')}
${vizItem('c', 'C')}
        </div>
      </div>
    </div>`;
}

const mmaState = {};

function renderMakeMmaAtom(tabId) {
  showErr(`${tabId}-mma-error`, '');
  showWarn(`${tabId}-mma-warning`, '');
  try {
    const opKey = document.getElementById(`${tabId}-mma-op-input`).value;
    mmaSyncControls(tabId, opKey);
    const inputs = mmaReadAtomInputs(tabId);
    const {atom: a, op} = mmaDecodeAtomInputs(inputs, {tcgen05: true});
    const k = a.k, abDtype = inputs[1] === 'na' ? 'tfloat32_t' : inputs[1];
    const accDtype = inputs[2] === 'na' ? 'float' : inputs[2];
    const prev = mmaState[tabId] || {};
    // Keep the chosen mode while the Op allows it; otherwise fall back to the
    // Op's default (TVs, or CTAs for tcgen05).
    const modes = mmaAvailableModes(a);
    const mode = modes.includes(prev.mode) ? prev.mode : modes[0];
    // Same control, same convention as the tv / make_tiled_copy /
    // make_tiled_copy_tv tabs: live on `oninput`, an out-of-range id WARNS and
    // shows everything rather than being ignored. In TV mode buildTVSVG does the
    // dimming, so a dimmed cell keeps its T/V labels instead of going blank.
    const hl = mmaReadFocus(tabId, mode, mmaUnitCount(a, mode));
    showWarn(`${tabId}-mma-warning`, hl.warn);
    mmaState[tabId] = { ...a, abDtype, accDtype, showValue: !!prev.showValue,
                        altView: !!prev.altView, mode, highlightTid: hl.focus };
    mmaSyncModeControls(tabId);

    mmaRenderOpParams(tabId, op, k, abDtype, accDtype, 'mma', a);
    mmaRenderResult(tabId);
    mmaRenderViz(tabId);
    updateOuterTabLabel(tabId, `make_mma_atom:${op.label}/${a.shapeMNK.join('x')}`);
  } catch (e) {
    mmaState[tabId] = null;
    showErr(`${tabId}-mma-error`, e.message);
    for (const s of ['a', 'b', 'c']) {
      const el = document.getElementById(`${tabId}-mma-${s}-svg`);
      if (el) el.innerHTML = '';
    }
  }
}

/** Rebuild every per-Op <select> and hide the ones this Op does not take.
 *
 *  A <select> whose options are rebuilt per Op must be REPOPULATED BEFORE its
 *  value is assigned — `sel.value = 'x'` on a select still holding the previous
 *  Op's options is a silent no-op and the render then runs on a stale
 *  parameter. `setMMA` and `applyKeyParam` both call this first, for the same
 *  reason `mcaRenderOpParams` exists on the copy side.
 *
 *  `p` is the id prefix, defaulting to this tab's own `mma`. make_tiled_mma
 *  reuses section 1 verbatim under `mtm`, and one implementation of the
 *  repopulate-then-assign order is easier to keep right than two. */
function mmaSyncControls(tabId, opKey, p) {
  p = p || 'mma';
  const wg = MMA_WARPGROUP_OPS[opKey], tc = MMA_TCGEN05_OPS[opKey];
  const op = wg || tc || MMA_WARP_OPS[opKey] || MMA_WARP_OPS.f16bf16;
  const fill = (sel, values, labelFn) => {
    if (!sel || !values.length) return;
    const want = sel.value;
    sel.innerHTML = values.map(v => `<option value="${v}">${labelFn ? labelFn(v) : v}</option>`).join('');
    // Assign the fallback EXPLICITLY rather than leaning on the browser
    // auto-selecting option 0 after an innerHTML swap. Same shape as
    // syncCopyMoves: keep the old value when the new Op still permits it,
    // otherwise take the first. Without this the very first render reads '' and
    // parseInt gives NaN, since the template ships these selects empty.
    sel.value = values.map(String).includes(want) ? want : String(values[0]);
  };
  const show = (groupId, on) => {
    const g = document.getElementById(groupId);
    if (g) g.style.display = on ? '' : 'none';
  };

  const el = key => document.getElementById(`${tabId}-${p}-${key}-input`);
  fill(el('ab'), op.ab || []);
  fill(el('acc'), tc ? mmaTcgen05AccDomain(opKey, el('ab').value) : op.acc || []);
  fill(el('k'), op.kDomain,
       v => wg || tc ? `K = ${v}` : `(16, 8, ${v})   —   m16n8k${v}`);
  document.getElementById(`${tabId}-${p}-ab-label`).textContent =
    (wg && opKey !== 'wg_f16bf16') || (tc && tc.independentB) ? 'a_dtype' : 'ab_dtype';
  document.getElementById(`${tabId}-${p}-shape-label`).textContent =
    tc ? 'instruction_shape (K; M and N below)' : wg ? 'instruction_shape (K; M = 64, N below)' : 'shape_mnk';
  fill(el('b'), op.ab || []);
  let cg = 1;
  if (tc) {
    fill(el('cg'), [1, 2], v => `CtaGroup.${v === 2 ? 'TWO' : 'ONE'}`);
    cg = Number(el('cg').value);
    fill(el('m'), mmaTcgen05Ms(cg));
    fill(el('asrc'), mmaTcgen05ASources(opKey, cg, Number(el('m').value)));
  } else {
    fill(el('asrc'), opKey === 'wg_int8' ? ['SMEM'] : ['SMEM', 'RMEM']);
  }
  const source = el('asrc').value;
  fill(el('amajor'), (wg && opKey === 'wg_f16bf16' && source === 'SMEM') || (tc && source === 'SMEM') ? ['K', 'MN'] : ['K'],
       v => mmaMajorLabel('A', v));
  fill(el('bmajor'), (wg && opKey === 'wg_f16bf16') || tc ? ['K', 'MN'] : ['K'], v => mmaMajorLabel('B', v));
  // N stays a free number (its legal set is long); its bounds and step follow
  // the Op so the spinner walks legal values. The decoder still rejects others.
  const nInput = el('n');
  if (nInput && (tc || wg)) {
    const ns = tc ? mmaTcgen05Ns(opKey, cg, el('bmajor').value) : mmaWarpgroupNs(opKey);
    nInput.min = String(ns[0]);
    nInput.step = String(ns[1] - ns[0]);
  }
  for (const key of ['n','asrc','amajor','bmajor']) show(`${tabId}-${p}-${key}-group`, !!(wg || tc));
  show(`${tabId}-${p}-b-group`, (!!wg && opKey !== 'wg_f16bf16') || !!(tc && tc.independentB));
  for (const key of ['cg', 'm']) show(`${tabId}-${p}-${key}-group`, !!tc);
  show(`${tabId}-${p}-ab-group`, !!op.ab);
  show(`${tabId}-${p}-acc-group`, !!op.acc);
}

/** Mark the active mode, disable the ones this atom has no unit for, and
 *  relabel the focus box for the active unit. */
function mmaSyncModeControls(tabId) {
  const s = mmaState[tabId];
  if (!s) return;
  const modes = mmaAvailableModes(s);
  const host = document.getElementById(`${tabId}-mma-mode-btns`);
  if (host) host.querySelectorAll('.mode-btn').forEach(b => {
    const mode = Object.keys(MMA_MODE_LABELS).find(key => MMA_MODE_LABELS[key] === b.textContent.trim());
    b.classList.toggle('active', mode === s.mode);
    b.disabled = !modes.includes(mode);
  });
  const spec = MTM_FOCUS[s.mode] || MTM_FOCUS.tv;
  const label = document.getElementById(`${tabId}-mma-focus-label`);
  const input = document.getElementById(`${tabId}-mma-highlight-tid`);
  const hint = document.getElementById(`${tabId}-mma-focus-hint`);
  if (label) label.textContent = s.mode === 'tv' ? 'Highlight thread (empty = show all threads)'
                                                 : `Highlight ${spec.unit} (empty = show all)`;
  if (input) input.placeholder = s.mode === 'tv' ? 'e.g. 5' : spec.placeholder;
  if (hint) hint.setAttribute('data-tooltip', s.mode === 'tv' ? MTM_FOCUS_TV_HINT_MMA : spec.hint);
}

function setMmaMode(tabId, mode) {
  const s = mmaState[tabId];
  if (s && !mmaAvailableModes(s).includes(mode)) return;   // a disabled button
  if (s) s.mode = mode;
  renderMakeMmaAtom(tabId);
}

function setMmaOp(tabId) {
  mmaSyncControls(tabId, document.getElementById(`${tabId}-mma-op-input`).value);
  renderMakeMmaAtom(tabId);
}

function mmaRenderOpParams(tabId, op, k, abDtype, accDtype, p, atom) {
  const host = document.getElementById(`${tabId}-${p || 'mma'}-op-params`);
  if (!host) return;
  if (atom && atom.tcgen05) {
    const types = !op.ab ? [] : op.independentB ? [abDtype, atom.bDtype, accDtype]
      : atom.opKey === 'tc_i8' ? [abDtype] : [abDtype, accDtype];
    host.textContent = `${op.label}(${[...types, `(${atom.shapeMNK.join(', ')})`,
      `CtaGroup.${atom.cg === 2 ? 'TWO' : 'ONE'}`, `OperandSource.${atom.aSrc}`,
      mmaMajorLabel('A', atom.aMajor), mmaMajorLabel('B', atom.bMajor)].join(', ')})`;
    return;
  }
  if (atom && atom.warpgroup) {
    const args = atom.opKey === 'wg_f16bf16' ? [abDtype, accDtype] : [abDtype, atom.bDtype, accDtype];
    host.textContent = `${op.label}(${args.join(', ')}, (${atom.shapeMNK.join(', ')}), ${atom.aSrc}, ${mmaMajorLabel('A', atom.aMajor)}, ${mmaMajorLabel('B', atom.bMajor)})`;
    return;
  }
  const args = [];
  if (op.ab)  args.push(abDtype);
  if (op.acc) args.push(accDtype);
  args.push(`(16, 8, ${k})`);
  host.innerHTML =
    `<div class="cuo-result-line"><b>${op.label}(${args.join(', ')})</b></div>` +
    `<div class="cuo-result-line" style="color:#9ca3af">${op.ptx.replace('{K}', k)
        .replace(/\{acc\}/g, accDtype === 'half_t' ? 'f16' : 'f32')}</div>` +
    `<div class="cuo-result-line" style="color:#9ca3af">${op.note}</div>`;
}

function mmaRenderResult(tabId) {
  const s = mmaState[tabId];
  const [M, N, K] = s.shapeMNK;
  const abBits  = DTYPE_BITS[s.abDtype]  || 32;
  const accBits = DTYPE_BITS[s.accDtype] || 32;
  // Every Op here is dense, so elements-per-thread times the element width IS
  // the register count. (This is the line a sparse Op would have to opt out of,
  // its A operand being stored compressed.)
  if (s.tcgen05) {
    const per = s.cg === 2 ? 'per CTA of the pair' : 'in the CTA';
    const line = (name, L, rows, cols, what) =>
      `<div class="cuo-result-line">tv_layout_${name} = ${L.str}</div>` +
      `<div class="cuo-result-line" style="color:#9ca3af">&nbsp;&nbsp;over the ${rows}&times;${cols} ${what} tile &mdash; ` +
      `${L.numVal} element${L.numVal === 1 ? '' : 's'} ${per}, in ${L.space}` +
      `${L.space === 'SMEM' ? ` (descriptor, ${mmaMajorLabel(name, L.major)})` : ''}</div>`;
    document.getElementById(`${tabId}-mma-atom-result`).innerHTML =
      `<div class="cuo-result-line"><b>MMA_Atom&lt;${s.op.label}&gt;</b></div>` +
      `<div class="cuo-result-line">ThrID       = ${formatLayoutStr(s.thrId.shape, s.thrId.stride)}` +
      `<span style="color:#9ca3af"> &mdash; ${s.cg === 2
        ? 'a CTA pair; one thread of the leader CTA issues tcgen05.mma for both'
        : 'one CTA; a single thread issues tcgen05.mma'}</span></div>` +
      `<div class="cuo-result-line">Shape MNK   = (${M}, ${N}, ${K})</div>` +
      line('A', s.A, M, K, 'A (M&times;K)') +
      line('B', s.B, N, K, 'B (N&times;K)') +
      line('C', s.C, M, N, 'C (M&times;N)') +
      `<div class="cuo-result-line" style="color:#9ca3af">The thread mode is the CTA: ${s.cg === 2
        ? `CTA v owns rows [v&middot;${M / 2}, (v+1)&middot;${M / 2}) of A and C and rows [v&middot;${N / 2}, (v+1)&middot;${N / 2}) of B.`
        : 'the one CTA owns every element.'}</div>`;
    return;
  }
  const regs = (n, bits) =>
    ` = ${(n * bits) / 32} &times; 32-bit register${(n * bits) / 32 === 1 ? '' : 's'}`;
  const line = (name, L, rows, cols, what, bits) => L.space === 'SMEM'
    ? `<div class="cuo-result-line">tv_layout_${name} = ${L.str}</div>` +
      `<div class="cuo-result-line">${rows}×${cols} SMEM operand; descriptor, ${mmaMajorLabel(name, L.major)}; broadcast across threads.</div>`
    : `<div class="cuo-result-line">tv_layout_${name} = ${L.str}</div>` +
    `<div class="cuo-result-line" style="color:#9ca3af">&nbsp;&nbsp;over the ${rows}&times;${cols} ` +
    `${what} tile &mdash; ${L.numVal} element${L.numVal === 1 ? '' : 's'}/${s.warpgroup ? 'thread' : 'lane'}` +
    `${regs(L.numVal, bits)}</div>`;

  document.getElementById(`${tabId}-mma-atom-result`).innerHTML =
    `<div class="cuo-result-line"><b>MMA_Atom&lt;${s.op.label.replace('warp.', '')}&gt;</b></div>` +
    `<div class="cuo-result-line">ThrID       = ${formatLayoutStr(s.thrId.shape, s.thrId.stride)}` +
    `<span style="color:#9ca3af"> &mdash; ${s.warpgroup ? 'warpgroup-collective; wgmma.mma_async needs all 128 threads' : 'warp-collective; mma.sync.aligned needs all 32 lanes converged'}</span></div>` +
    `<div class="cuo-result-line">Shape MNK   = (${M}, ${N}, ${K})</div>` +
    line('A', s.A, M, K, 'A (M&times;K)', abBits) +
    line('B', s.B, N, K, 'B (N&times;K)', DTYPE_BITS[s.bDtype] || abBits) +
    line('C', s.C, M, N, 'C (M&times;N)', accBits) +
    `<div class="cuo-result-line" style="color:#9ca3af">${s.warpgroup
      ? 'RMEM operands show register ownership; SMEM operands are descriptor broadcasts.'
      : 'All three are bijections (size == cosize): every cell owned by exactly one lane.'}</div>`;
}

/** Matrix view fixes A/B/C to MK/KN/MN regardless of operand major modes.
 * The operand TV layouts are untouched. */
function toggleMmaAltView(tabId) {
  const s = mmaState[tabId];
  if (!s) return;
  s.altView = !s.altView;
  mmaRenderViz(tabId);
}

/** The `value` toggle, shared by all three grids. */
function toggleMmaValue(tabId) {
  const s = mmaState[tabId];
  if (!s) return;
  s.showValue = !s.showValue;
  mmaRenderViz(tabId);
}

// RMEM uses the shared TV renderer; descriptor operands use the shared
// colored-layout renderer with one color and optional logical offsets.
function mmaRenderViz(tabId) {
  const s = mmaState[tabId];
  if (!s) return;
  const [M, N, K] = s.shapeMNK;
  const labelMode = s.showValue ? 'value' : '';
  const panes = [
    ['a', 'A', s.A, M, K, 'M&times;K', s.abDtype,
     'The A operand. Lane <code>t</code> holds rows {t/4, t/4+8} and a run of k decided by t%4.'],
    ['b', 'B', s.B, N, K, 'N&times;K', s.bDtype || s.abDtype,
     'The B operand. Only one row per lane &mdash; B has no M extent, so the row group collapses.'],
    ['c', 'C', s.C, M, N, 'M&times;N', s.accDtype,
     'The accumulator. This is the layout your epilogue has to deal with, and the one ' +
     '<code>make_fragment_C</code> allocates.'],
  ];
  const host = document.getElementById(`${tabId}-mma-results`);
  if (host) host.classList.toggle('mma-alt', !!s.altView);
  const altBtn = document.getElementById(`${tabId}-mma-alt-btn`);
  if (altBtn) altBtn.classList.toggle('active', !!s.altView);

  for (const [side, name, L, rows, cols, dims, dtype, desc] of panes) {
    const btn = document.getElementById(`${tabId}-mma-${side}-val-btn`);
    if (btn) btn.classList.toggle('active', !!s.showValue);
    // In the quadrant view B is drawn K x N so its K axis meets A's and its N
    // axis meets C's. The LAYOUT is untouched: handing buildTVSVG the tile
    // (K, N):(N, 1) instead of (N, K):(1, N) re-reads the same offsets with the
    // axes swapped. The `value` overlay then needs its own cellIndex, since
    // buildTVSVG's default assumes the tile is col-major in its own codomain
    // and would print k + n*K where the layout's output is n + N*k.
    const rot = s.altView ? side === 'b' : ((s.warpgroup || s.tcgen05) && side !== 'c' && L.major === 'MN');
    const tileShape  = rot ? [cols, rows] : L.tile.shape;
    const displayDims = side === 'a' ? (rot ? 'K×M' : 'M×K') : side === 'b' ? (rot ? 'K×N' : 'N×K') : 'M×N';
    const space = L.space || 'RMEM';
    setMemorySpaceBadge(`${tabId}-mma-${side}-space`, space);
    const tileStride = rot ? [rows, 1] : L.tile.stride;
    const opts = rot ? { cellIndex: (m, n) => n + rows * m } : undefined;

    document.getElementById(`${tabId}-mma-${side}-title`).textContent =
      `${name} — ${tileShape[0]}×${tileShape[1]} ${dtype} (${displayDims}), ` +
      (s.tcgen05 ? (s.cg === 2 ? `${L.numVal} per CTA` : 'one CTA')
        : space === 'SMEM' ? 'descriptor' : `${L.numVal} per ${s.warpgroup ? 'thread' : 'lane'}`);
    document.getElementById(`${tabId}-mma-${side}-desc`).innerHTML =
      `${s.tcgen05 ? mmaTcgen05Desc(s, side, L)
        : s.warpgroup ? (space === 'SMEM' ? `Shared-memory operand, ${mmaMajorLabel(name, L.major)}. Logical tile; no per-thread register ownership.` : 'Register fragment distributed across 128 threads.')
        : desc}${rot ? ' Shown transposed.' : ''} ` +
      `<code>tv_layout_${name} = ${L.str}</code>`;
    const host = `${tabId}-mma-${side}-svg`;
    if (s.mode !== 'tv' && (s.tcgen05 || space !== 'SMEM')) {
      // A unit mode: who owns each cell, by warp / warpgroup / CTA. A WGMMA
      // shared-memory operand is a broadcast descriptor with no owner, so it
      // stays the uniform tile below; a tcgen05 operand is OWNED by a CTA even
      // in SMEM (each CTA of a pair stages its own half), so it is coloured.
      let grid = mtmOperandGrid({ tile: L.tile.shape, thr: new Layout(L.shape[0], L.stride[0]),
        val: new Layout(L.shape[1], L.stride[1]), frgSize: L.numVal, atomThreads: 1 });
      if (rot) grid = mtmTransposeGrid(grid);
      document.getElementById(host).innerHTML = mtmBuildSVG(grid, tileShape[0], tileShape[1], {
        cellIndex: rot ? opts.cellIndex : undefined, mode: s.mode,
        groupPrefix: {warp: 'W', warpgroup: 'WG', cta: 'CTA'}[s.mode],
        focus: s.highlightTid, showValue: s.showValue, sum: false });
    } else {
      document.getElementById(host).innerHTML =
        space === 'SMEM'
        ? buildColoredLayoutSVG(tileShape, tileStride, [], (m, n, offset) => ({bg: '#a7f3d0', text: s.showValue ? [String(offset)] : null}))
        : buildTVSVG(L.shape, L.stride, tileShape, tileStride, false, 'col',
                   s.highlightTid === undefined ? null : s.highlightTid, labelMode, opts);
    }
    applyZoomState(host);
  }
}

/** One tcgen05 operand's description line. */
function mmaTcgen05Desc(s, side, L) {
  const [M, N] = s.shapeMNK;
  const pair = s.cg === 2;
  if (side === 'a') return L.space === 'TMEM'
    ? `A read from tensor memory (K-major).${pair ? ` Each CTA's TMEM holds its own ${M / 2} rows.` : ''}`
    : `Shared-memory descriptor, ${mmaMajorLabel('A', L.major)}.${pair ? ` Each CTA stages its own ${M / 2} rows in its SMEM.` : ''}`;
  if (side === 'b') return `Shared-memory descriptor, ${mmaMajorLabel('B', L.major)}.` + (pair
    ? ` Each CTA stages ${N / 2} rows of B, but every row of C uses all ${N}: the instruction reads the peer CTA's half too.`
    : '');
  return `The accumulator, in tensor memory (TMEM), not registers.${pair ? ` Each CTA's TMEM holds its own ${M / 2} rows.` : ''}`;
}

/** Re-render for the highlight field. Goes through the full render, exactly as
 *  setMtcHighlight does, so the out-of-range warning is recomputed with it. */
function setMmaHighlight(tabId) {
  renderMakeMmaAtom(tabId);
}

function setMMA(tabId, opKey, ab, acc, k, n=64, aSrc='SMEM', aMajor='K', bMajor='K', bDtype=ab, m=128, cg=1) {
  const inputs = [opKey, ab || 'na', acc || 'na', String(k)];
  if (MMA_WARPGROUP_OPS[opKey]) inputs.push(String(n), aSrc, aMajor, bMajor, bDtype);
  if (MMA_TCGEN05_OPS[opKey]) inputs.push(String(n), aSrc, aMajor, bMajor, bDtype || 'na', String(m), String(cg));
  mmaAssignAtomInputs(tabId, 'mma', inputs);
  renderMakeMmaAtom(tabId);
}

function mmaReadAtomInputs(tabId, p = 'mma') {
  const read = key => document.getElementById(`${tabId}-${p}-${key}-input`).value;
  const op = read('op'), spec = MMA_ALL_OPS[op] || {};
  const typed = !!spec.ab;   // TF32 Ops imply their types and spell them `na`
  const inputs = [op, typed ? read('ab') || 'na' : 'na', typed ? read('acc') || 'na' : 'na', read('k')];
  if (MMA_WARPGROUP_OPS[op]) inputs.push(read('n'), read('asrc'), read('amajor'), read('bmajor'),
    op === 'wg_f16bf16' ? read('ab') : read('b'));
  if (MMA_TCGEN05_OPS[op]) inputs.push(read('n'), read('asrc'), read('amajor'), read('bmajor'),
    !typed ? 'na' : spec.independentB ? read('b') : read('ab'), read('m'), read('cg'));
  return inputs;
}

function exportMMA(tabId) {
  exportURL(`${tabId}-mma-export`, 'make_mma_atom', ...mmaReadAtomInputs(tabId));
}

/** Decode make_mma_atom URL fields: `[op, ab, acc, K]` for a warp MMA, plus the
 *  WGMMA tail `N, A source, A major, B major, B dtype`, plus `M, cta_group`
 *  for tcgen05. `opts.tcgen05` admits tcgen05 atoms. Only the tabs that draw
 *  them pass it: the other MMA tabs refuse a tcgen05 atom by name instead of
 *  misdrawing it while their support is being built. */
function mmaDecodeAtomInputs(inputs, opts = {}) {
  const [opKey, ab, acc, k, n, aSrc, aMajor, bMajor, bDtype, m, cg] = inputs;
  if (MMA_TCGEN05_OPS[opKey]) {
    if (!opts.tcgen05) throw new Error(`${MMA_TCGEN05_OPS[opKey].label} is not supported in this tab yet.`);
    if (inputs.length !== 11) throw new Error('tcgen05 MMAAtom requires N, operand source, major modes, B dtype, M and cta_group.');
    const atom = mmaTcgen05Atom(opKey, ab, acc, Number(k), Number(n), aSrc, aMajor, bMajor, bDtype, Number(m), Number(cg));
    atom.dtypes = mmaOperandDtypes(inputs);
    return { atom, op: MMA_TCGEN05_OPS[opKey] };
  }
  if (MMA_WARPGROUP_OPS[opKey]) {
    if (inputs.length !== 9) throw new Error('Warpgroup MMAAtom requires N, operand source, major modes and B dtype.');
    const atom = mmaWarpgroupAtom(opKey, ab, acc, Number(k), Number(n), aSrc, aMajor, bMajor, bDtype);
    atom.dtypes = mmaOperandDtypes(inputs);
    return { atom, op: MMA_WARPGROUP_OPS[opKey] };
  }
  if (!MMA_WARP_OPS[opKey]) throw new Error(`Unknown MMA Op "${opKey}".`);
  if (inputs.length !== 4) throw new Error('Unexpected warp MMAAtom parameters.');
  const atom = mmaWarpAtom(opKey, Number(k)), op = MMA_WARP_OPS[opKey];
  if (op.ab && (!op.ab.includes(ab) || !op.acc.includes(acc))) throw new Error('Unsupported MMAAtom dtype.');
  if (op.ab && ab === 'bfloat16_t' && acc !== 'float') throw new Error('bfloat16_t requires a float accumulator.');
  atom.dtypes = mmaOperandDtypes(inputs);
  return {atom, op};
}

function mmaAssignAtomInputs(tabId, p, inputs) {
  // Validate BEFORE touching a control, so a refused decode leaves the editor as it was.
  const {atom} = mmaDecodeAtomInputs(inputs, {tcgen05: MMA_TCGEN05_TABS.includes(p)});
  const [op,ab,acc,k,n,aSrc,aMajor,bMajor,bDtype,m,cg] = inputs;
  const write = (key,value) => { document.getElementById(`${tabId}-${p}-${key}-input`).value = String(value); };
  write('op',op);
  mmaSyncControls(tabId,op,p);
  if (atom.tcgen05) {
    // tcgen05 options chain: acc <- ab, M <- cta_group, A source <- cta_group/M,
    // A major <- A source, N's legal set <- cta_group/B major. A browser select
    // ignores a value missing from its options, so write and rebuild until
    // every dependency has been repopulated (three levels deep).
    for (let pass = 0; pass < 3; pass++) {
      for (const [key, value] of [['ab', ab], ['acc', acc], ['k', k], ['n', n], ['asrc', aSrc],
                                  ['amajor', aMajor], ['bmajor', bMajor], ['b', bDtype], ['m', m], ['cg', cg]])
        if (value !== 'na') write(key, value);
      mmaSyncControls(tabId, op, p);
    }
    return;
  }
  write('ab',ab === 'na' ? '' : ab);
  write('acc',acc === 'na' ? '' : acc);
  write('k',k);
  if (atom.warpgroup) {
    write('n',n); write('asrc',aSrc);
    mmaSyncControls(tabId,op,p); // Rebuild major modes after the source changes.
    write('amajor',aMajor); write('bmajor',bMajor); write('b',bDtype || ab);
  }
}

// `nested` omits the decoder and folded wrapper: inside an enclosing constructor's
// Manual construction, the atom fields sit beside its other parameters and the
// enclosing constructor's own decoder is the only import path.
// Every editor offers MMA_ALL_OPS; no consumer narrows the Op family.
function mmaAtomEditorMarkup({id,p,render,setOp,k=null,errorPrefix=p,nested=false}) {
  const fields = `
      <div class="form-group"><label>Op</label>
        <select id="${id}-${p}-op-input" onchange="${setOp || render}('${id}')">
          ${Object.entries(MMA_ALL_OPS).map(([key,op]) => `<option value="${key}">${op.label}</option>`).join('')}
        </select>
      </div>
      <div class="form-group" id="${id}-${p}-ab-group"><label id="${id}-${p}-ab-label">ab_dtype</label><select id="${id}-${p}-ab-input" onchange="${render}('${id}')"></select></div>
      <div class="form-group" id="${id}-${p}-acc-group"><label>acc_dtype</label><select id="${id}-${p}-acc-input" onchange="${render}('${id}')"></select></div>
      <div class="form-group" id="${id}-${p}-cg-group" style="display:none"><label>cta_group</label><select id="${id}-${p}-cg-input" onchange="${render}('${id}')"><option value="1">CtaGroup.ONE</option><option value="2">CtaGroup.TWO</option></select></div>
      <div class="form-group" id="${id}-${p}-m-group" style="display:none"><label>M</label><select id="${id}-${p}-m-input" onchange="${render}('${id}')"><option value="128">128</option></select></div>
      <div class="form-group"><label id="${id}-${p}-shape-label">shape_mnk</label><select id="${id}-${p}-k-input" onchange="${render}('${id}')">${k === null ? '' : `<option value="${k}">(16, 8, ${k})</option>`}</select></div>
      ${`<div class="form-group" id="${id}-${p}-n-group"><label>N</label><input type="number" id="${id}-${p}-n-input" value="64" min="8" max="256" step="8" onchange="${render}('${id}')"></div>`}
      ${[
        ['b','b_dtype',[]], ['asrc','A source',['SMEM','RMEM']],
        ['amajor','A major mode',['K','MN']], ['bmajor','B major mode',['K','MN']]
      ].map(([key,label,values]) => `<div class="form-group" id="${id}-${p}-${key}-group"><label>${label}</label><select id="${id}-${p}-${key}-input" onchange="${render}('${id}')">${values.map(v => `<option value="${v}">${v}</option>`).join('')}</select></div>`).join('')}`;
  if (nested) return fields;
  return `<button class="btn btn-render btn-decode" id="${id}-${p}-decode-atom" onclick="mmaDecodeAtomPasteboard('${id}','${p}','${render}','${errorPrefix}')">Decode from Pasteboard</button>
    <details class="cuo-section" id="${id}-${p}-atom-manual-construction"><summary>Manual construction</summary><div class="cuo-section-body">${fields}
    </div></details>`;
}

function mmaImportAtom(tabId, p, render, text) {
  const parsed = parsePastedKeyParam(text);
  if (!parsed || parsed.feature !== 'make_mma_atom') throw new Error('Paste a make_mma_atom URL or its query string.');
  if (p === 'mtm') mtmDecodeConstructor([
    ...parsed.inputs.slice(0,4),
    document.getElementById(`${tabId}-mtm-atomlayout-input`).value,
    document.getElementById(`${tabId}-mtm-perm-input`).value || 'na',
    ...parsed.inputs.slice(4)
  ]);
  mmaAssignAtomInputs(tabId, p, parsed.inputs);
  globalThis[render](tabId);
}

function mmaDecodeAtomPasteboard(tabId,p,render,errorPrefix=p) {
  return decodeFromPasteboard({tabId, errorId:`${tabId}-${errorPrefix}-error`, sources:['make_mma_atom'],
    message:'Paste the make_mma_atom URL or its query string:', importFn:text => mmaImportAtom(tabId,p,render,text)});
}
