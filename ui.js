// UI: SVG generation, DOM manipulation, tab management (shared infrastructure).
// Per-tab rendering, state, and HTML templates live under tabs/*.js.
// Depends on all functions from cute.js (loaded first).

// ═══════════════════════════════════════════════════════
//  SVG generation
// ═══════════════════════════════════════════════════════

const MAX_CELLS = 131072;
const LAYOUT_ROW_COLOR = '#dc2626';
const LAYOUT_COL_COLOR = '#1d4ed8';
const BASE_CS = 56;

function cellSize(M, N) {
  return Math.max(12, Math.min(BASE_CS, Math.floor(1200 / Math.max(M, N, 1))));
}

/** Pick CSS for the SVG. Default state fits by longest side so the whole viz
 *  is visible without scrolling. Zoomed state always fits the viz-box's WIDTH
 *  and lets the container scroll vertically if the viz is taller than fits —
 *  matches the natural "make this thing fill the column and let me scroll
 *  down" expectation, and keeps horizontal scrollbars out of grid layouts. */
function svgFitStyle(W, H, zoomed) {
  if (zoomed) {
    return 'width:100%;height:auto';
  }
  // Default: fit by longest side — always fully visible
  return W >= H
    ? 'width:100%;height:auto'
    : 'max-height:70vh;width:auto;max-width:100%';
}

/** After rendering SVG into a host, reapply zoom if host is zoomed. */
function applyZoomState(hostId) {
  const host = document.getElementById(hostId);
  if (!host || host.dataset.zoom !== 'true') return;
  const svg = host.querySelector('svg');
  if (svg) {
    const vb = svg.getAttribute('viewBox').split(' ').map(Number);
    svg.setAttribute('style', svgFitStyle(vb[2], vb[3], true));
  }
}

/** Toggle zoom on a viz host and update the SVG + button. */
function toggleZoom(hostId) {
  const host = document.getElementById(hostId);
  if (!host) return;
  const zoomed = host.dataset.zoom !== 'true';
  host.dataset.zoom = zoomed;
  const svg = host.querySelector('svg');
  if (svg) {
    const vb = svg.getAttribute('viewBox').split(' ').map(Number);
    svg.setAttribute('style', svgFitStyle(vb[2], vb[3], zoomed));
  }
  const btn = document.getElementById(hostId + '-zoom');
  if (btn) btn.textContent = zoomed ? 'Zoom out' : 'Zoom in';
}

/** Build cell label lines from a modes Set. Returns an array of strings. */
function buildCellLines(modes, offset, index, coord) {
  const lines = [];
  if (modes.size === 1) {
    if (modes.has('value')) lines.push(String(offset));
    else if (modes.has('index')) lines.push(String(index));
    else if (modes.has('coord')) lines.push(coord);
  } else {
    if (modes.has('value')) lines.push(`val=${offset}`);
    if (modes.has('index'))  lines.push(`idx=${index}`);
    if (modes.has('coord'))  lines.push(coord);
  }
  return lines;
}

/** Emit SVG <text> elements for cell labels, auto-fitting to cell size.
 *  cx, cy = cell center;  cs = cell size in px;  lines = array of strings;  fg = fill color. */
function cellTextSVG(cx, cy, lines, cs, fg) {
  // `fg` is either one colour for every line, or an array parallel to `lines`
  // — the latter lets one cell mix live and dimmed entries, which is what the
  // ldmatrix src grid needs (a broadcast lane's TxVx sits in the same cell as
  // the live lane's and must read as subordinate to it).
  const fgAt = (i) => (Array.isArray(fg) ? (fg[i] !== undefined ? fg[i] : fg[0]) : fg);
  const maxChars = Math.max(...lines.map(l => l.length));
  // ~0.6 char-width ratio for monospace; leave small padding
  const fsByWidth = (cs * 0.9) / (maxChars * 0.6);
  // total height of N lines = (N-1)*lineH + fs = (N-1)*fs*1.25 + fs = fs*(N*1.25 - 0.25)
  const fsByHeight = (cs * 0.9) / (lines.length * 1.25 - 0.25);
  const fs = Math.min(fsByWidth, fsByHeight, 14);
  if (fs < 1) return ''; // too small to render
  const lineH = fs * 1.25;
  const startY = cy - (lines.length - 1) * lineH / 2;
  let out = '';
  for (let i = 0; i < lines.length; i++) {
    out += `<text x="${cx}" y="${startY + i * lineH}" text-anchor="middle" dominant-baseline="middle"
      fill="${fgAt(i)}" font-size="${fs}" font-family="monospace">${lines[i]}</text>`;
  }
  return out;
}

/** Cell label for a layout that may be basis-strided. Integer layouts give the
 *  1-D offset as before; a coordinate (TMA-style) layout gives the COORDINATE it
 *  maps to, since its codomain is a coordinate and there is no offset to show.
 *  `parsed` is a parseLayout result, so it carries `.basis`, `.ndim`, `.origin`. */
function layoutValueLabel(parsed, m, n) {
  if (parsed.basis) {
    const out = basisAt(parsed.shape, parsed.stride, m, n, parsed.ndim || 2, parsed.origin);
    return `(${out.join(',')})`;
  }
  return String(layoutAt(parsed.shape, parsed.stride, m, n));
}

/** Output rank of a basis-strided layout, or 0 when the strides are ordinary.
 *  Computed once per grid rather than per cell. */
function basisNdimOf(stride) {
  return hasBasisStride(stride) ? Math.max(basisRank(stride), 2) : 0;
}

/** What a grid cell at (m, n) shows and is coloured by. A coordinate (TMA)
 *  layout maps to a COORDINATE, so its label is a tuple and its colour keys off
 *  output axis 0 — the same rule buildBasisLayoutSVG uses, which keeps an
 *  identity layout reading as horizontal bands and a transpose as vertical ones.
 *  `nd` is basisNdimOf(stride); 0 means the ordinary integer path. */
function cellValueAt(shape, stride, m, n, nd, origin) {
  if (nd) {
    const out = basisAt(shape, stride, m, n, nd, origin || null);
    return { label: `(${out.join(',')})`, key: out[0] };
  }
  const idx = layoutAt(shape, stride, m, n);
  return { label: idx, key: idx };
}

/** Normalize mode: accept a Set or legacy string, always return a Set. */
function toModeSet(mode) {
  if (mode instanceof Set) return mode;
  return new Set([mode || 'value']);
}

// Shared layout view: controls, frame, label behavior and SVG/zoom lifecycle.
// Tabs retain constructor/state ownership and supply their mode-change callback.
/** The user guide (docs/, published with the app by GitHub Pages): one page per
 *  tab, keyed like TAB_RENDER_FN. dom_smoke checks every tab has an existing page. */
const GUIDE_BASE_URL = 'https://kainzhong.github.io/CuTe-Layout-Visualizer/docs/';
const TAB_GUIDE_PAGES = {
  layout: 'basics/layout', tv: 'basics/tv', swizzle: 'basics/swizzle', index: 'basics/index_slice',
  composed_layout: 'basics/composed_layout',
  composition: 'operations/composition', complement: 'operations/complement', inverse: 'operations/inverse',
  divide: 'operations/logical_divide', zipped: 'operations/zipped_divide', local_tile: 'operations/local_tile',
  product: 'operations/logical_product', zipped_product: 'operations/zipped_product',
  blocked_product: 'operations/blocked_product', raked_product: 'operations/raked_product',
  domain_offset: 'operations/domain_offset',
  make_copy_atom: 'copy/make_copy_atom', make_tiled_copy: 'copy/make_tiled_copy',
  make_tiled_copy_tv: 'copy/make_tiled_copy_tv', make_tiled_copy_ab: 'copy/make_tiled_copy_abc',
  make_tmem_copy: 'copy/make_tmem_copy', retile: 'copy/retile', make_tiled_tma_atom: 'copy/make_tiled_tma_atom',
  tma_partition: 'copy/tma_partition', partition_sd: 'copy/partition_sd',
  make_mma_atom: 'mma/make_mma_atom', make_tiled_mma: 'mma/make_tiled_mma', partition_abc: 'mma/partition_abc',
  partition_shape_abc: 'mma/partition_shape_abc', make_fragment_abc: 'mma/make_fragment_abc', gemm: 'mma/gemm',
  make_smem_layout_a: 'utility/make_smem_layout', make_smem_layout_b: 'utility/make_smem_layout',
  make_smem_layout_epi: 'utility/make_smem_layout',
};

/** URL of a tab's user-guide page. */
function guideUrl(tab) {
  const page = TAB_GUIDE_PAGES[tab];
  if (!page) throw new Error(`No guide page for tab "${tab}".`);
  return `${GUIDE_BASE_URL}${page}.html`;
}

/** "Doc ↗" link placed inside a tab's <h2>, right after the title; it opens the
 *  tab's user-guide page (what the view means, with examples) in a new tab. */
function guideLink(tab) {
  return `<a class="guide-link" href="${guideUrl(tab)}" target="_blank" rel="noopener" title="Open this tab's guide: how to read the view, with examples">Doc &#8599;</a>`;
}

function layoutVisualizationControls({hostId, modeGroupId=`${hostId}-mode-btns`, onMode, extraControls=''}) {
  return `<span style="display:flex;align-items:center;gap:4px">
    <span class="mode-btn-group" id="${modeGroupId}">
      ${['value','index','coord'].map(mode=>`<button class="mode-btn${mode==='value'?' active':''}" onclick="${onMode(mode)}">${mode}</button>`).join('\n')}
    </span>
    <button class="mode-btn" id="${hostId}-zoom" onclick="toggleZoom('${hostId}')">Zoom in</button>
    ${extraControls}
  </span>`;
}

function layoutVisualization({hostId, title='', titleId='', modeGroupId, onMode, variant='comp', beforeGrid=''}) {
  const basics=variant==='basics';
  return `<div class="${basics?'visualization':'comp-viz-item'}">
    <div class="${basics?'viz-header':'comp-viz-header'}">
      <span class="${basics?'viz-title':'comp-viz-label'}"${titleId?` id="${titleId}"`:''}>${title}</span>
      ${layoutVisualizationControls({hostId,modeGroupId,onMode})}
    </div>
    ${beforeGrid}
    <div class="viz-box"><div id="${hostId}"></div></div>
  </div>`;
}

function toggleLayoutVisualizationMode(modes, mode) {
  if (!['value','index','coord'].includes(mode)) return;
  if (modes.has(mode)) {
    if (modes.size>1) modes.delete(mode);
  } else modes.add(mode);
}

function renderLayoutVisualization({hostId, modeGroupId=`${hostId}-mode-btns`, modes,
    shape, stride, basis=false, ndim, origin, offset=0, swizzle=null, colorFn=null, valueLabel=null, svg, selection=null}) {
  modes=toModeSet(modes);
  const host=document.getElementById(hostId);
  if (!host) return;
  if (svg !== undefined) host.innerHTML=svg;
  else if (basis && !selection && !colorFn) host.innerHTML=buildBasisLayoutSVG(shape,stride,ndim,origin,modes);
  else if (!basis && !offset && !swizzle && !colorFn && !valueLabel && !selection) host.innerHTML=buildLayoutSVG(shape,stride,modes);
  else host.innerHTML=buildColoredLayoutSVG(shape,stride,modes,(m,n,value,index)=>{
    if (basis) {
      const out=basisAt(shape,stride,m,n,ndim,origin), label=`(${out.join(',')})`;
      const lines=buildCellLines(modes,label,index,`(${m},${n})`);
      if (modes.size>1 && modes.has('coord')) lines[lines.length-1]=`crd=(${m},${n})`;
      return {bg:colorFn?colorFn(out):colorBW(out[0]),text:lines};
    }
    const physical=applySwizzleOffset(value+offset,swizzle);
    return {bg:colorFn?colorFn(physical):colorBW(physical),
      text:buildCellLines(modes,valueLabel?valueLabel(value,physical):physical,index,`(${m},${n})`)};
  },{selection});
  updateModeBtns(modeGroupId,modes);
  applyZoomState(hostId);
}

/** Shared row/column label styling, including Logical Divide's selections. */
function layoutAxisLabelSVG(axis,index,{cs,margin,axisFs},selection={}) {
  selection=selection || {};
  const col=axis==='col', selected=!!(col?selection.cols:selection.rows)?.has(index);
  const color=selected?(col?selection.colColor:selection.rowColor) || '#f59e0b':'#555';
  const x=col?margin+(index+0.5)*cs:margin*0.5;
  const y=col?margin*0.55:margin+(index+0.5)*cs;
  return `<text x="${x}" y="${y}" text-anchor="middle" dominant-baseline="middle"
    fill="${color}" font-size="${axisFs}" font-weight="${selected?'bold':'normal'}" font-family="monospace">${index}</text>`;
}

/** Build axis-label and grid SVG for a regular layout.
 *  mode: 'value' (default) shows layout output, 'index' shows 1-D coordinate,
 *  'coord' shows (m,n).
 *  cellTextColor: if set, overrides the default luminance-based cell text color
 *                 (used to draw tiler cells with an accent color).
 *  allCellsEdgeColor: if set, draws a colored border around every cell
 *                    (used to mark all cells as "anchors" in complement viz). */
/** Draw a basis-strided ("coordinate") layout: every cell shows the COORDINATE
 *  the layout maps it to, rather than a 1-D offset. Colour keys off output axis
 *  0, so which logical mode feeds which output dimension is visible at a glance
 *  — identity gives horizontal bands, a transpose gives vertical ones.
 *
 *  `origin` is the iterator's value (the `(0,0) o ...` prefix): the constant
 *  that slicing accumulates, added to every cell. */
function buildBasisLayoutSVG(shape, stride, ndim, origin, modes) {
  modes = toModeSet(modes);
  const [M, N] = productEach(shape);
  if (M * N > MAX_CELLS)
    return errSVG(`Grid too large: ${M}\u00d7${N} = ${M*N} cells (max ${MAX_CELLS})`);
  if (M === 0 || N === 0) return errSVG(`Empty grid: ${M}\u00d7${N}`);

  const cs = cellSize(M, N);
  const margin = cs;
  const W = margin + N * cs;
  const H = margin + M * cs;
  const axisFs = Math.max(8, Math.min(14, Math.floor(cs * 0.38)));
  let body = '';
  for (let n = 0; n < N; n++) {
    body += `<text x="${margin + (n + 0.5) * cs}" y="${margin * 0.55}" text-anchor="middle"
      dominant-baseline="middle" fill="#555" font-size="${axisFs}" font-family="monospace">${n}</text>`;
  }
  for (let m = 0; m < M; m++) {
    body += `<text x="${margin * 0.5}" y="${margin + (m + 0.5) * cs}" text-anchor="middle"
      dominant-baseline="middle" fill="#555" font-size="${axisFs}" font-family="monospace">${m}</text>`;
  }
  for (let m = 0; m < M; m++) {
    for (let n = 0; n < N; n++) {
      const out = basisAt(shape, stride, m, n, ndim, origin);
      const flatI = m + n * M;
      // Same prefixing rule as buildCellLines: bare when one mode is on, tagged
      // when several are, because here `value` and `coord` are BOTH tuples and
      // would otherwise be indistinguishable.
      const val = `(${out.join(',')})`;
      const wanted = modes.size === 0 ? new Set(['value']) : modes;
      const lines = [];
      if (wanted.size === 1) {
        if (wanted.has('value')) lines.push(val);
        else if (wanted.has('index')) lines.push(String(flatI));
        else if (wanted.has('coord')) lines.push(`(${m},${n})`);
      } else {
        if (wanted.has('value')) lines.push(`val=${val}`);
        if (wanted.has('index')) lines.push(`idx=${flatI}`);
        if (wanted.has('coord')) lines.push(`crd=(${m},${n})`);
      }
      const bg = colorBW(out[0]);
      const fg = textOnBG(bg);
      const x = margin + n * cs, y = margin + m * cs;
      body += `<rect x="${x}" y="${y}" width="${cs}" height="${cs}"
        fill="${bg}" stroke="#ccc" stroke-width="0.5"/>`;
      body += cellTextSVG(x + cs/2, y + cs/2, lines, cs, fg);
    }
  }
  return `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg" style="${svgFitStyle(W, H)}">
    <rect width="${W}" height="${H}" fill="white"/>
    ${body}
  </svg>`;
}

function buildLayoutSVG(shape, stride, mode, cellTextColor, allCellsEdgeColor) {
  const modes = toModeSet(mode);
  const _nd = basisNdimOf(stride);
  const [M, N] = productEach(shape);
  if (M * N > MAX_CELLS)
    return errSVG(`Grid too large: ${M}\u00d7${N} = ${M*N} cells (max ${MAX_CELLS})`);
  if (M === 0 || N === 0)
    return errSVG(`Empty grid: ${M}\u00d7${N}`);

  const cs = cellSize(M, N);
  const margin = cs;
  const W = margin + N * cs;
  const H = margin + M * cs;
  const axisFs = Math.max(8, Math.min(14, Math.floor(cs * 0.38)));

  let body = '';

  for (let n = 0; n < N; n++) {
    const cx = margin + (n + 0.5) * cs;
    body += `<text x="${cx}" y="${margin * 0.55}" text-anchor="middle" dominant-baseline="middle"
      fill="#555" font-size="${axisFs}" font-family="monospace">${n}</text>`;
  }
  for (let m = 0; m < M; m++) {
    const cy = margin + (m + 0.5) * cs;
    body += `<text x="${margin * 0.5}" y="${cy}" text-anchor="middle" dominant-baseline="middle"
      fill="#555" font-size="${axisFs}" font-family="monospace">${m}</text>`;
  }

  for (let m = 0; m < M; m++) {
    for (let n = 0; n < N; n++) {
      const cv = cellValueAt(shape, stride, m, n, _nd);
      const flatI = m + n * M;
      const lines = buildCellLines(modes, cv.label, flatI, `(${m},${n})`);
      const bg  = colorBW(cv.key);
      const fg  = cellTextColor || textOnBG(bg);
      const x = margin + n * cs;
      const y = margin + m * cs;
      body += `<rect x="${x}" y="${y}" width="${cs}" height="${cs}"
        fill="${bg}" stroke="#ccc" stroke-width="0.5"/>`;
      body += cellTextSVG(x + cs/2, y + cs/2, lines, cs, fg);
      if (allCellsEdgeColor) {
        body += `<rect x="${x}" y="${y}" width="${cs}" height="${cs}"
          fill="none" stroke="${allCellsEdgeColor}" stroke-width="3"/>`;
      }
    }
  }

  return `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg" style="${svgFitStyle(W, H)}">
    <rect width="${W}" height="${H}" fill="white"/>
    ${body}
  </svg>`;
}

/** Build axis-label and grid SVG for a TV layout. */
function buildTVSVG(tvShape, tvStride, tileShape, tileStride, showOffset, underlyingLayout, highlightTid, labelMode, opts) {
  // labelMode === 'value' → show the TV layout's output at each cell, i.e. the
  // col-major flat position (m + n*M). Anything else (including '' / undefined)
  // → no cell text. Thread id remains encoded by cell color.
  const showIdx = labelMode === 'value';
  // opts.dimTids  — Set of thread ids drawn in transparent grey. A DISABLED
  //   thread is one the layout still maps (layouts are total functions) but
  //   whose contribution the instruction discards: ldmatrix.x1 takes addresses
  //   from lanes 0-7 only, and CuTe encodes the other 24 as a stride-0 alias.
  //   They must be visible — they are why size(layout) exceeds cosize — but
  //   must not read as ordinary owners of the cell.
  // opts.cellIndex — override for the `value` label. The default is the
  //   col-major flat position, which is right for a col-major tile; a tile that
  //   is row-major in its own codomain (the ldmatrix atom) passes its own.
  opts = opts || {};
  const dimTids = opts.dimTids || null;
  const isDim = (tid) => !!(dimTids && dimTids.has(tid));
  underlyingLayout = underlyingLayout || 'col';
  // highlightTid is a number, a predicate (tid, vid) -> bool (e.g. "is in
  // warp w", or a value-range filter), or null. When set, only cells with a
  // matching entry are shown in full color; all others are dimmed.
  if (highlightTid === undefined) highlightTid = null;
  const isHighlighted = typeof highlightTid === 'function' ? highlightTid : (tid => tid === highlightTid);
  if (!Array.isArray(tvShape) || tvShape.length < 2)
    throw new Error('TV layout must be rank 2: (num_threads, num_values):...');

  const numT = product(tvShape[0]);
  const numV = product(tvShape[1]);
  const M    = product(tileShape[0]);
  const N    = product(tileShape[1]);

  function scalarStride(s) {
    if (typeof s === 'number') return s;
    if (Array.isArray(s)) return scalarStride(s[0]);
    throw new Error('Cannot extract scalar stride from: ' + JSON.stringify(s));
  }
  const sm = scalarStride(tileStride[0]);
  const sn = scalarStride(tileStride[1]);

  if (M * N > MAX_CELLS)
    return errSVG(`Tile too large: ${M}\u00d7${N} = ${M*N} cells (max ${MAX_CELLS})`);
  if (M === 0 || N === 0)
    return errSVG(`Empty tile: ${M}\u00d7${N}`);
  if (numT * numV > 65536)
    return errSVG(`Too many thread\u00d7value combinations: ${numT}\u00d7${numV}`);

  const grid = Array.from({length: M}, () => Array.from({length: N}, () => []));
  for (let tid = 0; tid < numT; tid++) {
    for (let vid = 0; vid < numV; vid++) {
      const c0  = unflatten(tid, tvShape[0]);
      const c1  = unflatten(vid, tvShape[1]);
      const idx = crd2idx(c0, tvShape[0], tvStride[0]) +
                  crd2idx(c1, tvShape[1], tvStride[1]);
      const m = Math.floor(idx / sm) % M;
      const n = Math.floor(idx / sn) % N;
      if (m >= 0 && m < M && n >= 0 && n < N) {
        // Memory offset of cell (m, n) in the underlying data tensor.
        // Row-major: m*N + n. Col-major: m + n*M.
        const offset = underlyingLayout === 'row' ? (m * N + n) : (m + n * M);
        grid[m][n].push({ tid, vid, offset });
      }
    }
  }

  const cs     = cellSize(M, N);
  const margin = cs;
  const W      = margin + N * cs;
  const H      = margin + M * cs;
  const axisFs = Math.max(7, Math.min(12, Math.floor(cs * 0.26)));

  let body = '';

  for (let n = 0; n < N; n++) {
    const cx = margin + (n + 0.5) * cs;
    body += `<text x="${cx}" y="${margin * 0.55}" text-anchor="middle" dominant-baseline="middle"
      fill="#555" font-size="${axisFs}" font-family="monospace">${n}</text>`;
  }
  for (let m = 0; m < M; m++) {
    const cy = margin + (m + 0.5) * cs;
    body += `<text x="${margin * 0.5}" y="${cy}" text-anchor="middle" dominant-baseline="middle"
      fill="#555" font-size="${axisFs}" font-family="monospace">${m}</text>`;
  }

  for (let m = 0; m < M; m++) {
    for (let n = 0; n < N; n++) {
      const x = margin + n * cs;
      const y = margin + m * cs;
      const entries = grid[m][n];
      // If a highlight tid is set and no entry in this cell matches, dim it.
      const dimmed = highlightTid !== null
        && entries.length > 0
        && !entries.some(e => isHighlighted(e.tid, e.vid));
      const idxLabel = String(opts.cellIndex ? opts.cellIndex(m, n) : (m + n * M));
      // Live entries decide the cell's identity; disabled ones ride along.
      const live = entries.filter(e => !isDim(e.tid));
      const dead = entries.filter(e => isDim(e.tid));

      if (entries.length === 0) {
        body += `<rect x="${x}" y="${y}" width="${cs}" height="${cs}"
          fill="#f0f0f0" stroke="#ccc" stroke-width="0.5"/>`;
        body += cellTextSVG(x + cs/2, y + cs/2, ['\u2014'], cs, '#bbb');
      } else if (entries.length === 1 && live.length === 1) {
        const { tid, vid } = entries[0];
        const bg = dimmed ? '#f0f0f0' : colorTV(tid);
        const fg = dimmed ? '#bbb' : '#111';
        body += `<rect x="${x}" y="${y}" width="${cs}" height="${cs}"
          fill="${bg}" stroke="#ccc" stroke-width="0.5"/>`;
        // T/V labels always visible; 'value' picker adds the flat position
        // (= the TV layout's output at this cell) on top.
        const lines = [`T${tid}`, `V${vid}`];
        if (showIdx) lines.push(idxLabel);
        body += cellTextSVG(x + cs/2, y + cs/2, lines, cs, fg);
      } else {
        // A cell claimed more than once. That is a COLLISION only when two
        // enabled threads claim it — several disabled threads aliasing onto a
        // live one is broadcast, which is the normal, correct shape of a
        // stride-0 thread mode and must not be flagged red.
        const collide = live.length > 1;
        const bg = dimmed ? '#f0f0f0'
                 : live.length ? colorTV(live[0].tid) : '#f7f8fa';
        const stroke = (dimmed || !collide) ? '#ccc' : '#e53e3e';
        const sw = (dimmed || !collide) ? 0.5 : 1.5;
        body += `<rect x="${x}" y="${y}" width="${cs}" height="${cs}"
          fill="${bg}" stroke="${stroke}" stroke-width="${sw}"/>`;
        const ordered = [...live, ...dead];
        const lines = ordered.map(e => `T${e.tid}/V${e.vid}`);
        const fills = ordered.map(e => dimmed ? '#bbb' : (isDim(e.tid) ? TV_DISABLED_FG : '#111'));
        if (showIdx) { lines.push(idxLabel); fills.push(dimmed ? '#bbb' : '#111'); }
        body += cellTextSVG(x + cs/2, y + cs/2, lines, cs, fills);
      }
    }
  }

  return `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg" style="${svgFitStyle(W, H)}">
    <rect width="${W}" height="${H}" fill="white"/>
    ${body}
  </svg>`;
}

/** Like buildLayoutSVG but cells NOT in highlightSet are greyed out. */
function buildHighlightedLayoutSVG(shape, stride, highlightSet, mode, edgeSet, shadowMap) {
  const modes = toModeSet(mode);
  const _nd = basisNdimOf(stride);
  const [M, N] = productEach(shape);
  if (M * N > MAX_CELLS) return errSVG(`Grid too large: ${M}x${N}`);
  if (M === 0 || N === 0) return errSVG(`Empty grid: ${M}x${N}`);

  const cs = cellSize(M, N);
  const margin = cs;
  const W = margin + N * cs;
  const H = margin + M * cs;
  const axisFs = Math.max(8, Math.min(14, Math.floor(cs * 0.38)));

  let body = '';

  for (let n = 0; n < N; n++) {
    const cx = margin + (n + 0.5) * cs;
    body += `<text x="${cx}" y="${margin * 0.55}" text-anchor="middle" dominant-baseline="middle"
      fill="#555" font-size="${axisFs}" font-family="monospace">${n}</text>`;
  }
  for (let m = 0; m < M; m++) {
    const cy = margin + (m + 0.5) * cs;
    body += `<text x="${margin * 0.5}" y="${cy}" text-anchor="middle" dominant-baseline="middle"
      fill="#555" font-size="${axisFs}" font-family="monospace">${m}</text>`;
  }

  for (let m = 0; m < M; m++) {
    for (let n = 0; n < N; n++) {
      const flatPos = m + n * M;
      const cv = cellValueAt(shape, stride, m, n, _nd);
      const idx = cv.key;
      const x = margin + n * cs;
      const y = margin + m * cs;
      const lit = highlightSet.has(flatPos);
      const shadowSrc = (!lit && shadowMap) ? shadowMap.get(idx) : undefined;
      const inShadow = shadowSrc !== undefined;

      let bg, fg, stroke, sw, fillOpacity;
      if (lit) {
        bg = colorHighlight(idx);
        fg = textOnBG(bg);
        stroke = '#1e3a5f';
        sw = 2;
        fillOpacity = 1;
      } else if (inShadow) {
        // Same color as the corresponding cell in the original R tile, faded
        bg = colorHighlight(shadowSrc);
        fg = '#555';
        stroke = '#ccc';
        sw = 0.5;
        fillOpacity = 0.35;
      } else {
        bg = '#e8e8e8';
        fg = '#bbb';
        stroke = '#ddd';
        sw = 0.5;
        fillOpacity = 1;
      }

      body += `<rect x="${x}" y="${y}" width="${cs}" height="${cs}"
        fill="${bg}" fill-opacity="${fillOpacity}" stroke="${stroke}" stroke-width="${sw}"/>`;
      const lines = buildCellLines(modes, cv.label, flatPos, `(${m},${n})`);
      body += cellTextSVG(x + cs/2, y + cs/2, lines, cs, fg);
      // If this cell's offset is in the edge set (complement anchor), draw an edge marker
      if (edgeSet && edgeSet.has(idx)) {
        body += `<rect x="${x}" y="${y}" width="${cs}" height="${cs}"
          fill="none" stroke="#f59e0b" stroke-width="3"/>`;
      }
    }
  }

  return `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg" style="${svgFitStyle(W, H)}">
    <rect width="${W}" height="${H}" fill="white"/>
    ${body}
  </svg>`;
}

/** Render a pre-computed 2-D grid of values (used for composition result R). */
function buildGridSVG(grid, M, N, mode) {
  const modes = toModeSet(mode);
  if (M * N > MAX_CELLS) return errSVG(`Grid too large: ${M}x${N}`);
  if (M === 0 || N === 0) return errSVG(`Empty grid: ${M}x${N}`);

  const cs = cellSize(M, N);
  const margin = cs;
  const W = margin + N * cs;
  const H = margin + M * cs;
  const axisFs = Math.max(8, Math.min(14, Math.floor(cs * 0.38)));

  let body = '';

  for (let n = 0; n < N; n++) {
    const cx = margin + (n + 0.5) * cs;
    body += `<text x="${cx}" y="${margin * 0.55}" text-anchor="middle" dominant-baseline="middle"
      fill="#555" font-size="${axisFs}" font-family="monospace">${n}</text>`;
  }
  for (let m = 0; m < M; m++) {
    const cy = margin + (m + 0.5) * cs;
    body += `<text x="${margin * 0.5}" y="${cy}" text-anchor="middle" dominant-baseline="middle"
      fill="#555" font-size="${axisFs}" font-family="monospace">${m}</text>`;
  }

  for (let m = 0; m < M; m++) {
    for (let n = 0; n < N; n++) {
      const cell = grid[m][n];
      // Composition of a coordinate (TMA) layout produces coordinates, not
      // offsets, so a cell may be a tuple. Colour keys off output axis 0.
      const isCrd = Array.isArray(cell);
      const idx = isCrd ? cell[0] : cell;
      const flatI = m + n * M;
      const lines = buildCellLines(modes, isCrd ? `(${cell.join(',')})` : cell, flatI, `(${m},${n})`);
      const bg = colorHighlight(idx);
      const fg = textOnBG(bg);
      const x = margin + n * cs;
      const y = margin + m * cs;
      body += `<rect x="${x}" y="${y}" width="${cs}" height="${cs}"
        fill="${bg}" stroke="#1e3a5f" stroke-width="2"/>`;
      body += cellTextSVG(x + cs/2, y + cs/2, lines, cs, fg);
    }
  }

  return `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg" style="${svgFitStyle(W, H)}">
    <rect width="${W}" height="${H}" fill="white"/>
    ${body}
  </svg>`;
}

/** Render a 2-D layout with a caller-supplied per-cell style resolver.
 *  `cellFn(m, n, offset)` returns `{ bg?, fg?, stroke?, sw?, text? }`:
 *    text === null     → no cell text
 *    text === [strs]   → use these strings
 *    text === undefined → default label from `modes` (value / index / coord)
 *  `opts.overlay(geom)` returns raw SVG appended after the cells, with
 *  `geom = { cs, margin, W, H, M, N }`. Use it for anything drawn ACROSS cells —
 *  a tile boundary is a line, not a property of the cells it separates, and
 *  per-cell strokes can only approximate one.
 *  `opts.pixelScale` (default 1) forces the SVG to render at `pixelScale ×`
 *  its natural pixel size (square cells preserved). Values > 1 bypass the
 *  default `width:100%` fit, which means the containing `.viz-box` may need
 *  to scroll horizontally when the tensor is wider than the container —
 *  this is the only way to get both "bigger cells" and "square cells" since
 *  `width:100%` fundamentally couples cell size to container width.
 *  Used by the Copy Atom visualizations. */
function buildColoredLayoutSVG(shape, stride, modes, cellFn, opts) {
  opts = opts || {};
  modes = toModeSet(modes);
  const [M, N] = productEach(shape);
  if (M * N > MAX_CELLS)
    return errSVG(`Grid too large: ${M}×${N} = ${M*N} cells (max ${MAX_CELLS})`);
  if (M === 0 || N === 0)
    return errSVG(`Empty grid: ${M}×${N}`);

  const cs = cellSize(M, N);
  const margin = cs;
  const W = margin + N * cs;
  const H = margin + M * cs;
  const axisFs = Math.max(8, Math.min(14, Math.floor(cs * 0.38)));
  let body = '';

  for (let n=0;n<N;n++) body+=layoutAxisLabelSVG('col',n,{cs,margin,axisFs},opts.selection);
  for (let m=0;m<M;m++) body+=layoutAxisLabelSVG('row',m,{cs,margin,axisFs},opts.selection);

  for (let m = 0; m < M; m++) {
    for (let n = 0; n < N; n++) {
      const offset = layoutAt(shape, stride, m, n);
      const flatI = m + n * M;
      const style = cellFn(m, n, offset, flatI) || {};
      const bg = style.bg || '#f0f0f0';
      const stroke = style.stroke || '#ccc';
      const sw = (style.sw != null) ? style.sw : 0.5;
      const x = margin + n * cs;
      const y = margin + m * cs;
      body += `<rect x="${x}" y="${y}" width="${cs}" height="${cs}"
        fill="${bg}" stroke="${stroke}" stroke-width="${sw}"/>`;
      let lines;
      if (style.text === null)            lines = null;
      else if (Array.isArray(style.text)) lines = style.text;
      else                                 lines = buildCellLines(modes, offset, flatI, `(${m},${n})`);
      if (lines && lines.length > 0) {
        const fg = style.fg || textOnRGB(bg);
        body += cellTextSVG(x + cs/2, y + cs/2, lines, cs, fg);
      }
    }
  }

  const overlay = (typeof opts.overlay === 'function')
    ? opts.overlay({ cs, margin, W, H, M, N }) : '';

  const selection=opts.selection || {};
  const selectedCells=[...(selection.edgeCells || [])].filter(i=>Number.isInteger(i) && i>=0 && i<M*N);
  const selectedOverlay=selectedCells.map(i=>{
    const m=i%M, n=Math.floor(i/M), x=margin+n*cs, y=margin+m*cs;
    return `<path class="layout-selection" data-row="${m}" data-col="${n}" d="M ${x} ${y} h ${cs} v ${cs} h ${-cs} Z" fill="none" stroke="${selection.edgeColor || '#f59e0b'}" stroke-width="3" pointer-events="none"><title>Selected element</title></path>`;
  }).join('');
  const scale = opts.pixelScale || 1;
  const styleStr = scale > 1
    ? `width:${Math.round(W * scale)}px;height:${Math.round(H * scale)}px;max-width:none;max-height:none;display:block;margin:0 auto`
    : svgFitStyle(W, H);

  return `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg" style="${styleStr}">
    <rect width="${W}" height="${H}" fill="white"/>
    ${body}
    ${overlay}
    ${selectedOverlay}
  </svg>`;
}

function errSVG(msg) {
  return `<svg viewBox="0 0 400 60" xmlns="http://www.w3.org/2000/svg" style="width:100%;height:auto">
    <rect width="400" height="60" fill="white"/>
    <text x="10" y="35" fill="#e53e3e" font-size="13" font-family="monospace">${msg}</text>
  </svg>`;
}

/** Like buildLayoutSVG, but the background color comes from a per-cell
 *  tile index (via `tileIdxFn(m, n)` returning an integer or null).
 *  Cells with null/undefined tileIdx are rendered in grey.
 *
 *  `selection` (optional) marks "first tile" picks on top of the coloring:
 *    - edgeCells: Set<flatPos>  — draw amber 3px borders on these cells
 *    - rows:      Set<m>        — highlight these row axis labels
 *    - cols:      Set<n>        — highlight these column axis labels
 */
function buildTiledLayoutSVG(shape, stride, mode, tileIdxFn, selection) {
  const modes = toModeSet(mode);
  const _nd = basisNdimOf(stride);
  const [M, N] = productEach(shape);
  if (M * N > MAX_CELLS)
    return errSVG(`Grid too large: ${M}\u00d7${N} = ${M*N} cells (max ${MAX_CELLS})`);
  if (M === 0 || N === 0)
    return errSVG(`Empty grid: ${M}\u00d7${N}`);

  selection = selection || {};
  const edgeCells = selection.edgeCells || null;
  const edgeColor = selection.edgeColor || '#f59e0b';

  const cs = cellSize(M, N);
  const margin = cs;
  const W = margin + N * cs;
  const H = margin + M * cs;
  const axisFs = Math.max(8, Math.min(14, Math.floor(cs * 0.38)));

  let body = '';

  for (let n=0;n<N;n++) body+=layoutAxisLabelSVG('col',n,{cs,margin,axisFs},selection);
  for (let m=0;m<M;m++) body+=layoutAxisLabelSVG('row',m,{cs,margin,axisFs},selection);

  for (let m = 0; m < M; m++) {
    for (let n = 0; n < N; n++) {
      const idx = cellValueAt(shape, stride, m, n, _nd).label;
      const flatI = m + n * M;
      const lines = buildCellLines(modes, idx, flatI, `(${m},${n})`);
      const tileIdx = tileIdxFn(m, n);
      const inTile = tileIdx !== null && tileIdx !== undefined;
      const bg = inTile ? colorHighlight(tileIdx) : '#e8e8e8';
      const fg = inTile ? textOnBG(bg) : '#bbb';
      const x = margin + n * cs;
      const y = margin + m * cs;
      body += `<rect x="${x}" y="${y}" width="${cs}" height="${cs}"
        fill="${bg}" stroke="#ccc" stroke-width="0.5"/>`;
      body += cellTextSVG(x + cs/2, y + cs/2, lines, cs, fg);
      if (edgeCells && edgeCells.has(flatI)) {
        body += `<rect x="${x}" y="${y}" width="${cs}" height="${cs}"
          fill="none" stroke="${edgeColor}" stroke-width="3"/>`;
      }
    }
  }

  return `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg" style="${svgFitStyle(W, H)}">
    <rect width="${W}" height="${H}" fill="white"/>
    ${body}
  </svg>`;
}

// ═══════════════════════════════════════════════════════
//  Multi-tab management
// ═══════════════════════════════════════════════════════

// ═══════════════════════════════════════════════════════
//  Render shortcut (Cmd/Ctrl + Enter)
// ═══════════════════════════════════════════════════════

/** Inner-tab name -> its render function's global name. The `data-tab`
 *  attribute on each `.tab` div is the key, so adding a tab means adding one
 *  entry here as well as to `modeIndex` in switchInnerTab. */
const TAB_RENDER_FN = {
  domain_offset: 'renderDomainOffset',
  make_smem_layout_a: 'renderSmemLayoutA',
  make_smem_layout_b: 'renderSmemLayoutB',
  make_smem_layout_epi: 'renderSmemLayoutEpi',
  layout:             'renderLayout',
  index:              'renderIndex',
  composed_layout:    'renderComposedLayout',
  tv:                 'renderTV',
  swizzle:            'renderSwizzle',
  composition:        'renderComposition',
  complement:         'renderComplementFeature',
  inverse:            'renderInverse',
  divide:             'renderLogicalDivide',
  zipped:             'renderZippedDivide',
  local_tile:         'renderLocalTile',
  product:            'renderLogicalProduct',
  zipped_product:     'renderZippedProduct',
  blocked_product:    'renderBlockedProduct',
  raked_product:      'renderRakedProduct',
  make_copy_atom:     'renderMakeCopyAtom',
  make_tiled_copy:    'renderMakeTiledCopy',
  make_tiled_copy_tv: 'renderMakeTiledCopyTv',
  make_tiled_tma_atom: 'renderMakeTiledTmaAtom',
  tma_partition:      'renderTmaPartition',
  partition_sd:       'renderPartitionSD',
  make_mma_atom:      'renderMakeMmaAtom',
  make_tiled_mma:     'renderMakeTiledMma',
  partition_abc:      'renderPartitionABC',
  partition_shape_abc: 'renderPartitionShapeABC',
  make_fragment_abc:  'renderMakeFragmentABC',
  make_tiled_copy_ab: 'renderMakeTiledCopyAB',
  make_tmem_copy: 'renderMakeTmemCopy',
  retile: 'renderRetile',
  gemm: 'renderGemm',
};

/** True on Apple platforms, where the modifier is ⌘ rather than Ctrl. */
function isMacPlatform() {
  const p = (navigator.userAgentData && navigator.userAgentData.platform) ||
            navigator.platform || navigator.userAgent || '';
  return /mac|iphone|ipad|ipod/i.test(p);
}

/** Plain-text label for the render shortcut, matching the user's platform. */
function renderShortcutLabel() {
  return isMacPlatform() ? '\u2318\u21A9' : 'Ctrl+\u21A9';
}

/** The same shortcut as <kbd> chips, for embedding in a button's label. */
function renderShortcutKeys() {
  const mod = isMacPlatform() ? '\u2318' : 'Ctrl';
  return `<kbd>${mod}</kbd><kbd>\u21A9</kbd>`;
}

/** Run the render function of whichever inner tab is currently visible in the
 *  active outer tab. Returns false when there is nothing to render. */
function renderActiveInnerTab() {
  if (!activeOuterTabId) return false;
  const panel = document.getElementById(`${activeOuterTabId}-panel`);
  if (!panel) return false;
  const tab = panel.querySelector('.tab.active');
  const name = tab && tab.getAttribute('data-tab');
  const fn = name && window[TAB_RENDER_FN[name]];
  if (typeof fn !== 'function') return false;
  fn(activeOuterTabId);
  return true;
}

// Cmd+Enter (mac) / Ctrl+Enter renders without scrolling down to the button.
// preventDefault matters inside the multi-line tiler <textarea>s, where Enter
// would otherwise insert a newline before we ever see it.
document.addEventListener('keydown', (e) => {
  if (e.key !== 'Enter' || !(e.metaKey || e.ctrlKey) || e.altKey || e.shiftKey) return;
  e.preventDefault();
  renderActiveInnerTab();
});

/** Fold the keyboard hint into every "Render" button's own label in `root`, so
 *  it reads `Render (or press ⌘↵)`. Done here, once per new panel, so tabs
 *  don't each have to remember it — and so the modifier follows the user's
 *  platform. Buttons whose label is a variant ("Render Inverse", "Render
 *  complement") are toggles, not the tab's main render, and are skipped.
 *  `data-kbd-hint` makes this idempotent if a panel is ever re-decorated. */
function attachRenderHints(root) {
  root.querySelectorAll('button').forEach(btn => {
    if (btn.hasAttribute('data-kbd-hint') || btn.textContent.trim() !== 'Render') return;
    btn.setAttribute('data-kbd-hint', '');
    btn.innerHTML =
      `Render <span class="btn-kbd-hint">(or press ${renderShortcutKeys()})</span>`;
  });
}

let tabCounter = 0;
let activeOuterTabId = null;

function generateTabContent(id) {
  return `
  <div class="container">
    <div class="tab-nav" data-scope="basics">
      <div class="tab-scope-bar">
        <div class="tab-scope-btn active" data-scope="basics" onclick="switchTabGroup('${id}', 'basics')">
          <span class="tab-scope-icon">\u2756</span>Basics
          <span class="tab-scope-count">5</span>
        </div>
        <div class="tab-scope-btn" data-scope="operations" onclick="switchTabGroup('${id}', 'operations')">
          <span class="tab-scope-icon">\u25A3</span>Layout Operations
          <span class="tab-scope-count">11</span>
        </div>
        <div class="tab-scope-btn" data-scope="copy" onclick="switchTabGroup('${id}', 'copy')">
          <span class="tab-scope-icon">⇄</span>Copy
          <span class="tab-scope-count">8</span>
        </div>
        <div class="tab-scope-btn" data-scope="mma" onclick="switchTabGroup('${id}', 'mma')">
          <span class="tab-scope-icon">\u2B21</span>MMA
          <span class="tab-scope-count">6</span>
        </div>
        <div class="tab-scope-btn" data-scope="utility" onclick="switchTabGroup('${id}', 'utility')"><span class="tab-scope-icon">⚙</span>UTILITY<span class="tab-scope-count">3</span></div>
    </div>
    <div class="tab-bar" data-scope="basics">
      <div data-tab="layout" class="tab active" data-scope="basics" onclick="switchInnerTab('${id}', 'layout')">Layout</div>
      <div data-tab="tv" class="tab" data-scope="basics" onclick="switchInnerTab('${id}', 'tv')">TV Layout</div>
      <div data-tab="swizzle" class="tab" data-scope="basics" onclick="switchInnerTab('${id}', 'swizzle')">Swizzle</div>
      <div data-tab="index" class="tab" data-scope="basics" onclick="switchInnerTab('${id}', 'index')">Index</div>
      <div data-tab="composed_layout" class="tab" data-scope="basics" onclick="switchInnerTab('${id}', 'composed_layout')">Composed Layout</div>
      <div data-tab="composition" class="tab" data-scope="operations" onclick="switchInnerTab('${id}', 'composition')">Composition</div>
      <div data-tab="complement" class="tab" data-scope="operations" onclick="switchInnerTab('${id}', 'complement')">Complement</div>
      <div data-tab="inverse" class="tab" data-scope="operations" onclick="switchInnerTab('${id}', 'inverse')">left / right_inverse</div>
      <div data-tab="divide" class="tab" data-scope="operations" onclick="switchInnerTab('${id}', 'divide')">Logical Divide</div>
      <div data-tab="zipped" class="tab" data-scope="operations" onclick="switchInnerTab('${id}', 'zipped')">Zipped / Tiled / Flat Divide</div>
      <div data-tab="local_tile" class="tab" data-scope="operations" onclick="switchInnerTab('${id}', 'local_tile')">Local Tile</div>
      <div data-tab="product" class="tab" data-scope="operations" onclick="switchInnerTab('${id}', 'product')">Logical Product</div>
      <div data-tab="zipped_product" class="tab" data-scope="operations" onclick="switchInnerTab('${id}', 'zipped_product')">Zipped / Tiled / Flat Product</div>
      <div data-tab="blocked_product" class="tab" data-scope="operations" onclick="switchInnerTab('${id}', 'blocked_product')">Blocked Product</div>
      <div data-tab="raked_product" class="tab" data-scope="operations" onclick="switchInnerTab('${id}', 'raked_product')">Raked Product</div>
      <div data-tab="make_copy_atom" class="tab" data-scope="copy" onclick="switchInnerTab('${id}', 'make_copy_atom')">make_copy_atom</div>
      <div data-tab="make_tiled_copy" class="tab" data-scope="copy" onclick="switchInnerTab('${id}', 'make_tiled_copy')">make_tiled_copy</div>
      <div data-tab="make_tiled_copy_tv" class="tab" data-scope="copy" onclick="switchInnerTab('${id}', 'make_tiled_copy_tv')">make_tiled_copy_tv</div>
      <div data-tab="make_tiled_copy_ab" class="tab" data-scope="copy" onclick="switchInnerTab('${id}', 'make_tiled_copy_ab')">make_tiled_copy_A / B / C</div>
      <div data-tab="make_tmem_copy" class="tab" data-scope="copy" onclick="switchInnerTab('${id}', 'make_tmem_copy')">make_tmem_copy</div>
      <div data-tab="retile" class="tab" data-scope="copy" onclick="switchInnerTab('${id}', 'retile')">retile</div>
      <div data-tab="make_tiled_tma_atom" class="tab" data-scope="copy" onclick="switchInnerTab('${id}', 'make_tiled_tma_atom')">make_tiled_tma_atom</div>
      <div data-tab="tma_partition" class="tab" data-scope="copy" onclick="switchInnerTab('${id}', 'tma_partition')">tma_partition</div>
      <div data-tab="partition_sd" class="tab" data-scope="copy" onclick="switchInnerTab('${id}', 'partition_sd')">partition_S/D</div>
      <div data-tab="make_mma_atom" class="tab" data-scope="mma" onclick="switchInnerTab('${id}', 'make_mma_atom')">make_mma_atom</div>
      <div data-tab="make_tiled_mma" class="tab" data-scope="mma" onclick="switchInnerTab('${id}', 'make_tiled_mma')">make_tiled_mma</div>
      <div data-tab="partition_abc" class="tab" data-scope="mma" onclick="switchInnerTab('${id}', 'partition_abc')">partition_A / B / C</div>
      <div data-tab="partition_shape_abc" class="tab" data-scope="mma" onclick="switchInnerTab('${id}', 'partition_shape_abc')">partition_shape_A / B / C</div>
      <div data-tab="make_fragment_abc" class="tab" data-scope="mma" onclick="switchInnerTab('${id}', 'make_fragment_abc')">make_fragment_A / B / C</div>
      <div data-tab="gemm" class="tab" data-scope="mma" onclick="switchInnerTab('${id}', 'gemm')">gemm</div>
      <div data-tab="make_smem_layout_a" class="tab" data-scope="utility" onclick="switchInnerTab('${id}', 'make_smem_layout_a')">make_smem_layout_a</div>
      <div data-tab="make_smem_layout_b" class="tab" data-scope="utility" onclick="switchInnerTab('${id}', 'make_smem_layout_b')">make_smem_layout_b</div>
      <div data-tab="make_smem_layout_epi" class="tab" data-scope="utility" onclick="switchInnerTab('${id}', 'make_smem_layout_epi')">make_smem_layout_epi</div>
      <div data-tab="domain_offset" class="tab" data-scope="operations" onclick="switchInnerTab('${id}', 'domain_offset')">domain_offset</div>
    </div>
    </div>
    ${generateSmemLayoutATabContent(id)}
    ${generateSmemLayoutBTabContent(id)}
    ${generateSmemLayoutEpiTabContent(id)}
    ${generateLayoutTabContent(id)}
    ${generateTVTabContent(id)}
    ${generateSwizzleTabContent(id)}
    ${generateIndexTabContent(id)}
    ${generateComposedLayoutTabContent(id)}
    ${generateCompositionTabContent(id)}
    ${generateComplementTabContent(id)}
    ${generateInverseTabContent(id)}
    ${generateDivideTabContent(id)}
    ${generateZippedDivideTabContent(id)}
    ${generateLocalTileTabContent(id)}
    ${generateLogicalProductTabContent(id)}
    ${generateZippedProductTabContent(id)}
    ${generateBlockedProductTabContent(id)}
    ${generateRakedProductTabContent(id)}
    ${generateMakeCopyAtomTabContent(id)}
    ${generateMakeTiledCopyTabContent(id)}
    ${generateMakeTiledCopyTvTabContent(id)}
    ${generateMakeTiledCopyABTabContent(id)}
    ${generateMakeTmemCopyTabContent(id)}
    ${generateRetileTabContent(id)}
    ${generateMakeTiledTmaAtomTabContent(id)}
    ${generateTmaPartitionTabContent(id)}
    ${generatePartitionSDTabContent(id)}
    ${generateMakeMmaAtomTabContent(id)}
    ${generateMakeTiledMmaTabContent(id)}
    ${generatePartitionABCTabContent(id)}
    ${generatePartitionShapeABCTabContent(id)}
    ${generateMakeFragmentABCTabContent(id)}
    ${generateGemmTabContent(id)}
    ${generateDomainOffsetTabContent(id)}
  </div>`;
}

function addOuterTab() {
  tabCounter++;
  const id = `ot${tabCounter}`;

  const btn = document.createElement('div');
  btn.className = 'outer-tab';
  btn.id = `${id}-btn`;
  btn.setAttribute('data-tab-id', id);
  btn.onclick = () => switchOuterTab(id);
  btn.innerHTML = `<span class="outer-tab-label" id="${id}-label" title="Double-click to rename" ondblclick="event.stopPropagation(); renameOuterTab('${id}')">New Tab</span><span class="close-tab-btn" onclick="event.stopPropagation(); closeOuterTab('${id}')">&times;</span>`;
  document.getElementById('outer-tab-buttons').appendChild(btn);

  const panel = document.createElement('div');
  panel.className = 'outer-panel';
  panel.id = `${id}-panel`;
  panel.innerHTML = generateTabContent(id);
  document.getElementById('outer-panels').appendChild(panel);

  attachVizCollapsibles(panel);
  attachVizFullscreenButtons(panel);
  attachRenderHints(panel);
  initCopyPanes(id);

  switchOuterTab(id);
  renderAllTabs(id, 'layout');
  scheduleTabSessionSave();
  return id;
}

/** Inject a collapse/expand chevron into every visualization header inside
 *  `root`, so users can fold any viz they're not looking at. Handles both
 *  layout families: `.comp-viz-item > .comp-viz-header` (multi-viz grid tabs
 *  like Composition, Divide, Product, Copy) and `.visualization > .viz-header`
 *  (single-viz tabs like Layout, TV Layout). Collapsed state is carried on
 *  the item element via `.collapsed`, and CSS hides the body content — so the
 *  state survives in-place re-renders that only update the SVG contents. */
function attachVizCollapsibles(root) {
  const items = [
    ...root.querySelectorAll('.comp-viz-item'),
    ...root.querySelectorAll('.visualization'),
  ];
  items.forEach(item => {
    const header = item.querySelector('.comp-viz-header, .viz-header');
    if (!header || header.querySelector('.viz-collapse-btn')) return;  // idempotent
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'viz-collapse-btn';
    btn.title = 'Collapse / expand';
    // Respect a `.collapsed` class already on the item, so a tab can ship a viz
    // folded (reference material you don't want on every render) without the
    // chevron pointing the wrong way.
    btn.textContent = item.classList.contains('collapsed') ? '▸' : '▾';
    btn.addEventListener('click', (e) => {
      e.stopPropagation();
      const nowCollapsed = item.classList.toggle('collapsed');
      btn.textContent = nowCollapsed ? '▸' : '▾';
    });
    header.insertBefore(btn, header.firstChild);
  });
}

/** Inject a "Fullscreen" button into every viz inside `root`. The button is
 *  placed at the top-right corner of the viz-box itself (overlaid on the
 *  diagram) so it's always visually paired with the visualization it controls.
 *  Clicking it opens the SVG in a viewport-filling overlay. Idempotent. */
function attachVizFullscreenButtons(root) {
  const items = [
    ...root.querySelectorAll('.comp-viz-item'),
    ...root.querySelectorAll('.visualization'),
  ];
  items.forEach(item => {
    // EVERY viz-box in the item, not just the first: the Copy tabs put SRC and
    // DST side by side inside ONE `.comp-viz-item`, so taking only the first
    // left the DST pane without a button.
    item.querySelectorAll('.viz-box').forEach(vizBox => {
      if (vizBox.querySelector(':scope > .viz-fullscreen-btn')) return;  // idempotent
      // Every viz puts its SVG inside a div with an id (the same id toggleZoom /
      // downloadSVG already key off). Find it so we can pass it to viewFullscreen.
      const host = vizBox.querySelector('div[id]');
      if (!host || !host.id) return;

      // Make the viz-box a positioning ancestor so the absolutely-positioned
      // button anchors to its top-right corner. Done inline so we don't have to
      // touch style.css and so it's idempotent.
      if (!vizBox.style.position) vizBox.style.position = 'relative';

      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'viz-fullscreen-btn';
      btn.title = 'Open in fullscreen overlay (Esc to close)';
      btn.textContent = '⛶';
      btn.style.cssText =
        'position:absolute;top:8px;right:8px;z-index:2;' +
        'font-size:14px;line-height:1;padding:5px 8px;' +
        'background:rgba(17,24,39,0.78);color:white;' +
        'border:none;border-radius:4px;cursor:pointer;' +
        'opacity:0.55;transition:opacity 0.15s';
      btn.addEventListener('mouseenter', () => { btn.style.opacity = '1'; });
      btn.addEventListener('mouseleave', () => { btn.style.opacity = '0.55'; });
      btn.addEventListener('click', (e) => {
        e.stopPropagation();
        viewFullscreen(host.id);
      });
      vizBox.appendChild(btn);
    });
  });
}

/** Open the SVG inside `hostId` in a viewport-filling overlay. The SVG is
 *  scaled so its LONGEST axis matches the corresponding viewport dimension,
 *  which keeps cells as large as possible while letting the short axis scroll
 *  if the SVG is more lopsided than the viewport. Click the diagram to zoom
 *  in around the clicked point, or press + / - to zoom in steps around the
 *  pointer (the overlay scrolls to pan); click again to fit it back. Click the close button, click the empty background, or hit
 *  Esc to dismiss. */
function viewFullscreen(hostId) {
  const host = document.getElementById(hostId);
  if (!host) return;
  const origSvg = host.querySelector('svg');
  if (!origSvg) return;

  closeFullscreen();  // tear down any prior overlay

  const overlay = document.createElement('div');
  overlay.id = 'viz-fullscreen-overlay';
  overlay.style.cssText =
    'position:fixed;inset:0;z-index:9999;background:#fff;' +
    'overflow:auto;padding:48px 16px 16px';
  overlay.addEventListener('click', (e) => {
    if (e.target === overlay) closeFullscreen();
  });

  const cloned = origSvg.cloneNode(true);
  const vb = (cloned.getAttribute('viewBox') || '0 0 100 100').split(/\s+/).map(Number);
  const vbW = vb[2] || 1, vbH = vb[3] || 1;
  const vw = window.innerWidth, vh = window.innerHeight;
  // Compare aspect ratios. If SVG is wider-than-tall relative to the viewport,
  // fit by height (so width overflows -> horizontal scroll, cells as big as
  // possible). Otherwise fit by width (vertical scroll on the tall axis).
  const fitStyle = (vbW / vbH >= vw / vh)
    // Wide SVG -> fit by viewport height; allow horizontal scroll
    ? 'height:calc(100vh - 64px);width:auto;display:block;max-width:none;max-height:none'
    : 'width:calc(100vw - 32px);height:auto;display:block;max-width:none;max-height:none';
  cloned.setAttribute('style', fitStyle + ';cursor:zoom-in');
  overlay.appendChild(cloned);

  // Zoom is a scale relative to the fitted size (1 = fit). A click toggles
  // between fit and VIZ_FULLSCREEN_ZOOM around the clicked point; + / - step
  // the scale around the pointer (or the viewport centre). While zoomed the
  // overlay scrolls in both directions to pan.
  let scale = 1, pointer = null;
  const zoomHint = document.createElement('div');
  const updateHint = () => {
    zoomHint.textContent = scale === 1
      ? 'Click the diagram or press + to zoom in'
      : `${Math.round(scale * 100)}% \u00b7 scroll to pan \u00b7 + / \u2212 to zoom \u00b7 click to fit`;
  };
  const setScale = (next, clientX, clientY) => {
    next = Math.min(VIZ_FULLSCREEN_MAX_ZOOM, Math.max(1, next));
    if (Math.abs(next - 1) < 1e-9) next = 1;
    const before = cloned.getBoundingClientRect();
    if (!before.width || !before.height || next === scale) return;
    // The diagram point under (clientX, clientY), as a fraction of its size.
    const fx = (clientX - before.left) / before.width;
    const fy = (clientY - before.top) / before.height;
    const fitW = before.width / scale, fitH = before.height / scale;
    scale = next;
    cloned.setAttribute('style', scale === 1
      ? fitStyle + ';cursor:zoom-in'
      : `width:${fitW * scale}px;height:${fitH * scale}px;` +
        'display:block;max-width:none;max-height:none;cursor:zoom-out');
    // Keep that diagram point under the same screen position.
    const after = cloned.getBoundingClientRect();
    overlay.scrollLeft += after.left + fx * after.width - clientX;
    overlay.scrollTop += after.top + fy * after.height - clientY;
    updateHint();
  };
  cloned.addEventListener('click', (e) => {
    e.stopPropagation();
    setScale(scale === 1 ? VIZ_FULLSCREEN_ZOOM : 1, e.clientX, e.clientY);
  });
  overlay.addEventListener('mousemove', (e) => { pointer = { x: e.clientX, y: e.clientY }; });
  overlay.addEventListener('mouseleave', () => { pointer = null; });
  // Called by vizFullscreenKeyHandler for + / -.
  overlay.vizZoomBy = (factor) => {
    const at = pointer || { x: window.innerWidth / 2, y: window.innerHeight / 2 };
    setScale(scale * factor, at.x, at.y);
  };

  updateHint();
  zoomHint.style.cssText =
    'position:fixed;top:14px;left:16px;z-index:10000;pointer-events:none;' +
    'font-size:12px;padding:5px 10px;background:rgba(17,24,39,0.85);color:#e5e7eb;' +
    'border-radius:6px';
  overlay.appendChild(zoomHint);

  const closeBtn = document.createElement('button');
  closeBtn.type = 'button';
  closeBtn.textContent = '× Close (Esc)';
  closeBtn.style.cssText =
    'position:fixed;top:12px;right:12px;z-index:10000;' +
    'font-size:13px;padding:6px 12px;background:#111827;color:white;' +
    'border:none;border-radius:6px;cursor:pointer;' +
    'box-shadow:0 2px 8px rgba(0,0,0,0.25)';
  closeBtn.addEventListener('click', closeFullscreen);
  overlay.appendChild(closeBtn);

  // Directly under Close. The overlay is where you end up when a diagram is
  // worth looking at closely, which is also when you want to keep it — and it
  // is the only place EVERY viz can be downloaded from, since only five of the
  // per-tab headers carry their own Download SVG button.
  const dlBtn = document.createElement('button');
  dlBtn.type = 'button';
  dlBtn.textContent = '\u2193 Download SVG';
  dlBtn.title = 'Save this diagram as an SVG file';
  dlBtn.style.cssText =
    'position:fixed;top:48px;right:12px;z-index:10000;' +
    'font-size:13px;padding:6px 12px;background:#1e3a5f;color:#93c5fd;' +
    'border:1px solid #3b82f6;border-radius:6px;cursor:pointer;' +
    'box-shadow:0 2px 8px rgba(0,0,0,0.25)';
  dlBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    downloadSVG(hostId, vizFilename(hostId));
  });
  overlay.appendChild(dlBtn);

  document.body.appendChild(overlay);
  document.addEventListener('keydown', vizFullscreenKeyHandler);
}

/** Fullscreen zoom, relative to the fitted size: a click toggles to
 *  VIZ_FULLSCREEN_ZOOM; each + / - multiplies by VIZ_FULLSCREEN_ZOOM_STEP. */
const VIZ_FULLSCREEN_ZOOM = 3;
const VIZ_FULLSCREEN_ZOOM_STEP = 1.25;
const VIZ_FULLSCREEN_MAX_ZOOM = 20;

/** Esc closes the overlay; + (or =) and - (or _) zoom. Modified keys are
 *  left alone so Ctrl/Cmd +/- still zoom the browser page. */
function vizFullscreenKeyHandler(e) {
  if (e.key === 'Escape') { closeFullscreen(); return; }
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  const factor = (e.key === '+' || e.key === '=') ? VIZ_FULLSCREEN_ZOOM_STEP
    : (e.key === '-' || e.key === '_') ? 1 / VIZ_FULLSCREEN_ZOOM_STEP : 0;
  const overlay = document.getElementById('viz-fullscreen-overlay');
  if (!factor || !overlay || !overlay.vizZoomBy) return;
  e.preventDefault();
  overlay.vizZoomBy(factor);
}

function closeFullscreen() {
  document.removeEventListener('keydown', vizFullscreenKeyHandler);
  const overlay = document.getElementById('viz-fullscreen-overlay');
  if (overlay) overlay.remove();
}

function switchOuterTab(id) {
  document.querySelectorAll('.outer-tab').forEach(t => t.classList.remove('active'));
  document.querySelectorAll('.outer-panel').forEach(p => p.classList.remove('active'));
  document.getElementById(`${id}-btn`).classList.add('active');
  document.getElementById(`${id}-panel`).classList.add('active');
  activeOuterTabId = id;
  scheduleTabSessionSave();
}

function closeOuterTab(id) {
  const allTabs = document.querySelectorAll('#outer-tab-buttons .outer-tab');
  if (allTabs.length <= 1) return;

  const btn = document.getElementById(`${id}-btn`);
  const panel = document.getElementById(`${id}-panel`);

  if (activeOuterTabId === id) {
    const tabIds = Array.from(allTabs).map(t => t.getAttribute('data-tab-id'));
    const idx = tabIds.indexOf(id);
    const nextId = tabIds[idx === tabIds.length - 1 ? idx - 1 : idx + 1];
    switchOuterTab(nextId);
  }

  btn.remove();
  panel.remove();
  scheduleTabSessionSave();
}

// ═══════════════════════════════════════════════════════
//  UI (per-tab)
// ═══════════════════════════════════════════════════════

function switchInnerTab(tabId, mode) {
  const panel = document.getElementById(`${tabId}-panel`);
  panel.querySelectorAll('.tab-bar .tab').forEach(t => t.classList.remove('active'));
  panel.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  const tabs = panel.querySelectorAll('.tab-bar .tab');
  const modeIndex = { layout: 0, tv: 1, swizzle: 2, index: 3, composed_layout: 4, composition: 5, complement: 6, inverse: 7, divide: 8, zipped: 9, local_tile: 10, product: 11, zipped_product: 12, blocked_product: 13, raked_product: 14, make_copy_atom: 15, make_tiled_copy: 16, make_tiled_copy_tv: 17, make_tiled_copy_ab: 18, make_tmem_copy: 19, retile: 20, make_tiled_tma_atom: 21, tma_partition: 22, partition_sd: 23, make_mma_atom: 24, make_tiled_mma: 25, partition_abc: 26, partition_shape_abc: 27, make_fragment_abc: 28, gemm: 29, make_smem_layout_a: 30, make_smem_layout_b: 31, make_smem_layout_epi: 32, domain_offset: 33 };
  const activeTab = tabs[modeIndex[mode]];
  activeTab.classList.add('active');
  document.getElementById(`${tabId}-tab-${mode}`).classList.add('active');

  // Keep the scope selector in sync with whichever tab is now active, so
  // opening a tab from a URL also flips the scope buttons / visible row.
  const scope = activeTab.getAttribute('data-scope') || 'basics';
  const tabNav = panel.querySelector('.tab-nav');
  const tabBar = panel.querySelector('.tab-bar');
  if (tabNav) tabNav.setAttribute('data-scope', scope);
  if (tabBar) tabBar.setAttribute('data-scope', scope);
  panel.querySelectorAll('.tab-scope-btn').forEach(b => {
    b.classList.toggle('active', b.getAttribute('data-scope') === scope);
  });
  scheduleTabSessionSave();
}

function switchTabGroup(tabId, scope) {
  const panel = document.getElementById(`${tabId}-panel`);
  const tabNav = panel.querySelector('.tab-nav');
  const tabBar = panel.querySelector('.tab-bar');
  if (tabNav) tabNav.setAttribute('data-scope', scope);
  tabBar.setAttribute('data-scope', scope);
  panel.querySelectorAll('.tab-scope-btn').forEach(b => {
    b.classList.toggle('active', b.getAttribute('data-scope') === scope);
  });
  // If the currently-active tab belongs to the other scope, jump to the
  // first tab of the scope we just switched to so something stays visible.
  const activeTab = tabBar.querySelector('.tab.active');
  if (!activeTab || activeTab.getAttribute('data-scope') !== scope) {
    const firstTab = tabBar.querySelector(`.tab[data-scope="${scope}"]`);
    if (firstTab) firstTab.click();
  }
}

function showErr(id, msg) {
  const el = document.getElementById(id);
  el.textContent = msg;
  el.style.display = msg ? 'block' : 'none';
}

function showWarn(id, msg) {
  const el = document.getElementById(id);
  if (!el) return;
  el.textContent = msg;
  el.style.display = msg ? 'block' : 'none';
}

/** True if the layout string has an outer rank > 2 (e.g. "(2,3,4):(1,2,6)").
 *  The visualizer collapses such inputs to a rank-2 column for display. */
function isHighRankLayout(str) {
  try {
    str = (str || '').trim();
    if (!str) return false;
    const ci = topLevelColon(str);
    const shapePart = ci === -1 ? str : str.slice(0, ci).trim();
    const shape = parseValue(shapePart);
    return Array.isArray(shape) && shape.length > 2;
  } catch (e) {
    return false;
  }
}

/** Check a list of [name, str] input pairs and return names of any high-rank ones. */
function collectHighRank(inputs) {
  const offenders = [];
  for (const [name, str] of inputs) {
    if (isHighRankLayout(str)) offenders.push(name);
  }
  return offenders;
}

// ═══════════════════════════════════════════════════════
//  Layout input component — reusable across tabs.
//
//  ANY tab that accepts a layout/shape string should use `layoutInputField()`
//  to render the input, follow it with `statusDivs()` for the error + warning
//  panels, and call `updateRankWarning()` in its render function to flag
//  rank > 2 inputs. See docs/architecture.md for the full convention.
// ═══════════════════════════════════════════════════════

/** HTML for a layout-aware input field.
 *  opts: { id, label, value?, hint?, textarea?, rows?, placeholder?, oninput?, disabled? } */
function layoutInputField(opts) {
  const {
    id, label, value = '', hint = '', textarea = false, rows = 2, placeholder = '', oninput = '', disabled = false
  } = opts;
  const hintSpan = hint
    ? ` <span style="color:#6b7280;font-weight:normal">&mdash; ${hint}</span>`
    : '';
  const phAttr = placeholder ? ` placeholder="${placeholder}"` : '';
  const oiAttr = oninput ? ` oninput="${oninput}"` : '';
  const disabledAttr = disabled ? ' disabled' : '';
  const field = textarea
    ? `<textarea id="${id}" rows="${rows}"${phAttr}${oiAttr}${disabledAttr}>${value}</textarea>`
    : `<input type="text" id="${id}" value="${value}"${phAttr}${oiAttr}${disabledAttr}>`;
  return `<div class="form-group">
      <label>${label}${hintSpan}</label>
      ${field}
    </div>`;
}

/** A small `i` that reveals `text` on hover — the same control the TV tab's
 *  check buttons use, so there is one hint affordance in the app rather than
 *  two. Plain text only: the bubble is a CSS `content: attr(data-tooltip)`, so
 *  it cannot carry markup, and the text is escaped here because it is going
 *  into an attribute.
 *
 *  Pass `id` for a tooltip whose text changes at render time and set it with
 *  `setAttribute('data-tooltip', ...)`, which needs no escaping of its own. */
function infoIcon(text, id) {
  const esc = String(text)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;')
    .replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  return `<span class="cuo-info-icon"${id ? ` id="${id}"` : ''} data-tooltip="${esc}">i</span>`;
}

/** HTML for the standard error + rank-warning div pair. Use `${prefix}` where
 *  your render function calls `showErr('${prefix}-error', ...)` and
 *  `updateRankWarning('${prefix}-warning', ...)`. */
function statusDivs(prefix) {
  return `<div id="${prefix}-error" class="error-msg"></div>
    <div id="${prefix}-warning" class="warning-msg"></div>`;
}

/** Read + validate a tab's `${tabId}-${p}-highlight-tid` box, warning (not
 *  failing) when the id is out of range — the thread count is derived, so a
 *  stale id after changing an input is easy to hit and silently ignoring the
 *  value would leave the wrong picture up with no explanation.
 *
 *  Shared by every tab that draws a TV partition: `tv`, `make_tiled_copy`,
 *  `make_tiled_copy_tv` and `make_mma_atom`. It lives here rather than under
 *  its old `mtc` prefix because the third consumer is in a different SCOPE, and
 *  a highlight that behaved differently per tab is exactly the drift
 *  SIMT_COPY_OPS was moved here to stop. See "Highlighting a thread" in
 *  docs/architecture.md for the rule the callers have to keep: a dimmed cell keeps its
 *  T/V labels, because highlighting is a focus, not a mask. */
function readHighlightTid(tabId, p, thrSize) {
  const raw = (document.getElementById(`${tabId}-${p}-highlight-tid`).value || '').trim();
  if (raw === '') return { tid: null, warn: '' };
  const parsed = parseInt(raw, 10);
  if (Number.isFinite(parsed) && parsed >= 0 && parsed < thrSize) return { tid: parsed, warn: '' };
  return { tid: null, warn: `Highlight thread id "${raw}" is out of range [0, ${thrSize}) — showing all threads.` };
}

/** Show the rank-warning for a tab if any inputs have rank > 2. */
function updateRankWarning(warnId, inputs) {
  const offenders = collectHighRank(inputs);
  if (offenders.length === 0) {
    showWarn(warnId, '');
  } else {
    showWarn(warnId,
      `Note: ${offenders.join(', ')} has rank > 2. The math is still correct, ` +
      `but the visualization is designed for 1D/2D layouts and may not faithfully ` +
      `show the multi-dimensional structure (it gets flattened to a 2D grid).`);
  }
}

function updateOuterTabLabel(tabId, text) {
  const label = document.getElementById(`${tabId}-label`);
  if (label && !label.dataset.customName) label.textContent = text;
  scheduleTabSessionSave();
}

// A chosen name survives the automatic labels emitted by render functions.
function setOuterTabName(tabId, name) {
  const label=document.getElementById(`${tabId}-label`);
  const value=String(name || '').trim();
  if (!label || !value) return;
  label.dataset.customName=value;
  label.textContent=value;
  scheduleTabSessionSave();
}

function renameOuterTab(tabId) {
  const label=document.getElementById(`${tabId}-label`);
  if (!label) return;
  const name=prompt('Tab name:',label.textContent);
  if (name!==null) setOuterTabName(tabId,name);
}

/** Sync button highlights with a modes Set. */
function updateModeBtns(groupId, modes) {
  const group = document.getElementById(groupId);
  if (!group) return;
  const modeSet = (modes instanceof Set) ? modes : new Set([modes]);
  group.querySelectorAll('.mode-btn').forEach(btn => {
    btn.classList.toggle('active', modeSet.has(btn.textContent));
  });
}

// ═══════════════════════════════════════════════════════
//  Copy SRC / DST panes (shared by the three Copy-scope tabs)
// ═══════════════════════════════════════════════════════

/** Which memory movements each Copy Op can legally perform. Keyed by the same
 *  Op key the Copy tabs use, so the two op tables can't drift apart.
 *
 *  `cpasync.CopyG2SOp` is `cp.async` — GMEM to SMEM, and nothing else; the name
 *  says so and the hardware has no other form. `CopyUniversalOp` is CuTe's
 *  generic `a = b`, so it works between any two spaces a *thread can address*:
 *  global, shared and its own registers. TMEM is deliberately absent — it isn't
 *  thread-addressable at all (tcgen05's Ld/St src layout is stride-0 across all
 *  32 lanes), so reaching it needs a tcgen05 Op rather than a universal copy.
 *  Same-space moves (GMEM->GMEM) are omitted as degenerate. */
/** The SIMT copy Ops — every Op whose Atom is `ThrID = 1:0` with
 *  `ValLayoutSrc == ValLayoutDst == (1, N):(0, 1)`. One thread, N contiguous
 *  elements, N = num_bits_per_copy / sizeof_bits(dtype).
 *
 *  Lives in ui.js rather than in a tab because THREE tabs offer these — the
 *  `make_copy_atom`, `make_tiled_copy` and `make_tiled_copy_tv` tabs all build
 *  their Op picker from it. It used to be duplicated per tab, and the
 *  duplication immediately drifted: the four directional Ops were added to
 *  make_copy_atom and silently did not appear in the other two. Adding an Op
 *  here now offers it in all three, and `mtcAtomSection` generates its
 *  `<option>`s from this table so no template edit is needed either.
 *
 *  `attrs` names the memory attributes the Op accepts as `make_copy_atom`
 *  kwargs. They are NAMED, never rendered as controls: measured across all 32
 *  settings of CopyG2ROp's, they give 1 distinct (ThrID, src, dst) triple and
 *  26 distinct MLIR atom types — so they decide the PTX qualifiers, not which
 *  elements move, and a control for them could not change a cell. */
const SIMT_COPY_OPS = {
  universal: {
    label: 'CopyUniversalOp',
    ctor: 'cute.nvgpu.CopyUniversalOp()',
    cpasync: false,
    note: 'CuTe\'s generic single-thread load/store. Takes no constructor parameters — ' +
          'the dataclass has no fields at all. The only Op here that lets you omit ' +
          '<code>num_bits_per_copy</code> and have the compiler auto-vectorize.',
  },
  cpasync: {
    label: 'cpasync.CopyG2SOp',
    ctor: 'cute.nvgpu.cpasync.CopyG2SOp()',
    cpasync: true,
    note: 'SM80+ non-bulk cp.async, GMEM→SMEM. Its one field, cache_mode, ' +
          'defaults to ALWAYS and does not change the Atom\'s layouts.',
  },
  g2r: {
    label: 'CopyG2ROp',
    ctor: 'cute.nvgpu.CopyG2ROp()',
    cpasync: false,
    attrs: ['memory_order', 'memory_scope', 'l2_prefetch_size', 'l1c_evict_priority',
            'load_cache_mode', 'shared_space', 'invariant'],
    note: 'GMEM&rarr;RMEM with the load-side memory controls. <code>l2_prefetch_size</code> and ' +
          '<code>invariant</code> (the <code>ld.global.nc</code> / <code>__ldg</code> read-only ' +
          'path) exist only here &mdash; a store has no analogue for either.',
  },
  r2g: {
    label: 'CopyR2GOp',
    ctor: 'cute.nvgpu.CopyR2GOp()',
    cpasync: false,
    attrs: ['memory_order', 'memory_scope', 'l1c_evict_priority', 'store_cache_mode',
            'shared_space'],
    note: 'RMEM&rarr;GMEM. Mirror of CopyG2ROp, but with <code>store_cache_mode</code> ' +
          '(write-back / write-through) in place of <code>load_cache_mode</code>, and no ' +
          'prefetch or invariant.',
  },
  s2r: {
    label: 'CopyS2ROp',
    ctor: 'cute.nvgpu.CopyS2ROp()',
    cpasync: false,
    attrs: ['memory_order', 'memory_scope', 'shared_space'],
    note: 'SMEM&rarr;RMEM, one thread. Only the synchronization controls &mdash; SMEM has no ' +
          'L1/L2 policy to express, which is why the cache parameters are absent. Note this is ' +
          'the SIMT load; the <code>ldmatrix</code> Ops move the same direction ' +
          'warp-collectively and do NOT give the same layouts.',
  },
  r2s: {
    label: 'CopyR2SOp',
    ctor: 'cute.nvgpu.CopyR2SOp()',
    cpasync: false,
    attrs: ['memory_order', 'memory_scope', 'shared_space'],
    note: 'RMEM&rarr;SMEM, one thread. The SIMT counterpart of <code>stmatrix</code>.',
  },
};

/** One SIMT atom pane: the `(1, N):(0, 1)` value strip, as a header line plus
 *  the SVG. Shared by all three tabs that draw a SIMT atom — `make_copy_atom`
 *  and, above their tile viz, `make_tiled_copy` / `make_tiled_copy_tv`. One
 *  renderer so the three pictures cannot drift apart; that is the same lesson
 *  SIMT_COPY_OPS records.
 *
 *  Every cell gets the SAME colour: one instruction moves the whole row, so
 *  there is nothing to distinguish. It is `colorTV(0)` — the colour the tiled
 *  tabs give T0's first atom invocation — so the atom strip and the tile grid
 *  below it line up visually. */
function simtAtomPaneHTML(side, layoutStr, elements, dtype) {
  const lp = parseLayout(layoutStr);
  const initColor = colorTV(0);
  return `<div style="font-size:0.78rem;color:#9ca3af;font-family:monospace;margin-bottom:4px">` +
    `ValLayout${side === 'src' ? 'Src' : 'Dst'} = ${layoutStr} &mdash; ` +
    `${elements} contiguous ${dtype} element${elements === 1 ? '' : 's'}, one instruction` +
    `</div>` +
    buildColoredLayoutSVG(lp.shape, lp.stride, 'value', (m, n, offset) =>
      // One quantity per cell: which value of the atom this slot holds.
      ({ bg: initColor, text: [`V${offset}`] }));
}

/** `<option>` markup for every SIMT Op, with `sel` preselected. */
function simtCopyOpOptions(sel) {
  return Object.entries(SIMT_COPY_OPS).map(([k, o]) =>
    `<option value="${k}"${k === sel ? ' selected' : ''}>${o.label}</option>`).join('\n                ');
}

const COPY_OP_MOVES = {
  universal: [
    ['GMEM', 'RMEM'], ['RMEM', 'GMEM'],
    ['SMEM', 'RMEM'], ['RMEM', 'SMEM'],
    ['GMEM', 'SMEM'], ['SMEM', 'GMEM'],
  ],
  cpasync: [
    ['GMEM', 'SMEM'],
  ],
  // Bulk tensor (TMA) load. One direction by construction: the "G2S" is in the
  // Op's name, and the store is a different Op entirely.
  tma_g2s: [
    ['GMEM', 'SMEM'],
  ],
  // Bulk tensor (TMA) store: the plain `.tile` S2G Op. Same descriptor, box and
  // coordinate tensor as the load; only the direction differs.
  tma_s2g: [
    ['SMEM', 'GMEM'],
  ],
  // ldmatrix reads .shared::cta and writes registers — the source operand is a
  // shared-memory address and the destination is the warp's register file, both
  // fixed by the instruction encoding. There is no GMEM form (that is what
  // cp.async / TMA are for) and no RMEM->SMEM form (that is stmatrix, a
  // different Op). So the picker is a single disabled entry.
  ldmatrix: [
    ['SMEM', 'RMEM'],
  ],
  ldmatrix16x8x8b: [
    ['SMEM', 'RMEM'],
  ],
  // stmatrix is ldmatrix's mirror: registers -> .shared::cta, fixed by the
  // instruction encoding, so a single pairing.
  stmatrix: [
    ['RMEM', 'SMEM'],
  ],
  stmatrix16x8x8b: [
    ['RMEM', 'SMEM'],
  ],
  // tcgen05.ld / .st: TMEM <-> registers, one direction per Op.
  tmem_ld32x32b: [['TMEM', 'RMEM']],
  tmem_st32x32b: [['RMEM', 'TMEM']],
  tmem_ld16x64b: [['TMEM', 'RMEM']],
  tmem_st16x64b: [['RMEM', 'TMEM']],
  tmem_ld16x128b: [['TMEM', 'RMEM']],
  tmem_st16x128b: [['RMEM', 'TMEM']],
  tmem_ld16x256b: [['TMEM', 'RMEM']],
  tmem_st16x256b: [['RMEM', 'TMEM']],
  tmem_ld16x32bx2: [['TMEM', 'RMEM']],
  tmem_st16x32bx2: [['RMEM', 'TMEM']],
  ldmatrix16x16x8b: [
    ['SMEM', 'RMEM'],
  ],
  ldmatrix8x16x8b: [
    ['SMEM', 'RMEM'],
  ],
  // The four directional SIMT Ops: one legal pairing each, by construction —
  // the direction is in the Op's name and is baked into its MLIR type
  // (`!cute_nvgpu.atom.g2r<...>` etc.), not chosen at Atom-construction time.
  // So every one of these pickers is a single disabled entry, same as cpasync.
  // Note s2r shares SMEM→RMEM with ldmatrix but is the SIMT load, not the
  // warp-collective one, and their layouts differ accordingly.
  g2r: [['GMEM', 'RMEM']],
  r2g: [['RMEM', 'GMEM']],
  s2r: [['SMEM', 'RMEM']],
  r2s: [['RMEM', 'SMEM']],
};

/** Section-0 control: pick one of the Op's legal memory movements. Options are
 *  rebuilt by `syncCopyMoves` whenever the Op changes, so an illegal pairing
 *  simply cannot be selected. */
function copyMoveField(id, p) {
  return `
            <div class="form-group">
              <label>Memory movement<span style="color:#6b7280;font-weight:normal">&nbsp;&mdash; only the pairings this Op supports are listed</span></label>
              <select id="${id}-${p}-move" onchange="setCopyMove('${id}','${p}')"></select>
            </div>`;
}

/** Repopulate the movement picker for `opKey`, keeping the current selection if
 *  the new Op still allows it, and refresh the pane titles. */
function syncCopyMoves(tabId, p, opKey) {
  const sel = document.getElementById(`${tabId}-${p}-move`);
  if (!sel) return;
  const moves = COPY_OP_MOVES[opKey] || COPY_OP_MOVES.universal;
  const want = sel.value;
  sel.innerHTML = moves.map(([a, b]) => {
    const v = `${a}>${b}`;
    return `<option value="${v}">${a} \u2192 ${b}</option>`;
  }).join('');
  sel.value = moves.some(([a, b]) => `${a}>${b}` === want) ? want : `${moves[0][0]}>${moves[0][1]}`;
  sel.disabled = moves.length === 1;
  updateCopyPaneTitles(tabId, p);
  if (p === 'psd') psdSyncSpaceBadges(tabId);
}

/** The selected movement as [src, dst]. */
function copyMove(tabId, p) {
  const sel = document.getElementById(`${tabId}-${p}-move`);
  const v = (sel && sel.value) || 'GMEM>SMEM';
  return v.split('>');
}

function setCopyMove(tabId, p) {
  updateCopyPaneTitles(tabId, p);
  if (p === 'psd') psdSyncSpaceBadges(tabId);
}

/** A memory badge belongs to a title, not the SVG: cell colors encode which
 * thread/value owns a position and must stay comparable across memory spaces. */
function memorySpaceBadge(id, space) {
  return `<span class="memory-space-badge" id="${id}" data-space="${space}">${space}</span>`;
}

function setMemorySpaceBadge(id, space) {
  const el = document.getElementById(id);
  if (el) {
    el.textContent = space;
    el.setAttribute('data-space', space);
  }
}

/** Push the selected movement onto a pane pair's headers. `p` is the pane
 *  prefix, which is usually the tab prefix but need not be: the tiled-copy tabs
 *  draw a second, atom-level pair under `<tab>-atom` and call this again for it,
 *  reading the movement from their own picker. Callers name the prefix rather
 *  than this probing for optional ones — a blind lookup for a pair that most
 *  tabs do not have is how you end up not noticing a genuine typo. */
function updateCopyPaneTitles(tabId, p, moveFrom) {
  // Not every Copy tab has a pane pair — `tma_partition` draws two results
  // stacked and `partition_sd` draws one side at a time, so neither declares
  // `-src-space`/`-dst-space`. Answer that from the registry `copyPanes` fills
  // in rather than by probing for the element: an id no template declares is
  // exactly what tests/dom_smoke.js flags, and it should stay a real signal.
  if (!COPY_PANE_PREFIXES.has(p)) return;
  const [src, dst] = copyMove(tabId, moveFrom || p);
  const a = document.getElementById(`${tabId}-${p}-src-space`);
  const b = document.getElementById(`${tabId}-${p}-dst-space`);
  if (a) setMemorySpaceBadge(a.id, src);
  if (b) setMemorySpaceBadge(b.id, dst);
}

/** The SRC / DST / BOTH button group. Switching is pure CSS — both SVGs are
 *  always rendered, `data-dir` on the pane container decides what's shown — so
 *  no re-render is needed and the toggle is instant. */
function copyDirButtons(id, p) {
  return `<span class="mode-btn-group" id="${id}-${p}-dir-btns">
      <button class="mode-btn" onclick="setCopyDir('${id}','${p}','src')">SRC</button>
      <button class="mode-btn" onclick="setCopyDir('${id}','${p}','dst')">DST</button>
      <button class="mode-btn active" onclick="setCopyDir('${id}','${p}','both')">BOTH</button>
    </span>`;
}

/** The side-by-side pane pair. Each pane's title is a plain label driven by the
 *  section-0 movement picker — not an independent control, because which spaces
 *  a copy can connect is a property of the Op, not a free choice.
 *
 *  In BOTH mode the two panes are flex siblings at 1fr each, so every SVG's
 *  `width:100%` resolves against half the container — same aspect ratio, half
 *  the box. */
/** Id prefixes that actually have a SRC/DST pane pair. Filled in by
 *  `copyPanes` as the markup is generated, which is before any render runs, so
 *  `updateCopyPaneTitles` never has to guess or probe. */
const COPY_PANE_PREFIXES = new Set();

function copyPanes(id, p) {
  COPY_PANE_PREFIXES.add(p);
  const pane = (side) => `
        <div class="copy-pane" data-side="${side}">
          <div class="copy-pane-head">
            <span class="copy-pane-side" id="${id}-${p}-${side}-label">${side.toUpperCase()}</span>
            <span class="copy-pane-space memory-space-badge" id="${id}-${p}-${side}-space">&mdash;</span>
          </div>
          <div class="viz-box"><div id="${id}-${p}-${side}-svg"></div></div>
        </div>`;
  return `
      <div class="copy-panes" id="${id}-${p}-panes" data-dir="both">
${pane('src')}
        <div class="copy-arrow" aria-hidden="true">&rarr;</div>
${pane('dst')}
      </div>`;
}

/** Render every tab once with its shipped defaults, so switching to a tab shows
 *  a picture instead of an empty box. Safe because every tab's defaults are a
 *  working configuration — the same rule that governs presets (see docs/architecture.md).
 *  The active tab is rendered LAST so its `updateOuterTabLabel` call is the one
 *  that sticks, and each render is isolated so one failure can't block the rest. */
function renderAllTabs(tabId, activeTab) {
  for (const [name, fn] of Object.entries(TAB_RENDER_FN)) {
    if (name === activeTab) continue;
    try { window[fn](tabId); } catch (e) { console.warn(`initial render of "${name}" failed:`, e); }
  }
  const fn = TAB_RENDER_FN[activeTab];
  if (fn) { try { window[fn](tabId); } catch (e) { console.warn(`initial render of "${activeTab}" failed:`, e); } }
}

/** Populate every Copy tab's movement picker and pane titles when a panel is
 *  first built, so the section-0 select and the SRC/DST headers are correct
 *  before the user has pressed Render. Prefixes that don't exist are skipped. */
function initCopyPanes(tabId) {
  for (const p of ['mca', 'mtc', 'mtv', 'tma']) {
    const op = document.getElementById(`${tabId}-${p}-op-input`);
    if (op) syncCopyMoves(tabId, p, op.value);
  }
}

/** Flip which pane(s) are visible. */
function setCopyDir(tabId, p, dir) {
  const panes = document.getElementById(`${tabId}-${p}-panes`);
  if (panes) panes.setAttribute('data-dir', dir);
  const group = document.getElementById(`${tabId}-${p}-dir-btns`);
  if (group) group.querySelectorAll('.mode-btn').forEach(b =>
    b.classList.toggle('active', b.textContent.trim().toLowerCase() === dir));
}

/** Current direction, defaulting to 'both'. */
function copyDir(tabId, p) {
  const panes = document.getElementById(`${tabId}-${p}-panes`);
  return (panes && panes.getAttribute('data-dir')) || 'both';
}

/** Zoom both panes together, so a side-by-side comparison stays comparable. */
function toggleCopyZoom(tabId, p) {
  toggleZoom(`${tabId}-${p}-src-svg`);
  toggleZoom(`${tabId}-${p}-dst-svg`);
}

// ═══════════════════════════════════════════════════════
//  Shared element-type + swizzle helpers (used by the TV,
//  Copy_Atom and make_tiled_copy tabs)
// ═══════════════════════════════════════════════════════

/** Element types exposed in every tensor_dtype dropdown, keyed to bit width. */
const DTYPE_BITS = {
  'int8_t': 8, 'uint8_t': 8,
  'half_t': 16, 'bfloat16_t': 16, 'int16_t': 16, 'uint16_t': 16,
  'float': 32, 'int32_t': 32, 'uint32_t': 32, 'tfloat32_t': 32,
  'double': 64, 'int64_t': 64, 'uint64_t': 64,
  'uint128_t': 128,
};

/** <option> list for a tensor_dtype <select>. Single source of truth so the
 *  tabs can never drift apart on which dtypes they accept. */
function dtypeOptions(selected, exclude = []) {
  return Object.entries(DTYPE_BITS).filter(([name]) => !exclude.includes(name)).map(([name, bits]) =>
    `<option value="${name}"${name === selected ? ' selected' : ''}>${name} (${bits})</option>`
  ).join('');
}

/** Apply a CuTe `Swizzle<B, M, S>` to an element offset: the B bits starting at
 *  position M+S of `x` get XOR'd into the B bits at position M — same semantics
 *  as `cute::Swizzle<B, M, S>::apply(x)`. Returns `x` unchanged when `sw` is
 *  null. Matches CuTe's convention of swizzling the layout's *element* index
 *  (not a byte address), so callers convert to bytes afterwards. */
function applySwizzleOffset(x, sw) {
  if (!sw) return x;
  const { B, M, S } = sw;
  const mask = (1 << B) - 1;
  const srcBits = (x >>> (M + S)) & mask;
  return x ^ (srcBits << M);
}

/** Parse a `B, M, S` swizzle spec (commas or whitespace, angle brackets ok).
 *  Returns `{B, M, S}` or null for empty / unparseable input. */
function parseSwizzleSpec(raw) {
  const t = (raw || '').trim();
  if (t === '') return null;
  const m = t.match(/^\s*(?:Sw(?:izzle)?\s*<\s*)?(\d+)\s*[,\s]\s*(\d+)\s*[,\s]\s*(\d+)\s*>?\s*$/i);
  if (!m) return null;
  const B = parseInt(m[1], 10), M = parseInt(m[2], 10), S = parseInt(m[3], 10);
  if (B < 0 || M < 0 || S < 0 || (M + S + B) >= 31) return null;
  return { B, M, S };
}

// ═══════════════════════════════════════════════════════
//  Shared layout-string helpers (used by multiple tabs)
// ═══════════════════════════════════════════════════════

/** Format a (possibly nested) shape/stride pair as CuTe-style "(...)":"(...)". */
function formatLayoutStr(shape, stride) {
  function fmt(x) {
    if (typeof x === 'number') return String(x);
    // A scaled-basis stride (`k@i`) is neither a number nor a tuple. Coordinate
    // (TMA / identity) layouts carry these, and every tab that prints a layout
    // string goes through here.
    if (isBasis(x)) return `${x.k}@${x.axis}`;
    return '(' + x.map(fmt).join(',') + ')';
  }
  return `${fmt(shape)}:${fmt(stride)}`;
}

/** parseLayout normalizes to rank-2. Strip trailing (shape=1, stride=0) modes
 *  to recover the user's intended rank. */
function stripTrivialTrailing(shape, stride) {
  if (!Array.isArray(shape)) return { shape, stride };
  const s = shape.slice(), d = stride.slice();
  while (s.length > 1 && s[s.length - 1] === 1 && d[d.length - 1] === 0) {
    s.pop(); d.pop();
  }
  if (s.length === 1) return { shape: s[0], stride: d[0] };
  return { shape: s, stride: d };
}

// ═══════════════════════════════════════════════════════
//  Download SVG
// ═══════════════════════════════════════════════════════

const SVG_WATERMARK = 'Generated with kainzhong.github.io/CuTe-Layout-Visualizer';

/** Add the attribution watermark to a piece of SVG MARKUP, returning new markup.
 *
 *  Operates on the string rather than the DOM so it is pure (and so
 *  tests/unit.js can pin it), and so a downloaded file never inherits whatever
 *  inline sizing the on-screen element happened to be carrying — `svgFitStyle`
 *  writes `max-height:70vh` for a tall grid, which is meaningless in a file.
 *  The opening tag is rebuilt with `viewBox` plus explicit `width`/`height`,
 *  which is what makes the result a well-formed standalone SVG.
 *
 *  The watermark gets its OWN band above the diagram rather than being drawn
 *  over the top-left cells. Every builder starts its grid at `(margin, margin)`
 *  with `margin` = one cell, so the only truly free space up there is a single
 *  cell square — far too narrow for a 57-character URL — and spilling out of it
 *  would cover either the column labels or the first row of cells, i.e. exactly
 *  the data the picture exists to show. Growing the viewBox costs nothing in a
 *  file and cannot obscure anything. */
function watermarkSVGMarkup(markup) {
  const open = /^\s*<svg\b[^>]*>/.exec(markup);
  if (!open) return markup;
  const vbAttr = /\bviewBox\s*=\s*"([^"]*)"/.exec(open[0]);
  const vb = vbAttr ? vbAttr[1].trim().split(/[\s,]+/).map(Number) : null;
  // No viewBox, a malformed one, or a degenerate box: hand back the original
  // rather than emit something worse than what we were given.
  if (!vb || vb.length !== 4 || vb.some(n => !Number.isFinite(n))) return markup;
  const [minX, minY, w, h] = vb;
  if (w <= 0 || h <= 0) return markup;

  const r2 = (n) => Math.round(n * 100) / 100;
  // Scale with the drawing: legible over a 4x4 grid, not overbearing over a
  // 64x64 one. The clamp is what keeps both ends readable.
  const fs = Math.max(9, Math.min(22, w * 0.022));
  const band = r2(fs * 1.9);
  const pad = fs * 0.6;
  // A 57-character URL at the 9px floor needs ~320px, which is WIDER than a
  // small grid's whole canvas (a 4x4 is 280). Rather than shrink the text below
  // legibility or let it clip at the right edge, widen the exported canvas: the
  // diagram stays exactly as drawn and left-aligned, the file is just roomier.
  const outW = r2(Math.max(w, SVG_WATERMARK.length * fs * 0.62 + 2 * pad));
  const outH = r2(h + band);
  const inner = markup.slice(open[0].length).replace(/<\/svg>\s*$/, '');
  const text = SVG_WATERMARK
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

  // Order matters: the white backdrop covers the whole enlarged box (the
  // builders' own background rect only spans the diagram, so the band — and any
  // widened margin — would otherwise export transparent), then the text, then
  // the untouched original content pushed down by exactly the band height.
  return `<svg xmlns="http://www.w3.org/2000/svg" ` +
    `viewBox="${minX} ${minY} ${outW} ${outH}" width="${outW}" height="${outH}">` +
    `<rect x="${minX}" y="${minY}" width="${outW}" height="${outH}" fill="#ffffff"/>` +
    `<text x="${r2(minX + pad)}" y="${r2(minY + band * 0.66)}" fill="#6b7280" ` +
    `font-size="${r2(fs)}" font-family="'SFMono-Regular', Consolas, monospace">${text}</text>` +
    `<g transform="translate(0, ${band})">${inner}</g>` +
    `</svg>`;
}

/** A stable file name for a viz host id, for the download button in the
 *  fullscreen overlay — which, unlike the per-tab buttons, has no hand-written
 *  name to use. `ot1-mtc-src-svg` -> `cute-mtc-src.svg`. */
function vizFilename(hostId) {
  const base = String(hostId).replace(/^ot\d+-/, '').replace(/-svg(-host)?$/, '');
  return `cute-${base || 'layout'}.svg`;
}

function downloadSVG(hostId, filename) {
  const host = document.getElementById(hostId);
  const svg = host && host.querySelector('svg');
  if (!svg) return;
  const blob = new Blob([watermarkSVGMarkup(svg.outerHTML)], { type: 'image/svg+xml' });
  const a = Object.assign(document.createElement('a'), {
    href: URL.createObjectURL(blob), download: filename
  });
  a.click();
  URL.revokeObjectURL(a.href);
}

// ═══════════════════════════════════════════════════════
//  URL param: ?key={feature}[-{method}]-{input1}[-{input2}]
//    layout-<shape:stride>
//    tv-1-<tv_layout>-<tile>       (method 1: direct TV + Tile)
//    tv-2-<thr_layout>-<val_layout> (method 2: compute via make_layout_tv)
//    composition-<A>-<B>
//    complement-<layout>-<cotarget>
//    inverse-<layout f>[-left|right] (URI-encoded: strides may be negative)
//    logical_divide-<A>-<tiler>
//    zipped_divide-<A>-<tiler>
//    logical_product-<A>-<tiler>
//    zipped_product-<A>-<tiler>
//    blocked_product-<A>-<tiler>
//    raked_product-<A>-<tiler>
//    make_copy_atom-<op>-<num_bits>-<dtype>
//    make_tiled_copy-<op>-<bits>-<dtype>-<layout_tv>-<tiler_mn>
//    make_tiled_copy_tv-<op>-<bits>-<dtype>-<thr>-<val>
//    swizzle-<layout>-<swizzle>
//  Legacy accepted: tv-<tv_layout>-<tile>  (treated as method 1)
// ═══════════════════════════════════════════════════════

// feature -> { expectedInputs, methods? }
// If `methods` is set, the key must be "<feature>-<method>-<inputs...>".
const FEATURE_SPEC = {
  composed_layout: {inputs: 4, optional: 1, encodedInputs: true},
  domain_offset: {inputs: 2, encodedInputs: true}, // protect signed coordinates/strides from key separators
  make_smem_layout_a: {inputs: 5},
  make_smem_layout_b: {inputs: 5},
  make_smem_layout_epi: {inputs: 5, optional: 2},
  gemm: { inputs: 11, optional: 6 }, // MMA constructor (6), A/B/C/D, selected K [, view [, WGMMA N, A source, A/B major, B dtype]]
  index:          { inputs: 2 },
  layout:         { inputs: 1 },
  tv:             { inputs: 2, methods: ['1', '2'] },
  composition:    { inputs: 2 },
  complement:     { inputs: 2 },
  inverse:        { inputs: 1, optional: 1, encodedInputs: true },  // f [, left|right]
  logical_divide: { inputs: 2 },
  zipped_divide:  { inputs: 2 },
  local_tile:     { inputs: 3, optional: 1 },  // A, tiler, coord [, proj]
  logical_product: { inputs: 2 },
  zipped_product:  { inputs: 2 },
  blocked_product: { inputs: 2 },
  raked_product:   { inputs: 2 },
  make_copy_atom:     { inputs: 3, optional: 3 },  // op, bits, dtype [, num_matrices, transpose]; accept legacy unpack_bits tail
  make_tiled_copy:    { inputs: 5, optional: 2 },  // op, bits, dtype, layout_tv, tiler_mn [, num_matrices, transpose]
  make_tiled_copy_tv: { inputs: 5, optional: 2 },  // op, bits, dtype, thr, val [, num_matrices, transpose]
  make_tmem_copy:     { inputs: 4 },  // TMEM op, repeat, dtype, tmem tensor layout
  make_tiled_tma_atom: { inputs: 5, optional: 1 },  // dtype, gmem, swizzle, smem, tiler [, op]
  tma_partition:       { inputs: 5, optional: 1 },  // values, dtype, swizzle, smem, rest [, op]
  partition_sd:        { inputs: 4, methods: ['url'], legacyInputs: 8 },  // url: side, encoded copy URL, thread, tensor; legacy constructor fields remain accepted
  swizzle:         { inputs: 2 },
  make_mma_atom:   { inputs: 4, optional: 7 },  // warpgroup adds N, A source, A/B major modes, B dtype; tcgen05 also M, cta_group
  make_tiled_copy_ab: { inputs: 12, optional: 8 }, // operand, MMA op/ab/acc/K, atom layout, perm, copy Op/nm/trans/bits, view [, focus, compare [, WGMMA N, A source, A/B major, B dtype] [, C copy dtype]]
  make_tiled_mma:  { inputs: 6, optional: 5 },  // legacy constructor; WGMMA appends N/source/major modes/B dtype
  retile: { inputs: 6 }, // tiled TV, tiler, atom values, dtype, RMEM input, thread
  partition_abc:   { inputs: 9, optional: 6 },  // operand, op, ab, acc, K, atom_layout_mnk, perm, thr, tensor [, fragment slice [, WGMMA N, A source, A/B major, B dtype]]
  partition_shape_abc: { inputs: 8, optional: 5 },  // operand, op, ab, acc, K, atom_layout_mnk, perm, shape [, WGMMA N, A source, A/B major, B dtype]
  make_fragment_abc: { inputs: 6, optional: 6 }, // operand, op, ab, acc, K, partitioned layout [, thread [, WGMMA N, A source, A/B major, B dtype]]
};

function parseKeyParam(search = location.search) {
  const key = new URLSearchParams(search).get('key');
  if (!key) return null;
  const parts = key.split('-');
  if (parts.length < 2) return null;
  const feature = parts[0];
  const spec = FEATURE_SPEC[feature];
  if (!spec) return null;

  let method = null;
  let inputs = parts.slice(1);
  if (spec.methods && spec.methods.includes(parts[1])) {
    method = parts[1];
    inputs = parts.slice(2);
  }
  // `optional` lets a feature grow inputs without invalidating already-shared
  // links: every URL exported before make_copy_atom learned about ldmatrix has
  // 3 inputs and must keep working, so the tail is accepted but not required.
  const minInputs = !method && spec.legacyInputs ? spec.legacyInputs : spec.inputs;
  const maxInputs = minInputs + (spec.optional || 0);
  if (inputs.length < minInputs || inputs.length > maxInputs) return null;
  if (spec.encodedInputs) {
    try {inputs=inputs.map(decodeURIComponent);} catch (_) {return null;}
  }
  return { feature, method, inputs };
}

/** Clipboard import helpers shared by constructor and retile tabs. */
function parsePastedKeyParam(text) {
  const pasted = String(text).trim();
  const query = pasted.includes('?') ? pasted.slice(pasted.indexOf('?') + 1) : pasted;
  return parseKeyParam(query.split('#')[0]);
}

async function readPasteboardText(message) {
  try { return await navigator.clipboard.readText(); }
  catch (e) { return prompt(message); }
}

/** Tabs whose Export URL a Decode from Pasteboard button can consume, as
 *  [scope, tab label, inner-tab key]. Keyed by FEATURE_SPEC feature name. */
const DECODE_SOURCE_TABS = {
  tv: ['BASICS', 'TV Layout', 'tv'],
  make_copy_atom: ['COPY', 'make_copy_atom', 'make_copy_atom'],
  make_tiled_copy: ['COPY', 'make_tiled_copy', 'make_tiled_copy'],
  make_tiled_copy_tv: ['COPY', 'make_tiled_copy_tv', 'make_tiled_copy_tv'],
  make_tiled_copy_ab: ['COPY', 'make_tiled_copy_A / B / C', 'make_tiled_copy_ab'],
  make_mma_atom: ['MMA', 'make_mma_atom', 'make_mma_atom'],
  make_tiled_mma: ['MMA', 'make_tiled_mma', 'make_tiled_mma'],
  make_fragment_abc: ['MMA', 'make_fragment_A / B / C', 'make_fragment_abc'],
};
const TILED_COPY_SOURCES = ['make_tiled_copy', 'make_tiled_copy_tv', 'make_tiled_copy_ab'];

/** DOM-free text of a rejected pasteboard decode: why, and where to export. */
function decodeFailureMessage(sources, reason) {
  const names = sources.map(k => {
    const s = DECODE_SOURCE_TABS[k];
    if (!s) throw new Error(`Unknown decode source "${k}".`);
    return `${s[0]} → ${s[1]}`;
  });
  const where = names.length < 2 ? names[0] : `${names.slice(0, -1).join(', ')} or ${names[names.length - 1]}`;
  return {
    title: 'Invalid pasteboard input',
    reason: String(reason || 'The pasteboard does not contain a supported URL.'),
    hint: `Open ${where}, click Export URL, then Decode from Pasteboard again.`,
  };
}

let decodeFailurePopupEl = null;

function closeDecodeFailurePopup() {
  if (decodeFailurePopupEl) decodeFailurePopupEl.remove();
  decodeFailurePopupEl = null;
  document.removeEventListener('keydown', decodeFailureEscHandler);
}

function decodeFailureEscHandler(e) {
  if (e.key === 'Escape') closeDecodeFailurePopup();
}

/** Modal popup for a failed decode, with buttons that open each source tab. */
function showDecodeFailurePopup(tabId, sources, reason) {
  closeDecodeFailurePopup();
  const msg = decodeFailureMessage(sources, reason);
  const make = (tag, cls, text) => {
    const el = document.createElement(tag);
    if (cls) el.className = cls;
    if (text !== undefined) el.textContent = text;
    return el;
  };
  const overlay = make('div', 'decode-error-overlay');
  overlay.id = 'decode-error-popup';
  overlay.addEventListener('click', e => { if (e.target === overlay) closeDecodeFailurePopup(); });
  const box = make('div', 'decode-error-box');
  box.setAttribute('role', 'alertdialog');
  box.setAttribute('aria-modal', 'true');
  box.setAttribute('aria-labelledby', 'decode-error-title');
  const title = make('h2', 'decode-error-title', msg.title);
  title.id = 'decode-error-title';
  box.appendChild(title);
  box.appendChild(make('p', 'decode-error-reason', msg.reason));
  box.appendChild(make('p', 'decode-error-hint', msg.hint));
  const actions = make('div', 'decode-error-actions');
  for (const key of sources) {
    const btn = make('button', 'btn', `Open ${DECODE_SOURCE_TABS[key][1]}`);
    btn.type = 'button';
    btn.addEventListener('click', () => { closeDecodeFailurePopup(); switchInnerTab(tabId, DECODE_SOURCE_TABS[key][2]); });
    actions.appendChild(btn);
  }
  const close = make('button', 'btn decode-error-close', 'Close');
  close.type = 'button';
  close.addEventListener('click', closeDecodeFailurePopup);
  actions.appendChild(close);
  box.appendChild(actions);
  overlay.appendChild(box);
  document.body.appendChild(overlay);
  decodeFailurePopupEl = overlay;
  document.addEventListener('keydown', decodeFailureEscHandler);
  if (close.focus) close.focus();
}

/** Shared Decode from Pasteboard flow. `importFn` must validate before it
 *  changes controls, so a rejected paste leaves the previous constructor; the
 *  failure is reported inline in `errorId` and in a popup naming `sources`. */
async function decodeFromPasteboard({ tabId, errorId, sources, message, importFn }) {
  let text;
  try { text = await readPasteboardText(message); }
  catch (e) { text = ''; }
  if (text === null || text === undefined) return false;  // prompt cancelled
  try {
    if (!String(text).trim()) throw new Error('The pasteboard is empty.');
    importFn(text);
    return true;
  } catch (e) {
    showErr(errorId, e.message);
    showDecodeFailurePopup(tabId, sources, e.message);
    return false;
  }
}

/** Embedded constructor URLs must escape hyphens used by the outer key. */
function encodeNestedKeyParam(url) {
  return encodeURIComponent(url).replace(/-/g,'%2D');
}

/** Pure serialization shared by URL export and cross-API decoding tests. */
function encodeKeyParam(feature, ...inputs) {
  if (FEATURE_SPEC[feature]?.encodedInputs) inputs=inputs.map(encodeNestedKeyParam);
  return '?' + new URLSearchParams({key:[feature,...inputs].join('-')}).toString();
}

/** Build a shareable URL for the given feature and inputs, then copy to clipboard. */
async function exportURL(btnId, feature, ...inputs) {
  const url = location.origin + location.pathname + encodeKeyParam(feature,...inputs);
  const btn = document.getElementById(btnId);
  const showFeedback = (text) => {
    if (!btn) return;
    const orig = btn.textContent;
    btn.textContent = text;
    setTimeout(() => { btn.textContent = orig; }, 1500);
  };
  try {
    await navigator.clipboard.writeText(url);
    showFeedback('Copied!');
  } catch (e) {
    prompt('Copy this URL:', url);
  }
}

function applyKeyParam(tabId, parsed = parseKeyParam()) {
  if (!parsed) return;
  const { feature, method, inputs } = parsed;
  switch (feature) {
    case 'domain_offset':
      setDomainOffset(tabId,inputs[0],inputs[1]);
      switchInnerTab(tabId,'domain_offset');
      break;
    case 'make_smem_layout_a':
    case 'make_smem_layout_b':
    case 'make_smem_layout_epi':
      setSml(tabId,feature.slice('make_smem_layout_'.length),...inputs);
      switchInnerTab(tabId,feature);
      break;
    case 'layout':
      document.getElementById(`${tabId}-layout-input`).value = inputs[0];
      switchInnerTab(tabId, 'layout');
      renderLayout(tabId);
      break;
    case 'tv':
      switchInnerTab(tabId, 'tv');
      // The URL carries no SMEM/GMEM check settings; leftover ones belong to a
      // different tile (see tvResetSmemCheck).
      tvResetSmemCheck(tabId);
      if (method === '2') {
        // Method 2: thr_layout + val_layout → compute TV + Tile
        document.getElementById(`${tabId}-tv-thr-input`).value = inputs[0];
        document.getElementById(`${tabId}-tv-val-input`).value = inputs[1];
        computeTVFromThrVal(tabId);
      } else {
        // Method 1 (or legacy `tv-<X>-<Y>`): direct TV + Tile
        document.getElementById(`${tabId}-tv-layout-input`).value = inputs[0];
        document.getElementById(`${tabId}-tv-tile-input`).value = inputs[1];
        renderTV(tabId);
      }
      break;
    case 'gemm':
      setGemm(tabId, gemmConstructorFromURL(inputs), inputs[6], inputs[7], inputs[8], inputs[9] === 'same' ? '' : inputs[9], Number(inputs[10]), inputs[11] === 'mk_kn_mn');
      switchInnerTab(tabId, 'gemm');
      break;
    case 'composed_layout':
      setCL(tabId,...inputs.slice(0,4),inputs[4] || 'inner');
      switchInnerTab(tabId,'composed_layout');
      break;
    case 'index':
      setIdx(tabId, inputs[0], inputs[1]);
      switchInnerTab(tabId, 'index');
      break;
    case 'composition':
      document.getElementById(`${tabId}-comp-a-input`).value = inputs[0];
      document.getElementById(`${tabId}-comp-b-input`).value = inputs[1];
      switchInnerTab(tabId, 'composition');
      renderComposition(tabId);
      break;
    case 'complement':
      document.getElementById(`${tabId}-cpl-layout-input`).value = inputs[0];
      document.getElementById(`${tabId}-cpl-cotarget-input`).value = inputs[1];
      switchInnerTab(tabId, 'complement');
      renderComplementFeature(tabId);
      break;
    case 'inverse':
      setInv(tabId, inputs[0], inputs[1]);
      switchInnerTab(tabId, 'inverse');
      break;
    case 'logical_divide':
      document.getElementById(`${tabId}-ld-a-input`).value = inputs[0];
      document.getElementById(`${tabId}-ld-tiler-input`).value = inputs[1];
      switchInnerTab(tabId, 'divide');
      renderLogicalDivide(tabId);
      break;
    case 'zipped_divide':
      document.getElementById(`${tabId}-zd-a-input`).value = inputs[0];
      document.getElementById(`${tabId}-zd-tiler-input`).value = inputs[1];
      switchInnerTab(tabId, 'zipped');
      renderZippedDivide(tabId);
      break;
    case 'local_tile':
      document.getElementById(`${tabId}-lt-a-input`).value     = inputs[0];
      document.getElementById(`${tabId}-lt-tiler-input`).value = inputs[1];
      document.getElementById(`${tabId}-lt-coord-input`).value = inputs[2];
      // proj is optional, so a link shared before it existed carries 3 inputs
      // and must clear the field rather than leave whatever was in it.
      document.getElementById(`${tabId}-lt-proj-input`).value  = inputs[3] || '';
      switchInnerTab(tabId, 'local_tile');
      renderLocalTile(tabId);
      break;
    case 'logical_product':
      document.getElementById(`${tabId}-lp-a-input`).value = inputs[0];
      document.getElementById(`${tabId}-lp-tiler-input`).value = inputs[1];
      switchInnerTab(tabId, 'product');
      renderLogicalProduct(tabId);
      break;
    case 'zipped_product':
      document.getElementById(`${tabId}-zp-a-input`).value = inputs[0];
      document.getElementById(`${tabId}-zp-tiler-input`).value = inputs[1];
      switchInnerTab(tabId, 'zipped_product');
      renderZippedProduct(tabId);
      break;
    case 'blocked_product':
      document.getElementById(`${tabId}-bp-a-input`).value = inputs[0];
      document.getElementById(`${tabId}-bp-tiler-input`).value = inputs[1];
      switchInnerTab(tabId, 'blocked_product');
      renderBlockedProduct(tabId);
      break;
    case 'raked_product':
      document.getElementById(`${tabId}-rp-a-input`).value = inputs[0];
      document.getElementById(`${tabId}-rp-tiler-input`).value = inputs[1];
      switchInnerTab(tabId, 'raked_product');
      renderRakedProduct(tabId);
      break;
    case 'make_copy_atom':
      document.getElementById(`${tabId}-mca-op-input`).value    = inputs[0];
      document.getElementById(`${tabId}-mca-bits-input`).value  = inputs[1];
      document.getElementById(`${tabId}-mca-dtype-input`).value = inputs[2];
      // The num_matrices options are per-Op, so rebuild them BEFORE assigning:
      // `.value = '2'` on a select still holding the previous Op's options is a
      // silent no-op, and the render would then use a stale k.
      const mcaOp = MCA_OPS[inputs[0]] || MCA_OPS.universal;
      mcaRenderOpParams(tabId, mcaOp);
      // LdMatrix Ops carry num_matrices and transpose; a TMEM Op's fourth field
      // is its repeat (see exportMCA). Older 3-input links omit them.
      if (inputs[3] !== undefined)
        document.getElementById(`${tabId}-mca-${mcaOp.kind === 'tmem' ? 'rep' : 'nm'}-input`).value = inputs[3];
      if (inputs[4] !== undefined && mcaOp.kind !== 'tmem')
        document.getElementById(`${tabId}-mca-trans-input`).value = inputs[4];
      // Legacy unpack_bits tails are accepted but ignored: this tab fixes it to None.
      switchInnerTab(tabId, 'make_copy_atom');
      renderMakeCopyAtom(tabId);
      break;
    case 'make_mma_atom': {
      mmaAssignAtomInputs(tabId, 'mma', inputs);
      switchInnerTab(tabId, 'make_mma_atom');
      renderMakeMmaAtom(tabId);
      break;
    }
    case 'retile':
      setRT(tabId, ...inputs);
      switchInnerTab(tabId, 'retile');
      break;
    case 'make_tiled_copy_ab':
      setMCAB(tabId, ...inputs);
      switchInnerTab(tabId, 'make_tiled_copy_ab');
      break;
    case 'make_tiled_mma': {
      mtmWriteConstructorControls(tabId, 'mtm', inputs);
      switchInnerTab(tabId, 'make_tiled_mma');
      renderMakeTiledMma(tabId);
      break;
    }
    case 'partition_abc': {
      // setPABC validates the constructor (including a WGMMA tail after the
      // optional fragment selector) and rebuilds dependent selects first.
      switchInnerTab(tabId, 'partition_abc');
      setPABC(tabId, ...inputs.slice(0, 9), inputs[9] || '', ...inputs.slice(10));
      break;
    }
    case 'partition_shape_abc': {
      switchInnerTab(tabId, 'partition_shape_abc');
      pshpApplyKey(tabId, inputs);
      break;
    }
    case 'make_fragment_abc': {
      setMfrag(tabId, inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], inputs[5],
               inputs[6] === undefined ? 0 : inputs[6], ...inputs.slice(7));
      switchInnerTab(tabId, 'make_fragment_abc');
      break;
    }
    case 'make_tiled_copy':
      // setMTC rebuilds the warp atom's num_matrices options before assigning.
      switchInnerTab(tabId, 'make_tiled_copy');
      setMTC(tabId, ...inputs.slice(0, 7));
      break;
    case 'make_tiled_copy_tv':
      switchInnerTab(tabId, 'make_tiled_copy_tv');
      setMTV(tabId, ...inputs.slice(0, 7));
      break;
    case 'make_tmem_copy':
      switchInnerTab(tabId, 'make_tmem_copy');
      setTMC(tabId, ...inputs.slice(0, 4));
      break;
    case 'make_tiled_tma_atom':
      document.getElementById(`${tabId}-tma-dtype-input`).value   = inputs[0];
      document.getElementById(`${tabId}-tma-gmem-input`).value    = inputs[1];
      document.getElementById(`${tabId}-tma-swizzle-input`).value = inputs[2];
      document.getElementById(`${tabId}-tma-smem-input`).value    = inputs[3];
      document.getElementById(`${tabId}-tma-tiler-input`).value   = inputs[4];
      document.getElementById(`${tabId}-tma-op-input`).value      = tmaOpKey(inputs[5]);
      switchInnerTab(tabId, 'make_tiled_tma_atom');
      renderMakeTiledTmaAtom(tabId);
      break;
    case 'tma_partition':
      document.getElementById(`${tabId}-tp-vals-input`).value    = inputs[0];
      document.getElementById(`${tabId}-tp-dtype-input`).value   = inputs[1];
      document.getElementById(`${tabId}-tp-swizzle-input`).value = inputs[2];
      document.getElementById(`${tabId}-tp-smem-input`).value    = inputs[3];
      document.getElementById(`${tabId}-tp-gmem-input`).value    = inputs[4];
      document.getElementById(`${tabId}-tp-op-input`).value      = tmaOpKey(inputs[5]);
      switchInnerTab(tabId, 'tma_partition');
      renderTmaPartition(tabId);
      break;
    case 'partition_sd':
      if (method === 'url') setPSDURL(tabId,inputs[0],decodeURIComponent(inputs[1]),inputs[2],inputs[3]);
      else setPSD(tabId,...inputs);
      switchInnerTab(tabId,'partition_sd');
      break;
    case 'swizzle':
      document.getElementById(`${tabId}-sw-layout-input`).value  = inputs[0];
      document.getElementById(`${tabId}-sw-swizzle-input`).value = inputs[1];
      switchInnerTab(tabId, 'swizzle');
      renderSwizzle(tabId);
      break;
  }
}
