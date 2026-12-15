// Swizzle tab — visualize a CuTe Swizzle<B, M, S> as a before/after pair of
// grids over a base layout. Top = base layout (cells show logical offset `a`).
// Bottom = swizzled layout (cells show `a → b` where b = Swizzle<B,M,S>.apply(a)).
// Functions become globals on `window` (no module system).

function generateSwizzleTabContent(id) {
  return `
    <!-- Swizzle panel -->
    <div id="${id}-tab-swizzle" class="panel">
      <div class="controls">
        <h2>Swizzle</h2>
        ${layoutInputField({
          id: `${id}-sw-layout-input`,
          label: 'Layout &mdash; the base shape/stride (offsets = layout(m, n))',
          value: '(8, 8):(8, 1)'
        })}
        ${layoutInputField({
          id: `${id}-sw-swizzle-input`,
          label: 'Swizzle &mdash; <code>B, M, S</code> (e.g. <code>3, 0, 3</code>)',
          hint: 'matches CuTe\'s <code>Swizzle&lt;B, M, S&gt;</code>',
          value: '3, 0, 3'
        })}
        ${statusDivs(`${id}-sw`)}
        <div id="${id}-sw-result" class="comp-result-box"></div>
        <button class="btn btn-render" onclick="renderSwizzle('${id}')">Render</button>
        <button class="btn btn-render" style="margin-top:6px;background:#111827" id="${id}-sw-export" onclick="exportSW('${id}')">Export URL</button>

        <div class="presets">
          <h3>Presets</h3>
          <div class="preset-list">
            <button class="preset-btn" onclick="setSW('${id}','(8, 8):(8, 1)','3, 0, 3')">8x8 row-maj + Swizzle&lt;3,0,3&gt;</button>
            <button class="preset-btn" onclick="setSW('${id}','(16, 16):(16, 1)','3, 0, 3')">16x16 row-maj + Swizzle&lt;3,0,3&gt;</button>
            <button class="preset-btn" onclick="setSW('${id}','(8, 32):(32, 1)','3, 3, 3')">8x32 row-maj + Swizzle&lt;3,3,3&gt; (typical SMEM matmul)</button>
            <button class="preset-btn" onclick="setSW('${id}','(16, 16):(1, 16)','2, 2, 2')">16x16 col-maj + Swizzle&lt;2,2,2&gt;</button>
            <button class="preset-btn" onclick="setSW('${id}','(8, 8):(8, 1)','0, 0, 0')">8x8 row-maj + Swizzle&lt;0,0,0&gt; (identity — no-op)</button>
          </div>
        </div>

        <div class="hint">
          A <code>Swizzle&lt;B, M, S&gt;</code> is a pure integer-offset permutation:
          it XORs the <code>B</code> bits at position <code>M + S</code> into the
          <code>B</code> bits at position <code>M</code>. The top grid shows the
          base layout (cell <code>(m, n)</code> = logical offset <code>a</code>);
          the bottom grid shows the same coord's swizzled offset as
          <code>a &rarr; b</code> where <code>b = a &oplus; (((a &gt;&gt; (M+S)) &amp; ((1&lt;&lt;B)-1)) &lt;&lt; M)</code>.<br><br>
          <b>Colour = chunk.</b> A chunk is a run of <code>2<sup>M</sup></code>
          offsets, and the colour is the chunk's position within a row of
          <code>2<sup>B</sup></code> chunks: bits <code>[M, M+B)</code> of the offset,
          exactly the bits the swizzle rewrites. The top grid colours
          <code>a</code>, the bottom grid <code>b</code>, so the bottom shows where
          each chunk moved. For SMEM, a 16-byte chunk spans 4 banks, so cells
          in one column with different colours are in different banks.<br><br>
          Swizzle is a bijection, so every colour appears exactly as many times
          below as in the top grid (just shuffled). With <code>B &gt; 3</code> the
          8 colours repeat.
        </div>
      </div>

      <div class="comp-results" style="grid-template-columns:1fr">
        ${layoutVisualization({hostId:`${id}-sw-base-svg`,title:'Base layout',titleId:`${id}-sw-base-title`,
          onMode:mode=>`toggleSwizzleMode('${id}','${mode}')`})}
        ${layoutVisualization({hostId:`${id}-sw-swizzled-svg`,title:'Swizzled layout',titleId:`${id}-sw-swizzled-title`,
          onMode:mode=>`toggleSwizzleMode('${id}','${mode}')`})}
      </div>
    </div>`;
}

const swState = {};

/** Colour by chunk: bits [M, M+B) of an offset, the field the swizzle
 *  rewrites. Colouring by the offset itself cannot show a swizzle with M >= 3,
 *  which never changes the low 3 bits that an 8-colour palette keys on. */
function swChunkColor(x, sw) {
  return colorHighlight((x >>> sw.M) & ((1 << sw.B) - 1));
}

// CuTe's Swizzle<B,M,S>::apply: XOR B bits at position M+S into B bits at M.
function swApply(x, sw) {
  const { B, M, S } = sw;
  const mask = (1 << B) - 1;
  const srcBits = (x >>> (M + S)) & mask;
  return x ^ (srcBits << M);
}

// Parse a swizzle spec. Accepts "B,M,S" / "B M S" / "Swizzle<B,M,S>".
function swParse(str) {
  const s = (str || '').trim();
  if (!s) return null;
  const m = s.match(/^\s*(?:Swizzle\s*<\s*)?(\d+)\s*[,\s]\s*(\d+)\s*[,\s]\s*(\d+)\s*>?\s*$/i);
  if (!m) return null;
  const B = parseInt(m[1], 10);
  const M = parseInt(m[2], 10);
  const S = parseInt(m[3], 10);
  if (B < 0 || M < 0 || S < 0 || (B + M + S) >= 31) return null;
  return { B, M, S };
}

function renderSwizzle(tabId) {
  showErr(`${tabId}-sw-error`, '');
  try {
    const layoutStr  = document.getElementById(`${tabId}-sw-layout-input`).value;
    const swizzleStr = document.getElementById(`${tabId}-sw-swizzle-input`).value;

    updateRankWarning(`${tabId}-sw-warning`, [['Layout', layoutStr]]);

    const sw = swParse(swizzleStr);
    if (!sw) {
      throw new Error('Invalid swizzle. Use B, M, S (e.g. "3, 0, 3") ' +
        'with B ≥ 0, M ≥ 0, S ≥ 0, and B + M + S < 31.');
    }

    const parsed = parseLayout(layoutStr);
    const state=swState[tabId] = { parsed, sw, layoutStr, mode:swState[tabId]?.mode || new Set(['value']) };

    const resultEl = document.getElementById(`${tabId}-sw-result`);
    resultEl.textContent = `Swizzle<${sw.B}, ${sw.M}, ${sw.S}> applied to ${layoutStr.trim()}`;
    resultEl.classList.add('visible');

    // Both grids colour by chunk (swChunkColor): the top by a, the bottom by b,
    // so the bottom shows where each chunk of the top moved.
    const chunk = x => swChunkColor(x, sw);
    renderLayoutVisualization({hostId:`${tabId}-sw-base-svg`,shape:parsed.shape,stride:parsed.stride,modes:state.mode,colorFn:chunk});
    document.getElementById(`${tabId}-sw-base-title`).textContent =
      `Base layout: ${layoutStr.trim()}`;

    // Bottom: same grid, cell text "a → b", coloured by b's chunk.
    renderLayoutVisualization({hostId:`${tabId}-sw-swizzled-svg`,shape:parsed.shape,stride:parsed.stride,
      modes:state.mode,swizzle:sw,colorFn:chunk,valueLabel:(value,physical)=>`${value} → ${physical}`});
    document.getElementById(`${tabId}-sw-swizzled-title`).textContent =
      `Swizzled: Swizzle<${sw.B}, ${sw.M}, ${sw.S}>  (cells show  a → b = swizzle(a))`;

    updateOuterTabLabel(tabId, `Swizzle:${layoutStr.trim()}`);
  } catch (e) {
    showErr(`${tabId}-sw-error`, e.message);
    const resultEl = document.getElementById(`${tabId}-sw-result`);
    if (resultEl) resultEl.classList.remove('visible');
    ['base', 'swizzled'].forEach(w => {
      const el = document.getElementById(`${tabId}-sw-${w}-svg`);
      if (el) el.innerHTML = '';
    });
  }
}

function toggleSwizzleMode(tabId,mode) {
  const state=swState[tabId] ||= {mode:new Set(['value'])};
  toggleLayoutVisualizationMode(state.mode,mode);
  renderSwizzle(tabId);
}

function setSW(tabId, layout, swizzle) {
  document.getElementById(`${tabId}-sw-layout-input`).value = layout;
  document.getElementById(`${tabId}-sw-swizzle-input`).value = swizzle;
  renderSwizzle(tabId);
}

function exportSW(tabId) {
  const layout  = document.getElementById(`${tabId}-sw-layout-input`).value;
  const swizzle = document.getElementById(`${tabId}-sw-swizzle-input`).value;
  exportURL(`${tabId}-sw-export`, 'swizzle', layout, swizzle);
}
