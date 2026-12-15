// The user guide's page script (_includes/head_custom.html) under a minimal
// DOM: live-example groups start folded and unloaded, unfolding loads only the
// chosen example, choice buttons switch which one is shown, a reported height
// sizes the box at the app's proportions, and the sidebar hides from a
// remembered icon left of the search box. No browser, no dependencies.
'use strict';
const fs = require('fs');
const path = require('path');
const vm = require('vm');

function el(tag) {
  const classes = new Set(), attrs = {}, listeners = {};
  const node = {
    tagName: tag.toUpperCase(), children: [], parentNode: null, style: {}, hidden: false, textContent: '',
    clientWidth: 0, contentWindow: null,
    classList: { add: c => classes.add(c), remove: c => classes.delete(c), contains: c => classes.has(c),
      toggle(c, on) { if (on === undefined) on = !classes.has(c); on ? classes.add(c) : classes.delete(c); } },
    get className() { return [...classes].join(' '); },
    set className(v) { classes.clear(); String(v).split(/\s+/).filter(Boolean).forEach(c => classes.add(c)); },
    setAttribute(k, v) { attrs[k] = String(v); }, getAttribute: k => (k in attrs ? attrs[k] : null),
    appendChild(c) { if (c.parentNode) c.parentNode.children = c.parentNode.children.filter(x => x !== c);
      c.parentNode = node; node.children.push(c); return c; },
    insertBefore(c, ref) { node.appendChild(c); if (ref) { node.children.pop();
      node.children.splice(node.children.indexOf(ref), 0, c); } return c; },
    get firstChild() { return node.children[0] || null; },
    get nextSibling() { const p = node.parentNode; return p ? p.children[p.children.indexOf(node) + 1] || null : null; },
    addEventListener(t, fn) { (listeners[t] ||= []).push(fn); },
    click() { for (const fn of listeners.click || []) fn({}); },
    all() { return node.children.flatMap(c => [c, ...c.all()]); },
    querySelectorAll(sel) {
      const m = /^(\w+)?\.([\w-]+)(?:\.([\w-]+))?$/.exec(sel);
      return node.all().filter(n => (!m[1] || n.tagName === m[1].toUpperCase()) &&
        n.classList.contains(m[2]) && (!m[3] || n.classList.contains(m[3])));
    },
    querySelector(sel) { return node.querySelectorAll(sel)[0] || null; },
  };
  return node;
}

function page(storage = new Map()) {
  const body = el('body'), docEvents = {}, winEvents = {};
  const side = body.appendChild(el('header')); side.className = 'side-bar';
  side.appendChild(el('div')).className = 'site-header';
  side.appendChild(el('nav')).className = 'site-nav';
  const bar = body.appendChild(el('div')); bar.className = 'main-header';
  bar.appendChild(el('div')).className = 'search';
  bar.appendChild(el('nav')).className = 'aux-nav';
  const document = {
    documentElement: el('html'),
    createElement: el,
    querySelectorAll: sel => body.querySelectorAll(sel),
    querySelector: sel => body.querySelector(sel),
    addEventListener: (t, fn) => (docEvents[t] ||= []).push(fn),
  };
  const window = { addEventListener: (t, fn) => (winEvents[t] ||= []).push(fn),
    localStorage: { getItem: k => (storage.has(k) ? storage.get(k) : null), setItem: (k, v) => storage.set(k, String(v)) } };
  const group = (labels) => {
    const g = body.appendChild(el('div')); g.className = 'viz-embed';
    labels.forEach((label, i) => {
      const f = g.appendChild(el('iframe')); f.className = 'viz-embed-frame';
      f.setAttribute('data-src', `../../?key=layout-${i}&amp;embed=1`);
      if (label) f.setAttribute('data-label', label);
      f.contentWindow = { id: `${labels.length}-${i}` };
    });
    return g;
  };
  return { body, side, bar, document, window, group, storage,
    fire: (where, t, e) => (where === 'doc' ? docEvents : winEvents)[t].forEach(fn => fn(e)) };
}

function runDocsEmbedTests() {
  const results = { pass: 0, fail: 0, failures: [] };
  const check = (label, ok) => { if (ok) results.pass++; else { results.fail++; results.failures.push(label); } };
  const html = fs.readFileSync(path.join(__dirname, '..', '_includes', 'head_custom.html'), 'utf8');
  const script = /<script>([\s\S]*)<\/script>/.exec(html)[1];

  const p = page();
  const single = p.group(['']), pair = p.group(['(4,8):(1,4)', '(4,8):(8,1)']);
  vm.runInNewContext(script, { document: p.document, window: p.window, Array, Math });
  p.fire('doc', 'DOMContentLoaded');

  const parts = g => ({ toggle: g.children.find(c => c.tagName === 'BUTTON'),
    body: g.children.find(c => c.tagName === 'DIV'), box: g.querySelector('div.viz-embed-box'),
    frames: g.querySelectorAll('iframe.viz-embed-frame'), choices: g.querySelectorAll('div.viz-embed-choices') });
  const s = parts(single), d = parts(pair);
  check('a group starts folded behind "Show Interactive Visualization"',
    s.toggle.textContent === 'Show Interactive Visualization' && s.body.hidden);
  check('nothing loads while folded', [...s.frames, ...d.frames].every(f => f.getAttribute('src') === null));
  check('a single example has no choice buttons', s.choices.length === 0);
  check('several examples get one labelled button each',
    d.choices.length === 1 && d.choices[0].children.map(b => b.textContent).join('|') === '(4,8):(1,4)|(4,8):(8,1)');

  d.box.clientWidth = 600;
  d.toggle.click();
  check('unfolding shows the body and renames the button', !d.body.hidden && d.toggle.textContent === 'Hide Interactive Visualization');
  check('unfolding loads only the first example', d.frames[0].getAttribute('src') === '../../?key=layout-0&amp;embed=1' && d.frames[1].getAttribute('src') === null);
  check('only one example is displayed', d.frames[0].classList.contains('is-active') && !d.frames[1].classList.contains('is-active'));
  check('the chosen button is marked', d.choices[0].children[0].classList.contains('btn-primary'));

  p.fire('win', 'message', { source: d.frames[0].contentWindow, data: { type: 'cute-viz-embed-height', height: 900 } });
  check('the app is laid out at 1200px and scaled to the column', d.frames[0].style.width === '1200px' && d.frames[0].style.transform === 'scale(0.5)');
  check('the box keeps the app\'s proportions', d.box.style.height === '450px');

  d.choices[0].children[1].click();
  check('choosing the second example shows only it, and loads it',
    d.frames[1].classList.contains('is-active') && !d.frames[0].classList.contains('is-active') && d.frames[1].getAttribute('src') !== null);
  p.fire('win', 'message', { source: d.frames[0].contentWindow, data: { type: 'cute-viz-embed-height', height: 0 } });
  check('a hidden example reporting 0 keeps its height', d.frames[0].vizContentHeight === 900);

  d.toggle.click(); d.toggle.click();
  check('folding and unfolding keeps the chosen example', d.frames[1].classList.contains('is-active'));

  // The navigation sidebar hides from an icon left of the search box, remembered across pages.
  const nav = p.bar.children[0];
  const rootEl = p.document.documentElement;
  check('an icon button sits left of the search box',
    nav.tagName === 'BUTTON' && nav.classList.contains('guide-nav-toggle') && p.bar.children[1].classList.contains('search') &&
    /<svg\b/.test(nav.innerHTML) && !nav.textContent && p.side.children.length === 2);
  check('the sidebar starts open, offering "Hide navigation"',
    !rootEl.classList.contains('guide-nav-collapsed') && nav.getAttribute('aria-label') === 'Hide navigation');
  const collapseIcon = nav.innerHTML;
  nav.click();
  check('the icon hides the sidebar and turns into the expand icon',
    rootEl.classList.contains('guide-nav-collapsed') && nav.getAttribute('aria-label') === 'Show navigation' &&
    nav.innerHTML !== collapseIcon && /<svg\b/.test(nav.innerHTML));
  check('hiding removes the whole sidebar, footer included (the theme forces the footer visible with !important)',
    /html\.guide-nav-collapsed \.side-bar \{ display: none !important; \}/.test(html));
  check('the choice is remembered', p.storage.get('cute-guide.nav-collapsed') === '1');
  const next = page(p.storage);
  vm.runInNewContext(script, { document: next.document, window: next.window, Array, Math });
  next.fire('doc', 'DOMContentLoaded');
  const nextNav = next.bar.children[0];
  check('the next page opens hidden, with the expand icon',
    next.document.documentElement.classList.contains('guide-nav-collapsed') && nextNav.getAttribute('aria-label') === 'Show navigation');
  nextNav.click();
  check('expanding restores it', !next.document.documentElement.classList.contains('guide-nav-collapsed') && p.storage.get('cute-guide.nav-collapsed') === '0');
  return results;
}

module.exports = { runDocsEmbedTests };

if (require.main === module) {
  const r = runDocsEmbedTests();
  for (const f of r.failures) console.log(`  FAIL  ${f}`);
  console.log(`\n${r.fail ? 'FAIL' : 'PASS'} ${r.pass}/${r.pass + r.fail} docs-embed checks`);
  process.exit(r.fail ? 1 : 0);
}
