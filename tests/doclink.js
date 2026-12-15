// Print a user-guide deep link for a visualization:
//
//   node tests/doclink.js layout '(4,8):(8,1)'
//   node tests/doclink.js tv 2 '(4,8):(8,1)' '(2,2):(2,1)'     # method, then inputs
//   node tests/doclink.js --depth 1 layout '(4,8):(8,1)'       # page one level under docs/
//   node tests/doclink.js --embed layout '(4,8):(8,1)'         # link plus its live example
//
// Arguments are the feature name and its inputs exactly as the tab's Export URL
// passes them to exportURL(...), so features that percent-encode nested URLs are
// handled by the app's own encodeKeyParam. Output is the Markdown link target,
// relative to a page two levels deep (docs/<scope>/<page>.md) unless --depth says
// otherwise. With --embed it prints the Open ↗ link and the folded live example
// (the app in `&embed=1` mode) to put at the end of the example's section. To
// let readers choose between several examples, put their <iframe>s in one
// <div class="viz-embed"> and give each a data-label for its button. `node tests/run.js docs_links` opens every link and
// live example in the docs, and requires a live example for each Open ↗ link.

'use strict';

const { loadVisualizer } = require('./harness');

const args = process.argv.slice(2);
let depth = 2, embed = false;
for (;;) {
  if (args[0] === '--depth') { depth = Number(args[1]); args.splice(0, 2); }
  else if (args[0] === '--embed') { embed = true; args.shift(); }
  else break;
}
if (!args.length) {
  console.error('usage: node tests/doclink.js [--depth N] [--embed] <feature> [method] <inputs...>');
  process.exit(2);
}
const V = loadVisualizer();
const query = V.encodeKeyParam(...args);
if (!V.parseKeyParam(query)) {
  console.error(`warning: ${query} does not parse; check the input count against FEATURE_SPEC`);
  process.exitCode = 1;
}
const target = '../'.repeat(depth) + query;
if (!embed) console.log(target);
else console.log(`[Open ↗](${target})\n\n<div class="viz-embed">\n` +
  `<iframe class="viz-embed-frame" data-src="${target}&amp;embed=1" title="Live example" ` +
  `allow="clipboard-read; clipboard-write; fullscreen"></iframe>\n</div>`);
