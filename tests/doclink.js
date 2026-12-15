// Print a user-guide deep link for a visualization:
//
//   node tests/doclink.js layout '(4,8):(8,1)'
//   node tests/doclink.js tv 2 '(4,8):(8,1)' '(2,2):(2,1)'     # method, then inputs
//   node tests/doclink.js --depth 1 layout '(4,8):(8,1)'       # page one level under docs/
//
// Arguments are the feature name and its inputs exactly as the tab's Export URL
// passes them to exportURL(...), so features that percent-encode nested URLs are
// handled by the app's own encodeKeyParam. Output is the Markdown link target,
// relative to a page two levels deep (docs/<scope>/<page>.md) unless --depth says
// otherwise. `node tests/run.js docs_links` opens every such link in the docs.

'use strict';

const { loadVisualizer } = require('./harness');

const args = process.argv.slice(2);
let depth = 2;
if (args[0] === '--depth') { depth = Number(args[1]); args.splice(0, 2); }
if (!args.length) {
  console.error('usage: node tests/doclink.js [--depth N] <feature> [method] <inputs...>');
  process.exit(2);
}
const V = loadVisualizer();
const query = V.encodeKeyParam(...args);
if (!V.parseKeyParam(query)) {
  console.error(`warning: ${query} does not parse; check the input count against FEATURE_SPEC`);
  process.exitCode = 1;
}
console.log('../'.repeat(depth) + query);
