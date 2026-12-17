// Validate every math block in a Markdown file against MathJax v3 configured the way
// Typora configures it (default packages + autoload, noundefined, noerrors).
// usage: node check_math.mjs <file.md> [more.md ...]
import { readFileSync } from 'fs';
import { mathjax } from 'mathjax-full/js/mathjax.js';
import { TeX } from 'mathjax-full/js/input/tex.js';
import { SVG } from 'mathjax-full/js/output/svg.js';
import { liteAdaptor } from 'mathjax-full/js/adaptors/liteAdaptor.js';
import { RegisterHTMLHandler } from 'mathjax-full/js/handlers/html.js';
import { AllPackages } from 'mathjax-full/js/input/tex/AllPackages.js';

const adaptor = liteAdaptor();
RegisterHTMLHandler(adaptor);

// Typora's MathJax loads these by default and autoloads the rest in the browser. Autoload
// needs a DOM, so it is off here: this list is deliberately a strict subset of what Typora
// can render, so anything that passes here certainly renders in Typora.
const PACKAGES = ['base', 'ams', 'newcommand', 'configmacros', 'noerrors',
                  'boldsymbol', 'mathtools', 'cases', 'color'];
let errors = [];
const tex = new TeX({
  packages: PACKAGES,
  formatError(jax, err) { errors.push(err.message); return jax.formatError(err); },
});
const svg = new SVG({ fontCache: 'none' });
const doc = mathjax.document('', { InputJax: tex, OutputJax: svg });

const CJK = /[\u3000-\u303f\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff00-\uffef]/;

function extract(src) {
  const lines = src.split('\n');
  const kept = [];
  let inFence = false;
  for (const ln of lines) {
    if (/^\s*(```|~~~)/.test(ln)) { inFence = !inFence; kept.push(''); continue; }
    kept.push(inFence ? '' : ln.replace(/`[^`]*`/g, ''));
  }
  const text = kept.join('\n');
  const out = [];
  const blockRe = /\$\$([\s\S]*?)\$\$/g;
  let m;
  while ((m = blockRe.exec(text)) !== null) {
    out.push({ kind: 'display', tex: m[1], line: text.slice(0, m.index).split('\n').length });
  }
  const stripped = text.replace(blockRe, (s) => '\n'.repeat(s.split('\n').length - 1));
  const inlineRe = /(?<!\$)\$(?!\$)([^\n$]+?)\$(?!\$)/g;
  while ((m = inlineRe.exec(stripped)) !== null) {
    out.push({ kind: 'inline', tex: m[1], line: stripped.slice(0, m.index).split('\n').length });
  }
  return out.sort((a, b) => a.line - b.line);
}

let totalBad = 0, totalBlocks = 0;
for (const file of process.argv.slice(2)) {
  const blocks = extract(readFileSync(file, 'utf8'));
  let bad = 0;
  for (const b of blocks) {
    errors = [];
    const node = doc.convert(b.tex, { display: b.kind === 'display' });
    const html = adaptor.innerHTML(node);
    const problems = [...errors];
    const merr = /data-mjx-error="([^"]*)"/.exec(html);
    if (merr) problems.push(merr[1]);
    if (/class="merror"/.test(html) && !problems.length) problems.push('merror node');
    if (CJK.test(b.tex)) problems.push('CJK inside math (renders as tofu in the math font)');
    if (problems.length) {
      bad++;
      console.log(`  L${b.line} [${b.kind}] ${problems.join(' | ')}`);
      console.log(`      ${b.tex.trim().replace(/\s+/g, ' ').slice(0, 150)}`);
    }
  }
  totalBad += bad; totalBlocks += blocks.length;
  console.log(`${file}: ${blocks.length} math blocks, ${bad} with problems`);
}
process.exit(totalBad ? 1 : 0);
