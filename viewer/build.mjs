// Builds the viewer into the Python package: npm ci && npm run build
//
// The result is committed, so that installing ManimVTK needs no Node.js.

import { build } from 'esbuild';
import { createHash } from 'node:crypto';
import { copyFileSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const target = join(here, '..', 'manimvtk', 'vtk', 'viewer');

const result = await build({
  entryPoints: [join(here, 'src', 'page.js')],
  bundle: true,
  minify: true,
  format: 'iife',
  target: ['es2020'],
  define: { global: 'window' },
  legalComments: 'none',
  metafile: true,
  outfile: join(target, 'page.min.js'),
});
copyFileSync(join(here, 'src', 'page.html'), join(target, 'page.html'));

// What this build was made from. A test compares it with the source.
const digest = createHash('sha256');
for (const file of ['src/page.html', 'src/page.js', 'src/viewer.js', 'package-lock.json']) {
  digest.update(readFileSync(join(here, file), 'utf8').replace(/\r\n/g, '\n'));
}
writeFileSync(join(target, 'SOURCE_HASH'), digest.digest('hex') + '\n');

// The licenses of everything that ended up in the bundle have to travel with it.
const packages = new Set();
for (const input of Object.keys(result.metafile.inputs)) {
  const match = input.match(/node_modules\/((?:@[^/]+\/)?[^/]+)/g);
  if (match) packages.add(match.at(-1).replace('node_modules/', ''));
}
let notices =
  'The ManimVTK web viewer (page.min.js) contains the following software.\n';
for (const name of [...packages].sort()) {
  const folder = join(here, 'node_modules', name);
  const info = JSON.parse(readFileSync(join(folder, 'package.json'), 'utf8'));
  const file = readdirSync(folder).find((entry) => /^(licen[sc]e|copying)/i.test(entry));
  let text;
  if (file) {
    text = readFileSync(join(folder, file), 'utf8');
  } else {
    // Some packages keep their license at the end of the README.
    const readme = readdirSync(folder).find((entry) => /^readme/i.test(entry));
    const body = readme ? readFileSync(join(folder, readme), 'utf8') : '';
    const start = body.search(/^#*\s*licen[sc]e\b.*$/im);
    text = start < 0 ? '' : body.slice(start);
  }
  if (!/copyright/i.test(text)) {
    throw new Error(`Found no license text for ${name}. Check by hand before shipping it.`);
  }
  notices += `\n${'='.repeat(78)}\n${name} ${info.version} (${info.license})\n${'='.repeat(78)}\n\n`;
  notices += text.trim() + '\n';
}
writeFileSync(join(target, 'THIRD_PARTY_LICENSES.txt'), notices);
console.log(`Bundled ${packages.size} packages: ${[...packages].sort().join(', ')}`);
