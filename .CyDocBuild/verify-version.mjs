import { readFileSync } from 'node:fs';

const pkg = JSON.parse(readFileSync(new URL('node_modules/cydoc/package.json', import.meta.url), 'utf8'));
if (pkg.name !== 'cydoc' || pkg.version !== '0.2.0') {
  throw new Error(`CyDoc 0.2.0 required; found ${pkg.name} ${pkg.version}`);
}
console.log(`CyDoc ${pkg.version}`);
