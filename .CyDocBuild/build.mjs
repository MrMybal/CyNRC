import './verify-version.mjs';
import { spawnSync } from 'node:child_process';
import { cp, mkdir, writeFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';

const command = process.argv[2] ?? 'build';
if (!['build', 'check'].includes(command)) throw new Error('Expected build or check');
const result = spawnSync(process.execPath, ['node_modules/cydoc/tools/cli.mjs', command, 'cydoc.config.json'], {
  cwd: fileURLToPath(new URL('.', import.meta.url)), stdio: 'inherit'
});
if (result.error) throw result.error;
if (result.status !== 0) process.exit(result.status ?? 1);
await cp(new URL('reader.html', import.meta.url), new URL('../Documentation/Documentation.html', import.meta.url));
const notices = new URL('../Documentation/DocData/notices/', import.meta.url);
await mkdir(notices, { recursive: true });
for (const name of ['CyDoc-MIT.txt', 'marked-MIT.txt', 'Prism-MIT.txt', 'esbuild-MIT.txt']) {
  await cp(new URL(`../licenses/${name}`, import.meta.url), new URL(name, notices));
}
await writeFile(new URL('README.txt', notices), 'This manual uses CyDoc 0.2.0 (MIT). marked, Prism and esbuild are MIT-licensed generation tools. Their complete notices accompany this file. CyNRC uses the separate MIT license supplied at the repository root.\n');
