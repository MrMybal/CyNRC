# Documentation toolchain

This workspace builds the bilingual CyNRC manual using **CyDoc 0.2.0**. CyNRC itself remains version **0.1.0**.

With Node.js 22+ and npm installed, run here:

```sh
npm ci
npm run build
npm run check
```

Both CyDoc commands write `../Documentation/`. Edit `manual/en/`, translate every page under `manual/fr/`, keep page IDs and explicit anchors identical, then regenerate. Do not edit the generated bundles. The public reader is `../Documentation/Documentation.html`; distribute its complete directory. Build records and screenshots used for verification belong in the ignored `internal/` directory.

The vendored `vendor/cydoc-0.2.0.tgz` was produced with `npm pack --ignore-scripts` from the built, unmodified official CyDoc checkout at commit `3d6b2f555d91b30439aafadb7a2377eb0481263e`. It contains the library, compiler, guides and license, without CyDoc Studio. Its SHA-256 is recorded in `vendor/SHA256SUMS`. The lockfile pins its dependency tree, and `verify-version.mjs` rejects another reader version. CyDoc is not installed from the unrelated npm registry package of the same name.

CyDoc source and license: <https://github.com/MrMybal/CyDoc>.
