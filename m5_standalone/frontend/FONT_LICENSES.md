# Bundled Typography Licenses (Offline Distribution)

The M5 Photometric Restoration UI bundles two open-source font families directly inside the Vite production bundle via `@fontsource/*` WOFF2 packages, eliminating all runtime network/CDN font requests.

## 1. Inter (`@fontsource/inter`)
- **Copyright:** Copyright 2016 The Inter Project Authors (https://github.com/rsms/inter)
- **License:** SIL Open Font License, Version 1.1 (OFL-1.1)
- **Bundled Weights:** Regular (400), Medium (500), SemiBold (600), Bold (700)
- **Usage:** Primary UI headings, labels, navigation, documentation, controls.

## 2. IBM Plex Mono (`@fontsource/ibm-plex-mono`)
- **Copyright:** Copyright 2017 IBM Corp. All rights reserved. (https://github.com/IBM/plex)
- **License:** SIL Open Font License, Version 1.1 (OFL-1.1)
- **Bundled Weights:** Regular (400), Medium (500), SemiBold (600)
- **Usage:** Technical telemetry, frame indices, timestamps, SHA-256 hashes, mathematical formula cards, execution parameters, and JSON manifests (`font-variant-numeric: tabular-nums`).

---

## SIL OPEN FONT LICENSE Version 1.1 - 26 February 2007

Permission is hereby granted, free of charge, to any person obtaining a copy of the Font Software, to use, study, copy, merge, embed, modify, redistribute, and sell modified and unmodified copies of the Font Software under the SIL OFL 1.1 terms bundled in `node_modules/@fontsource/inter/LICENSE` and `node_modules/@fontsource/ibm-plex-mono/LICENSE`.
