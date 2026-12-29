# Bundled Typography Licenses (Offline Distribution)

The integrated PS-09 Forensic Workbench bundles two open-source typefaces locally inside the Vite production build (`src/assets/fonts/`), ensuring offline availability and zero external CDN requests.

## 1. Inter
- **Source:** `@fontsource/inter` (copied to `src/assets/fonts/inter/`)
- **Copyright:** Copyright 2016 The Inter Project Authors
- **License:** SIL Open Font License, Version 1.1 (`src/assets/fonts/inter/LICENSE`)
- **Bundled Weights:** Regular (400), Medium (500), SemiBold (600), Bold (700)
- **Usage:** Primary application headings, navigation, task labels, body text, and interactive controls.

## 2. IBM Plex Mono
- **Source:** `@fontsource/ibm-plex-mono` (copied to `src/assets/fonts/ibm-plex-mono/`)
- **Copyright:** Copyright 2017 IBM Corp.
- **License:** SIL Open Font License, Version 1.1 (`src/assets/fonts/ibm-plex-mono/LICENSE`)
- **Bundled Weights:** Regular (400), Medium (500), SemiBold (600)
- **Usage:** SHA-256 digests, measurements, timestamps, frame indices, model identifiers, parameter values, and diagnostic JSON.
