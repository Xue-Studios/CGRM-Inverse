# Security Policy

## Threat Model & Deterministic Sandbox

`CGRM-Inverse` analyzes raster PNG images deterministically in pure Rust (`float64`):

- **Zero `eval()` / Zero shell execution:** Performs pure mathematical FFT, K-means, and bounded SDF coordinate descent with no network or subprocess calls.
- **Resource bounds:** Input images are deterministically resampled to bounded working grids (`96×96` for SDF fitting, `128×128` for 2D FFT, `256×256` reference), and primitive counts are clamped (`4..96`) to prevent memory exhaustion DoS.

## Reporting Security Vulnerabilities

Please do **not** open public GitHub issues for security vulnerabilities. Report confidentially to:

- **Email:** [security@xuestudios.com](mailto:security@xuestudios.com)
- **Subject:** `[SECURITY DISCLOSURE] - CGRM-Inverse - <Brief Description>`
