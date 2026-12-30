# Contributing to CGRM-Inverse

Thank you for contributing to **CGRM-Inverse**, an open-source deterministic inverse-graphics coprocessor maintained by **Xue Studios LLC** (`https://xuestudios.com`).

## Development Guidelines

1. **Zero external vision/ML/GUI dependencies:** Keep 2D FFT, SDF optimization, SSIM/PSNR metrics, and `1600×900` visualization 100% pure Rust (`float64`).
2. **Bit-exact determinism:** Repeated decompositions of the same image must produce identical fitted primitives and canonical `SHA-256` digests.
3. **Tests & zero warnings:** Run `cargo test` and `cargo build --release` cleanly before opening a Pull Request.

## Licensing & Contributor Agreement

By submitting a Pull Request or other contribution to this repository, you agree that:

1. Your contribution is your original work (or you have the legal right to submit it).
2. Your contribution is licensed under the **Apache License, Version 2.0** (matching `LICENSE`).
3. You grant **Xue Studios LLC** a perpetual, worldwide, non-exclusive, irrevocable license to use, sublicense, distribute, and incorporate your contribution in both open-source releases and commercial/educational software products developed by Xue Studios LLC.
