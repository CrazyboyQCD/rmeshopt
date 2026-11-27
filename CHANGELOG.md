# Changelog

All notable changes to this crate are documented in this file, in the spirit of
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

## [0.1.4] - 2026-11-27

### Changed

- Simplifier: no input clones in `simplify`, `simplify_with_attributes`; `destination` may exceed `index_count`.
- Clusterizer: kd-tree node packed to the upstream 8 bytes.
- Simplifier: collapse record packed to the upstream 12 bytes, attribute gradient updates without temporary copies.

## [0.1.3] - 2026-10-22

### Changed

- Prune: SAFETY comment placement.

## [0.1.2] - 2026-10-21

### Changed

- Packaging: exclude the test fixture corpus from the published package.

## [0.1.1] - 2026-10-21

### Changed

- Packaging: exclude the bench harness from the published package.

## [0.1.0] - 2026-10-20

### Added

- Initial public release: safe, `no_std`-capable Rust port of meshoptimizer v1.3 (pin `9e1f07b1`).
- Index processing: remap, welding, sparse filter, index analysis.
- Optimization: vertex cache, overdraw, vertex fetch, stripify, spatial sort, partition.
- Simplification: quadric, sloppy, points, prune.
- Clusterization: meshlets, bounds, KD-tree; meshlet codec.
- Compression: index/vertex codecs; SIMD decode (SSSE3/AVX512, NEON, WASM SIMD128).
- Vertex filters: oct/quat/exp/color; remesher; tangents, normals, opacity maps, quantization.
- Byte-identical to the upstream scalar profile; `no_std` + `alloc`; MSRV 1.89.
