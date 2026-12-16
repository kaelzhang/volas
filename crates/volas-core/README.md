# volas-core

Internal sub-crate of [volas](https://crates.io/crates/volas). It is published only so that `volas` can depend on it; its API carries no stability promise and may change in any release. Depend on `volas` instead.

This crate implements the pure-Rust columnar data model (`DataFrame`, `Series`, `Column`, `Index`, validity bitmaps, and memory admission) used across the [volas](https://github.com/kaelzhang/volas) workspace.

## License

[MIT](https://github.com/kaelzhang/volas/blob/main/LICENSE)
