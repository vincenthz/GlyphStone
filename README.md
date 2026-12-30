# GlyphStone

A fast, GPU-accelerated native PDF viewer built with [GPUI](https://crates.io/crates/gpui), [hayro](https://github.com/LaurenzV/hayro), and embedded local AI via [biv](https://github.com/vincenthz/biv).

## Building the macOS App

```sh
./scripts/bundle-macos.sh        # release bundle -> target/release/bundle/GlyphStone.app
./scripts/bundle-macos.sh debug  # debug bundle   -> target/debug/bundle/GlyphStone.app
```
