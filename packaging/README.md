# Packaging

Bundling and installer scripts for `rt-ir-cab` and `rt-ir-reverb`.

## Bundles (all platforms)

NIH-plug's bundler produces the plugin bundles into `target/bundled/`:

```sh
just bundle-all          # CLAP + VST3, with the egui editor (needs X11/OpenGL)
just bundle-headless     # CLAP + VST3, no editor (no system libraries)
```

- **CLAP**: `rt-ir-cab.clap`, `rt-ir-reverb.clap` (single files).
- **VST3**: `rt-ir-cab.vst3/`, `rt-ir-reverb.vst3/` (bundle directories).

> **LV2:** NIH-plug exports CLAP and VST3 only.  An LV2 build needs a CLAP→LV2
> bridge; the installers reserve `/usr/lib/lv2` (Linux) for when one is added.

## Cross-target bundles

`nix develop .#release` adds cross linkers on top of the GUI libs, so one Linux
machine builds every target in the justfile's `release_targets`:

| Target | Linker (from the flake) | Archive |
|--------|-------------------------|---------|
| `x86_64-unknown-linux-gnu` | host | `.tar.gz` + `amd64.deb` |
| `aarch64-unknown-linux-gnu` | `pkgsCross.aarch64-multiplatform` | `.tar.gz` + `arm64.deb` |
| `x86_64-pc-windows-gnu` | `pkgsCross.mingwW64` (CRT linked statically) | `.zip` |

```sh
nix develop .#release
just bundle-target aarch64-unknown-linux-gnu   # clears target/bundled first
```

The editors `dlopen()` X11/GL at runtime, so cross builds need only a linker,
not a target sysroot.  Linux bundles need glibc ≥ 2.35 (Ubuntu 22.04,
Debian 12).  macOS can't be cross-built from Linux (Apple SDK); the GitHub
release workflow builds it.

## Per-platform archives

```sh
just package 0.1.0 [triple]   # archive of target/bundled → dist/ (default: host)
                              # (+ a .deb for Linux targets, + SHA256SUMS)
just dist 0.1.0               # bundle-target + package for every release target
```

`package.sh` strips the Nix-store `RUNPATH` from Linux bundles (`patchelf`).

## Installers

| Platform | Tool | Script | Installs to |
|----------|------|--------|-------------|
| Linux    | `dpkg-deb` | [`build-deb.sh`](build-deb.sh) | `/usr/lib/{clap,vst3}` |
| macOS    | `pkgbuild` | [`macos/build-pkg.sh`](macos/build-pkg.sh) | `/Library/Audio/Plug-Ins/{CLAP,VST3}` |
| Windows  | Inno Setup | [`windows/rt-ir-plugins.iss`](windows/rt-ir-plugins.iss) | `Common Files\{CLAP,VST3}` |

Each installer takes a version argument / define and reads from `target/bundled`.
macOS signing + notarisation and Windows code-signing are documented inline in
their scripts — fill in your Developer ID / certificate before shipping.

## Release

```sh
nix develop .#release --command just release vX.Y.Z
```

1. `just dist` builds and packages every `release_targets` triple into `dist/`.
2. `just tag` creates the annotated tag and pushes it to `origin` (Codeberg)
   and `Github`.
3. The Codeberg release is created through the Forgejo API (needs
   `CODEBERG_TOKEN`), notes from `git cliff --latest`, and `dist/*` uploaded.
4. The same assets go to a GitHub release via `gh` (skipped when `gh` isn't
   authenticated — run `gh auth login` once).

The tag push also starts `.github/workflows/release.yaml` on GitHub, which
builds macOS and attaches `rt-ir-plugins-*-macos-aarch64.tar.gz` +
`SHA256SUMS-macos-aarch64` to the same release.  The Codeberg release has no
macOS archive.
