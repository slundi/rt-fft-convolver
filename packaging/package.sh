#!/usr/bin/env bash
# Stage a release archive into dist/ from the bundles in target/bundled.
# Produces a .tar.gz (Linux/macOS) or .zip (Windows) of the CLAP + VST3
# bundles, a .deb for Linux targets, and a SHA256SUMS over dist/.
#
# TARGET is the Rust triple the bundles were built for (default: the host), so
# cross builds from `just dist` get the right platform name and deb arch.
#
# Bundle first: `just bundle-target <triple>` (or the release CI per OS).
set -euo pipefail

version="${1:?usage: package.sh VERSION [TARGET]}"
target="${2:-$(rustc -vV | sed -n 's/^host: //p')}"
root="$(cd "$(dirname "$0")/.." && pwd)"
bundled="$root/target/bundled"
dist="$root/dist"

[ -d "$bundled" ] || {
    echo "package: no bundles in $bundled — run 'just bundle-target $target' first" >&2
    exit 1
}
mkdir -p "$dist"

case "$target" in
x86_64-unknown-linux-gnu) plat="linux-x86_64" deb_arch="amd64" ;;
aarch64-unknown-linux-gnu) plat="linux-aarch64" deb_arch="arm64" ;;
x86_64-apple-darwin) plat="macos-x86_64" ;;
aarch64-apple-darwin) plat="macos-aarch64" ;;
x86_64-pc-windows-*) plat="windows-x86_64" ;;
aarch64-pc-windows-*) plat="windows-aarch64" ;;
*)
    echo "package: unsupported target $target" >&2
    exit 1
    ;;
esac

cd "$bundled"
case "$plat" in
linux-*)
    # Builds linked inside Nix carry a RUNPATH into /nix/store (and the build
    # directory); it is useless on users' machines, so drop it.
    if command -v patchelf >/dev/null; then
        for lib in ./*.clap ./*.vst3/Contents/*-linux/*.so; do
            if [ -f "$lib" ]; then patchelf --remove-rpath "$lib"; fi
        done
    else
        echo "package: patchelf not found — Linux bundles keep their RUNPATH" >&2
    fi
    ;;
esac

case "$plat" in
windows-*)
    archive="$dist/rt-ir-plugins-${version}-${plat}.zip"
    rm -f "$archive"
    # `zip` in the Nix release shell; 7-Zip on the Windows CI runners.
    if command -v zip >/dev/null; then
        zip -qr "$archive" ./*.clap ./*.vst3
    else
        7z a -tzip "$archive" ./*.clap ./*.vst3 >/dev/null
    fi
    ;;
*)
    archive="$dist/rt-ir-plugins-${version}-${plat}.tar.gz"
    rm -f "$archive"
    tar czf "$archive" ./*.clap ./*.vst3
    ;;
esac
echo "wrote $archive"

# Native OS installer where we can build one.
if [ -n "${deb_arch:-}" ] && command -v dpkg-deb >/dev/null; then
    "$root/packaging/build-deb.sh" "$version" "$deb_arch"
fi

"$root/packaging/checksums.sh" "$dist"
