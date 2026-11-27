#!/usr/bin/env bash
# Build a Debian package that installs the CLAP + VST3 bundles into the standard
# system plugin paths.  Requires the bundles to already exist under
# `target/bundled` (run `just bundle-all` first) and `dpkg-deb` on PATH.
# ARCH is the Debian architecture of those bundles (default: the host's), so a
# cross-built aarch64 set is packaged as `arm64`.
#
# LV2 note: NIH-plug exports CLAP + VST3 only.  An LV2 build would need a
# CLAP→LV2 bridge; when one exists its `.lv2` bundle goes in /usr/lib/lv2.
set -euo pipefail

version="${1:?usage: build-deb.sh VERSION [ARCH]}"
arch="${2:-$(dpkg --print-architecture 2>/dev/null || echo amd64)}"
root="$(cd "$(dirname "$0")/.." && pwd)"
bundled="$root/target/bundled"
dist="$root/dist"

command -v dpkg-deb >/dev/null || {
    echo "build-deb: dpkg-deb not found (install dpkg)" >&2
    exit 1
}
[ -d "$bundled" ] || {
    echo "build-deb: no bundles in $bundled — run 'just bundle-all' first" >&2
    exit 1
}

pkgroot="$(mktemp -d)"
trap 'rm -rf "$pkgroot"' EXIT

install -d "$pkgroot/usr/lib/clap" "$pkgroot/usr/lib/vst3" "$pkgroot/DEBIAN"
for clap in "$bundled"/*.clap; do cp -a "$clap" "$pkgroot/usr/lib/clap/"; done
for vst3 in "$bundled"/*.vst3; do cp -a "$vst3" "$pkgroot/usr/lib/vst3/"; done

cat >"$pkgroot/DEBIAN/control" <<EOF
Package: rt-ir-plugins
Version: ${version}
Section: sound
Priority: optional
Architecture: ${arch}
Maintainer: Sébastien Lundi <slundi@stamus-networks.com>
Depends: libc6, libgl1, libx11-6
Description: rt-* audio plugin suite (CLAP + VST3)
 Cabinet simulator, convolution and FDN reverbs, drive, neural amp, limiter,
 loudness meter, multiband compressor, pitch, spectral, voice, adaptive-filter
 and physical-modelling plugins, built on the rt-fft-convolver engine.
EOF

mkdir -p "$dist"
out="$dist/rt-ir-plugins_${version}_${arch}.deb"
dpkg-deb --build --root-owner-group "$pkgroot" "$out"
echo "wrote $out"
