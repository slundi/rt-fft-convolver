# rt-fft-convolver / rt-ir plugins — task runner.
#
# Recipes mirror what CI runs so the same checks work locally
# (roadmap Phase 5: "CI jobs must also be runnable with `just`").

# --- Variables ---

# Plugin packages that produce CLAP/VST3 bundles.
plugins := "rt-ir-cab rt-ir-reverb rt-adaptive rt-drive rt-fdn-reverb rt-limiter rt-loudness-meter rt-neural-amp rt-multiband rt-physical rt-pitch rt-spectral rt-vox"
# Feature set for a shipping build (includes the egui editor → needs X11/OpenGL).
gui_features := "gui"
# Targets `just release` builds locally (cross linkers: `nix develop .#release`).
# macOS can't be cross-built from Linux; the GitHub release workflow adds it.
release_targets := "x86_64-unknown-linux-gnu aarch64-unknown-linux-gnu x86_64-pc-windows-gnu"
# Remotes the release tag is pushed to: Codeberg (origin) and the GitHub mirror.
codeberg_remote := "origin"
github_remote := "Github"

# --- Development ---

# Build the default members in debug mode (framework-agnostic, no plugin UI).
build:
    cargo build

# Watch for changes and re-run the tests (requires cargo-watch).
watch:
    cargo watch -x test

# --- Quality Control ---

# Run all tests (unit + integration).
test:
    cargo test

# Full health check (vulnerabilities, unused deps, licenses).
health-check:
    cargo audit
    cargo machete
    cargo deny check

# Clippy on the framework-agnostic build — no system libraries needed.
lint:
    cargo clippy --all-targets -- -D warnings

# Clippy the egui editors (needs the X11/OpenGL dev libraries).
lint-gui:
    #!/usr/bin/env bash
    set -euo pipefail
    for p in {{plugins}}; do
        cargo clippy -p "$p" --features {{gui_features}} -- -D warnings
    done

# Clippy a plugin's egui editor in the flake's `gui` devshell, which supplies the
# GL/X11/xcb/wayland libs the `gui` feature needs. Usage: just check-gui rt-vox
check-gui plugin:
    nix develop .#gui --command cargo clippy -p {{plugin}} --features {{gui_features}} -- -D warnings

# Format all code.
fmt:
    cargo fmt --all
    dprint fmt
    find . -name '*.nix' -not -path './target/*' | xargs --no-run-if-empty nixfmt
    yamlfmt -exclude "target/**" .

# Fail if anything is unformatted (CI gate).
fmt-check:
    cargo fmt --all --check

# Run all pre-commit hooks manually on all files.
check:
    prek run --all-files

# Scan for secrets.
scan-secrets:
    gitleaks detect --verbose --redact

# Generate lcov.info for editor coverage display.
coverage:
    cargo llvm-cov --lcov --output-path lcov.info

# Enforce the 80% line-coverage threshold. BASE is accepted for CI compatibility.
coverage-check BASE="master":
    cargo llvm-cov --lcov --output-path lcov.info
    cargo llvm-cov report --fail-under-lines 80

# --- Bundling (CLAP + VST3 via NIH-plug's xtask) ---

# Bundle one plugin with the editor. Usage: just bundle rt-ir-cab
bundle plugin:
    cargo xtask bundle {{plugin}} --release --features {{gui_features}}

# Bundle every plugin with the editor (release; needs X11/OpenGL).
bundle-all:
    #!/usr/bin/env bash
    set -euo pipefail
    for p in {{plugins}}; do
        cargo xtask bundle "$p" --release --features {{gui_features}}
    done

# Bundle every plugin headless (no editor) — no system libraries needed.
bundle-headless:
    #!/usr/bin/env bash
    set -euo pipefail
    for p in {{plugins}}; do
        cargo xtask bundle "$p" --release --features nih
    done

# Bundle every plugin (with editor) for one target triple.  target/bundled is
# shared by all targets, so it is cleared first.  Cross targets need the linkers
# from `nix develop .#release`.
# Usage: just bundle-target x86_64-pc-windows-gnu
bundle-target target:
    #!/usr/bin/env bash
    set -euo pipefail
    host=$(rustc -vV | sed -n 's/^host: //p')
    linker_var="CARGO_TARGET_$(echo "{{target}}" | tr 'a-z-' 'A-Z_')_LINKER"
    if [ "{{target}}" != "$host" ] && [ -z "${!linker_var:-}" ]; then
        echo "bundle-target: \$$linker_var is unset — run inside 'nix develop .#release'" >&2
        exit 1
    fi
    rm -rf target/bundled
    for p in {{plugins}}; do
        cargo xtask bundle "$p" --release --features {{gui_features}} --target {{target}}
    done

# --- Packaging ---

# SHA-256 checksums of every bundle → target/bundled/SHA256SUMS.
checksums:
    packaging/checksums.sh

# Build a Debian package from the bundles in target/bundled.
# Usage: just deb 0.1.0 [arm64]
deb version="0.1.0" arch="":
    packaging/build-deb.sh "{{version}}" {{arch}}

# Stage a release archive (+ deb for Linux targets) of target/bundled into dist/.
# TARGET is the triple the bundles were built for (default: the host).
# Usage: just package 0.1.0 [aarch64-unknown-linux-gnu]
package version="0.1.0" target="":
    packaging/package.sh "{{version}}" {{target}}

# Bundle + package every target into a fresh dist/ (no publishing).
# Run inside `nix develop .#release`.  Usage: just dist 0.1.0
dist version targets=release_targets:
    #!/usr/bin/env bash
    set -euo pipefail
    rm -rf dist
    for t in {{targets}}; do
        echo "==> Building $t..."
        just bundle-target "$t"
        packaging/package.sh "{{version}}" "$t"
    done

# --- CI ---

# The default CI gate (framework-agnostic; no system libraries).
ci: fmt-check lint test
    @echo "Core checks passed!"

# The GUI CI gate (run where X11/OpenGL is available).
ci-gui: lint-gui
    #!/usr/bin/env bash
    set -euo pipefail
    for p in {{plugins}}; do
        cargo build -p "$p" --features {{gui_features}}
    done

# The full pipeline (use inside `nix develop`).
ci-all: fmt lint test health-check scan-secrets

# Run the full pipeline through the Nix devshell — no docker/podman needed.
ci-local:
    nix develop --command just fmt-check
    nix develop --command just lint
    nix develop --command just test
    nix develop --command just health-check
    nix develop --command just scan-secrets
    @echo "All CI checks passed!"

# --- Changelog & release ---

# Generate or update CHANGELOG.md from conventional commits.
changelog:
    git cliff -o CHANGELOG.md
    @echo "CHANGELOG.md updated — commit it before tagging"

# Preview changelog entries not yet in a release.
changelog-unreleased:
    git cliff --unreleased

# Create (if missing) an annotated release tag and push it to Codeberg and the
# GitHub mirror.  On GitHub the tag starts the release workflow (macOS build).
# Usage: just tag v1.2.3
tag VERSION:
    #!/usr/bin/env bash
    set -euo pipefail
    git rev-parse -q --verify "refs/tags/{{VERSION}}" >/dev/null \
        || git tag -a "{{VERSION}}" -m "Release {{VERSION}}"
    git push {{codeberg_remote}} "{{VERSION}}"
    if git remote get-url {{github_remote}} >/dev/null 2>&1; then
        git push {{github_remote}} "{{VERSION}}"
    fi

# Build every target locally, tag, and publish the release to Codeberg (Forgejo
# API) and GitHub (`gh`, skipped when not installed/authenticated).  The GitHub
# release workflow later attaches the macOS archive to the same release.
# Run inside `nix develop .#release`.  Requires CODEBERG_TOKEN.
# Usage: just release v1.2.3 [targets]
release VERSION targets=release_targets:
    #!/usr/bin/env bash
    set -euo pipefail
    : "${CODEBERG_TOKEN:?Set CODEBERG_TOKEN to a Codeberg API token}"

    # owner/repo from https://, ssh:// or scp-style remote URLs.
    repo_slug() {
        git remote get-url "$1" | sed -E "s#^(https://|ssh://)?([^@/]+@)?$2[:/]##; s#\.git\$##"
    }
    codeberg_repo=$(repo_slug {{codeberg_remote}} codeberg.org)

    just dist "{{trim_start_match(VERSION, 'v')}}" "{{targets}}"
    just tag "{{VERSION}}"

    prerelease=false
    echo "{{VERSION}}" | grep -qE '(alpha|beta|rc)' && prerelease=true || true
    # The tag now exists, so the release's commits are the latest tag's range.
    notes=$(git cliff --latest --strip all 2>/dev/null || true)

    echo "==> Creating Codeberg release..."
    release_id=$(xh --check-status -A bearer -a "$CODEBERG_TOKEN" \
        POST "https://codeberg.org/api/v1/repos/${codeberg_repo}/releases" \
        tag_name="{{VERSION}}" \
        name="{{VERSION}}" \
        body="$notes" \
        draft:=false \
        prerelease:=$prerelease \
        | jaq -er '.id')

    echo "==> Uploading assets (release id: ${release_id})..."
    for f in dist/*; do
        [ -f "$f" ] || continue
        echo "  -> $(basename "$f")"
        xh --check-status --quiet -A bearer -a "$CODEBERG_TOKEN" -f \
            POST "https://codeberg.org/api/v1/repos/${codeberg_repo}/releases/${release_id}/assets" \
            "attachment@${f}"
    done
    echo "Released: https://codeberg.org/${codeberg_repo}/releases/tag/{{VERSION}}"

    if ! git remote get-url {{github_remote}} >/dev/null 2>&1; then
        echo "No '{{github_remote}}' remote — skipping GitHub"
    elif ! command -v gh >/dev/null || ! gh auth status >/dev/null 2>&1; then
        echo "gh missing or not authenticated (gh auth login) — skipping GitHub"
    else
        github_repo=$(repo_slug {{github_remote}} github.com)
        # The tag push already started the macOS workflow; if it won the race
        # and created the release, add our assets to it instead.
        if gh release view "{{VERSION}}" --repo "$github_repo" >/dev/null 2>&1; then
            echo "==> Uploading to the existing GitHub release..."
            gh release edit "{{VERSION}}" --repo "$github_repo" --notes "$notes" \
                --prerelease="$prerelease"
            gh release upload "{{VERSION}}" dist/* --repo "$github_repo" --clobber
        else
            echo "==> Creating GitHub release..."
            gh release create "{{VERSION}}" dist/* --repo "$github_repo" \
                --title "{{VERSION}}" --notes "$notes" --verify-tag \
                --prerelease="$prerelease"
        fi
        echo "Released: https://github.com/${github_repo}/releases/tag/{{VERSION}}"
    fi

# --- Cleanup ---

# Remove build artifacts.
clean:
    cargo clean
    rm -rf dist
