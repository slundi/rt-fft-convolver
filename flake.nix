# When adding new tools to this template, always check the official registry to
# find the correct attribute name:
# * Search Tool: NixOS Package Search
# * Usage: If you find ripgrep, simply add pkgs.ripgrep to the buildInputs in your flake.nix.
{
  description = "Rust Template with automatic pre-commit hooks";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
    rust-overlay.url = "github:oxalica/rust-overlay";
  };

  outputs = {
    self,
    nixpkgs,
    flake-utils,
    rust-overlay,
  }:
    flake-utils.lib.eachDefaultSystem (system: let
      overlays = [(import rust-overlay)];
      pkgs = import nixpkgs {inherit system overlays;};
      extensions = with pkgs.vscode-extensions; [
        rust-lang.rust-analyzer
        tamasfe.even-better-toml
        jnoortheen.nix-ide
        mkhl.direnv
        vadimcn.vscode-lldb
        redhat.vscode-yaml
      ];

      # Define the rust toolchain from your toml (it also lists the cross targets)
      rustToolchain = pkgs.rust-bin.fromRustupToolchainFile ./rust-toolchain.toml;

      # Cross toolchains for `just release` / `just bundle-target`.  Only a
      # linker is needed: egui-baseview dlopen()s X11/GL at runtime, so the
      # bundles link nothing beyond libc/libm/libgcc (Linux) or the CRT (Windows).
      winCross = pkgs.pkgsCross.mingwW64;
      armCross = pkgs.pkgsCross.aarch64-multiplatform;

      # The X11/GL/Wayland libs the `gui` feature loads at runtime; pkg-config
      # lets x11-dl's build script locate them.
      guiLibs = with pkgs; [
        libGL
        libx11
        libxcb
        libxcursor
        libxrandr
        libxi
        libxkbcommon
        wayland
      ];

      defaultShell = pkgs.mkShell {
        buildInputs = with pkgs; [
          rustToolchain
          cargo-dist
          cargo-nextest
          cargo-machete
          cargo-audit
          cargo-deny
          cargo-llvm-cov # Coverage instrumentation via LLVM
          cargo-watch # just watch
          grcov # Coverage report formatter (lcov, html, cobertura)
          jaq # JSON processor (coverage-check, release)
          xh # HTTP client (release → Codeberg API)
          git-cliff # Changelog + release notes
          dprint # just fmt (Markdown/TOML/JSON)
          nixfmt # just fmt (*.nix)
          yamlfmt # just fmt (*.yaml)
          prek # pre-commit
          gitleaks # The compiled secret scanner or trufflehog or ripgrep
          just # Command runner
        ];

        # This runs when the shell starts
        shellHook = ''
          echo "🦀 Rust Dev Shell Loaded"

          # Enrich the system-installed VSCodium with our extensions,
          # only adding those not already present in the user's profile.
          if command -v codium >/dev/null 2>&1; then
            ext_dir="$HOME/.vscode-oss/extensions"
            mkdir -p "$ext_dir"
            installed=$(codium --list-extensions 2>/dev/null | tr '[:upper:]' '[:lower:]')
            added=0
            for ext_pkg in ${pkgs.lib.concatMapStringsSep " " (e: "${e}") extensions}; do
              for src in "$ext_pkg"/share/vscode/extensions/*/; do
                [ -d "$src" ] || continue
                name=$(basename "$src")
                lower=$(printf '%s' "$name" | tr '[:upper:]' '[:lower:]')
                if ! printf '%s\n' "$installed" | grep -qxF "$lower"; then
                  cp -rL --no-preserve=mode,ownership "$src" "$ext_dir/$name"
                  echo "  + added VSCodium extension: $name"
                  added=$((added + 1))
                fi
              done
            done
            if [ "$added" -eq 0 ]; then
              echo "Tip: Run 'codium .' — all flake-provided extensions already installed."
            else
              echo "Tip: Restart VSCodium to pick up $added new extension(s)."
            fi
          else
            echo "Note: 'codium' not found on PATH — skipping extension seeding."
          fi

          # Automatically install hooks if .git exists
          if [ -d .git ] && command -v prek >/dev/null; then
            prek install
          fi
        '';
      };

      # `nix develop .#gui` — default shell + the libs the egui editors need
      # (just check-gui, lint-gui, bundle-all).
      guiShell = pkgs.mkShell {
        inputsFrom = [defaultShell];
        nativeBuildInputs = [pkgs.pkg-config];
        buildInputs = guiLibs;
        LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath guiLibs;
      };
    in {
      devShells.default = defaultShell;
      devShells.gui = guiShell;

      # `nix develop .#release` — gui shell + cross linkers + packaging tools,
      # so `just release` builds every target in `release_targets` locally.
      # macOS cannot be cross-built from Linux (Apple SDK); CI builds it.
      devShells.release = pkgs.mkShell {
        inputsFrom = [guiShell];
        buildInputs = [
          pkgs.dpkg # dpkg-deb for the .deb
          pkgs.patchelf # strip the Nix store RUNPATH from Linux bundles
          pkgs.zip # Windows archive
          pkgs.gh # GitHub release upload
          winCross.stdenv.cc
          armCross.stdenv.cc
        ];

        # Windows (MinGW-w64).  crt-static links libgcc + winpthread into the
        # DLL so hosts don't need the MinGW runtime DLLs next to the plugin.
        CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER = "${winCross.stdenv.cc}/bin/x86_64-w64-mingw32-cc";
        CARGO_TARGET_X86_64_PC_WINDOWS_GNU_RUSTFLAGS = "-C target-feature=+crt-static -L native=${winCross.windows.pthreads}/lib";
        CC_x86_64_pc_windows_gnu = "${winCross.stdenv.cc}/bin/x86_64-w64-mingw32-cc";

        # Linux aarch64.
        CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER = "${armCross.stdenv.cc}/bin/aarch64-unknown-linux-gnu-cc";
        CC_aarch64_unknown_linux_gnu = "${armCross.stdenv.cc}/bin/aarch64-unknown-linux-gnu-cc";
        PKG_CONFIG_ALLOW_CROSS = "1";
      };
    });
}
