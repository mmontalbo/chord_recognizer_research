{
  description = "Conformer encoder sandbox for Automatic Chord Estimation (ACE) research";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";

  outputs = { self, nixpkgs }:
    let
      systems = [ "aarch64-darwin" "x86_64-darwin" "aarch64-linux" "x86_64-linux" ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});
    in
    {
      devShells = forAllSystems (pkgs: {
        default = pkgs.mkShell {
          # Nix pins the interpreter + native libs; uv pins the Python packages (uv.lock).
          packages = [
            pkgs.python312     # torch/torchaudio/numba all have solid cp312 wheels
            pkgs.uv
            pkgs.ffmpeg        # audioread backend for librosa
            pkgs.libsndfile    # soundfile backend
            pkgs.fftw
            pkgs.graphviz      # torchview model-graph rendering
          ];

          shellHook = ''
            # Make uv use the Nix-provided interpreter rather than downloading its own.
            export UV_PYTHON="${pkgs.python312}/bin/python3.12"
            export UV_PYTHON_DOWNLOADS=never
            export UV_PYTHON_PREFERENCE=only-system
            # Let wheels that dlopen native libs find the Nix copies if they need to.
            export DYLD_FALLBACK_LIBRARY_PATH="${pkgs.lib.makeLibraryPath [ pkgs.libsndfile pkgs.fftw ]}:''${DYLD_FALLBACK_LIBRARY_PATH:-}"
            export LD_LIBRARY_PATH="${pkgs.lib.makeLibraryPath [ pkgs.libsndfile pkgs.fftw ]}:''${LD_LIBRARY_PATH:-}"
            echo "conformer-sandbox dev shell (python $(python3 --version 2>&1 | cut -d' ' -f2), uv $(uv --version | cut -d' ' -f2))"
            echo "  next:  uv sync           # build .venv from pyproject/uv.lock"
            echo "  then:  uv run pytest      # parity tests vs torchaudio"
            echo "  play:  uv run marimo edit notebooks/01_anatomy.py"
          '';
        };
      });
    };
}
