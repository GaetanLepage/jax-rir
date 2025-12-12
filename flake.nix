{
  inputs.nixpkgs.url = "github:nixos/nixpkgs/nixos-unstable";

  outputs = {
    self,
    nixpkgs,
  }: let
    system = "x86_64-linux";
    pkgs = import nixpkgs {inherit system;};

    python' = with pkgs.python3Packages;
      pkgs.python3.withPackages (p: [
        pip
        twine

        # matplotlib
        #
        # jax
        # jaxlib
      ]);
  in {
    packages.${system} = {
      default = import ./default.nix { inherit pkgs; };
    };

    apps.${system} = {
      default = {
        type = "app";
        program = toString (
          pkgs.writeScript
          "install"
          "${python'}/bin/python -m pip install -e ."
        );
      };

      build = {
        type = "app";
        program = toString (
          pkgs.writeScript
          "build"
          "rm -rf dist/* && ${python'}/bin/python -m build"
        );
      };

      upload = {
        type = "app";
        program = toString (
          pkgs.writeScript
          "upload"
          "${python'}/bin/python -m twine upload dist/*"
        );
      };
    };

    devShells.${system}.default = pkgs.mkShell {
      buildInputs = [python'];
    };

    formatter.${system} = nixpkgs.legacyPackages.${system}.alejandra;
  };
}
