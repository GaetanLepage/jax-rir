{pkgs ? import <nixpkgs> {}}: let
  py = pkgs.python3Packages;
in
  py.buildPythonApplication rec {
    pname = "jax-rir";
    version = "0.0.1";

    src = ./.;

    format = "pyproject";

    nativeBuildInputs = [py.setuptools];

    propagatedBuildInputs = with py; [
    ];
  }
