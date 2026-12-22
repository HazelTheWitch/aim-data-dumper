{
  inputs = {
    nixpkgs.url = "nixpkgs";

    fenix = {
      url = "github:nix-community/fenix/monthly";
      inputs.nixpkgs.follows = "nixpkgs";
    };

    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = {
    self,
    nixpkgs,
    fenix,
    flake-utils,
  }: flake-utils.lib.eachDefaultSystem (system:
  let
    pkgs = nixpkgs.legacyPackages.${system};
    toolchain = fenix.packages.${system}.latest.toolchain;
    buildPackages = with pkgs; [
      udev alsa-lib-with-plugins vulkan-loader
      libx11 libxcursor libxi libxrandr # To use the x11 feature
      libxkbcommon wayland # To use the wayland feature
    ];
  in {
    devShells.default = pkgs.mkShell {
      packages = with pkgs; [
        toolchain bacon prek just binaryen
      ];
      nativeBuildInputs = with pkgs; [
        pkg-config
      ];
      buildInputs = buildPackages;
      LD_LIBRARY_PATH = nixpkgs.lib.makeLibraryPath buildPackages;
    };
  });
}
