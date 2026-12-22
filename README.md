# CadGlance

CadGlance opens `.dwg` files and shows their layouts. You can pan, zoom, show and hide layers, measure distances and areas, search text and export the view to PNG.

It has two viewers with the same features: a desktop app and a web page served on your computer.

## Download

The [releases](https://github.com/mirko-laruina/cadglance/releases) have an archive for Linux and one for Windows (64-bit x86). Extract it and start `cadglance`.

The Windows programs are not signed: SmartScreen can show a warning at the first start.

## Build

Requires [Rust](https://rustup.rs) 1.88 or later.

```sh
cargo build --release                       # web viewer and cadglance-stat
cargo build --release --features desktop    # desktop viewer
```

On Linux, install the menu entry and the icon (Wayland shows the icon only after this step):

```sh
install -Dm755 target/release/cadglance ~/.local/bin/cadglance
install -Dm644 assets/cadglance.desktop ~/.local/share/applications/cadglance.desktop
install -Dm644 assets/cadglance.svg ~/.local/share/icons/hicolor/scalable/apps/cadglance.svg
```

## Usage

```sh
# Desktop viewer
./target/release/cadglance drawing.dwg
./target/release/cadglance drawing.dwg --software    # without a graphics card

# Web viewer, then open http://127.0.0.1:8080/
./target/release/cadglance-web drawing.dwg 8080

# File statistics and decoder checks
./target/release/cadglance-stat drawing.dwg
```
