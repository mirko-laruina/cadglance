# <img src="assets/cadglance.svg" width="40" alt=""> CadGlance

CadGlance opens `.dwg` files and shows their layouts. You can pan, zoom, show and hide layers, measure distances and areas, search text and export the view to PNG, or the whole tab to PDF and SVG to scale.

It has two viewers with the same features: a desktop app and a web page served on your computer.

![Desktop app: a floor plan in the model](assets/screenshots/desktop-model.png)

![Web viewer: a distance and an area measured on the plan, beside the list of layers](assets/screenshots/web-measure.png)

![Web viewer, light theme: a sheet with two views of the model at different scales](assets/screenshots/web-sheet.png)

## Download

The [releases](https://github.com/mirko-laruina/cadglance/releases) have an archive for Linux and one for Windows (64-bit x86). Extract it and start `cadglance`.

On Linux you can also download the `.AppImage`, a single file with the desktop app: make it executable (`chmod +x`) and start it.

The Linux programs need glibc 2.35 or later (Ubuntu 22.04, Debian 12, Fedora 36).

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
