fn main() {
    println!("cargo:rerun-if-changed=assets/cadglance.ico");
    // The icon that Windows Explorer shows for the .exe files.
    #[cfg(all(windows, feature = "desktop"))]
    winresource::WindowsResource::new().set_icon("assets/cadglance.ico").compile().expect("cannot add the icon to the .exe");
}
