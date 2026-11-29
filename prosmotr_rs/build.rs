fn main() {
    if std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default() == "windows" {
        let mut res = winresource::WindowsResource::new();
        res.set_icon("assets/prosmotr.ico");
        res.set("ProductName", "Vivaly T-Bot Prosmotr");
        res.set("FileDescription", "Vivaly T-Bot trade viewer");
        if let Err(e) = res.compile() {
            println!("cargo:warning=icon not embedded: {e}");
        }
    }
}
