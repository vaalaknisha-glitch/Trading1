#![windows_subsystem = "windows"]
mod app;
mod chart;
mod data;
mod draw;
mod prognoz;
mod razbor;
mod theme;

fn main() -> eframe::Result<()> {
    let icon = image::load_from_memory(include_bytes!("../assets/prosmotr-256.png"))
        .ok()
        .map(|i| {
            let i = i.to_rgba8();
            let (w, h) = i.dimensions();
            egui::IconData { rgba: i.into_raw(), width: w, height: h }
        });
    let mut vp = egui::ViewportBuilder::default()
        .with_title("Vivaly T-Bot · Просмотр сделок")
        .with_inner_size([1600.0, 900.0])
        .with_min_inner_size([1000.0, 600.0])
        .with_maximized(true);
    if let Some(i) = icon {
        vp = vp.with_icon(std::sync::Arc::new(i));
    }
    let opts = eframe::NativeOptions { viewport: vp, vsync: true, ..Default::default() };
    eframe::run_native("vivaly_prosmotr", opts, Box::new(|cc| Ok(Box::new(app::App::new(cc)))))
}
