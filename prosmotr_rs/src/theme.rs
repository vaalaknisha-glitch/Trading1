// Vivaly T-Bot dark theme (same colours as the trading panel, brand/stil_vivaly_tbot.md)
use egui::{Color32, FontData, FontDefinitions, FontFamily, FontId, Stroke, TextStyle};

pub const BG: Color32 = Color32::from_rgb(0x14, 0x14, 0x13);
pub const CARD: Color32 = Color32::from_rgb(0x1e, 0x1e, 0x1c);
pub const CARD2: Color32 = Color32::from_rgb(0x26, 0x26, 0x23);
pub const HOVER: Color32 = Color32::from_rgb(0x2c, 0x2c, 0x29);
pub const TEXT: Color32 = Color32::from_rgb(0xec, 0xeb, 0xe6);
pub const MUTED: Color32 = Color32::from_rgb(0xa3, 0xa2, 0x9b);
pub const FAINT: Color32 = Color32::from_rgb(0x6f, 0x6e, 0x68);
pub const LINE: Color32 = Color32::from_rgb(0x33, 0x32, 0x2f);
pub const ACCENT: Color32 = Color32::from_rgb(0x7c, 0x9c, 0xff);
pub const ACCENT_BG: Color32 = Color32::from_rgb(0x2a, 0x33, 0x52);
pub const GREEN: Color32 = Color32::from_rgb(0x4c, 0xc3, 0x8a);
pub const RED: Color32 = Color32::from_rgb(0xf0, 0x7a, 0x6e);
pub const WARN: Color32 = Color32::from_rgb(0xfb, 0xbf, 0x24);

pub const CHART_BG: Color32 = Color32::from_rgb(0x16, 0x16, 0x15);
pub const GRID: Color32 = Color32::from_rgb(0x22, 0x22, 0x20);
pub const UP: Color32 = Color32::from_rgb(0x2e, 0xbd, 0x85);
pub const DOWN: Color32 = Color32::from_rgb(0xf6, 0x46, 0x5d);
pub const UP_VOL: Color32 = Color32::from_rgba_premultiplied(0x12, 0x4a, 0x34, 0x90);
pub const DOWN_VOL: Color32 = Color32::from_rgba_premultiplied(0x60, 0x1b, 0x24, 0x90);
pub const IND_BLUE: Color32 = Color32::from_rgb(0x3d, 0x9b, 0xff);
pub const ST_UP: Color32 = Color32::from_rgb(0x1f, 0x8f, 0x3a);
pub const ST_DN: Color32 = Color32::from_rgb(0x9e, 0x1c, 0x1c);

// trade overlay
pub const C_ENTRY: Color32 = Color32::from_rgb(0x7c, 0x9c, 0xff);
pub const C_STOP: Color32 = Color32::from_rgb(0xf0, 0x5a, 0x50);
pub const C_TAKE: Color32 = Color32::from_rgb(0x3f, 0xc9, 0x86);
pub const C_FIG: Color32 = Color32::from_rgb(0xb0, 0x8c, 0xff);
pub const C_TOUCH: Color32 = Color32::from_rgb(0xff, 0xb3, 0x00);
pub const C_ZONE: Color32 = Color32::from_rgb(0xd9, 0xa4, 0x00);
pub const C_LEVEL: Color32 = Color32::from_rgb(0x6b, 0x72, 0x80);
pub const C_TRAIL: Color32 = Color32::from_rgb(0xf2, 0xc9, 0x4c);
pub const C_BROKEN: Color32 = Color32::from_rgb(0xe0, 0x8a, 0x00);

pub fn hex(c: &str) -> Color32 {
    let s = c.trim_start_matches('#');
    if s.len() >= 6 {
        if let (Ok(r), Ok(g), Ok(b)) = (
            u8::from_str_radix(&s[0..2], 16),
            u8::from_str_radix(&s[2..4], 16),
            u8::from_str_radix(&s[4..6], 16),
        ) {
            return Color32::from_rgb(r, g, b);
        }
    }
    Color32::from_rgb(0xff, 0xd5, 0x4a)
}

pub fn setup(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::default();
    fonts.font_data.insert("inter".into(), FontData::from_static(include_bytes!("../assets/Inter-Regular.otf")).into());
    fonts.font_data.insert("inter_sb".into(), FontData::from_static(include_bytes!("../assets/Inter-SemiBold.otf")).into());
    fonts.font_data.insert("dejavu".into(), FontData::from_static(include_bytes!("../assets/DejaVuSans.ttf")).into());
    let prop = fonts.families.entry(FontFamily::Proportional).or_default();
    prop.insert(0, "inter".into());
    prop.insert(1, "dejavu".into());
    fonts.families.insert(FontFamily::Name("bold".into()), vec!["inter_sb".into(), "dejavu".into(), "inter".into()]);
    let mono = fonts.families.entry(FontFamily::Monospace).or_default();
    mono.push("dejavu".into());
    ctx.set_fonts(fonts);

    let mut st = (*ctx.style()).clone();
    st.text_styles = [
        (TextStyle::Small, FontId::proportional(11.0)),
        (TextStyle::Body, FontId::proportional(13.0)),
        (TextStyle::Button, FontId::proportional(13.0)),
        (TextStyle::Heading, FontId::new(16.0, FontFamily::Name("bold".into()))),
        (TextStyle::Monospace, FontId::monospace(12.0)),
    ]
    .into();
    st.spacing.item_spacing = egui::vec2(8.0, 6.0);
    st.spacing.button_padding = egui::vec2(10.0, 4.0);
    st.spacing.interact_size.y = 26.0;
    st.spacing.scroll.bar_width = 8.0;
    st.spacing.combo_height = 420.0;
    let v = &mut st.visuals;
    *v = egui::Visuals::dark();
    v.panel_fill = BG;
    v.window_fill = CARD;
    v.extreme_bg_color = Color32::from_rgb(0x10, 0x10, 0x0f);
    v.faint_bg_color = Color32::from_rgb(0x1a, 0x1a, 0x18);
    v.code_bg_color = CARD2;
    v.window_stroke = Stroke::new(1.0, LINE);
    v.window_corner_radius = 10.into();
    v.menu_corner_radius = 8.into();
    v.selection.bg_fill = ACCENT_BG;
    v.selection.stroke = Stroke::new(1.0, ACCENT);
    v.hyperlink_color = ACCENT;
    v.override_text_color = None;
    let w = &mut v.widgets;
    w.noninteractive.bg_fill = CARD;
    w.noninteractive.weak_bg_fill = CARD;
    w.noninteractive.bg_stroke = Stroke::new(1.0, LINE);
    w.noninteractive.fg_stroke = Stroke::new(1.0, TEXT);
    w.inactive.bg_fill = CARD2;
    w.inactive.weak_bg_fill = CARD2;
    w.inactive.bg_stroke = Stroke::new(1.0, LINE);
    w.inactive.fg_stroke = Stroke::new(1.0, TEXT);
    w.inactive.corner_radius = 6.into();
    w.hovered.bg_fill = HOVER;
    w.hovered.weak_bg_fill = HOVER;
    w.hovered.bg_stroke = Stroke::new(1.0, Color32::from_rgb(0x48, 0x47, 0x42));
    w.hovered.fg_stroke = Stroke::new(1.0, TEXT);
    w.hovered.corner_radius = 6.into();
    w.active.bg_fill = ACCENT_BG;
    w.active.weak_bg_fill = ACCENT_BG;
    w.active.bg_stroke = Stroke::new(1.0, ACCENT);
    w.active.fg_stroke = Stroke::new(1.0, TEXT);
    w.active.corner_radius = 6.into();
    w.open.bg_fill = CARD2;
    w.open.weak_bg_fill = CARD2;
    w.open.bg_stroke = Stroke::new(1.0, ACCENT);
    w.open.corner_radius = 6.into();
    v.striped = true;
    ctx.set_style(st);
}
