// Drawing tools on the chart: create, select, move, stretch, delete, copy/paste, undo, save.
use crate::chart::Chart;
use crate::theme::*;
use egui::{pos2, vec2, Align2, Color32, FontId, Pos2, Rect, Shape, Stroke};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::PathBuf;

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Obj {
    pub k: String,
    #[serde(default = "def_col")]
    pub c: String,
    #[serde(default = "def_w")]
    pub w: f32,
    #[serde(default)]
    pub d: u8,
    #[serde(default)]
    pub p: Vec<[f64; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub s: Option<String>,
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}
fn def_col() -> String {
    "#ffd54a".into()
}
fn def_w() -> f32 {
    2.0
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Tool {
    None,
    Line,
    Ray,
    Ext,
    Arrow,
    Hor,
    HRay,
    Vert,
    Chan,
    Rect,
    Fib,
    VProf,
    AVwap,
    Meas,
    Long,
    Short,
    Pen,
    Text,
    Circ,
    Eraser,
    Zoom,
}

impl Tool {
    pub fn kind(self) -> &'static str {
        match self {
            Tool::Line => "line",
            Tool::Ray => "ray",
            Tool::Ext => "ext",
            Tool::Arrow => "arrow",
            Tool::Hor => "hor",
            Tool::HRay => "hray",
            Tool::Vert => "vert",
            Tool::Chan => "chan",
            Tool::Rect => "rect",
            Tool::Fib => "fib",
            Tool::VProf => "vprof",
            Tool::AVwap => "avwap",
            Tool::Meas => "meas",
            Tool::Long => "long",
            Tool::Short => "short",
            Tool::Pen => "pen",
            Tool::Text => "txt",
            Tool::Circ => "circ",
            _ => "",
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Tool::None => "Курсор",
            Tool::Line => "Трендовая линия",
            Tool::Ray => "Луч",
            Tool::Ext => "Продлённая линия",
            Tool::Arrow => "Стрелка",
            Tool::Hor => "Горизонтальная линия",
            Tool::HRay => "Горизонтальный луч",
            Tool::Vert => "Вертикальная линия",
            Tool::Chan => "Параллельный канал",
            Tool::Rect => "Прямоугольник (зона)",
            Tool::Fib => "Коррекция Фибоначчи",
            Tool::VProf => "Профиль объёма в диапазоне",
            Tool::AVwap => "VWAP с привязкой",
            Tool::Meas => "Линейка (цена и время)",
            Tool::Long => "Позиция лонг",
            Tool::Short => "Позиция шорт",
            Tool::Pen => "Карандаш",
            Tool::Text => "Текст",
            Tool::Circ => "Кружок",
            Tool::Eraser => "Ластик",
            Tool::Zoom => "Лупа: выдели область",
        }
    }
    pub fn hint(self) -> &'static str {
        match self {
            Tool::Line | Tool::Arrow | Tool::Rect | Tool::Fib | Tool::Meas => "Щёлкни начало и конец (или зажми и тяни).",
            Tool::Ray => "Две точки, дальше луч идёт сам.",
            Tool::VProf => "Щёлкни начало и конец диапазона по времени: справа появится объём по ценам, POC и зона 70 %.",
            Tool::AVwap => "Щёлкни на свече, от которой считать среднюю цену по объёму.",
            Tool::Ext => "Две точки, линия продлится в обе стороны.",
            Tool::Hor => "Щёлкни на нужной цене.",
            Tool::HRay => "Щёлкни на нужной цене, луч пойдёт вправо.",
            Tool::Vert => "Щёлкни на нужном времени.",
            Tool::Chan => "Две точки первой линии, третий щелчок задаёт ширину канала.",
            Tool::Long | Tool::Short => "Щёлкни на цене входа, потом тяни стоп и тейк.",
            Tool::Pen => "Зажми мышку и веди.",
            Tool::Text => "Щёлкни, где поставить текст.",
            Tool::Circ => "Щёлкни, где поставить кружок.",
            Tool::Eraser => "Щёлкни по рисунку, чтобы стереть.",
            Tool::Zoom => "Зажми и выдели область графика.",
            Tool::None => "",
        }
    }
    fn one_click(self) -> bool {
        matches!(self, Tool::AVwap | Tool::Hor | Tool::HRay | Tool::Vert | Tool::Circ | Tool::Text | Tool::Long | Tool::Short)
    }
}

pub fn kind_name(k: &str) -> &'static str {
    match k {
        "line" => "линия",
        "ray" => "луч",
        "ext" => "прямая",
        "arrow" => "стрелка",
        "hor" => "уровень",
        "hray" => "горизонтальный луч",
        "vert" => "вертикальная линия",
        "chan" => "канал",
        "rect" => "зона",
        "fib" => "Фибоначчи",
        "vprof" => "профиль объёма",
        "avwap" => "VWAP с привязкой",
        "meas" => "линейка",
        "long" => "позиция лонг",
        "short" => "позиция шорт",
        "pen" => "карандаш",
        "circ" => "кружок",
        "txt" => "текст",
        _ => "рисунок",
    }
}

pub const PALETTE: &[&str] = &["#ffd54a", "#ffffff", "#ff5a5a", "#4ade80", "#ff9800", "#4aa3ff", "#c084fc", "#9ca3af"];
pub const FIB: &[(f64, Color32)] = &[
    (0.0, Color32::from_rgb(0x78, 0x7b, 0x86)),
    (0.236, Color32::from_rgb(0xf2, 0x36, 0x45)),
    (0.382, Color32::from_rgb(0xff, 0x98, 0x00)),
    (0.5, Color32::from_rgb(0x4c, 0xaf, 0x50)),
    (0.618, Color32::from_rgb(0x08, 0x99, 0x81)),
    (0.786, Color32::from_rgb(0x00, 0xbc, 0xd4)),
    (1.0, Color32::from_rgb(0x78, 0x7b, 0x86)),
    (1.618, Color32::from_rgb(0x29, 0x62, 0xff)),
    (2.618, Color32::from_rgb(0xf2, 0x36, 0x45)),
];

// ---------- storage ----------
pub struct Store {
    pub map: BTreeMap<String, Vec<Obj>>,
    pub path: PathBuf,
    pub dirty: bool,
    pub saved_at: Option<std::time::Instant>,
    pub last_change: std::time::Instant,
}

#[derive(Serialize, Deserialize)]
struct FileFmt {
    figury_risunki: BTreeMap<String, Vec<Obj>>,
}

impl Store {
    pub fn load(path: PathBuf) -> Self {
        let map = std::fs::read_to_string(&path)
            .ok()
            .and_then(|t| parse_drawings(&t))
            .unwrap_or_default();
        Self { map, path, dirty: false, saved_at: None, last_change: std::time::Instant::now() }
    }
    pub fn touch(&mut self) {
        self.dirty = true;
        self.last_change = std::time::Instant::now();
    }
    pub fn save_if_needed(&mut self, force: bool) {
        if !self.dirty || (!force && self.last_change.elapsed().as_millis() < 400) {
            return;
        }
        let f = FileFmt { figury_risunki: self.map.clone() };
        if let Ok(t) = serde_json::to_string(&f) {
            let tmp = self.path.with_extension("json.tmp");
            if std::fs::write(&tmp, t).is_ok() && std::fs::rename(&tmp, &self.path).is_ok() {
                self.dirty = false;
                self.saved_at = Some(std::time::Instant::now());
            }
        }
    }
    // merge drawings from a file (old HTML viewer export or our own file)
    pub fn import(&mut self, text: &str) -> Option<usize> {
        let m = parse_drawings(text)?;
        let mut n = 0;
        for (s, list) in m {
            let a = self.map.entry(s).or_default();
            for o in list {
                if !a.contains(&o) {
                    a.push(o);
                    n += 1;
                }
            }
        }
        self.touch();
        Some(n)
    }
    pub fn export_text(&self) -> String {
        serde_json::to_string_pretty(&FileFmt { figury_risunki: self.map.clone() }).unwrap_or_default()
    }
}

fn parse_drawings(t: &str) -> Option<BTreeMap<String, Vec<Obj>>> {
    let v: serde_json::Value = serde_json::from_str(t).ok()?;
    let inner = v.get("figury_risunki").cloned().unwrap_or(v);
    let obj = inner.as_object()?;
    let mut out = BTreeMap::new();
    for (k, list) in obj {
        if let Some(a) = list.as_array() {
            let v: Vec<Obj> = a.iter().filter_map(|o| serde_json::from_value(o.clone()).ok()).collect();
            out.insert(k.clone(), v);
        }
    }
    Some(out)
}

// ---------- editor ----------
struct Drag {
    idx: usize,
    handle: Option<usize>,
    start: Pos2,
    orig: Vec<Pos2>,
    snap: Vec<Obj>,
    moved: bool,
}

pub struct TextEdit {
    pub idx: usize,
    pub buf: String,
    pub price: bool,
    pub new: bool,
}

pub struct Editor {
    pub tool: Tool,
    pub tmp: Option<Obj>,
    pub sel: Option<usize>,
    drag: Option<Drag>,
    press: Option<Pos2>,
    pub panning: bool,
    undo: Vec<(String, Vec<Obj>)>,
    redo: Vec<(String, Vec<Obj>)>,
    clip: Option<(String, Obj)>,
    pub magnet: bool,
    pub keep: bool,
    pub hidden: bool,
    pub color: String,
    pub width: f32,
    pub dash: u8,
    pub text_edit: Option<TextEdit>,
    zoom_start: Option<Pos2>,
    pub status: String,
}

impl Default for Editor {
    fn default() -> Self {
        Self {
            tool: Tool::None,
            tmp: None,
            sel: None,
            drag: None,
            press: None,
            panning: false,
            undo: vec![],
            redo: vec![],
            clip: None,
            magnet: true,
            keep: false,
            hidden: false,
            color: "#ffd54a".into(),
            width: 2.0,
            dash: 0,
            text_edit: None,
            zoom_start: None,
            status: String::new(),
        }
    }
}

fn dash_shapes(pts: [Pos2; 2], stroke: Stroke, d: u8, out: &mut Vec<Shape>) {
    match d {
        1 => out.extend(Shape::dashed_line(&pts, stroke, 8.0, 5.0)),
        2 => out.extend(Shape::dotted_line(&pts, stroke.color, 4.0, stroke.width * 0.6)),
        _ => out.push(Shape::line_segment(pts, stroke)),
    }
}

fn seg_dist(p: Pos2, a: Pos2, b: Pos2) -> f32 {
    let ab = b - a;
    let l = ab.length_sq();
    let t = if l > 0.0 { ((p - a).dot(ab) / l).clamp(0.0, 1.0) } else { 0.0 };
    (a + ab * t - p).length()
}

pub struct Geo {
    pub pts: Vec<Pos2>,
    pub segs: Vec<[Pos2; 2]>,
    pub handles: Vec<(Pos2, usize)>,
    pub area: Option<Rect>,
}

fn extend(a: Pos2, b: Pos2, both: bool, plot: Rect) -> [Pos2; 2] {
    let d = b - a;
    if d.x.abs() < 1e-4 {
        return [pos2(a.x, if both { plot.top() } else { a.y }), pos2(a.x, if d.y > 0.0 { plot.bottom() } else { plot.top() })];
    }
    let k = d.y / d.x;
    let xe = if d.x > 0.0 { plot.right() + 50.0 } else { plot.left() - 50.0 };
    let xs = if both { if d.x > 0.0 { plot.left() - 50.0 } else { plot.right() + 50.0 } } else { a.x };
    [pos2(xs, a.y + k * (xs - a.x)), pos2(xe, a.y + k * (xe - a.x))]
}

fn chan_off(o: &Obj) -> f64 {
    if o.p.len() < 3 {
        return 0.0;
    }
    let (a, b, c) = (o.p[0], o.p[1], o.p[2]);
    let dt = b[0] - a[0];
    let lp = if dt != 0.0 { a[1] + (b[1] - a[1]) * (c[0] - a[0]) / dt } else { a[1] };
    c[1] - lp
}

// ---------- volume profile and anchored VWAP ----------
pub struct VProfile {
    pub lo: f64,
    pub hi: f64,
    pub rows: Vec<(f64, f64)>, // (up volume, down volume) per price row, bottom to top
    pub poc: usize,
    pub va: (usize, usize),
    pub total: f64,
}

pub const VP_ROWS: usize = 30;

fn src_bars(ch: &Chart) -> &[crate::data::Bar] {
    if ch.base.is_empty() { &ch.bars } else { &ch.base }
}

pub fn vprofile(ch: &Chart, ta: f64, tb: f64) -> Option<VProfile> {
    let (t0, t1) = (ta.min(tb), ta.max(tb));
    let b = src_bars(ch);
    let i0 = b.partition_point(|x| (x.t as f64) < t0);
    let i1 = b.partition_point(|x| (x.t as f64) <= t1);
    if i1 <= i0 {
        return None;
    }
    let sl = &b[i0..i1];
    let lo = sl.iter().map(|x| x.l).fold(f64::INFINITY, f64::min);
    let hi = sl.iter().map(|x| x.h).fold(f64::NEG_INFINITY, f64::max);
    if !(hi > lo) {
        return None;
    }
    let n = VP_ROWS;
    let step = (hi - lo) / n as f64;
    let mut rows = vec![(0.0f64, 0.0f64); n];
    for x in sl {
        let up = x.c >= x.o;
        let a = ((x.l - lo) / step).floor().clamp(0.0, (n - 1) as f64) as usize;
        let z = ((x.h - lo) / step).floor().clamp(0.0, (n - 1) as f64) as usize;
        let span = (x.h - x.l).max(1e-12);
        for k in a..=z {
            let r0 = lo + k as f64 * step;
            let ov = if a == z { 1.0 } else { ((x.h.min(r0 + step) - x.l.max(r0)) / span).max(0.0) };
            let v = x.v * ov;
            if up { rows[k].0 += v } else { rows[k].1 += v }
        }
    }
    let tot: Vec<f64> = rows.iter().map(|r| r.0 + r.1).collect();
    let total: f64 = tot.iter().sum();
    let poc = (0..n).max_by(|&a, &b| tot[a].partial_cmp(&tot[b]).unwrap()).unwrap_or(0);
    let (mut a, mut z) = (poc, poc);
    let mut acc = tot[poc];
    while acc < total * 0.7 && (a > 0 || z < n - 1) {
        let dn = if a > 0 { tot[a - 1] } else { -1.0 };
        let upv = if z < n - 1 { tot[z + 1] } else { -1.0 };
        if upv >= dn { z += 1; acc += upv } else { a -= 1; acc += dn }
    }
    Some(VProfile { lo, hi, rows, poc, va: (a, z), total })
}

/// anchored VWAP on the bars of the current timeframe: visible points + last value
pub fn avwap_pts(ch: &Chart, t0: f64) -> (Vec<Pos2>, Option<(Pos2, f64)>) {
    let b = &ch.bars;
    let tf = ch.tf as f64;
    let i0 = b.partition_point(|x| (x.t as f64) + tf <= t0);
    let (mut pv, mut vv) = (0.0, 0.0);
    let mut pts = vec![];
    let mut last = None;
    let (xl, xr) = (ch.plot.left() - 40.0, ch.plot.right() + 40.0);
    for (i, x) in b.iter().enumerate().skip(i0) {
        let tp = (x.h + x.l + x.c) / 3.0;
        let v = x.v.max(1e-12);
        pv += tp * v;
        vv += v;
        let w = pv / vv;
        let px = ch.x_of_l(i as f64);
        if px > xr {
            break;
        }
        if px >= xl {
            let p = pos2(px, ch.y_of_p(w));
            pts.push(p);
            last = Some((p, w));
        }
    }
    (pts, last)
}

pub fn geo(o: &Obj, ch: &Chart) -> Option<Geo> {
    if o.p.is_empty() {
        return None;
    }
    let plot = ch.plot;
    let pts: Vec<Pos2> = o.p.iter().map(|q| pos2(ch.x_of_t(q[0]), ch.y_of_p(q[1]))).collect();
    if pts.iter().any(|p| !p.x.is_finite() || !p.y.is_finite()) {
        return None;
    }
    let mut segs = vec![];
    let mut handles: Vec<(Pos2, usize)> = pts.iter().enumerate().map(|(i, p)| (*p, i)).collect();
    let mut area = None;
    let p = &pts;
    match o.k.as_str() {
        "hor" => segs.push([pos2(plot.left(), p[0].y), pos2(plot.right(), p[0].y)]),
        "hray" => segs.push([p[0], pos2(plot.right() + 50.0, p[0].y)]),
        "vert" => segs.push([pos2(p[0].x, plot.top()), pos2(p[0].x, plot.bottom())]),
        "line" | "arrow" if p.len() >= 2 => segs.push([p[0], p[1]]),
        "ray" if p.len() >= 2 => segs.push(extend(p[0], p[1], false, plot)),
        "ext" if p.len() >= 2 => segs.push(extend(p[0], p[1], true, plot)),
        "rect" | "meas" if p.len() >= 2 => {
            let (a, b) = (p[0], p[1]);
            segs.extend([[a, pos2(b.x, a.y)], [pos2(b.x, a.y), b], [b, pos2(a.x, b.y)], [pos2(a.x, b.y), a]]);
            area = Some(Rect::from_two_pos(a, b));
            if o.k == "rect" {
                handles.push((pos2(b.x, a.y), 2));
                handles.push((pos2(a.x, b.y), 3));
            }
        }
        "fib" if p.len() >= 2 => {
            let (x0, x1) = (p[0].x.min(p[1].x), p[0].x.max(p[1].x));
            for (lv, _) in FIB {
                let pr = o.p[1][1] + (o.p[0][1] - o.p[1][1]) * lv;
                let y = ch.y_of_p(pr);
                segs.push([pos2(x0, y), pos2(x1, y)]);
            }
            segs.push([p[0], p[1]]);
        }
        "vprof" if p.len() >= 2 => {
            let (x0, x1) = (p[0].x.min(p[1].x), p[0].x.max(p[1].x));
            let (lo, hi) = match vprofile(ch, o.p[0][0], o.p[1][0]) {
                Some(v) => (v.lo, v.hi),
                None => (o.p[0][1].min(o.p[1][1]), o.p[0][1].max(o.p[1][1])),
            };
            let (yt, yb) = (ch.y_of_p(hi), ch.y_of_p(lo));
            let r = Rect::from_min_max(pos2(x0, yt.min(yb)), pos2(x1.max(x0 + 2.0), yt.max(yb)));
            area = Some(r);
            let ym = r.center().y;
            handles = vec![(pos2(p[0].x, ym), 0), (pos2(p[1].x, ym), 1)];
        }
        "avwap" => {
            let (pts, _) = avwap_pts(ch, o.p[0][0]);
            for w in pts.windows(2) {
                segs.push([w[0], w[1]]);
            }
            let ax = ch.x_of_t(o.p[0][0]);
            let hy = pts.first().filter(|q| (q.x - ax).abs() < ch.bw as f32 + 2.0).map(|q| q.y).unwrap_or(p[0].y);
            handles = vec![(pos2(ax, hy), 0)];
        }
        "chan" if p.len() >= 2 => {
            let off = chan_off(o);
            let a2 = pos2(ch.x_of_t(o.p[0][0]), ch.y_of_p(o.p[0][1] + off));
            let b2 = pos2(ch.x_of_t(o.p[1][0]), ch.y_of_p(o.p[1][1] + off));
            segs.push([p[0], p[1]]);
            segs.push([a2, b2]);
            handles = vec![(p[0], 0), (p[1], 1), (pos2((a2.x + b2.x) / 2.0, (a2.y + b2.y) / 2.0), 2)];
        }
        "long" | "short" if p.len() >= 3 => {
            let (x0, x1) = (p[0].x, p[1].x);
            let ye = p[0].y;
            segs.extend([[pos2(x0, ye), pos2(x1, ye)], [pos2(x0, p[1].y), pos2(x1, p[1].y)], [pos2(x0, p[2].y), pos2(x1, p[2].y)]]);
            let top = p[1].y.min(p[2].y).min(ye);
            let bot = p[1].y.max(p[2].y).max(ye);
            area = Some(Rect::from_min_max(pos2(x0.min(x1), top), pos2(x0.max(x1), bot)));
            handles = vec![(p[0], 0), (pos2(x1, p[1].y), 1), (pos2(x1, p[2].y), 2)];
        }
        "pen" => {
            for w in p.windows(2) {
                segs.push([w[0], w[1]]);
            }
            handles.clear();
        }
        "circ" => {
            area = Some(Rect::from_center_size(p[0], vec2(30.0, 30.0)));
        }
        "txt" => {
            let n = o.s.as_deref().unwrap_or("").chars().count().max(1) as f32;
            area = Some(Rect::from_min_size(p[0] - vec2(3.0, 18.0), vec2(n * 9.5 + 6.0, 23.0)));
        }
        _ => {}
    }
    Some(Geo { pts, segs, handles, area })
}

pub fn paint_obj(painter: &egui::Painter, o: &Obj, ch: &Chart, selected: bool) {
    let Some(g) = geo(o, ch) else { return };
    let col = hex(&o.c);
    let st = Stroke::new(o.w.max(0.5), col);
    let mut sh: Vec<Shape> = vec![];
    match o.k.as_str() {
        "rect" | "meas" if g.pts.len() >= 2 => {
            let r = g.area.unwrap();
            let up = o.p[1][1] >= o.p[0][1];
            let fill = if o.k == "meas" { if up { UP } else { DOWN } } else { col };
            painter.rect_filled(r, 0.0, fill.gamma_multiply(0.14));
            if o.k == "rect" {
                for s in &g.segs {
                    dash_shapes(*s, st, o.d, &mut sh);
                }
            } else {
                let (a, b) = (g.pts[0], g.pts[1]);
                let c = if up { UP } else { DOWN };
                sh.push(Shape::line_segment([pos2((a.x + b.x) / 2.0, a.y), pos2((a.x + b.x) / 2.0, b.y)], Stroke::new(1.5, c)));
                sh.push(Shape::line_segment([pos2(a.x, (a.y + b.y) / 2.0), pos2(b.x, (a.y + b.y) / 2.0)], Stroke::new(1.0, c.gamma_multiply(0.6))));
                let pc = (o.p[1][1] / o.p[0][1] - 1.0) * 100.0;
                let secs = (o.p[1][0] - o.p[0][0]).abs();
                let hh = secs / 3600.0;
                let bars = (ch.lg_of(o.p[1][0]) - ch.lg_of(o.p[0][0])).abs().round();
                let lbl = format!(
                    "{}{:.2} %  ·  {}  ·  {} свечей  ·  {}",
                    if pc > 0.0 { "+" } else { "" },
                    pc,
                    if hh < 48.0 { format!("{:.1} ч", hh) } else { format!("{:.1} дн", hh / 24.0) },
                    bars,
                    ch.fmt_p(o.p[1][1] - o.p[0][1])
                );
                let gal = painter.layout_no_wrap(lbl, FontId::new(12.0, egui::FontFamily::Name("bold".into())), Color32::WHITE);
                let cx = (a.x + b.x) / 2.0;
                let y = if up { a.y.min(b.y) - 10.0 - gal.size().y } else { a.y.max(b.y) + 10.0 };
                let br = Rect::from_min_size(pos2(cx - gal.size().x / 2.0 - 8.0, y - 4.0), gal.size() + vec2(16.0, 8.0));
                painter.rect_filled(br, 4.0, c.gamma_multiply(0.9));
                painter.galley(br.min + vec2(8.0, 4.0), gal, Color32::WHITE);
            }
        }
        "fib" if g.pts.len() >= 2 => {
            let (x0, x1) = (g.pts[0].x.min(g.pts[1].x), g.pts[0].x.max(g.pts[1].x));
            let mut prev: Option<(f32, Color32)> = None;
            for (lv, c) in FIB {
                let pr = o.p[1][1] + (o.p[0][1] - o.p[1][1]) * lv;
                let y = ch.y_of_p(pr);
                if let Some((py, _)) = prev {
                    painter.rect_filled(Rect::from_min_max(pos2(x0, py.min(y)), pos2(x1, py.max(y))), 0.0, c.gamma_multiply(0.10));
                }
                prev = Some((y, *c));
                sh.push(Shape::line_segment([pos2(x0, y), pos2(x1, y)], Stroke::new(1.2, *c)));
                painter.text(pos2(x0 - 4.0, y), Align2::RIGHT_CENTER, format!("{} ({})", lv, ch.fmt_p(pr)), FontId::proportional(11.0), *c);
            }
            dash_shapes([g.pts[0], g.pts[1]], Stroke::new(1.0, MUTED), 1, &mut sh);
        }
        "vprof" if g.pts.len() >= 2 => {
            let r = g.area.unwrap();
            painter.rect_filled(r, 0.0, col.gamma_multiply(0.04));
            dash_shapes([r.left_top(), r.left_bottom()], Stroke::new(1.0, col.gamma_multiply(0.5)), 1, &mut sh);
            dash_shapes([r.right_top(), r.right_bottom()], Stroke::new(1.0, col.gamma_multiply(0.5)), 1, &mut sh);
            if let Some(vp) = vprofile(ch, o.p[0][0], o.p[1][0]) {
                let n = vp.rows.len();
                let step = (vp.hi - vp.lo) / n as f64;
                let mx = vp.rows.iter().map(|r| r.0 + r.1).fold(0.0, f64::max).max(1e-12);
                let wmax = r.width() * 0.4;
                let cu = Color32::from_rgb(0x29, 0x62, 0xff);
                let cd = Color32::from_rgb(0xfb, 0xc0, 0x2d);
                for (k, (u, d)) in vp.rows.iter().enumerate() {
                    let ya = ch.y_of_p(vp.lo + k as f64 * step);
                    let yb = ch.y_of_p(vp.lo + (k + 1) as f64 * step);
                    let (y0, y1) = (ya.min(yb) + 0.5, ya.max(yb) - 0.5);
                    if y1 <= y0 {
                        continue;
                    }
                    let inva = k >= vp.va.0 && k <= vp.va.1;
                    let a = if inva { 0.75 } else { 0.32 };
                    let wu = (*u / mx) as f32 * wmax;
                    let wd = (*d / mx) as f32 * wmax;
                    painter.rect_filled(Rect::from_min_max(pos2(r.left(), y0), pos2(r.left() + wu, y1)), 0.0, cu.gamma_multiply(a));
                    painter.rect_filled(Rect::from_min_max(pos2(r.left() + wu, y0), pos2(r.left() + wu + wd, y1)), 0.0, cd.gamma_multiply(a));
                }
                let pp = vp.lo + (vp.poc as f64 + 0.5) * step;
                let yp = ch.y_of_p(pp);
                sh.push(Shape::line_segment([pos2(r.left(), yp), pos2(r.right(), yp)], Stroke::new(1.5, Color32::from_rgb(0xff, 0x52, 0x52))));
                let vah = vp.lo + (vp.va.1 + 1) as f64 * step;
                let val = vp.lo + vp.va.0 as f64 * step;
                let f = FontId::proportional(11.0);
                for (lbl, pr, c) in [("VAH", vah, MUTED), ("VAL", val, MUTED)] {
                    let y = ch.y_of_p(pr);
                    dash_shapes([pos2(r.left(), y), pos2(r.right(), y)], Stroke::new(1.0, c.gamma_multiply(0.7)), 1, &mut sh);
                    painter.text(pos2(r.right() + 4.0, y), Align2::LEFT_CENTER, format!("{} {}", lbl, ch.fmt_p(pr)), f.clone(), c);
                }
                painter.text(pos2(r.right() + 4.0, yp), Align2::LEFT_CENTER, format!("POC {}", ch.fmt_p(pp)), FontId::new(11.5, egui::FontFamily::Name("bold".into())), Color32::from_rgb(0xff, 0x6b, 0x6b));
                let vt = if vp.total >= 1e9 { format!("{:.2} млрд", vp.total / 1e9) } else if vp.total >= 1e6 { format!("{:.2} млн", vp.total / 1e6) } else { format!("{:.0}", vp.total) };
                painter.text(pos2(r.left() + 2.0, r.top() - 3.0), Align2::LEFT_BOTTOM, format!("Профиль объёма · {}", vt), f, MUTED);
            }
        }
        "avwap" => {
            if g.segs.len() > 0 {
                let pts: Vec<Pos2> = std::iter::once(g.segs[0][0]).chain(g.segs.iter().map(|s| s[1])).collect();
                sh.push(Shape::line(pts, st));
            }
            let (_, last) = avwap_pts(ch, o.p[0][0]);
            if let Some((lp, v)) = last {
                if lp.x < ch.plot.right() - 2.0 {
                    painter.text(lp + vec2(6.0, 0.0), Align2::LEFT_CENTER, format!("VWAP {}", ch.fmt_p(v)), FontId::proportional(11.0), col);
                } else if lp.y > ch.plot.top() && lp.y < ch.plot.bottom() {
                    crate::chart::axis_label(painter, pos2(ch.plot.right(), lp.y), &ch.fmt_p(v), col, Color32::from_rgb(20, 20, 19), true);
                }
            }
            if let Some((h, _)) = g.handles.first() {
                painter.circle_filled(*h, 3.0, col);
            }
        }
        "chan" if g.pts.len() >= 2 => {
            if g.segs.len() >= 2 {
                let (a, b) = (g.segs[0], g.segs[1]);
                painter.add(Shape::convex_polygon(vec![a[0], a[1], b[1], b[0]], col.gamma_multiply(0.10), Stroke::NONE));
                let m0 = pos2((a[0].x + b[0].x) / 2.0, (a[0].y + b[0].y) / 2.0);
                let m1 = pos2((a[1].x + b[1].x) / 2.0, (a[1].y + b[1].y) / 2.0);
                dash_shapes([m0, m1], Stroke::new(1.0, col.gamma_multiply(0.7)), 1, &mut sh);
            }
            for s in &g.segs {
                dash_shapes(*s, st, o.d, &mut sh);
            }
        }
        "long" | "short" if g.pts.len() >= 3 => {
            let (x0, x1) = (g.pts[0].x.min(g.pts[1].x), g.pts[0].x.max(g.pts[1].x));
            let ye = g.pts[0].y;
            let (yt, ys) = (g.pts[1].y, g.pts[2].y);
            painter.rect_filled(Rect::from_min_max(pos2(x0, ye.min(yt)), pos2(x1, ye.max(yt))), 0.0, UP.gamma_multiply(0.22));
            painter.rect_filled(Rect::from_min_max(pos2(x0, ye.min(ys)), pos2(x1, ye.max(ys))), 0.0, DOWN.gamma_multiply(0.22));
            sh.push(Shape::line_segment([pos2(x0, ye), pos2(x1, ye)], Stroke::new(1.5, Color32::from_gray(200))));
            let e = o.p[0][1];
            let tk = (o.p[1][1] / e - 1.0).abs() * 100.0;
            let sl = (o.p[2][1] / e - 1.0).abs() * 100.0;
            let rr = if sl > 0.0 { tk / sl } else { 0.0 };
            let f = FontId::proportional(11.5);
            let cx = (x0 + x1) / 2.0;
            let tag = |painter: &egui::Painter, y: f32, txt: String, bg: Color32, above: bool| {
                let gal = painter.layout_no_wrap(txt, f.clone(), Color32::WHITE);
                let sz = gal.size() + vec2(12.0, 6.0);
                let top = if above { y - sz.y - 3.0 } else { y + 3.0 };
                let r = Rect::from_min_size(pos2(cx - sz.x / 2.0, top), sz);
                painter.rect_filled(r, 3.0, bg);
                painter.galley(r.min + vec2(6.0, 3.0), gal, Color32::WHITE);
            };
            let take_above = yt < ye;
            tag(painter, yt, format!("Тейк {}  ({:.2} %)", ch.fmt_p(o.p[1][1]), tk), UP.gamma_multiply(0.95), take_above);
            tag(painter, ys, format!("Стоп {}  ({:.2} %)", ch.fmt_p(o.p[2][1]), sl), DOWN.gamma_multiply(0.95), !take_above);
            painter.text(pos2(x1 + 6.0, ye), Align2::LEFT_CENTER, format!("{}  ·  R:R {:.2}", if o.k == "long" { "Лонг" } else { "Шорт" }, rr), f.clone(), TEXT);
        }
        "pen" => {
            if g.pts.len() > 1 {
                sh.push(Shape::line(g.pts.clone(), st));
            }
        }
        "circ" => {
            sh.push(Shape::circle_stroke(g.pts[0], 14.0, st));
        }
        "txt" => {
            let s = o.s.clone().unwrap_or_default();
            painter.text(g.pts[0], Align2::LEFT_BOTTOM, &s, FontId::new(16.0, egui::FontFamily::Name("bold".into())), col);
            if selected {
                painter.rect_stroke(g.area.unwrap(), 2.0, Stroke::new(1.0, col), egui::StrokeKind::Outside);
            }
        }
        "arrow" if g.pts.len() >= 2 => {
            let (a, b) = (g.pts[0], g.pts[1]);
            dash_shapes([a, b], st, o.d, &mut sh);
            let d = (b - a).normalized();
            let n = vec2(-d.y, d.x);
            let s = 8.0 + o.w * 2.0;
            sh.push(Shape::convex_polygon(vec![b, b - d * s + n * s * 0.55, b - d * s - n * s * 0.55], col, Stroke::NONE));
        }
        _ => {
            for s in &g.segs {
                dash_shapes(*s, st, o.d, &mut sh);
            }
        }
    }
    painter.extend(sh);
    // price tag on the axis for horizontal lines
    if (o.k == "hor" || o.k == "hray") && !g.pts.is_empty() {
        let y = g.pts[0].y;
        if y > ch.plot.top() && y < ch.plot.bottom() {
            crate::chart::axis_label(painter, pos2(ch.plot.right(), y), &ch.fmt_p(o.p[0][1]), col, Color32::from_rgb(20, 20, 19), true);
        }
    }
    if selected {
        for (h, _) in &g.handles {
            painter.circle_filled(*h, 5.0, CHART_BG);
            painter.circle_stroke(*h, 5.0, Stroke::new(2.0, col));
        }
    }
}

pub fn hit(o: &Obj, ch: &Chart, p: Pos2) -> bool {
    let Some(g) = geo(o, ch) else { return false };
    match o.k.as_str() {
        "circ" => {
            let d = (g.pts[0] - p).length();
            return d < 20.0;
        }
        "txt" => return g.area.map(|r| r.expand(3.0).contains(p)).unwrap_or(false),
        "rect" | "meas" | "long" | "short" | "vprof" => {
            if g.area.map(|r| r.contains(p)).unwrap_or(false) {
                return true;
            }
        }
        _ => {}
    }
    g.segs.iter().any(|s| seg_dist(p, s[0], s[1]) < 6.0)
}

pub struct Ctx<'a> {
    pub sym: &'a str,
    pub store: &'a mut Store,
}

impl Editor {
    pub fn list<'a>(&self, store: &'a mut Store, sym: &str) -> &'a mut Vec<Obj> {
        store.map.entry(sym.to_string()).or_default()
    }

    fn push_undo(&mut self, store: &Store, sym: &str) {
        self.undo.push((sym.to_string(), store.map.get(sym).cloned().unwrap_or_default()));
        if self.undo.len() > 200 {
            self.undo.remove(0);
        }
        self.redo.clear();
    }

    pub fn undo(&mut self, store: &mut Store) {
        if let Some((s, l)) = self.undo.pop() {
            self.redo.push((s.clone(), store.map.get(&s).cloned().unwrap_or_default()));
            store.map.insert(s, l);
            store.touch();
            self.sel = None;
        }
    }
    pub fn redo(&mut self, store: &mut Store) {
        if let Some((s, l)) = self.redo.pop() {
            self.undo.push((s.clone(), store.map.get(&s).cloned().unwrap_or_default()));
            store.map.insert(s, l);
            store.touch();
            self.sel = None;
        }
    }

    pub fn set_tool(&mut self, t: Tool) {
        self.tool = if self.tool == t && t != Tool::None { Tool::None } else { t };
        self.tmp = None;
        self.press = None;
        self.zoom_start = None;
        if self.tool != Tool::None {
            self.sel = None;
        }
    }

    pub fn delete_selected(&mut self, store: &mut Store, sym: &str) {
        if let Some(i) = self.sel {
            if i < store.map.get(sym).map(|v| v.len()).unwrap_or(0) {
                self.push_undo(store, sym);
                store.map.get_mut(sym).unwrap().remove(i);
                store.touch();
            }
        }
        self.sel = None;
    }

    pub fn copy_selected(&mut self, store: &Store, sym: &str) -> bool {
        if let Some(i) = self.sel {
            if let Some(o) = store.map.get(sym).and_then(|v| v.get(i)) {
                self.clip = Some((sym.to_string(), o.clone()));
                return true;
            }
        }
        false
    }

    pub fn paste(&mut self, store: &mut Store, sym: &str, ch: &Chart, at: Option<Pos2>) -> bool {
        let Some((from, mut o)) = self.clip.clone() else { return false };
        if o.p.is_empty() {
            return false;
        }
        if from == sym {
            let dt = 8.0 * ch.tf as f64;
            for q in o.p.iter_mut() {
                q[0] += dt;
            }
        } else if let Some(pos) = at.filter(|p| ch.plot.contains(*p)) {
            // another coin: move the drawing so its first point is under the mouse, keep its shape in %
            let (t, pr) = (ch.t_of_x(pos.x), ch.p_of_y(pos.y));
            let (t0, p0) = (o.p[0][0], o.p[0][1]);
            for q in o.p.iter_mut() {
                q[0] = t + (q[0] - t0);
                q[1] = if p0 != 0.0 { pr * q[1] / p0 } else { pr };
            }
        }
        self.push_undo(store, sym);
        let l = self.list(store, sym);
        l.push(o.clone());
        self.sel = Some(l.len() - 1);
        self.clip = Some((sym.to_string(), o));
        store.touch();
        true
    }

    pub fn clear_coin(&mut self, store: &mut Store, sym: &str) {
        self.push_undo(store, sym);
        store.map.insert(sym.to_string(), vec![]);
        store.touch();
        self.sel = None;
    }

    pub fn apply_style_to_selected(&mut self, store: &mut Store, sym: &str) {
        if let Some(i) = self.sel {
            let (c, w, d) = (self.color.clone(), self.width, self.dash);
            if store.map.get(sym).and_then(|v| v.get(i)).is_some() {
                self.push_undo(store, sym);
                let o = &mut store.map.get_mut(sym).unwrap()[i];
                o.c = c;
                o.w = w;
                o.d = d;
                store.touch();
            }
        }
    }

    pub fn duplicate_selected(&mut self, store: &mut Store, sym: &str, ch: &Chart) {
        if self.copy_selected(store, sym) {
            self.paste(store, sym, ch, None);
        }
    }

    fn to_tp(&self, ch: &Chart, pos: Pos2, magnet: bool) -> [f64; 2] {
        let l = ch.l_of_x(pos.x);
        let mut t = ch.t_of(l);
        let mut p = ch.p_of_y(pos.y);
        if magnet {
            let k = l.round();
            if k >= 0.0 && (k as usize) < ch.bars.len() {
                let b = ch.bars[k as usize];
                let mut best = None;
                let mut bd = 14.0;
                for v in [b.o, b.h, b.l, b.c] {
                    let d = (ch.y_of_p(v) - pos.y).abs();
                    if d < bd {
                        bd = d;
                        best = Some(v);
                    }
                }
                if let Some(v) = best {
                    p = v;
                    t = b.t as f64;
                }
            }
        }
        [t.round(), p]
    }

    fn new_obj(&self, q: [f64; 2]) -> Obj {
        Obj { k: self.tool.kind().into(), c: self.color.clone(), w: self.width, d: self.dash, p: vec![q], s: None, extra: Default::default() }
    }

    fn finish(&mut self, store: &mut Store, sym: &str) {
        let Some(o) = self.tmp.take() else { return };
        self.push_undo(store, sym);
        let is_txt = o.k == "txt";
        let l = self.list(store, sym);
        l.push(o);
        let idx = l.len() - 1;
        self.sel = Some(idx);
        store.touch();
        if is_txt {
            self.text_edit = Some(TextEdit { idx, buf: String::new(), price: false, new: true });
        }
        if !self.keep {
            self.tool = Tool::None;
        }
    }

    pub fn commit_text(&mut self, store: &mut Store, sym: &str, ok: bool) {
        let Some(te) = self.text_edit.take() else { return };
        let Some(list) = store.map.get_mut(sym) else { return };
        if te.idx >= list.len() {
            return;
        }
        if te.price {
            if ok {
                if let Ok(v) = te.buf.trim().replace(',', ".").parse::<f64>() {
                    self.undo.push((sym.to_string(), list.clone()));
                    list[te.idx].p[0][1] = v;
                    store.touch();
                }
            }
            return;
        }
        if ok && !te.buf.trim().is_empty() {
            list[te.idx].s = Some(te.buf.trim().to_string());
            store.touch();
        } else if te.new {
            list.remove(te.idx);
            self.sel = None;
            store.touch();
        }
    }

    /// Mouse handling on the plot. Returns true if the editor used the mouse (chart must not pan).
    pub fn handle(&mut self, ui: &egui::Ui, resp: &egui::Response, ch: &mut Chart, cx: Ctx) -> bool {
        let Ctx { sym, store } = cx;
        let (pressed, released, down, pos, dbl, ctrl) = ui.input(|i| {
            (
                i.pointer.primary_pressed(),
                i.pointer.primary_released(),
                i.pointer.primary_down(),
                i.pointer.interact_pos(),
                i.pointer.button_double_clicked(egui::PointerButton::Primary),
                i.modifiers.ctrl,
            )
        });
        let Some(pos) = pos else { return false };
        let inside = ch.plot.contains(pos) && resp.hovered();
        let mag = self.magnet ^ ctrl;
        if self.text_edit.is_some() {
            return false;
        }
        // ----- creating with a tool -----
        if self.tool != Tool::None {
            if inside || self.tmp.is_some() || self.zoom_start.is_some() {
                ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
            }
            match self.tool {
                Tool::Eraser => {
                    if pressed && inside {
                        let n = store.map.get(sym).map(|v| v.len()).unwrap_or(0);
                        for i in (0..n).rev() {
                            if hit(&store.map[sym][i], ch, pos) {
                                self.push_undo(store, sym);
                                store.map.get_mut(sym).unwrap().remove(i);
                                store.touch();
                                break;
                            }
                        }
                    }
                    return inside;
                }
                Tool::Zoom => {
                    if pressed && inside {
                        self.zoom_start = Some(pos);
                    }
                    if released {
                        if let Some(a) = self.zoom_start.take() {
                            let r = Rect::from_two_pos(a, pos);
                            if r.width() > 10.0 && r.height() > 10.0 {
                                let (l0, l1) = (ch.l_of_x(r.left()), ch.l_of_x(r.right()));
                                let (p0, p1) = (ch.p_of_y(r.bottom()), ch.p_of_y(r.top()));
                                ch.bw = (ch.plot.width() as f64 / (l1 - l0).max(3.0)).clamp(0.3, 80.0);
                                ch.right = l1;
                                ch.auto_y = false;
                                ch.ymin = p0;
                                ch.ymax = p1;
                            }
                            if !self.keep {
                                self.tool = Tool::None;
                            }
                        }
                    }
                    return inside || self.zoom_start.is_some();
                }
                _ => {}
            }
            let q = self.to_tp(ch, pos, mag);
            if pressed && inside {
                if self.tool.one_click() {
                    let mut o = self.new_obj(q);
                    if matches!(self.tool, Tool::Long | Tool::Short) {
                        let s = if self.tool == Tool::Long { 1.0 } else { -1.0 };
                        let t1 = q[0] + 30.0 * ch.tf as f64;
                        o.p = vec![q, [t1, q[1] * (1.0 + 0.02 * s)], [t1, q[1] * (1.0 - 0.01 * s)]];
                        o.c = "#9ca3af".into();
                    }
                    self.tmp = Some(o);
                    self.finish(store, sym);
                    return true;
                }
                if self.tool == Tool::Pen {
                    self.tmp = Some(self.new_obj(q));
                    self.press = Some(pos);
                    return true;
                }
                match &mut self.tmp {
                    None => {
                        let mut o = self.new_obj(q);
                        o.p = vec![q, q];
                        self.tmp = Some(o);
                        self.press = Some(pos);
                    }
                    Some(t) if t.k == "chan" && t.p.len() == 2 => {
                        t.p[1] = q;
                        t.p.push(q);
                    }
                    Some(t) if t.k == "chan" => {
                        t.p[2] = q;
                        self.finish(store, sym);
                    }
                    Some(t) => {
                        t.p[1] = q;
                        self.finish(store, sym);
                    }
                }
                return true;
            }
            let qraw = self.to_tp(ch, pos, false);
            if let Some(t) = &mut self.tmp {
                if t.k == "pen" {
                    if down {
                        let last = t.p.last().copied().unwrap();
                        let lp = pos2(ch.x_of_t(last[0]), ch.y_of_p(last[1]));
                        if (lp - pos).length() > 2.0 {
                            t.p.push(qraw);
                        }
                    }
                } else if let Some(l) = t.p.last_mut() {
                    *l = q;
                }
            }
            if released {
                if let (Some(t), Some(pr)) = (&mut self.tmp, self.press) {
                    if t.k == "pen" {
                        if t.p.len() > 2 {
                            self.finish(store, sym);
                        } else {
                            self.tmp = None;
                        }
                    } else if (pos - pr).length() > 6.0 {
                        if t.k == "chan" {
                            let b = t.p[1];
                            t.p.push(b);
                        } else {
                            self.finish(store, sym);
                        }
                    }
                }
                self.press = None;
            }
            return inside || self.tmp.is_some();
        }

        // ----- selecting / moving / stretching -----
        if pressed && inside {
            let list = store.map.get(sym).cloned().unwrap_or_default();
            let mut found: Option<(usize, Option<usize>)> = None;
            if !self.hidden {
                if let Some(si) = self.sel {
                    if let Some(o) = list.get(si) {
                        if let Some(g) = geo(o, ch) {
                            for (h, k) in &g.handles {
                                if (*h - pos).length() < 8.0 {
                                    found = Some((si, Some(*k)));
                                    break;
                                }
                            }
                        }
                    }
                }
                if found.is_none() {
                    for i in (0..list.len()).rev() {
                        if hit(&list[i], ch, pos) {
                            found = Some((i, None));
                            break;
                        }
                    }
                }
            }
            match found {
                Some((i, h)) => {
                    self.sel = Some(i);
                    let o = &list[i];
                    self.drag = Some(Drag {
                        idx: i,
                        handle: h,
                        start: pos,
                        orig: o.p.iter().map(|q| pos2(ch.x_of_t(q[0]), ch.y_of_p(q[1]))).collect(),
                        snap: list.clone(),
                        moved: false,
                    });
                    self.panning = false;
                    if dbl {
                        let o = &list[i];
                        if o.k == "txt" {
                            self.text_edit = Some(TextEdit { idx: i, buf: o.s.clone().unwrap_or_default(), price: false, new: false });
                        } else if o.k == "hor" || o.k == "hray" {
                            self.text_edit = Some(TextEdit { idx: i, buf: ch.fmt_p(o.p[0][1]), price: true, new: false });
                        }
                        self.drag = None;
                    }
                    return true;
                }
                None => {
                    self.sel = None;
                    self.panning = true;
                }
            }
        }
        if let Some(d) = &mut self.drag {
            let delta = pos - d.start;
            if delta.length() > 2.0 {
                d.moved = true;
            }
            if d.moved && down {
                let (idx, handle) = (d.idx, d.handle);
                let orig = d.orig.clone();
                let qm = self.to_tp(ch, pos, mag);
                if let Some(o) = store.map.get_mut(sym).and_then(|v| v.get_mut(idx)) {
                    match handle {
                        Some(h) => match (o.k.as_str(), h) {
                            ("rect", 2) => {
                                o.p[1][0] = qm[0];
                                o.p[0][1] = qm[1];
                            }
                            ("rect", 3) => {
                                o.p[0][0] = qm[0];
                                o.p[1][1] = qm[1];
                            }
                            ("long" | "short", 0) => {
                                o.p[0] = qm;
                            }
                            ("long" | "short", 1) | ("long" | "short", 2) => {
                                o.p[h] = qm;
                                let other = 3 - h;
                                o.p[other][0] = qm[0];
                            }
                            ("chan", 2) => {
                                // move the parallel line: third point keeps the offset under the mouse
                                let t = ch.t_of_x(pos.x);
                                o.p.truncate(2);
                                o.p.push([t.round(), ch.p_of_y(pos.y)]);
                            }
                            _ => {
                                if h < o.p.len() {
                                    o.p[h] = qm;
                                }
                            }
                        },
                        None => {
                            for (j, sp) in orig.iter().enumerate() {
                                let np = *sp + delta;
                                let l = ch.l_of_x(np.x);
                                o.p[j] = [ch.t_of(l).round(), ch.p_of_y(np.y)];
                            }
                        }
                    }
                    store.touch();
                }
            }
            if released {
                let d = self.drag.take().unwrap();
                if d.moved {
                    self.undo.push((sym.to_string(), d.snap));
                    self.redo.clear();
                }
            }
            return true;
        }
        if released {
            self.panning = false;
        }
        // hover cursor
        if inside && !down && !self.hidden {
            let list = store.map.get(sym);
            if let Some(list) = list {
                let on_handle = self.sel.and_then(|si| list.get(si)).and_then(|o| geo(o, ch)).map(|g| g.handles.iter().any(|(h, _)| (*h - pos).length() < 8.0)).unwrap_or(false);
                if on_handle {
                    ui.ctx().set_cursor_icon(egui::CursorIcon::Grab);
                } else if list.iter().any(|o| hit(o, ch, pos)) {
                    ui.ctx().set_cursor_icon(egui::CursorIcon::Move);
                }
            }
        }
        false
    }

    pub fn paint(&self, painter: &egui::Painter, ch: &Chart, store: &Store, sym: &str) {
        if !self.hidden {
            if let Some(list) = store.map.get(sym) {
                for (i, o) in list.iter().enumerate() {
                    paint_obj(painter, o, ch, Some(i) == self.sel);
                }
            }
        }
        if let Some(t) = &self.tmp {
            paint_obj(painter, t, ch, true);
        }
        if let Some(a) = self.zoom_start {
            if let Some(p) = painter.ctx().pointer_latest_pos() {
                let r = Rect::from_two_pos(a, p);
                painter.rect_filled(r, 0.0, ACCENT.gamma_multiply(0.12));
                painter.rect_stroke(r, 0.0, Stroke::new(1.0, ACCENT), egui::StrokeKind::Inside);
            }
        }
    }

    pub fn describe_for_claude(&self, store: &Store, sym: &str, header: &str, tz: i64, ch: &Chart) -> String {
        let fd = |t: f64| crate::data::fmt_dt(t as i64, tz);
        let g = |p: f64| ch.fmt_p(p);
        let mut out = vec![format!("Пометки на {sym}{header}:")];
        for (i, o) in store.map.get(sym).map(|v| v.as_slice()).unwrap_or(&[]).iter().enumerate() {
            let mut s = format!("{}. {}: ", i + 1, kind_name(&o.k));
            let p = &o.p;
            match o.k.as_str() {
                "hor" | "hray" => {
                    s += &g(p[0][1]);
                    if o.k == "hray" {
                        s += &format!(" от {}", fd(p[0][0]));
                    }
                }
                "vert" => s += &fd(p[0][0]),
                "circ" => s += &format!("{} цена {}", fd(p[0][0]), g(p[0][1])),
                "txt" => s += &format!("«{}» {} цена {}", o.s.clone().unwrap_or_default(), fd(p[0][0]), g(p[0][1])),
                "pen" => {
                    let lo = p.iter().map(|q| q[1]).fold(f64::MAX, f64::min);
                    let hi = p.iter().map(|q| q[1]).fold(f64::MIN, f64::max);
                    s += &format!("от {} до {}, цены {}–{}", fd(p[0][0]), fd(p[p.len() - 1][0]), g(lo), g(hi));
                }
                "long" | "short" if p.len() >= 3 => {
                    s += &format!("вход {} в {}, тейк {}, стоп {}", g(p[0][1]), fd(p[0][0]), g(p[1][1]), g(p[2][1]));
                }
                _ if p.len() >= 2 => {
                    s += &format!("{} цена {} → {} цена {}", fd(p[0][0]), g(p[0][1]), fd(p[1][0]), g(p[1][1]));
                    if o.k == "chan" {
                        s += &format!(", ширина канала {}", g(chan_off(o).abs()));
                    }
                    if o.k == "meas" {
                        s += &format!(" ({:+.1} %)", (p[1][1] / p[0][1] - 1.0) * 100.0);
                    }
                }
                _ => {}
            }
            out.push(s);
        }
        out.join("\n")
    }
}
