// Candle chart in the TradingView / Binance manner: own painter, no browser.
use crate::data::{aggregate, civil, days_from_civil, Bar, MON_SHORT};
use crate::theme::*;
use egui::{pos2, vec2, Align2, Color32, FontId, Pos2, Rect, Shape, Stroke};
use std::sync::Arc;

pub const TFS: &[(i64, &str)] = &[
    (300, "5м"),
    (900, "15м"),
    (1800, "30м"),
    (3600, "1ч"),
    (14400, "4ч"),
    (86400, "1д"),
    (604800, "1н"),
];

pub fn tf_name(tf: i64) -> &'static str {
    TFS.iter().find(|x| x.0 == tf).map(|x| x.1).unwrap_or("?")
}

#[derive(Clone, Copy, PartialEq)]
pub struct Indicators {
    pub volume: bool,
    pub vwma: bool,
    pub supertrend: bool,
    pub ma: bool,
}

impl Default for Indicators {
    fn default() -> Self {
        Self { volume: true, vwma: false, supertrend: false, ma: false }
    }
}

pub struct Chart {
    pub sym: String,
    pub base: Arc<Vec<Bar>>,
    pub tf: i64,
    pub bars: Vec<Bar>,
    pub right: f64, // logical index at the right edge of the plot
    pub bw: f64,    // pixels per bar
    pub auto_y: bool,
    pub ymin: f64,
    pub ymax: f64,
    pub log: bool,
    pub plot: Rect,
    pub ind: Indicators,
    vwma: Vec<f64>,
    st: Vec<(f64, bool)>,
    ma: [Vec<f64>; 3],
    pub precision: usize,
    drag_dy: f32,
    /// extra prices that must fit into the auto price scale (forecast lines)
    pub extra_y: Vec<f64>,
}

impl Default for Chart {
    fn default() -> Self {
        Self {
            sym: String::new(),
            base: Arc::new(Vec::new()),
            tf: 900,
            bars: Vec::new(),
            right: 0.0,
            bw: 7.0,
            auto_y: true,
            ymin: 0.0,
            ymax: 1.0,
            log: false,
            plot: Rect::NOTHING,
            ind: Indicators::default(),
            vwma: vec![],
            st: vec![],
            ma: [vec![], vec![], vec![]],
            precision: 4,
            drag_dy: 0.0,
            extra_y: vec![],
        }
    }
}

pub const AXIS_W: f32 = 78.0;
pub const AXIS_H: f32 = 26.0;

impl Chart {
    pub fn set_data(&mut self, sym: &str, base: Arc<Vec<Bar>>) {
        self.sym = sym.to_string();
        self.base = base;
        self.rebuild();
    }

    pub fn set_tf(&mut self, tf: i64) {
        if tf == self.tf {
            return;
        }
        // keep the time at the right edge and the number of bars on screen (like Binance)
        let t_right = self.t_of(self.right);
        self.tf = tf;
        self.rebuild();
        self.right = self.lg_of(t_right);
    }

    fn rebuild(&mut self) {
        self.bars = aggregate(&self.base, self.tf);
        self.calc_indicators();
        if let Some(b) = self.bars.last() {
            let p = b.c.abs().max(1e-12);
            self.precision = (4 - p.log10().floor() as i32).clamp(2, 8) as usize;
        }
    }

    pub fn calc_indicators(&mut self) {
        let n = self.bars.len();
        let b = &self.bars;
        // VWMA 20
        self.vwma = vec![f64::NAN; n];
        let (mut sv, mut scv) = (0.0, 0.0);
        for i in 0..n {
            sv += b[i].v;
            scv += b[i].v * b[i].c;
            if i >= 20 {
                sv -= b[i - 20].v;
                scv -= b[i - 20].v * b[i - 20].c;
            }
            if i >= 19 && sv > 0.0 {
                self.vwma[i] = scv / sv;
            }
        }
        // MA 7 / 25 / 99
        for (k, len) in [7usize, 25, 99].iter().enumerate() {
            let mut v = vec![f64::NAN; n];
            let mut s = 0.0;
            for i in 0..n {
                s += b[i].c;
                if i >= *len {
                    s -= b[i - len].c;
                }
                if i + 1 >= *len {
                    v[i] = s / *len as f64;
                }
            }
            self.ma[k] = v;
        }
        // SuperTrend 10, 3
        self.st = vec![(f64::NAN, true); n];
        let mut atr = 0.0;
        let (mut up_prev, mut dn_prev, mut trend_up) = (0.0f64, 0.0f64, true);
        for i in 0..n {
            let tr = if i == 0 {
                b[i].h - b[i].l
            } else {
                (b[i].h - b[i].l).max((b[i].h - b[i - 1].c).abs()).max((b[i].l - b[i - 1].c).abs())
            };
            atr = if i < 10 { (atr * i as f64 + tr) / (i as f64 + 1.0) } else { (atr * 9.0 + tr) / 10.0 };
            let hl2 = (b[i].h + b[i].l) / 2.0;
            let mut up = hl2 - 3.0 * atr;
            let mut dn = hl2 + 3.0 * atr;
            if i > 0 {
                if b[i - 1].c > up_prev {
                    up = up.max(up_prev);
                }
                if b[i - 1].c < dn_prev {
                    dn = dn.min(dn_prev);
                }
                if trend_up && b[i].c < up_prev {
                    trend_up = false;
                } else if !trend_up && b[i].c > dn_prev {
                    trend_up = true;
                }
            }
            up_prev = up;
            dn_prev = dn;
            if i >= 10 {
                self.st[i] = (if trend_up { up } else { dn }, trend_up);
            }
        }
    }

    // ---------- coordinates ----------
    pub fn t_of(&self, l: f64) -> f64 {
        let b = &self.bars;
        let n = b.len();
        if n == 0 {
            return 0.0;
        }
        let tf = self.tf as f64;
        if l <= 0.0 {
            return b[0].t as f64 + l * tf;
        }
        if l >= (n - 1) as f64 {
            return b[n - 1].t as f64 + (l - (n - 1) as f64) * tf;
        }
        let f = l.floor() as usize;
        b[f].t as f64 + (l - f as f64) * (b[f + 1].t - b[f].t) as f64
    }

    pub fn lg_of(&self, t: f64) -> f64 {
        let b = &self.bars;
        let n = b.len();
        if n == 0 {
            return 0.0;
        }
        let tf = self.tf as f64;
        if t <= b[0].t as f64 {
            return (t - b[0].t as f64) / tf;
        }
        if t >= b[n - 1].t as f64 {
            return (n - 1) as f64 + (t - b[n - 1].t as f64) / tf;
        }
        let i = b.partition_point(|x| (x.t as f64) <= t) - 1;
        let span = (b[i + 1].t - b[i].t) as f64;
        // inside a bar: the bar covers [t, t+tf); in a data gap: spread over the gap
        let frac = ((t - b[i].t as f64) / tf.min(span)).min(1.0);
        i as f64 + frac
    }

    pub fn x_of_l(&self, l: f64) -> f32 {
        self.plot.right() - ((self.right - l) * self.bw) as f32
    }
    pub fn l_of_x(&self, x: f32) -> f64 {
        self.right - (self.plot.right() - x) as f64 / self.bw
    }
    // time is the bar open time; the bar centre is drawn at l (so t+tf/2 maps to l+0.5)
    pub fn x_of_t(&self, t: f64) -> f32 {
        self.x_of_l(self.lg_of(t))
    }
    pub fn t_of_x(&self, x: f32) -> f64 {
        self.t_of(self.l_of_x(x))
    }
    fn tr(&self, p: f64) -> f64 {
        if self.log {
            p.max(1e-12).ln()
        } else {
            p
        }
    }
    fn itr(&self, v: f64) -> f64 {
        if self.log {
            v.exp()
        } else {
            v
        }
    }
    pub fn y_of_p(&self, p: f64) -> f32 {
        let (a, b) = (self.tr(self.ymin), self.tr(self.ymax));
        let h = self.plot.height() as f64;
        self.plot.top() + ((b - self.tr(p)) / (b - a).max(1e-300) * h) as f32
    }
    pub fn p_of_y(&self, y: f32) -> f64 {
        let (a, b) = (self.tr(self.ymin), self.tr(self.ymax));
        let h = self.plot.height() as f64;
        self.itr(b - (y - self.plot.top()) as f64 / h * (b - a))
    }

    pub fn visible_range(&self) -> (usize, usize) {
        let n = self.bars.len();
        if n == 0 {
            return (0, 0);
        }
        let l0 = self.l_of_x(self.plot.left()).floor().max(0.0) as usize;
        let l1 = (self.right.ceil().max(0.0) as usize).min(n - 1);
        (l0.min(n - 1), l1)
    }

    pub fn autoscale(&mut self) {
        if !self.auto_y || self.bars.is_empty() {
            return;
        }
        let (a, b) = self.visible_range();
        let (mut lo, mut hi) = (f64::MAX, f64::MIN);
        for x in &self.bars[a..=b] {
            lo = lo.min(x.l);
            hi = hi.max(x.h);
        }
        for &v in &self.extra_y {
            if v.is_finite() && v > 0.0 {
                lo = lo.min(v);
                hi = hi.max(v);
            }
        }
        if lo > hi {
            return;
        }
        if hi - lo < hi.abs() * 1e-6 {
            hi += hi.abs() * 0.001 + 1e-9;
            lo -= lo.abs() * 0.001 + 1e-9;
        }
        let bottom_pad = if self.ind.volume { 0.16 } else { 0.07 };
        if self.log {
            let (l, h) = (lo.max(1e-12).ln(), hi.max(1e-12).ln());
            let r = h - l;
            self.ymin = (l - r * bottom_pad).exp();
            self.ymax = (h + r * 0.07).exp();
        } else {
            let r = hi - lo;
            self.ymin = lo - r * bottom_pad;
            self.ymax = hi + r * 0.07;
        }
    }

    pub fn frame_trade(&mut self, t: i64, t_end: i64) {
        let (before, after) = match self.tf {
            300 => (1.5, 0.6),
            900 => (5.0, 1.5),
            1800 => (9.0, 2.5),
            3600 => (20.0, 4.0),
            14400 => (70.0, 12.0),
            86400 => (300.0, 40.0),
            _ => (1400.0, 200.0),
        };
        let a = self.lg_of((t as f64) - before * 86400.0);
        let b = self.lg_of((t_end.max(t) as f64) + after * 86400.0);
        let w = (self.plot.width().max(200.0)) as f64;
        self.bw = (w / (b - a).max(5.0)).clamp(0.3, 60.0);
        self.right = b;
        self.auto_y = true;
    }

    /// show the time span [a, b] (unix seconds) across the plot
    pub fn frame_range(&mut self, a: i64, b: i64) {
        let la = self.lg_of(a as f64);
        let lb = self.lg_of(b as f64);
        let w = (self.plot.width().max(200.0)) as f64;
        self.bw = (w / (lb - la).max(5.0)).clamp(0.3, 60.0);
        self.right = lb;
        self.auto_y = true;
    }

    pub fn fmt_p(&self, p: f64) -> String {
        format!("{:.*}", self.precision, p)
    }

    // ---------- interaction (pan / zoom / axis scaling) ----------
    pub fn zoom_at(&mut self, x: f32, factor: f64) {
        let l = self.l_of_x(x);
        let nbw = (self.bw * factor).clamp(0.3, 80.0);
        self.bw = nbw;
        // keep logical l under x
        self.right = l + (self.plot.right() - x) as f64 / self.bw;
        self.clamp_right();
    }

    pub fn pan(&mut self, d: egui::Vec2) {
        self.right -= d.x as f64 / self.bw;
        self.clamp_right();
        if d.y.abs() > 0.0 {
            self.drag_dy += d.y;
            if self.auto_y && self.drag_dy.abs() > 25.0 {
                self.auto_y = false;
            }
            if !self.auto_y {
                let (a, b) = (self.tr(self.ymin), self.tr(self.ymax));
                let dv = d.y as f64 / self.plot.height() as f64 * (b - a);
                self.ymin = self.itr(a + dv);
                self.ymax = self.itr(b + dv);
            }
        }
    }

    pub fn end_drag(&mut self) {
        self.drag_dy = 0.0;
    }

    pub fn scale_price(&mut self, dy: f32) {
        self.auto_y = false;
        let (a, b) = (self.tr(self.ymin), self.tr(self.ymax));
        let c = (a + b) / 2.0;
        let k = (dy as f64 * 0.006).exp();
        let half = (b - a) / 2.0 * k;
        self.ymin = self.itr(c - half);
        self.ymax = self.itr(c + half);
    }

    fn clamp_right(&mut self) {
        let n = self.bars.len() as f64;
        let vis = self.plot.width() as f64 / self.bw;
        self.right = self.right.clamp(-vis * 0.2 + 5.0, n + vis * 0.8);
    }

    pub fn bar_at_x(&self, x: f32) -> Option<usize> {
        let l = self.l_of_x(x).round();
        if l >= 0.0 && (l as usize) < self.bars.len() {
            Some(l as usize)
        } else {
            None
        }
    }

    // ---------- painting ----------
    pub fn paint_grid_axes(&self, p: &egui::Painter, full: Rect) {
        let plot = self.plot;
        p.rect_filled(full, 0.0, CHART_BG);
        let font = FontId::proportional(11.5);
        // price grid
        let (lo, hi) = (self.p_of_y(plot.bottom()), self.p_of_y(plot.top()));
        let ticks = price_ticks(lo, hi, plot.height(), self.log);
        let axis_x = plot.right();
        for (v, _) in &ticks {
            let y = self.y_of_p(*v);
            if y < plot.top() + 2.0 || y > plot.bottom() - 2.0 {
                continue;
            }
            p.line_segment([pos2(plot.left(), y), pos2(plot.right(), y)], Stroke::new(1.0, GRID));
        }
        // time grid
        let marks = self.time_marks();
        for (x, _, _) in &marks {
            p.line_segment([pos2(*x, plot.top()), pos2(*x, plot.bottom())], Stroke::new(1.0, GRID));
        }
        // axis backgrounds
        let pa = Rect::from_min_max(pos2(axis_x, full.top()), full.max);
        let ta = Rect::from_min_max(pos2(full.left(), plot.bottom()), pos2(axis_x, full.bottom()));
        p.rect_filled(pa, 0.0, CHART_BG);
        p.rect_filled(ta, 0.0, CHART_BG);
        p.line_segment([pos2(axis_x, full.top()), pos2(axis_x, full.bottom())], Stroke::new(1.0, LINE));
        p.line_segment([pos2(full.left(), plot.bottom()), pos2(axis_x, plot.bottom())], Stroke::new(1.0, LINE));
        let prec = ticks.first().map(|x| x.1).unwrap_or(self.precision).max(self.precision.min(8));
        for (v, _) in &ticks {
            let y = self.y_of_p(*v);
            if y < plot.top() + 6.0 || y > plot.bottom() - 6.0 {
                continue;
            }
            p.text(pos2(axis_x + 8.0, y), Align2::LEFT_CENTER, format!("{:.*}", prec, v), font.clone(), MUTED);
        }
        for (x, lbl, strong) in &marks {
            if *x < plot.left() + 15.0 || *x > plot.right() - 15.0 {
                continue;
            }
            p.text(
                pos2(*x, plot.bottom() + AXIS_H / 2.0),
                Align2::CENTER_CENTER,
                lbl,
                if *strong { FontId::proportional(11.5) } else { font.clone() },
                if *strong { TEXT } else { MUTED },
            );
        }
    }

    // time axis labels: aligned to local (UTC+2) time
    pub fn time_marks(&self) -> Vec<(f32, String, bool)> {
        let mut out = Vec::new();
        if self.bars.is_empty() {
            return out;
        }
        let tz = crate::data::TZ;
        let t0 = self.t_of_x(self.plot.left()) as i64;
        let t1 = self.t_of_x(self.plot.right()) as i64;
        if t1 <= t0 {
            return out;
        }
        let px_per_s = self.plot.width() as f64 / (t1 - t0) as f64;
        const STEPS: &[i64] = &[
            300, 900, 1800, 3600, 7200, 10800, 14400, 21600, 43200, 86400, 2 * 86400, 3 * 86400,
            7 * 86400, 14 * 86400,
        ];
        let min_px = 85.0;
        let step = STEPS.iter().copied().find(|s| *s as f64 * px_per_s >= min_px);
        match step {
            Some(st) => {
                let mut t = ((t0 + tz).div_euclid(st) + 1) * st - tz;
                if st >= 86400 {
                    // align to local midnight
                    let day = (t0 + tz).div_euclid(86400) + 1;
                    t = day * 86400 - tz;
                }
                let mut guard = 0;
                while t <= t1 && guard < 400 {
                    guard += 1;
                    let (y, m, d, h, mi) = civil(t + tz);
                    if st >= 86400 && st < 7 * 86400 && (d as i64 - 1) % (st / 86400) != 0 && d != 1 {
                        t += 86400;
                        continue;
                    }
                    let x = self.x_of_t(t as f64);
                    let (lbl, strong) = if h == 0 && mi == 0 {
                        if d == 1 {
                            if m == 1 {
                                (format!("{y}"), true)
                            } else {
                                (MON_SHORT[(m - 1) as usize].to_string(), true)
                            }
                        } else {
                            (format!("{d}"), st < 86400)
                        }
                    } else {
                        (format!("{:02}:{:02}", h, mi), false)
                    };
                    out.push((x, lbl, strong));
                    t += if st >= 86400 && st < 7 * 86400 { 86400 } else { st };
                    if st >= 7 * 86400 {
                        // weekly steps: snap back to day start
                        t = (t + tz).div_euclid(86400) * 86400 - tz;
                    }
                }
            }
            None => {
                // months
                let (mut y, mut m, _, _, _) = civil(t0 + tz);
                let months_px = 30.0 * 86400.0 * px_per_s;
                let every = [1, 2, 3, 6, 12].into_iter().find(|k| *k as f64 * months_px >= min_px).unwrap_or(12);
                let mut guard = 0;
                loop {
                    guard += 1;
                    m += 1;
                    if m > 12 {
                        m = 1;
                        y += 1;
                    }
                    let t = days_from_civil(y, m, 1) * 86400 - tz;
                    if t > t1 || guard > 600 {
                        break;
                    }
                    if (m - 1) % every != 0 {
                        continue;
                    }
                    let lbl = if m == 1 { format!("{y}") } else { MON_SHORT[(m - 1) as usize].to_string() };
                    out.push((self.x_of_t(t as f64), lbl, m == 1));
                }
            }
        }
        out
    }

    pub fn paint_candles(&self, p: &egui::Painter) {
        if self.bars.is_empty() {
            return;
        }
        let (a, b) = self.visible_range();
        let plot = self.plot;
        let body_w = (self.bw * 0.72).max(1.0) as f32;
        // volume
        if self.ind.volume {
            let vmax = self.bars[a..=b].iter().map(|x| x.v).fold(0.0, f64::max).max(1e-12);
            let vh = plot.height() * 0.14;
            for i in a..=b {
                let x = self.x_of_l(i as f64);
                let bb = &self.bars[i];
                let h = (bb.v / vmax) as f32 * vh;
                let col = if bb.c >= bb.o { UP_VOL } else { DOWN_VOL };
                p.rect_filled(
                    Rect::from_min_max(pos2(x - body_w / 2.0, plot.bottom() - h), pos2(x + body_w / 2.0, plot.bottom())),
                    0.0,
                    col,
                );
            }
        }
        for i in a..=b {
            let bb = &self.bars[i];
            let x = self.x_of_l(i as f64);
            let col = if bb.c >= bb.o { UP } else { DOWN };
            let (yo, yc, yh, yl) = (self.y_of_p(bb.o), self.y_of_p(bb.c), self.y_of_p(bb.h), self.y_of_p(bb.l));
            let xs = if self.bw >= 3.0 { x.round() + 0.5 } else { x };
            p.line_segment([pos2(xs, yh), pos2(xs, yl)], Stroke::new(1.0, col));
            if self.bw >= 2.0 {
                let top = yo.min(yc);
                let bot = yo.max(yc).max(top + 1.0);
                p.rect_filled(Rect::from_min_max(pos2(x - body_w / 2.0, top), pos2(x + body_w / 2.0, bot)), 0.0, col);
            }
        }
        // indicators
        let line = |p: &egui::Painter, v: &Vec<f64>, col: Color32| {
            let mut pts: Vec<Pos2> = Vec::new();
            for i in a..=b {
                if v[i].is_finite() {
                    pts.push(pos2(self.x_of_l(i as f64), self.y_of_p(v[i])));
                } else if pts.len() > 1 {
                    p.add(Shape::line(std::mem::take(&mut pts), Stroke::new(1.3, col)));
                } else {
                    pts.clear();
                }
            }
            if pts.len() > 1 {
                p.add(Shape::line(pts, Stroke::new(1.3, col)));
            }
        };
        if self.ind.vwma {
            line(p, &self.vwma, IND_BLUE);
        }
        if self.ind.ma {
            line(p, &self.ma[0], Color32::from_rgb(240, 185, 11));
            line(p, &self.ma[1], Color32::from_rgb(212, 102, 212));
            line(p, &self.ma[2], Color32::from_rgb(130, 120, 255));
        }
        if self.ind.supertrend {
            let mut seg: Vec<Pos2> = Vec::new();
            let mut cur_up: Option<bool> = None;
            for i in a..=b {
                let (v, up) = self.st[i];
                if !v.is_finite() {
                    continue;
                }
                if cur_up.is_some() && cur_up != Some(up) {
                    if seg.len() > 1 {
                        p.add(Shape::line(std::mem::take(&mut seg), Stroke::new(1.6, if cur_up.unwrap() { ST_UP } else { ST_DN })));
                    }
                    seg.clear();
                }
                cur_up = Some(up);
                seg.push(pos2(self.x_of_l(i as f64), self.y_of_p(v)));
            }
            if seg.len() > 1 {
                p.add(Shape::line(seg, Stroke::new(1.6, if cur_up.unwrap_or(true) { ST_UP } else { ST_DN })));
            }
        }
    }

    // values of indicators at bar i, for the header
    pub fn indicator_values(&self, i: usize) -> Vec<(String, String, Color32)> {
        let mut out = vec![];
        if i >= self.bars.len() {
            return out;
        }
        if self.ind.supertrend {
            let (v, up) = self.st[i];
            if v.is_finite() {
                out.push(("SuperTrend 10 3".into(), self.fmt_p(v), if up { ST_UP } else { ST_DN }));
            }
        }
        if self.ind.vwma && self.vwma[i].is_finite() {
            out.push(("VWMA 20".into(), self.fmt_p(self.vwma[i]), IND_BLUE));
        }
        if self.ind.ma {
            let cols = [Color32::from_rgb(240, 185, 11), Color32::from_rgb(212, 102, 212), Color32::from_rgb(130, 120, 255)];
            for (k, n) in [7, 25, 99].iter().enumerate() {
                if self.ma[k][i].is_finite() {
                    out.push((format!("MA {n}"), self.fmt_p(self.ma[k][i]), cols[k]));
                }
            }
        }
        out
    }
}

pub fn price_ticks(lo: f64, hi: f64, h: f32, log: bool) -> Vec<(f64, usize)> {
    let mut out = vec![];
    if !(hi > lo) || !lo.is_finite() || !hi.is_finite() {
        return out;
    }
    let n = (h / 46.0).max(2.0) as f64;
    let raw = (hi - lo) / n;
    let mag = 10f64.powf(raw.log10().floor());
    let r = raw / mag;
    let step = mag * if r < 1.5 { 1.0 } else if r < 3.0 { 2.0 } else if r < 7.0 { 5.0 } else { 10.0 };
    let prec = (-(step.log10().floor()) as i32).max(0) as usize;
    let mut v = (lo / step).ceil() * step;
    let mut guard = 0;
    while v <= hi && guard < 200 {
        out.push((v, prec));
        v += step;
        guard += 1;
    }
    let _ = log;
    out
}

pub fn axis_label(p: &egui::Painter, pos: Pos2, text: &str, bg: Color32, fg: Color32, align_right_axis: bool) -> Rect {
    let font = FontId::proportional(11.5);
    let g = p.layout_no_wrap(text.to_string(), font, fg);
    let sz = g.size() + vec2(10.0, 4.0);
    let r = if align_right_axis {
        Rect::from_min_size(pos2(pos.x + 1.0, pos.y - sz.y / 2.0), sz)
    } else {
        Rect::from_min_size(pos2(pos.x - sz.x / 2.0, pos.y), sz)
    };
    p.rect_filled(r, 2.0, bg);
    p.galley(r.min + vec2(5.0, 2.0), g, fg);
    r
}
