// Network forecast events (Ivan 30.11: «чтобы в просмотрщике было видно» the Net-1 forecasts).
// An event = a moment T with price p0 and, for each horizon h (15 m … 24 h), where the network expects the price:
// «плохо / обычно / хорошо» (lo / mid / hi), the highest and lowest move inside the horizon (up / dn),
// the chance of going up (pu) and optionally the actual result (fact / fup / fdn; else taken from the candles).
// No side, stop, take or money.
use crate::data::{fmt_dt, Bar, Fc, Trade};
use crate::chart::Chart;
use crate::theme::*;
use egui::{pos2, vec2, Align2, Color32, FontFamily, FontId, Pos2, RichText, Stroke};

fn bold(sz: f32) -> FontId {
    FontId::new(sz, FontFamily::Name("bold".into()))
}

pub const C_FC: Color32 = Color32::from_rgb(0x7e, 0xa6, 0xff);
pub const C_FACT: Color32 = Color32::from_rgb(0xf2, 0xc9, 0x4c);

fn ok(v: Option<&f64>) -> Option<f64> {
    v.copied().filter(|x| x.is_finite())
}

/// actual end price / max / min for each horizon (from the event, else from 5 m candles)
#[derive(Clone, Default)]
pub struct Fact {
    pub end: Vec<Option<f64>>,
    pub up: Vec<Option<f64>>,
    pub dn: Vec<Option<f64>>,
}

pub fn fact(x: &Trade, bars: Option<&[Bar]>) -> Fact {
    let Some(fc) = &x.fc else { return Fact::default() };
    let n = fc.h.len();
    let mut f = Fact { end: vec![None; n], up: vec![None; n], dn: vec![None; n] };
    for i in 0..n {
        f.end[i] = ok(fc.fact.get(i));
        f.up[i] = ok(fc.fup.get(i));
        f.dn[i] = ok(fc.fdn.get(i));
    }
    if let Some(b) = bars {
        if b.is_empty() {
            return f;
        }
        let t0 = x.leg.t;
        // first bar that starts at/after T (bars are 5 m, open time)
        let start = b.partition_point(|z| z.t < t0);
        for i in 0..n {
            let te = t0 + fc.h[i];
            if b.last().map(|z| z.t + 300 < te).unwrap_or(true) {
                continue; // no data up to the end of the horizon
            }
            let end = b.partition_point(|z| z.t < te); // bars [start, end) lie inside (T, T+h]
            if end <= start {
                continue;
            }
            let sl = &b[start..end];
            if f.end[i].is_none() {
                f.end[i] = sl.last().map(|z| z.c);
            }
            if f.up[i].is_none() {
                f.up[i] = sl.iter().map(|z| z.h).reduce(f64::max);
            }
            if f.dn[i].is_none() {
                f.dn[i] = sl.iter().map(|z| z.l).reduce(f64::min);
            }
        }
    }
    f
}

pub fn h_name(h: i64) -> String {
    if h < 3600 {
        format!("{} мин", h / 60)
    } else if h % 3600 == 0 {
        let k = h / 3600;
        format!("{} {}", k, if k == 1 { "час" } else if (2..=4).contains(&k) || (k % 10 >= 2 && k % 10 <= 4 && !(12..=14).contains(&k)) { "часа" } else { "часов" })
    } else {
        format!("{:.1} ч", h as f64 / 3600.0)
    }
}
fn h_short(h: i64) -> String {
    if h < 3600 { format!("{}м", h / 60) } else { format!("{}ч", h / 3600) }
}

/// index of the 4 h and 24 h horizons (or the nearest)
fn hi_of(fc: &Fc, h: i64) -> Option<usize> {
    fc.h.iter().enumerate().min_by_key(|(_, v)| (**v - h).abs()).map(|(i, _)| i)
}

pub fn side_word(fc: &Fc) -> (&'static str, Color32) {
    let p4 = hi_of(fc, 14400).and_then(|i| ok(fc.pu.get(i)));
    let p24 = hi_of(fc, 86400).and_then(|i| ok(fc.pu.get(i)));
    match (p4, p24) {
        (Some(a), Some(b)) if a >= 0.6 && b >= 0.6 => ("вверх", GREEN),
        (Some(a), Some(b)) if a <= 0.4 && b <= 0.4 => ("вниз", RED),
        (None, None) => ("—", MUTED),
        _ => ("нет явного перевеса", MUTED),
    }
}

/// how many horizons the actual end price fell inside «плохо … хорошо»
pub fn hits(fc: &Fc, f: &Fact) -> (usize, usize) {
    let mut k = 0;
    let mut n = 0;
    for i in 0..fc.h.len() {
        if let (Some(e), Some(a), Some(b)) = (f.end.get(i).copied().flatten(), ok(fc.lo.get(i)), ok(fc.hi.get(i))) {
            n += 1;
            if e >= a.min(b) && e <= a.max(b) {
                k += 1;
            }
        }
    }
    (k, n)
}

pub fn pct(p0: f64, v: f64) -> f64 {
    if p0 != 0.0 { (v / p0 - 1.0) * 100.0 } else { 0.0 }
}
fn spct(v: f64) -> String {
    if v > 0.0 { format!("+{:.2} %", v) } else { format!("{:.2} %", v).replace('-', "−") }
}

/// all prices of the event, for the auto price scale
pub fn prices(x: &Trade, f: &Fact) -> Vec<f64> {
    let Some(fc) = &x.fc else { return vec![] };
    let mut v = vec![x.leg.entry];
    for a in [&fc.mid, &fc.lo, &fc.hi, &fc.up, &fc.dn] {
        v.extend(a.iter().copied().filter(|z| z.is_finite()));
    }
    v.extend(f.end.iter().flatten());
    v
}

// ---------------- chart ----------------
pub fn paint(p: &egui::Painter, ch: &Chart, x: &Trade, f: &Fact, tz: i64) {
    let Some(fc) = &x.fc else { return };
    let t0 = x.leg.t as f64;
    let p0 = x.leg.entry;
    let pt = |t: f64, v: f64| pos2(ch.x_of_t(t), ch.y_of_p(v));
    let fin = |q: Pos2| q.x.is_finite() && q.y.is_finite();
    // «момент прогноза»
    let xt = ch.x_of_t(t0);
    p.extend(egui::Shape::dashed_line(&[pos2(xt, ch.plot.top()), pos2(xt, ch.plot.bottom())], Stroke::new(1.2, WARN.gamma_multiply(0.8)), 4.0, 3.0));
    p.text(pos2(xt - 5.0, ch.plot.bottom() - 8.0), Align2::RIGHT_BOTTOM, format!("момент прогноза {}", fmt_dt(x.leg.t, tz)), FontId::proportional(11.5), WARN);
    // corridor «плохо … хорошо»: quads between neighbouring horizons, starting at (T, p0)
    let mut edge: Vec<(f64, f64, f64)> = vec![(t0, p0, p0)];
    for i in 0..fc.h.len() {
        if let (Some(a), Some(b)) = (ok(fc.lo.get(i)), ok(fc.hi.get(i))) {
            edge.push((t0 + fc.h[i] as f64, a.min(b), a.max(b)));
        }
    }
    for w in edge.windows(2) {
        let q = vec![pt(w[0].0, w[0].2), pt(w[1].0, w[1].2), pt(w[1].0, w[1].1), pt(w[0].0, w[0].1)];
        if q.iter().all(|z| fin(*z)) {
            p.add(egui::Shape::convex_polygon(q, C_FC.gamma_multiply(0.16), Stroke::NONE));
        }
    }
    let hi_line: Vec<Pos2> = edge.iter().map(|e| pt(e.0, e.2)).filter(|z| fin(*z)).collect();
    let lo_line: Vec<Pos2> = edge.iter().map(|e| pt(e.0, e.1)).filter(|z| fin(*z)).collect();
    p.add(egui::Shape::line(hi_line, Stroke::new(1.0, C_FC.gamma_multiply(0.55))));
    p.add(egui::Shape::line(lo_line, Stroke::new(1.0, C_FC.gamma_multiply(0.55))));
    // max up / max down inside the horizon: short ticks
    for i in 0..fc.h.len() {
        let xx = ch.x_of_t(t0 + fc.h[i] as f64);
        for (v, c, up) in [(ok(fc.up.get(i)), GREEN, true), (ok(fc.dn.get(i)), RED, false)] {
            if let Some(v) = v {
                let yy = ch.y_of_p(v);
                if xx.is_finite() && yy.is_finite() {
                    let d = if up { -1.0 } else { 1.0 };
                    p.line_segment([pos2(xx - 7.0, yy), pos2(xx + 7.0, yy)], Stroke::new(2.0, c.gamma_multiply(0.85)));
                    p.add(egui::Shape::convex_polygon(vec![pos2(xx, yy + 7.0 * d), pos2(xx - 4.0, yy + 1.5 * d), pos2(xx + 4.0, yy + 1.5 * d)], c.gamma_multiply(0.85), Stroke::NONE));
                }
            }
        }
    }
    // mean (thin dotted), «обычно» (thick with dots)
    if fc.mean.len() == fc.h.len() {
        let mut m = vec![pt(t0, p0)];
        for i in 0..fc.h.len() {
            if let Some(v) = ok(fc.mean.get(i)) {
                m.push(pt(t0 + fc.h[i] as f64, v));
            }
        }
        let m: Vec<Pos2> = m.into_iter().filter(|z| fin(*z)).collect();
        p.extend(egui::Shape::dashed_line(&m, Stroke::new(1.2, C_FC.gamma_multiply(0.8)), 3.0, 3.0));
    }
    let mut mid = vec![pt(t0, p0)];
    for i in 0..fc.h.len() {
        if let Some(v) = ok(fc.mid.get(i)) {
            mid.push(pt(t0 + fc.h[i] as f64, v));
        }
    }
    let mid: Vec<Pos2> = mid.into_iter().filter(|z| fin(*z)).collect();
    p.add(egui::Shape::line(mid.clone(), Stroke::new(2.6, C_FC)));
    for (k, q) in mid.iter().enumerate().skip(1) {
        p.circle_filled(*q, 3.6, C_FC);
        if let Some(h) = fc.h.get(k - 1) {
            p.text(pos2(q.x + 5.0, q.y - 4.0), Align2::LEFT_BOTTOM, h_short(*h), FontId::proportional(10.5), C_FC);
        }
    }
    // actual end price: hollow yellow circles
    for i in 0..fc.h.len() {
        if let Some(e) = f.end.get(i).copied().flatten() {
            let q = pt(t0 + fc.h[i] as f64, e);
            if fin(q) {
                p.circle_stroke(q, 5.0, Stroke::new(2.0, C_FACT));
            }
        }
    }
    // price at T
    let q0 = pt(t0, p0);
    if fin(q0) {
        p.circle_filled(q0, 4.0, WARN);
    }
}

// ---------------- info panel ----------------
pub fn strip(x: &Trade, f: &Fact, tz: i64) -> Vec<(String, String, Color32)> {
    let Some(fc) = &x.fc else { return vec![] };
    let mut a: Vec<(String, String, Color32)> = vec![];
    a.push(("Монета".into(), x.sym.clone(), TEXT));
    a.push(("Момент прогноза".into(), fmt_dt(x.leg.t, tz), C_ENTRY));
    a.push(("Цена в момент".into(), crate::razbor::g6(x.leg.entry), TEXT));
    let ch = |h: i64| hi_of(fc, h).and_then(|i| ok(fc.pu.get(i))).map(|v| format!("{:.0} %", v * 100.0)).unwrap_or_else(|| "—".into());
    a.push(("Шанс роста 4 ч / 24 ч".into(), format!("{} / {}", ch(14400), ch(86400)), TEXT));
    let (w, c) = side_word(fc);
    a.push(("Сторона по сети".into(), w.to_string(), c));
    if let Some(i) = hi_of(fc, 86400) {
        if let Some(m) = ok(fc.mid.get(i)) {
            a.push(("Обычно через 24 ч".into(), spct(pct(x.leg.entry, m)), C_FC));
        }
        if let Some(e) = f.end.get(i).copied().flatten() {
            let v = pct(x.leg.entry, e);
            a.push(("Факт через 24 ч".into(), spct(v), if v > 0.0 { GREEN } else if v < 0.0 { RED } else { TEXT }));
        }
    }
    let (k, n) = hits(fc, f);
    if n > 0 {
        a.push(("Факт в коридоре".into(), format!("{} из {}", k, n), if k * 10 >= n * 8 { GREEN } else { WARN }));
    }
    a
}

/// the table «Через | где будет цена плохо / обычно / хорошо / факт | максимум вверх | максимум вниз»
pub fn table(ui: &mut egui::Ui, x: &Trade, f: &Fact) {
    let Some(fc) = &x.fc else { return };
    let p0 = x.leg.entry;
    let g = crate::razbor::g6;
    let head = |ui: &mut egui::Ui, s: &str, c: Color32| {
        ui.label(RichText::new(s).font(bold(11.5)).color(c));
    };
    let cell = |ui: &mut egui::Ui, v: Option<f64>, c: Color32, strong: bool| {
        match v {
            Some(v) => {
                let t = format!("{}  {}", g(v), spct(pct(p0, v)));
                if strong {
                    ui.label(RichText::new(t).font(bold(13.5)).color(c));
                } else {
                    ui.label(RichText::new(t).size(13.5).color(c));
                }
            }
            None => {
                ui.label(RichText::new("—").size(13.5).color(FAINT));
            }
        }
    };
    ui.label(RichText::new("ГДЕ СЕТЬ ЖДЁТ ЦЕНУ И ЧТО БЫЛО НА ДЕЛЕ (цена и % от цены в момент прогноза)").font(bold(10.5)).color(FAINT));
    egui::Grid::new(("fc_tab", x.leg.t, &x.sym)).striped(true).spacing(vec2(16.0, 4.0)).show(ui, |ui| {
        head(ui, "ЧЕРЕЗ", FAINT);
        head(ui, "ПЛОХО", ACCENT);
        head(ui, "ОБЫЧНО", C_FC);
        head(ui, "ХОРОШО", ACCENT);
        head(ui, "ФАКТ", C_FACT);
        head(ui, "ШАНС РОСТА", FAINT);
        head(ui, "МАКС. ВВЕРХ: СЕТЬ", GREEN);
        head(ui, "ФАКТ", C_FACT);
        head(ui, "МАКС. ВНИЗ: СЕТЬ", RED);
        head(ui, "ФАКТ", C_FACT);
        ui.end_row();
        for i in 0..fc.h.len() {
            ui.label(RichText::new(h_name(fc.h[i])).size(13.0).color(MUTED));
            let (lo, hi) = (ok(fc.lo.get(i)), ok(fc.hi.get(i)));
            cell(ui, lo, TEXT, false);
            cell(ui, ok(fc.mid.get(i)), C_FC, true);
            cell(ui, hi, TEXT, false);
            let e = f.end.get(i).copied().flatten();
            let inside = match (e, lo, hi) {
                (Some(e), Some(a), Some(b)) => Some(e >= a.min(b) && e <= a.max(b)),
                _ => None,
            };
            let c = match inside { Some(true) => C_FACT, Some(false) => RED, None => FAINT };
            cell(ui, e, c, true);
            ui.label(RichText::new(ok(fc.pu.get(i)).map(|v| format!("{:.0} %", v * 100.0)).unwrap_or_else(|| "—".into())).size(13.5).color(TEXT));
            cell(ui, ok(fc.up.get(i)), GREEN, false);
            cell(ui, f.up.get(i).copied().flatten(), C_FACT, false);
            cell(ui, ok(fc.dn.get(i)), RED, false);
            cell(ui, f.dn.get(i).copied().flatten(), C_FACT, false);
            ui.end_row();
        }
    });
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 0.0;
        ui.label(RichText::new("Коридор «плохо … хорошо» на графике закрашен; по замыслу факт попадает в него 8 раз из 10. ").size(12.5).color(MUTED));
        ui.label(RichText::new("Жёлтый факт").size(12.5).color(C_FACT));
        ui.label(RichText::new(" = внутри коридора, ").size(12.5).color(MUTED));
        ui.label(RichText::new("красный").size(12.5).color(RED));
        ui.label(RichText::new(" = вне. Зелёные / красные метки на графике = максимум вверх / вниз по сети.").size(12.5).color(MUTED));
    });
}

// ---------------- version summary ----------------
#[derive(Default, Clone)]
pub struct Sum {
    pub n: usize,
    pub h: Vec<i64>,
    pub hit: Vec<(usize, usize)>,     // in corridor
    pub dir: Vec<(usize, usize)>,     // «обычно» on the right side of p0
    pub dir_pu: Vec<(usize, usize)>,  // chance of rise on the right side of 50 %
}

pub fn summary(rows: &[usize], t: &[Trade], facts: &dyn Fn(&Trade) -> Fact) -> Option<Sum> {
    let first = rows.iter().find_map(|&i| t[i].fc.as_ref())?;
    let h = first.h.clone();
    let m = h.len();
    let mut s = Sum { n: 0, h, hit: vec![(0, 0); m], dir: vec![(0, 0); m], dir_pu: vec![(0, 0); m] };
    for &i in rows {
        let x = &t[i];
        let Some(fc) = &x.fc else { continue };
        s.n += 1;
        let f = facts(x);
        for k in 0..m.min(fc.h.len()) {
            let Some(e) = f.end.get(k).copied().flatten() else { continue };
            if let (Some(a), Some(b)) = (ok(fc.lo.get(k)), ok(fc.hi.get(k))) {
                s.hit[k].1 += 1;
                if e >= a.min(b) && e <= a.max(b) {
                    s.hit[k].0 += 1;
                }
            }
            let real = e - x.leg.entry;
            if real == 0.0 {
                continue;
            }
            if let Some(mv) = ok(fc.mid.get(k)) {
                let d = mv - x.leg.entry;
                if d != 0.0 {
                    s.dir[k].1 += 1;
                    if (d > 0.0) == (real > 0.0) {
                        s.dir[k].0 += 1;
                    }
                }
            }
            if let Some(pu) = ok(fc.pu.get(k)) {
                if pu != 0.5 {
                    s.dir_pu[k].1 += 1;
                    if (pu > 0.5) == (real > 0.0) {
                        s.dir_pu[k].0 += 1;
                    }
                }
            }
        }
    }
    Some(s)
}

pub fn summary_cards(s: &Sum) -> Vec<(String, String, String, Color32)> {
    let pc = |a: (usize, usize)| if a.1 > 0 { format!("{:.0} %", a.0 as f64 * 100.0 / a.1 as f64) } else { "—".into() };
    let mut c = vec![("Прогнозов".to_string(), format!("{}", s.n), "моментов с прогнозом".to_string(), TEXT)];
    for (k, h) in s.h.iter().enumerate() {
        c.push((format!("Через {}", h_name(*h)), format!("{} в коридоре", pc(s.hit[k])), format!("сторона угадана {}", pc(s.dir_pu[k])), TEXT));
    }
    c.push(("Как читать".into(), "цель 80 %".into(), "сторона: шанс роста > 50 %".into(), MUTED));
    c
}

// ---------------- list columns ----------------
pub fn list_cols(t: &[Trade]) -> Vec<(String, Vec<(String, f64)>)> {
    if !t.iter().any(|x| x.fc.is_some()) {
        return vec![];
    }
    let i24 = |fc: &Fc| hi_of(fc, 86400);
    let mut out: Vec<(String, Vec<(String, f64)>)> = vec![];
    out.push((
        "Шанс роста 24ч".into(),
        t.iter().map(|x| x.fc.as_ref().and_then(|fc| i24(fc).and_then(|i| ok(fc.pu.get(i)))).map(|v| (format!("{:.0} %", v * 100.0), v - 0.5)).unwrap_or((String::new(), f64::NAN))).collect(),
    ));
    out.push((
        "Обычно 24ч".into(),
        t.iter().map(|x| x.fc.as_ref().and_then(|fc| i24(fc).and_then(|i| ok(fc.mid.get(i)))).map(|v| { let q = pct(x.leg.entry, v); (spct(q), q) }).unwrap_or((String::new(), f64::NAN))).collect(),
    ));
    out.push((
        "Факт 24ч".into(),
        t.iter().map(|x| x.fc.as_ref().and_then(|fc| i24(fc).and_then(|i| ok(fc.fact.get(i)))).map(|v| { let q = pct(x.leg.entry, v); (spct(q), q) }).unwrap_or((String::new(), f64::NAN))).collect(),
    ));
    out.push((
        "В коридоре".into(),
        t.iter().map(|x| {
            let Some(fc) = &x.fc else { return (String::new(), f64::NAN) };
            let f = fact(x, None);
            let (k, n) = hits(fc, &f);
            if n == 0 { (String::new(), f64::NAN) } else { (format!("{k} из {n}"), k as f64 / n as f64) }
        }).collect(),
    ));
    out
}
