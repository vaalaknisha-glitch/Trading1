// Readable text of a trade (Ivan 30.11 «текст сжатый, неудобно читать»):
// the long «Сигнал» is cut into one sentence per line, the network forecast (fields «01 …» … «11 …»)
// is shown as a table «Сеть предполагает | На деле», «Все поля» = name | full value grid,
// and extra list columns (meta "cols" or the network forecast automatically).
use crate::data::Trade;
use crate::theme::*;
use egui::{vec2, Color32, FontFamily, FontId, RichText};

fn bold(sz: f32) -> FontId {
    FontId::new(sz, FontFamily::Name("bold".into()))
}

pub const TXT: f32 = 14.0; // main reading size of the analysis text

/// numbers inside a text: "+0.18 / -0.16 / −1.09 x1.06" -> [0.18, -0.16, -1.09, 1.06]
pub fn nums(s: &str) -> Vec<f64> {
    let s = s.replace('−', "-").replace(',', ".");
    let b: Vec<char> = s.chars().collect();
    let mut out = vec![];
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        let start_num = c.is_ascii_digit() || ((c == '-' || c == '+') && i + 1 < b.len() && b[i + 1].is_ascii_digit());
        if start_num {
            let mut j = i + 1;
            while j < b.len() && (b[j].is_ascii_digit() || (b[j] == '.' && j + 1 < b.len() && b[j + 1].is_ascii_digit())) {
                j += 1;
            }
            let t: String = b[i..j].iter().collect();
            if let Ok(v) = t.parse::<f64>() {
                out.push(v);
            }
            i = j;
        } else {
            i += 1;
        }
    }
    out
}

/// "+0.18 / +0.41 / +1.09" -> ["+0.18", "+0.41", "+1.09"] (minus shown as «−»)
pub fn parts(s: &str) -> Vec<String> {
    s.split('/').map(|p| p.trim().replace('-', "−")).filter(|p| !p.is_empty()).collect()
}

/// a field of the network forecast by its number: «03» finds «03 Сеть: перевес 24ч, %» (or a bare «03»)
pub fn nf<'a>(x: &'a Trade, n: &str) -> Option<&'a str> {
    x.extra
        .iter()
        .find(|(k, _)| k == n || (k.starts_with(n) && k[n.len()..].starts_with(' ')))
        .map(|(_, v)| v.as_str())
}

pub fn has_nn(x: &Trade) -> bool {
    nf(x, "01").is_some() || nf(x, "11").is_some()
}

fn num_col(s: &str) -> Color32 {
    match nums(s).first() {
        Some(v) if *v > 0.0 => GREEN,
        Some(v) if *v < 0.0 => RED,
        _ => TEXT,
    }
}

/// the long «Сигнал» text -> one sentence per line
pub fn sentences(s: &str) -> Vec<String> {
    let mut out = vec![];
    for para in s.split('\n') {
        let ch: Vec<char> = para.chars().collect();
        let mut cur = String::new();
        let mut i = 0;
        while i < ch.len() {
            cur.push(ch[i]);
            if (ch[i] == '.' || ch[i] == '!' || ch[i] == '?') && i + 2 < ch.len() && ch[i + 1] == ' ' {
                let n = ch[i + 2];
                if n.is_uppercase() || n == '«' || n == '(' {
                    let t = cur.trim().to_string();
                    if !t.is_empty() {
                        out.push(t);
                    }
                    cur.clear();
                    i += 2;
                    continue;
                }
            }
            i += 1;
        }
        let t = cur.trim().to_string();
        if !t.is_empty() {
            out.push(t);
        }
    }
    out
}

/// one sentence: a leading label «ПРОГНОЗ СЕТИ 24ч:» / «Выход:» in bold colour, the rest plain
fn sentence_line(ui: &mut egui::Ui, s: &str) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 0.0;
        let lbl_end = s.find(':').filter(|p| s[..*p].chars().count() <= 28);
        ui.label(RichText::new("•  ").size(TXT).color(FAINT));
        match lbl_end {
            Some(p) => {
                let head = &s[..p + 1];
                let up = head.chars().filter(|c| c.is_alphabetic()).all(|c| c.is_uppercase() || !c.is_alphabetic()) || head.contains("ДЕЛЕ");
                let c = if head.contains("НА ДЕЛЕ") { WARN } else if up { ACCENT } else { MUTED };
                ui.label(RichText::new(head).font(bold(TXT)).color(c));
                ui.label(RichText::new(&s[p + 1..]).size(TXT).color(TEXT));
            }
            None => {
                ui.label(RichText::new(s).size(TXT).color(TEXT));
            }
        }
    });
}

pub fn signal_block(ui: &mut egui::Ui, s: &str) {
    ui.vertical(|ui| {
        ui.spacing_mut().item_spacing.y = 3.0;
        ui.label(RichText::new("СИГНАЛ И РАЗБОР").font(bold(10.5)).color(FAINT));
        for l in sentences(s) {
            sentence_line(ui, &l);
        }
    });
}

fn cell(ui: &mut egui::Ui, s: &str, c: Color32) {
    ui.label(RichText::new(s).size(TXT).color(c));
}
fn head(ui: &mut egui::Ui, s: &str, c: Color32) -> egui::Response {
    ui.label(RichText::new(s).font(bold(11.5)).color(c))
}
fn name(ui: &mut egui::Ui, s: &str) {
    ui.label(RichText::new(s).size(13.0).color(MUTED));
}

/// which forecast number the trade's stop / take came from: «= большое падение» etc.
fn origin(pct: f64, x: &Trade) -> Option<String> {
    let names = [("06", ["малый рост", "обычный рост", "большой рост"]), ("07", ["малое падение", "обычное падение", "большое падение"])];
    let mut best: Option<(f64, String)> = None;
    for (n, nm) in names {
        if let Some(v) = nf(x, n) {
            for (i, a) in nums(v).iter().enumerate().take(3) {
                let d = (a.abs() - pct).abs();
                if best.as_ref().map(|b| d < b.0).unwrap_or(true) {
                    best = Some((d, nm[i].to_string()));
                }
            }
        }
    }
    best.filter(|b| b.0 <= 0.015 + pct * 0.01).map(|b| b.1)
}

/// table «Сеть предполагает | На деле» from the fields 01–11
pub fn nn_table(ui: &mut egui::Ui, x: &Trade, stop_pct: f64, take_pct: f64) {
    ui.vertical(|ui| {
        ui.spacing_mut().item_spacing.y = 3.0;
        ui.label(RichText::new("ПРОГНОЗ СЕТИ И ЧТО БЫЛО НА ДЕЛЕ, %").font(bold(10.5)).color(FAINT));
        let fact = nf(x, "11").map(parts).unwrap_or_default();
        let fg = |i: usize| fact.get(i).cloned();
        let q = nf(x, "06").is_some() || nf(x, "07").is_some();
        egui::Grid::new(("nn_tab", x.leg.t, &x.sym)).striped(true).spacing(vec2(16.0, 4.0)).min_col_width(46.0).show(ui, |ui| {
            head(ui, "", FAINT);
            head(ui, "СЕТЬ 1 ч", ACCENT);
            head(ui, "4 ч", ACCENT);
            head(ui, "24 ч", ACCENT);
            if q {
                head(ui, "24 ч МАЛЫЙ", ACCENT).on_hover_text("Разброс прогноза за 24 ч: малый / обычный (медиана) / большой (90 %)");
                head(ui, "ОБЫЧНЫЙ", ACCENT);
                head(ui, "БОЛЬШОЙ", ACCENT);
            }
            head(ui, "НА ДЕЛЕ 24 ч", WARN);
            ui.end_row();
            let row = |ui: &mut egui::Ui, nm: &str, f: Option<&str>, qn: Option<&str>, real: Option<String>, real_nm: &str| {
                name(ui, nm);
                let p = f.map(parts).unwrap_or_default();
                for i in 0..3 {
                    let v = p.get(i).cloned().unwrap_or_else(|| "—".into());
                    let c = if p.is_empty() { FAINT } else { num_col(&v) };
                    cell(ui, if p.is_empty() { "" } else { &v }, c);
                }
                if q {
                    let p = qn.map(parts).unwrap_or_default();
                    for i in 0..3 {
                        let v = p.get(i).cloned().unwrap_or_default();
                        let c = num_col(&v);
                        cell(ui, &v, c);
                    }
                }
                match real {
                    Some(r) => {
                        let c = num_col(&r);
                        let _ = real_nm;
                        ui.label(RichText::new(r).font(bold(TXT)).color(c));
                    }
                    None => cell(ui, "—", FAINT),
                }
                ui.end_row();
            };
            row(ui, "Рост", nf(x, "01"), nf(x, "06"), fg(0), "макс. рост");
            row(ui, "Падение", nf(x, "02"), nf(x, "07"), fg(1), "макс. падение");
            if nf(x, "09").is_some() || nf(x, "10").is_some() {
                row(ui, "Сильнее BTC", nf(x, "09"), None, nf(x, "10").map(|s| s.trim().replace('-', "−")), "");
            }
            if let Some(c) = fg(2) {
                row(ui, "Закрытие", None, None, Some(c), "закрытие");
            }
        });
        // signal strength + where stop / take came from: one wrapped line
        ui.add_space(2.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 0.0;
            let kv = |ui: &mut egui::Ui, k: &str, v: &str, c: Color32, last: bool| {
                ui.label(RichText::new(format!("{k} ")).size(13.0).color(MUTED));
                ui.label(RichText::new(v).font(bold(TXT)).color(c));
                if !last {
                    ui.label(RichText::new("   ·   ").size(13.0).color(FAINT));
                }
            };
            if let Some(v) = nf(x, "03") {
                kv(ui, "Перевес 24 ч", &v.replace('-', "−"), num_col(v), false);
            }
            if let Some(v) = nf(x, "04") {
                kv(ui, "порог", v, TEXT, false);
            }
            if let Some(v) = nf(x, "05") {
                kv(ui, "сила", v, TEXT, true);
            }
        });
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 0.0;
            ui.label(RichText::new("Стоп ").size(13.0).color(MUTED));
            ui.label(RichText::new(format!("{:.2} %", stop_pct)).font(bold(TXT)).color(C_STOP));
            if let Some(o) = origin(stop_pct, x) {
                ui.label(RichText::new(format!(" = {o} из прогноза")).size(13.0).color(MUTED));
            }
            ui.label(RichText::new("   ·   ").size(13.0).color(FAINT));
            ui.label(RichText::new("Тейк ").size(13.0).color(MUTED));
            ui.label(RichText::new(format!("{:.2} %", take_pct)).font(bold(TXT)).color(C_TAKE));
            if let Some(o) = origin(take_pct, x) {
                ui.label(RichText::new(format!(" = {o} из прогноза")).size(13.0).color(MUTED));
            }
        });
        // «что будет первым»
        if let Some(v) = nf(x, "08") {
            ui.add_space(2.0);
            egui::Grid::new(("nn_first", x.leg.t, &x.sym)).striped(true).spacing(vec2(16.0, 4.0)).min_col_width(46.0).show(ui, |ui| {
                head(ui, "ЧТО ПЕРВЫМ ЗА 24 ч", FAINT);
                head(ui, "РОСТ", GREEN);
                head(ui, "ПАДЕНИЕ", RED);
                head(ui, "НИ ТО НИ ДРУГОЕ", MUTED);
                ui.end_row();
                for seg in v.split(';') {
                    let seg = seg.trim();
                    if seg.is_empty() {
                        continue;
                    }
                    let (lvl, rest) = seg.split_once(':').unwrap_or((seg, ""));
                    name(ui, &format!("ход {}", lvl.trim()));
                    let ps: Vec<&str> = rest.split(',').collect();
                    if ps.len() >= 3 {
                        for p in ps.iter().take(3) {
                            let n = nums(p).last().map(|v| format!("{:.0} %", v)).unwrap_or_else(|| p.trim().to_string());
                            cell(ui, &n, TEXT);
                        }
                    } else {
                        cell(ui, rest.trim(), TEXT);
                    }
                    ui.end_row();
                }
            });
        }
    });
}

/// «Все поля»: name | full value (long values split at «;» onto own lines), no cutting
pub fn all_fields(ui: &mut egui::Ui, rows: &[(String, String)]) {
    let w = ui.available_width();
    let two = w > 1250.0 && rows.len() > 6;
    let half = if two { (rows.len() + 1) / 2 } else { rows.len() };
    let colw = if two { (w / 2.0 - 30.0).max(300.0) } else { w - 20.0 };
    let grid = |ui: &mut egui::Ui, id: &str, part: &[(String, String)]| {
        ui.vertical(|ui| {
            ui.set_max_width(colw);
            egui::Grid::new(id).striped(true).spacing(vec2(16.0, 5.0)).max_col_width(colw * 0.56).show(ui, |ui| {
                for (k, v) in part {
                    let k = match k.as_str() {
                        "R" => "R (итог в стопах: результат / стоп)".to_string(),
                        "exam" => "Экзамен (1 = сделка из экзамена)".to_string(),
                        _ => k.clone(),
                    };
                    ui.vertical(|ui| {
                        ui.set_max_width(colw * 0.42);
                        ui.add(egui::Label::new(RichText::new(k).size(13.0).color(MUTED)).wrap());
                    });
                    ui.vertical(|ui| {
                        ui.set_max_width(colw * 0.55);
                        ui.spacing_mut().item_spacing.y = 1.0;
                        for l in v.split(';').map(|l| l.trim()).filter(|l| !l.is_empty()) {
                            ui.add(egui::Label::new(RichText::new(l).size(TXT).color(TEXT)).wrap());
                        }
                    });
                    ui.end_row();
                }
            });
        });
    };
    ui.horizontal_top(|ui| {
        grid(ui, "allf_a", &rows[..half]);
        if two {
            ui.add_space(20.0);
            grid(ui, "allf_b", &rows[half..]);
        }
    });
}

/// extra list columns: (title, per-trade (text, sort value))
pub fn list_cols(t: &[Trade], meta: &[(String, String)]) -> Vec<(String, Vec<(String, f64)>)> {
    let sortv = |s: &str| nums(s).first().copied().unwrap_or(f64::NAN);
    let mut out: Vec<(String, Vec<(String, f64)>)> = vec![];
    if !meta.is_empty() {
        for (k, title) in meta {
            let col: Vec<(String, f64)> = t
                .iter()
                .map(|x| {
                    let v = x.extra.iter().find(|(kk, _)| kk == k || (kk.starts_with(k.as_str()) && kk[k.len()..].starts_with(' '))).map(|e| e.1.clone()).unwrap_or_default();
                    let sv = sortv(&v);
                    (v.replace('-', "−"), sv)
                })
                .collect();
            out.push((title.clone(), col));
        }
        return out;
    }
    if !t.iter().any(has_nn) {
        return out;
    }
    let pick = |x: &Trade, n: &str, i: usize| nf(x, n).map(nums).and_then(|v| v.get(i).copied());
    let f2 = |v: Option<f64>| v.map(|v| if v > 0.0 { format!("+{:.2}", v) } else { format!("{:.2}", v).replace('-', "−") }).unwrap_or_default();
    let mut add = |title: &str, f: &dyn Fn(&Trade) -> (String, f64)| {
        let col: Vec<(String, f64)> = t.iter().map(f).collect();
        if col.iter().any(|c| !c.0.is_empty()) {
            out.push((title.to_string(), col));
        }
    };
    add("Прогноз 24ч", &|x| {
        let (r, d) = (pick(x, "01", 2), pick(x, "02", 2));
        if r.is_none() && d.is_none() {
            return (String::new(), f64::NAN);
        }
        (format!("{} / {}", f2(r), f2(d)), pick(x, "03", 0).unwrap_or(f64::NAN))
    });
    add("Факт 24ч", &|x| {
        let (r, d) = (pick(x, "11", 0), pick(x, "11", 1));
        if r.is_none() && d.is_none() {
            return (String::new(), f64::NAN);
        }
        (format!("{} / {}", f2(r), f2(d)), r.unwrap_or(f64::NAN))
    });
    add("Закр. 24ч", &|x| {
        let c = pick(x, "11", 2);
        (f2(c), c.unwrap_or(f64::NAN))
    });
    add("BTC± прогн.", &|x| {
        let c = pick(x, "09", 2);
        (f2(c), c.unwrap_or(f64::NAN))
    });
    add("BTC± факт", &|x| {
        let c = pick(x, "10", 0);
        (f2(c), c.unwrap_or(f64::NAN))
    });
    out
}

/// price with ~6 significant digits (0,005259 / 78216.0)
pub fn g6(x: f64) -> String {
    if x == 0.0 || !x.is_finite() {
        return "0".into();
    }
    let d = (5 - x.abs().log10().floor() as i32).clamp(0, 10) as usize;
    let s = format!("{:.*}", d, x);
    if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        s
    }
}
