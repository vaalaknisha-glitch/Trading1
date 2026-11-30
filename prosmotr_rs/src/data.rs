// Reading the viewer data: version lists (vers2.js, vers.js, d/*.meta.json),
// trade files d/<key>.js (TRD["key"]=[...]) and 5-minute candles k5/SYM/YYYYMM.js.
use serde_json::Value;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};

pub const TZ: i64 = 7200; // Ivan's PC time, UTC+2 (overridable in settings)

#[derive(Clone, Debug, Default)]
pub struct Version {
    pub key: String,
    pub title: String,
    pub desc: String,
    pub n: usize,
    pub group: String,
    pub listed: bool,
    /// when the version file d/<key>.js was last written (unix seconds), for «новые сверху»
    pub mt: u64,
    /// extra list columns from <key>.meta.json "cols": ["field", ...] or [["field", "title"], ...]
    pub cols: Vec<(String, String)>,
}

#[derive(Clone, Debug, Default)]
pub struct Leg {
    // one way of trading the signal (the trade itself or the random entry)
    pub t: i64,
    pub t_out: i64,
    pub entry: f64,
    pub stop: f64,
    pub t1: Option<f64>,
    pub take: f64,
    pub p: f64,
    pub why: String,
    pub tp: Vec<(i64, f64)>,
}

/// forecast made at moment t (price p0 = entry): prices at t + h[i]
#[derive(Clone, Debug, Default)]
pub struct Fc {
    pub h: Vec<i64>,
    pub mid: Vec<f64>,
    pub lo: Vec<f64>,
    pub hi: Vec<f64>,
    pub mean: Vec<f64>,
    pub up: Vec<f64>,
    pub up2: Vec<f64>,
    pub dn: Vec<f64>,
    pub dn2: Vec<f64>,
    pub pu: Vec<f64>,
    pub fact: Vec<f64>,
    pub fup: Vec<f64>,
    pub fdn: Vec<f64>,
}

fn parse_fc(o: &serde_json::Map<String, Value>) -> Option<Fc> {
    let Value::Object(c) = o.get("fc")? else { return None };
    let v = |k: &str| -> Vec<f64> { arr(c, k).iter().map(|x| f(x).unwrap_or(f64::NAN)).collect() };
    let h: Vec<i64> = arr(c, "h").iter().filter_map(f).map(|x| x as i64).collect();
    let fc = Fc { mid: v("mid"), lo: v("lo"), hi: v("hi"), mean: v("mean"), up: v("up"), up2: v("up2"), dn: v("dn"), dn2: v("dn2"), pu: v("pu"), fact: v("fact"), fup: v("fup"), fdn: v("fdn"), h };
    if fc.h.is_empty() || fc.mid.len() != fc.h.len() {
        return None;
    }
    Some(fc)
}

#[derive(Clone, Debug, Default)]
pub struct Trade {
    pub sym: String,
    pub typ: String,
    pub src: String,
    pub brk: Option<String>,
    pub side: i32,
    pub tn: Option<i64>,
    pub leg: Leg,
    pub q: Option<f64>,
    pub ph: Option<f64>,
    pub wh: Option<String>,
    pub en0: Option<f64>,
    pub p0: Option<f64>,
    pub ta: Option<i64>,
    pub nt: i64,
    pub dur: Option<f64>,
    pub hgt: Option<f64>,
    pub qv: Option<f64>,
    pub lines: Vec<[f64; 3]>,
    pub lv: Vec<f64>,
    pub kas: Vec<(i64, f64, i64, i32)>,
    pub zn: Vec<(f64, f64, Option<i64>)>,
    pub evl: Option<[f64; 4]>,
    pub cl: Option<f64>,
    pub tk: Vec<f64>,
    pub rnd: Option<Leg>,
    pub extra: Vec<(String, String)>,
    pub fx: Option<serde_json::Map<String, Value>>,
    /// network forecast event (no trade): lines forward from t, see razbor/prognoz
    pub fc: Option<Fc>,
    // derived
    pub etype: String,
    pub fig: String,
    pub brk_lbl: String,
    pub ym: i32,
}

pub fn ym_of(t: i64, tz: i64) -> i32 {
    let (y, m, _, _, _) = civil(t + tz);
    y * 100 + m as i32
}

// unix seconds -> (year, month, day, hour, minute)
pub fn civil(t: i64) -> (i32, u32, u32, u32, u32) {
    let days = t.div_euclid(86400);
    let secs = t.rem_euclid(86400);
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    (y as i32, m as u32, d as u32, (secs / 3600) as u32, ((secs % 3600) / 60) as u32)
}

pub fn days_from_civil(y: i32, m: u32, d: u32) -> i64 {
    let y = if m <= 2 { y - 1 } else { y } as i64;
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = (m as i64 + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d as i64 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}

pub fn fmt_dt(t: i64, tz: i64) -> String {
    let (y, m, d, h, mi) = civil(t + tz);
    format!("{:02}.{:02}.{:02} {:02}:{:02}", d, m, y % 100, h, mi)
}

pub const MONTHS: [&str; 12] = [
    "январь", "февраль", "март", "апрель", "май", "июнь", "июль", "август", "сентябрь", "октябрь",
    "ноябрь", "декабрь",
];
pub const MON_SHORT: [&str; 12] = [
    "янв", "фев", "мар", "апр", "май", "июн", "июл", "авг", "сен", "окт", "ноя", "дек",
];

pub fn month_name(ym: i32) -> String {
    format!("{} {}", MONTHS[((ym % 100) - 1).clamp(0, 11) as usize], ym / 100)
}

pub fn why_name(w: &str) -> String {
    match w {
        "trail" => "подтянутый стоп",
        "noreact" => "закрыта без движения",
        "stop" => "стоп",
        "half_be" => "половина, остаток в безубыток",
        "take" => "тейк",
        "time" => "по времени",
        "half_time" => "половина, остаток по времени",
        "part_be" => "часть, остаток в безубыток",
        "part_time" => "часть, остаток по времени",
        "be" => "безубыток",
        "" => "нет",
        other => other,
    }
    .to_string()
}

pub fn why_short(w: &str) -> String {
    why_name(w).split(',').next().unwrap_or("").to_string()
}

fn typ_name(t: &str) -> Option<&'static str> {
    Some(match t {
        "retest" => "ретест после пробоя",
        "border" => "от границы фигуры",
        "flag" => "пробой флага",
        "zone" => "от зоны",
        "trend" => "по тренду от линии",
        "conf" => "схождение уровня и линии",
        "bounce" => "от ровной стороны / линии",
        "false_" => "ложный пробой",
        "flip" => "переворот",
        _ => return None,
    })
}

// ---------- small JSON helpers ----------
fn f(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => s.trim().replace(',', ".").parse().ok(),
        Value::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
        _ => None,
    }
}
fn s(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}
fn fo(o: &serde_json::Map<String, Value>, k: &str) -> Option<f64> {
    o.get(k).and_then(f)
}
fn io(o: &serde_json::Map<String, Value>, k: &str) -> Option<i64> {
    fo(o, k).map(|x| x.round() as i64)
}
fn so(o: &serde_json::Map<String, Value>, k: &str) -> String {
    o.get(k).map(s).unwrap_or_default()
}
fn arr<'a>(o: &'a serde_json::Map<String, Value>, k: &str) -> &'a [Value] {
    match o.get(k) {
        Some(Value::Array(a)) => a.as_slice(),
        _ => &[],
    }
}

const KNOWN: &[&str] = &[
    "sym", "typ", "src", "brk", "side", "t", "tn", "t_out", "entry", "stop", "t1", "take", "p", "q",
    "why", "ph", "wh", "txh", "en0", "p0", "w0", "ta", "a", "nt", "dur", "hgt", "fb", "qv", "lines",
    "lv", "kas", "zn", "evl", "cl", "tp", "tk", "rnd", "anch", "after", "imp", "k", "fc",
];

fn parse_leg(o: &serde_json::Map<String, Value>) -> Leg {
    let tp = arr(o, "tp")
        .iter()
        .filter_map(|q| match q {
            Value::Array(a) if a.len() >= 2 => Some((f(&a[0])? as i64, f(&a[1])?)),
            _ => None,
        })
        .collect();
    let t = io(o, "t").unwrap_or(0);
    Leg {
        t,
        t_out: io(o, "t_out").unwrap_or(t),
        entry: fo(o, "entry").unwrap_or(0.0),
        stop: fo(o, "stop").unwrap_or(0.0),
        t1: fo(o, "t1"),
        take: fo(o, "take").unwrap_or(0.0),
        p: fo(o, "p").unwrap_or(0.0),
        why: so(o, "why"),
        tp,
    }
}

pub fn parse_trade(v: &Value, tz: i64) -> Option<Trade> {
    let o = v.as_object()?;
    let leg = parse_leg(o);
    let mut x = Trade {
        sym: norm_sym(&so(o, "sym")),
        typ: so(o, "typ"),
        src: so(o, "src"),
        brk: o.get("brk").filter(|b| !b.is_null()).map(s),
        side: fo(o, "side").map(|v| if v >= 0.0 { 1 } else { -1 }).unwrap_or(1),
        tn: io(o, "tn"),
        leg,
        q: fo(o, "q"),
        ph: fo(o, "ph"),
        wh: o.get("wh").filter(|b| !b.is_null()).map(s),
        en0: fo(o, "en0"),
        p0: fo(o, "p0"),
        ta: io(o, "ta"),
        nt: io(o, "nt").unwrap_or(0),
        dur: fo(o, "dur"),
        hgt: fo(o, "hgt"),
        qv: fo(o, "qv"),
        cl: fo(o, "cl"),
        fc: parse_fc(o),
        ..Default::default()
    };
    for l in arr(o, "lines") {
        if let Value::Array(a) = l {
            if a.len() >= 3 {
                if let (Some(a0), Some(a1), Some(a2)) = (f(&a[0]), f(&a[1]), f(&a[2])) {
                    x.lines.push([a0, a1, a2]);
                }
            }
        }
    }
    x.lv = arr(o, "lv").iter().filter_map(f).collect();
    for k in arr(o, "kas") {
        if let Value::Array(a) = k {
            if a.len() >= 2 {
                let t = f(&a[0]).unwrap_or(0.0) as i64;
                let p = f(&a[1]).unwrap_or(0.0);
                let n = a.get(2).and_then(f).unwrap_or(0.0) as i64;
                let sd = a.get(3).and_then(f).unwrap_or(1.0) as i32;
                x.kas.push((t, p, n, sd));
            }
        }
    }
    for z in arr(o, "zn") {
        if let Value::Array(a) = z {
            if a.len() >= 2 {
                if let (Some(a0), Some(a1)) = (f(&a[0]), f(&a[1])) {
                    x.zn.push((a0, a1, a.get(2).and_then(f).map(|v| v as i64)));
                }
            }
        }
    }
    if let Some(Value::Array(a)) = o.get("evl") {
        if a.len() >= 4 {
            let g: Vec<f64> = a.iter().take(4).map(|v| f(v).unwrap_or(0.0)).collect();
            x.evl = Some([g[0], g[1], g[2], g[3]]);
        }
    }
    x.tk = arr(o, "tk").iter().filter_map(f).collect();
    if let Some(Value::Object(m)) = o.get("fx") {
        x.fx = Some(m.clone());
    }
    if let Some(Value::Object(r)) = o.get("rnd") {
        x.rnd = Some(parse_leg(r));
    }
    for (k, v) in o.iter() {
        if KNOWN.contains(&k.as_str()) || v.is_null() || v.is_array() || v.is_object() {
            continue;
        }
        x.extra.push((k.clone(), s(v)));
    }
    // derived labels (same rules as the old HTML viewer)
    let t2 = if x.src.starts_with("false") {
        "false_".to_string()
    } else if x.src == "flip" {
        "flip".to_string()
    } else {
        x.typ.clone()
    };
    x.etype = typ_name(&t2).map(|s| s.to_string()).unwrap_or_else(|| x.typ.clone());
    x.fig = if x.brk.is_some() {
        x.src.clone()
    } else {
        x.src
            .replace("false:", "ложный пробой: ")
            .replace("small:", "")
            .replace("brk:big", "падающий канал под уровнем")
            .replace("big:", "")
            .replace("level", "уровень")
            .replace("flip", "переворот")
            .replace("zone", "зона")
    };
    x.brk_lbl = match &x.brk {
        Some(b) => b.clone(),
        None => (if x.side == 1 { "вверх" } else { "вниз" }).to_string(),
    };
    x.ym = ym_of(x.leg.t, tz);
    Some(x)
}

// ---------- JS file helpers ----------
// "var NAME=" assignments inside a .js file -> map NAME -> JSON value
fn js_vars(text: &str) -> HashMap<String, Value> {
    let mut out = HashMap::new();
    let mut idx = Vec::new();
    let b = text.as_bytes();
    let mut i = 0;
    while let Some(p) = text[i..].find("var ") {
        let st = i + p;
        let rest = &text[st + 4..];
        let name_len = rest.bytes().take_while(|c| c.is_ascii_alphanumeric() || *c == b'_').count();
        if name_len > 0 && rest.as_bytes().get(name_len) == Some(&b'=') && (st == 0 || matches!(b[st - 1], b'\n' | b';' | b' ' | b'\r')) {
            idx.push((st, rest[..name_len].to_string(), st + 4 + name_len + 1));
        }
        i = st + 4;
    }
    for (n, (_, name, vs)) in idx.iter().enumerate() {
        let end = if n + 1 < idx.len() { idx[n + 1].0 } else { text.len() };
        let body = text[*vs..end].trim().trim_end_matches(';').trim();
        if let Ok(v) = serde_json::from_str::<Value>(body) {
            out.insert(name.clone(), v);
        } else {
            // stream parse: take the first JSON value
            let mut de = serde_json::Deserializer::from_str(body).into_iter::<Value>();
            if let Some(Ok(v)) = de.next() {
                out.insert(name.clone(), v);
            }
        }
    }
    out
}

pub fn group_of(key: &str, title: &str) -> String {
    let k = key.to_lowercase();
    let t = title.to_lowercase();
    if k.starts_with("kanal_m1") || t.starts_with("наклонки") {
        "Наклонки (минутки)".into()
    } else if k.starts_with("kanal") {
        "Канал".into()
    } else if k.starts_with("nn") || t.contains("нейросет") {
        "Нейросеть".into()
    } else if k.starts_with("v61") || k.starts_with("v56") {
        "Треугольник".into()
    } else {
        "Фигуры (старые версии)".into()
    }
}

pub const GROUP_ORDER: &[&str] = &[
    "Наклонки (минутки)",
    "Канал",
    "Треугольник",
    "Нейросеть",
    "Фигуры (старые версии)",
];

pub struct Catalog {
    pub versions: Vec<Version>,
    pub qv: HashMap<String, f64>,
    pub stamp: u64,
}

fn mtime(p: &Path) -> u64 {
    std::fs::metadata(p)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

// cheap fingerprint of the data folder: list files + mtimes of version lists
pub fn catalog_stamp(root: &Path) -> u64 {
    let mut h: u64 = 1469598103934665603;
    let mut mix = |x: u64| {
        h ^= x;
        h = h.wrapping_mul(1099511628211);
    };
    mix(mtime(&root.join("vers2.js")));
    mix(mtime(&root.join("vers.js")));
    mix(mtime(&root.join("d")));
    if let Ok(rd) = std::fs::read_dir(root.join("d")) {
        let mut n = 0u64;
        for e in rd.flatten() {
            n += 1;
            if let Ok(m) = e.metadata() {
                mix(m.len());
            }
        }
        mix(n);
    }
    h
}

pub fn load_catalog(root: &Path) -> Catalog {
    let mut versions: Vec<Version> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut qv = HashMap::new();
    for (file, var) in [("vers2.js", "VERS2"), ("vers.js", "VERS")] {
        let Ok(text) = std::fs::read_to_string(root.join(file)) else { continue };
        let vars = js_vars(&text);
        if let Some(Value::Object(q)) = vars.get("QV") {
            for (k, v) in q {
                if let Some(x) = f(v) {
                    qv.insert(k.clone(), x);
                }
            }
        }
        if let Some(Value::Array(a)) = vars.get(var) {
            for v in a {
                let Some(o) = v.as_object() else { continue };
                let key = so(o, "k");
                if key.is_empty() || seen.contains(&key) {
                    continue;
                }
                let title = so(o, "t");
                let g = so(o, "g");
                seen.insert(key.clone());
                let mt = version_file(root, &key).map(|p| mtime(&p)).unwrap_or(0);
                versions.push(Version {
                    mt,
                    group: if g.is_empty() { group_of(&key, &title) } else { g },
                    title: if title.is_empty() { key.clone() } else { title },
                    desc: so(o, "d"),
                    n: io(o, "n").unwrap_or(0).max(0) as usize,
                    cols: meta_cols(o),
                    key,
                    listed: true,
                });
            }
        }
    }
    // files dropped into d/ without a list entry: show them too (optional <key>.meta.json)
    let d = root.join("d");
    let mut files: Vec<String> = std::fs::read_dir(&d)
        .map(|rd| {
            rd.flatten()
                .filter_map(|e| e.file_name().into_string().ok())
                .filter(|n| n.ends_with(".js") || n.ends_with(".json"))
                .filter(|n| !n.ends_with(".meta.json"))
                .collect()
        })
        .unwrap_or_default();
    files.sort();
    let keys: HashSet<String> = files
        .iter()
        .map(|n| n.trim_end_matches(".js").trim_end_matches(".json").to_string())
        .collect();
    for n in &files {
        let key = n.trim_end_matches(".js").trim_end_matches(".json").to_string();
        if seen.contains(&key) {
            continue;
        }
        // month pieces "<base>_YYYYMM__all" of a whole version are hidden: one version = one row
        if let Some(pos) = key.rfind("__all") {
            let head = &key[..pos];
            if head.len() > 7 {
                let (b, m) = head.split_at(head.len() - 7);
                if m.starts_with('_') && m[1..].chars().all(|c| c.is_ascii_digit()) {
                    let whole = format!("{}__all", b);
                    if keys.contains(&whole) || seen.contains(&whole) {
                        continue;
                    }
                }
            }
        }
        let mut v = Version {
            key: key.clone(),
            title: key.clone(),
            group: group_of(&key, &key),
            listed: false,
            mt: mtime(&d.join(n)),
            ..Default::default()
        };
        if let Ok(t) = std::fs::read_to_string(d.join(format!("{key}.meta.json"))) {
            if let Ok(Value::Object(o)) = serde_json::from_str::<Value>(&t) {
                let t2 = so(&o, "t");
                if !t2.is_empty() {
                    v.title = t2;
                }
                v.desc = so(&o, "d");
                let g = so(&o, "g");
                v.group = if g.is_empty() { group_of(&key, &v.title) } else { g };
                v.n = io(&o, "n").unwrap_or(0).max(0) as usize;
                v.cols = meta_cols(&o);
            }
        }
        seen.insert(key);
        versions.push(v);
    }
    Catalog { versions, qv, stamp: catalog_stamp(root) }
}

fn meta_cols(o: &serde_json::Map<String, Value>) -> Vec<(String, String)> {
    arr(o, "cols")
        .iter()
        .filter_map(|c| match c {
            Value::String(k) => Some((k.clone(), k.clone())),
            Value::Array(a) if !a.is_empty() => {
                let k = a[0].as_str()?.to_string();
                let t = a.get(1).and_then(|v| v.as_str()).map(|t| t.to_string()).unwrap_or_else(|| k.clone());
                Some((k, t))
            }
            _ => None,
        })
        .collect()
}

/// candles live in k5\<COIN> without the quote: «SOLUSDT» from some threads = «SOL»
pub fn norm_sym(s: &str) -> String {
    let u = s.trim().to_uppercase();
    match u.strip_suffix("USDT") {
        Some(b) if !b.is_empty() => b.to_string(),
        _ => u,
    }
}

pub fn version_file(root: &Path, key: &str) -> Option<PathBuf> {
    for ext in ["js", "json"] {
        let p = root.join("d").join(format!("{key}.{ext}"));
        if p.exists() {
            return Some(p);
        }
    }
    None
}

pub fn load_trades(root: &Path, key: &str, tz: i64) -> Result<Vec<Trade>, String> {
    let p = version_file(root, key).ok_or_else(|| format!("нет файла d\\{key}.js"))?;
    let text = std::fs::read_to_string(&p).map_err(|e| format!("не читается {}: {e}", p.display()))?;
    let body = match text.find('=') {
        Some(i) if text.trim_start().starts_with("TRD") => &text[i + 1..],
        _ => text.as_str(),
    };
    let body = body.trim().trim_end_matches(';').trim();
    let v: Value = serde_json::from_str(body).or_else(|_| {
        let mut de = serde_json::Deserializer::from_str(body).into_iter::<Value>();
        de.next().unwrap_or(Ok(Value::Null))
    }).map_err(|e| format!("ошибка в файле {}: {e}", p.display()))?;
    let a = match v {
        Value::Array(a) => a,
        Value::Object(mut o) => match o.remove("trades") {
            Some(Value::Array(a)) => a,
            _ => return Err("в файле нет списка сделок".into()),
        },
        _ => return Err("в файле нет списка сделок".into()),
    };
    Ok(a.iter().filter_map(|v| parse_trade(v, tz)).collect())
}

// ---------- candles ----------
#[derive(Clone, Copy, Debug, Default)]
pub struct Bar {
    pub t: i64,
    pub o: f64,
    pub h: f64,
    pub l: f64,
    pub c: f64,
    pub v: f64,
}

// K5("ADA",202611,{t0:..,s:..,v:..,g:[[i,dt],..],d:[dc,do,dh,dl,vol,...]})
pub fn parse_k5(text: &str) -> Option<Vec<Bar>> {
    let a = text.find('{')?;
    let b = text.rfind('}')?;
    let mut body = text[a..=b].to_string();
    for k in ["t0", "s", "v", "g", "d"] {
        body = body.replace(&format!("{{{k}:"), &format!("{{\"{k}\":"));
        body = body.replace(&format!(",{k}:"), &format!(",\"{k}\":"));
    }
    let v: Value = serde_json::from_str(&body).ok()?;
    let o = v.as_object()?;
    let t0 = fo(o, "t0")? as i64;
    let sc = fo(o, "s").unwrap_or(1.0);
    let vs = fo(o, "v").unwrap_or(1.0);
    let d: Vec<f64> = arr(o, "d").iter().map(|x| f(x).unwrap_or(0.0)).collect();
    let g: Vec<(usize, i64)> = arr(o, "g")
        .iter()
        .filter_map(|q| match q {
            Value::Array(a) if a.len() >= 2 => Some((f(&a[0])? as usize, f(&a[1])? as i64)),
            _ => None,
        })
        .collect();
    let n = d.len() / 5;
    let mut out = Vec::with_capacity(n);
    let (mut t, mut c, mut gi) = (t0, 0.0f64, 0usize);
    let r = |x: f64| -> f64 {
        let y = x * sc;
        if y == 0.0 {
            return 0.0;
        }
        let m = 10f64.powi(9 - y.abs().log10().floor() as i32);
        (y * m).round() / m
    };
    for i in 0..n {
        if i > 0 {
            if gi < g.len() && g[gi].0 == i {
                t += g[gi].1;
                gi += 1;
            } else {
                t += 300;
            }
        }
        let j = i * 5;
        c += d[j];
        let op = c + d[j + 1];
        let hi = op.max(c) + d[j + 2];
        let lo = op.min(c) - d[j + 3];
        out.push(Bar { t, o: r(op), h: r(hi), l: r(lo), c: r(c), v: d[j + 4] * vs });
    }
    Some(out)
}

pub fn load_symbol(root: &Path, sym: &str) -> Vec<Bar> {
    let dir = root.join("k5").join(sym);
    let mut months: Vec<(i32, PathBuf)> = std::fs::read_dir(&dir)
        .map(|rd| {
            rd.flatten()
                .filter_map(|e| {
                    let n = e.file_name().into_string().ok()?;
                    let m: i32 = n.strip_suffix(".js")?.parse().ok()?;
                    Some((m, e.path()))
                })
                .collect()
        })
        .unwrap_or_default();
    months.sort();
    let mut all: BTreeMap<i64, Bar> = BTreeMap::new();
    let mut out: Vec<Bar> = Vec::new();
    let mut sorted = true;
    for (_, p) in months {
        if let Ok(t) = std::fs::read_to_string(&p) {
            if let Some(b) = parse_k5(&t) {
                if let (Some(l), Some(f0)) = (out.last(), b.first()) {
                    if f0.t <= l.t {
                        sorted = false;
                    }
                }
                out.extend(b);
            }
        }
    }
    if !sorted {
        for b in out.drain(..) {
            all.insert(b.t, b);
        }
        out = all.into_values().collect();
    }
    out
}

pub fn aggregate(src: &[Bar], tf: i64) -> Vec<Bar> {
    if tf <= 300 {
        return src.to_vec();
    }
    let mut out: Vec<Bar> = Vec::with_capacity(src.len() / (tf / 300) as usize + 2);
    let mut cur = i64::MIN;
    // weeks start on Monday (unix epoch was a Thursday)
    let off = if tf == 604800 { 3 * 86400 } else { 0 };
    for b in src {
        let q = (b.t + off).div_euclid(tf) * tf - off;
        if q != cur {
            cur = q;
            out.push(Bar { t: q, ..*b });
        } else {
            let a = out.last_mut().unwrap();
            if b.h > a.h {
                a.h = b.h;
            }
            if b.l < a.l {
                a.l = b.l;
            }
            a.c = b.c;
            a.v += b.v;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn civil_roundtrip() {
        let t = 1793484000i64;
        let (y, m, d, h, mi) = civil(t);
        assert_eq!(days_from_civil(y, m, d) * 86400 + (h * 3600 + mi * 60) as i64, t);
    }
}
