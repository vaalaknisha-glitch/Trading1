use crate::chart::{axis_label, tf_name, Chart, AXIS_H, AXIS_W, TFS};
use crate::data::*;
use crate::draw::{Ctx, Editor, Store, Tool, PALETTE};
use crate::theme::*;
use egui::{pos2, vec2, Align, Align2, Color32, FontFamily, FontId, Layout, Pos2, Rect, RichText, Sense, Stroke};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;
use std::time::Instant;

#[derive(Serialize, Deserialize, Clone)]
#[serde(default)]
pub struct Settings {
    pub data_dir: String,
    pub margin: f64,
    pub leverage: f64,
    pub tz_hours: i64,
    pub last_version: String,
    pub tf: i64,
    pub volume: bool,
    pub vwma: bool,
    pub supertrend: bool,
    pub ma: bool,
    pub magnet: bool,
    pub show_left: bool,
    pub show_right: bool,
    #[serde(default)]
    pub ui_v: u32,
    #[serde(default = "yes")]
    pub show_fx: bool,
    #[serde(default = "one")]
    pub info_tab: u8,
    #[serde(default = "yes")]
    pub ly_trade: bool,
    #[serde(default = "yes")]
    pub ly_fig: bool,
    #[serde(default = "yes")]
    pub ly_fx: bool,
    #[serde(default = "yes")]
    pub ly_hz: bool,
    /// order of strategies and versions: 0 = newest first, 1 = oldest first, 2 = by name
    #[serde(default)]
    pub sort_mode: u8,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            data_dir: String::new(),
            margin: 100.0,
            leverage: 10.0,
            tz_hours: 2,
            last_version: String::new(),
            tf: 900,
            volume: true,
            vwma: false,
            supertrend: false,
            ma: false,
            magnet: true,
            show_left: false,
            show_right: false,
            ui_v: 2,
            show_fx: true,
            info_tab: 1,
            ly_trade: true,
            ly_fig: true,
            ly_fx: true,
            ly_hz: true,
            sort_mode: 0,
        }
    }
}

#[derive(Default, Clone, PartialEq)]
struct Filters {
    sym: Option<String>,
    etype: Option<String>,
    fig: Option<String>,
    brk: Option<String>,
    month: Option<String>,
    side: Option<String>,
    result: Option<String>,
    qv: Option<String>,
    nt: Option<String>,
    period: Option<String>,
    order: Option<String>,
}

#[derive(Default)]
struct Stats {
    n: usize,
    per_day: f64,
    mean: f64,
    sum: f64,
    dd: f64,
    win: f64,
    stops: f64,
    takes: f64,
    time: f64,
    half: Option<f64>,
    rnd: Option<f64>,
    periods: Vec<(String, usize, f64)>,
}

type Opts = Vec<(String, String)>; // value, label with count

enum Msg {
    Trades(String, u64, Result<Vec<Trade>, String>),
    Candles(String, Arc<Vec<Bar>>),
}

pub struct App {
    s: Settings,
    root: PathBuf,
    cfg_dir: PathBuf,
    cat: Catalog,
    group: String,
    version: String,
    trades: Arc<Vec<Trade>>,
    trades_key: String,
    trades_mtime: u64,
    loading: Option<String>,
    load_err: Option<String>,
    span_days: f64,
    has_nt: bool,
    multi_period: bool,
    f: Filters,
    o_sym: Opts,
    o_etype: Opts,
    o_fig: Opts,
    o_brk: Opts,
    o_month: Opts,
    rows: Vec<usize>,
    sel: Option<usize>,
    scroll_to: bool,
    st: Stats,
    /// summary of a forecast version (events with «fc»)
    fc_sum: Option<crate::prognoz::Sum>,
    chart: Chart,
    candles: HashMap<String, Arc<Vec<Bar>>>,
    candle_order: Vec<String>,
    // newest file time of k5\<SYM> when its candles were read: a live job that rewrites the month file makes us re-read
    k5_stamp: HashMap<String, u64>,
    last_k5_check: Instant,
    candles_loading: Option<String>,
    no_candles: Option<String>,
    need_frame: bool,
    ed: Editor,
    store: Store,
    show_rnd: bool,
    tx: Sender<Msg>,
    rx: Receiver<Msg>,
    last_check: Instant,
    toast: Option<(String, Instant)>,
    show_settings: bool,
    show_report: bool,
    report_md: Option<(String, String)>,
    settings_draft: Option<Settings>,
    confirm_clear: bool,
    dd_search: String,
    grp_search: String,
    maximize_frames: u16,
    started: Instant,
    fly_open: Option<usize>,
    group_tool: [Tool; 8],
    hover_bar: Option<usize>,
    sort: Option<(u8, bool)>,
    /// extra list columns (meta «cols» or network forecast): title, per-trade (text, sort value)
    xcols: Vec<(String, Vec<(String, f64)>)>,
}

fn exe_dir() -> PathBuf {
    std::env::current_exe().ok().and_then(|p| p.parent().map(|p| p.to_path_buf())).unwrap_or_else(|| PathBuf::from("."))
}

fn find_root(s: &Settings) -> PathBuf {
    let mut c: Vec<PathBuf> = vec![];
    if let Some(a) = std::env::args().nth(1) {
        c.push(PathBuf::from(a));
    }
    if !s.data_dir.is_empty() {
        c.push(PathBuf::from(&s.data_dir));
    }
    let e = exe_dir();
    c.push(e.join("..").join("prosmotr"));
    c.push(e.join("prosmotr"));
    c.push(PathBuf::from(r"E:\VivaBook\research\figury_programma\prosmotr"));
    for p in &c {
        if p.join("d").is_dir() {
            return std::fs::canonicalize(p).map(|p| strip_unc(p)).unwrap_or(p.clone());
        }
    }
    c.into_iter().next().unwrap_or_else(|| PathBuf::from("."))
}

fn strip_unc(p: PathBuf) -> PathBuf {
    let s = p.to_string_lossy().to_string();
    if let Some(r) = s.strip_prefix(r"\\?\") {
        PathBuf::from(r)
    } else {
        p
    }
}

/// newest modification time of the candle files of a coin (k5\<SYM>\*.js)
fn k5_newest(root: &Path, sym: &str) -> u64 {
    std::fs::read_dir(root.join("k5").join(sym))
        .map(|rd| rd.flatten().map(|e| file_mtime(&e.path())).max().unwrap_or(0))
        .unwrap_or(0)
}

fn file_mtime(p: &Path) -> u64 {
    std::fs::metadata(p)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn per(t: i64) -> usize {
    if t < 1719792000 {
        0
    } else if t < 1751328000 {
        1
    } else {
        2
    }
}

fn bold(sz: f32) -> FontId {
    FontId::new(sz, FontFamily::Name("bold".into()))
}

fn signed(v: f64) -> String {
    if v > 0.0 {
        format!("+{:.1}", v)
    } else if v < 0.0 {
        format!("−{:.1}", -v)
    } else {
        "0.0".into()
    }
}

fn pn(v: f64) -> Color32 {
    if v > 0.0 {
        GREEN
    } else if v < 0.0 {
        RED
    } else {
        TEXT
    }
}

fn g5(x: f64) -> String {
    if x == 0.0 {
        return "0".into();
    }
    let d = (4 - x.abs().log10().floor() as i32).clamp(0, 10) as usize;
    let s = format!("{:.*}", d, x);
    if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        s
    }
}

impl App {
    pub fn new(cc: &eframe::CreationContext) -> Self {
        setup(&cc.egui_ctx);
        let cfg_dir = exe_dir();
        let s: Settings = std::fs::read_to_string(cfg_dir.join("prosmotr_nastrojki.json"))
            .ok()
            .and_then(|t| serde_json::from_str(&t).ok())
            .unwrap_or_default();
        let mut s = s;
        if s.ui_v < 2 {
            s.show_left = false;
            s.show_right = false;
            s.ui_v = 2;
        }
        let root = find_root(&s);
        let cat = load_catalog(&root);
        let (tx, rx) = channel();
        let mut store = Store::load(cfg_dir.join("risunki.json"));
        store.dirty = false;
        let mut chart = Chart::default();
        chart.tf = s.tf;
        chart.ind.volume = s.volume;
        chart.ind.vwma = s.vwma;
        chart.ind.supertrend = s.supertrend;
        chart.ind.ma = s.ma;
        let mut ed = Editor::default();
        ed.magnet = s.magnet;
        let mut app = Self {
            root,
            cfg_dir,
            cat,
            group: String::new(),
            version: String::new(),
            trades: Arc::new(vec![]),
            trades_key: String::new(),
            trades_mtime: 0,
            loading: None,
            load_err: None,
            span_days: 1.0,
            has_nt: false,
            fc_sum: None,
            xcols: vec![],
            multi_period: false,
            f: Filters::default(),
            o_sym: vec![],
            o_etype: vec![],
            o_fig: vec![],
            o_brk: vec![],
            o_month: vec![],
            rows: vec![],
            sel: None,
            scroll_to: false,
            st: Stats::default(),
            chart,
            candles: HashMap::new(),
            candle_order: vec![],
            k5_stamp: HashMap::new(),
            last_k5_check: Instant::now(),
            candles_loading: None,
            no_candles: None,
            need_frame: false,
            ed,
            store,
            show_rnd: false,
            tx,
            rx,
            last_check: Instant::now(),
            toast: None,
            show_settings: false,
            show_report: false,
            report_md: None,
            settings_draft: None,
            confirm_clear: false,
            dd_search: String::new(),
            grp_search: String::new(),
            maximize_frames: 0,
            started: Instant::now(),
            fly_open: None,
            group_tool: [Tool::None, Tool::Line, Tool::Chan, Tool::Fib, Tool::VProf, Tool::Long, Tool::Pen, Tool::Text],
            hover_bar: None,
            sort: None,
            s,
        };
        let lv = app.s.last_version.clone();
        let v = app.cat.versions.iter().find(|v| v.key == lv).or(app.cat.versions.first()).cloned();
        if let Some(v) = v {
            app.group = v.group.clone();
            app.select_version(&v.key, &cc.egui_ctx);
        }
        app
    }

    fn tz(&self) -> i64 {
        self.s.tz_hours * 3600
    }

    fn usd(&self, p: f64) -> f64 {
        p / 100.0 * self.s.margin * self.s.leverage
    }

    fn save_settings(&mut self) {
        self.s.tf = self.chart.tf;
        self.s.volume = self.chart.ind.volume;
        self.s.vwma = self.chart.ind.vwma;
        self.s.supertrend = self.chart.ind.supertrend;
        self.s.ma = self.chart.ind.ma;
        self.s.magnet = self.ed.magnet;
        self.s.last_version = self.version.clone();
        if let Ok(t) = serde_json::to_string_pretty(&self.s) {
            let _ = std::fs::write(self.cfg_dir.join("prosmotr_nastrojki.json"), t);
        }
    }

    /// strategies (groups) with number of versions and the time of the newest version file
    fn groups(&self) -> Vec<(String, usize, u64)> {
        let mut g: Vec<(String, usize, u64)> = vec![];
        for v in &self.cat.versions {
            if let Some(x) = g.iter_mut().find(|x| x.0 == v.group) {
                x.1 += 1;
                x.2 = x.2.max(v.mt);
            } else {
                g.push((v.group.clone(), 1, v.mt));
            }
        }
        match self.s.sort_mode {
            1 => g.sort_by(|a, b| a.2.cmp(&b.2).then_with(|| a.0.to_lowercase().cmp(&b.0.to_lowercase()))),
            2 => g.sort_by(|a, b| a.0.to_lowercase().cmp(&b.0.to_lowercase())),
            _ => g.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.to_lowercase().cmp(&b.0.to_lowercase()))),
        }
        g
    }

    /// versions in the chosen order (newest / oldest / by name)
    fn sort_versions(&self, v: &mut Vec<Version>) {
        match self.s.sort_mode {
            1 => v.sort_by(|a, b| a.mt.cmp(&b.mt).then_with(|| a.title.to_lowercase().cmp(&b.title.to_lowercase()))),
            2 => v.sort_by(|a, b| a.title.to_lowercase().cmp(&b.title.to_lowercase())),
            _ => v.sort_by(|a, b| b.mt.cmp(&a.mt).then_with(|| a.title.to_lowercase().cmp(&b.title.to_lowercase()))),
        }
    }

    /// small «Новые / Старые / А–Я» switch inside the dropdowns; true when changed
    fn sort_switch(&mut self, ui: &mut egui::Ui) -> bool {
        let mut ch = false;
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 2.0;
            ui.label(RichText::new("Порядок").size(12.0).color(FAINT));
            ui.add_space(4.0);
            for (m, nm, tip) in [(0u8, "Новые сверху", "Сначала то, что обновлялось последним"), (1, "Старые сверху", "Сначала самое старое"), (2, "А–Я", "По названию")] {
                if seg_button(ui, self.s.sort_mode == m, nm).on_hover_text(tip).clicked() && self.s.sort_mode != m {
                    self.s.sort_mode = m;
                    ch = true;
                }
            }
        });
        if ch {
            self.save_settings();
        }
        ch
    }

    fn select_version(&mut self, key: &str, ctx: &egui::Context) {
        self.version = key.to_string();
        self.load_err = None;
        self.loading = Some(key.to_string());
        let root = self.root.clone();
        let k = key.to_string();
        let tx = self.tx.clone();
        let tz = self.tz();
        let c = ctx.clone();
        let mt = version_file(&root, key).map(|p| file_mtime(&p)).unwrap_or(0);
        std::thread::spawn(move || {
            let t0 = Instant::now();
            let r = load_trades(&root, &k, tz);
            eprintln!("load {} {:?} {}", k, t0.elapsed(), r.as_ref().map(|v| v.len()).unwrap_or(0));
            let _ = tx.send(Msg::Trades(k, mt, r));
            c.request_repaint();
        });
        self.save_settings();
    }

    fn on_trades(&mut self, key: String, mt: u64, r: Result<Vec<Trade>, String>) {
        if key != self.version {
            return;
        }
        self.loading = None;
        let keep = self.sel.and_then(|i| self.rows.get(i)).and_then(|&j| self.trades.get(j)).map(|x| (x.sym.clone(), x.leg.t));
        let same = key == self.trades_key;
        match r {
            Ok(v) => {
                self.trades = Arc::new(v);
                self.trades_key = key;
                self.trades_mtime = mt;
            }
            Err(e) => {
                self.load_err = Some(e);
                self.trades = Arc::new(vec![]);
                self.trades_key = key;
            }
        }
        let t = &self.trades;
        let (mut a, mut b) = (i64::MAX, i64::MIN);
        for x in t.iter() {
            a = a.min(x.leg.t);
            b = b.max(x.leg.t);
        }
        self.span_days = if b > a { ((b - a) as f64 / 86400.0).max(1.0) } else { 1.0 };
        self.has_nt = t.iter().any(|x| x.nt != 0);
        let mcols = self.cat.versions.iter().find(|v| v.key == self.trades_key).map(|v| v.cols.clone()).unwrap_or_default();
        self.xcols = if t.iter().any(|x| x.fc.is_some()) && mcols.is_empty() { crate::prognoz::list_cols(t) } else { crate::razbor::list_cols(t, &mcols) };
        let mut pp = [false; 3];
        for x in t.iter() {
            pp[per(x.leg.t)] = true;
        }
        self.multi_period = pp.iter().filter(|x| **x).count() > 1;
        let count = |f: &dyn Fn(&Trade) -> String, by_key: bool| -> Opts {
            let mut m: HashMap<String, usize> = HashMap::new();
            for x in t.iter() {
                let k = f(x);
                if !k.is_empty() {
                    *m.entry(k).or_default() += 1;
                }
            }
            let mut v: Vec<(String, usize)> = m.into_iter().collect();
            if by_key {
                v.sort();
            } else {
                v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
            }
            v.into_iter().map(|(k, n)| (k.clone(), format!("{k}  ({n})"))).collect()
        };
        self.o_sym = count(&|x| x.sym.clone(), true);
        self.o_etype = count(&|x| x.etype.clone(), false);
        self.o_fig = count(&|x| x.fig.clone(), false);
        self.o_brk = count(&|x| x.brk_lbl.clone(), false);
        self.o_month = count(&|x| x.ym.to_string(), true).into_iter().map(|(k, l)| {
            let ym: i32 = k.parse().unwrap_or(0);
            let n = l.rsplit('(').next().unwrap_or("").trim_end_matches(')').to_string();
            (k, format!("{}  ({})", month_name(ym), n))
        }).collect();
        // drop filter values that do not exist in this version
        let fix = |v: &mut Option<String>, o: &Opts| {
            if let Some(x) = v {
                if !o.iter().any(|q| &q.0 == x) {
                    *v = None;
                }
            }
        };
        fix(&mut self.f.sym, &self.o_sym);
        fix(&mut self.f.etype, &self.o_etype);
        fix(&mut self.f.fig, &self.o_fig);
        fix(&mut self.f.brk, &self.o_brk);
        fix(&mut self.f.month, &self.o_month);
        self.apply_filters();
        if same {
            if let Some((s, tt)) = keep {
                if let Some(i) = self.rows.iter().position(|&j| self.trades[j].sym == s && self.trades[j].leg.t == tt) {
                    self.sel = Some(i);
                    self.scroll_to = true;
                    return;
                }
            }
        }
        self.pick(if self.rows.is_empty() { None } else { Some(0) });
    }

    fn qv_of(&self, x: &Trade) -> Option<f64> {
        x.qv.or_else(|| self.cat.qv.get(&x.sym).copied())
    }

    fn apply_filters(&mut self) {
        let f = self.f.clone();
        let t = self.trades.clone();
        let mut rows: Vec<usize> = (0..t.len())
            .filter(|&i| {
                let x = &t[i];
                if let Some(v) = &f.sym {
                    if &x.sym != v {
                        return false;
                    }
                }
                if let Some(v) = &f.etype {
                    if &x.etype != v {
                        return false;
                    }
                }
                if let Some(v) = &f.fig {
                    if &x.fig != v {
                        return false;
                    }
                }
                if let Some(v) = &f.brk {
                    if &x.brk_lbl != v {
                        return false;
                    }
                }
                if let Some(v) = &f.month {
                    if x.ym.to_string() != *v {
                        return false;
                    }
                }
                match f.side.as_deref() {
                    Some("1") if x.side != 1 => return false,
                    Some("-1") if x.side != -1 => return false,
                    _ => {}
                }
                let w = x.leg.why.as_str();
                let ok = match f.result.as_deref() {
                    Some("p") => x.leg.p > 0.0,
                    Some("m") => x.leg.p < 0.0,
                    Some("s") => w == "stop",
                    Some("t") => w == "take",
                    Some("tr") => w == "trail",
                    Some("o") => w.contains("time"),
                    Some("be") => w.contains("be"),
                    Some("nr") => w == "noreact",
                    Some("h") => w.starts_with("half") || x.wh.as_deref().unwrap_or("").starts_with("half"),
                    _ => true,
                };
                if !ok {
                    return false;
                }
                if let Some(q) = &f.qv {
                    let Some(v) = self.qv_of(x) else { return false };
                    let q: f64 = q.parse().unwrap_or(0.0);
                    if q > 0.0 && v < q {
                        return false;
                    }
                    if q < 0.0 && (v >= 48.0 || v < 10.0) {
                        return false;
                    }
                }
                if let Some(n) = f.nt.as_deref() {
                    let k = x.nt;
                    let ok = match n {
                        "a" => (3..=5).contains(&k),
                        "b" => (6..=10).contains(&k),
                        "c" => k >= 11,
                        _ => true,
                    };
                    if !ok {
                        return false;
                    }
                }
                match f.period.as_deref() {
                    Some("y26") => {
                        if x.leg.t < 1767225600 || x.leg.t >= 1798761600 {
                            return false;
                        }
                    }
                    Some(p) => {
                        if per(x.leg.t).to_string() != p {
                            return false;
                        }
                    }
                    None => {}
                }
                true
            })
            .collect();
        if let Some((c, asc)) = self.sort {
            let qvm = &self.cat.qv;
            let qv = |x: &Trade| x.qv.or_else(|| qvm.get(&x.sym).copied()).unwrap_or(-1.0);
            rows.sort_by(|a, b| {
                let (x, y) = (&t[*a], &t[*b]);
                use std::cmp::Ordering::Equal;
                let o = match c {
                    1 => x.sym.cmp(&y.sym),
                    3 => x.side.cmp(&y.side),
                    4 => x.etype.cmp(&y.etype),
                    5 => x.leg.why.cmp(&y.leg.why),
                    6 => x.leg.p.partial_cmp(&y.leg.p).unwrap_or(Equal),
                    7 => x.nt.cmp(&y.nt),
                    8 => qv(x).partial_cmp(&qv(y)).unwrap_or(Equal),
                    c if c >= 20 => {
                        let col = self.xcols.get((c - 20) as usize);
                        let v = |i: usize| col.and_then(|cc| cc.1.get(i)).map(|z| z.1).filter(|z| !z.is_nan()).unwrap_or(f64::NEG_INFINITY);
                        v(*a).partial_cmp(&v(*b)).unwrap_or(Equal)
                    }
                    _ => Equal,
                }
                .then(x.leg.t.cmp(&y.leg.t));
                if asc { o } else { o.reverse() }
            });
        } else {
        match f.order.as_deref() {
            Some("w") => rows.sort_by(|a, b| t[*a].leg.p.partial_cmp(&t[*b].leg.p).unwrap_or(std::cmp::Ordering::Equal)),
            Some("b") => rows.sort_by(|a, b| t[*b].leg.p.partial_cmp(&t[*a].leg.p).unwrap_or(std::cmp::Ordering::Equal)),
            _ => rows.sort_by_key(|i| t[*i].leg.t),
        }
        }
        // statistics
        self.fc_sum = crate::prognoz::summary(&rows, &t, &|x| crate::prognoz::fact(x, None));
        let mut st = Stats { n: rows.len(), ..Default::default() };
        if !rows.is_empty() {
            let n = rows.len() as f64;
            let u: Vec<f64> = rows.iter().map(|&i| self.usd(t[i].leg.p)).collect();
            st.sum = u.iter().sum();
            st.mean = st.sum / n;
            st.win = rows.iter().filter(|&&i| t[i].leg.p > 0.0).count() as f64 / n * 100.0;
            st.stops = rows.iter().filter(|&&i| t[i].leg.why == "stop").count() as f64 / n * 100.0;
            st.takes = rows.iter().filter(|&&i| t[i].leg.why == "take").count() as f64 / n * 100.0;
            st.time = rows.iter().filter(|&&i| t[i].leg.why.contains("time")).count() as f64 / n * 100.0;
            let mut by_t = rows.clone();
            by_t.sort_by_key(|i| t[*i].leg.t);
            let (mut cu, mut pk, mut dd) = (0.0f64, 0.0f64, 0.0f64);
            for &i in &by_t {
                cu += self.usd(t[i].leg.p);
                pk = pk.max(cu);
                dd = dd.max(pk - cu);
            }
            st.dd = dd;
            let ph: Vec<f64> = rows.iter().filter_map(|&i| t[i].ph).collect();
            if !ph.is_empty() {
                st.half = Some(ph.iter().map(|p| self.usd(*p)).sum::<f64>() / ph.len() as f64);
            }
            let q: Vec<f64> = rows.iter().filter_map(|&i| t[i].q).collect();
            if !q.is_empty() {
                st.rnd = Some(q.iter().map(|p| self.usd(*p)).sum::<f64>() / q.len() as f64);
            }
            if self.multi_period {
                for (k, nm) in ["Обучение", "Проверка", "Экзамен"].iter().enumerate() {
                    let l: Vec<f64> = rows.iter().filter(|&&i| per(t[i].leg.t) == k).map(|&i| self.usd(t[i].leg.p)).collect();
                    let m = if l.is_empty() { 0.0 } else { l.iter().sum::<f64>() / l.len() as f64 };
                    st.periods.push((nm.to_string(), l.len(), m));
                }
            }
        }
        st.per_day = rows.len() as f64 / self.span_days;
        self.st = st;
        self.rows = rows;
    }

    fn cur_trade(&self) -> Option<&Trade> {
        self.sel.and_then(|i| self.rows.get(i)).and_then(|&j| self.trades.get(j))
    }

    fn pick(&mut self, i: Option<usize>) {
        self.sel = i.filter(|&i| i < self.rows.len());
        self.scroll_to = true;
        self.ed.sel = None;
        self.ed.tmp = None;
        let Some(x) = self.cur_trade().cloned() else { return };
        self.need_frame = true;
        self.ensure_candles(&x.sym);
    }

    fn ensure_candles(&mut self, sym: &str) {
        if let Some(b) = self.candles.get(sym).cloned() {
            if self.chart.sym != sym || !Arc::ptr_eq(&self.chart.base, &b) {
                self.chart.set_data(sym, b);
            }
            self.candles_loading = None;
            return;
        }
        if self.candles_loading.as_deref() == Some(sym) {
            return;
        }
        self.candles_loading = Some(sym.to_string());
        let root = self.root.clone();
        let s = sym.to_string();
        let tx = self.tx.clone();
        self.k5_stamp.insert(sym.to_string(), k5_newest(&self.root, sym));
        std::thread::spawn(move || {
            let b = load_symbol(&root, &s);
            let _ = tx.send(Msg::Candles(s, Arc::new(b)));
        });
    }

    fn on_candles(&mut self, sym: String, b: Arc<Vec<Bar>>) {
        self.candles.insert(sym.clone(), b);
        self.candle_order.retain(|s| s != &sym);
        self.candle_order.push(sym.clone());
        while self.candle_order.len() > 12 {
            let old = self.candle_order.remove(0);
            if old != self.chart.sym {
                self.candles.remove(&old);
            }
        }
        if self.candles_loading.as_deref() == Some(sym.as_str()) {
            self.candles_loading = None;
        }
        if self.cur_trade().map(|x| x.sym == sym).unwrap_or(false) {
            self.ensure_candles(&sym);
            self.need_frame = true;
        }
    }

    fn cur_leg(&self) -> Option<(Trade, Leg, bool)> {
        let x = self.cur_trade()?.clone();
        if self.show_rnd {
            if let Some(r) = x.rnd.clone() {
                return Some((x, r, true));
            }
        }
        let l = x.leg.clone();
        Some((x, l, false))
    }

    fn check_updates(&mut self, ctx: &egui::Context) {
        if self.last_check.elapsed().as_secs_f32() < 3.0 {
            return;
        }
        self.last_check = Instant::now();
        let stamp = catalog_stamp(&self.root);
        if stamp != self.cat.stamp {
            let old: std::collections::HashSet<String> = self.cat.versions.iter().map(|v| v.key.clone()).collect();
            self.cat = load_catalog(&self.root);
            let new: Vec<String> = self.cat.versions.iter().filter(|v| !old.contains(&v.key)).map(|v| v.title.clone()).collect();
            if !new.is_empty() {
                self.toast = Some((format!("Новая версия: {}", new.join(", ")), Instant::now()));
            }
        }
        // fresh candles: once a minute look whether the candle files of the coin on the chart changed (live forecasts add candles)
        if self.last_k5_check.elapsed().as_secs_f32() >= 60.0 && !self.chart.sym.is_empty() && self.candles_loading.is_none() {
            self.last_k5_check = Instant::now();
            let sym = self.chart.sym.clone();
            let now = k5_newest(&self.root, &sym);
            if let Some(&was) = self.k5_stamp.get(&sym) {
                if now != was && now != 0 {
                    self.candles.remove(&sym);
                    self.ensure_candles(&sym);
                }
            }
        }
        if !self.version.is_empty() && self.loading.is_none() {
            if let Some(p) = version_file(&self.root, &self.version) {
                let mt = file_mtime(&p);
                if mt != self.trades_mtime && mt != 0 && self.trades_key == self.version {
                    let k = self.version.clone();
                    self.select_version(&k, ctx);
                    self.toast = Some(("Сделки версии обновились, перечитал файл".into(), Instant::now()));
                }
            }
        }
    }
}

// ---------- widgets ----------
fn caption(ui: &mut egui::Ui, t: &str) {
    ui.label(RichText::new(t.to_uppercase()).size(10.5).color(FAINT).font(bold(10.5)));
}

// searchable dropdown with a virtual list (thousands of entries stay fast)
fn dropdown(ui: &mut egui::Ui, id: &str, label: &str, all: &str, opts: &[(String, String)], val: &mut Option<String>, search: &mut String) -> bool {
    let mut changed = false;
    caption(ui, label);
    let cur = match val {
        Some(v) => opts.iter().find(|o| &o.0 == v).map(|o| o.1.clone()).unwrap_or_else(|| v.clone()),
        None => all.to_string(),
    };
    let w = ui.available_width();
    let popup_id = ui.make_persistent_id(("dd", id));
    let was_open = ui.memory(|m| m.is_popup_open(popup_id));
    let fill = if val.is_some() { ACCENT_BG } else { CARD2 };
    let btn = egui::Button::new(
        RichText::new(trunc(&cur, ((w - 30.0) / 7.0) as usize)).color(if val.is_some() { TEXT } else { MUTED }),
    )
    .fill(fill)
    .stroke(Stroke::new(1.0, if val.is_some() { ACCENT.gamma_multiply(0.6) } else { LINE }))
    .min_size(vec2(w, 28.0));
    let r = ui.add(btn);
    let pr = ui.painter();
    pr.text(pos2(r.rect.right() - 12.0, r.rect.center().y), Align2::CENTER_CENTER, "▾", FontId::proportional(12.0), MUTED);
    if r.clicked() {
        if !was_open {
            search.clear();
        }
        ui.memory_mut(|m| m.toggle_popup(popup_id));
    }
    egui::popup::popup_below_widget(ui, popup_id, &r, egui::PopupCloseBehavior::CloseOnClickOutside, |ui| {
        ui.set_min_width(w.max(260.0));
        if opts.len() > 10 {
            let te = ui.add(egui::TextEdit::singleline(search).hint_text("поиск…").desired_width(f32::INFINITY));
            te.request_focus();
        }
        let q = search.to_lowercase();
        let items: Vec<&(String, String)> = opts.iter().filter(|o| q.is_empty() || o.1.to_lowercase().contains(&q)).collect();
        let h = 24.0;
        if ui.selectable_label(val.is_none(), RichText::new(all).color(MUTED)).clicked() {
            *val = None;
            changed = true;
            ui.memory_mut(|m| m.close_popup());
        }
        egui::ScrollArea::vertical().max_height(380.0).auto_shrink([false, true]).show_rows(ui, h, items.len(), |ui, range| {
            for o in &items[range] {
                let on = val.as_deref() == Some(o.0.as_str());
                let (rr, r) = ui.allocate_exact_size(vec2(ui.available_width(), h - 2.0), Sense::click());
                if on || r.hovered() {
                    ui.painter().rect_filled(rr, 4.0, if on { ACCENT_BG } else { HOVER });
                }
                ui.painter().with_clip_rect(rr).text(pos2(rr.left() + 8.0, rr.center().y), Align2::LEFT_CENTER, trunc(&o.1, 90), FontId::proportional(13.0), TEXT);
                if r.clicked() {
                    *val = Some(o.0.clone());
                    changed = true;
                    ui.memory_mut(|m| m.close_popup());
                }
                r.on_hover_text(&o.1);
            }
        });
    });
    ui.add_space(2.0);
    changed
}

fn yes() -> bool {
    true
}
fn one() -> u8 {
    1
}

fn jn(m: &serde_json::Map<String, serde_json::Value>, k: &str) -> Option<f64> {
    m.get(k).and_then(|v| v.as_f64())
}
fn js(m: &serde_json::Map<String, serde_json::Value>, k: &str) -> Option<String> {
    m.get(k).and_then(|v| match v {
        serde_json::Value::String(s) => Some(s.clone()),
        serde_json::Value::Null => None,
        o => Some(o.to_string()),
    })
}
fn n2(v: Option<f64>) -> String {
    v.map(|v| format!("{:.2}", v)).unwrap_or_else(|| "—".into())
}
fn sg2(v: Option<f64>) -> String {
    v.map(|v| format!("{}{:.2}", if v > 0.0 { "+" } else if v < 0.0 { "−" } else { "" }, v.abs())).unwrap_or_else(|| "—".into())
}
fn pc0(v: Option<f64>) -> String {
    v.map(|v| format!("{:.0} %", v * 100.0)).unwrap_or_else(|| "—".into())
}

/// a block of fixed cells: small caption above, value below; long values cut with full text on hover
fn cell_strip(ui: &mut egui::Ui, items: Vec<(String, String, Color32)>) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(0.0, 4.0);
        let n = items.len();
        for (i, (k, v, c)) in items.into_iter().enumerate() {
            let short = trunc(&v, 70);
            let cut = short != v;
            let gk = ui.painter().layout_no_wrap(k.to_uppercase(), bold(9.5), FAINT);
            let gv = ui.painter().layout_no_wrap(short, FontId::new(12.5, egui::FontFamily::Name("bold".into())), c);
            let w = gk.size().x.max(gv.size().x) + 22.0;
            let (r, resp) = ui.allocate_exact_size(vec2(w, 34.0), Sense::hover());
            ui.painter().galley(pos2(r.left() + 11.0, r.top() + 3.0), gk, FAINT);
            ui.painter().galley(pos2(r.left() + 11.0, r.top() + 16.0), gv, c);
            if i + 1 < n {
                ui.painter().line_segment([pos2(r.right(), r.top() + 6.0), pos2(r.right(), r.bottom() - 6.0)], Stroke::new(1.0, LINE));
            }
            if cut {
                resp.on_hover_text(v);
            }
        }
    });
}

fn trunc(s: &str, n: usize) -> String {
    let n = n.max(4);
    if s.chars().count() <= n {
        s.to_string()
    } else {
        let mut t: String = s.chars().take(n - 1).collect();
        t.push('…');
        t
    }
}

/// text of a dropdown button: cut with «…» by real width so it never runs past the button, plus «▾»
fn fit_text(p: &egui::Painter, r: Rect, s: &str, col: Color32) {
    let font = FontId::proportional(13.0);
    let maxw = (r.width() - 36.0).max(20.0);
    let width = |t: &str| p.layout_no_wrap(t.to_string(), font.clone(), col).size().x;
    let mut t = s.to_string();
    if width(&t) > maxw {
        let ch: Vec<char> = s.chars().collect();
        let (mut lo, mut hi) = (0usize, ch.len());
        while lo < hi {
            let mid = (lo + hi + 1) / 2;
            let c: String = ch[..mid].iter().collect::<String>() + "…";
            if width(&c) <= maxw { lo = mid } else { hi = mid - 1 }
        }
        t = ch[..lo].iter().collect::<String>().trim_end().to_string() + "…";
    }
    p.with_clip_rect(r.shrink(2.0)).text(pos2(r.left() + 10.0, r.center().y), Align2::LEFT_CENTER, t, font, col);
    p.text(pos2(r.right() - 12.0, r.center().y), Align2::CENTER_CENTER, "▾", FontId::proportional(12.0), MUTED);
}

fn card(ui: &mut egui::Ui, w: f32, title: &str, val: &str, sub: &str, col: Color32) {
    let (r, _) = ui.allocate_exact_size(vec2(w, 62.0), Sense::hover());
    let p = ui.painter();
    p.rect_filled(r, 8.0, CARD);
    p.rect_stroke(r, 8.0, Stroke::new(1.0, LINE), egui::StrokeKind::Inside);
    let clip = p.with_clip_rect(r.shrink(2.0));
    clip.text(r.min + vec2(10.0, 8.0), Align2::LEFT_TOP, title.to_uppercase(), bold(10.0), FAINT);
    clip.text(r.min + vec2(10.0, 22.0), Align2::LEFT_TOP, val, bold(16.0), col);
    clip.text(r.min + vec2(10.0, 43.0), Align2::LEFT_TOP, sub, FontId::proportional(11.0), MUTED);
}

fn seg_button(ui: &mut egui::Ui, on: bool, text: &str) -> egui::Response {
    let b = egui::Button::new(RichText::new(text).color(if on { TEXT } else { MUTED }).font(if on { bold(12.5) } else { FontId::proportional(12.5) }))
        .fill(if on { ACCENT_BG } else { Color32::TRANSPARENT })
        .stroke(Stroke::NONE)
        .min_size(vec2(34.0, 26.0));
    ui.add(b)
}

// ---------- tool icons (painted, crisp at any size) ----------
fn paint_icon(p: &egui::Painter, r: Rect, t: Tool, col: Color32) {
    let c = r.center();
    let s = Stroke::new(1.6, col);
    let q = |x: f32, y: f32| pos2(c.x + x, c.y + y);
    match t {
        Tool::None => {
            p.line_segment([q(-8.0, 0.0), q(8.0, 0.0)], s);
            p.line_segment([q(0.0, -8.0), q(0.0, 8.0)], s);
        }
        Tool::Line => {
            p.line_segment([q(-7.0, 7.0), q(7.0, -7.0)], s);
            p.circle_stroke(q(-7.0, 7.0), 2.2, s);
            p.circle_stroke(q(7.0, -7.0), 2.2, s);
        }
        Tool::Ray => {
            p.line_segment([q(-7.0, 7.0), q(9.0, -9.0)], s);
            p.circle_stroke(q(-7.0, 7.0), 2.2, s);
        }
        Tool::Ext => {
            p.line_segment([q(-10.0, 10.0), q(10.0, -10.0)], s);
            p.circle_stroke(q(-3.0, 3.0), 2.0, s);
            p.circle_stroke(q(3.0, -3.0), 2.0, s);
        }
        Tool::Arrow => {
            p.line_segment([q(-7.0, 7.0), q(7.0, -7.0)], s);
            p.line_segment([q(7.0, -7.0), q(0.5, -6.0)], s);
            p.line_segment([q(7.0, -7.0), q(6.0, -0.5)], s);
        }
        Tool::Hor => {
            p.line_segment([q(-10.0, 0.0), q(10.0, 0.0)], s);
            p.circle_stroke(q(0.0, 0.0), 2.2, s);
        }
        Tool::HRay => {
            p.line_segment([q(-6.0, 0.0), q(10.0, 0.0)], s);
            p.circle_stroke(q(-6.0, 0.0), 2.2, s);
        }
        Tool::Vert => {
            p.line_segment([q(0.0, -10.0), q(0.0, 10.0)], s);
            p.circle_stroke(q(0.0, 0.0), 2.2, s);
        }
        Tool::Chan => {
            p.line_segment([q(-9.0, 3.0), q(5.0, -9.0)], s);
            p.line_segment([q(-5.0, 9.0), q(9.0, -3.0)], s);
        }
        Tool::Rect => {
            p.rect_stroke(Rect::from_center_size(c, vec2(16.0, 11.0)), 1.0, s, egui::StrokeKind::Middle);
        }
        Tool::Fib => {
            for (i, w) in [16.0, 12.0, 16.0, 9.0].iter().enumerate() {
                let y = -7.0 + i as f32 * 4.7;
                p.line_segment([q(-8.0, y), q(-8.0 + w, y)], s);
            }
        }
        Tool::VProf => {
            for (i, w) in [6.0, 11.0, 16.0, 9.0, 4.0].iter().enumerate() {
                let y = -8.0 + i as f32 * 4.0;
                p.rect_filled(Rect::from_min_max(q(-8.0, y - 1.3), q(-8.0 + w, y + 1.3)), 0.5, col);
            }
            p.line_segment([q(-8.0, -10.0), q(-8.0, 10.0)], Stroke::new(1.0, col));
        }
        Tool::AVwap => {
            let pts = vec![q(-8.0, 6.0), q(-4.0, 1.0), q(0.0, 3.0), q(4.0, -3.0), q(9.0, -5.0)];
            p.add(egui::Shape::line(pts, s));
            p.circle_filled(q(-8.0, 6.0), 2.6, col);
            p.line_segment([q(-8.0, 6.0), q(-8.0, 10.0)], Stroke::new(1.0, col));
        }
        Tool::Meas => {
            p.line_segment([q(0.0, -9.0), q(0.0, 9.0)], s);
            p.line_segment([q(-4.0, -5.0), q(0.0, -9.0)], s);
            p.line_segment([q(4.0, -5.0), q(0.0, -9.0)], s);
            p.line_segment([q(-4.0, 5.0), q(0.0, 9.0)], s);
            p.line_segment([q(4.0, 5.0), q(0.0, 9.0)], s);
            p.line_segment([q(-7.0, -9.0), q(7.0, -9.0)], Stroke::new(1.0, col));
            p.line_segment([q(-7.0, 9.0), q(7.0, 9.0)], Stroke::new(1.0, col));
        }
        Tool::Long | Tool::Short => {
            let (a, b) = if t == Tool::Long { (UP, DOWN) } else { (DOWN, UP) };
            p.rect_filled(Rect::from_min_max(q(-8.0, -8.0), q(8.0, 0.0)), 1.0, a.gamma_multiply(0.8));
            p.rect_filled(Rect::from_min_max(q(-8.0, 0.0), q(8.0, 5.0)), 1.0, b.gamma_multiply(0.8));
            p.line_segment([q(-8.0, 0.0), q(8.0, 0.0)], Stroke::new(1.2, col));
        }
        Tool::Pen => {
            let pts: Vec<Pos2> = (0..=16).map(|i| {
                let x = -8.0 + i as f32;
                q(x, (x * 0.6).sin() * 4.0 + x * 0.3)
            }).collect();
            p.add(egui::Shape::line(pts, s));
        }
        Tool::Text => {
            p.text(c, Align2::CENTER_CENTER, "T", bold(17.0), col);
        }
        Tool::Circ => {
            p.circle_stroke(c, 7.5, s);
        }
        Tool::Eraser => {
            let pts = vec![q(-8.0, 3.0), q(0.0, -6.0), q(8.0, 1.0), q(1.0, 9.0)];
            p.add(egui::Shape::closed_line(pts, s));
            p.line_segment([q(-4.0, -1.5), q(4.5, 5.0)], s);
        }
        Tool::Zoom => {
            p.circle_stroke(q(-2.0, -2.0), 6.0, s);
            p.line_segment([q(2.5, 2.5), q(8.0, 8.0)], Stroke::new(2.2, col));
            p.line_segment([q(-5.0, -2.0), q(1.0, -2.0)], s);
            p.line_segment([q(-2.0, -5.0), q(-2.0, 1.0)], s);
        }
    }
}

fn paint_misc_icon(p: &egui::Painter, r: Rect, which: &str, col: Color32) {
    let c = r.center();
    let s = Stroke::new(1.6, col);
    let q = |x: f32, y: f32| pos2(c.x + x, c.y + y);
    match which {
        "magnet" => {
            let pts: Vec<Pos2> = (0..=12).map(|i| {
                let a = std::f32::consts::PI * i as f32 / 12.0;
                q(-6.0 * a.cos(), 6.0 * a.sin() + 1.0)
            }).collect();
            p.add(egui::Shape::line(pts, Stroke::new(3.0, col)));
            p.line_segment([q(-6.0, 1.0), q(-6.0, -7.0)], Stroke::new(3.0, col));
            p.line_segment([q(6.0, 1.0), q(6.0, -7.0)], Stroke::new(3.0, col));
        }
        "keep" => {
            p.rect_filled(Rect::from_min_max(q(-6.0, -1.0), q(6.0, 8.0)), 2.0, col);
            let pts: Vec<Pos2> = (0..=10).map(|i| {
                let a = std::f32::consts::PI * i as f32 / 10.0;
                q(-4.0 * a.cos(), -1.0 - 6.0 * a.sin())
            }).collect();
            p.add(egui::Shape::line(pts, s));
        }
        "eye" => {
            let up: Vec<Pos2> = (0..=12).map(|i| { let x = -9.0 + i as f32 * 1.5; q(x, -(1.0 - (x / 9.0).powi(2)) * 5.0) }).collect();
            let dn: Vec<Pos2> = (0..=12).map(|i| { let x = -9.0 + i as f32 * 1.5; q(x, (1.0 - (x / 9.0).powi(2)) * 5.0) }).collect();
            p.add(egui::Shape::line(up, s));
            p.add(egui::Shape::line(dn, s));
            p.circle_filled(c, 2.5, col);
        }
        "trash" => {
            p.line_segment([q(-7.0, -6.0), q(7.0, -6.0)], s);
            p.line_segment([q(-2.5, -8.5), q(2.5, -8.5)], s);
            p.add(egui::Shape::closed_line(vec![q(-5.5, -4.0), q(5.5, -4.0), q(4.5, 8.0), q(-4.5, 8.0)], s));
        }
        "more" => {
            for x in [-6.0, 0.0, 6.0] {
                p.circle_filled(q(x, 0.0), 1.8, col);
            }
        }
        _ => {}
    }
}

const GROUPS: &[&[Tool]] = &[
    &[Tool::None],
    &[Tool::Line, Tool::Ray, Tool::Ext, Tool::Arrow, Tool::Hor, Tool::HRay, Tool::Vert],
    &[Tool::Chan, Tool::Rect],
    &[Tool::Fib],
    &[Tool::VProf, Tool::AVwap],
    &[Tool::Long, Tool::Short, Tool::Meas],
    &[Tool::Pen],
    &[Tool::Text, Tool::Circ],
];

impl App {
    fn draw_toolbar(&mut self, ui: &mut egui::Ui) {
        let sym = self.chart.sym.clone();
        ui.vertical_centered(|ui| {
            ui.spacing_mut().item_spacing.y = 2.0;
            ui.add_space(6.0);
            for (gi, g) in GROUPS.iter().enumerate() {
                let cur = self.group_tool[gi];
                let active = g.contains(&self.ed.tool) && (self.ed.tool != Tool::None || gi == 0);
                let (r, resp) = ui.allocate_exact_size(vec2(36.0, 34.0), Sense::click());
                let hov = resp.hovered();
                if active || hov {
                    ui.painter().rect_filled(r.shrink(1.0), 6.0, if active { ACCENT_BG } else { HOVER });
                }
                let shown = if active { self.ed.tool } else { cur };
                paint_icon(ui.painter(), r, shown, if active { ACCENT } else { TEXT });
                if g.len() > 1 {
                    let a = pos2(r.right() - 4.0, r.bottom() - 4.0);
                    ui.painter().add(egui::Shape::convex_polygon(vec![a, a + vec2(-5.0, 0.0), a + vec2(0.0, -5.0)], MUTED, Stroke::NONE));
                }
                let on_corner = resp.interact_pointer_pos().map(|p| p.x > r.right() - 12.0 && p.y > r.bottom() - 14.0).unwrap_or(false);
                if resp.clicked() {
                    if g.len() > 1 && on_corner {
                        self.fly_open = if self.fly_open == Some(gi) { None } else { Some(gi) };
                    } else {
                        self.fly_open = None;
                        if gi == 0 {
                            self.ed.set_tool(Tool::None);
                        } else {
                            self.ed.set_tool(if active { Tool::None } else { cur });
                        }
                    }
                }
                if resp.secondary_clicked() && g.len() > 1 {
                    self.fly_open = Some(gi);
                }
                let tip = if g.len() > 1 { format!("{}\nЩелчок по уголку или правой кнопкой: другие инструменты", shown.name()) } else { shown.name().to_string() };
                let resp = resp.on_hover_text(tip);
                if self.fly_open == Some(gi) {
                    let area = egui::Area::new(egui::Id::new(("fly", gi))).order(egui::Order::Foreground).fixed_pos(r.right_top() + vec2(6.0, 0.0));
                    let ar = area.show(ui.ctx(), |ui| {
                        egui::Frame::popup(ui.style()).fill(CARD).show(ui, |ui| {
                            ui.set_min_width(250.0);
                            for t in g.iter() {
                                let (rr, rs) = ui.allocate_exact_size(vec2(250.0, 30.0), Sense::click());
                                if rs.hovered() || self.ed.tool == *t {
                                    ui.painter().rect_filled(rr, 5.0, if self.ed.tool == *t { ACCENT_BG } else { HOVER });
                                }
                                paint_icon(ui.painter(), Rect::from_min_size(rr.min, vec2(34.0, 30.0)), *t, TEXT);
                                ui.painter().text(pos2(rr.left() + 40.0, rr.center().y), Align2::LEFT_CENTER, t.name(), FontId::proportional(13.0), TEXT);
                                if rs.clicked() {
                                    self.group_tool[gi] = *t;
                                    self.ed.tool = Tool::None;
                                    self.ed.set_tool(*t);
                                    self.fly_open = None;
                                }
                            }
                        });
                    });
                    if ui.input(|i| i.pointer.any_pressed()) {
                        if let Some(p) = ui.input(|i| i.pointer.interact_pos()) {
                            if !ar.response.rect.contains(p) && !resp.rect.contains(p) {
                                self.fly_open = None;
                            }
                        }
                    }
                }
                if gi == 0 || gi == 4 || gi == 7 {
                    ui.add_space(3.0);
                    let (r, _) = ui.allocate_exact_size(vec2(36.0, 1.0), Sense::hover());
                    ui.painter().line_segment([r.left_center() + vec2(6.0, 0.0), r.right_center() - vec2(6.0, 0.0)], Stroke::new(1.0, LINE));
                    ui.add_space(3.0);
                }
            }
            for t in [Tool::Zoom, Tool::Eraser] {
                let (r, resp) = ui.allocate_exact_size(vec2(36.0, 34.0), Sense::click());
                let on = self.ed.tool == t;
                if on || resp.hovered() {
                    ui.painter().rect_filled(r.shrink(1.0), 6.0, if on { ACCENT_BG } else { HOVER });
                }
                paint_icon(ui.painter(), r, t, if on { ACCENT } else { TEXT });
                if resp.clicked() {
                    self.ed.set_tool(t);
                }
                resp.on_hover_text(t.name());
            }
            ui.add_space(3.0);
            let (r, _) = ui.allocate_exact_size(vec2(36.0, 1.0), Sense::hover());
            ui.painter().line_segment([r.left_center() + vec2(6.0, 0.0), r.right_center() - vec2(6.0, 0.0)], Stroke::new(1.0, LINE));
            ui.add_space(3.0);
            let toggles: [(&str, bool, &str); 3] = [
                ("magnet", self.ed.magnet, "Магнит: точка прилипает к открытию, закрытию, максимуму или минимуму свечи (Ctrl на время меняет)"),
                ("keep", self.ed.keep, "Держать инструмент после рисования"),
                ("eye", self.ed.hidden, "Скрыть мои рисунки"),
            ];
            for (k, on, tip) in toggles {
                let (r, resp) = ui.allocate_exact_size(vec2(36.0, 34.0), Sense::click());
                if on || resp.hovered() {
                    ui.painter().rect_filled(r.shrink(1.0), 6.0, if on { ACCENT_BG } else { HOVER });
                }
                paint_misc_icon(ui.painter(), r, k, if on { ACCENT } else { TEXT });
                if resp.clicked() {
                    match k {
                        "magnet" => self.ed.magnet = !self.ed.magnet,
                        "keep" => self.ed.keep = !self.ed.keep,
                        _ => self.ed.hidden = !self.ed.hidden,
                    }
                    self.save_settings();
                }
                resp.on_hover_text(tip);
            }
            let (r, resp) = ui.allocate_exact_size(vec2(36.0, 34.0), Sense::click());
            if resp.hovered() {
                ui.painter().rect_filled(r.shrink(1.0), 6.0, HOVER);
            }
            paint_misc_icon(ui.painter(), r, "trash", TEXT);
            if resp.clicked() && !sym.is_empty() {
                self.confirm_clear = true;
            }
            resp.on_hover_text("Стереть все мои рисунки на этой монете");
            let (r, resp) = ui.allocate_exact_size(vec2(36.0, 34.0), Sense::click());
            if resp.hovered() {
                ui.painter().rect_filled(r.shrink(1.0), 6.0, HOVER);
            }
            paint_misc_icon(ui.painter(), r, "more", TEXT);
            let pid = ui.make_persistent_id("more_menu");
            if resp.clicked() {
                ui.memory_mut(|m| m.toggle_popup(pid));
            }
            egui::popup::popup_above_or_below_widget(ui, pid, &resp, egui::AboveOrBelow::Above, egui::PopupCloseBehavior::CloseOnClick, |ui| {
                ui.set_min_width(300.0);
                if ui.button("Скопировать мои пометки для Клода").clicked() {
                    let hdr = self.cur_trade().map(|x| format!(" (сделка {}, {}, версия {}, таймфрейм {})", fmt_dt(x.leg.t, self.tz()), if x.side == 1 { "лонг" } else { "шорт" }, self.version, tf_name(self.chart.tf))).unwrap_or_default();
                    let t = self.ed.describe_for_claude(&self.store, &sym, &hdr, self.tz(), &self.chart);
                    ui.ctx().copy_text(t);
                    self.toast = Some(("Скопировано. Вставь в чат Клоду (Ctrl+V).".into(), Instant::now()));
                }
                if ui.button("Сохранить все рисунки в файл…").clicked() {
                    self.export_drawings();
                }
                if ui.button("Загрузить рисунки из файла (и из старого просмотрщика)…").clicked() {
                    self.import_drawings();
                }
            });
            resp.on_hover_text("Ещё: копия для Клода, файл рисунков");
        });
    }

    fn export_drawings(&mut self) {
        let t = self.store.export_text();
        #[cfg(windows)]
        {
            if let Some(p) = rfd::FileDialog::new().set_file_name("risunki.json").add_filter("JSON", &["json"]).save_file() {
                let _ = std::fs::write(&p, &t);
                self.toast = Some((format!("Сохранено: {}", p.display()), Instant::now()));
            }
        }
        #[cfg(not(windows))]
        {
            let p = self.cfg_dir.join("risunki_kopiya.json");
            let _ = std::fs::write(&p, &t);
            self.toast = Some((format!("Сохранено: {}", p.display()), Instant::now()));
        }
    }

    fn import_drawings(&mut self) {
        #[cfg(windows)]
        let path = rfd::FileDialog::new().add_filter("JSON", &["json"]).pick_file();
        #[cfg(not(windows))]
        let path: Option<PathBuf> = Some(self.cfg_dir.join("risunki_import.json"));
        if let Some(p) = path {
            match std::fs::read_to_string(&p).ok().and_then(|t| self.store.import(&t)) {
                Some(n) => self.toast = Some((format!("Добавлено рисунков из файла: {n}"), Instant::now())),
                None => self.toast = Some(("Не смог прочитать файл рисунков".into(), Instant::now())),
            }
        }
    }

    fn top_bar(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::top("top").exact_height(52.0).frame(egui::Frame::new().fill(BG).inner_margin(egui::Margin::symmetric(14, 8)).stroke(Stroke::new(1.0, LINE))).show(ctx, |ui| {
            ui.horizontal_centered(|ui| {
                // strategy
                let groups = self.groups();
                let tz = self.tz();
                let cur_g = groups.iter().find(|g| g.0 == self.group).map(|g| format!("{}  ({})", g.0, g.1)).unwrap_or_else(|| "—".into());
                ui.label(RichText::new("Стратегия").color(FAINT).size(12.0));
                let mut new_group: Option<String> = None;
                let gw = 260.0;
                let gpid = ui.make_persistent_id("grp_popup");
                let gbtn = ui.add(egui::Button::new("").min_size(vec2(gw, 30.0)).fill(CARD2));
                fit_text(ui.painter(), gbtn.rect, &cur_g, TEXT);
                if gbtn.clicked() {
                    ui.memory_mut(|m| m.toggle_popup(gpid));
                    self.grp_search.clear();
                }
                egui::popup::popup_below_widget(ui, gpid, &gbtn, egui::PopupCloseBehavior::CloseOnClickOutside, |ui| {
                    ui.set_min_width(640.0);
                    ui.add(egui::TextEdit::singleline(&mut self.grp_search).hint_text("поиск стратегии по названию…").desired_width(f32::INFINITY)).request_focus();
                    ui.add_space(4.0);
                    let mut groups = groups.clone();
                    if self.sort_switch(ui) {
                        groups = self.groups();
                    }
                    ui.add_space(2.0);
                    let q = self.grp_search.to_lowercase();
                    let pool: Vec<&(String, usize, u64)> = groups.iter().filter(|g| q.is_empty() || g.0.to_lowercase().contains(&q)).collect();
                    egui::ScrollArea::vertical().max_height(620.0).min_scrolled_height(560.0).show(ui, |ui| {
                        if pool.is_empty() {
                            ui.label(RichText::new("ничего не найдено").color(MUTED));
                        }
                        for (g, n, mt) in pool {
                            let on = *g == self.group;
                            let (rr, r) = ui.allocate_exact_size(vec2(ui.available_width(), 26.0), Sense::click());
                            if on || r.hovered() {
                                ui.painter().rect_filled(rr, 4.0, if on { ACCENT_BG } else { HOVER });
                            }
                            let date = if *mt > 0 { fmt_dt(*mt as i64, tz) } else { String::new() };
                            let tr = rr.shrink2(vec2(8.0, 0.0));
                            ui.painter().text(pos2(tr.right(), tr.center().y), Align2::RIGHT_CENTER, &date, FontId::proportional(12.0), MUTED);
                            let txt = Rect::from_min_max(tr.min, pos2(tr.right() - 110.0, tr.max.y));
                            ui.painter().with_clip_rect(txt).text(pos2(txt.left(), txt.center().y), Align2::LEFT_CENTER, format!("{g}  ({n})"), FontId::proportional(13.0), TEXT);
                            if r.clicked() {
                                new_group = Some(g.clone());
                                ui.memory_mut(|m| m.close_popup());
                            }
                        }
                    });
                });
                if let Some(g) = new_group {
                    if g != self.group {
                        self.group = g.clone();
                        if let Some(v) = self.cat.versions.iter().find(|v| v.group == g).cloned() {
                            self.select_version(&v.key, ctx);
                        }
                    }
                }
                ui.add_space(8.0);
                ui.label(RichText::new("Версия").color(FAINT).size(12.0));
                let mut vers: Vec<Version> = self.cat.versions.iter().filter(|v| v.group == self.group).cloned().collect();
                let mut all_vers: Vec<Version> = self.cat.versions.clone();
                self.sort_versions(&mut vers);
                self.sort_versions(&mut all_vers);
                let vlabel = |v: &Version| -> String {
                    if v.title.ends_with("сделок)") || v.title.contains("сделок,") || v.n == 0 {
                        v.title.clone()
                    } else {
                        let w = if v.title.to_lowercase().contains("прогноз") { "моментов" } else { "сделок" };
                        format!("{}  ({} {})", v.title, v.n, w)
                    }
                };
                let cur_v = vers.iter().find(|v| v.key == self.version).map(|v| vlabel(v)).unwrap_or_else(|| self.version.clone());
                let w = (ui.available_width() - 440.0).clamp(160.0, 720.0);
                let mut new_v: Option<String> = None;
                let pid = ui.make_persistent_id("ver_popup");
                let btn = ui.add(egui::Button::new("").min_size(vec2(w, 30.0)).fill(CARD2));
                fit_text(ui.painter(), btn.rect, &cur_v, TEXT);
                if btn.clicked() {
                    ui.memory_mut(|m| m.toggle_popup(pid));
                    self.dd_search.clear();
                }
                egui::popup::popup_below_widget(ui, pid, &btn, egui::PopupCloseBehavior::CloseOnClickOutside, |ui| {
                    ui.set_min_width(w.max(560.0));
                    ui.add(egui::TextEdit::singleline(&mut self.dd_search).hint_text("поиск версии (по всем стратегиям)…").desired_width(f32::INFINITY)).request_focus();
                    ui.add_space(4.0);
                    if self.sort_switch(ui) {
                        self.sort_versions(&mut vers);
                        self.sort_versions(&mut all_vers);
                    }
                    ui.add_space(2.0);
                    let q = self.dd_search.to_lowercase();
                    let pool: Vec<&Version> = if q.is_empty() { vers.iter().collect() } else { all_vers.iter().filter(|v| vlabel(v).to_lowercase().contains(&q) || v.key.to_lowercase().contains(&q)).collect() };
                    egui::ScrollArea::vertical().max_height(620.0).min_scrolled_height(560.0).show(ui, |ui| {
                        if pool.is_empty() {
                            ui.label(RichText::new("ничего не найдено").color(MUTED));
                        }
                        for v in pool {
                            let on = v.key == self.version;
                            let (rr, r) = ui.allocate_exact_size(vec2(ui.available_width(), 26.0), Sense::click());
                            if on || r.hovered() {
                                ui.painter().rect_filled(rr, 4.0, if on { ACCENT_BG } else { HOVER });
                            }
                            let txt = if q.is_empty() { vlabel(v) } else { format!("{}  ·  {}", v.group, vlabel(v)) };
                            let tr = rr.shrink2(vec2(8.0, 0.0));
                            if v.mt > 0 {
                                ui.painter().text(pos2(tr.right(), tr.center().y), Align2::RIGHT_CENTER, fmt_dt(v.mt as i64, tz), FontId::proportional(12.0), MUTED);
                            }
                            let tx = Rect::from_min_max(tr.min, pos2(tr.right() - 110.0, tr.max.y));
                            ui.painter().with_clip_rect(tx).text(pos2(tx.left(), tx.center().y), Align2::LEFT_CENTER, txt, FontId::proportional(13.0), TEXT);
                            if r.clicked() {
                                new_v = Some(v.key.clone());
                                ui.memory_mut(|m| m.close_popup());
                            }
                            if !v.desc.is_empty() {
                                r.on_hover_text(&v.desc);
                            }
                        }
                    });
                });
                if let Some(k) = new_v {
                    if let Some(g) = self.cat.versions.iter().find(|v| v.key == k).map(|v| v.group.clone()) {
                        self.group = g;
                    }
                    self.select_version(&k, ctx);
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui.button("⚙ Настройки").clicked() {
                        self.settings_draft = Some(self.s.clone());
                        self.show_settings = true;
                    }
                    if ui.add(egui::Button::new("📊 Отчёт").fill(if self.show_report { ACCENT_BG } else { Color32::TRANSPARENT })).clicked() {
                        self.show_report = !self.show_report;
                    }
                    if false {
                        self.settings_draft = Some(self.s.clone());
                        self.show_settings = true;
                    }
                    let r = ui.add(egui::Button::new(if self.s.show_right { "Список ▸" } else { "◂ Список" }).fill(Color32::TRANSPARENT));
                    if r.clicked() {
                        self.s.show_right = !self.s.show_right;
                        self.save_settings();
                    }
                    let r = ui.add(egui::Button::new(if self.s.show_left { "◂ Фильтры" } else { "Фильтры ▸" }).fill(Color32::TRANSPARENT));
                    if r.clicked() {
                        self.s.show_left = !self.s.show_left;
                        self.save_settings();
                    }
                    if self.loading.is_some() {
                        ui.add(egui::Spinner::new().size(16.0).color(ACCENT));
                    }
                });
            });
        });
    }

    fn left_panel(&mut self, ctx: &egui::Context) {
        if !self.s.show_left {
            return;
        }
        egui::SidePanel::left("filters").resizable(true).default_width(250.0).width_range(210.0..=380.0).frame(egui::Frame::new().fill(BG).inner_margin(egui::Margin::symmetric(12, 10)).stroke(Stroke::new(1.0, LINE))).show(ctx, |ui| {
            egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Фильтры").font(bold(15.0)).color(TEXT));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if self.f != Filters::default() {
                            if ui.add(egui::Button::new(RichText::new("Сбросить").size(12.0).color(ACCENT)).fill(Color32::TRANSPARENT).stroke(Stroke::NONE)).clicked() {
                                self.f = Filters::default();
                                self.apply_filters();
                                self.pick(if self.rows.is_empty() { None } else { Some(0) });
                            }
                        }
                    });
                });
                ui.add_space(6.0);
                let mut ch = false;
                let s = &mut self.dd_search;
                ch |= dropdown(ui, "sym", "Монета", "все монеты", &self.o_sym, &mut self.f.sym, s);
                ch |= dropdown(ui, "month", "Месяц", "все месяцы", &self.o_month, &mut self.f.month, s);
                let sides = vec![("1".to_string(), "лонг".to_string()), ("-1".to_string(), "шорт".to_string())];
                ch |= dropdown(ui, "side", "Сторона", "лонг и шорт", &sides, &mut self.f.side, s);
                ch |= dropdown(ui, "etype", "Тип входа", "все", &self.o_etype, &mut self.f.etype, s);
                ch |= dropdown(ui, "brk", "Пробой / направление", "все", &self.o_brk, &mut self.f.brk, s);
                ch |= dropdown(ui, "fig", "Фигура / сигнал", "все", &self.o_fig, &mut self.f.fig, s);
                let res: Vec<(String, String)> = [("p", "плюс"), ("m", "минус"), ("t", "тейк"), ("s", "стоп"), ("o", "выход по времени"), ("be", "безубыток"), ("tr", "подтянутый стоп"), ("h", "половина взята"), ("nr", "закрыта без движения")]
                    .iter().map(|(a, b)| (a.to_string(), b.to_string())).collect();
                ch |= dropdown(ui, "res", "Выход / результат", "все", &res, &mut self.f.result, s);
                let qv: Vec<(String, String)> = [("500", "от 500 млн в день"), ("100", "от 100 млн в день"), ("48", "от 48 млн в день"), ("-48", "10–48 млн в день")]
                    .iter().map(|(a, b)| (a.to_string(), b.to_string())).collect();
                ch |= dropdown(ui, "qv", "Оборот монеты", "любой", &qv, &mut self.f.qv, s);
                if self.has_nt {
                    let nt: Vec<(String, String)> = [("a", "3–5"), ("b", "6–10"), ("c", "11 и больше")].iter().map(|(a, b)| (a.to_string(), b.to_string())).collect();
                    ch |= dropdown(ui, "nt", "Касаний уровня", "все", &nt, &mut self.f.nt, s);
                }
                if self.multi_period {
                    let pr: Vec<(String, String)> = [("0", "обучение (до 07.2024)"), ("1", "проверка (07.2024–06.2025)"), ("2", "экзамен (с 07.2025)"), ("y26", "только 2026 год")].iter().map(|(a, b)| (a.to_string(), b.to_string())).collect();
                    ch |= dropdown(ui, "per", "Период", "вся история", &pr, &mut self.f.period, s);
                }
                let ord: Vec<(String, String)> = [("w", "сначала худшие"), ("b", "сначала лучшие")].iter().map(|(a, b)| (a.to_string(), b.to_string())).collect();
                ch |= dropdown(ui, "ord", "Порядок", "по времени", &ord, &mut self.f.order, s);
                if ch {
                    self.apply_filters();
                    self.pick(if self.rows.is_empty() { None } else { Some(0) });
                }
                ui.add_space(10.0);
                if let Some(v) = self.cat.versions.iter().find(|v| v.key == self.version) {
                    if !v.desc.is_empty() {
                        egui::CollapsingHeader::new(RichText::new("Описание версии").font(bold(13.0)).color(TEXT)).default_open(true).show(ui, |ui| {
                            ui.label(RichText::new(&v.desc).size(12.0).color(MUTED));
                        });
                    }
                    ui.add_space(4.0);
                    ui.label(RichText::new(format!("Файл: d\\{}.js", v.key)).size(11.0).color(FAINT));
                }
                ui.label(RichText::new(format!("Данные: {}", self.root.display())).size(11.0).color(FAINT));
            });
        });
    }

    fn right_panel(&mut self, ctx: &egui::Context) {
        if !self.s.show_right {
            return;
        }
        egui::SidePanel::right("list").resizable(true).default_width(560.0).width_range(380.0..=900.0).frame(egui::Frame::new().fill(BG).inner_margin(egui::Margin::symmetric(10, 10)).stroke(Stroke::new(1.0, LINE))).show(ctx, |ui| {
            let total = self.trades.len();
            ui.horizontal(|ui| {
                ui.label(RichText::new(if self.fc_sum.is_some() { "Прогнозы" } else { "Сделки" }).font(bold(15.0)).color(TEXT));
                ui.label(RichText::new(format!("{} из {}", self.st.n, total)).color(MUTED));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.label(RichText::new(format!("USDT на {} × плечо {}, после комиссии", self.s.margin, self.s.leverage)).size(11.0).color(FAINT));
                });
            });
            ui.add_space(4.0);
            // cards
            let w = ((ui.available_width() - 15.0) / 4.0).floor();
            let st = &self.st;
            let fc_cards = self.fc_sum.as_ref().map(crate::prognoz::summary_cards);
            let mut cards: Vec<(String, String, String, Color32)> = if let Some(c) = fc_cards { c } else { vec![
                ("Сделок".into(), format!("{}", st.n), format!("{:.2} в день · {:.0} в мес.", st.per_day, st.per_day * 30.4), TEXT),
                ("Средняя".into(), signed(st.mean), "USDT на сделку".into(), pn(st.mean)),
                ("Сумма".into(), signed(st.sum), "USDT".into(), pn(st.sum)),
                ("Просадка суммы".into(), if st.dd > 0.0 { format!("−{:.1}", st.dd) } else { "0".into() }, "худшая, USDT".into(), if st.dd > 0.0 { RED } else { TEXT }),
                ("В плюс".into(), format!("{:.0} %", st.win), "доля сделок".into(), TEXT),
                ("Стоп / тейк".into(), format!("{:.0} / {:.0} %", st.stops, st.takes), format!("по времени {:.0} %", st.time), TEXT),
                ("Случайный вход".into(), st.rnd.map(signed).unwrap_or_else(|| "нет".into()), if st.rnd.is_some() { "средняя, для сравнения".into() } else { "не считался".into() }, st.rnd.map(pn).unwrap_or(MUTED)),
                ("С половиной".into(), st.half.map(signed).unwrap_or_else(|| "—".into()), "средняя, USDT".into(), st.half.map(pn).unwrap_or(MUTED)),
            ] };
            if self.fc_sum.is_none() {
                for (nm, k, m) in &st.periods {
                    cards.push((nm.clone(), if *k > 0 { signed(*m) } else { "нет".into() }, format!("{k} шт."), pn(*m)));
                }
            }
            for chunk in cards.chunks(4) {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 5.0;
                    for (a, b, c, col) in chunk {
                        card(ui, w, a, b, c, *col);
                    }
                });
            }
            ui.add_space(6.0);
            if let Some(e) = &self.load_err {
                ui.label(RichText::new(e).color(RED));
            }
            if self.loading.is_some() && self.trades_key != self.version {
                ui.horizontal(|ui| {
                    ui.add(egui::Spinner::new().color(ACCENT));
                    ui.label(RichText::new("Загружаю сделки версии…").color(MUTED));
                });
                return;
            }
            if self.rows.is_empty() {
                ui.add_space(20.0);
                ui.label(RichText::new("С таким фильтром сделок нет. Нажми «Сбросить» в фильтрах.").color(MUTED));
                return;
            }
            self.table(ui);
        });
    }

    fn table(&mut self, ui: &mut egui::Ui) {
        use egui_extras::{Column, TableBuilder};
        let has_nt = self.has_nt;
        let trades = self.trades.clone();
        let mut clicked: Option<usize> = None;
        let mut sort_click: Option<u8> = None;
        let center = Layout::centered_and_justified(egui::Direction::LeftToRight);
        // forecast version: no type / exit / money columns
        let fcv = self.fc_sum.is_some();
        let mut tb = TableBuilder::new(ui)
            .striped(true)
            .resizable(true)
            .sense(Sense::click())
            .cell_layout(center)
            .column(Column::exact(40.0))
            .column(Column::initial(76.0).at_least(56.0))
            .column(Column::initial(104.0).at_least(90.0))
            .column(Column::initial(if fcv { 92.0 } else { 56.0 }).clip(true));
        if !fcv {
            tb = tb
                .column(Column::remainder().at_least(if self.xcols.is_empty() { 80.0 } else { 36.0 }).clip(true))
                .column(Column::initial(96.0).at_least(56.0).clip(true))
                .column(Column::initial(64.0).at_least(50.0));
        }
        if has_nt {
            tb = tb.column(Column::initial(44.0));
        }
        let xcols = self.xcols.clone();
        for _ in &xcols {
            tb = tb.column(Column::initial(90.0).at_least(56.0).clip(true));
        }
        if !fcv {
            tb = tb.column(Column::initial(62.0));
        }
        tb = tb.min_scrolled_height(0.0).max_scroll_height(f32::INFINITY);
        if self.scroll_to {
            if let Some(s) = self.sel {
                tb = tb.scroll_to_row(s, Some(Align::Center));
            }
            self.scroll_to = false;
        }
        let sort = self.sort;
        let mut hdr = |ui: &mut egui::Ui, t: &str, col: u8| {
            let arrow = match sort {
                Some((c, asc)) if c == col => if asc { " ▲" } else { " ▼" },
                _ => "",
            };
            let on = !arrow.is_empty();
            let r = ui.add(egui::Label::new(RichText::new(format!("{t}{arrow}")).size(11.5).color(if on { ACCENT } else { FAINT }).font(bold(11.5))).sense(Sense::click()));
            if r.clicked() {
                sort_click = Some(col);
            }
            r.on_hover_text("Щелчок: сортировать по этому столбцу, ещё щелчок: в обратную сторону");
        };
        tb.header(26.0, |mut h| {
            h.col(|ui| hdr(ui, "№", 0));
            h.col(|ui| hdr(ui, "Монета", 1));
            h.col(|ui| hdr(ui, if fcv { "Момент" } else { "Вход" }, 2));
            h.col(|ui| hdr(ui, "Сторона", 3));
            if !fcv {
                h.col(|ui| hdr(ui, "Тип входа", 4));
                h.col(|ui| hdr(ui, "Выход", 5));
                h.col(|ui| hdr(ui, "USDT", 6));
            }
            if has_nt {
                h.col(|ui| hdr(ui, "Кас.", 7));
            }
            for (j, (nm, _)) in xcols.iter().enumerate() {
                h.col(|ui| hdr(ui, nm, 20 + j as u8));
            }
            if !fcv {
                h.col(|ui| hdr(ui, "Оборот", 8));
            }
        })
        .body(|body| {
            body.rows(28.0, self.rows.len(), |mut row| {
                let i = row.index();
                let x = &trades[self.rows[i]];
                row.set_selected(Some(i) == self.sel);
                let u = self.usd(x.leg.p);
                let qv = self.qv_of(x);
                let lbl = |ui: &mut egui::Ui, t: RichText| {
                    ui.add(egui::Label::new(t).selectable(false).truncate());
                };
                row.col(|ui| lbl(ui, RichText::new(format!("{}", i + 1)).color(FAINT).size(12.0)));
                row.col(|ui| lbl(ui, RichText::new(&x.sym).font(bold(13.0)).color(TEXT)));
                row.col(|ui| lbl(ui, RichText::new(fmt_dt(x.leg.t, self.tz())).size(12.5).color(TEXT)));
                if let Some(fc) = &x.fc {
                    let (w, c) = crate::prognoz::side_word(fc);
                    let w = if w.starts_with("нет") { "нет перевеса" } else { w };
                    let c = if c == MUTED { FAINT } else { c };
                    row.col(|ui| lbl(ui, RichText::new(w).color(c).size(12.0)));
                } else {
                    row.col(|ui| lbl(ui, RichText::new(if x.side == 1 { "лонг" } else { "шорт" }).color(if x.side == 1 { GREEN } else { RED }).size(12.5)));
                }
                if !fcv {
                    row.col(|ui| lbl(ui, RichText::new(&x.etype).size(12.0).color(MUTED)));
                    row.col(|ui| lbl(ui, RichText::new(why_short(&x.leg.why)).size(12.5).color(TEXT)));
                    row.col(|ui| lbl(ui, RichText::new(signed(u)).font(bold(13.0)).color(pn(u))));
                }
                if has_nt {
                    row.col(|ui| lbl(ui, RichText::new(if x.nt != 0 { x.nt.to_string() } else { String::new() }).size(12.5)));
                }
                for (_, col) in xcols.iter() {
                    let (txt, v) = col.get(self.rows[i]).cloned().unwrap_or_default();
                    let c = if v.is_nan() || v == 0.0 { TEXT } else if v > 0.0 { GREEN } else { RED };
                    let c = if txt.contains(" / ") { TEXT } else { c };
                    row.col(|ui| lbl(ui, RichText::new(txt).size(12.5).color(c)));
                }
                if !fcv {
                    row.col(|ui| lbl(ui, RichText::new(qv.map(|v| format!("{:.0}", v)).unwrap_or_default()).size(12.0).color(MUTED)));
                }
                if row.response().clicked() {
                    clicked = Some(i);
                }
            });
        });
        if let Some(c) = sort_click {
            self.sort = match self.sort {
                Some((k, asc)) if k == c => Some((k, !asc)),
                _ => Some((c, c != 6 && c < 20)),
            };
            self.apply_filters();
            if !self.rows.is_empty() {
                self.pick(Some(0));
                self.scroll_to = true;
            }
        }
        if let Some(i) = clicked {
            self.pick(Some(i));
            self.scroll_to = false;
        }
    }

    fn chart_bar(&mut self, ui: &mut egui::Ui) {
        // wraps to a 2nd line when the chart is narrow, so buttons never sit on top of each other
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 2.0;
            ui.label(RichText::new("Время").size(12.0).color(FAINT));
            ui.add_space(4.0);
            for (tf, nm) in TFS {
                if seg_button(ui, self.chart.tf == *tf, nm).clicked() {
                    self.chart.set_tf(*tf);
                    self.save_settings();
                }
            }
            ui.add_space(10.0);
            ui.separator();
            ui.menu_button(RichText::new("Индикаторы ▾").size(12.5), |ui| {
                let mut c = false;
                c |= ui.checkbox(&mut self.chart.ind.volume, "Объём").changed();
                c |= ui.checkbox(&mut self.chart.ind.vwma, "VWMA 20 (средняя по объёму)").changed();
                c |= ui.checkbox(&mut self.chart.ind.supertrend, "SuperTrend 10 3").changed();
                c |= ui.checkbox(&mut self.chart.ind.ma, "MA 7 / 25 / 99").changed();
                if c {
                    self.save_settings();
                }
            });
            ui.separator();
            let n = self.rows.len();
            if ui.add_enabled(self.sel.map(|s| s > 0).unwrap_or(false), egui::Button::new("▲").min_size(vec2(28.0, 26.0))).on_hover_text("Предыдущая сделка (стрелка вверх)").clicked() {
                self.pick(self.sel.map(|s| s - 1));
            }
            if ui.add_enabled(self.sel.map(|s| s + 1 < n).unwrap_or(false), egui::Button::new("▼").min_size(vec2(28.0, 26.0))).on_hover_text("Следующая сделка (стрелка вниз)").clicked() {
                self.pick(self.sel.map(|s| s + 1));
            }
            ui.add_space(4.0);
            if ui.button("⌖ К сделке").on_hover_text("Вернуть график к сделке").clicked() {
                self.need_frame = true;
            }
            let has_rnd = self.cur_trade().map(|x| x.rnd.is_some()).unwrap_or(false);
            let r = ui.add_enabled(has_rnd, egui::Button::new(if self.show_rnd { "Вернуть сделку" } else { "Случайный вход" }).fill(if self.show_rnd { ACCENT_BG } else { CARD2 }));
            if r.on_hover_text(if has_rnd { "Показать случайный вход для сравнения" } else { "Для этой версии случайный вход не сохранён" }).clicked() {
                self.show_rnd = !self.show_rnd;
                self.need_frame = true;
            }
            ui.separator();
            ui.label(RichText::new("На графике").size(12.0).color(FAINT));
            let has_fx = self.cur_trade().map(|x| x.fx.is_some()).unwrap_or(false);
            let has_hz = self.cur_trade().and_then(|x| x.fx.as_ref()).map(|f| f.contains_key("hz")).unwrap_or(false);
            let mut ch = false;
            for (on, nm, tip, show) in [
                (&mut self.s.ly_trade, "Сделка", "Вход, стоп, тейк и выход сделки стратегии", true),
                (&mut self.s.ly_fig, "Фигура", "Линии фигуры или канала, касания, уровни, зоны", true),
                (&mut self.s.ly_fx, "Формула", "План формулы: свой стоп и тейк, где вышла бы", has_fx),
                (&mut self.s.ly_hz, "Разбор", "Идеальный вход задним числом", has_hz),
            ] {
                if !show {
                    continue;
                }
                if seg_button(ui, *on, nm).on_hover_text(tip).clicked() {
                    *on = !*on;
                    ch = true;
                }
            }
            if ch {
                self.save_settings();
            }
            let right = |ui: &mut egui::Ui, me: &mut Self| {
                if seg_button(ui, me.chart.auto_y, "авто").on_hover_text("Автоматический масштаб цены").clicked() {
                    me.chart.auto_y = !me.chart.auto_y;
                }
                if seg_button(ui, me.chart.log, "лог").on_hover_text("Логарифмическая шкала").clicked() {
                    me.chart.log = !me.chart.log;
                }
                if let Some(s) = me.sel {
                    ui.label(RichText::new(format!("{} из {}", s + 1, n)).color(MUTED).size(12.5));
                }
            };
            // right-hand group needs ~170 px; if there is no room it goes to the next line instead of overlapping
            if ui.available_size_before_wrap().x >= 175.0 {
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| right(ui, self));
            } else {
                ui.end_row();
                right(ui, self);
            }
        });
    }

    fn fc_fact(&self, x: &Trade) -> crate::prognoz::Fact {
        let bars = if self.chart.sym == x.sym { Some(self.chart.base.as_slice()) } else { self.candles.get(&x.sym).map(|b| b.as_slice()) };
        crate::prognoz::fact(x, bars)
    }

    fn info_fc(&mut self, ui: &mut egui::Ui, x: &Trade) {
        let tz = self.tz();
        let f = self.fc_fact(x);
        cell_strip(ui, crate::prognoz::strip(x, &f, tz));
        let mut tabs: Vec<(u8, &str)> = vec![(1, "Прогноз")];
        if !x.extra.is_empty() {
            tabs.push((4, "Все поля"));
        }
        if self.s.info_tab != 0 && !tabs.iter().any(|t| t.0 == self.s.info_tab) {
            self.s.info_tab = 1;
        }
        ui.add_space(2.0);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 2.0;
            for (id, nm) in &tabs {
                let on = self.s.info_tab == *id;
                if seg_button(ui, on, nm).on_hover_text(if on { "Щёлкни ещё раз, чтобы скрыть" } else { "Показать подробности" }).clicked() {
                    self.s.info_tab = if on { 0 } else { *id };
                    self.save_settings();
                }
            }
            ui.add_space(10.0);
            ui.label(RichText::new("щелчок по свече = прогноз, сделанный в тот момент").size(11.5).color(FAINT));
        });
        let maxh = (ui.ctx().screen_rect().height() * 0.42).max(220.0);
        match self.s.info_tab {
            1 => {
                ui.add_space(4.0);
                egui::ScrollArea::vertical().id_salt("fc_sc").max_height(maxh).auto_shrink([false, true]).show(ui, |ui| {
                    ui.horizontal_top(|ui| {
                        ui.add_space(11.0);
                        ui.vertical(|ui| {
                            crate::prognoz::table(ui, x, &f);
                            if !x.src.is_empty() {
                                ui.add_space(6.0);
                                let w = ui.available_width().min(1100.0);
                                ui.vertical(|ui| {
                                    ui.set_max_width(w);
                                    crate::razbor::signal_block(ui, &x.src);
                                });
                            }
                        });
                    });
                });
            }
            4 => {
                let b: Vec<(String, String)> = x.extra.clone();
                ui.add_space(4.0);
                egui::ScrollArea::vertical().id_salt("fc_allf").max_height(maxh).auto_shrink([false, true]).show(ui, |ui| {
                    ui.horizontal_top(|ui| {
                        ui.add_space(11.0);
                        ui.vertical(|ui| crate::razbor::all_fields(ui, &b));
                    });
                });
            }
            _ => {}
        }
    }

    fn info_panel(&mut self, ui: &mut egui::Ui) {
        if let Some(x) = self.cur_trade().filter(|x| x.fc.is_some()).cloned() {
            self.info_fc(ui, &x);
            return;
        }
        let Some((x, y, rn)) = self.cur_leg() else { return };
        let tz = self.tz();
        let pct = |a: f64| if y.entry != 0.0 { (a / y.entry - 1.0) * 100.0 } else { 0.0 };
        let side_txt = if x.side == 1 { "лонг" } else { "шорт" };
        // ---- row 1: the essentials ----
        let mut a: Vec<(String, String, Color32)> = vec![];
        a.push(("Монета".into(), x.sym.clone(), TEXT));
        a.push(("Сторона".into(), (if rn { format!("{} · случайный вход", side_txt) } else { side_txt.to_string() }), if rn { WARN } else if x.side == 1 { GREEN } else { RED }));
        a.push(("Вход".into(), format!("{}  ·  {}", fmt_dt(y.t, tz), g5(y.entry)), C_ENTRY));
        a.push(("Стоп".into(), format!("{}  {:+.2} %", g5(y.stop), pct(y.stop)), C_STOP));
        if let Some(t1) = y.t1.filter(|t1| (t1 - y.take).abs() > 1e-12) {
            a.push(("Половина".into(), format!("{}  {:+.2} %", g5(t1), pct(t1)), C_TAKE));
        }
        a.push(("Тейк".into(), format!("{}  {:+.2} %", g5(y.take), pct(y.take)), C_TAKE));
        a.push(("Выход".into(), format!("{} · {}", fmt_dt(y.t_out, tz), why_short(&y.why)), TEXT));
        let u = self.usd(y.p);
        a.push(("Итог".into(), format!("{} USDT  {:+.2} %", signed(u), y.p), pn(u)));
        if let Some(v) = self.qv_of(&x) {
            a.push(("Оборот".into(), format!("{:.0} млн/день", v), MUTED));
        }
        cell_strip(ui, a);
        // ---- row 2: tabs ----
        let f = if rn { None } else { x.fx.clone() };
        let hz = f.as_ref().and_then(|f| f.get("hz")).and_then(|v| v.as_object()).cloned();
        let mut tabs: Vec<(u8, &str)> = vec![(1, "Сделка")];
        if f.is_some() {
            tabs.push((2, "Формула"));
        }
        if hz.is_some() {
            tabs.push((3, "Разбор 24 ч"));
        }
        if !x.extra.is_empty() {
            tabs.push((4, "Все поля"));
        }
        if !tabs.iter().any(|t| t.0 == self.s.info_tab) {
            if self.s.info_tab != 0 {
                self.s.info_tab = 1;
            }
        }
        ui.add_space(2.0);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 2.0;
            for (id, nm) in &tabs {
                let on = self.s.info_tab == *id;
                if seg_button(ui, on, nm).on_hover_text(if on { "Щёлкни ещё раз, чтобы скрыть" } else { "Показать подробности" }).clicked() {
                    self.s.info_tab = if on { 0 } else { *id };
                    self.save_settings();
                }
            }
            if self.s.info_tab == 0 {
                ui.add_space(8.0);
                ui.label(RichText::new("подробности скрыты").size(11.5).color(FAINT));
            }
        });
        let sentence = |ui: &mut egui::Ui, parts: Vec<(String, Color32)>| {
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = 0.0;
                ui.add_space(11.0);
                for (t, c) in parts {
                    ui.label(RichText::new(t).size(12.5).color(c));
                }
            });
        };
        let col = |v: Option<f64>| match v { Some(v) if v > 0.0 => GREEN, Some(v) if v < 0.0 => RED, _ => TEXT };
        let usd = |v: Option<f64>| v.map(|v| format!("{} USDT", signed(v))).unwrap_or_else(|| "—".into());
        match self.s.info_tab {
            1 => {
                let mut b: Vec<(String, String, Color32)> = vec![];
                if !rn {
                    b.push(("Тип входа".into(), x.etype.clone(), TEXT));
                    if x.brk.is_some() {
                        b.push(("Пробой".into(), x.brk_lbl.clone(), TEXT));
                    }
                    if let Some(tn) = x.tn.filter(|tn| *tn != y.t) {
                        b.push(("Лимитка выставлена".into(), fmt_dt(tn, tz), TEXT));
                    }
                    if x.nt != 0 {
                        b.push(("Касаний уровня".into(), x.nt.to_string(), TEXT));
                    }
                    if let Some(d) = x.dur {
                        b.push(("Фигура".into(), format!("{} ч, высота {}", d, x.hgt.map(g5).unwrap_or_default()), TEXT));
                    }
                    if let Some(ph) = x.ph.filter(|ph| (ph - x.leg.p).abs() > 1e-9) {
                        b.push(("С половиной".into(), format!("{} USDT", signed(self.usd(ph))), pn(ph)));
                    }
                    if let Some(e) = x.en0 {
                        b.push(("Вход v33".into(), format!("{}  {}", g5(e), signed(self.usd(x.p0.unwrap_or(0.0)))), MUTED));
                    }
                    if let Some(q) = x.q {
                        b.push(("Случайный вход здесь".into(), format!("{} USDT", signed(self.usd(q))), pn(q)));
                    }
                }
                cell_strip(ui, b);
                let sig = if rn { String::new() } else if !x.src.is_empty() { x.src.clone() } else { x.fig.clone() };
                let nn = !rn && crate::razbor::has_nn(&x);
                if nn || !sig.is_empty() {
                    ui.add_space(4.0);
                    let maxh = (ui.ctx().screen_rect().height() * 0.42).max(220.0);
                    egui::ScrollArea::vertical().id_salt("razbor_sc").max_height(maxh).auto_shrink([false, true]).show(ui, |ui| {
                        // side by side when there is room, otherwise the text goes under the table
                        let side = !nn || ui.available_width() >= 760.0 + 26.0 + 440.0;
                        let body = |ui: &mut egui::Ui| {
                            if nn {
                                ui.vertical(|ui| {
                                    crate::razbor::nn_table(ui, &x, pct(y.stop).abs(), pct(y.take).abs());
                                });
                                if side {
                                    ui.add_space(26.0);
                                } else {
                                    ui.add_space(8.0);
                                }
                            }
                            if !sig.is_empty() {
                                let w = (ui.available_width() - 14.0).clamp(200.0, 980.0);
                                ui.vertical(|ui| {
                                    ui.set_max_width(w);
                                    crate::razbor::signal_block(ui, &sig);
                                });
                            }
                        };
                        ui.horizontal_top(|ui| {
                            ui.add_space(11.0);
                            if side {
                                body(ui);
                            } else {
                                ui.vertical(|ui| body(ui));
                            }
                        });
                    });
                }
            }
            2 => {
                if let Some(f) = &f {
                    let en = jn(f, "en").unwrap_or(0.0) > 0.5;
                    let fs = jn(f, "fs");
                    let takes = fx_takes(f);
                    let mut s: Vec<(String, Color32)> = vec![
                        ("Формула оценивает эту же сделку (".into(), MUTED),
                        (format!("{} от {}, {}", side_txt, g5(y.entry), fmt_dt(y.t, tz)), C_ENTRY),
                        (") до входа и решает: ".into(), MUTED),
                        ((if en { "ВХОДИТЬ" } else { "ПРОПУСТИТЬ" }).to_string(), if en { GREEN } else { RED }),
                        (". Её план: ".into(), MUTED),
                    ];
                    if let Some(fs) = fs {
                        s.push((format!("стоп {} ({:+.2} %)", g5(fs), pct(fs)), C_STOP));
                    }
                    if !takes.is_empty() {
                        s.push((", ".into(), MUTED));
                        let t: Vec<String> = takes.iter().map(|(sh, pr)| if *sh > 0.0 && *sh < 100.0 { format!("{:.0} % на {} ({:+.2} %)", sh, g5(*pr), pct(*pr)) } else { format!("тейк {} ({:+.2} %)", g5(*pr), pct(*pr)) }).collect();
                        s.push((t.join(", "), C_TAKE));
                    }
                    if let Some(pl) = js(f, "pl") {
                        s.push((format!(" [{}]", pl), MUTED));
                    }
                    s.push((". На графике это синий пунктирный блок «Формула».".into(), MUTED));
                    if let Some(sim) = self.chart_fx_sim(&x, &y) {
                        s.push((format!(" По свечам план закрылся бы: {} {} по {}.", sim.label, fmt_dt(sim.t_out, tz), g5(sim.p_out)), TEXT));
                    }
                    s.push((format!(" Итог плана по расчёту формулы: {}.", usd(jn(f, "rp"))), col(jn(f, "rp"))));
                    sentence(ui, s);
                    let mut b: Vec<(String, String, Color32)> = vec![];
                    b.push(("Ожидание плана формулы".into(), format!("{} R = {}", sg2(jn(f, "evp")), usd(jn(f, "usp"))), col(jn(f, "evp"))));
                    b.push(("Ожидание плана стратегии".into(), format!("{} R = {}", sg2(jn(f, "ev")), usd(jn(f, "us"))), col(jn(f, "ev"))));
                    b.push(("Стоп стратегии".into(), format!("{} ATR (ATR {} %)", n2(jn(f, "s")), n2(jn(f, "atr"))), TEXT));
                    if let Some(serde_json::Value::Array(pk)) = f.get("pk") {
                        let g = |i: usize| pc0(pk.get(i).and_then(|v| v.as_f64()));
                        b.push(("Дойдёт раньше стопа +1R / +2R / +3R / +5R".into(), format!("{} / {} / {} / {}", g(0), g(2), g(3), g(5)), TEXT));
                    }
                    b.push(("Вероятность стопа".into(), pc0(jn(f, "pst")), RED));
                    b.push(("БУ или лучше".into(), pc0(jn(f, "pbe")), TEXT));
                    b.push(("Одобрение модели".into(), pc0(jn(f, "pa")), TEXT));
                    b.push(("Ожидаемое время".into(), format!("{} ч", jn(f, "h").map(|v| format!("{:.1}", v)).unwrap_or("—".into())), TEXT));
                    b.push(("Комиссии".into(), format!("{} R", n2(jn(f, "fee"))), MUTED));
                    cell_strip(ui, b);
                    let mut c: Vec<(String, String, Color32)> = vec![];
                    if let Some(rs) = js(f, "rs") {
                        c.push(("Что было после входа".into(), rs, WARN));
                    }
                    c.push(("Ход за 24 ч".into(), format!("лучший +{} R, худший −{} R, первый час −{} R", n2(jn(f, "mfe")), n2(jn(f, "mae")), n2(jn(f, "m60"))), TEXT));
                    let fr = jn(f, "fr").filter(|v| *v > 0.0);
                    c.push(("До выхода было".into(), format!("+{} R{}", n2(jn(f, "mfx")), fr.map(|v| format!(", после тейка ещё +{:.2} R", v)).unwrap_or_default()), TEXT));
                    if let Some(be) = jn(f, "be") {
                        c.push(("Лучший момент выхода".into(), format!("через {:.0} мин, +{} R", be, n2(jn(f, "ber"))), TEXT));
                    }
                    if let Some(hp) = js(f, "hp") {
                        c.push(("Лучший план задним числом".into(), format!("{} ({})", hp, usd(jn(f, "hu"))), MUTED));
                    }
                    cell_strip(ui, c);
                }
            }
            3 => {
                if let Some(h) = &hz {
                    let mut s: Vec<(String, Color32)> = vec![("Задним числом, за 24 ч после входа: ".into(), MUTED)];
                    if let Some(v) = js(h, "v") {
                        s.push((v, WARN));
                    }
                    if let Some(ip) = jn(h, "in_pct") {
                        let pr = y.entry * (1.0 - x.side as f64 * ip / 100.0);
                        s.push((format!(". Идеальный вход был бы {} (на {:.2} % лучше), на графике голубой пунктир.", g5(pr), ip), MUTED));
                    }
                    sentence(ui, s);
                    let stop = jn(h, "stop");
                    let need = jn(h, "need");
                    let mut b: Vec<(String, String, Color32)> = vec![];
                    if let Some(ep) = jn(h, "ep") {
                        b.push(("Вход лучше случайных".into(), format!("{:.0} %", ep), TEXT));
                    }
                    b.push(("Эффективность входа".into(), format!("{} %, можно было лучше на {} R", jn(h, "eff_in").map(|v| format!("{:.0}", v)).unwrap_or("—".into()), n2(jn(h, "in_R"))), TEXT));
                    b.push(("Стоп сделки".into(), format!("{} %", n2(stop)), C_STOP));
                    b.push((
                        "Стоп, чтобы дойти до тейка".into(),
                        match need {
                            None => "тейк за 24 ч не пришёл".into(),
                            Some(nv) => format!("{} % ({} R), {}", n2(Some(nv)), n2(jn(h, "need_R")), if stop.map(|s| nv < s).unwrap_or(false) { "можно было меньше" } else { "надо было шире" }),
                        },
                        TEXT,
                    ));
                    b.push(("Стоп для максимума".into(), format!("{} %", n2(jn(h, "stop_max"))), TEXT));
                    b.push((
                        "Безубыток".into(),
                        match jn(h, "be_min") {
                            None => "места не было".into(),
                            Some(m) => format!("после +{} R, через {:.0} мин", n2(jn(h, "be_R")), m),
                        },
                        TEXT,
                    ));
                    cell_strip(ui, b);
                    let mut c: Vec<(String, String, Color32)> = vec![];
                    c.push(("Тейк сделки".into(), format!("{} % ({} R)", n2(jn(h, "take")), n2(jn(h, "take_R"))), C_TAKE));
                    c.push(("Максимум за 24 ч".into(), format!("+{} % (+{} R), через {} мин", n2(jn(h, "mfe")), n2(jn(h, "mfe_R")), jn(h, "t_pk").map(|v| format!("{:.0}", v)).unwrap_or("—".into())), TEXT));
                    c.push(("Максимум до стопа".into(), format!("+{} R", n2(jn(h, "mfe_bs_R"))), TEXT));
                    c.push(("Забрали".into(), format!("{} R{}", n2(jn(h, "cap_R")), jn(h, "eff_out").map(|v| format!(" ({:.0} % возможного)", v)).unwrap_or_default()), col(jn(h, "cap_R"))));
                    if let Some(e) = jn(h, "eff_tot") {
                        c.push(("Общая эффективность".into(), format!("{:.0} %", e), TEXT));
                    }
                    if let Some(e) = jn(h, "eratio") {
                        c.push(("Ход / просадка".into(), format!("{:.2}", e), MUTED));
                    }
                    cell_strip(ui, c);
                }
            }
            4 => {
                let b: Vec<(String, String)> = x
                    .extra
                    .iter()
                    .map(|(k, v)| {
                        let vv = match v.parse::<f64>() {
                            Ok(t) if t > 1.0e9 && t < 2.5e9 && t.fract() == 0.0 => fmt_dt(t as i64, tz),
                            _ => v.clone(),
                        };
                        (k.clone(), vv)
                    })
                    .collect();
                let maxh = (ui.ctx().screen_rect().height() * 0.42).max(220.0);
                ui.add_space(4.0);
                egui::ScrollArea::vertical().id_salt("allf_sc").max_height(maxh).auto_shrink([false, true]).show(ui, |ui| {
                    ui.horizontal_top(|ui| {
                        ui.add_space(11.0);
                        ui.vertical(|ui| crate::razbor::all_fields(ui, &b));
                    });
                });
            }
            _ => {}
        }
    }

    fn chart_fx_sim(&self, x: &Trade, y: &Leg) -> Option<FxSim> {
        fx_sim(&self.chart, x, y)
    }
    fn report_window(&mut self, ctx: &egui::Context) {
        let key = self.version.clone();
        if self.report_md.as_ref().map(|r| r.0 != key).unwrap_or(true) {
            let txt = ["otchet.md", "otchet.txt"].iter().find_map(|e| std::fs::read_to_string(self.root.join("d").join(format!("{}.{}", key, e))).ok()).unwrap_or_default();
            self.report_md = Some((key.clone(), txt));
        }
        let md = self.report_md.as_ref().map(|r| r.1.clone()).unwrap_or_default();
        let v = self.cat.versions.iter().find(|v| v.key == key).cloned();
        let t = self.trades.clone();
        let rows = self.rows.clone();
        let tz = self.tz();
        let usd = |p: f64| p / 100.0 * self.s.margin * self.s.leverage;
        // aggregate helper: (n, wins, sum, stops, takes)
        #[derive(Default, Clone)]
        struct Ag { n: usize, w: usize, sum: f64, st: usize, tk: usize, dd: f64, cu: f64, pk: f64 }
        let add = |a: &mut Ag, x: &Trade| {
            let u = usd(x.leg.p);
            a.n += 1;
            if x.leg.p > 0.0 { a.w += 1 }
            a.sum += u;
            a.cu += u;
            a.pk = a.pk.max(a.cu);
            a.dd = a.dd.max(a.pk - a.cu);
            if x.leg.why == "stop" { a.st += 1 }
            if x.leg.why == "take" { a.tk += 1 }
        };
        let mut by_t = rows.clone();
        by_t.sort_by_key(|i| t[*i].leg.t);
        let mut all = Ag::default();
        let mut months: std::collections::BTreeMap<i32, Ag> = std::collections::BTreeMap::new();
        let mut sides: std::collections::BTreeMap<String, Ag> = std::collections::BTreeMap::new();
        let mut whys: std::collections::BTreeMap<String, Ag> = std::collections::BTreeMap::new();
        let mut fxd: std::collections::BTreeMap<String, Ag> = std::collections::BTreeMap::new();
        let mut fx_plan = (0usize, 0.0f64);
        for &i in &by_t {
            let x = &t[i];
            add(&mut all, x);
            add(months.entry(ym_of(x.leg.t, tz)).or_default(), x);
            add(sides.entry(if x.side == 1 { "лонг".into() } else { "шорт".into() }).or_default(), x);
            add(whys.entry(why_name(&x.leg.why).to_string()).or_default(), x);
            if let Some(f) = &x.fx {
                let en = jn(f, "en").unwrap_or(0.0) > 0.5;
                add(fxd.entry(if en { "формула: ВХОДИТЬ".into() } else { "формула: пропустить".into() }).or_default(), x);
                if en {
                    if let Some(rp) = jn(f, "rp") {
                        fx_plan.0 += 1;
                        fx_plan.1 += rp;
                    }
                }
            }
        }
        let mut open = true;
        egui::Window::new("Отчёт по версии").open(&mut open).default_size(vec2(900.0, 760.0)).resizable(true).collapsible(false).show(ctx, |ui| {
            egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                if let Some(v) = &v {
                    ui.label(RichText::new(if v.title.is_empty() { &v.key } else { &v.title }).font(bold(16.0)).color(TEXT));
                    ui.label(RichText::new(format!("{} · ключ {} · {} сделок в файле", v.group, v.key, t.len())).size(11.5).color(FAINT));
                    if !v.desc.is_empty() {
                        ui.add_space(4.0);
                        ui.label(RichText::new(&v.desc).size(12.5).color(MUTED));
                    }
                }
                ui.add_space(6.0);
                ui.label(RichText::new(format!("Цифры по сделкам, которые сейчас проходят фильтры: {} из {}. USDT на {} × плечо {}, после комиссии.", rows.len(), t.len(), self.s.margin, self.s.leverage)).size(11.5).color(FAINT));
                ui.add_space(6.0);
                let table = |ui: &mut egui::Ui, id: &str, head: &str, list: Vec<(String, Ag)>| {
                    ui.add_space(6.0);
                    ui.label(RichText::new(head.to_uppercase()).font(bold(10.5)).color(ACCENT));
                    egui::Grid::new(id).striped(true).min_col_width(84.0).spacing(vec2(14.0, 5.0)).show(ui, |ui| {
                        ui.add_sized([170.0, 16.0], egui::Label::new(""));
                        for h in ["Сделок", "В плюс", "Сумма, USDT", "Средняя", "Просадка", "Стопы", "Тейки"] {
                            ui.label(RichText::new(h).font(bold(11.0)).color(FAINT));
                        }
                        ui.end_row();
                        for (k, a) in list {
                            let n = a.n.max(1) as f64;
                            let c = if a.sum > 0.0 { GREEN } else if a.sum < 0.0 { RED } else { TEXT };
                            ui.add_sized([170.0, 18.0], egui::Label::new(RichText::new(k).color(TEXT)).truncate());
                            ui.label(a.n.to_string());
                            ui.label(format!("{:.0} %", a.w as f64 / n * 100.0));
                            ui.label(RichText::new(signed(a.sum)).color(c).font(bold(13.0)));
                            ui.label(RichText::new(format!("{:+.2}", a.sum / n)).color(c));
                            ui.label(RichText::new(format!("−{:.1}", a.dd)).color(MUTED));
                            ui.label(format!("{:.0} %", a.st as f64 / n * 100.0));
                            ui.label(format!("{:.0} %", a.tk as f64 / n * 100.0));
                            ui.end_row();
                        }
                    });
                };
                table(ui, "rep_all", "Итог", vec![("Все".into(), all.clone())]);
                table(ui, "rep_m", "По месяцам", months.into_iter().map(|(m, a)| (month_name(m), a)).collect());
                table(ui, "rep_s", "По стороне", sides.into_iter().collect());
                table(ui, "rep_w", "По выходу", whys.into_iter().collect());
                if !fxd.is_empty() {
                    table(ui, "rep_f", "По решению формулы", fxd.into_iter().collect());
                    if fx_plan.0 > 0 {
                        ui.label(RichText::new(format!("План формулы на её «ВХОДИТЬ» по факту: {} сделок, {} USDT", fx_plan.0, signed(fx_plan.1))).size(12.0).color(MUTED));
                    }
                }
                if !md.trim().is_empty() {
                    ui.add_space(10.0);
                    ui.label(RichText::new("ОТЧЁТ ТРЕДА").font(bold(10.5)).color(ACCENT));
                    ui.add_space(2.0);
                    for line in md.lines() {
                        let l = line.trim_end();
                        if let Some(h) = l.strip_prefix("#") {
                            ui.label(RichText::new(h.trim_start_matches('#').trim()).font(bold(14.0)).color(TEXT));
                        } else if l.is_empty() {
                            ui.add_space(4.0);
                        } else {
                            ui.label(RichText::new(l.replace("**", "")).size(12.5).color(MUTED));
                        }
                    }
                } else {
                    ui.add_space(8.0);
                    ui.label(RichText::new(format!("Текстового отчёта для этой версии нет (файл d\\{}.otchet.md).", key)).size(11.0).color(FAINT));
                }
            });
        });
        if !open {
            self.show_report = false;
        }
    }

    fn central(&mut self, ctx: &egui::Context) {
        egui::CentralPanel::default().frame(egui::Frame::new().fill(BG).inner_margin(egui::Margin::symmetric(0, 0))).show(ctx, |ui| {
            let panel = ui.max_rect();
            let mut top = ui.new_child(egui::UiBuilder::new().max_rect(Rect::from_min_max(panel.min + vec2(10.0, 6.0), pos2(panel.right() - 10.0, panel.bottom()))).layout(Layout::top_down(Align::Min)));
            top.set_clip_rect(panel);
            top.set_max_width(panel.width() - 20.0);
            self.chart_bar(&mut top);
            top.add_space(2.0);
            self.info_panel(&mut top);
            let used = top.min_rect().bottom() + 4.0;
            let full = Rect::from_min_max(pos2(panel.left(), used), panel.max);
            let tb_rect = Rect::from_min_size(full.min, vec2(44.0, full.height()));
            let ch_rect = Rect::from_min_max(pos2(full.left() + 44.0, full.top()), full.max);
            ui.painter().rect_filled(tb_rect, 0.0, BG);
            ui.painter().line_segment([tb_rect.right_top(), tb_rect.right_bottom()], Stroke::new(1.0, LINE));
            ui.painter().line_segment([full.left_top(), full.right_top()], Stroke::new(1.0, LINE));
            let mut tbui = ui.new_child(egui::UiBuilder::new().max_rect(tb_rect).layout(Layout::top_down(Align::Center)));
            self.draw_toolbar(&mut tbui);
            self.chart_area(ui, ch_rect);
        });
    }

    fn chart_area(&mut self, ui: &mut egui::Ui, full: Rect) {
        let resp = ui.interact(full, ui.id().with("chart"), Sense::click_and_drag());
        let p = ui.painter_at(full);
        self.chart.plot = Rect::from_min_max(full.min, pos2(full.right() - AXIS_W, full.bottom() - AXIS_H));
        let sym_ok = self.cur_trade().map(|x| x.sym == self.chart.sym).unwrap_or(false) && !self.chart.bars.is_empty();
        if !sym_ok {
            p.rect_filled(full, 0.0, CHART_BG);
            let msg = if self.loading.is_some() {
                "Загружаю сделки…".to_string()
            } else if self.rows.is_empty() {
                "Сделок нет".to_string()
            } else if let Some(s) = &self.candles_loading {
                format!("Загружаю свечи {s}…")
            } else if let Some(x) = self.cur_trade() {
                if self.candles.get(&x.sym).map(|b| b.is_empty()).unwrap_or(false) {
                    format!("Нет свечей для {} (нет файлов в папке k5\\{})", x.sym, x.sym)
                } else {
                    "Выбери сделку".into()
                }
            } else {
                "Выбери сделку в списке".into()
            };
            p.text(full.center(), Align2::CENTER_CENTER, msg, FontId::proportional(15.0), MUTED);
            if let Some(x) = self.cur_trade().cloned() {
                if self.candles.contains_key(&x.sym) && self.chart.sym != x.sym {
                    self.ensure_candles(&x.sym);
                }
            }
            return;
        }
        if self.need_frame {
            if let Some((x, y, _)) = self.cur_leg() {
                if x.fc.is_some() {
                    // forecast: two days before the moment, the 24 h of the forecast and a little more
                    self.chart.frame_range(y.t - 48 * 3600, y.t + 26 * 3600);
                } else {
                    self.chart.frame_trade(y.t, y.t_out);
                }
            }
            self.need_frame = false;
        }
        // ----- input -----
        let sym = self.chart.sym.clone();
        let used = self.ed.handle(ui, &resp, &mut self.chart, Ctx { sym: &sym, store: &mut self.store });
        let hover = resp.hover_pos();
        let price_axis = Rect::from_min_max(pos2(self.chart.plot.right(), full.top()), pos2(full.right(), self.chart.plot.bottom()));
        let time_axis = Rect::from_min_max(pos2(full.left(), self.chart.plot.bottom()), pos2(self.chart.plot.right(), full.bottom()));
        let press_origin = ui.input(|i| i.pointer.press_origin());
        if resp.dragged() && !used && self.ed.tool == Tool::None {
            let d = resp.drag_delta();
            match press_origin {
                Some(o) if price_axis.contains(o) => self.chart.scale_price(d.y),
                Some(o) if time_axis.contains(o) => {
                    let f = (1.0 + d.x as f64 * 0.01).clamp(0.5, 2.0);
                    let x = self.chart.plot.right();
                    self.chart.zoom_at(x, f);
                }
                _ => {
                    if self.ed.panning || self.ed.sel.is_none() {
                        self.chart.pan(d);
                    }
                }
            }
        }
        if resp.drag_stopped() {
            self.chart.end_drag();
        }
        if resp.double_clicked() {
            if let Some(h) = hover {
                if price_axis.contains(h) {
                    self.chart.auto_y = true;
                } else if time_axis.contains(h) {
                    self.need_frame = true;
                }
            }
        }
        if resp.hovered() {
            let (scroll, zoom, shift) = ui.input(|i| (i.smooth_scroll_delta, i.zoom_delta(), i.modifiers.shift));
            if let Some(h) = hover {
                if zoom != 1.0 {
                    self.chart.zoom_at(h.x, zoom as f64);
                } else if scroll.y != 0.0 || scroll.x != 0.0 {
                    if shift || scroll.x.abs() > scroll.y.abs() {
                        let dx = if scroll.x != 0.0 { scroll.x } else { scroll.y };
                        self.chart.pan(vec2(dx, 0.0));
                    } else if price_axis.contains(h) {
                        self.chart.scale_price(-scroll.y * 0.5);
                    } else {
                        let f = (1.0 + scroll.y as f64 * 0.0025).clamp(0.6, 1.6);
                        self.chart.zoom_at(if self.chart.plot.contains(h) { h.x } else { self.chart.plot.right() }, f);
                    }
                }
            }
            if let Some(h) = hover {
                if price_axis.contains(h) {
                    ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeVertical);
                } else if time_axis.contains(h) {
                    ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
                } else if self.ed.tool == Tool::None && resp.dragged() && self.ed.panning {
                    ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
                }
            }
        }
        let cur_fc = self.cur_trade().filter(|x| x.fc.is_some()).cloned();
        let fc_fact = cur_fc.as_ref().map(|x| self.fc_fact(x));
        self.chart.extra_y = match (&cur_fc, &fc_fact) {
            (Some(x), Some(f)) => crate::prognoz::prices(x, f),
            _ => vec![],
        };
        self.chart.autoscale();
        // forecast version: a click on a candle shows the forecast made at that moment
        if cur_fc.is_some() && resp.clicked() && !used && self.ed.tool == Tool::None {
            if let Some(bi) = hover.and_then(|h| if self.chart.plot.contains(h) { self.chart.bar_at_x(h.x) } else { None }) {
                let tb = self.chart.bars[bi].t + self.chart.tf; // forecast made at the close of the clicked candle
                let sym = self.chart.sym.clone();
                let best = self.rows.iter().enumerate().filter(|(_, &j)| self.trades[j].sym == sym && self.trades[j].leg.t <= tb).max_by_key(|(_, &j)| self.trades[j].leg.t).map(|(i, _)| i);
                if let Some(i) = best {
                    self.sel = Some(i);
                    self.scroll_to = true;
                }
            }
        }
        // ----- paint -----
        self.chart.paint_grid_axes(&p, full);
        let plot_p = ui.painter_at(self.chart.plot);
        if let Some((x, y, rn)) = self.cur_leg().filter(|c| c.0.fc.is_none()) {
            if self.s.ly_trade {
                paint_trade_zones(&plot_p, &self.chart, &x, &y, rn);
            }
        }
        self.chart.paint_candles(&plot_p);
        if let (Some(x), Some(f)) = (&cur_fc, &fc_fact) {
            crate::prognoz::paint(&plot_p, &self.chart, x, f, self.tz());
        } else if let Some((x, y, rn)) = self.cur_leg() {
            paint_trade(&plot_p, &self.chart, &x, &y, rn, self.usd(y.p), (self.s.ly_trade, self.s.ly_fig, self.s.ly_fx, self.s.ly_hz));
            if self.s.ly_trade {
                paint_trade_axis(&p, &self.chart, &y);
            }
        }
        self.ed.paint(&plot_p, &self.chart, &self.store, &sym);
        // crosshair
        self.hover_bar = None;
        if let Some(h) = hover {
            if self.chart.plot.contains(h) {
                let bi = self.chart.bar_at_x(h.x);
                self.hover_bar = bi;
                let x = bi.map(|i| self.chart.x_of_l(i as f64)).unwrap_or(h.x);
                let cs = Stroke::new(1.0, Color32::from_gray(120));
                p.extend(egui::Shape::dashed_line(&[pos2(x, self.chart.plot.top()), pos2(x, self.chart.plot.bottom())], cs, 4.0, 4.0));
                p.extend(egui::Shape::dashed_line(&[pos2(self.chart.plot.left(), h.y), pos2(self.chart.plot.right(), h.y)], cs, 4.0, 4.0));
                axis_label(&p, pos2(self.chart.plot.right(), h.y), &self.chart.fmt_p(self.chart.p_of_y(h.y)), Color32::from_rgb(0x36, 0x3a, 0x45), TEXT, true);
                let t = bi.map(|i| self.chart.bars[i].t as f64).unwrap_or_else(|| self.chart.t_of_x(h.x));
                axis_label(&p, pos2(x, self.chart.plot.bottom() + 3.0), &fmt_dt(t as i64, self.tz()), Color32::from_rgb(0x36, 0x3a, 0x45), TEXT, false);
            }
        }
        self.header(&p);
        self.style_bar(ui);
        // floating text editor
        self.text_editor(ui.ctx());
    }

    fn header(&self, p: &egui::Painter) {
        let ch = &self.chart;
        let i = self.hover_bar.or_else(|| {
            let (_, b) = ch.visible_range();
            if ch.bars.is_empty() { None } else { Some(b) }
        });
        let Some(i) = i else { return };
        let b = ch.bars[i];
        let x0 = ch.plot.left() + 10.0;
        let mut y = ch.plot.top() + 8.0;
        let font = FontId::proportional(12.5);
        let mut x = x0;
        let mut put = |p: &egui::Painter, x: &mut f32, y: f32, t: &str, c: Color32, f: FontId| {
            let g = p.layout_no_wrap(t.to_string(), f, c);
            let w = g.size().x;
            p.galley(pos2(*x, y), g, c);
            *x += w + 6.0;
        };
        put(p, &mut x, y, &format!("{}USDT", ch.sym), TEXT, bold(14.0));
        put(p, &mut x, y + 1.0, &format!("Бессрочный · {} · Binance", tf_name(ch.tf)), MUTED, font.clone());
        x += 8.0;
        let col = if b.c >= b.o { UP } else { DOWN };
        for (k, v) in [("О", b.o), ("М", b.h), ("Мин", b.l), ("З", b.c)] {
            put(p, &mut x, y + 1.0, k, MUTED, font.clone());
            x -= 3.0;
            put(p, &mut x, y + 1.0, &ch.fmt_p(v), col, font.clone());
        }
        let chg = if i > 0 { (b.c / ch.bars[i - 1].c - 1.0) * 100.0 } else { 0.0 };
        put(p, &mut x, y + 1.0, &format!("{:+.2} %", chg), col, font.clone());
        if ch.ind.volume {
            put(p, &mut x, y + 1.0, "Объём", MUTED, font.clone());
            x -= 3.0;
            let v = b.v;
            let vs = if v >= 1e9 { format!("{:.2} млрд", v / 1e9) } else if v >= 1e6 { format!("{:.2} млн", v / 1e6) } else if v >= 1e3 { format!("{:.1} тыс", v / 1e3) } else { format!("{:.0}", v) };
            put(p, &mut x, y + 1.0, &vs, MUTED, font.clone());
        }
        y += 22.0;
        for (n, v, c) in ch.indicator_values(i) {
            let mut x = x0;
            put(p, &mut x, y, &n, MUTED, FontId::proportional(12.0));
            put(p, &mut x, y, &v, c, FontId::proportional(12.0));
            y += 19.0;
        }
        // legend of program lines
        if let Some((tr, _, rn)) = self.cur_leg() {
            let mut x = x0;
            let mut leg: Vec<(Color32, &str, bool)> = if tr.fc.is_some() {
                vec![(crate::prognoz::C_FC, "сеть: обычно", false), (crate::prognoz::C_FC, "коридор плохо–хорошо", true), (crate::prognoz::C_FACT, "факт", false), (GREEN, "макс. вверх", false), (RED, "макс. вниз", false)]
            } else {
                vec![(C_ENTRY, "вход", false), (C_STOP, "стоп", false), (C_TAKE, "тейк", false)]
            };
            if !rn && tr.fc.is_none() {
                if !tr.lines.is_empty() || tr.evl.is_some() {
                    leg.push((C_FIG, "линии фигуры / канала", false));
                }
                if !tr.kas.is_empty() {
                    leg.push((C_TOUCH, "касания", false));
                }
                if !tr.zn.is_empty() {
                    leg.push((C_ZONE, "зоны разворотов", false));
                }
                if !tr.lv.is_empty() {
                    leg.push((C_LEVEL, "уровни", true));
                }
                if !tr.leg.tp.is_empty() {
                    leg.push((C_TRAIL, "подтянутый стоп", false));
                }
            }
            for (c, t, dash) in leg {
                if dash {
                    p.extend(egui::Shape::dashed_line(&[pos2(x, y + 8.0), pos2(x + 16.0, y + 8.0)], Stroke::new(2.0, c), 3.0, 3.0));
                } else {
                    p.line_segment([pos2(x, y + 8.0), pos2(x + 16.0, y + 8.0)], Stroke::new(2.5, c));
                }
                x += 20.0;
                put(p, &mut x, y, t, MUTED, FontId::proportional(11.5));
                x += 6.0;
            }
        }
        if let Some((m, t)) = &self.toast {
            if t.elapsed().as_secs() < 6 {
                let g = p.layout(m.clone(), FontId::proportional(13.0), TEXT, 520.0);
                let sz = g.size() + vec2(24.0, 16.0);
                let r = Rect::from_min_size(pos2(ch.plot.right() - sz.x - 14.0, ch.plot.bottom() - sz.y - 14.0), sz);
                p.rect_filled(r, 8.0, CARD2);
                p.rect_stroke(r, 8.0, Stroke::new(1.0, ACCENT.gamma_multiply(0.6)), egui::StrokeKind::Inside);
                p.galley(r.min + vec2(12.0, 8.0), g, TEXT);
            }
        }
        if !self.ed.status.is_empty() || self.ed.tool != Tool::None {
            let msg = if self.ed.tool != Tool::None { format!("{}: {} Esc отменяет.", self.ed.tool.name(), self.ed.tool.hint()) } else { self.ed.status.clone() };
            let g = p.layout_no_wrap(msg, FontId::proportional(12.5), TEXT);
            let r = Rect::from_center_size(pos2(ch.plot.center().x, ch.plot.bottom() - 22.0), g.size() + vec2(20.0, 10.0));
            p.rect_filled(r, 6.0, Color32::from_rgba_unmultiplied(30, 30, 28, 230));
            p.galley(r.min + vec2(10.0, 5.0), g, TEXT);
        }
        if let Some(t) = self.store.saved_at {
            if t.elapsed().as_secs_f32() < 1.6 {
                p.text(pos2(ch.plot.right() - 10.0, ch.plot.top() + 10.0), Align2::RIGHT_TOP, "рисунки сохранены", FontId::proportional(11.5), FAINT);
            }
        }
    }

    // TradingView-like floating bar for the selected drawing
    fn style_bar(&mut self, ui: &mut egui::Ui) {
        let sym = self.chart.sym.clone();
        let Some(si) = self.ed.sel else { return };
        let Some(o) = self.store.map.get(&sym).and_then(|v| v.get(si)).cloned() else { return };
        let pos = pos2(self.chart.plot.right() - 10.0, self.chart.plot.top() + 46.0);
        egui::Area::new(egui::Id::new("style_bar")).order(egui::Order::Foreground).pivot(Align2::RIGHT_TOP).fixed_pos(pos).show(ui.ctx(), |ui| {
            egui::Frame::new().fill(CARD).stroke(Stroke::new(1.0, LINE)).corner_radius(8).inner_margin(egui::Margin::symmetric(8, 5)).show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    ui.label(RichText::new(crate::draw::kind_name(&o.k)).size(12.0).color(MUTED));
                    ui.add_space(4.0);
                    let mut changed = false;
                    for c in PALETTE {
                        let (r, resp) = ui.allocate_exact_size(vec2(18.0, 18.0), Sense::click());
                        ui.painter().circle_filled(r.center(), 7.0, hex(c));
                        if o.c.eq_ignore_ascii_case(c) {
                            ui.painter().circle_stroke(r.center(), 9.0, Stroke::new(1.5, TEXT));
                        }
                        if resp.clicked() {
                            self.ed.color = c.to_string();
                            self.ed.width = o.w;
                            self.ed.dash = o.d;
                            changed = true;
                        }
                    }
                    ui.separator();
                    for w in [1.0f32, 2.0, 3.0, 4.0] {
                        let (r, resp) = ui.allocate_exact_size(vec2(22.0, 20.0), Sense::click());
                        if (o.w - w).abs() < 0.1 {
                            ui.painter().rect_filled(r, 4.0, ACCENT_BG);
                        }
                        ui.painter().line_segment([r.left_center() + vec2(4.0, 0.0), r.right_center() - vec2(4.0, 0.0)], Stroke::new(w, TEXT));
                        if resp.clicked() {
                            self.ed.color = o.c.clone();
                            self.ed.width = w;
                            self.ed.dash = o.d;
                            changed = true;
                        }
                    }
                    ui.separator();
                    for d in [0u8, 1, 2] {
                        let (r, resp) = ui.allocate_exact_size(vec2(24.0, 20.0), Sense::click());
                        if o.d == d {
                            ui.painter().rect_filled(r, 4.0, ACCENT_BG);
                        }
                        let a = r.left_center() + vec2(4.0, 0.0);
                        let b = r.right_center() - vec2(4.0, 0.0);
                        match d {
                            0 => { ui.painter().line_segment([a, b], Stroke::new(1.5, TEXT)); }
                            1 => { ui.painter().extend(egui::Shape::dashed_line(&[a, b], Stroke::new(1.5, TEXT), 4.0, 3.0)); }
                            _ => { ui.painter().extend(egui::Shape::dotted_line(&[a, b], TEXT, 3.0, 1.0)); }
                        }
                        if resp.clicked() {
                            self.ed.color = o.c.clone();
                            self.ed.width = o.w;
                            self.ed.dash = d;
                            changed = true;
                        }
                    }
                    if changed {
                        self.ed.apply_style_to_selected(&mut self.store, &sym);
                    }
                    ui.separator();
                    if ui.small_button("Копия").on_hover_text("Ctrl+C, Ctrl+V").clicked() {
                        self.ed.duplicate_selected(&mut self.store, &sym, &self.chart);
                    }
                    if ui.small_button(RichText::new("Удалить").color(RED)).on_hover_text("Delete").clicked() {
                        self.ed.delete_selected(&mut self.store, &sym);
                    }
                });
            });
        });
    }

    fn text_editor(&mut self, ctx: &egui::Context) {
        let sym = self.chart.sym.clone();
        let Some(te) = &mut self.ed.text_edit else { return };
        let title = if te.price { "Точная цена уровня" } else { "Текст пометки" };
        let mut done: Option<bool> = None;
        egui::Window::new(title).collapsible(false).resizable(false).anchor(Align2::CENTER_TOP, vec2(0.0, 140.0)).show(ctx, |ui| {
            let r = ui.add(egui::TextEdit::singleline(&mut te.buf).desired_width(280.0));
            r.request_focus();
            if ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                done = Some(true);
            }
            if ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                done = Some(false);
            }
            ui.horizontal(|ui| {
                if ui.button("Готово").clicked() {
                    done = Some(true);
                }
                if ui.button("Отмена").clicked() {
                    done = Some(false);
                }
            });
        });
        if let Some(ok) = done {
            self.ed.commit_text(&mut self.store, &sym, ok);
        }
    }

    fn keys(&mut self, ctx: &egui::Context) {
        if ctx.wants_keyboard_input() || self.ed.text_edit.is_some() {
            return;
        }
        let sym = self.chart.sym.clone();
        let evs = ctx.input(|i| i.events.clone());
        let mut pasted = false;
        let mut copied = false;
        for e in evs {
            let is_copy = matches!(e, egui::Event::Copy) || matches!(e, egui::Event::Key { key: egui::Key::C, pressed: true, modifiers, .. } if modifiers.command || modifiers.ctrl);
            if is_copy {
                if !copied {
                    copied = true;
                    if self.ed.copy_selected(&self.store, &sym) {
                        self.toast = Some(("Рисунок скопирован (Ctrl+V вставит)".into(), Instant::now()));
                    } else if let Some(x) = self.cur_trade().cloned() {
                        let t = format!(
                            "{} {} · вход {} {} · стоп {} · тейк {} · выход {} {} · итог {:+.2} % · версия {}",
                            x.sym, if x.side == 1 { "лонг" } else { "шорт" }, fmt_dt(x.leg.t, self.tz()), self.chart.fmt_p(x.leg.entry),
                            self.chart.fmt_p(x.leg.stop), self.chart.fmt_p(x.leg.take), fmt_dt(x.leg.t_out, self.tz()), why_name(&x.leg.why), x.leg.p, self.version
                        );
                        ctx.copy_text(t);
                        self.toast = Some(("Сделка скопирована текстом (вставь Ctrl+V куда нужно)".into(), Instant::now()));
                    }
                }
                continue;
            }
            match e {
                egui::Event::Cut => {
                    if self.ed.copy_selected(&self.store, &sym) {
                        self.ed.delete_selected(&mut self.store, &sym);
                    }
                }
                egui::Event::Paste(_) if !pasted => {
                    pasted = true;
                    let at = ctx.pointer_latest_pos();
                    self.ed.paste(&mut self.store, &sym, &self.chart, at);
                }
                egui::Event::Key { key, pressed: true, modifiers, .. } => {
                    let cmd = modifiers.command || modifiers.ctrl;
                    match key {
                        egui::Key::Z if cmd && modifiers.shift => self.ed.redo(&mut self.store),
                        egui::Key::Z if cmd => self.ed.undo(&mut self.store),
                        egui::Key::Y if cmd => self.ed.redo(&mut self.store),
                        egui::Key::D if cmd => self.ed.duplicate_selected(&mut self.store, &sym, &self.chart),
                        egui::Key::V if cmd && !pasted => {
                            pasted = true;
                            let at = ctx.pointer_latest_pos();
                            self.ed.paste(&mut self.store, &sym, &self.chart, at);
                        }
                        egui::Key::Delete | egui::Key::Backspace => self.ed.delete_selected(&mut self.store, &sym),
                        egui::Key::Escape => {
                            if self.ed.tmp.is_some() || self.ed.tool != Tool::None {
                                self.ed.set_tool(Tool::None);
                            } else {
                                self.ed.sel = None;
                            }
                            self.fly_open = None;
                        }
                        egui::Key::ArrowDown => {
                            let n = self.rows.len();
                            if let Some(s) = self.sel {
                                if s + 1 < n {
                                    self.pick(Some(s + 1));
                                }
                            }
                        }
                        egui::Key::ArrowUp => {
                            if let Some(s) = self.sel {
                                if s > 0 {
                                    self.pick(Some(s - 1));
                                }
                            }
                        }
                        egui::Key::ArrowLeft => self.chart.pan(vec2(60.0, 0.0)),
                        egui::Key::ArrowRight => self.chart.pan(vec2(-60.0, 0.0)),
                        _ => {}
                    }
                }
                _ => {}
            }
        }
    }

    fn dialogs(&mut self, ctx: &egui::Context) {
        if self.confirm_clear {
            let sym = self.chart.sym.clone();
            egui::Window::new("Стереть рисунки").collapsible(false).resizable(false).anchor(Align2::CENTER_CENTER, vec2(0.0, 0.0)).show(ctx, |ui| {
                ui.label(format!("Стереть все твои рисунки на {sym}? Ctrl+Z вернёт."));
                ui.horizontal(|ui| {
                    if ui.button(RichText::new("Стереть").color(RED)).clicked() {
                        self.ed.clear_coin(&mut self.store, &sym);
                        self.confirm_clear = false;
                    }
                    if ui.button("Отмена").clicked() {
                        self.confirm_clear = false;
                    }
                });
            });
        }
        if self.show_report {
            self.report_window(ctx);
        }
        if self.show_settings {
            let mut open = true;
            let mut apply = false;
            if let Some(d) = &mut self.settings_draft {
                egui::Window::new("Настройки").open(&mut open).collapsible(false).resizable(false).anchor(Align2::CENTER_CENTER, vec2(0.0, 0.0)).show(ctx, |ui| {
                    egui::Grid::new("set").num_columns(2).spacing(vec2(12.0, 10.0)).show(ui, |ui| {
                        ui.label("Папка данных просмотрщика");
                        ui.horizontal(|ui| {
                            ui.add(egui::TextEdit::singleline(&mut d.data_dir).hint_text(self.root.display().to_string()).desired_width(380.0));
                            #[cfg(windows)]
                            if ui.button("Выбрать…").clicked() {
                                if let Some(p) = rfd::FileDialog::new().pick_folder() {
                                    d.data_dir = p.display().to_string();
                                }
                            }
                        });
                        ui.end_row();
                        ui.label("Маржа на сделку, USDT");
                        ui.add(egui::DragValue::new(&mut d.margin).range(1.0..=100000.0).speed(1.0));
                        ui.end_row();
                        ui.label("Плечо");
                        ui.add(egui::DragValue::new(&mut d.leverage).range(1.0..=125.0).speed(0.2));
                        ui.end_row();
                        ui.label("Часовой пояс (UTC +)");
                        ui.add(egui::DragValue::new(&mut d.tz_hours).range(-12..=14));
                        ui.end_row();
                    });
                    ui.add_space(6.0);
                    ui.label(RichText::new("Итоги в USDT = результат сделки в % × маржа × плечо. Рисунки хранятся в файле risunki.json рядом с программой.").size(12.0).color(MUTED));
                    ui.add_space(6.0);
                    if ui.button("Сохранить").clicked() {
                        apply = true;
                    }
                });
            }
            if apply {
                if let Some(d) = self.settings_draft.take() {
                    let reload = d.data_dir != self.s.data_dir || d.tz_hours != self.s.tz_hours;
                    self.s.data_dir = d.data_dir;
                    self.s.margin = d.margin;
                    self.s.leverage = d.leverage;
                    self.s.tz_hours = d.tz_hours;
                    self.save_settings();
                    if reload {
                        self.root = find_root(&self.s);
                        self.cat = load_catalog(&self.root);
                        self.candles.clear();
                        let k = self.version.clone();
                        self.select_version(&k, ctx);
                    } else {
                        self.apply_filters();
                    }
                }
                open = false;
            }
            if !open {
                self.show_settings = false;
            }
        }
    }
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        while let Ok(m) = self.rx.try_recv() {
            match m {
                Msg::Trades(k, mt, r) => self.on_trades(k, mt, r),
                Msg::Candles(s, b) => self.on_candles(s, b),
            }
        }
        // open maximized. Two Windows traps: eframe shows the window only after the first frames
        // (that resets a maximize sent earlier), and with display scaling (e.g. 120 %) the window is
        // maximized first and then shrunk by the scale change (Ivan 30.11: 1600×920 on 1920×1080).
        // So: ask to maximize, then check the real size; if it is smaller than the monitor,
        // un-maximize and maximize again (Windows then uses the right scale). Max ~4 s, then leave it.
        if self.maximize_frames < 400 {
            let (maxed, mon, inner) = ctx.input(|i| (i.viewport().maximized, i.viewport().monitor_size, i.viewport().inner_rect));
            let age = self.started.elapsed().as_secs_f32();
            let full = match (mon, inner) {
                (Some(m), Some(r)) => r.width() >= m.x * 0.95 && r.height() >= m.y * 0.85,
                _ => true,
            };
            self.maximize_frames += 1;
            if age < 0.8 {
                ctx.send_viewport_cmd(egui::ViewportCommand::Maximized(true));
            } else if maxed == Some(true) && full {
                self.maximize_frames = 400;
            } else if age < 4.0 {
                // alternate: un-maximize on one frame, maximize on the next
                let on = self.maximize_frames % 2 == 0;
                if !on && maxed == Some(true) {
                    ctx.send_viewport_cmd(egui::ViewportCommand::Maximized(false));
                } else {
                    ctx.send_viewport_cmd(egui::ViewportCommand::Maximized(true));
                }
            } else {
                self.maximize_frames = 400;
                ctx.send_viewport_cmd(egui::ViewportCommand::Maximized(true));
            }
            ctx.request_repaint_after(std::time::Duration::from_millis(120));
        }
        self.check_updates(ctx);
        self.keys(ctx);
        self.top_bar(ctx);
        self.left_panel(ctx);
        self.right_panel(ctx);
        self.central(ctx);
        self.dialogs(ctx);
        self.store.save_if_needed(false);
        if self.store.dirty || self.loading.is_some() || self.candles_loading.is_some() || self.toast.as_ref().map(|t| t.1.elapsed().as_secs() < 7).unwrap_or(false) {
            ctx.request_repaint_after(std::time::Duration::from_millis(200));
        } else {
            ctx.request_repaint_after(std::time::Duration::from_secs(3));
        }
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.store.save_if_needed(true);
        self.save_settings();
    }
}

// ---------- program lines of the trade ----------
pub struct FxSim {
    pub t_out: i64,
    pub p_out: f64,
    pub label: String,
    pub hits: Vec<(i64, f64)>,
    pub stopped: bool,
}

fn fx_takes(f: &serde_json::Map<String, serde_json::Value>) -> Vec<(f64, f64)> {
    match f.get("ft") {
        Some(serde_json::Value::Array(ft)) => ft
            .iter()
            .filter_map(|t| t.as_array())
            .filter_map(|t| Some((t.first().and_then(|v| v.as_f64()).unwrap_or(100.0), t.get(1).and_then(|v| v.as_f64())?)))
            .collect(),
        _ => vec![],
    }
}

/// walk 5-minute candles after the entry with the formula's stop and takes (24 h, stop first when both in one candle)
fn fx_sim(ch: &Chart, x: &Trade, y: &Leg) -> Option<FxSim> {
    let f = x.fx.as_ref()?;
    let fs = jn(f, "fs")?;
    let mut takes = fx_takes(f);
    if takes.is_empty() {
        return None;
    }
    let sd = x.side as f64;
    takes.sort_by(|a, b| ((a.1 - y.entry) * sd).partial_cmp(&((b.1 - y.entry) * sd)).unwrap_or(std::cmp::Ordering::Equal));
    let bars: &[Bar] = if ch.base.is_empty() { &ch.bars } else { &ch.base };
    if bars.is_empty() || ch.sym != x.sym {
        return None;
    }
    let i0 = bars.partition_point(|b| b.t <= y.t);
    let end = y.t + 24 * 3600;
    let mut hits: Vec<(i64, f64)> = vec![];
    let mut k = 0usize;
    let mut last = None;
    for b in bars.iter().skip(i0) {
        if b.t > end {
            break;
        }
        last = Some(*b);
        let stop_hit = if sd > 0.0 { b.l <= fs } else { b.h >= fs };
        if stop_hit {
            let lbl = if hits.is_empty() { "стоп".to_string() } else { format!("стоп после {} тейк(а)", hits.len()) };
            return Some(FxSim { t_out: b.t, p_out: fs, label: lbl, hits, stopped: true });
        }
        while k < takes.len() {
            let tp = takes[k].1;
            let hit = if sd > 0.0 { b.h >= tp } else { b.l <= tp };
            if !hit {
                break;
            }
            hits.push((b.t, tp));
            k += 1;
        }
        if k == takes.len() {
            return Some(FxSim { t_out: b.t, p_out: takes[k - 1].1, label: "тейк".into(), hits, stopped: false });
        }
    }
    let b = last?;
    Some(FxSim { t_out: b.t, p_out: b.c, label: "по времени (24 ч)".into(), hits, stopped: false })
}

/// the formula's plan as its own dashed position box
fn paint_fx(p: &egui::Painter, ch: &Chart, x: &Trade, y: &Leg) {
    let Some(f) = &x.fx else { return };
    let Some(fs) = jn(f, "fs") else { return };
    let takes = fx_takes(f);
    if takes.is_empty() {
        return;
    }
    let en = jn(f, "en").unwrap_or(0.0) > 0.5;
    let sim = fx_sim(ch, x, y);
    let t0 = y.t as f64;
    let t1 = sim.as_ref().map(|s| s.t_out as f64).unwrap_or(t0 + 6.0 * 3600.0).max(t0 + 4.0 * ch.tf as f64);
    let (xa, xb) = (ch.x_of_t(t0), ch.x_of_t(t1));
    if !xa.is_finite() || !xb.is_finite() {
        return;
    }
    let base = Color32::from_rgb(0x4a, 0xa3, 0xff);
    let a = if en { 1.0 } else { 0.55 };
    let ye = ch.y_of_p(y.entry);
    let ys = ch.y_of_p(fs);
    let far = takes.iter().map(|t| t.1).fold(y.entry, |m, v| if (v - y.entry).abs() > (m - y.entry).abs() { v } else { m });
    let yt = ch.y_of_p(far);
    p.rect_filled(Rect::from_min_max(pos2(xa, ye.min(ys)), pos2(xb, ye.max(ys))), 0.0, DOWN.gamma_multiply(0.10 * a));
    p.rect_filled(Rect::from_min_max(pos2(xa, ye.min(yt)), pos2(xb, ye.max(yt))), 0.0, UP.gamma_multiply(0.10 * a));
    let st = Stroke::new(1.2, base.gamma_multiply(a));
    let r = Rect::from_min_max(pos2(xa, ys.min(yt).min(ye)), pos2(xb, ys.max(yt).max(ye)));
    for (u, v) in [(r.left_top(), r.right_top()), (r.right_top(), r.right_bottom()), (r.right_bottom(), r.left_bottom()), (r.left_bottom(), r.left_top())] {
        p.extend(egui::Shape::dashed_line(&[u, v], st, 5.0, 4.0));
    }
    p.extend(egui::Shape::dashed_line(&[pos2(xa, ys), pos2(xb, ys)], Stroke::new(1.5, C_STOP.gamma_multiply(a)), 6.0, 4.0));
    for (_, tp) in &takes {
        let y2 = ch.y_of_p(*tp);
        p.extend(egui::Shape::dashed_line(&[pos2(xa, y2), pos2(xb, y2)], Stroke::new(1.5, C_TAKE.gamma_multiply(a)), 6.0, 4.0));
    }
    let f11 = FontId::proportional(11.0);
    let tag = |yy: f32, txt: String, c: Color32| {
        let g = p.layout_no_wrap(txt, f11.clone(), Color32::WHITE);
        let rr = Rect::from_min_size(pos2(xb + 4.0, yy - g.size().y / 2.0 - 2.0), g.size() + vec2(8.0, 4.0));
        p.rect_filled(rr, 3.0, c.gamma_multiply(0.85 * a));
        p.galley(rr.min + vec2(4.0, 2.0), g, Color32::WHITE);
    };
    tag(ys, format!("стоп формулы {}", g5(fs)), C_STOP);
    for (sh, tp) in &takes {
        tag(ch.y_of_p(*tp), if *sh > 0.0 && *sh < 100.0 { format!("тейк формулы {:.0} % {}", sh, g5(*tp)) } else { format!("тейк формулы {}", g5(*tp)) }, C_TAKE);
    }
    // header pill above the box
    let rp = jn(f, "rp");
    let head = format!("ФОРМУЛА: {} · {}{}", if en { "ВХОДИТЬ" } else { "ПРОПУСТИТЬ" }, if x.side == 1 { "лонг" } else { "шорт" }, rp.map(|v| format!(" · итог плана {} USDT", signed(v))).unwrap_or_default());
    let g = p.layout_no_wrap(head, bold(11.0), Color32::WHITE);
    let hr = Rect::from_min_size(pos2(xa, r.bottom() + 14.0), g.size() + vec2(10.0, 5.0));
    p.rect_filled(hr, 4.0, if en { base.gamma_multiply(0.9) } else { Color32::from_gray(90) });
    p.galley(hr.min + vec2(5.0, 2.5), g, Color32::WHITE);
    // take hits and exit
    if let Some(sm) = sim {
        for (t, pr) in &sm.hits {
            let c = pos2(ch.x_of_t(*t as f64), ch.y_of_p(*pr));
            p.circle_filled(c, 4.0, C_TAKE.gamma_multiply(a));
        }
        let c = pos2(ch.x_of_t(sm.t_out as f64), ch.y_of_p(sm.p_out));
        let col = if sm.stopped { C_STOP } else { C_TAKE };
        let d = 6.0;
        p.add(egui::Shape::convex_polygon(vec![c + vec2(0.0, -d), c + vec2(d, 0.0), c + vec2(0.0, d), c + vec2(-d, 0.0)], col.gamma_multiply(a), Stroke::new(1.0, Color32::WHITE)));
        p.text(c + vec2(0.0, if sm.stopped == (x.side == 1) { 10.0 } else { -10.0 }), if sm.stopped == (x.side == 1) { Align2::CENTER_TOP } else { Align2::CENTER_BOTTOM }, format!("выход формулы: {}", sm.label), bold(11.0), col);
    }
}

fn seg(p: &egui::Painter, ch: &Chart, t0: f64, p0: f64, t1: f64, p1: f64, c: Color32, w: f32, dash: bool, label: Option<&str>) {
    let a = pos2(ch.x_of_t(t0), ch.y_of_p(p0));
    let b = pos2(ch.x_of_t(t1), ch.y_of_p(p1));
    if !a.x.is_finite() || !b.x.is_finite() || !a.y.is_finite() || !b.y.is_finite() {
        return;
    }
    if dash {
        p.extend(egui::Shape::dashed_line(&[a, b], Stroke::new(w, c), 6.0, 4.0));
    } else {
        p.line_segment([a, b], Stroke::new(w, c));
    }
    if let Some(l) = label {
        let g = p.layout_no_wrap(l.to_string(), FontId::proportional(11.5), c);
        let x = (b.x + 6.0).min(ch.plot.right() - g.size().x - 6.0);
        p.galley(pos2(x, b.y - g.size().y - 2.0), g, c);
    }
}

fn paint_trade_zones(p: &egui::Painter, ch: &Chart, _x: &Trade, y: &Leg, _rn: bool) {
    // soft band over the life of the trade
    let a = ch.x_of_t(y.t as f64);
    let b = ch.x_of_t(y.t_out.max(y.t) as f64).max(a + 2.0);
    let c = if y.p > 0.0 { UP } else { DOWN };
    p.rect_filled(Rect::from_min_max(pos2(a, ch.plot.top()), pos2(b, ch.plot.bottom())), 0.0, c.gamma_multiply(0.05));
}

fn paint_trade(p: &egui::Painter, ch: &Chart, x: &Trade, y: &Leg, rn: bool, usd: f64, ly: (bool, bool, bool, bool)) {
    let (ly_trade, ly_fig, ly_fx, ly_hz) = ly;
    let ts = (x.tn.unwrap_or(y.t).min(y.t) - 6 * 3600) as f64;
    let tr = ((y.t_out.max(y.t + 12 * 3600)) + 6 * 3600) as f64;
    let te = match x.ta {
        Some(ta) => ta.max(y.t_out) as f64,
        None => y.t_out.max(y.t + 86400) as f64,
    };
    if !rn && ly_fig {
        for &l in &x.lv {
            let yy = ch.y_of_p(l);
            if yy > ch.plot.top() && yy < ch.plot.bottom() {
                p.extend(egui::Shape::dashed_line(&[pos2(ch.plot.left(), yy), pos2(ch.plot.right(), yy)], Stroke::new(1.0, C_LEVEL), 5.0, 5.0));
            }
        }
        for (a, b, n) in &x.zn {
            let xa = ch.x_of_t(ts - 10.0 * 86400.0);
            let xb = ch.x_of_t(te);
            let (ya, yb) = (ch.y_of_p(*a), ch.y_of_p(*b));
            let r = Rect::from_min_max(pos2(xa, ya.min(yb)), pos2(xb, ya.max(yb).max(ya.min(yb) + 1.0)));
            p.rect_filled(r, 0.0, C_ZONE.gamma_multiply(0.07));
            p.rect_stroke(r, 0.0, Stroke::new(1.0, C_ZONE.gamma_multiply(0.55)), egui::StrokeKind::Inside);
            if let Some(n) = n {
                p.text(pos2(xa + 3.0, r.top() - 3.0), Align2::LEFT_BOTTOM, format!("{n} кас."), FontId::proportional(11.0), C_ZONE);
            }
        }
        for l in &x.lines {
            seg(p, ch, l[0], l[1], te, l[1] + l[2] * (te - l[0]), C_FIG, 2.0, false, None);
        }
        for (t, pr, n, sd) in &x.kas {
            let c = pos2(ch.x_of_t(*t as f64), ch.y_of_p(*pr));
            if !c.x.is_finite() || !c.y.is_finite() {
                continue;
            }
            p.circle_stroke(c, 5.0, Stroke::new(1.5, C_TOUCH));
            p.text(pos2(c.x, if *sd == 1 { c.y + 9.0 } else { c.y - 9.0 }), if *sd == 1 { Align2::CENTER_TOP } else { Align2::CENTER_BOTTOM }, n.to_string(), bold(12.5), C_TOUCH);
        }
        if let Some(e) = x.evl {
            if x.lines.is_empty() {
                let a1 = e[0].min(e[3]) - 3.0 * 86400.0;
                seg(p, ch, a1, e[1] + e[2] * (a1 - e[0]), te, e[1] + e[2] * (te - e[0]), C_BROKEN, 3.0, false, Some("пробитая линия"));
            }
        }
        if let Some(cl) = x.cl {
            seg(p, ch, ts - 4.0 * 86400.0, cl, te, cl, C_BROKEN, 2.0, true, Some("уровень входа"));
        }
        if let Some(ta) = x.ta {
            let xt = ch.x_of_t(ta as f64);
            p.extend(egui::Shape::dashed_line(&[pos2(xt, ch.plot.top()), pos2(xt, ch.plot.bottom())], Stroke::new(1.0, C_FIG.gamma_multiply(0.6)), 3.0, 4.0));
            p.text(pos2(xt + 4.0, ch.plot.bottom() - 6.0), Align2::LEFT_BOTTOM, "конец треугольника", FontId::proportional(11.0), C_FIG);
        }
        if let Some(e0) = x.en0 {
            seg(p, ch, ts, e0, tr, e0, MUTED, 1.0, true, Some(&format!("вход v33 {}", g5(e0))));
        }
    }
    if !rn && ly_fx {
        paint_fx(p, ch, x, y);
    }
    if !rn && ly_hz {
        if let Some(ip) = x.fx.as_ref().and_then(|f| f.get("hz")).and_then(|h| h.as_object()).and_then(|h| jn(h, "in_pct")) {
            if ip > 0.0 {
                let pr = y.entry * (1.0 - x.side as f64 * ip / 100.0);
                seg(p, ch, ts, pr, y.t as f64, pr, Color32::from_rgb(0x67, 0xe8, 0xf9), 1.2, true, Some(&format!("идеальный вход {}", g5(pr))));
            }
        }
    }
    if !ly_trade {
        return;
    }
    seg(p, ch, ts, y.entry, tr, y.entry, C_ENTRY, 2.0, false, Some(&format!("вход {}", g5(y.entry))));
    if y.tp.len() > 1 {
        for w in y.tp.windows(2) {
            seg(p, ch, w[0].0 as f64, w[0].1, w[1].0 as f64, w[0].1, C_TRAIL, 2.0, false, None);
            if w[1].1 != w[0].1 {
                seg(p, ch, w[1].0 as f64, w[0].1, w[1].0 as f64, w[1].1, C_TRAIL, 2.0, false, None);
            }
        }
        let l = y.tp[y.tp.len() - 1];
        seg(p, ch, l.0 as f64, l.1, (l.0 + 3600) as f64, l.1, C_TRAIL, 2.0, false, Some(&format!("подтянутый стоп {}", g5(l.1))));
    }
    seg(p, ch, ts, y.stop, tr, y.stop, C_STOP, 2.0, false, Some(&format!("стоп {}", g5(y.stop))));
    if !rn && x.tk.len() == 3 {
        seg(p, ch, ts, x.tk[0], tr, x.tk[0], C_TAKE, 2.0, true, Some("часть 1"));
        seg(p, ch, ts, x.tk[1], tr, x.tk[1], C_TAKE, 2.0, true, Some("часть 2"));
        seg(p, ch, ts, x.tk[2], tr, x.tk[2], C_TAKE, 2.0, false, Some("часть 3"));
    } else {
        if let Some(t1) = y.t1.filter(|t1| (t1 - y.take).abs() > 1e-12) {
            seg(p, ch, ts, t1, tr, t1, C_TAKE, 2.0, true, Some(&format!("половина {}", g5(t1))));
        }
        seg(p, ch, ts, y.take, tr, y.take, C_TAKE, 2.0, false, Some(&format!("тейк {}", g5(y.take))));
    }
    // markers: limit placed, entry arrow, exit
    let side = x.side;
    let bar_y = |t: i64, above: bool| -> Option<Pos2> {
        let l = ch.lg_of(t as f64).floor();
        if l < 0.0 || l as usize >= ch.bars.len() {
            return None;
        }
        let b = ch.bars[l as usize];
        let xx = ch.x_of_l(l);
        Some(if above { pos2(xx, ch.y_of_p(b.h) - 8.0) } else { pos2(xx, ch.y_of_p(b.l) + 8.0) })
    };
    if !rn {
        if let Some(tn) = x.tn.filter(|tn| *tn != y.t) {
            if let Some(c) = bar_y(tn, side != 1) {
                p.circle_filled(c, 4.0, MUTED);
                p.text(pos2(c.x, if side == 1 { c.y + 7.0 } else { c.y - 7.0 }), if side == 1 { Align2::CENTER_TOP } else { Align2::CENTER_BOTTOM }, "лимитка", FontId::proportional(11.0), MUTED);
            }
        }
    }
    if let Some(c) = bar_y(y.t, side != 1) {
        let d = if side == 1 { 1.0 } else { -1.0 };
        let tip = pos2(c.x, c.y + if side == 1 { 0.0 } else { 0.0 });
        let pts = vec![tip, pos2(tip.x - 6.0, tip.y + 10.0 * d), pos2(tip.x + 6.0, tip.y + 10.0 * d)];
        p.add(egui::Shape::convex_polygon(pts, C_ENTRY, Stroke::NONE));
        p.text(pos2(c.x, tip.y + 13.0 * d), if side == 1 { Align2::CENTER_TOP } else { Align2::CENTER_BOTTOM }, if side == 1 { "лонг" } else { "шорт" }, bold(11.5), C_ENTRY);
    }
    if let Some(c) = bar_y(y.t_out, side == 1) {
        let col = if y.p > 0.0 { C_TAKE } else { C_STOP };
        p.rect_filled(Rect::from_center_size(c, vec2(8.0, 8.0)), 1.0, col);
        let d = if side == 1 { -1.0 } else { 1.0 };
        let txt = format!("{} {}", why_short(&y.why), signed(usd));
        p.text(pos2(c.x, c.y + 8.0 * d), if side == 1 { Align2::CENTER_BOTTOM } else { Align2::CENTER_TOP }, txt, bold(11.5), col);
    }
}

fn paint_trade_axis(p: &egui::Painter, ch: &Chart, y: &Leg) {
    let dark = Color32::from_rgb(20, 20, 19);
    let mut lv = vec![(y.entry, C_ENTRY), (y.stop, C_STOP), (y.take, C_TAKE)];
    if let Some(t1) = y.t1.filter(|t1| (t1 - y.take).abs() > 1e-12) {
        lv.push((t1, C_TAKE));
    }
    for (v, c) in lv {
        let yy = ch.y_of_p(v);
        if yy > ch.plot.top() + 6.0 && yy < ch.plot.bottom() - 6.0 {
            axis_label(p, pos2(ch.plot.right(), yy), &ch.fmt_p(v), c, dark, true);
        }
    }
}
