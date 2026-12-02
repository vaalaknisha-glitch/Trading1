//! П16: секундные данные («бот видит противников»). Источник: запись стакана `book\<МОНЕТА>\<день>.f32[.gz]`
//! (запись 200 байт примерно раз в секунду: время, середина, 10 уровней × (отступ б.п., объём $) × 2 стороны,
//! поток покупок $, продаж $, число сделок) и ликвидации с миллисекундами.
//! Сетка: одна строка на секунду UTC. Снимок стакана секунды = последняя запись в этой секунде, потоки суммируются.
//! Только прошлое: вход в секунде `s` строится из секунд `0..=s`; минуты и получасы берутся только завершённые к `s`.
//! Индикаторов нет. Уровни и линии тренда даны числами: расстояние до максимумов и минимумов 1 ч / 4 ч / 24 ч,
//! до двух последних разворотов (вершин и впадин на 15-минутных отрезках, подтверждённых 4 отрезками) и до линии через них.

use crate::chtenie::{fajly_knigi, Rez};
use flate2::read::GzDecoder;
use igra::Nastrojki;
use std::collections::HashMap;
use std::fs;
use std::io::Read;
use std::path::Path;

/// Сырые числа секунды: 0 покупки $, 1 продажи $, 2 сделок, 3 ликвидации лонгов $, 4 шортов $,
/// 5 объём лучшей покупки, 6 сумма 10 уровней покупок, 7 лучшей продажи, 8 сумма 10 уровней продаж,
/// 9 стена покупок (самый большой уровень), 10 её отступ б.п., 11 стена продаж, 12 её отступ.
pub const CS: usize = 13;
pub const NS: usize = 60; // секунд в секундном блоке
pub const KS_: usize = 10; // каналов секунды
pub const NM: usize = 60; // минут
pub const NP: usize = 48; // получасов
pub const KM: usize = 8; // каналов минуты и получаса
pub const N_SK: usize = 24; // отдельные числа
pub const N_SEK: usize = NS * KS_;
pub const N_MIN: usize = NM * KM;
pub const N_PCH: usize = NP * KM;
pub const N_VHOD: usize = N_SEK + N_MIN + N_PCH + N_SK;
pub const MIN_S: usize = 86400 + 120;
pub const GOR: [usize; 4] = [30, 300, 900, 3600];
pub const NC: usize = 16;
pub const ZAPAS: usize = 64; // лимитка живёт 60 секунд
const ZHIZN: usize = 60;
const DOGON: usize = 3; // сколько секунд ждём ближайшую запись стакана

#[derive(Clone, Default)]
pub struct Syr {
    pub imya: String,
    pub t0: i64,
    pub tik: f64,
    pub ln_mid: Vec<f32>,
    pub bid: Vec<f32>,
    pub ask: Vec<f32>,
    pub est: Vec<bool>,
    pub x: Vec<f32>,
}

fn prochitat(p: &Path) -> Rez<Vec<u8>> {
    let mut b = Vec::new();
    let f = fs::File::open(p).map_err(|e| format!("{}: {e}", p.display()))?;
    if p.extension().map(|e| e == "gz").unwrap_or(false) { GzDecoder::new(f).read_to_end(&mut b).map_err(|e| format!("gz {}: {e}", p.display()))?; }
    else { let mut f = f; f.read_to_end(&mut b).map_err(|e| format!("{e}"))?; }
    Ok(b)
}

/// Ликвидации дня по секундам: монета → (секунда UTC, лонги $, шорты $).
pub fn likvidacii_sek(put: &Path, out: &mut HashMap<String, Vec<(i64, f32, f32)>>) -> Rez<()> {
    let s = String::from_utf8_lossy(&prochitat(put)?).into_owned();
    for st in s.lines().skip(1) {
        let p: Vec<&str> = st.split(',').collect();
        if p.len() < 13 { continue; }
        let (Ok(t), Ok(u)) = (p[0].parse::<i64>(), p[12].parse::<f32>()) else { continue };
        let lng = p[3] == "SELL"; // принудительная продажа = ликвидация лонга
        out.entry(p[2].to_string()).or_default().push((t / 1000, if lng { u } else { 0.0 }, if lng { 0.0 } else { u }));
    }
    Ok(())
}

impl Syr {
    pub fn pustoj(imya: &str, t0: i64, n: usize, tik: f64) -> Self {
        Syr { imya: imya.to_string(), t0, tik, ln_mid: vec![f32::NAN; n], bid: vec![0.0; n], ask: vec![0.0; n], est: vec![false; n], x: vec![0.0; n * CS] }
    }
    /// Добавить записи стакана одного файла.
    pub fn dobavit_zapisi(&mut self, b: &[u8]) {
        let n = self.est.len();
        let f4 = |z: &[u8], o: usize| f32::from_le_bytes(z[o..o + 4].try_into().unwrap());
        for z in b.chunks_exact(200) {
            let t = f64::from_le_bytes(z[..8].try_into().unwrap());
            let mid = f64::from_le_bytes(z[8..16].try_into().unwrap());
            if !(t > 1.7e9 && t < 2e9) || !mid.is_finite() || mid <= 0.0 { continue; }
            let k = t.floor() as i64 - self.t0;
            if k < 0 || k as usize >= n { continue; }
            let k = k as usize;
            let lv: Vec<f32> = (0..40).map(|j| { let v = f4(z, 16 + j * 4); if v.is_finite() { v } else { 0.0 } }).collect();
            let x = &mut self.x[k * CS..(k + 1) * CS];
            for j in 0..3 { let v = f4(z, 176 + j * 4); if v.is_finite() && v > 0.0 { x[j] += v; } }
            if !(lv[0] <= 0.0 && lv[20] >= 0.0) { continue; }
            self.ln_mid[k] = mid.ln() as f32;
            self.bid[k] = (mid * (1.0 + lv[0] as f64 / 1e4)) as f32;
            self.ask[k] = (mid * (1.0 + lv[20] as f64 / 1e4)) as f32;
            self.est[k] = true;
            x[5] = lv[10]; x[6] = lv[10..20].iter().sum(); x[7] = lv[30]; x[8] = lv[30..40].iter().sum();
            let (mut wb, mut wa) = (0usize, 0usize);
            for j in 1..10 { if lv[10 + j] > lv[10 + wb] { wb = j; } if lv[30 + j] > lv[30 + wa] { wa = j; } }
            x[9] = lv[10 + wb]; x[10] = lv[wb].abs(); x[11] = lv[30 + wa]; x[12] = lv[20 + wa].abs();
        }
    }
    /// Заполнить пропуски: секунда без записи держит прошлую цену (est = false), снимок стакана пустой.
    pub fn zakonchit(&mut self, liq: Option<&Vec<(i64, f32, f32)>>) -> Rez<()> {
        let n = self.est.len();
        let pervaya = self.est.iter().position(|&e| e).ok_or(format!("{}: нет записей стакана", self.imya))?;
        let (mut m, mut b, mut a) = (self.ln_mid[pervaya], self.bid[pervaya], self.ask[pervaya]);
        for k in 0..n {
            if self.est[k] { m = self.ln_mid[k]; b = self.bid[k]; a = self.ask[k]; } else { self.ln_mid[k] = m; self.bid[k] = b; self.ask[k] = a; }
        }
        if let Some(v) = liq {
            for &(t, l, s) in v { let k = t - self.t0; if k >= 0 && (k as usize) < n { self.x[k as usize * CS + 3] += l; self.x[k as usize * CS + 4] += s; } }
        }
        Ok(())
    }
    /// Все дни монеты из папки записи стакана, сетка секунд [t0, t1).
    pub fn zagruzit(papka: &Path, imya: &str, t0: i64, t1: i64, tik: f64, den: &dyn Fn(i64) -> String, liq: Option<&Vec<(i64, f32, f32)>>) -> Rez<Self> {
        let mut s = Syr::pustoj(imya, t0, (t1 - t0) as usize, tik);
        let mut d = t0.div_euclid(86400) * 86400;
        while d < t1 {
            for f in fajly_knigi(&papka.join(imya), &den(d)) { if let Ok(b) = prochitat(&f) { s.dobavit_zapisi(&b); } }
            d += 86400;
        }
        s.zakonchit(liq)?;
        Ok(s)
    }
    pub fn obrezat(&self, n: usize) -> Syr {
        Syr { imya: self.imya.clone(), t0: self.t0, tik: self.tik, ln_mid: self.ln_mid[..n].to_vec(), bid: self.bid[..n].to_vec(), ask: self.ask[..n].to_vec(),
            est: self.est[..n].to_vec(), x: self.x[..n * CS].to_vec() }
    }
}

/// Секундные данные монеты с готовыми окнами.
pub struct Sek {
    pub s: Syr,
    p_r2: Vec<f64>,
    p_q: Vec<f64>,
    p_est: Vec<u32>,
    m_o: Vec<f32>,
    m_h: Vec<f32>,
    m_l: Vec<f32>,
    m_c: Vec<f32>,
    pm: Vec<f64>, // (минут + 1) × 5: префиксы покупок, продаж, сделок, ликвидаций лонгов и шортов
}

#[inline]
fn ogr(x: f64, m: f64) -> f32 { x.clamp(-m, m) as f32 }
#[inline]
fn lg(x: f64) -> f32 { (1.0 + x.max(0.0)).ln().min(10.0) as f32 }
#[inline]
fn zlg(x: f64) -> f32 { (x.signum() * (1.0 + x.abs()).ln()).clamp(-10.0, 10.0) as f32 }

impl Sek {
    pub fn novyj(s: Syr) -> Self {
        let n = s.est.len();
        let (mut p_r2, mut p_q, mut p_est) = (Vec::with_capacity(n + 1), Vec::with_capacity(n + 1), Vec::with_capacity(n + 1));
        p_r2.push(0.0); p_q.push(0.0); p_est.push(0u32);
        let (mut a, mut b, mut c) = (0f64, 0f64, 0u32);
        for k in 0..n {
            let r = if k == 0 { 0.0 } else { (s.ln_mid[k] - s.ln_mid[k - 1]) as f64 };
            a += r * r; b += (s.x[k * CS] + s.x[k * CS + 1]) as f64; c += s.est[k] as u32;
            p_r2.push(a); p_q.push(b); p_est.push(c);
        }
        let nm = n / 60;
        let (mut m_o, mut m_h, mut m_l, mut m_c) = (vec![0f32; nm], vec![0f32; nm], vec![0f32; nm], vec![0f32; nm]);
        let mut pm = vec![0f64; (nm + 1) * 5];
        for m in 0..nm {
            let sl = &s.ln_mid[m * 60..(m + 1) * 60];
            m_o[m] = sl[0]; m_c[m] = sl[59];
            m_h[m] = sl.iter().cloned().fold(f32::MIN, f32::max); m_l[m] = sl.iter().cloned().fold(f32::MAX, f32::min);
            for j in 0..5 {
                let v: f64 = (m * 60..(m + 1) * 60).map(|k| s.x[k * CS + j] as f64).sum();
                pm[(m + 1) * 5 + j] = pm[m * 5 + j] + v;
            }
        }
        Sek { s, p_r2, p_q, p_est, m_o, m_h, m_l, m_c, pm }
    }
    pub fn len(&self) -> usize { self.s.est.len() }
    /// Сила хода: стандартное отклонение секундной доходности за прошлый час.
    #[inline]
    pub fn sigma(&self, s: usize) -> f64 { ((self.p_r2[s + 1] - self.p_r2[s + 1 - 3600]) / 3600.0).sqrt().max(2e-6) }
    /// Средний оборот секунды за прошлые сутки, $.
    #[inline]
    pub fn q1(&self, s: usize) -> f64 { ((self.p_q[s + 1] - self.p_q[s + 1 - 86400]) / 86400.0).max(1.0) }
    /// Можно ли принимать решение в секунде s: есть запись стакана сейчас и хотя бы в 50 из последних 60 секунд.
    #[inline]
    pub fn mozhno(&self, s: usize) -> bool { s >= MIN_S && self.s.est[s] && self.p_est[s + 1] - self.p_est[s + 1 - 60] >= 50 }
    #[inline]
    fn pm_summa(&self, a: usize, b: usize, j: usize) -> f64 { self.pm[b * 5 + j] - self.pm[a * 5 + j] }

    /// Блок отрезков по `dl` минут, `kol` штук назад от завершённой минуты `m_end` (не включая): 8 каналов на отрезок.
    fn blok(&self, m_end: usize, dl: usize, kol: usize, c: f64, sig: f64, q1: f64, out: &mut [f32]) {
        for j in 0..kol {
            let (a, b) = (m_end - dl * (j + 1), m_end - dl * j);
            let msh = sig * ((dl * 60) as f64).sqrt() * ((j + 1) as f64).sqrt();
            let (mut h, mut l) = (f32::MIN, f32::MAX);
            for m in a..b { h = h.max(self.m_h[m]); l = l.min(self.m_l[m]); }
            let o = &mut out[j * KM..(j + 1) * KM];
            o[0] = ogr((self.m_o[a] as f64 - c) / msh, 10.0);
            o[1] = ogr((h as f64 - c) / msh, 10.0);
            o[2] = ogr((l as f64 - c) / msh, 10.0);
            o[3] = ogr((self.m_c[b - 1] as f64 - c) / msh, 10.0);
            let qq = q1 * (dl * 60) as f64;
            o[4] = lg(self.pm_summa(a, b, 0) / qq * 2.0);
            o[5] = lg(self.pm_summa(a, b, 1) / qq * 2.0);
            o[6] = lg(self.pm_summa(a, b, 3) / qq * 20.0);
            o[7] = lg(self.pm_summa(a, b, 4) / qq * 20.0);
        }
    }

    /// Вход в секунде s (s ≥ MIN_S): N_VHOD чисел.
    pub fn vhod(&self, s: usize, out: &mut [f32]) {
        debug_assert!(s >= MIN_S && out.len() >= N_VHOD);
        let d = &self.s;
        let (sig, q1) = (self.sigma(s), self.q1(s));
        let c = d.ln_mid[s] as f64;
        // --- 60 последних секунд, от свежей к старой ---
        for j in 0..NS {
            let t = s - j;
            let x = &d.x[t * CS..(t + 1) * CS];
            let xp = &d.x[(t - 1) * CS..t * CS];
            let o = &mut out[j * KS_..(j + 1) * KS_];
            o[0] = ogr((d.ln_mid[t] as f64 - c) / (sig * ((j + 1) as f64).sqrt()), 10.0);
            o[1] = lg(x[0] as f64 / q1); o[2] = lg(x[1] as f64 / q1); o[3] = lg(x[2] as f64) / 3.0;
            if d.est[t] {
                o[4] = (x[5] - x[7]) / (x[5] + x[7]).max(1e-9); o[5] = (x[6] - x[8]) / (x[6] + x[8]).max(1e-9);
                if d.est[t - 1] { o[6] = zlg((x[6] - xp[6]) as f64 / (q1 * 60.0)); o[7] = zlg((x[8] - xp[8]) as f64 / (q1 * 60.0)); } else { o[6] = 0.0; o[7] = 0.0; }
            } else { o[4] = 0.0; o[5] = 0.0; o[6] = 0.0; o[7] = 0.0; }
            o[8] = lg(x[3] as f64 / q1 * 10.0); o[9] = lg(x[4] as f64 / q1 * 10.0);
        }
        // --- 60 завершённых минут и 48 получасов ---
        let m_end = (s + 1) / 60;
        self.blok(m_end, 1, NM, c, sig, q1, &mut out[N_SEK..N_SEK + N_MIN]);
        self.blok(m_end, 30, NP, c, sig, q1, &mut out[N_SEK + N_MIN..N_SEK + N_MIN + N_PCH]);
        // --- отдельные числа ---
        let o = &mut out[N_SEK + N_MIN + N_PCH..N_SEK + N_MIN + N_PCH + N_SK];
        let x = &d.x[s * CS..(s + 1) * CS];
        let q60 = q1 * 60.0;
        o[0] = ogr(((d.ask[s] / d.bid[s]) as f64 - 1.0) * 1e4 / 2.0, 10.0);
        o[1] = lg(x[5] as f64 / q60); o[2] = lg(x[7] as f64 / q60); o[3] = lg(x[6] as f64 / q60); o[4] = lg(x[8] as f64 / q60);
        o[5] = lg(x[9] as f64 / q60); o[6] = lg(x[11] as f64 / q60); o[7] = (x[10] / 20.0).min(10.0); o[8] = (x[12] / 20.0).min(10.0);
        // максимумы и минимумы 1 ч, 4 ч, 24 ч: завершённые минуты + секунды текущей минуты
        let (mut h, mut l) = (d.ln_mid[s], d.ln_mid[s]);
        for t in m_end * 60..=s { h = h.max(d.ln_mid[t]); l = l.min(d.ln_mid[t]); }
        let mut m = m_end;
        for (k, &w) in [60usize, 240, 1440].iter().enumerate() {
            while m > m_end - w { m -= 1; h = h.max(self.m_h[m]); l = l.min(self.m_l[m]); }
            let msh = sig * ((w * 60) as f64).sqrt();
            o[9 + k * 2] = ogr((h as f64 - c) / msh, 10.0); o[10 + k * 2] = ogr((l as f64 - c) / msh, 10.0);
        }
        o[15] = if h > l { (((c - l as f64) / (h - l) as f64) * 2.0 - 1.0) as f32 } else { 0.0 };
        o[16] = ogr((sig / 1e-4).ln(), 5.0);
        o[17] = ogr((q1 / 100.0).ln() / 3.0, 5.0);
        // развороты на 15-минутных отрезках за сутки: вершина (впадина) выше (ниже) 4 соседей с каждой стороны
        const NB: usize = 96;
        let (mut bh, mut bl) = ([0f32; NB], [0f32; NB]);
        for j in 0..NB {
            let (a, b) = (m_end - 15 * (j + 1), m_end - 15 * j);
            let (mut hh, mut ll) = (f32::MIN, f32::MAX);
            for m in a..b { hh = hh.max(self.m_h[m]); ll = ll.min(self.m_l[m]); }
            bh[j] = hh; bl[j] = ll;
        }
        let msh = sig * 60.0; // сигма часа
        for (k, verh) in [true, false].iter().enumerate() {
            let v = if *verh { &bh } else { &bl };
            let mut naj: Vec<(usize, f32)> = Vec::new();
            for j in 4..NB - 4 {
                if (1..=4).all(|q| if *verh { v[j] > v[j - q] && v[j] > v[j + q] } else { v[j] < v[j - q] && v[j] < v[j + q] }) { naj.push((j, v[j])); if naj.len() == 2 { break; } }
            }
            let p = 18 + k * 3;
            o[p] = naj.first().map(|z| ogr((z.1 as f64 - c) / msh, 10.0)).unwrap_or(0.0);
            o[p + 1] = naj.get(1).map(|z| ogr((z.1 as f64 - c) / msh, 10.0)).unwrap_or(0.0);
            o[p + 2] = if naj.len() == 2 {
                let (j1, v1, j2, v2) = (naj[0].0 as f64, naj[0].1 as f64, naj[1].0 as f64, naj[1].1 as f64);
                ogr((v1 + (v1 - v2) / (j2 - j1) * (j1 + 0.5) - c) / msh, 10.0) // линия через два разворота, продлённая до текущего момента
            } else { 0.0 };
        }
    }

    #[inline]
    fn blizh(&self, j: usize) -> Option<usize> { (j..=j + DOGON).find(|&k| k < self.len() && self.s.est[k]) }

    /// Вход сделки: (секунда входа, цена, комиссия, мейкер). Рынок: по встречной цене стакана в следующей секунде.
    /// Лимит: у своей цены стакана, живёт 60 с, исполнение строгое (встречная цена прошла насквозь на тик + 0,02 %).
    pub fn vhod_sdelki(&self, n: &Nastrojki, s: usize, st: i8, limit: bool) -> Option<(usize, f64, f64, bool)> {
        let d = &self.s;
        if !limit {
            let j = self.blizh(s + 1)?;
            return Some((j, if st > 0 { d.ask[j] } else { d.bid[j] } as f64, n.taker, false));
        }
        let p = if st > 0 { d.bid[s] } else { d.ask[s] } as f64;
        let skv = d.tik + 0.0002 * p;
        for j in s + 1..=(s + ZHIZN).min(self.len() - 1) {
            if d.est[j] && if st > 0 { d.ask[j] as f64 <= p - skv } else { d.bid[j] as f64 >= p + skv } { return Some((j, p, n.maker, true)); }
        }
        None
    }
    /// Выход по рынку через h секунд после входа: (секунда, цена).
    pub fn vyhod_sdelki(&self, st: i8, jv: usize, h: usize) -> Option<(usize, f64)> {
        let j = self.blizh(jv + h)?;
        Some((j, if st > 0 { self.s.bid[j] } else { self.s.ask[j] } as f64))
    }
    /// MFE и MAE сделки в % цены входа по середине стакана.
    pub fn mfe_mae(&self, st: i8, jv: usize, jx: usize, e: f64) -> (f64, f64) {
        let (mut mfe, mut mae) = (0f64, 0f64);
        for j in jv..=jx { let v = st as f64 * ((self.s.ln_mid[j] as f64).exp() / e - 1.0) * 100.0; mfe = mfe.max(v); mae = mae.min(v); }
        (mfe, mae)
    }
    /// 16 ответов секунды s: номер = горизонт × 4 + вид входа × 2 + сторона. (итог % позиции, исполнена, ответ внутри набора с границей gran).
    pub fn celi(&self, n: &Nastrojki, s: usize, gran: usize) -> ([f32; NC], [bool; NC], [bool; NC]) {
        let (mut y, mut isp, mut est) = ([0f32; NC], [false; NC], [false; NC]);
        for tip in 0..2 {
            for (ks, &st) in [1i8, -1].iter().enumerate() {
                if s + ZAPAS + GOR[0] + DOGON >= gran { continue; }
                let v = self.vhod_sdelki(n, s, st, tip == 1);
                if tip == 0 && v.is_none() { continue; } // нет записи стакана на входе: ответа нет
                for (kh, &h) in GOR.iter().enumerate() {
                    if s + ZAPAS + h + DOGON >= gran { continue; }
                    let c = kh * 4 + tip * 2 + ks;
                    match v {
                        None => { est[c] = true; } // лимит не исполнился: сделки нет, итог 0
                        Some((jv, e, kom, _)) => if let Some((_, x)) = self.vyhod_sdelki(st, jv, h) {
                            est[c] = true; isp[c] = true;
                            y[c] = (((st as f64 * (x / e - 1.0) - kom - n.taker) * 100.0).max(-100.0 / n.plecho)) as f32;
                        },
                    }
                }
            }
        }
        (y, isp, est)
    }
}

/// Синтетическая запись для проверок: случайное блуждание, 8 % секунд без записи.
pub fn sintetika(n: usize, zerno: u64) -> Syr {
    let mut z = zerno;
    let mut rnd = || { z = z.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((z >> 33) as f64) / (1u64 << 31) as f64 };
    let mut s = Syr::pustoj("SINT", 1_700_000_000, n, 0.01);
    let mut p = 100.0f64;
    for k in 0..n {
        p *= 1.0 + (rnd() - 0.5) * 0.0004;
        if rnd() < 0.08 && k > 10 { continue; } // секунда без записи
        s.ln_mid[k] = p.ln() as f32; s.bid[k] = (p * 0.9999) as f32; s.ask[k] = (p * 1.0001) as f32; s.est[k] = true;
        let x = &mut s.x[k * CS..(k + 1) * CS];
        x[0] = (rnd() * 2e3) as f32; x[1] = (rnd() * 2e3) as f32; x[2] = (rnd() * 20.0) as f32;
        for j in 5..CS { x[j] = (rnd() * 5e4) as f32; }
    }
    let liq: Vec<(i64, f32, f32)> = (0..n / 500).map(|k| (1_700_000_000 + (k * 500 + 7) as i64, 1e3, if k % 3 == 0 { 2e3 } else { 0.0 })).collect();
    s.zakonchit(Some(&liq)).unwrap();
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Вход в секунде s по полным данным и по данным, обрезанным на секунде s, совпадает до бита.
    #[test]
    fn net_zaglyadyvaniya_v_budushchee() {
        let n = MIN_S + 4000;
        let syr = sintetika(n, 5);
        let polnyj = Sek::novyj(syr.clone());
        let (mut a, mut b) = (vec![0f32; N_VHOD], vec![0f32; N_VHOD]);
        for &s in &[MIN_S, MIN_S + 1, MIN_S + 58, MIN_S + 59, MIN_S + 60, MIN_S + 1799, MIN_S + 1800, MIN_S + 3333, n - 2] {
            polnyj.vhod(s, &mut a);
            Sek::novyj(syr.obrezat(s + 1)).vhod(s, &mut b);
            let razl = a.iter().zip(&b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
            assert_eq!(razl, 0, "секунда {s}");
        }
    }

    /// Будущее не влияет, прошлое влияет (тест не слепой).
    #[test]
    fn budushchee_ne_vliyaet() {
        let n = MIN_S + 3000; let s = MIN_S + 1500;
        let syr = sintetika(n, 9);
        let mut s2 = syr.clone();
        for k in s + 1..n { s2.ln_mid[k] += 0.3; s2.bid[k] *= 1.3; s2.ask[k] *= 1.3; for j in 0..CS { s2.x[k * CS + j] *= 7.0; } }
        let (mut a, mut b) = (vec![0f32; N_VHOD], vec![0f32; N_VHOD]);
        Sek::novyj(syr.clone()).vhod(s, &mut a); Sek::novyj(s2).vhod(s, &mut b);
        assert_eq!(a, b);
        let mut s3 = syr.clone();
        for k in s - 20..s { s3.ln_mid[k] += 0.001; s3.x[k * CS] += 1e5; }
        Sek::novyj(s3).vhod(s, &mut b);
        assert!(a != b);
        assert!(a.iter().all(|x| x.is_finite() && x.abs() <= 10.0));
        assert!(a.iter().filter(|x| **x != 0.0).count() > N_VHOD / 2);
    }

    /// Ответы: вход не раньше следующей секунды, ответ за границей набора не выдаётся, лимит строгий.
    #[test]
    fn otvety() {
        let n = MIN_S + 9000; let s = MIN_S + 100;
        let d = Sek::novyj(sintetika(n, 3));
        let nn = Nastrojki::v1(10.0);
        let (y, isp, est) = d.celi(&nn, s, n);
        assert!(est[0] && isp[0] && est[13]);
        let (jv, e, _, _) = d.vhod_sdelki(&nn, s, 1, false).unwrap();
        assert!(jv > s && e == d.s.ask[jv] as f64);
        let (_, x) = d.vyhod_sdelki(1, jv, 30).unwrap();
        assert!((y[0] as f64 - ((x / e - 1.0) - 0.002) * 100.0).abs() < 1e-4);
        let (_, _, est2) = d.celi(&nn, s, s + 800);
        assert!(est2[0] && est2[4] && !est2[8] && !est2[12]);
        if let Some((j, p, _, mk)) = d.vhod_sdelki(&nn, s, 1, true) { assert!(mk && j > s && (d.s.ask[j] as f64) < p); }
    }
}
