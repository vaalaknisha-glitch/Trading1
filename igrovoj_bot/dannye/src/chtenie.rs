//! Чтение записанных данных с ПК Ивана и сборка `Moneta` (минуты подряд, без пропусков).
//! Источники (форматы сверены на ПК 02.12.2026):
//!   - минутки: `history\m1_t4\sklejka_*\<МОНЕТА>.npz` (t, o, h, l, c, v, q, n, tb — секунды UTC, float64);
//!   - свежие минутки бота Vivaly: `data\vivaly\bars\<МОНЕТА>\<день>.npy` (1440 × 28 float32: o h l c v q n tb tbq …);
//!   - ликвидации: `liquidations\liquidations-<день>.csv.gz` (time мс, symbol, side, …, usdt);
//!   - фандинг: `history\funding\<МОНЕТА>.csv` (t_ms, rate);
//!   - стакан: `book\<МОНЕТА>\<день>[.N].f32[.gz]`, запись 200 байт раз в секунду.

use crate::{Kniga, Moneta};
use flate2::read::GzDecoder;
use std::collections::HashMap;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

/// Чисел в одном минутном снимке стакана: 10 уровней × (отступ, объём) × 2 стороны + поток покупок, продаж, число сделок.
pub const KN: usize = 43;
/// Сырой минутный снимок: KN чисел для входа бота + лучшая цена покупателей и продавцов (для исполнения лимиток).
pub const KS: usize = KN + 2;
const UROVNI: usize = 10;
const ZAPIS_KNIGI: usize = 200;

pub type Rez<T> = Result<T, String>;
fn osh<E: std::fmt::Display>(gde: &str) -> impl Fn(E) -> String + '_ {
    move |e| format!("{gde}: {e}")
}

/// Разбор .npy: (тип, размеры, данные).
pub fn npy(b: &[u8]) -> Rez<(String, Vec<usize>, &[u8])> {
    if b.len() < 10 || &b[..6] != b"\x93NUMPY" { return Err("не npy".into()); }
    let (hl, start) = if b[6] == 1 { (u16::from_le_bytes([b[8], b[9]]) as usize, 10) }
                      else { (u32::from_le_bytes([b[8], b[9], b[10], b[11]]) as usize, 12) };
    let h = std::str::from_utf8(&b[start..start + hl]).map_err(osh("npy заголовок"))?;
    let pole = |k: &str| -> Option<&str> { let p = h.find(k)? + k.len(); Some(&h[p..]) };
    let d = pole("'descr':").ok_or("нет descr")?;
    let d = d.split('\'').nth(1).ok_or("descr")?.to_string();
    let s = pole("'shape':").ok_or("нет shape")?;
    let s = &s[s.find('(').ok_or("shape")? + 1..s.find(')').ok_or("shape")?];
    let shape = s.split(',').filter_map(|x| x.trim().parse().ok()).collect();
    if h.contains("'fortran_order': True") { return Err("fortran_order".into()); }
    Ok((d, shape, &b[start + hl..]))
}

fn kak_f64(descr: &str, d: &[u8]) -> Rez<Vec<f64>> {
    Ok(match descr {
        "<f8" => d.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect(),
        "<i8" => d.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap()) as f64).collect(),
        "<f4" => d.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap()) as f64).collect(),
        x => return Err(format!("тип {x} не поддержан")),
    })
}

/// Массив из .npz по имени.
pub fn npz_massiv(arh: &mut zip::ZipArchive<fs::File>, imya: &str) -> Rez<Vec<f64>> {
    let mut f = arh.by_name(&format!("{imya}.npy")).map_err(osh(imya))?;
    let mut b = Vec::new();
    f.read_to_end(&mut b).map_err(osh(imya))?;
    let (d, _, data) = npy(&b)?;
    kak_f64(&d, data)
}

/// Сырые минутки: время (сек), o, h, l, c, оборот $, оборот покупок $.
#[derive(Default, Clone)]
pub struct Minutki {
    /// Шаг цены (минимальная разница между ценами минуток склейки); 0 = не определён.
    pub tik: f64,
    pub t: Vec<i64>,
    pub o: Vec<f64>,
    pub h: Vec<f64>,
    pub l: Vec<f64>,
    pub c: Vec<f64>,
    pub q: Vec<f64>,
    pub tbq: Vec<f64>,
}

/// Минутки из склейки, начиная с `t_ot` (секунды).
pub fn minutki_sklejka(put: &Path, t_ot: i64) -> Rez<Minutki> {
    let f = fs::File::open(put).map_err(osh(&put.display().to_string()))?;
    let mut a = zip::ZipArchive::new(f).map_err(osh("npz"))?;
    let t = npz_massiv(&mut a, "t")?;
    let n0 = t.partition_point(|&x| (x as i64) < t_ot);
    let rez = |a: &mut zip::ZipArchive<fs::File>, k: &str| -> Rez<Vec<f64>> { Ok(npz_massiv(a, k)?[n0..].to_vec()) };
    let (o, h, l, c, v, q, tb) = (rez(&mut a, "o")?, rez(&mut a, "h")?, rez(&mut a, "l")?, rez(&mut a, "c")?, rez(&mut a, "v")?, rez(&mut a, "q")?, rez(&mut a, "tb")?);
    let tbq = (0..q.len()).map(|i| if v[i] > 0.0 { tb[i] / v[i] * q[i] } else { 0.0 }).collect();
    let tik = 0.0; // тик задаётся файлом из exchangeInfo (см. cikl::zagruzka), по минуткам он ненадёжен
    Ok(Minutki { tik, t: t[n0..].iter().map(|&x| x as i64).collect(), o, h, l, c, q, tbq })
}

/// Минутки одного дня из записи бота Vivaly (строка = минута суток). `den0` = начало дня, секунды UTC.
pub fn minutki_vivaly(put: &Path, den0: i64) -> Rez<Minutki> {
    let b = fs::read(put).map_err(osh(&put.display().to_string()))?;
    let (d, shape, data) = npy(&b)?;
    if d != "<f4" || shape.len() != 2 || shape[1] < 9 { return Err(format!("формат bars: {d} {shape:?}")); }
    let (n, w) = (shape[0], shape[1]);
    let v = |i: usize, j: usize| f32::from_le_bytes(data[(i * w + j) * 4..(i * w + j) * 4 + 4].try_into().unwrap()) as f64;
    let mut m = Minutki::default();
    for i in 0..n {
        let c = v(i, 3);
        if !(c.is_finite() && c > 0.0) { continue; }
        m.t.push(den0 + i as i64 * 60); m.o.push(v(i, 0)); m.h.push(v(i, 1)); m.l.push(v(i, 2)); m.c.push(c);
        m.q.push(v(i, 5).max(0.0)); m.tbq.push(if v(i, 8).is_finite() { v(i, 8).max(0.0) } else { 0.0 });
    }
    Ok(m)
}

/// Ликвидации всех монет за день: монета → (минута UTC, лонги $, шорты $).
pub fn likvidacii_dnya(put: &Path, out: &mut HashMap<String, Vec<(i64, f32, f32)>>) -> Rez<()> {
    let mut s = String::new();
    GzDecoder::new(fs::File::open(put).map_err(osh(&put.display().to_string()))?).read_to_string(&mut s).map_err(osh("gz"))?;
    for st in s.lines().skip(1) {
        let p: Vec<&str> = st.split(',').collect();
        if p.len() < 13 { continue; }
        let (Ok(t), Ok(u)) = (p[0].parse::<i64>(), p[12].parse::<f32>()) else { continue };
        let lng = p[3] == "SELL"; // принудительная продажа = ликвидация лонга
        out.entry(p[2].to_string()).or_default().push((t / 60000, if lng { u } else { 0.0 }, if lng { 0.0 } else { u }));
    }
    Ok(())
}

/// Фандинг монеты: (секунды UTC, ставка).
pub fn funding(put: &Path) -> Rez<Vec<(i64, f64)>> {
    let s = fs::read_to_string(put).map_err(osh(&put.display().to_string()))?;
    Ok(s.lines().skip(1).filter_map(|l| { let mut p = l.split(','); Some((p.next()?.parse::<i64>().ok()? / 1000, p.next()?.trim().parse().ok()?)) }).collect())
}

/// Файлы стакана монеты за день: `<день>.f32.gz`, `<день>.2.f32.gz`, `<день>.f32` (части одного дня склеиваются).
pub fn fajly_knigi(papka: &Path, den: &str) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = fs::read_dir(papka).map(|d| d.filter_map(|e| e.ok()).map(|e| e.path())
        .filter(|p| p.file_name().and_then(|n| n.to_str()).map(|n| n.starts_with(den) && n.contains(".f32")).unwrap_or(false)).collect()).unwrap_or_default();
    v.sort();
    v
}

fn prochitat_mozhet_gz(p: &Path) -> Rez<Vec<u8>> {
    let mut b = Vec::new();
    let f = fs::File::open(p).map_err(osh(&p.display().to_string()))?;
    if p.extension().map(|e| e == "gz").unwrap_or(false) { GzDecoder::new(f).read_to_end(&mut b).map_err(osh("gz"))?; }
    else { let mut f = f; f.read_to_end(&mut b).map_err(osh("чтение"))?; }
    Ok(b)
}

/// Сырые секундные записи стакана дня → минутные снимки (последняя запись минуты + потоки за минуту).
/// Возвращает (минута UTC, 43 сырых числа: отступы б.п., объёмы $, покупки $, продажи $, сделки).
pub fn kniga_dnya(fajly: &[PathBuf]) -> Rez<Vec<(i64, [f32; KS])>> {
    let mut zap: Vec<(f64, usize, usize)> = Vec::new(); // (t, файл, смещение)
    let mut buf: Vec<Vec<u8>> = Vec::new();
    for (fi, p) in fajly.iter().enumerate() {
        let b = prochitat_mozhet_gz(p)?;
        for k in 0..b.len() / ZAPIS_KNIGI {
            let t = f64::from_le_bytes(b[k * ZAPIS_KNIGI..k * ZAPIS_KNIGI + 8].try_into().unwrap());
            if t > 1.7e9 && t < 2e9 { zap.push((t, fi, k * ZAPIS_KNIGI)); }
        }
        buf.push(b);
    }
    zap.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    let f4 = |b: &[u8], o: usize| f32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let mut out: Vec<(i64, [f32; KS])> = Vec::new();
    for (t, fi, o) in zap {
        let b = &buf[fi][o..o + ZAPIS_KNIGI];
        let m = (t / 60.0).floor() as i64;
        if out.last().map(|x| x.0 != m).unwrap_or(true) { out.push((m, [0.0; KS])); }
        let x = &mut out.last_mut().unwrap().1;
        for j in 0..4 * UROVNI { let v = f4(b, 16 + j * 4); x[j] = if v.is_finite() { v } else { 0.0 }; } // последний снимок минуты
        let mid = f64::from_le_bytes(b[8..16].try_into().unwrap());
        if mid.is_finite() && mid > 0.0 && x[0] <= 0.0 && x[2 * UROVNI] >= 0.0 {
            x[KN] = (mid * (1.0 + x[0] as f64 / 1e4)) as f32; x[KN + 1] = (mid * (1.0 + x[2 * UROVNI] as f64 / 1e4)) as f32;
        }
        for j in 0..3 { let v = f4(b, 176 + j * 4); if v.is_finite() { x[4 * UROVNI + j] += v; } }          // потоки суммируются
    }
    Ok(out)
}

/// Нормировка сырого минутного снимка: отступы в долях 20 б.п., объёмы и потоки в логарифме от среднего оборота минуты.
pub fn normirovat_knigu(x: &[f32; KS], q_min: f64) -> [f32; KN] {
    let mut y = [0f32; KN];
    let q = q_min.max(1.0);
    for j in 0..UROVNI {
        // отступы покупателей в записи отрицательные (ниже середины): берём модуль, иначе признак всегда 0
        y[j] = (x[j].abs() / 20.0).clamp(0.0, 10.0);
        y[UROVNI + j] = ((1.0 + x[UROVNI + j] as f64 / q).ln() as f32).min(10.0);
        y[2 * UROVNI + j] = (x[2 * UROVNI + j] / 20.0).clamp(0.0, 10.0);
        y[3 * UROVNI + j] = ((1.0 + x[3 * UROVNI + j] as f64 / q).ln() as f32).min(10.0);
    }
    y[40] = ((1.0 + x[40] as f64 / q).ln() as f32).min(10.0);
    y[41] = ((1.0 + x[41] as f64 / q).ln() as f32).min(10.0);
    y[42] = ((1.0 + x[42] as f64).ln() / 5.0) as f32;
    y
}

/// Собрать `Moneta` на сетке минут [t0, t1) (секунды UTC, кратно 60). Пропуски минут = прошлое закрытие, оборот 0.
pub fn sobrat(imya: &str, chasti: &[Minutki], t0: i64, t1: i64, fund: &[(i64, f64)], liq: Option<&Vec<(i64, f32, f32)>>,
              liq_ot: i64, kniga: &[(i64, [f32; KS])]) -> Rez<Moneta> {
    let n = ((t1 - t0) / 60) as usize;
    let mut m = Moneta::default();
    m.rynok.imya = imya.to_string();
    m.rynok.tik = chasti.first().map(|c| c.tik).unwrap_or(0.0);
    m.rynok.t = (0..n).map(|i| t0 + i as i64 * 60).collect();
    let (mut o, mut h, mut l, mut c) = (vec![f64::NAN; n], vec![f64::NAN; n], vec![f64::NAN; n], vec![f64::NAN; n]);
    m.q = vec![0.0; n]; m.tbq = vec![0.0; n];
    for ch in chasti {
        for k in 0..ch.t.len() {
            if ch.t[k] < t0 || ch.t[k] >= t1 || !(ch.c[k] > 0.0) { continue; }
            let i = ((ch.t[k] - t0) / 60) as usize;
            if c[i].is_nan() { o[i] = ch.o[k]; h[i] = ch.h[k]; l[i] = ch.l[k]; c[i] = ch.c[k]; m.q[i] = ch.q[k]; m.tbq[i] = ch.tbq[k].min(ch.q[k]); }
        }
    }
    let pervaya = c.iter().position(|x| !x.is_nan()).ok_or(format!("{imya}: нет минуток"))?;
    let mut pred = c[pervaya];
    let mut dyr = 0usize;
    for i in 0..n {
        if c[i].is_nan() { o[i] = pred; h[i] = pred; l[i] = pred; c[i] = pred; if i > pervaya { dyr += 1; } }
        pred = c[i];
    }
    if dyr * 50 > n { return Err(format!("{imya}: пропусков минут {dyr} из {n}")); }
    m.rynok.open = o; m.rynok.high = h; m.rynok.low = l; m.rynok.close = c;
    m.rynok.funding = vec![0.0; n];
    for &(t, r) in fund { if t >= t0 && t < t1 { m.rynok.funding[((t - t0) / 60) as usize] = r; } }
    m.liq_long = vec![0.0; n]; m.liq_short = vec![0.0; n];
    m.liq_est = (0..n).map(|i| t0 + i as i64 * 60 >= liq_ot).collect();
    if let Some(v) = liq {
        for &(mi, a, b) in v { let t = mi * 60; if t >= t0 && t < t1 { let i = ((t - t0) / 60) as usize; m.liq_long[i] += a; m.liq_short[i] += b; } }
    }
    if !kniga.is_empty() {
        let p = crate::okna::prefiks(&m.q);
        let mut kn = Kniga { x: vec![0.0; n * KN], est: vec![false; n] };
        for (mi, x) in kniga {
            let t = mi * 60;
            if t < t0 + 86400 || t >= t1 { continue; }
            let i = ((t - t0) / 60) as usize;
            // средний оборот минуты за сутки ДО этой минуты (только прошлое)
            let q_min = crate::okna::summa(&p, i - 1, crate::okna::SUTKI) / crate::okna::SUTKI as f64;
            kn.x[i * KN..(i + 1) * KN].copy_from_slice(&normirovat_knigu(x, q_min));
            kn.est[i] = true;
        }
        m.kniga = Some(kn);
        // лучшие цены сторон на конец минуты (для лимиток) и половина обычного спреда монеты
        m.rynok.bid = vec![f64::NAN; n]; m.rynok.ask = vec![f64::NAN; n];
        let mut sp: Vec<f64> = Vec::new();
        for (mi, x) in kniga {
            let t = mi * 60;
            if t < t0 || t >= t1 { continue; }
            let (bd, ak) = (x[KN] as f64, x[KN + 1] as f64);
            if bd > 0.0 && ak >= bd {
                let i = ((t - t0) / 60) as usize;
                m.rynok.bid[i] = bd; m.rynok.ask[i] = ak;
                sp.push((ak - bd) / (ak + bd));
            }
        }
        if !sp.is_empty() { sp.sort_by(|a, b| a.partial_cmp(b).unwrap()); m.rynok.pol_spreda = sp[sp.len() / 2]; }
    }
    Ok(m)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn npy_zagolovok() {
        let mut b = b"\x93NUMPY\x01\x00".to_vec();
        let h = "{'descr': '<f8', 'fortran_order': False, 'shape': (2,), }          \n";
        b.extend((h.len() as u16).to_le_bytes()); b.extend(h.as_bytes());
        b.extend(1.5f64.to_le_bytes()); b.extend((-2.0f64).to_le_bytes());
        let (d, s, data) = npy(&b).unwrap();
        assert_eq!(d, "<f8"); assert_eq!(s, vec![2]);
        assert_eq!(kak_f64(&d, data).unwrap(), vec![1.5, -2.0]);
    }

    #[test]
    fn sborka_zapolnyaet_propuski_proshlym() {
        let ch = Minutki { tik: 0.0, t: vec![0, 60, 180], o: vec![1.0, 2.0, 4.0], h: vec![1.5, 2.5, 4.5], l: vec![0.5, 1.5, 3.5], c: vec![1.2, 2.2, 4.2],
                           q: vec![10.0, 20.0, 40.0], tbq: vec![5.0, 30.0, 10.0] };
        let mut ch2 = ch.clone(); ch2.t = (0..200).map(|i| i * 60).collect();
        for v in [&mut ch2.o, &mut ch2.h, &mut ch2.l, &mut ch2.c, &mut ch2.q, &mut ch2.tbq] { *v = vec![7.0; 200]; }
        ch2.t.remove(2); for v in [&mut ch2.o, &mut ch2.h, &mut ch2.l, &mut ch2.c, &mut ch2.q, &mut ch2.tbq] { v.remove(2); }
        // первая часть главнее: минуты 0, 1, 3 из неё; минута 2 = пропуск в обеих → прошлое закрытие
        let m = sobrat("T", &[ch, ch2], 0, 200 * 60, &[(120, 0.001)], Some(&vec![(1, 5.0, 0.0), (1, 0.0, 7.0)]), 60, &[]).unwrap();
        assert_eq!(m.rynok.close[..4], [1.2, 2.2, 2.2, 4.2]);
        assert_eq!(m.rynok.open[2], 2.2); assert_eq!(m.q[2], 0.0);
        assert_eq!(m.tbq[1], 20.0); // покупки не больше оборота
        assert_eq!(m.rynok.funding[2], 0.001);
        assert_eq!((m.liq_long[1], m.liq_short[1]), (5.0, 7.0));
        assert!(!m.liq_est[0] && m.liq_est[1]);
    }

    #[test]
    fn kniga_minutnyj_snimok() {
        let dir = std::env::temp_dir().join("ib_kniga_test"); let _ = fs::create_dir_all(&dir);
        let p = dir.join("2026-11-10.f32");
        let mut b = Vec::new();
        for (t, bps, buy) in [(1794268800.0f64, 1.0f32, 100.0f32), (1794268830.0, 2.0, 50.0), (1794268861.0, 3.0, 10.0)] {
            let mut r = vec![0u8; ZAPIS_KNIGI];
            r[..8].copy_from_slice(&t.to_le_bytes());
            r[16..20].copy_from_slice(&bps.to_le_bytes());
            r[176..180].copy_from_slice(&buy.to_le_bytes());
            b.extend(r);
        }
        fs::write(&p, &b).unwrap();
        let k = kniga_dnya(&[p]).unwrap();
        assert_eq!(k.len(), 2);
        assert_eq!(k[0].0, 1794268800 / 60); assert_eq!(k[0].1[0], 2.0); assert_eq!(k[0].1[40], 150.0);
        assert_eq!(k[1].1[0], 3.0); assert_eq!(k[1].1[40], 10.0);
    }
}
