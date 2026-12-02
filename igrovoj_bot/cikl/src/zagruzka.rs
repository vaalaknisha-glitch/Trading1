//! Загрузка всех монет игры с диска ПК в память (минутки + ликвидации + фандинг + стакан).
use crate::vremya::{den, sekundy};
use crate::Prokat;
use dannye::chtenie::{self, Minutki, KN, KS};
use dannye::Moneta;
use rayon::prelude::*;
use std::collections::HashMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

fn kesh_knigi(put: &Path) -> Option<Vec<(i64, [f32; KS])>> {
    let mut b = Vec::new();
    std::fs::File::open(put).ok()?.read_to_end(&mut b).ok()?;
    let zap = 8 + KS * 4;
    if b.len() % zap != 0 { return None; }
    Some(b.chunks_exact(zap).map(|c| {
        let mut x = [0f32; KS];
        for j in 0..KS { x[j] = f32::from_le_bytes(c[8 + j * 4..12 + j * 4].try_into().unwrap()); }
        (i64::from_le_bytes(c[..8].try_into().unwrap()), x)
    }).collect())
}

fn zapisat_kesh(put: &Path, v: &[(i64, [f32; KS])]) {
    let mut b = Vec::with_capacity(v.len() * (8 + KS * 4));
    for (m, x) in v { b.extend(m.to_le_bytes()); for y in x { b.extend(y.to_le_bytes()); } }
    if let Ok(mut f) = std::fs::File::create(put) { let _ = f.write_all(&b); }
}

/// Перевернуть рынок (контроль «зеркало»): рост ↔ падение, покупатели ↔ продавцы, лонги ↔ шорты.
pub fn zerkalo(m: &mut Moneta) {
    let c0 = m.rynok.close[0];
    let k = c0 * c0;
    m.rynok.tik = 0.0; // в перевёрнутой цене сетки тика нет
    for i in 0..m.rynok.close.len() {
        let (h, l) = (m.rynok.high[i], m.rynok.low[i]);
        m.rynok.open[i] = k / m.rynok.open[i]; m.rynok.close[i] = k / m.rynok.close[i];
        m.rynok.high[i] = k / l; m.rynok.low[i] = k / h;
        m.tbq[i] = m.q[i] - m.tbq[i];
        m.rynok.funding[i] = -m.rynok.funding[i];
    }
    std::mem::swap(&mut m.liq_long, &mut m.liq_short);
    for i in 0..m.rynok.bid.len() { let (b, a) = (m.rynok.bid[i], m.rynok.ask[i]); m.rynok.bid[i] = k / a; m.rynok.ask[i] = k / b; }
    if let Some(kn) = m.kniga.as_mut() {
        for z in kn.x.chunks_exact_mut(KN) {
            for j in 0..20 { z.swap(j, 20 + j); } // биды ↔ аски
            z.swap(40, 41);                        // покупки ↔ продажи
        }
    }
}

/// Все монеты проката. Возвращает (монеты, t0 в секундах UTC).
pub fn vse(p: &Prokat) -> Result<(Vec<Moneta>, i64), String> {
    let imena: Vec<String> = std::fs::read_to_string(&p.monety).map_err(|e| format!("{}: {e}", p.monety))?
        .lines().map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect();
    let t0 = sekundy(&p.dannye_s);
    let t1 = sekundy(&p.ekzamen_po) + 86400 + 600; // +10 минут следующего дня: последняя игра закрывается по ним
    let papka = PathBuf::from(&p.papka);
    // ликвидации всех монет за все дни
    let mut liq: HashMap<String, Vec<(i64, f32, f32)>> = HashMap::new();
    let mut liq_ot = i64::MAX;
    let mut d = t0;
    while d < t1 {
        let f = papka.join("liquidations").join(format!("liquidations-{}.csv.gz", den(d)));
        if f.exists() { chtenie::likvidacii_dnya(&f, &mut liq)?; liq_ot = liq_ot.min(d); }
        d += 86400;
    }
    let kesh = PathBuf::from(&p.vyhod).join("..").join("kesh");
    let _ = std::fs::create_dir_all(&kesh);
    let tiki: HashMap<String, f64> = match &p.tiki {
        Some(f) => std::fs::read_to_string(f).map_err(|e| format!("{f}: {e}"))?.lines()
            .filter_map(|l| { let mut x = l.split(','); Some((x.next()?.trim().to_string(), x.next()?.trim().parse().ok()?)) }).collect(),
        None => HashMap::new(),
    };
    if p.tiki.is_some() { for im in &imena { if !tiki.contains_key(im) { return Err(format!("нет тика монеты {im}")); } } }
    let rez: Vec<Result<Moneta, String>> = imena.par_iter().map(|im| {
        let skl = chtenie::minutki_sklejka(&PathBuf::from(&p.sklejka).join(format!("{im}.npz")), t0)?;
        let konec_skl = skl.t.last().copied().unwrap_or(t0);
        let mut chasti: Vec<Minutki> = vec![skl];
        let mut d = konec_skl.div_euclid(86400) * 86400;
        while d < t1 {
            let f = PathBuf::from(&p.bars).join(im).join(format!("{}.npy", den(d)));
            if f.exists() { chasti.push(chtenie::minutki_vivaly(&f, d)?); }
            d += 86400;
        }
        let fund = chtenie::funding(&papka.join("history").join("funding").join(format!("{im}.csv"))).unwrap_or_default();
        // стакан: кеш минутных снимков по монете
        let kf = kesh.join(format!("kniga2_{im}_{}_{}.bin", p.dannye_s, p.ekzamen_po));
        let kniga = match kesh_knigi(&kf) {
            Some(k) => k,
            None => {
                let mut k = Vec::new();
                let mut d = t0;
                while d < t1 {
                    let fl = chtenie::fajly_knigi(&papka.join("book").join(im), &den(d));
                    if !fl.is_empty() { k.extend(chtenie::kniga_dnya(&fl)?); }
                    d += 86400;
                }
                zapisat_kesh(&kf, &k);
                k
            }
        };
        let mut m = chtenie::sobrat(im, &chasti, t0, t1, &fund, liq.get(im), liq_ot, &kniga)?;
        m.rynok.tik = tiki.get(im).copied().unwrap_or(0.0);
        if p.zerkalo { zerkalo(&mut m); }
        Ok(m)
    }).collect();
    let mut out = Vec::new();
    for r in rez { out.push(r?); }
    Ok((out, t0))
}
