//! Аудит входа бота по тем же данным и тому же кэшу, что использует прокат.
//! Запуск: audit <настройки.toml> <папка результата>
//! Пишет: audit_chisla.csv (статистика по каждому числу рыночной части входа), audit_obrazcy.csv (20 векторов для
//! независимого пересчёта на Python), audit_liq_fund.txt (ликвидации по дням, фандинг по минутам суток).
use cikl::vremya::{den, sekundy};
use cikl::{zagruzka, Prokat};
use dannye::chtenie::KN;
use dannye::okna::{Okna, TFS};
use dannye::priznaki::{self, KB, LIQ_OKNA, MIN_I, NPS, NSV, N_RYNOK, N_SUTKI, N_SVECHI};
use std::collections::HashSet;
use std::fmt::Write as _;
use std::fs;
use ucheba::sreda::Rng;

fn imya(i: usize) -> (String, f32) {
    // имя числа и граница обрезки (0 = без обрезки)
    if i < N_SVECHI {
        let (tf, ost) = (i / (NSV * NPS), i % (NSV * NPS));
        let (j, k) = (ost / NPS, ost % NPS);
        let (n, g) = [("откр", 10.0), ("макс", 10.0), ("мин", 10.0), ("закр", 10.0), ("объём", 7.0), ("покупки", 2.0)][k];
        return (format!("свеча {}м №{j} {n}", TFS[tf]), g);
    }
    let i2 = i - N_SVECHI;
    if i2 < N_SUTKI {
        let (n, g) = [("сутки ход", 10.0), ("сутки макс", 10.0), ("сутки мин", 10.0), ("сутки объём", 7.0), ("сутки покупки", 5.0), ("сила хода", 5.0)][i2];
        return (n.to_string(), g);
    }
    let i3 = i2 - N_SUTKI;
    if i3 < LIQ_OKNA.len() * 2 { return (format!("ликвидации {} {}м", if i3 % 2 == 0 { "лонгов" } else { "шортов" }, LIQ_OKNA[i3 / 2]), 10.0); }
    if i3 == LIQ_OKNA.len() * 2 { return ("флаг ликвидаций".into(), 0.0); }
    let i4 = i3 - LIQ_OKNA.len() * 2 - 1;
    if i4 == KB * KN { return ("флаг стакана".into(), 0.0); }
    let (sn, k) = (i4 / KN, i4 % KN);
    let n = match k { 0..=9 => format!("бид отступ ур.{}", k + 1), 10..=19 => format!("бид объём ур.{}", k - 9), 20..=29 => format!("аск отступ ур.{}", k - 19),
        30..=39 => format!("аск объём ур.{}", k - 29), 40 => "поток покупок".into(), 41 => "поток продаж".into(), _ => "число сделок".into() };
    (format!("стакан снимок −{sn}м {n}"), if k == 42 { 0.0 } else { 10.0 })
}

fn main() {
    let put = std::env::args().nth(1).expect("настройки .toml");
    let kuda = std::path::PathBuf::from(std::env::args().nth(2).expect("папка результата"));
    fs::create_dir_all(&kuda).unwrap();
    let p: Prokat = toml::from_str(&fs::read_to_string(&put).unwrap()).expect("разбор настроек");
    let (monety, t0) = zagruzka::vse(&p).expect("загрузка");
    let okna: Vec<Okna> = monety.iter().map(|m| Okna::novye(&m.rynok.open, &m.rynok.high, &m.rynok.low, &m.rynok.close, &m.q, &m.tbq, &m.liq_long, &m.liq_short)).collect();
    let idx = |d: &str| ((sekundy(d) - t0) / 60) as usize;
    let (i_s, i_po) = (idx(&p.ucheba_s).max(MIN_I), idx(&p.ekzamen_po) + 1440);
    let na_monetu = 200usize;
    let mut rng = Rng(20261202);
    let n = N_RYNOK;
    let (mut nul, mut upor, mut nan, mut s1, mut s2) = (vec![0u32; n], vec![0u32; n], vec![0u32; n], vec![0f64; n], vec![0f64; n]);
    let mut raznye: Vec<HashSet<u32>> = vec![HashSet::new(); n];
    let granicy: Vec<(String, f32)> = (0..n).map(imya).collect();
    let mut buf = vec![0f32; n];
    let mut vsego = 0u32;
    let mut obrazcy = String::new();
    let mut n_obr = 0;
    for (mi, m) in monety.iter().enumerate() {
        for k in 0..na_monetu {
            let i = i_s + (rng.dolya() * (i_po - i_s) as f64) as usize;
            let i = i.min(m.rynok.close.len() - 2);
            priznaki::rynok(m, &okna[mi], i, &mut buf);
            vsego += 1;
            for j in 0..n {
                let x = buf[j];
                if !x.is_finite() { nan[j] += 1; continue; }
                if x == 0.0 { nul[j] += 1; }
                if granicy[j].1 > 0.0 && x.abs() >= granicy[j].1 - 1e-6 { upor[j] += 1; }
                s1[j] += x as f64; s2[j] += (x as f64) * (x as f64);
                if raznye[j].len() < 1000 { raznye[j].insert(x.to_bits()); }
            }
            // 20 образцов для независимого пересчёта: разные монеты (каждая ~третья) и случайные минуты
            if k == 0 && mi % 3 == 0 && n_obr < 20 || (mi == 52 && k < 20 - n_obr.min(20) && n_obr < 20) {
                let _ = write!(obrazcy, "{},{},{}", m.rynok.imya, m.rynok.t[i], m.rynok.funding[i]);
                for x in &buf { let _ = write!(obrazcy, ",{x}"); }
                obrazcy.push('\n');
                n_obr += 1;
            }
        }
    }
    let mut csv = String::from("nomer,imya,granica,dolya_nulej,dolya_v_upore,nan,srednee,razbros,raznyh,flag\n");
    let mut podozr = 0;
    for j in 0..n {
        let v = (vsego - nan[j]).max(1) as f64;
        let (sr, dn, du) = (s1[j] / v, nul[j] as f64 / v, upor[j] as f64 / v);
        let rz = (s2[j] / v - sr * sr).max(0.0).sqrt();
        let mut fl = vec![];
        if nan[j] > 0 { fl.push("NaN/inf"); }
        if raznye[j].len() <= 1 { fl.push("постоянное"); } else if dn > 0.95 { fl.push("почти всегда 0"); }
        if du > 0.05 { fl.push("упор>5%"); }
        if rz < 1e-3 && raznye[j].len() > 1 { fl.push("разброс<0.001"); }
        if !fl.is_empty() { podozr += 1; }
        let _ = writeln!(csv, "{j},{},{},{dn:.4},{du:.4},{},{sr:.5},{rz:.5},{},{}", granicy[j].0, granicy[j].1, nan[j], raznye[j].len(), fl.join("; "));
    }
    fs::write(kuda.join("audit_chisla.csv"), csv).unwrap();
    fs::write(kuda.join("audit_obrazcy.csv"), obrazcy).unwrap();
    // ликвидации по дням и фандинг по минутам суток
    let mut txt = format!("образцов {vsego}, чисел {n}, подозрительных {podozr}\n\nДень: ликвидации лонгов $, шортов $ (сумма по монетам), монет со стаканом ≥90 % минут, доля минут с bid/ask\n");
    let mut d = sekundy(&p.ucheba_s);
    while d <= sekundy(&p.ekzamen_po) {
        let a = ((d - t0) / 60) as usize;
        let (mut ll, mut ls, mut kn_ok, mut ba, mut vs) = (0f64, 0f64, 0, 0u64, 0u64);
        for m in &monety {
            let b = (a + 1440).min(m.rynok.close.len());
            for i in a..b { ll += m.liq_long[i] as f64; ls += m.liq_short[i] as f64; vs += 1; if m.rynok.bid.get(i).map(|x| x.is_finite()).unwrap_or(false) { ba += 1; } }
            if let Some(k) = &m.kniga { if (a..b).filter(|&i| k.est[i]).count() * 10 >= (b - a) * 9 { kn_ok += 1; } }
        }
        let _ = writeln!(txt, "{}: {ll:.0}, {ls:.0}, {kn_ok}, {:.3}", den(d), ba as f64 / vs.max(1) as f64);
        d += 86400;
    }
    let mut po_minute = std::collections::BTreeMap::new();
    let (mut f_pl, mut f_mi) = (0u32, 0u32);
    for m in &monety {
        for i in i_s..i_po.min(m.rynok.close.len()) {
            let f = m.rynok.funding[i];
            if f != 0.0 { *po_minute.entry((m.rynok.t[i].rem_euclid(86400)) / 60).or_insert(0u32) += 1; if f > 0.0 { f_pl += 1 } else { f_mi += 1 } }
        }
    }
    let _ = writeln!(txt, "\nФандинг: ненулевых минут по минуте суток UTC (минута: сколько): {po_minute:?}; положительных {f_pl}, отрицательных {f_mi}");
    let _ = writeln!(txt, "половина обычного спреда и тик по монетам (б.п.): {}", monety.iter().map(|m| format!("{} {:.2} тик {:.3}", m.rynok.imya, m.rynok.pol_spreda * 1e4, m.rynok.tik / m.rynok.close[m.rynok.close.len() - 1] * 1e4)).collect::<Vec<_>>().join(", "));
    fs::write(kuda.join("audit_liq_fund.txt"), &txt).unwrap();
    println!("{txt}");
}
