//! Вход бота в минуте `i`: один плоский вектор f32. Состав печатается в отчёт перед учёбой (`opisanie`),
//! чтобы ни один вход не выпал молча.

use crate::chtenie::KN;
use crate::okna::{summa, Okna, SUTKI, TFS};
use crate::Moneta;
use igra::{Igra, Nastrojki, Rynok};

pub const NSV: usize = 32; // свечей на таймфрейм
pub const NPS: usize = 6; // чисел на свечу: открытие, максимум, минимум, закрытие, объём, доля покупок
pub const N_SVECHI: usize = TFS.len() * NSV * NPS;
pub const N_SUTKI: usize = 6;
pub const LIQ_OKNA: [usize; 4] = [1, 15, 60, 240];
pub const N_LIQ: usize = LIQ_OKNA.len() * 2 + 1;
pub const KB: usize = 8; // минутных снимков стакана подряд
pub const N_KNIGA: usize = KB * KN + 1;
pub const N_SOST: usize = 12;
pub const N_RYNOK: usize = N_SVECHI + N_SUTKI + N_LIQ + N_KNIGA;
pub const N_VSEGO: usize = N_RYNOK + N_SOST;
/// Первая минута, с которой вход полный (32 свечи по 12 ч + сутки).
pub const MIN_I: usize = TFS[TFS.len() - 1] * NSV + SUTKI;

#[inline]
fn ogr(x: f64, m: f64) -> f32 { x.clamp(-m, m) as f32 }

/// Рыночная часть входа (N_RYNOK чисел) для монеты в минуте `i`. Требует `i >= MIN_I`.
pub fn rynok(m: &Moneta, ok: &Okna, i: usize, out: &mut [f32]) {
    debug_assert!(i >= MIN_I && out.len() >= N_RYNOK);
    let sig = ok.sigma(i);
    let c = ok.ln_c[i] as f64;
    let q_min = (summa(&ok.p_q, i, SUTKI) / SUTKI as f64).max(1e-9); // средний оборот минуты за сутки
    let mut p = 0;
    // --- свечи 1м, 15м, 1ч, 4ч, 8ч, 12ч: от свежей к старой ---
    for (ti, &k) in TFS.iter().enumerate() {
        let msh = sig * (k as f64).sqrt();
        for j in 0..NSV {
            let t = i - j * k; // последняя минута свечи
            let t_otkr = t + 1 - k; // первая минута свечи
            out[p] = ogr((ok.ln_o[t_otkr] as f64 - c) / msh / (j as f64 + 1.0).sqrt(), 10.0);
            out[p + 1] = ogr((ok.ln_h[ti][t] as f64 - c) / msh / (j as f64 + 1.0).sqrt(), 10.0);
            out[p + 2] = ogr((ok.ln_l[ti][t] as f64 - c) / msh / (j as f64 + 1.0).sqrt(), 10.0);
            out[p + 3] = ogr((ok.ln_c[t] as f64 - c) / msh / (j as f64 + 1.0).sqrt(), 10.0);
            let q = summa(&ok.p_q, t, k);
            out[p + 4] = ogr((q / (q_min * k as f64) + 1e-3).ln(), 7.0);
            out[p + 5] = if q > 0.0 { ogr((summa(&ok.p_tbq, t, k) / q - 0.5) * 4.0, 2.0) } else { 0.0 };
            p += NPS;
        }
    }
    // --- сутки: куда и насколько ушла цена, максимум и минимум, объём, покупки, сила хода ---
    let ms = sig * (SUTKI as f64).sqrt();
    out[p] = ogr((c - ok.ln_c[i - SUTKI] as f64) / ms, 10.0);
    out[p + 1] = ogr((ok.ln_h_sut[i] as f64 - c) / ms, 10.0);
    out[p + 2] = ogr((ok.ln_l_sut[i] as f64 - c) / ms, 10.0);
    let q7 = summa(&ok.p_q, i, 7 * SUTKI) / 7.0;
    let q1 = summa(&ok.p_q, i, SUTKI);
    out[p + 3] = ogr((q1 / q7.max(1e-9) + 1e-3).ln(), 7.0);
    out[p + 4] = if q1 > 0.0 { ogr((summa(&ok.p_tbq, i, SUTKI) / q1 - 0.5) * 20.0, 5.0) } else { 0.0 };
    out[p + 5] = ogr((sig / 1e-3).ln(), 5.0);
    p += N_SUTKI;
    // --- ликвидации: сумма за 1м/15м/1ч/4ч в долях среднего оборота минуты ---
    for &k in LIQ_OKNA.iter() {
        out[p] = ogr((1.0 + summa(&ok.p_ll, i, k) / q_min * 10.0).ln(), 10.0);
        out[p + 1] = ogr((1.0 + summa(&ok.p_ls, i, k) / q_min * 10.0).ln(), 10.0);
        p += 2;
    }
    out[p] = if m.liq_est[i] { 1.0 } else { 0.0 };
    p += 1;
    // --- стакан: последние KB минутных снимков, от свежего к старому; нет записи = нули и флаг 0 ---
    match &m.kniga {
        Some(kn) if kn.est[i] => {
            for j in 0..KB {
                let t = i - j;
                if kn.est[t] { out[p..p + KN].copy_from_slice(&kn.x[t * KN..(t + 1) * KN]); } else { out[p..p + KN].fill(0.0); }
                p += KN;
            }
            out[p] = 1.0;
        }
        _ => { out[p..p + KB * KN + 1].fill(0.0); p += KB * KN; }
    }
    p += 1;
    debug_assert_eq!(p, N_RYNOK);
}

/// Своё состояние бота (N_SOST чисел).
pub fn sostoyanie(g: &Igra, r: &Rynok, n: &Nastrojki, out: &mut [f32]) {
    let v = g.storona != 0;
    out[0] = if v { 0.0 } else { 1.0 };
    out[1] = g.storona as f32;
    out[2] = ogr(g.nereal(r.close[g.i]) / n.marzha * 10.0, 10.0);
    out[3] = (g.v_sdelke_min as f32 / 60.0).min(8.0);
    out[4] = (g.prostoj_min as f32 / 240.0).min(6.0);
    match g.order {
        Some(o) => {
            out[5] = 1.0; out[6] = o.storona as f32; out[7] = (o.otstup / 0.002) as f32;
            out[8] = if o.sledovat { 1.0 } else { 0.0 }; out[9] = o.ostalos as f32 / n.limit_zhizn as f32;
        }
        None => { out[5..10].fill(0.0); }
    }
    out[10] = ogr((g.balans / n.depozit - 1.0) * 5.0, 5.0);
    // «осталось игры»: в куске суток (v1б) считается от полных суток, как на экзамене
    let polnaya = if g.dlina_polnaya > 0 { g.dlina_polnaya } else { n.dlina_igry };
    out[11] = 1.0 - ((g.i - g.i0) as u32 + g.sdvig) as f32 / polnaya as f32;
}

/// Описание входа для отчёта.
pub fn opisanie() -> String {
    format!(
        "Вход бота: {N_VSEGO} чисел. Свечи {N_SVECHI} = {} таймфреймов (минут: {:?}) × {NSV} свечей × {NPS} (открытие, максимум, минимум, закрытие, объём, доля покупок); \
сутки {N_SUTKI} (ход за 24 ч, максимум, минимум, объём к среднему за 7 дней, доля покупок, сила хода σ); \
ликвидации {N_LIQ} (лонги и шорты за {:?} мин + флаг записи); стакан {N_KNIGA} ({KB} минутных снимков × {KN} + флаг записи); \
своё состояние {N_SOST}. Индикаторов нет.",
        TFS.len(), TFS, LIQ_OKNA
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Kniga;

    fn moneta(t: usize, zerno: u64) -> Moneta {
        let mut s = zerno;
        let mut rnd = || { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((s >> 33) as f64) / (1u64 << 31) as f64 };
        let mut m = Moneta::default();
        let mut p = 100.0f64;
        for i in 0..t {
            let o = p; let c = p * (1.0 + (rnd() - 0.5) * 0.004);
            let h = o.max(c) * (1.0 + rnd() * 0.001); let l = o.min(c) * (1.0 - rnd() * 0.001);
            m.rynok.t.push(i as i64 * 60); m.rynok.open.push(o); m.rynok.high.push(h); m.rynok.low.push(l); m.rynok.close.push(c);
            m.rynok.funding.push(0.0);
            let q = 1e5 * (0.2 + rnd()); m.q.push(q); m.tbq.push(q * rnd());
            m.liq_long.push(if rnd() < 0.02 { 5e3 } else { 0.0 }); m.liq_short.push(if rnd() < 0.02 { 3e3 } else { 0.0 });
            m.liq_est.push(i > t / 2);
            p = c;
        }
        let mut kn = Kniga { x: vec![0.0; t * KN], est: vec![false; t] };
        for i in t / 2..t { kn.est[i] = rnd() > 0.05; for j in 0..KN { kn.x[i * KN + j] = rnd() as f32; } }
        m.kniga = Some(kn);
        m
    }
    fn okna(m: &Moneta) -> Okna {
        Okna::novye(&m.rynok.open, &m.rynok.high, &m.rynok.low, &m.rynok.close, &m.q, &m.tbq, &m.liq_long, &m.liq_short)
    }
    fn obrezat(m: &Moneta, n: usize) -> Moneta {
        let mut k = m.clone();
        k.rynok.t.truncate(n); k.rynok.open.truncate(n); k.rynok.high.truncate(n); k.rynok.low.truncate(n);
        k.rynok.close.truncate(n); k.rynok.funding.truncate(n); k.q.truncate(n); k.tbq.truncate(n);
        k.liq_long.truncate(n); k.liq_short.truncate(n); k.liq_est.truncate(n);
        let kn = k.kniga.as_mut().unwrap(); kn.x.truncate(n * KN); kn.est.truncate(n);
        k
    }

    /// Заглядывание в будущее: вход в минуте i по полным данным и по данным, обрезанным на минуте i, совпадает до бита.
    #[test]
    fn net_zaglyadyvaniya_v_budushchee() {
        let t = MIN_I + 3000;
        let m = moneta(t, 7);
        let ok = okna(&m);
        let mut a = vec![0f32; N_RYNOK]; let mut b = vec![0f32; N_RYNOK];
        for &i in &[MIN_I, MIN_I + 1, MIN_I + 777, MIN_I + 1500, t - 2] {
            rynok(&m, &ok, i, &mut a);
            let mk = obrezat(&m, i + 1); let okk = okna(&mk);
            rynok(&mk, &okk, i, &mut b);
            let razl = a.iter().zip(&b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
            assert_eq!(razl, 0, "минута {i}: {razl} различий");
        }
    }

    /// Будущее не влияет: меняем все данные после минуты i, вход в минуте i тот же.
    #[test]
    fn budushchee_ne_vliyaet() {
        let t = MIN_I + 2000; let i = MIN_I + 500;
        let m = moneta(t, 11);
        let mut m2 = m.clone();
        for j in i + 1..t { m2.rynok.close[j] *= 1.5; m2.rynok.high[j] *= 1.6; m2.rynok.low[j] *= 1.4; m2.rynok.open[j] *= 1.5; m2.q[j] *= 9.0; m2.liq_long[j] += 1e6; }
        let (mut a, mut b) = (vec![0f32; N_RYNOK], vec![0f32; N_RYNOK]);
        rynok(&m, &okna(&m), i, &mut a); rynok(&m2, &okna(&m2), i, &mut b);
        assert_eq!(a, b);
    }

    #[test]
    fn vse_chisla_konechny_i_ogranicheny() {
        let t = MIN_I + 500; let m = moneta(t, 3); let ok = okna(&m);
        let mut a = vec![0f32; N_RYNOK];
        rynok(&m, &ok, t - 1, &mut a);
        assert!(a.iter().all(|x| x.is_finite() && x.abs() <= 10.0));
        assert!(a[..N_SVECHI].iter().filter(|x| **x != 0.0).count() > N_SVECHI / 2);
        assert_eq!(N_VSEGO, 6 * 32 * 6 + 6 + 9 + (8 * 43 + 1) + 12);
    }
}
