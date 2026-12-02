//! П3б: фон рынка для сети «потолок». Только прошлое: всё в минуте `i` считается из минут `0..=i` (закрытые минуты).
//! Состав (N_DOP чисел на точку):
//!   0..15  ход рынка: по окнам 1м, 15м, 1ч, 4ч, 24ч среднее и медиана доходности монет и доля растущих
//!          (только монеты, у которых минута i есть: оборот минуты > 0);
//!   15..18 монета против рынка: доходность минус бета × доходность BTC за 1ч, 4ч, 24ч, в своих сигмах;
//!   18..21 место монеты среди монет с минутой i по доходности за 1ч, 4ч, 24ч (−1 худшая … +1 лучшая);
//!   21     бета к BTC по минутным доходностям за прошлые 24 ч;
//!   22     доля монет, у которых минута i есть;
//!   23..25 фандинг: последняя начисленная ставка (известна в минуту i) и сколько минут назад;
//!   25..27 час суток: синус и косинус (можно выключить).
//! Дня недели нет. Индикаторов нет.
use dannye::okna::{prefiks, summa, Okna, SUTKI};
use dannye::priznaki::{self, N_RYNOK, N_SVECHI};
use dannye::Moneta;
use rayon::prelude::*;

pub const OKNA_RYNKA: [usize; 5] = [1, 15, 60, 240, 1440];
pub const OKNA_MONETY: [usize; 3] = [60, 240, 1440];
pub const N_DOP: usize = 27;

pub struct Fon {
    pub i_btc: usize,
    pub i_eth: usize,
    pub t0: i64,
    /// T × 15: ход рынка по минутам
    rynok: Vec<f32>,
    /// T: сколько монет имеют минуту i
    pub n_est: Vec<u16>,
    /// по монетам: префикс произведений минутных доходностей монеты и BTC
    p_cb: Vec<Vec<f64>>,
    fund_stavka: Vec<Vec<f32>>,
    fund_davno: Vec<Vec<u32>>,
}

#[inline]
fn ogr(x: f64, m: f64) -> f32 { x.clamp(-m, m) as f32 }
#[inline]
fn hod(ok: &Okna, i: usize, k: usize) -> f64 { (ok.ln_c[i] - ok.ln_c[i - k]) as f64 }
#[inline]
fn est(m: &Moneta, i: usize) -> bool { m.q[i] > 0.0 }

impl Fon {
    pub fn novyj(monety: &[Moneta], okna: &[Okna], t0: i64, i_btc: usize, i_eth: usize) -> Self {
        let t = monety[0].rynok.len();
        for m in monety { assert_eq!(m.rynok.len(), t, "у монет разная длина ряда"); }
        let r = |m: &Moneta| -> Vec<f64> { let c = &m.rynok.close; (0..t).map(|i| if i == 0 { 0.0 } else { (c[i] / c[i - 1]).ln() }).collect() };
        let rb = r(&monety[i_btc]);
        let p_cb: Vec<Vec<f64>> = monety.par_iter().map(|m| { let rc = r(m); prefiks(&rc.iter().zip(&rb).map(|(a, b)| a * b).collect::<Vec<_>>()) }).collect();
        let nk = OKNA_RYNKA.len() * 3;
        let mut rynok = vec![0f32; t * nk];
        let mut n_est = vec![0u16; t];
        rynok.par_chunks_mut(nk).zip(n_est.par_iter_mut()).enumerate().for_each(|(i, (o, ne))| {
            if i < SUTKI { return; }
            let zhivye: Vec<usize> = (0..monety.len()).filter(|&c| est(&monety[c], i)).collect();
            *ne = zhivye.len() as u16;
            if zhivye.is_empty() { return; }
            let mut v = vec![0f64; zhivye.len()];
            for (ki, &k) in OKNA_RYNKA.iter().enumerate() {
                for (j, &c) in zhivye.iter().enumerate() { v[j] = hod(&okna[c], i, k); }
                let n = v.len() as f64;
                let sr = v.iter().sum::<f64>() / n;
                let rast = v.iter().filter(|x| **x > 0.0).count() as f64 / n;
                v.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let med = if v.len() % 2 == 1 { v[v.len() / 2] } else { 0.5 * (v[v.len() / 2 - 1] + v[v.len() / 2]) };
                let msh = 1e-3 * (k as f64).sqrt();
                o[ki * 3] = ogr(sr / msh, 10.0);
                o[ki * 3 + 1] = ogr(med / msh, 10.0);
                o[ki * 3 + 2] = ogr((rast - 0.5) * 4.0, 2.0);
            }
        });
        let (mut fund_stavka, mut fund_davno) = (Vec::new(), Vec::new());
        for m in monety {
            let (mut st, mut dv) = (vec![0f32; t], vec![u32::MAX; t]);
            let (mut posl, mut kogda) = (0f32, None::<usize>);
            for i in 0..t {
                if m.rynok.funding[i] != 0.0 { posl = m.rynok.funding[i] as f32; kogda = Some(i); }
                st[i] = posl;
                if let Some(k) = kogda { dv[i] = (i - k) as u32; }
            }
            fund_stavka.push(st); fund_davno.push(dv);
        }
        Self { i_btc, i_eth, t0, rynok, n_est, p_cb, fund_stavka, fund_davno }
    }

    /// Бета монеты к BTC по минутным доходностям за прошлые сутки (минуты (i−1440, i]).
    pub fn beta(&self, okna: &[Okna], m: usize, i: usize) -> f64 {
        let n = SUTKI as f64;
        let (scb, sc) = (summa(&self.p_cb[m], i, SUTKI), summa(&okna[m].p_r, i, SUTKI));
        let (sb, sb2) = (summa(&okna[self.i_btc].p_r, i, SUTKI), summa(&okna[self.i_btc].p_r2, i, SUTKI));
        let (cov, var) = (scb / n - sc * sb / n / n, sb2 / n - sb * sb / n / n);
        (cov / var.max(1e-12)).clamp(-2.0, 5.0)
    }

    /// Дополнительные входы монеты `m` в минуте `i` (i ≥ MIN_I). `chas = false` обнуляет час суток.
    pub fn dop(&self, monety: &[Moneta], okna: &[Okna], m: usize, i: usize, chas: bool, out: &mut [f32]) {
        debug_assert!(out.len() >= N_DOP && i >= SUTKI);
        let nk = OKNA_RYNKA.len() * 3;
        out[..nk].copy_from_slice(&self.rynok[i * nk..(i + 1) * nk]);
        let mut p = nk;
        let beta = self.beta(okna, m, i);
        let sig = okna[m].sigma(i);
        for &k in OKNA_MONETY.iter() {
            out[p] = ogr((hod(&okna[m], i, k) - beta * hod(&okna[self.i_btc], i, k)) / (sig * (k as f64).sqrt()), 10.0);
            p += 1;
        }
        let n = self.n_est[i] as usize;
        for &k in OKNA_MONETY.iter() {
            out[p] = if est(&monety[m], i) && n >= 2 {
                let svoj = hod(&okna[m], i, k);
                let (mut nizhe, mut ravn) = (0usize, 0usize);
                for c in 0..monety.len() {
                    if c == m || !est(&monety[c], i) { continue; }
                    let h = hod(&okna[c], i, k);
                    if h < svoj { nizhe += 1; } else if h == svoj { ravn += 1; }
                }
                ((nizhe as f64 + 0.5 * ravn as f64) / (n - 1) as f64 * 2.0 - 1.0) as f32
            } else { 0.0 };
            p += 1;
        }
        out[p] = ogr(beta - 1.0, 3.0);
        out[p + 1] = n as f32 / monety.len() as f32;
        out[p + 2] = ogr(self.fund_stavka[m][i] as f64 * 1e4, 10.0);
        out[p + 3] = (self.fund_davno[m][i].min(1440) as f32 / 480.0).min(3.0);
        p += 4;
        if chas {
            // момент решения = закрытие минуты i
            let sek = (self.t0 + (i as i64 + 1) * 60).rem_euclid(86400) as f64;
            let ugol = 2.0 * std::f64::consts::PI * sek / 86400.0;
            out[p] = ugol.sin() as f32; out[p + 1] = ugol.cos() as f32;
        } else { out[p] = 0.0; out[p + 1] = 0.0; }
        p += 2;
        debug_assert_eq!(p, N_DOP);
    }

    /// Свечи монеты `kto` (BTC или ETH) в минуте i: N_SVECHI чисел, тот же вид, что у самой монеты. `tmp` длины N_RYNOK.
    pub fn svechi(monety: &[Moneta], okna: &[Okna], kto: usize, i: usize, tmp: &mut [f32], out: &mut [f32]) {
        priznaki::rynok(&monety[kto], &okna[kto], i, &mut tmp[..N_RYNOK]);
        out[..N_SVECHI].copy_from_slice(&tmp[..N_SVECHI]);
    }
}

/// Копия монеты, обрезанная на первых `n` минутах, без стакана (для проверки на заглядывание).
pub fn obrezat(m: &Moneta, n: usize) -> Moneta {
    let mut k = Moneta::default();
    k.rynok.imya = m.rynok.imya.clone(); k.rynok.pol_spreda = m.rynok.pol_spreda; k.rynok.tik = m.rynok.tik;
    k.rynok.t = m.rynok.t[..n].to_vec(); k.rynok.open = m.rynok.open[..n].to_vec(); k.rynok.high = m.rynok.high[..n].to_vec();
    k.rynok.low = m.rynok.low[..n].to_vec(); k.rynok.close = m.rynok.close[..n].to_vec(); k.rynok.funding = m.rynok.funding[..n].to_vec();
    k.q = m.q[..n].to_vec(); k.tbq = m.tbq[..n].to_vec();
    k.liq_long = m.liq_long[..n].to_vec(); k.liq_short = m.liq_short[..n].to_vec(); k.liq_est = m.liq_est[..n].to_vec();
    k
}

pub fn okna_vseh(monety: &[Moneta]) -> Vec<Okna> {
    monety.par_iter().map(|m| Okna::novye(&m.rynok.open, &m.rynok.high, &m.rynok.low, &m.rynok.close, &m.q, &m.tbq, &m.liq_long, &m.liq_short)).collect()
}

/// Проверка на заглядывание: новые входы всех монет в минуте i по полным данным и по данным, обрезанным на минуте i.
/// Возвращает число различающихся чисел (должно быть 0).
pub fn razlichij_pri_obrezke(monety: &[Moneta], okna: &[Okna], fon: &Fon, i: usize) -> usize {
    let obr: Vec<Moneta> = monety.iter().map(|m| obrezat(m, i + 1)).collect();
    let ok2 = okna_vseh(&obr);
    let fon2 = Fon::novyj(&obr, &ok2, fon.t0, fon.i_btc, fon.i_eth);
    let mut razl = 0;
    let (mut a, mut b) = (vec![0f32; N_DOP], vec![0f32; N_DOP]);
    for m in 0..monety.len() {
        fon.dop(monety, okna, m, i, true, &mut a); fon2.dop(&obr, &ok2, m, i, true, &mut b);
        razl += a.iter().zip(&b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
    }
    let (mut tmp, mut s1, mut s2) = (vec![0f32; N_RYNOK], vec![0f32; N_SVECHI], vec![0f32; N_SVECHI]);
    for kto in [fon.i_btc, fon.i_eth] {
        Fon::svechi(monety, okna, kto, i, &mut tmp, &mut s1); Fon::svechi(&obr, &ok2, kto, i, &mut tmp, &mut s2);
        razl += s1.iter().zip(&s2).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
    }
    razl
}

#[cfg(test)]
mod tests {
    use super::*;
    use dannye::priznaki::MIN_I;

    fn rynok(n: usize, t: usize) -> Vec<Moneta> {
        (0..n).map(|k| {
            let mut m = ucheba::sintetika::rynok(t, 500 + k as u64, 0.0, 10);
            for i in 0..t {
                if i % 480 == 0 { m.rynok.funding[i] = 1e-4 * ((i / 480 + k) % 7) as f64 - 2e-4; }
                if k >= 2 && (i * 31 + k * 17) % 97 == 0 { m.q[i] = 0.0; m.tbq[i] = 0.0; } // минуты нет
            }
            m
        }).collect()
    }
    fn vse(monety: &[Moneta], i: usize) -> Vec<f32> {
        let ok = okna_vseh(monety);
        let f = Fon::novyj(monety, &ok, 1_700_000_040, 0, 1);
        let mut v = vec![0f32; monety.len() * N_DOP];
        for m in 0..monety.len() { f.dop(monety, &ok, m, i, true, &mut v[m * N_DOP..(m + 1) * N_DOP]); }
        v
    }

    /// Вход в минуте i по полным данным и по данным, обрезанным на минуте i, совпадает до бита.
    #[test]
    fn net_zaglyadyvaniya_v_budushchee() {
        let t = MIN_I + 3000;
        let monety = rynok(7, t);
        let ok = okna_vseh(&monety);
        let f = Fon::novyj(&monety, &ok, 1_700_000_040, 0, 1);
        for &i in &[MIN_I, MIN_I + 1, MIN_I + 479, MIN_I + 480, MIN_I + 1777, t - 2] {
            assert_eq!(razlichij_pri_obrezke(&monety, &ok, &f, i), 0, "минута {i}");
        }
    }

    /// Меняем будущее одной монеты (и всех сразу): входы всех монет в минуте i те же. Меняем прошлое: входы меняются (тест чувствителен).
    #[test]
    fn budushchee_ne_vliyaet_proshloe_vliyaet() {
        let t = MIN_I + 2000; let i = MIN_I + 900;
        let monety = rynok(7, t);
        let a = vse(&monety, i);
        let mut m2 = monety.clone();
        for j in i + 1..t { m2[3].rynok.close[j] *= 1.7; m2[3].rynok.high[j] *= 1.8; m2[3].rynok.open[j] *= 1.6; m2[3].q[j] *= 5.0; m2[3].rynok.funding[j] = 0.01; }
        assert_eq!(a, vse(&m2, i), "будущее одной монеты изменило входы");
        for m in m2.iter_mut() { for j in i + 1..t { m.rynok.close[j] *= 0.5; m.rynok.low[j] *= 0.4; m.q[j] = 0.0; } }
        assert_eq!(a, vse(&m2, i), "будущее всех монет изменило входы");
        let mut m3 = monety.clone();
        for j in i - 30..=i { m3[3].rynok.close[j] *= 1.05; }
        let b = vse(&m3, i);
        // у других монет сдвинулись место и ход рынка
        assert!((0..N_DOP).any(|k| a[5 * N_DOP + k] != b[5 * N_DOP + k]), "прошлое не влияет: тест слепой");
    }

    #[test]
    fn mesto_i_granicy() {
        let t = MIN_I + 600; let i = t - 5;
        let mut monety = rynok(7, t);
        for j in i - 59..=i { monety[4].rynok.close[j] *= 1.0 + 0.002 * (j + 60 - i) as f64; } // монета 4 сильно выросла за час
        monety[4].q[i] = 1e5;
        let v = vse(&monety, i);
        assert!(v.iter().all(|x| x.is_finite() && x.abs() <= 10.0));
        assert_eq!(v[4 * N_DOP + 18], 1.0, "лучшая за час монета должна иметь место +1");
        let f = &v[0..N_DOP];
        assert_eq!(f[15], 0.0); assert!(f[21].abs() < 1e-6, "BTC против себя: остаток 0, бета 1"); // монета 0 = BTC
        assert!(f[25] != 0.0 || f[26] != 0.0);
    }
}
