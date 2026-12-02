//! Скользящие окна «назад от текущей минуты». Свеча таймфрейма k в минуте t = минуты (t−k, t].
//! Свечи старших таймфреймов привязаны к текущей минуте, а не к календарю: так в них нет будущего
//! и не нужно ждать закрытия часа.

use std::collections::VecDeque;

pub const TFS: [usize; 6] = [1, 15, 60, 240, 480, 720];
pub const SUTKI: usize = 1440;

/// Скользящий максимум (или минимум при `min = true`) по окну k, O(T).
pub fn skolz_ekstremum(x: &[f32], k: usize, min: bool) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    let mut dq: VecDeque<usize> = VecDeque::new();
    for i in 0..x.len() {
        while let Some(&b) = dq.back() {
            let huzhe = if min { x[b] >= x[i] } else { x[b] <= x[i] };
            if huzhe { dq.pop_back(); } else { break; }
        }
        dq.push_back(i);
        if dq[0] + k <= i { dq.pop_front(); }
        out[i] = x[dq[0]];
    }
    out
}

/// Префиксные суммы: p[i+1] = x[0] + … + x[i].
pub fn prefiks(x: &[f64]) -> Vec<f64> {
    let mut p = Vec::with_capacity(x.len() + 1);
    p.push(0.0);
    let mut s = 0.0;
    for &v in x { s += v; p.push(s); }
    p
}

/// Сумма по окну (i−k, i] по префиксам; у начала ряда окно обрезается.
#[inline]
pub fn summa(p: &[f64], i: usize, k: usize) -> f64 {
    let a = (i + 1).saturating_sub(k);
    p[i + 1] - p[a]
}

/// Готовые окна одной монеты.
pub struct Okna {
    pub ln_c: Vec<f32>,
    pub ln_o: Vec<f32>,
    pub ln_h: Vec<Vec<f32>>, // по TFS
    pub ln_l: Vec<Vec<f32>>,
    pub p_q: Vec<f64>,
    pub p_tbq: Vec<f64>,
    pub p_r: Vec<f64>,  // префикс минутных лог-доходностей
    pub p_r2: Vec<f64>, // префикс их квадратов
    pub ln_h_sut: Vec<f32>,
    pub ln_l_sut: Vec<f32>,
    pub p_ll: Vec<f64>, // префикс ликвидаций лонгов
    pub p_ls: Vec<f64>,
}

impl Okna {
    pub fn novye(open: &[f64], high: &[f64], low: &[f64], close: &[f64], q: &[f64], tbq: &[f64], ll: &[f32], ls: &[f32]) -> Self {
        let f = |v: &[f64]| v.iter().map(|x| x.ln() as f32).collect::<Vec<f32>>();
        let (ln_o, lh, ll_, ln_c) = (f(open), f(high), f(low), f(close));
        let mut r = vec![0f64; close.len()];
        for i in 1..close.len() { r[i] = (close[i] / close[i - 1]).ln(); }
        let r2: Vec<f64> = r.iter().map(|x| x * x).collect();
        Self {
            ln_h: TFS.iter().map(|&k| skolz_ekstremum(&lh, k, false)).collect(),
            ln_l: TFS.iter().map(|&k| skolz_ekstremum(&ll_, k, true)).collect(),
            ln_h_sut: skolz_ekstremum(&lh, SUTKI, false),
            ln_l_sut: skolz_ekstremum(&ll_, SUTKI, true),
            p_q: prefiks(q), p_tbq: prefiks(tbq), p_r: prefiks(&r), p_r2: prefiks(&r2),
            p_ll: prefiks(&ll.iter().map(|&x| x as f64).collect::<Vec<_>>()),
            p_ls: prefiks(&ls.iter().map(|&x| x as f64).collect::<Vec<_>>()),
            ln_c, ln_o,
        }
    }

    /// Минутная волатильность за последние сутки (стандартное отклонение лог-доходностей), не меньше 1e-5.
    #[inline]
    pub fn sigma(&self, i: usize) -> f64 {
        let n = (i + 1).min(SUTKI) as f64;
        let m = summa(&self.p_r, i, SUTKI) / n;
        let v = summa(&self.p_r2, i, SUTKI) / n - m * m;
        v.max(0.0).sqrt().max(1e-5)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ekstremum_sovpadaet_s_pryamym_schyotom() {
        let x: Vec<f32> = (0..500).map(|i| ((i * 37 % 101) as f32).sin() * 10.0).collect();
        for &k in &[1usize, 3, 15, 60] {
            let mx = skolz_ekstremum(&x, k, false); let mn = skolz_ekstremum(&x, k, true);
            for i in 0..x.len() {
                let a = (i + 1).saturating_sub(k);
                let pm = x[a..=i].iter().cloned().fold(f32::MIN, f32::max);
                let pn = x[a..=i].iter().cloned().fold(f32::MAX, f32::min);
                assert_eq!(mx[i], pm); assert_eq!(mn[i], pn);
            }
        }
    }
    #[test]
    fn summa_okna() {
        let p = prefiks(&[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(summa(&p, 3, 2), 7.0); assert_eq!(summa(&p, 1, 5), 3.0);
    }
}
