//! Контрольные боты: с ними сравнивается каждый результат игрового бота.
//!   - «ничего не делать»: только штраф простоя;
//!   - случайный бот с тем же числом и той же длиной сделок (момент и сторона случайны);
//!   - всегда лонг / всегда шорт на тех же моментах;
//!   - «направление прошлой недели» на тех же моментах.
//! Все считаются тем же кодом игры (крейт igra), по рынку, с теми же комиссиями и штрафами.

use igra::{Igra, Nastrojki, Rynok};
use ucheba::sreda::Rng;

/// Итог одной контрольной игры.
#[derive(Clone, Copy, Debug, Default)]
pub struct Itog {
    pub itog: f64, // капитал в конце − депозит, $
    pub smert: bool,
    pub sdelok: u32,
}

/// Сыграть игру с минуты `i0` по плану сделок: (минута решения о входе, сторона, сколько минут держать).
pub fn po_planu(r: &Rynok, n: &Nastrojki, i0: usize, plan: &[(usize, i8, usize)]) -> Itog {
    let mut g = Igra::novaya(0, i0, n);
    let mut k = 0;
    let mut vyhod = usize::MAX;
    let mut smert = false;
    for _ in 0..n.dlina_igry {
        let a = if g.storona != 0 {
            if g.i >= vyhod { 1 } else { 0 }
        } else if k < plan.len() && g.i >= plan[k].0 {
            vyhod = g.i + 1 + plan[k].2;
            let a = if plan[k].1 > 0 { 2 } else { 3 };
            k += 1;
            a
        } else { 0 };
        let sh = g.shag(a, r, n);
        if sh.konec { smert = sh.smert; break; }
    }
    Itog { itog: g.kapital(r) - n.depozit, smert, sdelok: g.n_sdelok }
}

/// «Ничего не делать» за одну игру.
pub fn nichego(r: &Rynok, n: &Nastrojki, i0: usize) -> Itog { po_planu(r, n, i0, &[]) }

/// План сделок бота из сыгранной игры: (минута решения, сторона, минут в сделке).
pub fn plan_iz_igry(g: &Igra) -> Vec<(usize, i8, usize)> {
    g.sdelki.iter().map(|s| (s.i_vhod.saturating_sub(1), s.storona, s.i_vyhod.saturating_sub(s.i_vhod).max(1))).collect()
}

/// Случайный бот: то же число сделок и те же длины, моменты и стороны случайны (без пересечений).
pub fn sluchajnyj_plan(plan: &[(usize, i8, usize)], i0: usize, dlina: usize, rng: &mut Rng) -> Vec<(usize, i8, usize)> {
    let zanyato: usize = plan.iter().map(|p| p.2 + 2).sum();
    let svobodno = dlina.saturating_sub(zanyato + 2);
    let mut otstupy: Vec<usize> = (0..plan.len()).map(|_| rng.do_n(svobodno + 1)).collect();
    otstupy.sort();
    let mut dliny: Vec<usize> = plan.iter().map(|p| p.2).collect();
    for k in (1..dliny.len()).rev() { let j = rng.do_n(k + 1); dliny.swap(k, j); }
    let mut out = Vec::new();
    let mut sdvig = 0;
    for (k, &o) in otstupy.iter().enumerate() {
        out.push((i0 + o + sdvig, if rng.dolya() < 0.5 { 1 } else { -1 }, dliny[k]));
        sdvig += dliny[k] + 2;
    }
    out
}

/// Тот же план с одной стороной (всегда лонг / всегда шорт / сторона по функции).
pub fn so_storonoj(plan: &[(usize, i8, usize)], f: impl Fn(usize) -> i8) -> Vec<(usize, i8, usize)> {
    plan.iter().map(|&(i, _, d)| (i, f(i), d)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    fn rynok(n: usize) -> Rynok {
        let p: Vec<f64> = (0..n).map(|i| 100.0 * (1.0 + 0.0005 * i as f64)).collect();
        Rynok { imya: "T".into(), t: (0..n as i64).map(|k| k * 60).collect(), open: p.clone(), high: p.clone(), low: p.clone(), close: p, funding: vec![0.0; n] }
    }
    #[test]
    fn nichego_stoit_tolko_prostoj() {
        let mut n = Nastrojki::v1(10.0); n.dlina_igry = 120;
        let it = nichego(&rynok(200), &n, 0);
        let ozhid: f64 = (0..120).map(|k| 0.01 / 60.0 * (1.0 + k as f64 / 60.0)).sum();
        assert!((it.itog + ozhid).abs() < 1e-9 && it.sdelok == 0 && !it.smert);
    }
    #[test]
    fn long_na_roste_luchshe_shorta() {
        let mut n = Nastrojki::v1(10.0); n.dlina_igry = 120;
        let r = rynok(200);
        let plan = vec![(5usize, 1i8, 30usize), (60, 1, 20)];
        let l = po_planu(&r, &n, 0, &plan);
        let s = po_planu(&r, &n, 0, &so_storonoj(&plan, |_| -1));
        assert_eq!(l.sdelok, 2); assert!(l.itog > 0.0 && s.itog < 0.0 && l.itog > s.itog);
    }
    #[test]
    fn sluchajnyj_plan_bez_peresechenij() {
        let plan = vec![(0usize, 1i8, 10usize), (0, 1, 30), (0, -1, 5)];
        let mut rng = Rng(3);
        for _ in 0..200 {
            let p = sluchajnyj_plan(&plan, 1000, 240, &mut rng);
            assert_eq!(p.len(), 3);
            let mut d: Vec<usize> = p.iter().map(|x| x.2).collect(); d.sort(); assert_eq!(d, vec![5, 10, 30]);
            for w in p.windows(2) { assert!(w[0].0 + w[0].2 + 2 <= w[1].0); }
            assert!(p[0].0 >= 1000 && p[2].0 + p[2].2 < 1240);
        }
    }
}
