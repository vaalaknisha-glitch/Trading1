//! Контрольные боты: с ними сравнивается каждый результат игрового бота.
//!   - «ничего не делать»: только штраф простоя;
//!   - случайный бот с тем же числом и той же длиной сделок (момент и сторона случайны);
//!   - всегда лонг / всегда шорт на тех же моментах;
//!   - «направление прошлой недели» на тех же моментах.
//! Все считаются тем же кодом игры (крейт igra) с теми же штрафами. Комиссия контрольной сделки = как у сделки бота:
//! если бот вошёл или вышел лимиткой (0,05 % и без проскальзывания), контрольная сделка платит столько же. Иначе бот
//! выигрывал бы у контроля просто за счёт дешёвых лимиток, а не за счёт выбора момента.

use igra::{Igra, Nastrojki, Rynok};
use ucheba::sreda::Rng;

/// Один ход плана: (минута решения о входе, сторона, сколько минут держать, сколько сторон сделки бот прошёл лимиткой: 0, 1 или 2).
pub type Hod = (usize, i8, usize, u8);

/// Итог одной контрольной игры.
#[derive(Clone, Copy, Debug, Default)]
pub struct Itog {
    pub itog: f64, // капитал в конце − депозит, $
    pub smert: bool,
    pub sdelok: u32,
    pub prosadka: f64, // наибольшая просадка от пика капитала внутри игры, $
    pub likv: u32,
}

/// Сыграть игру с минуты `i0` по плану сделок: (минута решения о входе, сторона, сколько минут держать).
pub fn po_planu(r: &Rynok, n: &Nastrojki, i0: usize, plan: &[Hod]) -> Itog {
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
    // контроль играет по рынку; за каждую сторону, которую бот прошёл лимиткой, возвращаем разницу в цене исполнения
    let skidka = n.poziciya() * ((n.taker - n.maker) + n.proskalzyvanie);
    let vozvrat: f64 = plan.iter().take(g.n_sdelok as usize).map(|p| p.3 as f64 * skidka).sum();
    Itog { itog: g.kapital(r) - n.depozit + vozvrat, smert, sdelok: g.n_sdelok, prosadka: g.prosadka, likv: g.n_likv }
}

/// «Ничего не делать» за одну игру.
pub fn nichego(r: &Rynok, n: &Nastrojki, i0: usize) -> Itog { po_planu(r, n, i0, &[]) }

/// План сделок бота из сыгранной игры: (минута решения, сторона, минут в сделке).
pub fn plan_iz_igry(g: &Igra) -> Vec<Hod> {
    g.sdelki.iter().map(|s| (s.i_vhod.saturating_sub(1), s.storona, s.i_vyhod.saturating_sub(s.i_vhod).max(1),
        s.vhod_limit as u8 + (s.prichina == igra::Prichina::Limit) as u8)).collect()
}

/// Случайный бот: то же число сделок и те же длины, моменты и стороны случайны (без пересечений).
pub fn sluchajnyj_plan(plan: &[Hod], i0: usize, dlina: usize, rng: &mut Rng) -> Vec<Hod> {
    let zanyato: usize = plan.iter().map(|p| p.2 + 2).sum();
    let svobodno = dlina.saturating_sub(zanyato + 2);
    let mut otstupy: Vec<usize> = (0..plan.len()).map(|_| rng.do_n(svobodno + 1)).collect();
    otstupy.sort();
    let mut dliny: Vec<(usize, u8)> = plan.iter().map(|p| (p.2, p.3)).collect(); // длина и тип сделки переставляются вместе
    for k in (1..dliny.len()).rev() { let j = rng.do_n(k + 1); dliny.swap(k, j); }
    let mut out = Vec::new();
    let mut sdvig = 0;
    for (k, &o) in otstupy.iter().enumerate() {
        out.push((i0 + o + sdvig, if rng.dolya() < 0.5 { 1 } else { -1 }, dliny[k].0, dliny[k].1));
        sdvig += dliny[k].0 + 2;
    }
    out
}

/// Тот же план с одной стороной (всегда лонг / всегда шорт / сторона по функции).
pub fn so_storonoj(plan: &[Hod], f: impl Fn(usize) -> i8) -> Vec<Hod> {
    plan.iter().map(|&(i, _, d, l)| (i, f(i), d, l)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    fn rynok(n: usize) -> Rynok {
        let p: Vec<f64> = (0..n).map(|i| 100.0 * (1.0 + 0.0005 * i as f64)).collect();
        Rynok { imya: "T".into(), t: (0..n as i64).map(|k| k * 60).collect(), open: p.clone(), high: p.clone(), low: p.clone(), close: p, funding: vec![0.0; n], ..Default::default() }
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
        let plan = vec![(5usize, 1i8, 30usize, 0u8), (60, 1, 20, 0)];
        let l = po_planu(&r, &n, 0, &plan);
        let s = po_planu(&r, &n, 0, &so_storonoj(&plan, |_| -1));
        assert_eq!(l.sdelok, 2); assert!(l.itog > 0.0 && s.itog < 0.0 && l.itog > s.itog);
    }
    #[test]
    fn kontrol_platit_kak_bot_za_limitki() {
        // та же сделка, но бот прошёл обе стороны лимиткой: контроль получает назад (0,1 − 0,05 + 0,025) % × 500 $ × 2 = 0,75 $
        let mut n = Nastrojki::v1(10.0); n.dlina_igry = 120;
        let r = rynok(200);
        let a = po_planu(&r, &n, 0, &[(5, 1, 30, 0)]);
        let b = po_planu(&r, &n, 0, &[(5, 1, 30, 2)]);
        assert!((b.itog - a.itog - 0.75).abs() < 1e-9, "{}", b.itog - a.itog);
    }
    #[test]
    fn sluchajnyj_plan_bez_peresechenij() {
        let plan = vec![(0usize, 1i8, 10usize, 0u8), (0, 1, 30, 2), (0, -1, 5, 1)];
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

#[cfg(test)]
mod orakul {
    use super::*;
    /// «Всезнайка» на подсаженном рынке: лонг после всплеска вверх и шорт после всплеска вниз
    /// должны зарабатывать одинаково. Если нет, в игре перекос сторон.
    #[test]
    fn orakul_long_i_short_ravny() {
        let m = ucheba::sintetika::rynok(200_000, 7, 1.0, 10);
        let mut n = Nastrojki::v1(10.0); n.dlina_igry = 60;
        let (mut sl, mut ss, mut nl, mut ns) = (0.0, 0.0, 0u32, 0u32);
        let baza = nichego(&m.rynok, &n, 1000).itog;
        for i in 1000..199_000 {
            if m.q[i] > 5.0e5 * 0.9 * 1.0 && m.q[i] > 4.0e5 {
                let vverh = m.tbq[i] > m.q[i] * 0.5;
                let st: i8 = if vverh { 1 } else { -1 };
                let it = po_planu(&m.rynok, &n, i - 5, &[(i, st, 9, 0)]).itog - baza;
                if vverh { sl += it; nl += 1 } else { ss += it; ns += 1 }
            }
        }
        let (a, b) = (sl / nl as f64, ss / ns as f64);
        println!("оракул: лонг {a:.3} $ ({nl}), шорт {b:.3} $ ({ns})");
        assert!(nl > 500 && ns > 500);
        assert!((a - b).abs() < 0.35, "перекос сторон: лонг {a}, шорт {b}");
        assert!(a > 1.0 && b > 1.0);
    }
}
