//! Синтетический рынок для проверок: случайное блуждание + (по желанию) подложенный простой сигнал.
//! Подсадка: после всплеска объёма (минута с оборотом ×8) цена `dlit` минут идёт на `sila` сигм в минуту
//! в сторону всплеска: доля покупок 0.8 → вверх, 0.2 → вниз (поровну, поэтому общего сноса вверх нет
//! и «всегда лонг» ничего не зарабатывает: заработать можно только по сигналу).
//! Нужна, чтобы доказать: игра, награда и учёба вместе способны найти простое правило. Не нашёл = ошибка в коде.

use crate::sreda::Rng;
use dannye::Moneta;

pub fn rynok(t: usize, zerno: u64, sila: f64, dlit: usize) -> Moneta {
    let mut r = Rng(zerno);
    let mut norm = move || { let (a, b) = (r.dolya().max(1e-12), r.dolya()); ((-2.0 * a.ln()).sqrt() * (2.0 * std::f64::consts::PI * b).cos(), r.dolya()) };
    let sig = 0.0008;
    let mut m = Moneta::default();
    let mut p = 100.0f64;
    let mut ostalos = 0usize;
    let mut znak = 1.0f64;
    for i in 0..t {
        let (z, u) = norm();
        let (z2, u2) = norm();
        let dreif = if ostalos > 0 { ostalos -= 1; znak * sila * sig } else { 0.0 };
        let o = p;
        let c = p * (z * sig + dreif).exp();
        let h = o.max(c) * (1.0 + z2.abs() * sig * 0.3);
        let l = o.min(c) * (1.0 - u2 * sig * 0.3);
        let vsplesk = sila > 0.0 && u < 0.03 && ostalos == 0;
        let q = 1e5 * (0.5 + u2) * if vsplesk { 8.0 } else { 1.0 };
        if vsplesk { ostalos = dlit; znak = if z2 > 0.0 { 1.0 } else { -1.0 }; }
        m.rynok.t.push(i as i64 * 60); m.rynok.open.push(o); m.rynok.high.push(h); m.rynok.low.push(l); m.rynok.close.push(c);
        m.rynok.funding.push(0.0); m.q.push(q); m.tbq.push(q * if vsplesk { if z2 > 0.0 { 0.8 } else { 0.2 } } else { 0.5 });
        m.liq_long.push(0.0); m.liq_short.push(0.0); m.liq_est.push(false);
        p = c;
    }
    m.rynok.imya = format!("SINT{zerno}");
    m
}
