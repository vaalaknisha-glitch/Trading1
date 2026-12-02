//! Награда: все версии в одном месте, выбор в настройках.
//! V1 (основная, правила Ивана ровно): каждую минуту награда = изменение капитала в $ (уже после комиссий и штрафов
//!     за время); сумма за игру = итог сверх 500 $; смерть = дополнительно −shtraf_smert.
//! V2 (подписанный вариант): то же в логарифме капитала («чем меньше баланс, тем больнее»), масштаб ×depozit.
//! V3 (подписанный вариант): дифференциальный Шарп (Moody & Saffell 1998) по минутным изменениям капитала.
//! Масштаб: награду делим на `masshtab` $ (по умолчанию 1 $), чтобы числа для сети были порядка единицы.

use igra::{Nastrojki, Shag};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum Versiya {
    V1Dollary,
    V2Logarifm,
    V3Sharp,
}

#[derive(Clone, Copy, Debug)]
pub struct Nagrada {
    pub versiya: Versiya,
    pub masshtab: f64,
    pub eta: f64, // скорость забывания для дифф. Шарпа
}

/// Состояние награды одной игры (нужно для V2 и V3).
#[derive(Clone, Copy, Debug, Default)]
pub struct Sostoyanie {
    pub a: f64, // скользящее среднее доходности
    pub b: f64, // скользящее среднее квадрата
}

impl Nagrada {
    pub fn v1() -> Self {
        Self { versiya: Versiya::V1Dollary, masshtab: 1.0, eta: 1.0 / 240.0 }
    }

    /// `kap_do` — капитал до шага, $; `sh` — результат шага игры.
    pub fn schitat(&self, sh: &Shag, kap_do: f64, n: &Nastrojki, s: &mut Sostoyanie) -> f32 {
        let smert = if sh.smert { -n.shtraf_smert } else { 0.0 };
        let r = match self.versiya {
            Versiya::V1Dollary => sh.d_kapital + smert,
            Versiya::V2Logarifm => {
                let k0 = kap_do.max(1.0);
                let k1 = (kap_do + sh.d_kapital).max(1.0);
                n.depozit * (k1 / k0).ln() + smert
            }
            Versiya::V3Sharp => {
                let x = sh.d_kapital / n.depozit * 1e4; // доходность в б.п. депозита
                let da = x - s.a;
                let db = x * x - s.b;
                let den = (s.b - s.a * s.a).max(1e-6).powf(1.5);
                let d = (s.b * da - 0.5 * s.a * db) / den;
                s.a += self.eta * da;
                s.b += self.eta * db;
                d.clamp(-50.0, 50.0) + smert
            }
        };
        (r / self.masshtab) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn v1_summa_ravna_itogu_i_smert_shtrafuetsya() {
        let n = Nastrojki::v1(10.0);
        let g = Nagrada::v1();
        let mut s = Sostoyanie::default();
        let a = g.schitat(&Shag { d_kapital: -1.25, ..Default::default() }, 500.0, &n, &mut s);
        assert!((a + 1.25).abs() < 1e-6);
        let b = g.schitat(&Shag { d_kapital: -3.0, smert: true, konec: true, ..Default::default() }, 3.0, &n, &mut s);
        assert!((b + 503.0).abs() < 1e-4);
    }

    #[test]
    fn v2_poterya_bolnee_pri_malom_balanse() {
        let n = Nastrojki::v1(10.0);
        let g = Nagrada { versiya: Versiya::V2Logarifm, ..Nagrada::v1() };
        let mut s = Sostoyanie::default();
        let pri500 = g.schitat(&Shag { d_kapital: -10.0, ..Default::default() }, 500.0, &n, &mut s);
        let pri100 = g.schitat(&Shag { d_kapital: -10.0, ..Default::default() }, 100.0, &n, &mut s);
        assert!(pri100 < pri500 && pri500 < 0.0);
        assert!((pri500 as f64 + 10.1).abs() < 0.05); // при 500 $ почти как в долларах
    }

    #[test]
    fn v3_rovnyj_rost_luchshe_rvanogo() {
        let n = Nastrojki::v1(10.0);
        let g = Nagrada { versiya: Versiya::V3Sharp, ..Nagrada::v1() };
        let (mut s1, mut s2) = (Sostoyanie::default(), Sostoyanie::default());
        let (mut r1, mut r2) = (0.0f64, 0.0f64);
        for k in 0..2000 {
            r1 += g.schitat(&Shag { d_kapital: 0.05, ..Default::default() }, 500.0, &n, &mut s1) as f64;
            let x = if k % 2 == 0 { 1.05 } else { -0.95 };
            r2 += g.schitat(&Shag { d_kapital: x, ..Default::default() }, 500.0, &n, &mut s2) as f64;
        }
        assert!(r1 > r2, "{r1} {r2}");
    }
}
