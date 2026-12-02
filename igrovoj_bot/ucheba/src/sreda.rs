//! Среда: тысячи игр одновременно на процессоре. Каждая игра = одна монета, свой депозит, одна сделка за раз.
//! Старт новой игры: день КОНЦА игры выбирается с весом (свежие дни чаще), минута внутри дня и монета — случайно.

use dannye::okna::Okna;
use dannye::priznaki::{self, MIN_I, N_RYNOK, N_VSEGO};
use dannye::Moneta;
use igra::{Igra, Nastrojki};
use nagrada::{Nagrada, Sostoyanie};
use rayon::prelude::*;

/// Простой генератор случайных чисел (SplitMix64): повторяемый по зерну, свой у каждой игры.
#[derive(Clone, Copy, Debug)]
pub struct Rng(pub u64);
impl Rng {
    pub fn sled(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    pub fn dolya(&mut self) -> f64 { (self.sled() >> 11) as f64 / (1u64 << 53) as f64 }
    pub fn do_n(&mut self, n: usize) -> usize { (self.dolya() * n as f64) as usize % n.max(1) }
}

/// Окно учёбы: какие монеты и какие дни (диапазоны минут) с какими весами.
#[derive(Clone, Debug)]
pub struct Okno {
    pub monety: Vec<usize>,
    /// (первая минута дня, минута после последней, вес дня)
    pub dni: Vec<(usize, usize, f64)>,
    /// Минута, дальше которой учёбе смотреть нельзя (начало дня экзамена).
    pub konec: usize,
}

impl Okno {
    /// Веса свежести: самый старый день = 1, самый свежий = `ves_svezhego`, между ними линейно.
    /// `ves_svezhego = 1` → все дни поровну.
    pub fn vesa_svezhesti(dni: &[(usize, usize)], ves_svezhego: f64) -> Vec<(usize, usize, f64)> {
        let n = dni.len();
        dni.iter().enumerate().map(|(k, &(a, b))| {
            let w = if n > 1 { 1.0 + (ves_svezhego - 1.0) * k as f64 / (n - 1) as f64 } else { 1.0 };
            (a, b, w)
        }).collect()
    }

    /// Случайный старт игры: (монета, минута). Вес дня относится к дню, в котором игра ЗАКАНЧИВАЕТСЯ:
    /// выбирается день по весу, в нём случайная минута конца, старт = конец − длина игры. Так самый свежий день
    /// (вчера) получает свой полный вес, а игра целиком лежит до `konec`. Старт не раньше первого дня окна.
    pub fn start(&self, rng: &mut Rng, dlina: usize) -> (usize, usize) {
        let summa: f64 = self.dni.iter().map(|d| d.2).sum();
        let nach = self.dni[0].0.max(MIN_I);
        for _ in 0..1000 {
            let mut x = rng.dolya() * summa;
            let mut den = self.dni[self.dni.len() - 1];
            for d in &self.dni { if x < d.2 { den = *d; break; } x -= d.2; }
            let i_kon = den.0 + rng.do_n(den.1 - den.0);
            if i_kon >= nach + dlina && i_kon + 1 < self.konec {
                return (self.monety[rng.do_n(self.monety.len())], i_kon - dlina);
            }
        }
        panic!("окно учёбы слишком короткое: нет места для игры длиной {dlina} мин");
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Schet {
    pub igr: u64,
    pub smertej: u64,
    pub summa_itog: f64,
    pub sdelok: u64,
}

pub struct Sreda<'a> {
    pub monety: &'a [Moneta],
    pub okna: &'a [Okna],
    pub n: Nastrojki,
    pub nag: Nagrada,
    pub igry: Vec<Igra>,
    pub sost: Vec<Sostoyanie>,
    pub rng: Vec<Rng>,
    pub okno: Okno,
    pub avtosbros: bool,
    pub schet: Schet,
    /// v1б: игра учёбы = кусок суточной игры такой длины (минут); 0 = выключено.
    pub sutki: u32,
    /// v1б: какие игры на последнем шаге оборвались (кусок суток) и вход их положения в момент обрыва (для оценки будущего).
    pub obr: Vec<bool>,
    pub obs_obr: Vec<f32>,
}

/// v1б: превратить новую игру в кусок суточной игры (Управление 02.12 05:55 ПК): случайное место внутри суток
/// (вход «осталось игры» как на экзамене), у половины кусков уже накопленный простой и баланс не ровно депозит,
/// чтобы бот видел положения, которые встретит на суточном экзамене. Правила игры не меняются.
pub fn kusok_sutok(g: &mut Igra, rng: &mut Rng, n: &Nastrojki, sutki: u32) {
    if sutki <= n.dlina_igry { return; }
    // шестая часть кусков = настоящее начало суток, шестая = настоящий конец (с закрытием по правилам), остальные внутри
    let x = rng.dolya();
    let sdvig = if x < 1.0 / 6.0 { 0 } else if x < 2.0 / 6.0 { sutki - n.dlina_igry } else { rng.do_n((sutki - n.dlina_igry) as usize + 1) as u32 };
    g.sdvig = sdvig; g.dlina_polnaya = sutki;
    if sdvig > 0 && rng.dolya() < 0.5 { g.prostoj_min = rng.do_n(sdvig as usize + 1) as u32; }
    if sdvig > 0 && rng.dolya() < 0.5 { g.balans = n.depozit * (0.8 + 0.24 * rng.dolya()); g.balans0 = g.balans; }
}

struct Itog { konec: bool, smert: bool, itog: f64, sdelok: u32 }

impl<'a> Sreda<'a> {
    /// Среда для учёбы: `n_igr` игр со случайных стартов.
    pub fn ucheba(monety: &'a [Moneta], okna: &'a [Okna], n: Nastrojki, nag: Nagrada, okno: Okno, n_igr: usize, zerno: u64) -> Self {
        let mut rng: Vec<Rng> = (0..n_igr).map(|k| Rng(zerno.wrapping_mul(1_000_003).wrapping_add(k as u64 * 7919 + 1))).collect();
        let dl = n.dlina_igry as usize;
        let igry = rng.iter_mut().map(|r| { let (m, i0) = okno.start(r, dl); Igra::novaya(m, i0, &n) }).collect();
        Self { monety, okna, sost: vec![Sostoyanie::default(); n_igr], n, nag, igry, rng, okno, avtosbros: true, schet: Schet::default(), sutki: 0, obr: vec![false; n_igr], obs_obr: Vec::new() }
    }

    /// v1б: игры учёбы = куски суточной игры длиной `sutki` минут.
    pub fn kuskami_sutok(mut self, sutki: u32) -> Self {
        self.sutki = sutki;
        self.obs_obr = vec![0.0; self.igry.len() * N_VSEGO];
        let n = self.n.clone();
        for (g, r) in self.igry.iter_mut().zip(self.rng.iter_mut()) { kusok_sutok(g, r, &n, sutki); }
        self
    }

    /// Среда для экзамена: по одной игре на монету с минуты `i0` (начало дня).
    pub fn ekzamen(monety: &'a [Moneta], okna: &'a [Okna], n: Nastrojki, nag: Nagrada, spisok: &[usize], i0: usize) -> Self {
        let igry: Vec<Igra> = spisok.iter().map(|&m| Igra::novaya(m, i0, &n)).collect();
        let k = igry.len();
        let okno = Okno { monety: spisok.to_vec(), dni: vec![(i0, i0 + 1, 1.0)], konec: i0 + n.dlina_igry as usize + 2 };
        Self { monety, okna, sost: vec![Sostoyanie::default(); k], n, nag, igry, rng: vec![Rng(1); k], okno, avtosbros: false, schet: Schet::default(), sutki: 0, obr: vec![false; k], obs_obr: Vec::new() }
    }

    /// Среда для экзамена одной партией: игры с произвольными (монета, минута старта). Все игры идут одновременно,
    /// видеокарта считает их одним пакетом. Результат каждой игры тот же, что при игре по отдельности.
    pub fn ekzamen_starty(monety: &'a [Moneta], okna: &'a [Okna], n: Nastrojki, nag: Nagrada, starty: &[(usize, usize)]) -> Self {
        let igry: Vec<Igra> = starty.iter().map(|&(m, i0)| Igra::novaya(m, i0, &n)).collect();
        let k = igry.len();
        let i_min = starty.iter().map(|s| s.1).min().unwrap_or(0);
        let i_max = starty.iter().map(|s| s.1).max().unwrap_or(0);
        let okno = Okno { monety: starty.iter().map(|s| s.0).collect(), dni: vec![(i_min, i_min + 1, 1.0)], konec: i_max + n.dlina_igry as usize + 2 };
        Self { monety, okna, sost: vec![Sostoyanie::default(); k], n, nag, igry, rng: vec![Rng(1); k], okno, avtosbros: false, schet: Schet::default(), sutki: 0, obr: vec![false; k], obs_obr: Vec::new() }
    }

    pub fn sbros_scheta(&mut self) { self.schet = Schet::default(); }

    pub fn konchena(&self, g: &Igra) -> bool { !g.zhiv || (g.i - g.i0) as u32 >= self.n.dlina_igry }

    /// Входы всех игр (N × N_VSEGO), маски действий (N × число действий), цели подсказок «ход за 15 мин» (размер и со знаком) и их наличие.
    pub fn nablyudeniya(&self, buf: &mut [f32], maska: &mut [bool], cel_hod: &mut [f32], cel_znak: &mut [f32], est_hod: &mut [bool]) {
        let na = self.n.n_dejstvij();
        let (monety, okna, n, konec, dl) = (self.monety, self.okna, &self.n, self.okno.konec, self.n.dlina_igry);
        buf.par_chunks_mut(N_VSEGO).zip(maska.par_chunks_mut(na)).zip(cel_hod.par_iter_mut().zip(cel_znak.par_iter_mut()).zip(est_hod.par_iter_mut()))
            .zip(self.igry.par_iter()).for_each(|(((o, m), ((ch, cz), eh)), g)| {
                let mon = &monety[g.moneta];
                let ok = &okna[g.moneta];
                if !g.zhiv || (g.i - g.i0) as u32 >= dl {
                    o.fill(0.0); m.fill(false); m[0] = true; *ch = 0.0; *cz = 0.0; *eh = false;
                    return;
                }
                priznaki::rynok(mon, ok, g.i, &mut o[..N_RYNOK]);
                priznaki::sostoyanie(g, &mon.rynok, n, &mut o[N_RYNOK..]);
                g.maska(n, m);
                // цель подсказки берётся из будущего только внутри окна учёбы и только как ответ, не как вход
                if g.i + 15 < konec && g.i + 15 < ok.ln_c.len() {
                    let hod = ((ok.ln_c[g.i + 15] - ok.ln_c[g.i]) as f64) / (ok.sigma(g.i) * 15f64.sqrt());
                    *ch = hod.abs().min(10.0) as f32; *cz = hod.clamp(-10.0, 10.0) as f32; *eh = true;
                } else { *ch = 0.0; *cz = 0.0; *eh = false; }
            });
    }

    /// Шаг всех игр. Законченная игра при `avtosbros` сразу заменяется новой со случайного старта.
    pub fn shag(&mut self, dejstviya: &[i64], nagrady: &mut [f32], koncy: &mut [bool]) {
        let (monety, n, nag, okno, avto, dl, sutki) = (self.monety, &self.n, &self.nag, &self.okno, self.avtosbros, self.n.dlina_igry, self.sutki);
        let okna = self.okna;
        if self.obs_obr.is_empty() { self.obs_obr = vec![0.0; if sutki > 0 { self.igry.len() * N_VSEGO } else { self.igry.len() }]; }
        let shir = if sutki > 0 { N_VSEGO } else { 1 };
        let itogi: Vec<Itog> = self.igry.par_iter_mut().zip(self.sost.par_iter_mut()).zip(self.rng.par_iter_mut())
            .zip(dejstviya.par_iter().zip(nagrady.par_iter_mut().zip(koncy.par_iter_mut())))
            .zip(self.obr.par_iter_mut().zip(self.obs_obr.par_chunks_mut(shir)))
            .map(|((((g, s), rng), (&a, (r, k))), (ob, oo))| {
                *ob = false;
                if !g.zhiv || (g.i - g.i0) as u32 >= dl {
                    *r = 0.0; *k = true;
                    return Itog { konec: false, smert: false, itog: 0.0, sdelok: 0 };
                }
                let ryn = &monety[g.moneta].rynok;
                let kap0 = g.kapital(ryn);
                let sh = g.shag(a as usize, ryn, n);
                *r = nag.schitat(&sh, kap0, n, s);
                *k = sh.konec;
                let it = Itog { konec: sh.konec, smert: sh.smert, itog: g.kapital(ryn) - g.balans0, sdelok: g.n_sdelok };
                if sh.obryv && sutki > 0 {
                    // вход положения в момент обрыва: по нему учёба оценит будущее вместо «конца игры»
                    *ob = true;
                    priznaki::rynok(&monety[g.moneta], &okna[g.moneta], g.i, &mut oo[..N_RYNOK]);
                    priznaki::sostoyanie(g, ryn, n, &mut oo[N_RYNOK..]);
                }
                if sh.konec && avto {
                    let (m, i0) = okno.start(rng, dl as usize);
                    *g = Igra::novaya(m, i0, n);
                    if sutki > 0 { kusok_sutok(g, rng, n, sutki); }
                    *s = Sostoyanie::default();
                }
                it
            }).collect();
        for it in itogi {
            if it.konec { self.schet.igr += 1; self.schet.summa_itog += it.itog; self.schet.sdelok += it.sdelok as u64; if it.smert { self.schet.smertej += 1; } }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn vchera_poluchaet_svoj_ves() {
        // 5 дней, игра = сутки, самый свежий день весит 3. Игры должны заканчиваться во «вчера» чаще всего и целиком лежать до konec.
        let a = MIN_I;
        let dni: Vec<(usize, usize)> = (0..5).map(|d| (a + d * 1440, a + (d + 1) * 1440)).collect();
        let okno = Okno { monety: vec![0], dni: Okno::vesa_svezhesti(&dni, 3.0), konec: a + 5 * 1440 };
        let mut rng = Rng(5);
        let mut konec_v_dne = [0usize; 5];
        for _ in 0..20000 {
            let (_, i0) = okno.start(&mut rng, 1440);
            assert!(i0 >= a && i0 + 1440 + 1 < okno.konec);
            konec_v_dne[(i0 + 1440 - a) / 1440] += 1;
        }
        assert_eq!(konec_v_dne[0], 0); // в первом дне игра закончиться не может: ей негде начаться
        assert!(konec_v_dne[4] as f64 > konec_v_dne[1] as f64 * 1.7, "{konec_v_dne:?}"); // вчера (вес 3) против второго дня (вес 1,5)
    }
}
