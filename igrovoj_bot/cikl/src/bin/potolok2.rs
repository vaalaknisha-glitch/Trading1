//! П3б «потолок» с новыми входами: прямой ответ сети, 16 ответов, входы старые (1524) или старые + фон рынка.
//! Запуск: potolok2 <настройки .toml> <дни выбора с> <экзамен с> [эпох 3] [пакет 4096] [lr 3e-4] [проверка 0/1] [входы 0/1/2] [режим 0/1]
//!         potolok2 sintetika <сила> x [эпох] [пакет] [lr] [проверка] [входы] [режим] [монет 8] [дней учёбы 6]
//! Входы: 0 = старые 1524; 1 = старые + свечи BTC и ETH (второй «глаз», свои веса) + 27 чисел фона (cikl::fon); 2 = как 1, но без часа суток.
//! Режим 1 = только проверка новых входов на заглядывание в будущее по настоящим данным (20 минут × все монеты), без учёбы.
//! Ответы (чистый итог в % позиции после комиссий и фандинга, без штрафа времени), решение в минуте i:
//!   номер = горизонт × 4 + вид входа × 2 + сторона; горизонты 15 мин, 60 мин, 4 ч, 24 ч; вход по рынку или лимитом; лонг или шорт.
//!   По рынку: вход по открытию минуты i+1, выход по открытию через h минут. Ликвидация по пути (ход против ≥ порога) = −100 % маржи.
//!   Лимит: у своей стороны стакана, живёт 15 мин; исполнение СТРОГОЕ: цена прошла насквозь на тик + 0,02 %; не исполнился = 0.
//! Наборы: учёба с `ucheba_s` до дней выбора; дни выбора (эпоха); экзамен с <экзамен с> по `ekzamen_po`.
//! Эмбарго: ответ точки участвует в потерях и оценке, только если он целиком внутри своего набора (i + 16 + h < границы набора).
//! Пороги «топ 1 % и 0,1 %» скользящие: квантиль прогнозов всех монет за прошлые 24 ч, пересчёт раз в час (только прошлые минуты).
use cikl::fon::{self, Fon, N_DOP};
use cikl::vremya::{den, minuta, sekundy};
use cikl::{zagruzka, Prokat};
use dannye::okna::Okna;
use dannye::priznaki::{self, MIN_I, N_RYNOK, N_SVECHI, N_VSEGO};
use igra::{Nastrojki, Rynok};
use mozg::Mozg;
use rayon::prelude::*;
use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;
use tch::nn::{self, Module, OptimizerConfig};
use tch::{Device, Kind, Tensor};
use ucheba::sreda::Rng;

const NC: usize = 16;
const GOR: [usize; 4] = [15, 60, 240, 1440];
const GOR_IM: [&str; 4] = ["15м", "60м", "4ч", "24ч"];
const SREZ: [f32; 4] = [2.0, 4.0, 8.0, 15.0];
const ZAPAS: usize = 16; // вход не позже i + 15 (жизнь лимитки)

fn imya(c: usize) -> String { format!("{} {} {}", if c % 2 == 0 { "лонг" } else { "шорт" }, if c % 4 < 2 { "рынок" } else { "лимит" }, GOR_IM[c / 4]) }

/// Вход ответа: (минута входа, цена, комиссия входа, мейкер).
fn vhod(r: &Rynok, n: &Nastrojki, i: usize, st: i8, limit: bool) -> Option<(usize, f64, f64, bool)> {
    if !limit { return Some((i + 1, r.cena_rynka(r.open[i + 1], st, n.proskalzyvanie), n.taker, false)); }
    let cena = r.cena_limita(i, st, 0.0);
    let skvoz = r.tik + 0.0002 * cena; // строгое исполнение: цена прошла насквозь на тик + 0,02 %
    for j in i + 1..=i + n.limit_zhizn as usize {
        let o = r.open[j];
        if if st > 0 { cena > o } else { cena < o } { return Some((j, r.cena_rynka(o, st, n.proskalzyvanie), n.taker, false)); } // «за рынком» = как рыночный
        if if st > 0 { r.low[j] <= cena - skvoz } else { r.high[j] >= cena + skvoz } { return Some((j, cena, n.maker, true)); }
    }
    None
}

/// Исход сделки: (итог % позиции, минута выхода, цена выхода, MFE %, MAE %, ликвидация).
fn ishod(r: &Rynok, n: &Nastrojki, st: i8, jv: usize, e: f64, kom: f64, h: usize) -> (f64, usize, f64, f64, f64, bool) {
    let s = st as f64;
    let por = n.porog_likvidacii();
    let (mut mfe, mut mae, mut fund) = (0f64, 0f64, 0f64);
    for j in jv..jv + h {
        if j > jv && r.funding[j] != 0.0 { fund -= s * r.funding[j]; }
        let (a, b) = (s * (r.high[j] / e - 1.0), s * (r.low[j] / e - 1.0));
        let (lo, hi) = (a.min(b), a.max(b));
        if lo <= -por { return (-100.0 / n.plecho, j, e * (1.0 - s * por), mfe * 100.0, -por * 100.0, true); }
        mfe = mfe.max(hi); mae = mae.min(lo);
    }
    let x = r.cena_rynka(r.open[jv + h], -st, n.proskalzyvanie);
    (((s * (x / e - 1.0) - kom - n.taker + fund) * 100.0).max(-100.0 / n.plecho), jv + h, x, mfe * 100.0, mae * 100.0, false)
}

/// Ответы минуты i: (итог, исполнилась ли заявка, ответ целиком внутри набора с границей `gran`).
fn celi(r: &Rynok, n: &Nastrojki, i: usize, gran: usize) -> ([f32; NC], [bool; NC], [bool; NC]) {
    let (mut y, mut isp, mut est) = ([0f32; NC], [false; NC], [false; NC]);
    for tip in 0..2 {
        for (ks, &st) in [1i8, -1].iter().enumerate() {
            if i + ZAPAS >= gran { continue; }
            let v = vhod(r, n, i, st, tip == 1);
            for (kh, &h) in GOR.iter().enumerate() {
                if i + ZAPAS + h >= gran { continue; }
                let c = kh * 4 + tip * 2 + ks;
                est[c] = true;
                if let Some((jv, e, kom, _)) = v { y[c] = ishod(r, n, st, jv, e, kom, h).0 as f32; isp[c] = true; }
            }
        }
    }
    (y, isp, est)
}

struct FonSet { glaz: Mozg, lb: nn::Linear, le: nn::Linear, ld: nn::Linear }
struct Set { mozg: Mozg, fon: Option<FonSet>, g1: nn::Linear, g2: nn::Linear }
const SHIR_FON: i64 = 64;
const SHIR_DOP: i64 = 32;
impl Set {
    fn novaya(p: &nn::Path, mn: &mozg::MozgNastrojki, novye: bool) -> Self {
        let fon = if novye { Some(FonSet { glaz: Mozg::novyj(&(p / "fon"), mn.clone()), lb: nn::linear(p / "lb", mn.stvol, SHIR_FON, Default::default()),
            le: nn::linear(p / "le", mn.stvol, SHIR_FON, Default::default()), ld: nn::linear(p / "ld", N_DOP as i64, SHIR_DOP, Default::default()) }) } else { None };
        let shir = mn.stvol + if novye { 2 * SHIR_FON + SHIR_DOP } else { 0 };
        Set { mozg: Mozg::novyj(&(p / "mozg"), mn.clone()), fon, g1: nn::linear(p / "g1", shir, 128, Default::default()), g2: nn::linear(p / "g2", 128, NC as i64, Default::default()) }
    }
    fn pryamo(&self, x: &Tensor) -> Tensor {
        let b = x.size()[0];
        let (nv, ns) = (N_VSEGO as i64, N_SVECHI as i64);
        let z = self.mozg.glaza(&x.narrow(1, 0, nv));
        let z = match &self.fon {
            None => z,
            Some(f) => {
                // BTC и ETH одним пакетом через второй «глаз»: свечи + нули на месте остального
                let sv = Tensor::cat(&[x.narrow(1, nv, ns), x.narrow(1, nv + ns, ns)], 0);
                let sv = Tensor::cat(&[sv, Tensor::zeros([2 * b, nv - ns], (Kind::Float, x.device()))], 1);
                let zf = f.glaz.glaza(&sv);
                Tensor::cat(&[z, f.lb.forward(&zf.narrow(0, 0, b)).relu(), f.le.forward(&zf.narrow(0, b, b)).relu(), f.ld.forward(&x.narrow(1, nv + 2 * ns, N_DOP as i64)).relu()], 1)
            }
        };
        self.g2.forward(&self.g1.forward(&z).relu())
    }
}

struct Dan { monety: Vec<dannye::Moneta>, okna: Vec<Okna>, fon: Fon, n: Nastrojki, vh: usize, shir: usize, proverka: bool }

fn vhody(d: &Dan, tochki: &[(u32, u32)], buf: &mut Vec<f32>) {
    buf.resize(tochki.len() * d.shir, 0.0);
    buf.par_chunks_mut(d.shir).zip(tochki.par_iter()).for_each_init(|| vec![0f32; N_RYNOK], |tmp, (o, &(m, i))| {
        let (m, i) = (m as usize, i as usize);
        priznaki::rynok(&d.monety[m], &d.okna[m], i, &mut o[..N_RYNOK]);
        let s = &mut o[N_RYNOK..N_VSEGO];
        s.fill(0.0); s[0] = 1.0; s[11] = 0.5; // вне сделки, без ордера, середина суток
        if d.vh > 0 {
            Fon::svechi(&d.monety, &d.okna, d.fon.i_btc, i, tmp, &mut o[N_VSEGO..N_VSEGO + N_SVECHI]);
            Fon::svechi(&d.monety, &d.okna, d.fon.i_eth, i, tmp, &mut o[N_VSEGO + N_SVECHI..N_VSEGO + 2 * N_SVECHI]);
            d.fon.dop(&d.monety, &d.okna, m, i, d.vh == 1, &mut o[N_VSEGO + 2 * N_SVECHI..]);
        }
    });
}

fn otvety(d: &Dan, tochki: &[(u32, u32)], gran: usize, buf: &[f32]) -> (Vec<f32>, Vec<bool>, Vec<bool>) {
    let v: Vec<([f32; NC], [bool; NC], [bool; NC])> = tochki.par_iter().enumerate().map(|(k, &(m, i))| {
        if d.proverka {
            // подложенная функция входа: сеть обязана её найти; при новых входах функция зависит от фона, свечей BTC и ETH
            let x = &buf[k * d.shir..(k + 1) * d.shir];
            let mut y = [0f32; NC];
            for c in 0..NC {
                y[c] = if d.vh == 0 { 0.2 * x[3 + 6 * (c % 8)] - 0.1 * x[1] * x[2] - 0.25 } else {
                    let (bt, et, dp) = (&x[N_VSEGO..], &x[N_VSEGO + N_SVECHI..], &x[N_VSEGO + 2 * N_SVECHI..]);
                    0.3 * dp[c] + 0.5 * dp[18 + c % 3] + 0.15 * bt[3 + 6 * (c % 8)] + 0.15 * et[3 + 6 * ((c + 3) % 8)] - 0.25
                };
            }
            (y, [true; NC], [true; NC])
        } else { celi(&d.monety[m as usize].rynok, &d.n, i as usize, gran) }
    }).collect();
    (v.iter().flat_map(|a| a.0).collect(), v.iter().flat_map(|a| a.1).collect(), v.iter().flat_map(|a| a.2).collect())
}

/// Прогноз, факт, исполнение, «ответ внутри набора» по всем точкам.
fn prognoz(set: &Set, dev: Device, d: &Dan, tochki: &[(u32, u32)], gran: usize) -> (Vec<f32>, Vec<f32>, Vec<bool>, Vec<bool>) {
    let k = tochki.len() * NC;
    let (mut p, mut y, mut isp, mut est) = (Vec::with_capacity(k), Vec::with_capacity(k), Vec::with_capacity(k), Vec::with_capacity(k));
    let mut buf = Vec::new();
    for ch in tochki.chunks(4096) {
        vhody(d, ch, &mut buf);
        let (yy, ii, ee) = otvety(d, ch, gran, &buf);
        let out = tch::no_grad(|| set.pryamo(&Tensor::from_slice(&buf).view([ch.len() as i64, d.shir as i64]).to_device(dev)));
        p.extend(Vec::<f32>::try_from(out.flatten(0, -1).to_device(Device::Cpu)).expect("прогноз"));
        y.extend(yy); isp.extend(ii); est.extend(ee);
    }
    (p, y, isp, est)
}

fn korr(a: impl Iterator<Item = (f64, f64)> + Clone) -> f64 {
    let (mut n, mut sa, mut sb) = (0.0, 0.0, 0.0);
    for (x, y) in a.clone() { n += 1.0; sa += x; sb += y; }
    if n < 2.0 { return 0.0; }
    let (ma, mb) = (sa / n, sb / n);
    let (mut c, mut va, mut vb) = (0.0, 0.0, 0.0);
    for (x, y) in a { c += (x - ma) * (y - mb); va += (x - ma) * (x - ma); vb += (y - mb) * (y - mb); }
    c / (va * vb).sqrt().max(1e-12)
}

/// Скользящий порог: для каждого часа экзамена квантили `q` значений всех монет за прошлые 24 ч (минуты [начало часа − 1440, начало часа)).
fn skolz(znach: &(dyn Fn(usize, usize) -> f32 + Sync), n_mon: usize, i_ekz: usize, konec: usize, q: &[f64]) -> Vec<Vec<f32>> {
    let chasov = (konec - i_ekz + 59) / 60;
    (0..chasov).into_par_iter().map(|j| {
        let tb = i_ekz + j * 60;
        let mut v: Vec<f32> = Vec::with_capacity(n_mon * 1440);
        for m in 0..n_mon { for i in tb - 1440..tb { v.push(znach(m, i)); } }
        q.iter().map(|&qq| { let k = ((v.len() - 1) as f64 * qq) as usize; *v.select_nth_unstable_by(k, |a, b| a.partial_cmp(b).unwrap()).1 }).collect()
    }).collect()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let arg = |k: usize, d: f64| a.get(k).map(|x| x.parse().expect("число")).unwrap_or(d);
    let (epoh, paket, lr, proverka, vh, rezhim) = (arg(4, 3.0) as usize, arg(5, 4096.0) as usize, arg(6, 3e-4), arg(7, 0.0) > 0.5, arg(8, 1.0) as usize, arg(9, 0.0) as usize);
    let dev = mozg::podgotovit_cuda();
    let t_nach = Instant::now();
    let sint = a[1] == "sintetika";
    let (monety, t0, n, mozg_n, zerno, i_uch, i_otl, i_ekz, i_po, vyhod, opis): (Vec<dannye::Moneta>, i64, Nastrojki, mozg::MozgNastrojki, u64, usize, usize, usize, usize, PathBuf, String) = if sint {
        let (sila, n_mon, dnej) = (arg(2, 0.5), arg(10, 8.0) as usize, arg(11, 6.0) as usize);
        let t = MIN_I + (dnej + 4) * 1440 + 20;
        let monety: Vec<_> = (0..n_mon).into_par_iter().map(|k| ucheba::sintetika::rynok(t, 100 + k as u64, sila, 10)).collect();
        (monety, 0, Nastrojki::v1(10.0), mozg::MozgNastrojki::default(), 0, MIN_I, MIN_I + (dnej - 2) * 1440, MIN_I + dnej * 1440, MIN_I + (dnej + 4) * 1440,
            PathBuf::from(format!("vyhod_potolok2_sintetika_{sila}_v{vh}")), format!("синтетика, сила {sila}"))
    } else {
        let tekst = fs::read_to_string(&a[1]).expect("файл настроек");
        let p: Prokat = toml::from_str(&tekst).expect("разбор настроек");
        let (monety, t0) = zagruzka::vse(&p).expect("загрузка данных");
        let idx = |d: &str| ((sekundy(d) - t0) / 60) as usize;
        let v = PathBuf::from(&p.vyhod).join(format!("potolok2_v{vh}{}", if proverka { "_proverka" } else { "" }));
        (monety, t0, p.igra.clone(), p.mozg.clone(), p.zerno, idx(&p.ucheba_s), idx(&a[2]), idx(&a[3]), idx(&p.ekzamen_po) + 1440, v, format!("{}..{}, выбор {}..{}", p.ucheba_s, a[2], a[2], a[3]))
    };
    fs::create_dir_all(&vyhod).unwrap();
    let okna = fon::okna_vseh(&monety);
    let najti = |im: &str, zapas: usize| monety.iter().position(|m| m.rynok.imya == im).unwrap_or_else(|| { assert!(sint, "нет монеты {im}"); zapas });
    let fon_r = Fon::novyj(&monety, &okna, t0, najti("BTCUSDT", 0), najti("ETHUSDT", 1));
    let dlina = monety[0].rynok.len();
    let konec = i_po.min(dlina - 2); // последняя минута с прогнозом (не включая)
    assert!(i_uch >= MIN_I && i_otl >= i_uch + 1440 && i_ekz >= i_otl + 1440 && konec > i_ekz);
    // сверка меток минут: у всех монет минута i = t0 + 60·i
    for m in &monety { assert_eq!(m.rynok.len(), dlina); assert!(sint || m.rynok.t.iter().enumerate().all(|(i, &t)| t == t0 + 60 * i as i64), "{}: метки минут не на общей сетке", m.rynok.imya); }
    let ne: Vec<u16> = fon_r.n_est[i_uch..konec].to_vec();
    println!("потолок2: устройство {dev:?}, монет {}, входы {vh}, загрузка {:.0} с. Метки минут всех монет на одной сетке. Монет с минутой: в среднем {:.2}, минимум {} (минут, где есть не все: {} из {})",
        monety.len(), t_nach.elapsed().as_secs_f64(), ne.iter().map(|&x| x as f64).sum::<f64>() / ne.len() as f64, ne.iter().min().unwrap(), ne.iter().filter(|&&x| (x as usize) < monety.len()).count(), ne.len());
    let shir = if vh > 0 { N_VSEGO + 2 * N_SVECHI + N_DOP } else { N_VSEGO };
    let d = Dan { monety, okna, fon: fon_r, n, vh, shir, proverka };
    if rezhim == 1 {
        // заглядывание: новые входы по полным данным и по данным, обрезанным на минуте решения
        let k = 20;
        let mut vsego = 0;
        for j in 0..k {
            let i = i_uch + (konec - 1 - i_uch) * j / (k - 1) - if j % 2 == 1 { 0 } else { j * 7 % 480 }.min((konec - 1 - i_uch) * j / (k - 1));
            let r = fon::razlichij_pri_obrezke(&d.monety, &d.okna, &d.fon, i);
            println!("минута {} ({}): различий {r} из {}", i, minuta(t0 + i as i64 * 60), d.monety.len() * N_DOP + 2 * N_SVECHI);
            vsego += r;
        }
        println!("ЗАГЛЯДЫВАНИЕ: всего различий {vsego} (должно быть 0), {:.0} с", t_nach.elapsed().as_secs_f64());
        std::process::exit(if vsego == 0 { 0 } else { 1 });
    }
    let n_mon = d.monety.len();
    let nabor = |s: usize, po: usize| -> Vec<(u32, u32)> { (0..n_mon as u32).flat_map(|m| (s..po).map(move |i| (m, i as u32))).collect() };
    let mut uch = nabor(i_uch, i_otl - ZAPAS - GOR[0]); // точки, у которых хотя бы один ответ целиком в учёбе
    let otl = nabor(i_otl, i_ekz);                     // все минуты дней выбора (прогноз нужен и там, где ответа нет: скользящий порог)
    let ekz = nabor(i_ekz, konec);
    println!("учёба {} точек ({opis}), дни выбора {} точек, экзамен {} точек ({}..), проверка {proverka}", uch.len(), otl.len(), ekz.len(), den(t0 + i_ekz as i64 * 60));
    tch::manual_seed(zerno as i64);
    let vs = nn::VarStore::new(dev);
    let set = Set::novaya(&vs.root(), &mozg_n, vh > 0);
    let mut opt = nn::Adam { wd: 1e-5, ..Default::default() }.build(&vs, lr).expect("оптимизатор");
    let srez: Vec<f32> = (0..NC).map(|c| SREZ[c / 4]).collect();
    let srez_t = Tensor::from_slice(&srez).to_device(dev);
    let mut rng = Rng(zerno + 4242);
    let mut buf = Vec::new();
    let (mut luchshaya, mut luchshaya_ep) = (f64::INFINITY, String::new());
    let f_mozg = vyhod.join("potolok2.ot");
    let mut f_ep = fs::File::create(vyhod.join("epohi.csv")).unwrap();
    writeln!(f_ep, "epoha,poterya_ucheba,poterya_vybor,poterya_konstanty,{}", (0..NC).map(|c| format!("svyaz_{}", imya(c).replace(' ', "_"))).collect::<Vec<_>>().join(",")).unwrap();
    let chastej = 4; // оценка на днях выбора 4 раза за эпоху
    for ep in 1..=epoh {
        for k in (1..uch.len()).rev() { uch.swap(k, rng.do_n(k + 1)); }
        let pakety: Vec<&[(u32, u32)]> = uch.chunks(paket).collect();
        let (mut s_p, mut k_p) = (0.0, 0);
        for (kp, ch) in pakety.iter().enumerate() {
            vhody(&d, ch, &mut buf);
            let (yy, _, ee) = otvety(&d, ch, i_otl, &buf);
            let x = Tensor::from_slice(&buf).view([ch.len() as i64, shir as i64]).to_device(dev);
            let y = Tensor::from_slice(&yy).view([ch.len() as i64, NC as i64]).to_device(dev);
            let ves = Tensor::from_slice(&ee.iter().map(|&e| e as u8 as f32).collect::<Vec<f32>>()).view([ch.len() as i64, NC as i64]).to_device(dev);
            let y = y.minimum(&srez_t).maximum(&(-&srez_t));
            let poterya = (((set.pryamo(&x) - y) / &srez_t).square() * &ves).sum(Kind::Float) / ves.sum(Kind::Float).clamp_min(1.0);
            opt.zero_grad(); poterya.backward(); opt.clip_grad_norm(1.0); opt.step();
            s_p += poterya.double_value(&[]); k_p += 1;
            let chast = (kp + 1) * chastej / pakety.len();
            if chast > kp * chastej / pakety.len() {
                // дни выбора: потеря сети против потери константы (среднее ответа), только ответы целиком внутри дней выбора
                let (pr, y, _, est) = prognoz(&set, dev, &d, &otl, i_ekz);
                let (mut l, mut l0, mut kc) = (0.0, 0.0, 0);
                let mut sv = Vec::new();
                for c in 0..NC {
                    let sz = srez[c] as f64;
                    let ks: Vec<usize> = (0..otl.len()).filter(|&k| est[k * NC + c]).collect();
                    if ks.is_empty() { sv.push(0.0); continue; }
                    let yc: Vec<f64> = ks.iter().map(|&k| (y[k * NC + c] as f64).clamp(-sz, sz)).collect();
                    let m = yc.iter().sum::<f64>() / yc.len() as f64;
                    l += ks.iter().zip(&yc).map(|(&k, v)| ((pr[k * NC + c] as f64 - v) / sz).powi(2)).sum::<f64>() / yc.len() as f64;
                    l0 += yc.iter().map(|v| ((m - v) / sz).powi(2)).sum::<f64>() / yc.len() as f64;
                    kc += 1;
                    sv.push(korr(ks.iter().map(|&k| (pr[k * NC + c] as f64, y[k * NC + c] as f64))));
                }
                let (l, l0) = (l / kc as f64, l0 / kc as f64);
                let metka = format!("{}.{}", ep - 1 + chast / chastej, chast % chastej * 100 / chastej);
                println!("эпоха {metka}: потеря учёбы {:.5}, дни выбора {:.5} (константа {:.5}), связь прогноза с фактом: {} | {:.0} с", s_p / k_p as f64, l, l0,
                    sv.iter().map(|x| format!("{x:+.3}")).collect::<Vec<_>>().join(" "), t_nach.elapsed().as_secs_f64());
                writeln!(f_ep, "{metka},{:.6},{:.6},{:.6},{}", s_p / k_p as f64, l, l0, sv.iter().map(|x| format!("{x:.4}")).collect::<Vec<_>>().join(",")).unwrap();
                if l < luchshaya { luchshaya = l; luchshaya_ep = metka; vs.save(&f_mozg).expect("запись мозга"); }
                s_p = 0.0; k_p = 0;
            }
        }
    }
    let mut vs = vs;
    vs.load(&f_mozg).expect("лучший мозг");
    println!("лучшая точка по дням выбора: эпоха {luchshaya_ep}");
    // поле прогнозов: дни выбора + экзамен, k = монета × L + (минута − i_otl)
    let dl = konec - i_otl;
    let (pr_o, y_o, isp_o, est_o) = prognoz(&set, dev, &d, &otl, i_ekz);
    let (pr_e, y_e, isp_e, est_e) = prognoz(&set, dev, &d, &ekz, dlina - 1);
    let (lo, le) = (i_ekz - i_otl, konec - i_ekz);
    let pole = |m: usize, i: usize, c: usize| -> f32 { if i < i_ekz { pr_o[(m * lo + i - i_otl) * NC + c] } else { pr_e[(m * le + i - i_ekz) * NC + c] } };
    let _ = dl;
    let hod = |m: usize, i: usize, k: usize| -> f32 { (d.okna[m].ln_c[i] - d.okna[m].ln_c[i - k]) * 100.0 };
    // скользящие пороги (раз в час, по прошлым 24 ч): прогноз сети топ 1 % и 0,1 %; ход за 60 и 15 минут, хвосты 1 %
    let por_seti: Vec<Vec<Vec<f32>>> = (0..NC).map(|c| skolz(&|m, i| pole(m, i, c), n_mon, i_ekz, konec, &[0.99, 0.999])).collect();
    let por60 = skolz(&|m, i| hod(m, i, 60), n_mon, i_ekz, konec, &[0.01, 0.99]);
    let por15 = skolz(&|m, i| hod(m, i, 15), n_mon, i_ekz, konec, &[0.01, 0.99]);
    let n_dnej = (le + 1439) / 1440;
    // «случайный вход в те же минуты»: средний факт всех монет в этой минуте по каждому ответу
    let mut fakt_min = vec![f32::NAN; le * NC];
    fakt_min.par_chunks_mut(NC).enumerate().for_each(|(j, o)| {
        for c in 0..NC {
            let (mut s, mut k) = (0f64, 0usize);
            for m in 0..n_mon { let q = (m * le + j) * NC + c; if est_e[q] && isp_e[q] { s += y_e[q] as f64; k += 1; } }
            if k > 0 { o[c] = (s / k as f64) as f32; }
        }
    });
    let mut f_dv = fs::File::create(vyhod.join("dni_vse.csv")).unwrap();
    writeln!(f_dv, "otvet,den,minut,ispolneno,fakt_na_sdelku").unwrap();
    let mut f_t = fs::File::create(vyhod.join("uverennye.csv")).unwrap();
    writeln!(f_t, "istochnik,otvet,moneta,minuta,den,prognoz,fakt,ispolnen,hod15_pct,hod60_pct,samye_01,t_vhod,t_vyhod,cena_vhod,cena_vyhod,mejker,mfe,mae,likv,fakt_rynok_minuta,beta,btc_hod_pct").unwrap();
    let mut f = fs::File::create(vyhod.join("potolok.csv")).unwrap();
    writeln!(f, "nabor,otvet,otbor,minut,dolya_minut,ispolneno_dolya,fakt_na_minutu,fakt_na_sdelku,shtraf_vremeni,fakt_na_sdelku_so_shtrafom,dolya_plusovyh_sdelok,dnej_v_pluse,dnej,sdelok_na_monetu_v_den,svyaz").unwrap();
    for (nab, tochki, i_s, pr, y, isp, est) in [("дни выбора", &otl, i_otl, &pr_o, &y_o, &isp_o, &est_o), ("экзамен", &ekz, i_ekz, &pr_e, &y_e, &isp_e, &est_e)] {
        let ekzamen = nab == "экзамен";
        let nd = if ekzamen { n_dnej } else { (lo + 1439) / 1440 };
        println!("\n=== {nab}: {} точек, дней {nd} ({}..) ===", tochki.len(), den(t0 + i_s as i64 * 60));
        for c in 0..NC {
            let shtraf = GOR[c / 4] as f64 * d.n.shtraf_sdelka_dolya * 100.0;
            let sv = korr((0..tochki.len()).filter(|&k| est[k * NC + c]).map(|k| (pr[k * NC + c] as f64, y[k * NC + c] as f64)));
            let long = c % 2 == 0;
            let im = imya(c);
            // отборы: 0 все минуты, 1 прогноз > 0, 2 топ 1 %, 3 топ 0,1 %, 4 правило против хода 60 мин, 5 правило по ходу 60 мин, 6 против хода 15 мин
            let beru = |k: usize, vid: usize| -> bool {
                let (m, i) = (tochki[k].0 as usize, tochki[k].1 as usize);
                let j = (i - i_s) / 60;
                match vid {
                    0 => true,
                    1 => pr[k * NC + c] > 0.0,
                    2 => pr[k * NC + c] > por_seti[c][j][0],
                    3 => pr[k * NC + c] > por_seti[c][j][1],
                    4 => { let h = hod(m, i, 60); if long { h < por60[j][0] } else { h > por60[j][1] } }
                    5 => { let h = hod(m, i, 60); if long { h > por60[j][1] } else { h < por60[j][0] } }
                    _ => { let h = hod(m, i, 15); if long { h < por15[j][0] } else { h > por15[j][1] } }
                }
            };
            if ekzamen && !proverka {
                let mut dv = vec![(0usize, 0usize, 0f64); nd];
                for k in 0..tochki.len() {
                    if !est[k * NC + c] { continue; }
                    let (m, i) = (tochki[k].0 as usize, tochki[k].1 as usize);
                    let dn = (i - i_s) / 1440;
                    dv[dn].0 += 1; if isp[k * NC + c] { dv[dn].1 += 1; dv[dn].2 += y[k * NC + c] as f64; }
                    for (ist, vid) in [("set", 2), ("hod60", 4), ("hod60po", 5), ("hod15", 6)] {
                        if !beru(k, vid) { continue; }
                        let r = &d.monety[m].rynok;
                        let st: i8 = if long { 1 } else { -1 };
                        let sd = vhod(r, &d.n, i, st, c % 4 >= 2).map(|(jv, e, kom, mk)| { let v = ishod(r, &d.n, st, jv, e, kom, GOR[c / 4]); (jv, v.1, e, v.2, mk, v.3, v.4, v.5) });
                        let (tv, tx, e, x, mk, mfe, mae, lik, bh) = match sd {
                            Some(v) => { let rb = &d.monety[d.fon.i_btc].rynok;
                                (minuta(t0 + v.0 as i64 * 60), minuta(t0 + v.1 as i64 * 60), v.2, v.3, v.4 as u8, v.5, v.6, v.7 as u8, (rb.open[v.1] / rb.open[v.0] - 1.0) * 100.0) }
                            None => (String::new(), String::new(), 0.0, 0.0, 0, 0.0, 0.0, 0, 0.0) };
                        writeln!(f_t, "{ist},{im},{},{i},{dn},{:.5},{:.5},{},{:.4},{:.4},{},{tv},{tx},{e},{x},{mk},{:.4},{:.4},{lik},{:.5},{:.4},{:.4}", r.imya, pr[k * NC + c], y[k * NC + c], isp[k * NC + c] as u8,
                            hod(m, i, 15), hod(m, i, 60), beru(k, 3) as u8, mfe, mae, fakt_min[(i - i_s) * NC + c], d.fon.beta(&d.okna, m, i), bh).unwrap();
                    }
                }
                for (dn, v) in dv.iter().enumerate() { writeln!(f_dv, "{im},{dn},{},{},{:.5}", v.0, v.1, v.2 / v.1.max(1) as f64).unwrap(); }
            }
            let otbory: Vec<(&str, usize)> = if ekzamen { vec![("все минуты (всегда в эту сторону)", 0), ("прогноз больше 0", 1), ("топ 1 % (скользящий порог)", 2), ("топ 0,1 % (скользящий порог)", 3),
                ("правило: против хода 60 мин, 1 %", 4), ("правило: по ходу 60 мин, 1 %", 5)] } else { vec![("все минуты (всегда в эту сторону)", 0), ("прогноз больше 0", 1)] };
            for (ot, vid) in otbory {
                let (mut k_vse, mut k_min, mut k_sd, mut s, mut pl) = (0usize, 0usize, 0usize, 0.0, 0usize);
                let mut po_dnyam = vec![(0.0f64, 0usize); nd];
                for k in 0..tochki.len() {
                    if !est[k * NC + c] { continue; }
                    k_vse += 1;
                    if beru(k, vid) {
                        k_min += 1;
                        if isp[k * NC + c] {
                            let v = y[k * NC + c] as f64;
                            k_sd += 1; s += v; if v > 0.0 { pl += 1; }
                            let dn = (tochki[k].1 as usize - i_s) / 1440; po_dnyam[dn].0 += v; po_dnyam[dn].1 += 1;
                        }
                    }
                }
                let sd = k_sd.max(1) as f64;
                let (dn_pl, dn) = (po_dnyam.iter().filter(|x| x.1 > 0 && x.0 > 0.0).count(), po_dnyam.iter().filter(|x| x.1 > 0).count());
                println!("{:<16} {:<34} минут {:>8} ({:>7.3} %), исполнено {:>5.1} %, на сделку {:+.4} % позиции (штраф времени {:.2}, с ним {:+.4}), плюсовых {:>4.1} %, дней в плюсе {dn_pl} из {dn}, сделок на монету в день {:.2}, связь {sv:+.3}",
                    im, ot, k_min, 100.0 * k_min as f64 / k_vse.max(1) as f64, 100.0 * k_sd as f64 / k_min.max(1) as f64, s / sd, shtraf, s / sd - shtraf, 100.0 * pl as f64 / sd,
                    k_sd as f64 / n_mon as f64 / dn.max(1) as f64);
                writeln!(f, "{nab},{im},{ot},{k_min},{:.6},{:.4},{:.5},{:.5},{:.3},{:.5},{:.4},{dn_pl},{dn},{:.3},{sv:.4}", k_min as f64 / k_vse.max(1) as f64, k_sd as f64 / k_min.max(1) as f64,
                    s / k_min.max(1) as f64, s / sd, shtraf, s / sd - shtraf, pl as f64 / sd, k_sd as f64 / n_mon as f64 / dn.max(1) as f64).unwrap();
            }
        }
    }
    println!("готово, {:.0} с", t_nach.elapsed().as_secs_f64());
}
