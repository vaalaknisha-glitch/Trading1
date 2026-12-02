//! П3 «потолок»: сколько вообще можно вытащить из тех же 1524 входов, если учить сеть не игрой, а прямым ответом.
//! Запуск: potolok <настройки проката .toml> <отложенный день> [эпох 8] [пакет 4096] [lr 3e-4] [проверка 0/1]
//! Сеть = те же «глаза» мозга бота (свечи 6 таймфреймов, стакан, ликвидации, сутки) + голова на 8 ответов. Памяти GRU нет.
//! Ответы (чистый итог в % позиции после комиссии, без штрафа времени), решение в минуте i, как в игре:
//!   0 лонг по рынку, выход по рынку через 15 мин    1 шорт по рынку, 15 мин
//!   2 лонг лимитом (отступ 0, живёт 15 мин), выход по рынку через 15 мин после исполнения; не исполнился = 0    3 шорт лимитом, 15 мин
//!   4–7 то же с выходом через 60 мин.
//! Учёба: минуты с `ucheba_s` до отложенного дня (без последних минут, чьи ответы заглядывают в отложенный день).
//! Отложенный день: выбор эпохи и порогов «самые уверенные 1 % и 0,1 %». Экзамен: со следующего дня по `ekzamen_po`, без доучивания.
//! Проверка = 1: ответы подменяются простой функцией входа (сеть обязана её найти, иначе в цепочке ошибка).
use cikl::vremya::{den, minuta, sekundy};
use cikl::{zagruzka, Prokat};
use dannye::okna::Okna;
use dannye::priznaki::{self, MIN_I, N_RYNOK, N_VSEGO};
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

const NC: usize = 8;
const IMENA: [&str; NC] = ["лонг рынок 15м", "шорт рынок 15м", "лонг лимит 15м", "шорт лимит 15м", "лонг рынок 60м", "шорт рынок 60м", "лонг лимит 60м", "шорт лимит 60м"];
const VPERED: usize = 15 + 60 + 2; // сколько минут будущего нужно ответам

/// Ответы минуты i: (итог в % позиции, исполнилась ли заявка).
fn celi(r: &Rynok, n: &Nastrojki, i: usize) -> ([f32; NC], [bool; NC]) {
    let mut y = [0f32; NC];
    let mut isp = [false; NC];
    let lik = -(n.porog_likvidacii() * 100.0);
    for (kh, &h) in [15usize, 60].iter().enumerate() {
        for (ks, &st) in [1i8, -1].iter().enumerate() {
            let s = st as f64;
            // по рынку: вход по открытию следующей минуты, выход по открытию через h минут
            let j = i + 1;
            let e = r.cena_rynka(r.open[j], st, n.proskalzyvanie);
            let x = r.cena_rynka(r.open[j + h], -st, n.proskalzyvanie);
            y[kh * 4 + ks] = (((s * (x / e - 1.0) - 2.0 * n.taker) * 100.0).max(lik)) as f32;
            isp[kh * 4 + ks] = true;
            // лимитом у своей стороны стакана, живёт limit_zhizn минут (правила игры: «за рынком» = как рыночный)
            let cena = r.cena_limita(i, st, 0.0);
            for j in i + 1..=i + n.limit_zhizn as usize {
                let o = r.open[j];
                let za = if st > 0 { cena > o } else { cena < o };
                let proshla = if st > 0 { r.low[j] < cena } else { r.high[j] > cena };
                if za || proshla {
                    let (e, kom) = if za { (r.cena_rynka(o, st, n.proskalzyvanie), n.taker) } else { (cena, n.maker) };
                    let x = r.cena_rynka(r.open[j + h], -st, n.proskalzyvanie);
                    y[kh * 4 + 2 + ks] = (((s * (x / e - 1.0) - kom - n.taker) * 100.0).max(lik)) as f32;
                    isp[kh * 4 + 2 + ks] = true;
                    break;
                }
            }
        }
    }
    (y, isp)
}

/// Подробности сделки ответа `c` из минуты i: (минута входа, минута выхода, цена входа, цена выхода, вход лимитом как мейкер, MFE %, MAE %).
fn sdelka(r: &Rynok, n: &Nastrojki, i: usize, c: usize) -> Option<(usize, usize, f64, f64, bool, f64, f64)> {
    let h = if c < 4 { 15 } else { 60 };
    let st: i8 = if c % 2 == 0 { 1 } else { -1 };
    let s = st as f64;
    let (jv, e, mk) = if c % 4 < 2 { (i + 1, r.cena_rynka(r.open[i + 1], st, n.proskalzyvanie), false) } else {
        let cena = r.cena_limita(i, st, 0.0);
        let mut nashel = None;
        for j in i + 1..=i + n.limit_zhizn as usize {
            let o = r.open[j];
            let za = if st > 0 { cena > o } else { cena < o };
            let proshla = if st > 0 { r.low[j] < cena } else { r.high[j] > cena };
            if za { nashel = Some((j, r.cena_rynka(o, st, n.proskalzyvanie), false)); break; }
            if proshla { nashel = Some((j, cena, true)); break; }
        }
        nashel?
    };
    let x = r.cena_rynka(r.open[jv + h], -st, n.proskalzyvanie);
    let (mut mfe, mut mae) = (0f64, 0f64);
    for j in jv..jv + h { let (a, b) = (s * (r.high[j] / e - 1.0) * 100.0, s * (r.low[j] / e - 1.0) * 100.0); mfe = mfe.max(a.max(b)); mae = mae.min(a.min(b)); }
    Some((jv, jv + h, e, x, mk, mfe, mae))
}

struct Set { mozg: Mozg, g1: nn::Linear, g2: nn::Linear }
impl Set {
    fn pryamo(&self, x: &Tensor) -> Tensor { self.g2.forward(&self.g1.forward(&self.mozg.glaza(x)).relu()) }
}

fn vhody(monety: &[dannye::Moneta], okna: &[Okna], tochki: &[(u32, u32)], buf: &mut Vec<f32>) {
    buf.resize(tochki.len() * N_VSEGO, 0.0);
    buf.par_chunks_mut(N_VSEGO).zip(tochki.par_iter()).for_each(|(o, &(m, i))| {
        priznaki::rynok(&monety[m as usize], &okna[m as usize], i as usize, &mut o[..N_RYNOK]);
        let s = &mut o[N_RYNOK..];
        s.fill(0.0); s[0] = 1.0; s[11] = 0.5; // вне сделки, без ордера, середина суток
    });
}

fn otvety(monety: &[dannye::Moneta], n: &Nastrojki, tochki: &[(u32, u32)], proverka: bool, buf: &[f32]) -> (Vec<f32>, Vec<bool>) {
    let v: Vec<([f32; NC], [bool; NC])> = tochki.par_iter().enumerate().map(|(k, &(m, i))| {
        if proverka {
            let x = &buf[k * N_VSEGO..];
            let mut y = [0f32; NC];
            for c in 0..NC { y[c] = 0.2 * x[3 + 6 * c] - 0.1 * x[1] * x[2] - 0.25; } // закрытия прошлых минут и произведение двух входов
            (y, [true; NC])
        } else { celi(&monety[m as usize].rynok, n, i as usize) }
    }).collect();
    (v.iter().flat_map(|a| a.0).collect(), v.iter().flat_map(|a| a.1).collect())
}

/// Прогноз и факт по всем точкам набора.
fn prognoz(set: &Set, dev: Device, monety: &[dannye::Moneta], okna: &[Okna], n: &Nastrojki, tochki: &[(u32, u32)], proverka: bool) -> (Vec<f32>, Vec<f32>, Vec<bool>) {
    let (mut p, mut y, mut isp) = (Vec::with_capacity(tochki.len() * NC), Vec::with_capacity(tochki.len() * NC), Vec::with_capacity(tochki.len() * NC));
    let mut buf = Vec::new();
    for ch in tochki.chunks(8192) {
        vhody(monety, okna, ch, &mut buf);
        let (yy, ii) = otvety(monety, n, ch, proverka, &buf);
        let out = tch::no_grad(|| set.pryamo(&Tensor::from_slice(&buf).view([ch.len() as i64, N_VSEGO as i64]).to_device(dev)));
        p.extend(Vec::<f32>::try_from(out.flatten(0, -1).to_device(Device::Cpu)).expect("прогноз"));
        y.extend(yy); isp.extend(ii);
    }
    (p, y, isp)
}

fn korr(a: impl Iterator<Item = (f64, f64)> + Clone) -> f64 {
    let (mut n, mut sa, mut sb) = (0.0, 0.0, 0.0);
    for (x, y) in a.clone() { n += 1.0; sa += x; sb += y; }
    let (ma, mb) = (sa / n, sb / n);
    let (mut c, mut va, mut vb) = (0.0, 0.0, 0.0);
    for (x, y) in a { c += (x - ma) * (y - mb); va += (x - ma) * (x - ma); vb += (y - mb) * (y - mb); }
    c / (va * vb).sqrt().max(1e-12)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let arg = |k: usize, d: f64| a.get(k).map(|x| x.parse().expect("число")).unwrap_or(d);
    let (epoh, paket, lr, proverka) = (arg(3, 8.0) as usize, arg(4, 4096.0) as usize, arg(5, 3e-4), arg(6, 0.0) > 0.5);
    let dev = mozg::podgotovit_cuda();
    let t_nach = Instant::now();
    // П15: «sintetika» вместо файла настроек = синтетический рынок подсадки (после всплеска объёма цена 10 минут идёт в его сторону):
    // potolok sintetika <сила, сигм в минуту> [эпох] [пакет] [lr] [0] [монет 53] [дней учёбы 20]; последний день учёбы = отложенный, экзамен 8 суток
    let sint = a[1] == "sintetika";
    let (monety, t0, n, mozg_n, zerno, i_uch, i_otl, i_po, vyhod, opis): (Vec<dannye::Moneta>, i64, Nastrojki, mozg::MozgNastrojki, u64, usize, usize, usize, PathBuf, String) = if sint {
        let (sila, n_mon, dnej) = (arg(2, 0.5), arg(7, 53.0) as usize, arg(8, 20.0) as usize);
        let t = MIN_I + (dnej + 8) * 1440 + 20;
        let monety: Vec<_> = (0..n_mon).into_par_iter().map(|k| ucheba::sintetika::rynok(t, 100 + k as u64, sila, 10)).collect();
        (monety, 0, Nastrojki::v1(10.0), mozg::MozgNastrojki::default(), 0, MIN_I, MIN_I + (dnej - 1) * 1440, MIN_I + (dnej + 7) * 1440,
            PathBuf::from(format!("vyhod_potolok_sintetika_{sila}")), format!("синтетика, сила {sila} сигм в минуту, учёба {} суток", dnej - 1))
    } else {
        let tekst = fs::read_to_string(&a[1]).expect("файл настроек");
        let p: Prokat = toml::from_str(&tekst).expect("разбор настроек");
        let (monety, t0) = zagruzka::vse(&p).expect("загрузка данных");
        let idx = |d: &str| ((sekundy(d) - t0) / 60) as usize;
        let v = PathBuf::from(&p.vyhod).join(if proverka { "potolok_proverka" } else { "potolok" });
        (monety, t0, p.igra.clone(), p.mozg.clone(), p.zerno, idx(&p.ucheba_s), idx(&a[2]), idx(&p.ekzamen_po), v, format!("{}..{}", p.ucheba_s, a[2]))
    };
    fs::create_dir_all(&vyhod).unwrap();
    let okna: Vec<Okna> = monety.iter().map(|m| Okna::novye(&m.rynok.open, &m.rynok.high, &m.rynok.low, &m.rynok.close, &m.q, &m.tbq, &m.liq_long, &m.liq_short)).collect();
    let i_ekz = i_otl + 1440;
    assert!(i_uch >= MIN_I);
    let dlina = monety[0].rynok.len();
    let nabor = |s: usize, po: usize| -> Vec<(u32, u32)> { (0..monety.len() as u32).flat_map(|m| (s..po.min(dlina - VPERED - 1)).map(move |i| (m, i as u32))).collect() };
    let mut uch = nabor(i_uch, i_otl - VPERED); // ответы учёбы не заглядывают в отложенный день
    let otl = nabor(i_otl, i_ekz - VPERED);     // ответы отложенного дня не заглядывают в экзамен
    let ekz = nabor(i_ekz, i_po + 1440);
    println!("потолок: устройство {dev:?}, монет {}, учёба {} точек ({}), отложенный день {} точек, экзамен {} точек, загрузка {:.0} с, проверка {proverka}",
        monety.len(), uch.len(), opis, otl.len(), ekz.len(), t_nach.elapsed().as_secs_f64());
    tch::manual_seed(zerno as i64);
    let vs = nn::VarStore::new(dev);
    let set = Set { mozg: Mozg::novyj(&(vs.root() / "mozg"), mozg_n.clone()), g1: nn::linear(vs.root() / "g1", mozg_n.stvol, 128, Default::default()),
        g2: nn::linear(vs.root() / "g2", 128, NC as i64, Default::default()) };
    let mut opt = nn::Adam { wd: 1e-5, ..Default::default() }.build(&vs, lr).expect("оптимизатор");
    // срез ответов для потерь: ±2 % на 15 мин, ±4 % на 60 мин (редкие выбросы не должны править учёбой); оценка идёт по несрезанным
    let srez: Vec<f32> = (0..NC).map(|c| if c < 4 { 2.0 } else { 4.0 }).collect();
    let srez_t = Tensor::from_slice(&srez).to_device(dev);
    let mut rng = Rng(zerno + 4242);
    let mut buf = Vec::new();
    let (mut luchshaya, mut luchshaya_ep) = (f64::INFINITY, 0usize);
    let f_mozg = vyhod.join("potolok.ot");
    let mut f_ep = fs::File::create(vyhod.join("epohi.csv")).unwrap();
    writeln!(f_ep, "epoha,poterya_ucheba,poterya_otlozhennyj,poterya_konstanty,{}", IMENA.iter().map(|x| format!("svyaz_{}", x.replace(' ', "_"))).collect::<Vec<_>>().join(",")).unwrap();
    for ep in 1..=epoh {
        for k in (1..uch.len()).rev() { uch.swap(k, rng.do_n(k + 1)); }
        let (mut s_p, mut k_p) = (0.0, 0);
        for ch in uch.chunks(paket) {
            vhody(&monety, &okna, ch, &mut buf);
            let (yy, _) = otvety(&monety, &n, ch, proverka, &buf);
            let x = Tensor::from_slice(&buf).view([ch.len() as i64, N_VSEGO as i64]).to_device(dev);
            let y = Tensor::from_slice(&yy).view([ch.len() as i64, NC as i64]).to_device(dev);
            let y = y.minimum(&srez_t).maximum(&(-&srez_t));
            let poterya = ((set.pryamo(&x) - y) / &srez_t).square().mean(Kind::Float);
            opt.zero_grad(); poterya.backward(); opt.clip_grad_norm(1.0); opt.step();
            s_p += poterya.double_value(&[]); k_p += 1;
        }
        // отложенный день: потеря сети против потери константы (среднее ответа)
        let (pr, y, _) = prognoz(&set, dev, &monety, &okna, &n, &otl, proverka);
        let (mut l, mut l0) = (0.0, 0.0);
        let mut sv = Vec::new();
        for c in 0..NC {
            let sz = srez[c] as f64;
            let yc: Vec<f64> = (0..otl.len()).map(|k| (y[k * NC + c] as f64).clamp(-sz, sz)).collect();
            let m = yc.iter().sum::<f64>() / yc.len() as f64;
            l += yc.iter().enumerate().map(|(k, v)| ((pr[k * NC + c] as f64 - v) / sz).powi(2)).sum::<f64>() / yc.len() as f64 / NC as f64;
            l0 += yc.iter().map(|v| ((m - v) / sz).powi(2)).sum::<f64>() / yc.len() as f64 / NC as f64;
            sv.push(korr((0..otl.len()).map(|k| (pr[k * NC + c] as f64, y[k * NC + c] as f64))));
        }
        println!("эпоха {ep}: потеря учёбы {:.5}, отложенный день {:.5} (константа {:.5}), связь прогноза с фактом: {} | {:.0} с", s_p / k_p as f64, l, l0,
            sv.iter().map(|x| format!("{x:+.3}")).collect::<Vec<_>>().join(" "), t_nach.elapsed().as_secs_f64());
        writeln!(f_ep, "{ep},{:.6},{:.6},{:.6},{}", s_p / k_p as f64, l, l0, sv.iter().map(|x| format!("{x:.4}")).collect::<Vec<_>>().join(",")).unwrap();
        if l < luchshaya { luchshaya = l; luchshaya_ep = ep; vs.save(&f_mozg).expect("запись мозга"); }
    }
    let mut vs = vs;
    vs.load(&f_mozg).expect("лучший мозг");
    println!("лучшая эпоха по отложенному дню: {luchshaya_ep}");
    // пороги «самые уверенные 1 % и 0,1 %» с отложенного дня
    let (pr_o, _, _) = prognoz(&set, dev, &monety, &okna, &n, &otl, proverka);
    let kvantil = |c: usize, q: f64| -> f32 { let mut v: Vec<f32> = (0..otl.len()).map(|k| pr_o[k * NC + c]).collect(); v.sort_by(|a, b| a.partial_cmp(b).unwrap()); v[((v.len() - 1) as f64 * q) as usize] };
    // простое правило для сравнения: лонг после самого сильного падения за 60 минут, шорт после самого сильного роста (пороги тоже с отложенного дня)
    let hod60 = |m: u32, i: u32| -> f32 { let ok = &okna[m as usize]; (ok.ln_c[i as usize] - ok.ln_c[i as usize - 60]) * 100.0 };
    let hod15 = |m: u32, i: u32| -> f32 { let ok = &okna[m as usize]; (ok.ln_c[i as usize] - ok.ln_c[i as usize - 15]) * 100.0 };
    let kv15 = |q: f64| -> f32 { let mut v: Vec<f32> = otl.iter().map(|&(m, i)| hod15(m, i)).collect(); v.sort_by(|a, b| a.partial_cmp(b).unwrap()); v[((v.len() - 1) as f64 * q) as usize] };
    let (pad15, rost15) = (kv15(0.01), kv15(0.99));
    let mut f_dv = fs::File::create(vyhod.join("dni_vse.csv")).unwrap();
    writeln!(f_dv, "otvet,den,minut,ispolneno,fakt_na_sdelku").unwrap();
    let kv_hod = |q: f64| -> f32 { let mut v: Vec<f32> = otl.iter().map(|&(m, i)| hod60(m, i)).collect(); v.sort_by(|a, b| a.partial_cmp(b).unwrap()); v[((v.len() - 1) as f64 * q) as usize] };
    let (pad1, pad01, rost1, rost01) = (kv_hod(0.01), kv_hod(0.001), kv_hod(0.99), kv_hod(0.999));
    let mut f_t = fs::File::create(vyhod.join("uverennye.csv")).unwrap();
    writeln!(f_t, "istochnik,otvet,moneta,minuta,den,prognoz,fakt,ispolnen,hod15_pct,hod60_pct,samye_01,t_vhod,t_vyhod,cena_vhod,cena_vyhod,mejker,mfe,mae").unwrap();
    let mut f = fs::File::create(vyhod.join("potolok.csv")).unwrap();
    writeln!(f, "nabor,otvet,otbor,minut,dolya_minut,ispolneno_dolya,fakt_na_minutu,fakt_na_sdelku,fakt_na_sdelku_so_shtrafom,dolya_plusovyh_sdelok,dnej_v_pluse,dnej,sdelok_na_monetu_v_den,svyaz").unwrap();
    for (imya, tochki, i_s) in [("отложенный день", &otl, i_otl), ("экзамен", &ekz, i_ekz)] {
        let (pr, y, isp) = prognoz(&set, dev, &monety, &okna, &n, tochki, proverka);
        let n_dnej = (tochki.iter().map(|t| t.1 as usize).max().unwrap() - i_s) / 1440 + 1;
        println!("\n=== {imya}: {} точек, дней {n_dnej} ({}..) ===", tochki.len(), den(t0 + i_s as i64 * 60));
        for c in 0..NC {
            let shtraf = if c < 4 { 15.0 } else { 60.0 } * n.shtraf_sdelka_dolya * 100.0;
            let sv = korr((0..tochki.len()).map(|k| (pr[k * NC + c] as f64, y[k * NC + c] as f64)));
            let (k1, k01) = (kvantil(c, 0.99), kvantil(c, 0.999));
            let long = c % 2 == 0;
            if imya == "экзамен" {
                let mut dv = vec![(0usize, 0usize, 0f64); n_dnej];
                for k in 0..tochki.len() {
                    let (m, i) = tochki[k];
                    let d = (i as usize - i_s) / 1440;
                    dv[d].0 += 1; if isp[k * NC + c] { dv[d].1 += 1; dv[d].2 += y[k * NC + c] as f64; }
                    let (h15, h60) = (hod15(m, i), hod60(m, i));
                    let ist = [("set", pr[k * NC + c] > k1), ("hod60", if long { h60 < pad1 } else { h60 > rost1 }), ("hod15", if long { h15 < pad15 } else { h15 > rost15 })];
                    for (im, da) in ist { if da {
                        let r = &monety[m as usize].rynok;
                        let sd = if proverka { None } else { sdelka(r, &n, i as usize, c) };
                        let (tv, tx, e, x, mk, mfe, mae) = match sd { Some(v) => (minuta(t0 + v.0 as i64 * 60), minuta(t0 + v.1 as i64 * 60), v.2, v.3, v.4 as u8, v.5, v.6), None => (String::new(), String::new(), 0.0, 0.0, 0, 0.0, 0.0) };
                        writeln!(f_t, "{im},{},{},{},{d},{:.5},{:.5},{},{:.4},{:.4},{},{tv},{tx},{e},{x},{mk},{:.4},{:.4}", IMENA[c], r.imya, i, pr[k * NC + c], y[k * NC + c], isp[k * NC + c] as u8, h15, h60,
                            (pr[k * NC + c] > k01) as u8, mfe, mae).unwrap();
                    } }
                }
                for (d, v) in dv.iter().enumerate() { writeln!(f_dv, "{},{d},{},{},{:.5}", IMENA[c], v.0, v.1, v.2 / v.1.max(1) as f64).unwrap(); }
            }
            let otbory: [(&str, f32, u8); 6] = [("все минуты (случайный вход)", f32::NEG_INFINITY, 0), ("прогноз больше 0", 0.0, 0), ("самые уверенные 1 %", k1, 0), ("самые уверенные 0,1 %", k01, 0),
                (if long { "правило: падение 60 мин, 1 %" } else { "правило: рост 60 мин, 1 %" }, if long { pad1 } else { rost1 }, 1), (if long { "правило: падение 60 мин, 0,1 %" } else { "правило: рост 60 мин, 0,1 %" }, if long { pad01 } else { rost01 }, 1)];
            for (ot, por, vid) in otbory {
                let (mut k_min, mut k_sd, mut s, mut pl) = (0usize, 0usize, 0.0, 0usize);
                let mut po_dnyam = vec![(0.0f64, 0usize); n_dnej];
                for k in 0..tochki.len() {
                    let beru = if vid == 0 { pr[k * NC + c] > por } else { let h = hod60(tochki[k].0, tochki[k].1); if long { h < por } else { h > por } };
                    if beru {
                        k_min += 1;
                        if isp[k * NC + c] {
                            let v = y[k * NC + c] as f64;
                            k_sd += 1; s += v; if v > 0.0 { pl += 1; }
                            let d = (tochki[k].1 as usize - i_s) / 1440; po_dnyam[d].0 += v; po_dnyam[d].1 += 1;
                        }
                    }
                }
                let sd = k_sd.max(1) as f64;
                let (dn_pl, dn) = (po_dnyam.iter().filter(|x| x.1 > 0 && x.0 > 0.0).count(), po_dnyam.iter().filter(|x| x.1 > 0).count());
                println!("{:<16} {:<30} минут {:>8} ({:>7.3} %), исполнено {:>5.1} %, на сделку {:+.4} % позиции (со штрафом времени {:+.4}), плюсовых {:>4.1} %, дней в плюсе {dn_pl} из {dn}, сделок на монету в день {:.2}, связь {sv:+.3}",
                    IMENA[c], ot, k_min, 100.0 * k_min as f64 / tochki.len() as f64, 100.0 * k_sd as f64 / k_min.max(1) as f64, s / sd, s / sd - shtraf, 100.0 * pl as f64 / sd,
                    k_sd as f64 / monety.len() as f64 / n_dnej as f64);
                writeln!(f, "{imya},{},{ot},{k_min},{:.6},{:.4},{:.5},{:.5},{:.5},{:.4},{dn_pl},{dn},{:.3},{sv:.4}", IMENA[c], k_min as f64 / tochki.len() as f64, k_sd as f64 / k_min.max(1) as f64,
                    s / k_min.max(1) as f64, s / sd, s / sd - shtraf, pl as f64 / sd, k_sd as f64 / monety.len() as f64 / n_dnej as f64).unwrap();
            }
        }
        // лучший из 8 ответов в каждой минуте, если его прогноз больше 0
        let (mut k_sd, mut s, mut k_min) = (0usize, 0.0, 0usize);
        for k in 0..tochki.len() {
            let c = (0..NC).max_by(|&a, &b| pr[k * NC + a].partial_cmp(&pr[k * NC + b]).unwrap()).unwrap();
            if pr[k * NC + c] > 0.0 { k_min += 1; if isp[k * NC + c] { k_sd += 1; s += y[k * NC + c] as f64; } }
        }
        println!("лучший из 8 ответов с прогнозом больше 0: минут {k_min} ({:.3} %), сделок {k_sd}, на сделку {:+.4} % позиции", 100.0 * k_min as f64 / tochki.len() as f64, s / k_sd.max(1) as f64);
        writeln!(f, "{imya},лучший из 8,прогноз больше 0,{k_min},{:.6},{:.4},{:.5},{:.5},,,,,{:.3},", k_min as f64 / tochki.len() as f64, k_sd as f64 / k_min.max(1) as f64, s / k_min.max(1) as f64,
            s / k_sd.max(1) as f64, k_sd as f64 / monety.len() as f64 / n_dnej as f64).unwrap();
    }
    println!("готово, {:.0} с", t_nach.elapsed().as_secs_f64());
}
