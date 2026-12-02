//! П16 «секундный потолок»: сеть с прямым ответом на секундных данных (лента сделок, стакан, ликвидации, уровни числами).
//! Запуск: sekundy <настройки .toml> <данные с> <учёба с> <дни выбора с> <экзамен с> [монет 8] [тыс. точек за эпоху 2000] [эпох 3] [пакет 4096] [lr 3e-4] [проверка 0/1] [режим 0/1]
//!         sekundy sintetika x x x x [монет 3] [тыс. точек] [эпох] [пакет] [lr] [проверка] [режим]
//! Решение каждую секунду. Монеты: самые оборотные из списка игры. Входы: dannye::sek (1 488 чисел, только прошлое).
//! Ответы (16): лонг/шорт × рынок/строгий лимит × 30 с, 5 мин, 15 мин, 60 мин; чистый итог в % позиции после комиссий,
//! цены входа и выхода = записанные лучшие цены стакана (вход по рынку по встречной цене в следующей секунде).
//! Эмбарго: ответ участвует, только если целиком внутри своего набора. Порог «топ 1 % и 0,1 %» скользящий: прогнозы всех монет
//! за прошлые 24 ч, пересчёт раз в час. Режим 1 = только проверка на заглядывание на настоящих данных (20 секунд × все монеты).
use cikl::vremya::{den, sekundy};
use cikl::Prokat;
use dannye::chtenie;
use dannye::sek::{self, Sek, Syr, GOR, KM, KS_, MIN_S, NC, NM, NP, NS, N_MIN, N_PCH, N_SEK, N_SK, N_VHOD, ZAPAS};
use igra::Nastrojki;
use rayon::prelude::*;
use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;
use tch::nn::{self, Module, OptimizerConfig};
use tch::{Device, Kind, Tensor};
use ucheba::sreda::Rng;

const GOR_IM: [&str; 4] = ["30с", "5м", "15м", "60м"];
const SREZ: [f32; 4] = [0.5, 1.0, 2.0, 4.0];
const SUT: usize = 86400;

fn imya(c: usize) -> String { format!("{} {} {}", if c % 2 == 0 { "лонг" } else { "шорт" }, if c % 4 < 2 { "рынок" } else { "лимит" }, GOR_IM[c / 4]) }

struct Glaz { c1: nn::Conv1D, c2: nn::Conv1D, l: nn::Linear, dl: i64, kan: i64 }
impl Glaz {
    fn novyj(p: &nn::Path, dl: usize, kan: usize) -> Self {
        let cc = nn::ConvConfig { padding: 1, ..Default::default() };
        Glaz { c1: nn::conv1d(p / "c1", kan as i64, 32, 3, cc), c2: nn::conv1d(p / "c2", 32, 32, 3, cc), l: nn::linear(p / "l", 32 * dl as i64, 64, Default::default()), dl: dl as i64, kan: kan as i64 }
    }
    fn pryamo(&self, x: &Tensor) -> Tensor {
        let b = x.size()[0];
        let s = x.reshape([b, self.dl, self.kan]).transpose(1, 2).apply(&self.c1).relu().apply(&self.c2).relu().flatten(1, -1);
        self.l.forward(&s).relu()
    }
}
struct Set { gs: Glaz, gm: Glaz, gp: Glaz, lk: nn::Linear, g0: nn::Linear, g1: nn::Linear, g2: nn::Linear }
impl Set {
    fn novaya(p: &nn::Path) -> Self {
        Set { gs: Glaz::novyj(&(p / "sek"), NS, KS_), gm: Glaz::novyj(&(p / "min"), NM, KM), gp: Glaz::novyj(&(p / "pch"), NP, KM), lk: nn::linear(p / "lk", N_SK as i64, 32, Default::default()),
            g0: nn::linear(p / "g0", 64 * 3 + 32, 256, Default::default()), g1: nn::linear(p / "g1", 256, 128, Default::default()), g2: nn::linear(p / "g2", 128, NC as i64, Default::default()) }
    }
    fn pryamo(&self, x: &Tensor) -> Tensor {
        let (a, b, c) = (N_SEK as i64, N_MIN as i64, N_PCH as i64);
        let z = Tensor::cat(&[self.gs.pryamo(&x.narrow(1, 0, a)), self.gm.pryamo(&x.narrow(1, a, b)), self.gp.pryamo(&x.narrow(1, a + b, c)), self.lk.forward(&x.narrow(1, a + b + c, N_SK as i64)).relu()], 1);
        self.g2.forward(&self.g1.forward(&self.g0.forward(&z).relu()).relu())
    }
}

struct Dan { m: Vec<Sek>, n: Nastrojki, proverka: bool }

fn vhody(d: &Dan, tochki: &[(u32, u32)], buf: &mut Vec<f32>) {
    buf.resize(tochki.len() * N_VHOD, 0.0);
    buf.par_chunks_mut(N_VHOD).zip(tochki.par_iter()).for_each(|(o, &(m, s))| d.m[m as usize].vhod(s as usize, o));
}

fn otvety(d: &Dan, tochki: &[(u32, u32)], gran: usize, buf: &[f32]) -> (Vec<f32>, Vec<bool>, Vec<bool>) {
    let v: Vec<([f32; NC], [bool; NC], [bool; NC])> = tochki.par_iter().enumerate().map(|(k, &(m, s))| {
        if d.proverka {
            // подложенная функция от всех четырёх частей входа: сеть обязана её найти
            let x = &buf[k * N_VHOD..(k + 1) * N_VHOD];
            let mut y = [0f32; NC];
            for c in 0..NC { y[c] = 0.2 * x[KS_ * (c + 1)] + 0.3 * x[N_SEK + 3 + KM * (c % 8)] + 0.3 * x[N_SEK + N_MIN + 3 + KM * (c % 8)] + 0.3 * x[N_SEK + N_MIN + N_PCH + 9 + c % 6] - 0.25; }
            (y, [true; NC], [true; NC])
        } else { d.m[m as usize].celi(&d.n, s as usize, gran) }
    }).collect();
    (v.iter().flat_map(|a| a.0).collect(), v.iter().flat_map(|a| a.1).collect(), v.iter().flat_map(|a| a.2).collect())
}

fn prognoz(set: &Set, dev: Device, d: &Dan, tochki: &[(u32, u32)], gran: usize) -> (Vec<f32>, Vec<f32>, Vec<bool>, Vec<bool>) {
    let k = tochki.len() * NC;
    let (mut p, mut y, mut isp, mut est) = (Vec::with_capacity(k), Vec::with_capacity(k), Vec::with_capacity(k), Vec::with_capacity(k));
    let mut buf = Vec::new();
    for ch in tochki.chunks(8192) {
        vhody(d, ch, &mut buf);
        let (yy, ii, ee) = otvety(d, ch, gran, &buf);
        let out = tch::no_grad(|| set.pryamo(&Tensor::from_slice(&buf).view([ch.len() as i64, N_VHOD as i64]).to_device(dev)));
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

fn kvantil(v: &mut [f32], q: f64) -> f32 {
    if v.len() < 1000 { return f32::NAN; }
    let k = ((v.len() - 1) as f64 * q) as usize;
    *v.select_nth_unstable_by(k, |a, b| a.partial_cmp(b).unwrap()).1
}

/// Прогнозы и ответы одних суток: по монетам, по секундам; NaN = решения в этой секунде нет.
struct Sutki { pr: Vec<f32>, y: Vec<f32>, isp: Vec<bool>, est: Vec<bool>, hod: Vec<f32> }

fn sutki(set: &Set, dev: Device, d: &Dan, s0: usize, gran: usize) -> Sutki {
    let nm = d.m.len();
    let mut r = Sutki { pr: vec![f32::NAN; nm * SUT * NC], y: vec![0.0; nm * SUT * NC], isp: vec![false; nm * SUT * NC], est: vec![false; nm * SUT * NC], hod: vec![f32::NAN; nm * SUT] };
    let dl = d.m[0].len();
    let tochki: Vec<(u32, u32)> = (0..nm as u32).flat_map(|m| (s0..(s0 + SUT).min(dl)).map(move |s| (m, s as u32))).filter(|&(m, s)| d.m[m as usize].mozhno(s as usize)).collect();
    let (p, y, isp, est) = prognoz(set, dev, d, &tochki, gran);
    for (k, &(m, s)) in tochki.iter().enumerate() {
        let q = m as usize * SUT + s as usize - s0;
        r.pr[q * NC..(q + 1) * NC].copy_from_slice(&p[k * NC..(k + 1) * NC]);
        r.y[q * NC..(q + 1) * NC].copy_from_slice(&y[k * NC..(k + 1) * NC]);
        r.isp[q * NC..(q + 1) * NC].copy_from_slice(&isp[k * NC..(k + 1) * NC]);
        r.est[q * NC..(q + 1) * NC].copy_from_slice(&est[k * NC..(k + 1) * NC]);
        let lm = &d.m[m as usize].s.ln_mid;
        r.hod[q] = (lm[s as usize] - lm[s as usize - 60]) * 100.0;
    }
    r
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let arg = |k: usize, df: f64| a.get(k).map(|x| x.parse().expect("число")).unwrap_or(df);
    let (n_mon, tys, epoh, paket, lr, proverka, rezhim) = (arg(6, 8.0) as usize, arg(7, 2000.0) as usize, arg(8, 3.0) as usize, arg(9, 4096.0) as usize, arg(10, 3e-4), arg(11, 0.0) > 0.5, arg(12, 0.0) as usize);
    let dev = mozg::podgotovit_cuda();
    let t_nach = Instant::now();
    let sint = a[1] == "sintetika";
    let (monety, t0, n, zerno, i_uch, i_otl, i_ekz, vyhod): (Vec<Sek>, i64, Nastrojki, u64, usize, usize, usize, PathBuf) = if sint {
        let dl = MIN_S + 5 * SUT / 4 + 4000; // учёба 0,5 суток, выбор 0,25, экзамен 0,5
        let m: Vec<Sek> = (0..n_mon).into_par_iter().map(|k| { let mut s = sek::sintetika(dl, 40 + k as u64); s.imya = format!("SINT{k}"); Sek::novyj(s) }).collect();
        (m, 1_700_000_000, Nastrojki::v1(10.0), 0, MIN_S, MIN_S + SUT / 2, MIN_S + 3 * SUT / 4, PathBuf::from(format!("vyhod_sekundy_sintetika{}", if proverka { "_proverka" } else { "" })))
    } else {
        let tekst = fs::read_to_string(&a[1]).expect("файл настроек");
        let p: Prokat = toml::from_str(&tekst).expect("разбор настроек");
        let t0 = sekundy(&a[2]);
        let t1 = sekundy(&p.ekzamen_po) + 86400;
        let papka = PathBuf::from(&p.papka);
        let imena: Vec<String> = fs::read_to_string(&p.monety).expect("список монет").lines().map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect();
        // самые оборотные монеты по минуткам склейки с начала данных
        let mut oborot: Vec<(f64, String)> = imena.par_iter().map(|im| {
            let q = chtenie::minutki_sklejka(&PathBuf::from(&p.sklejka).join(format!("{im}.npz")), t0).map(|m| m.q.iter().sum::<f64>()).unwrap_or(0.0);
            (q, im.clone())
        }).collect();
        oborot.sort_by(|x, y| y.0.partial_cmp(&x.0).unwrap());
        let vybr: Vec<String> = oborot.iter().take(n_mon).map(|x| x.1.clone()).collect();
        println!("монеты (по обороту): {}", vybr.join(" "));
        let tiki: HashMap<String, f64> = p.tiki.as_ref().map(|f| fs::read_to_string(f).expect("тики").lines()
            .filter_map(|l| { let mut x = l.split(','); Some((x.next()?.trim().to_string(), x.next()?.trim().parse().ok()?)) }).collect()).unwrap_or_default();
        let mut liq: HashMap<String, Vec<(i64, f32, f32)>> = HashMap::new();
        let mut dd = t0;
        while dd < t1 { let f = papka.join("liquidations").join(format!("liquidations-{}.csv.gz", den(dd))); if f.exists() { sek::likvidacii_sek(&f, &mut liq).expect("ликвидации"); } dd += 86400; }
        let m: Vec<Sek> = vybr.par_iter().map(|im| Sek::novyj(Syr::zagruzit(&papka.join("book"), im, t0, t1, tiki.get(im).copied().unwrap_or(0.0), &|x| den(x), liq.get(im)).expect("запись стакана"))).collect();
        let idx = |x: &str| (sekundy(x) - t0) as usize;
        (m, t0, p.igra.clone(), p.zerno, idx(&a[3]).max(MIN_S), idx(&a[4]), idx(&a[5]), PathBuf::from(&p.vyhod).join(if proverka { "sekundy_proverka" } else { "sekundy" }))
    };
    fs::create_dir_all(&vyhod).unwrap();
    let dlina = monety[0].len();
    let nm = monety.len();
    for m in &monety {
        let e = m.s.est.iter().filter(|&&x| x).count();
        println!("{}: секунд с записью стакана {:.1} %, тик {}", m.s.imya, 100.0 * e as f64 / dlina as f64, m.s.tik);
    }
    println!("секунды: устройство {dev:?}, монет {nm}, секунд {dlina}, загрузка {:.0} с", t_nach.elapsed().as_secs_f64());
    let d = Dan { m: monety, n, proverka };
    if rezhim == 1 {
        let (mut vsego, k) = (0usize, 20);
        let (mut x1, mut x2) = (vec![0f32; N_VHOD], vec![0f32; N_VHOD]);
        for j in 0..k {
            let s = i_uch + (dlina - 2 - i_uch) / (k - 1) * j - if j > 0 { j * 37 % 3000 } else { 0 };
            let mut razl = 0;
            for m in &d.m { m.vhod(s, &mut x1); Sek::novyj(m.s.obrezat(s + 1)).vhod(s, &mut x2); razl += x1.iter().zip(&x2).filter(|(p, q)| p.to_bits() != q.to_bits()).count(); }
            println!("секунда {s} ({} + {} с): различий {razl} из {}", den(t0 + s as i64), (t0 + s as i64).rem_euclid(86400), nm * N_VHOD);
            vsego += razl;
        }
        println!("ЗАГЛЯДЫВАНИЕ: всего различий {vsego} (должно быть 0), {:.0} с", t_nach.elapsed().as_secs_f64());
        std::process::exit(if vsego == 0 { 0 } else { 1 });
    }
    assert!(i_otl > i_uch && i_ekz > i_otl && dlina > i_ekz);
    let mut rng = Rng(zerno + 777);
    let vybrat = |s: usize, po: usize, k: usize, rng: &mut Rng| -> Vec<(u32, u32)> {
        let mut v = Vec::with_capacity(k);
        let mut popytok = 0usize;
        while v.len() < k && popytok < k * 50 { popytok += 1; let (m, x) = (rng.do_n(nm), s + rng.do_n(po - s)); if d.m[m].mozhno(x) { v.push((m as u32, x as u32)); } }
        v
    };
    let otl = vybrat(i_otl, i_ekz - ZAPAS - GOR[0] - 4, if sint { 20_000 } else { 200_000 }, &mut rng);
    println!("учёба: {} тыс. случайных секунд за эпоху из {}..{}, дни выбора: {} случайных секунд, экзамен с {}: все секунды, проверка {proverka}", tys, den(t0 + i_uch as i64), den(t0 + i_otl as i64), otl.len(), den(t0 + i_ekz as i64));
    tch::manual_seed(zerno as i64);
    let vs = nn::VarStore::new(dev);
    let set = Set::novaya(&vs.root());
    let mut opt = nn::Adam { wd: 1e-5, ..Default::default() }.build(&vs, lr).expect("оптимизатор");
    let srez: Vec<f32> = (0..NC).map(|c| SREZ[c / 4]).collect();
    let srez_t = Tensor::from_slice(&srez).to_device(dev);
    let mut buf = Vec::new();
    let (mut luchshaya, mut luchshaya_ep) = (f64::INFINITY, String::new());
    let f_mozg = vyhod.join("sekundy.ot");
    let mut f_ep = fs::File::create(vyhod.join("epohi.csv")).unwrap();
    writeln!(f_ep, "epoha,poterya_ucheba,poterya_vybor,poterya_konstanty,{}", (0..NC).map(|c| format!("svyaz_{}", imya(c).replace(' ', "_"))).collect::<Vec<_>>().join(",")).unwrap();
    let chastej = 4;
    for ep in 1..=epoh {
        let uch = vybrat(i_uch, i_otl - ZAPAS - GOR[0] - 4, tys * 1000, &mut rng);
        let pakety: Vec<&[(u32, u32)]> = uch.chunks(paket).collect();
        let (mut s_p, mut k_p) = (0.0, 0);
        for (kp, ch) in pakety.iter().enumerate() {
            vhody(&d, ch, &mut buf);
            let (yy, _, ee) = otvety(&d, ch, i_otl, &buf);
            let x = Tensor::from_slice(&buf).view([ch.len() as i64, N_VHOD as i64]).to_device(dev);
            let y = Tensor::from_slice(&yy).view([ch.len() as i64, NC as i64]).to_device(dev);
            let ves = Tensor::from_slice(&ee.iter().map(|&e| e as u8 as f32).collect::<Vec<f32>>()).view([ch.len() as i64, NC as i64]).to_device(dev);
            let y = y.minimum(&srez_t).maximum(&(-&srez_t));
            let poterya = (((set.pryamo(&x) - y) / &srez_t).square() * &ves).sum(Kind::Float) / ves.sum(Kind::Float).clamp_min(1.0);
            opt.zero_grad(); poterya.backward(); opt.clip_grad_norm(1.0); opt.step();
            s_p += poterya.double_value(&[]); k_p += 1;
            let chast = (kp + 1) * chastej / pakety.len();
            if chast > kp * chastej / pakety.len() {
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
                let (l, l0) = (l / kc.max(1) as f64, l0 / kc.max(1) as f64);
                let metka = format!("{}.{:02}", ep - 1 + chast / chastej, chast % chastej * 100 / chastej);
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
    if proverka { println!("готово (проверка цепочки), {:.0} с", t_nach.elapsed().as_secs_f64()); return; }
    // ---- экзамен: сутки за сутками; порог из прогнозов прошлых 24 ч ----
    const OTB: [&str; 6] = ["все секунды (всегда в эту сторону)", "прогноз больше 0", "топ 1 % (скользящий порог)", "топ 0,1 % (скользящий порог)", "правило: против хода 60 с, 1 %", "правило: по ходу 60 с, 1 %"];
    let n_sut = (dlina - i_ekz + SUT - 1) / SUT;
    // сч[c][отбор] = (секунд с ответом, взято, сделок, сумма, плюсовых), по дням (сумма, сделок)
    let mut sch = vec![[(0usize, 0usize, 0usize, 0f64, 0usize); 6]; NC];
    let mut po_dnyam = vec![vec![(0f64, 0usize); n_sut]; NC * 6];
    let (mut sx, mut sy, mut sxx, mut syy, mut sxy, mut sn) = (vec![0f64; NC], vec![0f64; NC], vec![0f64; NC], vec![0f64; NC], vec![0f64; NC], vec![0f64; NC]);
    let mut f_dv = fs::File::create(vyhod.join("dni_vse.csv")).unwrap();
    writeln!(f_dv, "otvet,den,minut,ispolneno,fakt_na_sdelku").unwrap();
    let mut f_t = fs::File::create(vyhod.join("uverennye.csv")).unwrap();
    writeln!(f_t, "istochnik,otvet,moneta,sek,den,prognoz,fakt,ispolnen,hod60s_pct,samye_01,t_vhod,t_vyhod,cena_vhod,cena_vyhod,mejker,mfe,mae,fakt_rynok_sekunda").unwrap();
    let mut pred = sutki(&set, dev, &d, i_ekz - SUT, i_ekz); // последние сутки дней выбора: только прогнозы для первого порога
    for ds in 0..n_sut {
        let s0 = i_ekz + ds * SUT;
        let tek = sutki(&set, dev, &d, s0, dlina - 1);
        // пороги по часам: [час][ответ] = (топ 1 %, топ 0,1 %), ход 60 с: (нижний 1 %, верхний 1 %)
        let por: Vec<(Vec<(f32, f32)>, (f32, f32))> = (0..24).into_par_iter().map(|ch| {
            let tb = ch * 3600; // окно: прошлые сутки с секунды tb и текущие до tb
            let okno = |f: &dyn Fn(&Sutki, usize) -> f32| -> Vec<f32> {
                let mut v = Vec::with_capacity(nm * SUT / 2);
                for m in 0..nm { for s in tb..SUT { let x = f(&pred, m * SUT + s); if !x.is_nan() { v.push(x); } } for s in 0..tb { let x = f(&tek, m * SUT + s); if !x.is_nan() { v.push(x); } } }
                v
            };
            let seti: Vec<(f32, f32)> = (0..NC).map(|c| { let mut v = okno(&|z, q| z.pr[q * NC + c]); (kvantil(&mut v, 0.99), kvantil(&mut v, 0.999)) }).collect();
            let mut h = okno(&|z, q| z.hod[q]);
            (seti, (kvantil(&mut h, 0.01), kvantil(&mut h, 0.99)))
        }).collect();
        // средний факт всех монет в эту секунду («случайная монета в ту же секунду»)
        let mut fakt_sek = vec![f32::NAN; SUT * NC];
        fakt_sek.par_chunks_mut(NC).enumerate().for_each(|(s, o)| {
            for c in 0..NC { let (mut su, mut k) = (0f64, 0usize); for m in 0..nm { let q = (m * SUT + s) * NC + c; if tek.est[q] && tek.isp[q] { su += tek.y[q] as f64; k += 1; } } if k > 0 { o[c] = (su / k as f64) as f32; } }
        });
        let mut dv = vec![(0usize, 0usize, 0f64); NC];
        for m in 0..nm {
            let mon = &d.m[m];
            for s in 0..SUT {
                let q = m * SUT + s;
                if tek.pr[q * NC].is_nan() { continue; }
                let (ps, ph) = (&por[s / 3600].0, por[s / 3600].1);
                let hd = tek.hod[q];
                for c in 0..NC {
                    let k = q * NC + c;
                    if !tek.est[k] { continue; }
                    let (p, y, isp, long) = (tek.pr[k], tek.y[k] as f64, tek.isp[k], c % 2 == 0);
                    dv[c].0 += 1; if isp { dv[c].1 += 1; dv[c].2 += y; }
                    if isp { sx[c] += p as f64; sy[c] += y; sxx[c] += (p * p) as f64; syy[c] += y * y; sxy[c] += p as f64 * y; sn[c] += 1.0; }
                    let beru = [true, p > 0.0, p > ps[c].0, p > ps[c].1, if long { hd < ph.0 } else { hd > ph.1 }, if long { hd > ph.1 } else { hd < ph.0 }];
                    for (o, &b) in beru.iter().enumerate() {
                        sch[c][o].0 += 1;
                        if !b { continue; }
                        sch[c][o].1 += 1;
                        if isp { sch[c][o].2 += 1; sch[c][o].3 += y; if y > 0.0 { sch[c][o].4 += 1; } po_dnyam[c * 6 + o][ds].0 += y; po_dnyam[c * 6 + o][ds].1 += 1; }
                    }
                    // подробности: сеть топ 1 % по рыночным ответам; правила только для главной цели (5 мин, по рынку)
                    let glavnaya = c / 4 == 1 && c % 4 < 2;
                    for (ist, o) in [("set", 2usize), ("hod60", 4), ("hod60po", 5)] {
                        if !beru[o] || c % 4 >= 2 || (o != 2 && !glavnaya) { continue; }
                        let st: i8 = if long { 1 } else { -1 };
                        let ss = s0 + s;
                        let sd = mon.vhod_sdelki(&d.n, ss, st, false).and_then(|(jv, e, _, mk)| mon.vyhod_sdelki(st, jv, GOR[c / 4]).map(|(jx, x)| (jv, jx, e, x, mk)));
                        let (tv, tx, e, x, mk, mfe, mae) = match sd { Some((jv, jx, e, x, mk)) => { let (f1, f2) = mon.mfe_mae(st, jv, jx, e); (t0 + jv as i64, t0 + jx as i64, e, x, mk as u8, f1, f2) } None => (0, 0, 0.0, 0.0, 0, 0.0, 0.0) };
                        writeln!(f_t, "{ist},{},{},{ss},{ds},{:.5},{:.5},{},{:.4},{},{tv},{tx},{e},{x},{mk},{:.4},{:.4},{:.5}", imya(c), mon.s.imya, p, y, isp as u8, hd, (p > ps[c].1) as u8, mfe, mae, fakt_sek[s * NC + c]).unwrap();
                    }
                }
            }
        }
        for c in 0..NC { writeln!(f_dv, "{},{ds},{},{},{:.5}", imya(c), dv[c].0, dv[c].1, dv[c].2 / dv[c].1.max(1) as f64).unwrap(); }
        println!("экзамен: сутки {} ({}) готовы, {:.0} с", ds + 1, den(t0 + s0 as i64), t_nach.elapsed().as_secs_f64());
        pred = tek;
    }
    let mut f = fs::File::create(vyhod.join("potolok.csv")).unwrap();
    writeln!(f, "otvet,otbor,sekund,dolya_sekund,ispolneno_dolya,fakt_na_sdelku,shtraf_vremeni,fakt_na_sdelku_so_shtrafom,dolya_plusovyh_sdelok,dnej_v_pluse,dnej,sdelok_na_monetu_v_den,svyaz").unwrap();
    println!("\n=== экзамен {}..: все секунды, {nm} монет, суток {n_sut} ===", den(t0 + i_ekz as i64));
    for c in 0..NC {
        let shtraf = GOR[c / 4] as f64 / 60.0 * d.n.shtraf_sdelka_dolya * 100.0;
        let sv = { let nn_ = sn[c].max(1.0); let (ma, mb) = (sx[c] / nn_, sy[c] / nn_); (sxy[c] / nn_ - ma * mb) / ((sxx[c] / nn_ - ma * ma) * (syy[c] / nn_ - mb * mb)).sqrt().max(1e-12) };
        for o in 0..6 {
            let z = sch[c][o];
            let sd = z.2.max(1) as f64;
            let pd = &po_dnyam[c * 6 + o];
            let (dn_pl, dn) = (pd.iter().filter(|x| x.1 > 0 && x.0 > 0.0).count(), pd.iter().filter(|x| x.1 > 0).count());
            println!("{:<16} {:<34} секунд {:>9} ({:>7.3} %), исполнено {:>5.1} %, на сделку {:+.4} % позиции (штраф времени {:.3}, с ним {:+.4}), плюсовых {:>4.1} %, дней в плюсе {dn_pl} из {dn}, связь {sv:+.3}",
                imya(c), OTB[o], z.1, 100.0 * z.1 as f64 / z.0.max(1) as f64, 100.0 * z.2 as f64 / z.1.max(1) as f64, z.3 / sd, shtraf, z.3 / sd - shtraf, 100.0 * z.4 as f64 / sd);
            writeln!(f, "{},{},{},{:.6},{:.4},{:.5},{:.4},{:.5},{:.4},{dn_pl},{dn},{:.3},{sv:.4}", imya(c), OTB[o], z.1, z.1 as f64 / z.0.max(1) as f64, z.2 as f64 / z.1.max(1) as f64, z.3 / sd, shtraf, z.3 / sd - shtraf,
                z.4 as f64 / sd, z.2 as f64 / nm as f64 / dn.max(1) as f64).unwrap();
        }
    }
    println!("готово, {:.0} с", t_nach.elapsed().as_secs_f64());
}
