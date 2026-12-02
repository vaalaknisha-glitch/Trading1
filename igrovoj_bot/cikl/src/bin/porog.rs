//! П14: экзамен готовых мозгов проката с порогом уверенности на вход.
//! Запуск: porog <настройки проката .toml> <первый день> <пороги через запятую>
//! Берёт mozg_<день>.ot из папки проката, играет каждый день с каждым порогом (вход только если вероятность «не ждать»
//! не ниже порога, тогда самая вероятная кнопка входа; в сделке бот действует как обычно, по вероятности).
//! Пишет vyhod\<nazvanie>_porog\dni.csv и sdelki.csv в формате проката (режим = p<порог>), их переигрывает pereigrovka.py.
use cikl::vremya::{den, minuta, sekundy};
use cikl::{zagruzka, Prokat};
use dannye::okna::Okna;
use kontrol::{nichego, plan_iz_igry, po_planu, sluchajnyj_plan};
use nagrada::Nagrada;
use std::fs;
use std::io::Write;
use std::path::PathBuf;
use ucheba::sreda::{Rng, Sreda};
use ucheba::Uchenik;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let tekst = fs::read_to_string(&a[1]).expect("файл настроек");
    let p: Prokat = toml::from_str(&tekst).expect("разбор настроек");
    let porogi: Vec<f64> = a[3].split(',').map(|x| x.parse().expect("порог")).collect();
    let otkuda = PathBuf::from(&p.vyhod).join(&p.nazvanie);
    let vyhod = PathBuf::from(&p.vyhod).join(format!("{}_porog", p.nazvanie));
    fs::create_dir_all(&vyhod).unwrap();
    let dev = mozg::podgotovit_cuda();
    let (monety, t0) = zagruzka::vse(&p).expect("загрузка данных");
    let okna: Vec<Okna> = monety.iter().map(|m| Okna::novye(&m.rynok.open, &m.rynok.high, &m.rynok.low, &m.rynok.close, &m.q, &m.tbq, &m.liq_long, &m.liq_short)).collect();
    let idx = |d: &str| ((sekundy(d) - t0) / 60) as usize;
    let (i_s, i_po) = (idx(&a[2]), idx(&p.ekzamen_po));
    let nag = Nagrada { versiya: p.nagrada, masshtab: p.masshtab, ..Nagrada::v1() };
    let n = p.igra.clone();
    let mut uch = Uchenik::novyj(dev, p.mozg.clone(), p.ucheba.clone(), p.zerno as i64);
    let mut f_dni = fs::File::create(vyhod.join("dni.csv")).unwrap();
    writeln!(f_dni, "den,rezhim,moneta,itog,smert,sdelok,minut_v_sdelke,valovoj,komissiya,funding,shtraf_sdelki,longov,nichego,sluch_sr,sluch_smertej,likvidacij,prosadka_usd").unwrap();
    let mut f_sd = fs::File::create(vyhod.join("sdelki.csv")).unwrap();
    writeln!(f_sd, "den,rezhim,moneta,storona,t_vhod,t_vyhod,cena_vhod,cena_vyhod,vhod_limit,poziciya,valovoj,komissiya,funding,shtraf,chistyj,mfe,mae,prichina").unwrap();
    let spisok: Vec<usize> = (0..monety.len()).collect();
    let mut rng = Rng(p.zerno + 777);
    let mut i_den = i_s;
    while i_den <= i_po {
        let d_str = den(t0 + i_den as i64 * 60);
        let f = otkuda.join(format!("mozg_{d_str}.ot"));
        if !f.exists() { println!("{d_str}: нет мозга, пропуск"); i_den += 1440; continue; }
        uch.vs.load(&f).expect("мозг");
        let mut stroka = String::new();
        for &por in &porogi {
            uch.porog_vhoda = Some(por);
            tch::manual_seed((p.zerno * 100_000 + i_den as u64) as i64);
            let mut ex = Sreda::ekzamen(&monety, &okna, n.clone(), nag, &spisok, i_den);
            let igry = uch.ekzamen(&mut ex, false);
            let rezhim = format!("p{por:.2}");
            let (mut s_it, mut s_sd, mut s_sl) = (0.0, 0u32, 0.0);
            for g in &igry {
                let r = &monety[g.moneta].rynok;
                let itog = g.kapital(r) - n.depozit;
                let plan = plan_iz_igry(g);
                let (mut sl, mut sl_sm) = (0.0, 0u32);
                for _ in 0..p.sluchajnyh { let it = po_planu(r, &n, i_den, &sluchajnyj_plan(&plan, i_den, n.dlina_igry as usize, &mut rng)); sl += it.itog; if it.smert { sl_sm += 1; } }
                let k = p.sluchajnyh.max(1) as f64;
                let sum = |f: &dyn Fn(&igra::Sdelka) -> f64| g.sdelki.iter().map(|s| f(s)).sum::<f64>();
                writeln!(f_dni, "{d_str},{rezhim},{},{:.4},{},{},{},{:.4},{:.4},{:.4},{:.4},{},{:.4},{:.4},{:.3},{},{:.4}", r.imya, itog, (!g.zhiv) as u8, g.n_sdelok,
                    g.sdelki.iter().map(|s| s.i_vyhod - s.i_vhod + 1).sum::<usize>(), sum(&|s| s.valovoj), sum(&|s| s.komissiya), sum(&|s| s.funding), sum(&|s| s.shtraf),
                    g.sdelki.iter().filter(|s| s.storona > 0).count(), nichego(r, &n, i_den).itog, sl / k, sl_sm as f64 / k, g.n_likv, g.prosadka).unwrap();
                for s in &g.sdelki {
                    writeln!(f_sd, "{d_str},{rezhim},{},{},{},{},{},{},{},{:.2},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:?}", r.imya, s.storona,
                        minuta(t0 + s.i_vhod as i64 * 60), minuta(t0 + s.i_vyhod as i64 * 60), s.cena_vhod, s.cena_vyhod, s.vhod_limit as u8, s.poziciya,
                        s.valovoj, s.komissiya, s.funding, s.shtraf, s.chistyj(), s.mfe, s.mae, s.prichina).unwrap();
                }
                s_it += itog; s_sd += g.n_sdelok; s_sl += sl / k;
            }
            let km = igry.len() as f64;
            stroka += &format!(" | {rezhim}: {:+.2} сл {:+.2} сд {:.1}", s_it / km, s_sl / km, s_sd as f64 / km);
        }
        println!("{d_str}{stroka}");
        f_dni.flush().unwrap(); f_sd.flush().unwrap();
        i_den += 1440;
    }
    println!("готово");
}
