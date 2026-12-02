//! Прокат игрового бота день за днём: учёба на прошлых днях → заморозка → экзамен на следующем дне.
//! Запуск: prokat <настройки.toml>
//! Пишет в папку vyhod\<nazvanie>\: ucheba.csv (каждое обновление), dni.csv (каждая игра экзамена + контрольные боты),
//! sdelki.csv (каждая сделка экзамена), mozg_<день>.ot (мозг после учёбы перед этим днём), opisanie.txt (входы, настройки).
use cikl::vremya::{den, minuta, sekundy};
use cikl::{zagruzka, Prokat};
use dannye::okna::Okna;
use dannye::priznaki::MIN_I;
use kontrol::{nichego, plan_iz_igry, po_planu, sluchajnyj_plan, so_storonoj};
use nagrada::Nagrada;
use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;
use ucheba::sreda::{Okno, Rng, Sreda};
use ucheba::Uchenik;

fn main() {
    let put = std::env::args().nth(1).expect("укажите файл настроек .toml");
    let tekst = fs::read_to_string(&put).expect("файл настроек");
    let p: Prokat = toml::from_str(&tekst).expect("разбор настроек");
    let vyhod = PathBuf::from(&p.vyhod).join(&p.nazvanie);
    fs::create_dir_all(&vyhod).expect("папка результата");
    let dev = mozg::podgotovit_cuda();
    let t_nach = Instant::now();
    println!("прокат {}: устройство {dev:?}", p.nazvanie);
    let (monety, t0) = zagruzka::vse(&p).expect("загрузка данных");
    let okna: Vec<Okna> = monety.iter().map(|m| Okna::novye(&m.rynok.open, &m.rynok.high, &m.rynok.low, &m.rynok.close, &m.q, &m.tbq, &m.liq_long, &m.liq_short)).collect();
    let idx = |d: &str| ((sekundy(d) - t0) / 60) as usize;
    let (i_uch, i_ekz, i_po) = (idx(&p.ucheba_s), idx(&p.ekzamen_s), idx(&p.ekzamen_po));
    assert!(i_uch >= MIN_I, "мало истории до начала учёбы: нужно {MIN_I} минут, есть {i_uch}");
    let s_knigoj = monety.iter().filter(|m| m.kniga.as_ref().map(|k| k.est.iter().any(|&x| x)).unwrap_or(false)).count();
    println!("монет {}, со стаканом {s_knigoj}, минут {}, загрузка {:.0} с", monety.len(), monety[0].rynok.len(), t_nach.elapsed().as_secs_f64());
    fs::write(vyhod.join("opisanie.txt"), format!("{}\n\nНастройки:\n{tekst}\n\nМонеты ({}): {}\n", dannye::priznaki::opisanie(), monety.len(),
        monety.iter().map(|m| m.rynok.imya.clone()).collect::<Vec<_>>().join(" "))).unwrap();
    let nag = Nagrada { versiya: p.nagrada, masshtab: p.masshtab, ..Nagrada::v1() };
    let n = p.igra.clone();
    let mut uch = Uchenik::novyj(dev, p.mozg.clone(), p.ucheba.clone(), p.zerno as i64);
    let mut f_uch = fs::File::create(vyhod.join("ucheba.csv")).unwrap();
    writeln!(f_uch, "den_ekzamena,obnovlenie,nagrada_shag,igr,smertej,itog_sr,sdelok_na_igru,dolya_vhodov,entropiya,poterya_cennost,poterya_hod,shagov_v_sek").unwrap();
    let mut f_dni = fs::File::create(vyhod.join("dni.csv")).unwrap();
    writeln!(f_dni, "den,rezhim,moneta,itog,smert,sdelok,minut_v_sdelke,valovoj,komissiya,funding,shtraf_sdelki,longov,nichego,sluch_sr,sluch_smertej,vsegda_long,vsegda_short,proshlaya_nedelya,hod_dnya_pct,hod_nedeli_pct,oborot_sutki").unwrap();
    let mut f_sd = fs::File::create(vyhod.join("sdelki.csv")).unwrap();
    writeln!(f_sd, "den,rezhim,moneta,storona,t_vhod,t_vyhod,cena_vhod,cena_vyhod,vhod_limit,poziciya,valovoj,komissiya,funding,shtraf,chistyj,mfe,mae,prichina").unwrap();
    let spisok: Vec<usize> = (0..monety.len()).collect();
    let mut rng = Rng(p.zerno + 777);
    let mut pervyj = true;
    let mut i_den = i_ekz;
    while i_den <= i_po {
        let d_str = den(t0 + i_den as i64 * 60);
        // --- окно учёбы: дни до дня экзамена ---
        let nach = if p.okno_dnej > 0 { i_uch.max(i_den.saturating_sub(p.okno_dnej * 1440)) } else { i_uch };
        let dni: Vec<(usize, usize)> = (nach..i_den).step_by(1440).map(|a| (a, a + 1440)).collect();
        let okno = Okno { monety: spisok.clone(), dni: Okno::vesa_svezhesti(&dni, p.ves_svezhego), konec: i_den };
        let mut sr = Sreda::ucheba(&monety, &okna, n.clone(), nag, okno, p.ucheba.n_igr, p.zerno * 1000 + i_den as u64);
        uch.sbros_pamyati(); // новые игры нового дня: память прошлых игр к ним не относится
        let n_obn = if pervyj { p.obn_pervyj } else { p.obn_v_den };
        pervyj = false;
        let mut posl = Default::default();
        for ob in 1..=n_obn {
            let s = uch.obnovlenie(&mut sr);
            writeln!(f_uch, "{d_str},{ob},{:.5},{},{},{:.3},{:.3},{:.5},{:.4},{:.5},{:.5},{:.0}", s.nagrada_shag, s.igr_koncheno, s.smertej, s.itog_sr, s.sdelok_na_igru,
                s.dolya_vhodov, s.entropiya, s.poterya_cennost, s.poterya_hod, s.shagov_v_sek).unwrap();
            posl = s;
        }
        if p.szhatie < 1.0 || p.shum > 0.0 { uch.szhat_i_vstryahnut(p.szhatie, p.shum); }
        uch.vs.save(vyhod.join(format!("mozg_{d_str}.ot"))).expect("сохранение мозга");
        // --- экзамен: замороженный мозг, следующий день, каждая монета с депозитом ---
        // Два режима: «veroyatnost» (бот такой, каким учился: действие выбирается по вероятности, зерно фиксировано)
        // и «zhadno» (всегда самое вероятное действие). Главный = тот, с которым пройдена проверка «подложенный сигнал».
        let mut stroka = String::new();
        for (rezhim, zhadno) in [("veroyatnost", false), ("zhadno", true)] {
            tch::manual_seed((p.zerno * 100_000 + i_den as u64) as i64);
            let mut ex = Sreda::ekzamen(&monety, &okna, n.clone(), nag, &spisok, i_den);
            let igry = uch.ekzamen(&mut ex, zhadno);
            let (mut s_itog, mut s_sm, mut s_sd, mut s_nich, mut s_sl) = (0.0, 0u32, 0u32, 0.0, 0.0);
            for g in &igry {
                let m = &monety[g.moneta];
                let r = &m.rynok;
                let itog = g.kapital(r) - n.depozit;
                let plan = plan_iz_igry(g);
                let dl = n.dlina_igry as usize;
                let nich = nichego(r, &n, i_den).itog;
                let (mut sl, mut sl_sm) = (0.0, 0u32);
                for _ in 0..p.sluchajnyh { let it = po_planu(r, &n, i_den, &sluchajnyj_plan(&plan, i_den, dl, &mut rng)); sl += it.itog; if it.smert { sl_sm += 1; } }
                let k = p.sluchajnyh.max(1) as f64;
                let vl = po_planu(r, &n, i_den, &so_storonoj(&plan, |_| 1)).itog;
                let vs = po_planu(r, &n, i_den, &so_storonoj(&plan, |_| -1)).itog;
                let ned = if r.close[i_den] >= r.close[i_den - 7 * 1440] { 1 } else { -1 };
                let pn = po_planu(r, &n, i_den, &so_storonoj(&plan, |_| ned)).itog;
                let sum = |f: &dyn Fn(&igra::Sdelka) -> f64| g.sdelki.iter().map(|s| f(s)).sum::<f64>();
                writeln!(f_dni, "{d_str},{rezhim},{},{:.4},{},{},{},{:.4},{:.4},{:.4},{:.4},{},{:.4},{:.4},{:.3},{:.4},{:.4},{:.4},{:.3},{:.3},{:.0}",
                    r.imya, itog, (!g.zhiv) as u8, g.n_sdelok, g.sdelki.iter().map(|s| s.i_vyhod - s.i_vhod + 1).sum::<usize>(),
                    sum(&|s| s.valovoj), sum(&|s| s.komissiya), sum(&|s| s.funding), sum(&|s| s.shtraf), g.sdelki.iter().filter(|s| s.storona > 0).count(),
                    nich, sl / k, sl_sm as f64 / k, vl, vs, pn,
                    (r.close[i_den + dl] / r.close[i_den] - 1.0) * 100.0, (r.close[i_den] / r.close[i_den - 7 * 1440] - 1.0) * 100.0,
                    dannye::okna::summa(&okna[g.moneta].p_q, i_den, 1440)).unwrap();
                for s in &g.sdelki {
                    writeln!(f_sd, "{d_str},{rezhim},{},{},{},{},{},{},{},{:.2},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:?}", r.imya, s.storona,
                        minuta(t0 + s.i_vhod as i64 * 60), minuta(t0 + s.i_vyhod as i64 * 60), s.cena_vhod, s.cena_vyhod, s.vhod_limit as u8, s.poziciya,
                        s.valovoj, s.komissiya, s.funding, s.shtraf, s.chistyj(), s.mfe, s.mae, s.prichina).unwrap();
                }
                s_itog += itog; s_sd += g.n_sdelok; if !g.zhiv { s_sm += 1; } s_nich += nich; s_sl += sl / k;
            }
            let km = igry.len() as f64;
            stroka += &format!(" | {rezhim}: бот {:+.2} $/монету, случайный {:+.2}, ничего {:+.2}, сделок {:.1}/монету, смертей {s_sm}", s_itog / km, s_sl / km, s_nich / km, s_sd as f64 / km);
        }
        println!("{d_str}: учёба {n_obn} обн (энтропия {:.2}, входов {:.4}, {:.0} шагов/с){stroka} | {:.0} мин",
            posl.entropiya, posl.dolya_vhodov, posl.shagov_v_sek, t_nach.elapsed().as_secs_f64() / 60.0);
        f_dni.flush().unwrap(); f_sd.flush().unwrap(); f_uch.flush().unwrap();
        i_den += 1440;
    }
    println!("готово {}: {:.0} мин", p.nazvanie, t_nach.elapsed().as_secs_f64() / 60.0);
}
