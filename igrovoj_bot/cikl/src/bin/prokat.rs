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
    // контроль «случайные кнопки» (П5): тот же мозг до учёбы, те же кнопки и та же склонность ждать, ни одного обновления
    let uch0 = Uchenik::novyj(dev, p.mozg.clone(), p.ucheba.clone(), p.zerno as i64 + 99991);
    let mut f_uch = fs::File::create(vyhod.join("ucheba.csv")).unwrap();
    writeln!(f_uch, "den_ekzamena,obnovlenie,nagrada_shag,igr,smertej,itog_sr,sdelok_na_igru,dolya_vhodov,entropiya,poterya_cennost,poterya_hod,shagov_v_sek").unwrap();
    let mut f_dni = fs::File::create(vyhod.join("dni.csv")).unwrap();
    writeln!(f_dni, "den,rezhim,moneta,itog,smert,sdelok,minut_v_sdelke,valovoj,komissiya,funding,shtraf_sdelki,longov,nichego,sluch_sr,sluch_smertej,vsegda_long,vsegda_short,proshlaya_nedelya,hod_dnya_pct,hod_nedeli_pct,oborot_sutki,likvidacij,prosadka_usd,prosadka_pct,sluch_likvidacij,sluch_prosadka_usd").unwrap();
    let mut f_sd = fs::File::create(vyhod.join("sdelki.csv")).unwrap();
    writeln!(f_sd, "den,rezhim,moneta,storona,t_vhod,t_vyhod,cena_vhod,cena_vyhod,vhod_limit,poziciya,valovoj,komissiya,funding,shtraf,chistyj,mfe,mae,prichina").unwrap();
    let mut uch_l = Uchenik::novyj(dev, p.mozg.clone(), p.ucheba.clone(), p.zerno as i64 + 55555);
    let mut f_st = if p.storozh { let mut f = fs::File::create(vyhod.join("storozh.csv")).unwrap();
        writeln!(f, "den_ekzamena,otlozhennyj_den,obnovlenie,bot,sluchajnyj,nichego,sdelok_na_monetu,smertej").unwrap(); Some(f) } else { None };
    let shag_st = if p.storozh_shag > 0 { p.storozh_shag } else { 10 };
    let spisok: Vec<usize> = (0..monety.len()).collect();
    let mut rng = Rng(p.zerno + 777);
    let mut pervyj = true;
    let mut i_den = i_ekz;
    while i_den <= i_po {
        let d_str = den(t0 + i_den as i64 * 60);
        // --- окно учёбы: дни до дня экзамена ---
        let nach = if p.okno_dnej > 0 { i_uch.max(i_den.saturating_sub(p.okno_dnej * 1440)) } else { i_uch };
        // сторож: последний день перед экзаменом в учёбу не идёт (и подсказка «ход за 15 мин» в него не заглядывает)
        let i_kon = if p.storozh { i_den - 1440 } else { i_den };
        let dni: Vec<(usize, usize)> = (nach..i_kon).step_by(1440).map(|a| (a, a + 1440)).collect();
        let okno = Okno { monety: spisok.clone(), dni: Okno::vesa_svezhesti(&dni, p.ves_svezhego), konec: i_kon };
        if p.s_nulya { uch = Uchenik::novyj(dev, p.mozg.clone(), p.ucheba.clone(), (p.zerno * 1000 + i_den as u64) as i64); }
        let mut n_uch = n.clone();
        if let Some(dl) = p.dlina_igry_ucheba { n_uch.dlina_igry = dl; }
        let kuski = n_uch.dlina_igry < n.dlina_igry;
        let mut sr = Sreda::ucheba(&monety, &okna, n_uch.clone(), nag, okno, p.ucheba.n_igr, p.zerno * 1000 + i_den as u64);
        if kuski { sr = sr.kuskami_sutok(n.dlina_igry); }
        uch.sbros_pamyati(); // новые игры нового дня: память прошлых игр к ним не относится
        let n_obn = if pervyj && !p.s_nulya { p.obn_pervyj } else { p.obn_v_den };
        let (mut st_luchshij, mut st_obn, mut st_stroka) = (f64::NEG_INFINITY, 0usize, String::new());
        pervyj = false;
        let mut posl = Default::default();
        for ob in 1..=n_obn {
            let s = uch.obnovlenie(&mut sr);
            writeln!(f_uch, "{d_str},{ob},{:.5},{},{},{:.3},{:.3},{:.5},{:.4},{:.5},{:.5},{:.0}", s.nagrada_shag, s.igr_koncheno, s.smertej, s.itog_sr, s.sdelok_na_igru,
                s.dolya_vhodov, s.entropiya, s.poterya_cennost, s.poterya_hod, s.shagov_v_sek).unwrap();
            posl = s;
            if p.storozh && (ob % shag_st == 0 || ob == n_obn) {
                // замер на отложенном дне: бот по вероятности с одним и тем же зерном, случайный с теми же длинами сделок
                tch::manual_seed((p.zerno * 100_000 + i_kon as u64) as i64);
                let mut ex = Sreda::ekzamen(&monety, &okna, n.clone(), nag, &spisok, i_kon);
                let igry = uch.ekzamen(&mut ex, false);
                let mut rng_s = Rng(p.zerno + 4242);
                let (mut b, mut sl, mut ni, mut sd, mut sm) = (0.0, 0.0, 0.0, 0u32, 0u32);
                for g in &igry {
                    let r = &monety[g.moneta].rynok;
                    b += g.kapital(r) - n.depozit; sd += g.n_sdelok; if !g.zhiv { sm += 1; }
                    let plan = plan_iz_igry(g);
                    for _ in 0..5 { sl += po_planu(r, &n, i_kon, &sluchajnyj_plan(&plan, i_kon, n.dlina_igry as usize, &mut rng_s)).itog / 5.0; }
                    ni += nichego(r, &n, i_kon).itog;
                }
                let km = igry.len() as f64;
                writeln!(f_st.as_mut().unwrap(), "{d_str},{},{ob},{:.4},{:.4},{:.4},{:.2},{sm}", den(t0 + i_kon as i64 * 60), b / km, sl / km, ni / km, sd as f64 / km).unwrap();
                f_st.as_mut().unwrap().flush().unwrap();
                if b / km > st_luchshij {
                    st_luchshij = b / km; st_obn = ob;
                    st_stroka = format!(" | сторож: лучший на отложенном дне {:+.2} (случайный {:+.2}) на обн {ob}", b / km, sl / km);
                    uch.vs.save(vyhod.join("mozg_storozh.ot")).expect("сохранение мозга сторожа");
                }
                tch::manual_seed((p.zerno * 7919 + i_den as u64 * 31 + ob as u64) as i64); // учёба после замера идёт со своим, каждый раз новым зерном
            }
        }
        if p.storozh { uch_l.vs.load(vyhod.join("mozg_storozh.ot")).expect("мозг сторожа"); let _ = st_obn; }
        if p.szhatie < 1.0 || p.shum > 0.0 { uch.szhat_i_vstryahnut(p.szhatie, p.shum); }
        uch.vs.save(vyhod.join(format!("mozg_{d_str}.ot"))).expect("сохранение мозга");
        // --- экзамен: замороженный мозг, следующий день, каждая монета с депозитом ---
        // Два режима: «veroyatnost» (бот такой, каким учился: действие выбирается по вероятности, зерно фиксировано)
        // и «zhadno» (всегда самое вероятное действие). Главный = тот, с которым пройдена проверка «подложенный сигнал».
        let mut stroka = String::new();
        let rezhimy: Vec<(&str, bool, u8)> = if p.storozh { vec![("veroyatnost", false, 0), ("zhadno", true, 0), ("sluch_knopki", false, 1), ("storozh_luchshij", false, 2), ("storozh_zhadno", true, 2)] }
            else { vec![("veroyatnost", false, 0), ("zhadno", true, 0), ("sluch_knopki", false, 1)] };
        stroka += &st_stroka;
        for (rezhim, zhadno, kto) in rezhimy {
            tch::manual_seed((p.zerno * 100_000 + i_den as u64) as i64);
            let mut ex = Sreda::ekzamen(&monety, &okna, n.clone(), nag, &spisok, i_den);
            let igry = match kto { 1 => uch0.ekzamen(&mut ex, zhadno), 2 => uch_l.ekzamen(&mut ex, zhadno), _ => uch.ekzamen(&mut ex, zhadno) };
            let (mut s_itog, mut s_sm, mut s_sd, mut s_nich, mut s_sl) = (0.0, 0u32, 0u32, 0.0, 0.0);
            for g in &igry {
                let m = &monety[g.moneta];
                let r = &m.rynok;
                let itog = g.kapital(r) - n.depozit;
                let plan = plan_iz_igry(g);
                let dl = n.dlina_igry as usize;
                let nich = nichego(r, &n, i_den).itog;
                let (mut sl, mut sl_sm) = (0.0, 0u32);
                let (mut sl_pr, mut sl_lk) = (0.0, 0u32);
                for _ in 0..p.sluchajnyh { let it = po_planu(r, &n, i_den, &sluchajnyj_plan(&plan, i_den, dl, &mut rng)); sl += it.itog; if it.smert { sl_sm += 1; } sl_pr += it.prosadka; sl_lk += it.likv; }
                let k = p.sluchajnyh.max(1) as f64;
                let vl = po_planu(r, &n, i_den, &so_storonoj(&plan, |_| 1)).itog;
                let vs = po_planu(r, &n, i_den, &so_storonoj(&plan, |_| -1)).itog;
                let ned = if r.close[i_den] >= r.close[i_den - 7 * 1440] { 1 } else { -1 };
                let pn = po_planu(r, &n, i_den, &so_storonoj(&plan, |_| ned)).itog;
                let sum = |f: &dyn Fn(&igra::Sdelka) -> f64| g.sdelki.iter().map(|s| f(s)).sum::<f64>();
                writeln!(f_dni, "{d_str},{rezhim},{},{:.4},{},{},{},{:.4},{:.4},{:.4},{:.4},{},{:.4},{:.4},{:.3},{:.4},{:.4},{:.4},{:.3},{:.3},{:.0},{},{:.4},{:.3},{:.3},{:.4}",
                    r.imya, itog, (!g.zhiv) as u8, g.n_sdelok, g.sdelki.iter().map(|s| s.i_vyhod - s.i_vhod + 1).sum::<usize>(),
                    sum(&|s| s.valovoj), sum(&|s| s.komissiya), sum(&|s| s.funding), sum(&|s| s.shtraf), g.sdelki.iter().filter(|s| s.storona > 0).count(),
                    nich, sl / k, sl_sm as f64 / k, vl, vs, pn,
                    (r.close[i_den + dl] / r.close[i_den] - 1.0) * 100.0, (r.close[i_den] / r.close[i_den - 7 * 1440] - 1.0) * 100.0,
                    dannye::okna::summa(&okna[g.moneta].p_q, i_den, 1440),
                    g.n_likv, g.prosadka, g.prosadka / n.depozit * 100.0, sl_lk as f64 / k, sl_pr / k).unwrap();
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
        if kuski {
            // диагноз v1б: те же сутки, разрезанные на куски длиной как на учёбе, каждый кусок с полным депозитом
            tch::manual_seed((p.zerno * 100_000 + i_den as u64) as i64);
            let (dl_k, n_k) = (n_uch.dlina_igry as usize, (n.dlina_igry / n_uch.dlina_igry) as usize);
            let starty: Vec<(usize, usize)> = spisok.iter().flat_map(|&m| (0..n_k).map(move |j| (m, i_den + j * dl_k))).collect();
            let mut ex = Sreda::ekzamen_starty(&monety, &okna, n_uch.clone(), nag, &starty);
            for g in ex.igry.iter_mut() { g.sdvig = (g.i0 - i_den) as u32; g.dlina_polnaya = n.dlina_igry; }
            let igry = uch.ekzamen(&mut ex, false);
            let (mut s_it, mut s_sd) = (0.0, 0u32);
            for &m in &spisok {
                let (mut it, mut sd, mut sm) = (0.0, 0u32, 0u32);
                for g in igry.iter().filter(|g| g.moneta == m) { it += g.kapital(&monety[m].rynok) - n.depozit; sd += g.n_sdelok; if !g.zhiv { sm += 1; } }
                writeln!(f_dni, "{d_str},kuski{dl_k},{},{it:.4},{sm},{sd},0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0", monety[m].rynok.imya).unwrap();
                s_it += it; s_sd += sd;
            }
            let km = spisok.len() as f64;
            stroka += &format!(" | кусками по {dl_k} мин: бот {:+.2} $/монету, сделок {:.1}/монету", s_it / km, s_sd as f64 / km);
        }
        println!("{d_str}: учёба {n_obn} обн (энтропия {:.2}, входов {:.4}, {:.0} шагов/с){stroka} | {:.0} мин",
            posl.entropiya, posl.dolya_vhodov, posl.shagov_v_sek, t_nach.elapsed().as_secs_f64() / 60.0);
        f_dni.flush().unwrap(); f_sd.flush().unwrap(); f_uch.flush().unwrap();
        i_den += 1440;
    }
    println!("готово {}: {:.0} мин", p.nazvanie, t_nach.elapsed().as_secs_f64() / 60.0);
}
