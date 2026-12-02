//! Проверка «подложенный простой сигнал»: на синтетическом рынке после всплеска объёма цена 10 минут идёт в сторону всплеска (покупки → вверх, продажи → вниз).
//! Бот обязан это найти и заработать на экзамене (на данных, которых не видел). Не нашёл = ошибка в коде или учёбе.
//! Запуск: podsadka [обновлений=150] [игр=1024] [сила=1.0] [плечо=10] [зерно=0] [энтропия=0.01] [lr=3e-4] [шагов=64] [склонность ждать=0] [мин. доля входов=0] [разогрев=0] [склонность к лимиткам=0] [вес подсказки=0.1] [минимум входов до обновления=0] [монет=8] [дней учёбы=20] [пакетов на проход=4] [половинная точность=0] [L2=1e-5] [зеркало=0] [нормировка ценности=0] [лестница комиссии, обновлений=0] [автостоп на обновлении=0] [LayerNorm=0] [длина игры, минут=240]
use dannye::okna::Okna;
use dannye::priznaki::MIN_I;
use igra::Nastrojki;
use kontrol::{nichego, plan_iz_igry, po_planu, sluchajnyj_plan};
use nagrada::Nagrada;
use ucheba::sreda::{Okno, Rng, Sreda};
use ucheba::{sintetika, UchebaNastrojki, Uchenik};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let arg = |k: usize, d: f64| a.get(k).and_then(|x| x.parse().ok()).unwrap_or(d);
    let (obn, n_igr, sila, plecho, zerno) = (arg(1, 150.0) as usize, arg(2, 1024.0) as usize, arg(3, 1.0), arg(4, 10.0), arg(5, 0.0) as u64);
    let dev = mozg::podgotovit_cuda();
    println!("устройство {dev:?}; обновлений {obn}, игр {n_igr}, сила подсадки {sila} сигм/мин, плечо {plecho}x, зерно {zerno}");
    println!("{}", dannye::priznaki::opisanie());
    let dnej_uch = arg(16, 20.0) as usize;
    let dl_igry = arg(25, 240.0) as usize; // длина игры, минут (в прокате 1440 = сутки)
    // длина игры на ЭКЗАМЕНЕ (v1б: учёба на играх 240 минут, экзамен сутками по правилу Ивана); 0 = как на учёбе
    let dl_e = { let x = arg(26, 0.0) as usize; if x > 0 { x } else { dl_igry } };
    let dl_uch = dnej_uch * 1440; let dl_ekz = if dl_e > 240 { 8 * dl_e } else { 4 * 1440 };
    let t = MIN_I + dl_uch + dl_ekz + 20;
    let n_mon = arg(15, 8.0) as usize;
    let mut monety: Vec<_> = (0..n_mon).map(|k| sintetika::rynok(t, 100 + k as u64, sila, 10)).collect();
    if arg(20, 0.0) > 0.0 {
        // зеркало: цена вверх ногами (1/цена), покупки и продажи меняются местами. Проверка, нет ли в коде перекоса сторон.
        for m in monety.iter_mut() {
            let r = &mut m.rynok;
            for i in 0..r.close.len() {
                let (o, h, l, c) = (r.open[i], r.high[i], r.low[i], r.close[i]);
                r.open[i] = 1e4 / o; r.close[i] = 1e4 / c; r.high[i] = 1e4 / l; r.low[i] = 1e4 / h;
                m.tbq[i] = m.q[i] - m.tbq[i];
            }
            std::mem::swap(&mut m.liq_long, &mut m.liq_short);
        }
        println!("ЗЕРКАЛО: цена вверх ногами, покупки и продажи поменяны местами");
    }
    let okna: Vec<Okna> = monety.iter().map(|m| Okna::novye(&m.rynok.open, &m.rynok.high, &m.rynok.low, &m.rynok.close, &m.q, &m.tbq, &m.liq_long, &m.liq_short)).collect();
    let mut n = Nastrojki::v1(plecho); n.dlina_igry = dl_igry as u32; n.bez_obryva = arg(28, 0.0) > 0.0;
    let mut n_e = n.clone(); n_e.dlina_igry = dl_e as u32;
    if dl_e != dl_igry { println!("УЧЁБА на играх {dl_igry} мин, ЭКЗАМЕН на играх {dl_e} мин"); }
    let dni: Vec<(usize, usize)> = (0..dnej_uch).map(|d| (MIN_I + d * 1440, MIN_I + (d + 1) * 1440)).collect();
    let okno = Okno { monety: (0..n_mon).collect(), dni: Okno::vesa_svezhesti(&dni, 3.0), konec: MIN_I + dl_uch };
    let nag = Nagrada { masshtab: 10.0, ..Nagrada::v1() };
    let u = UchebaNastrojki { n_igr, paket_igr: (n_igr / arg(17, 4.0) as usize).max(16), k_entropiya: arg(6, 0.01), lr: arg(7, 3e-4), shagov: arg(8, 64.0) as usize, min_vhodov: arg(10, 0.0), razogrev: arg(11, 0.0) as usize, k_hod: arg(13, 0.1), min_vhodov_do: arg(14, 0.0) as usize, l2: arg(19, 1e-5), norm_cennost: arg(21, 0.0) > 0.0, ..Default::default() };
    println!("учёба: {u:?}");
    let mut uch = Uchenik::novyj(dev, mozg::MozgNastrojki { sklonnost_zhdat: arg(9, 0.0), sklonnost_limit: arg(12, 0.0), polovinnaya: arg(18, 0.0) > 0.0, sloj_norma: arg(24, 0.0) > 0.0, ..Default::default() }, u, zerno as i64);
    let mut sr = Sreda::ucheba(&monety, &okna, n.clone(), nag, okno, n_igr, zerno + 1);
    // аргумент 27 = 1: учёба кусками суточной игры (вход «осталось игры» от суток, накопленный простой, баланс не ровно депозит)
    if arg(27, 0.0) > 0.0 && dl_e > dl_igry { sr = sr.kuskami_sutok(dl_e as u32); println!("КУСКИ СУТОК: вход «осталось игры» считается от {dl_e} мин"); }
    let ekzamen = |uch: &Uchenik, zhadno: bool, videl: bool| {
        tch::manual_seed(4242); // экзамен с выбором по вероятности повторяем
        // экзамен: все монеты × 24 игры по 4 часа на невиданном куске (или на последних виденных днях)
        let (mut s_bot, mut s_sl, mut s_nich, mut sd, mut sm, mut k, mut dlit, mut val) = (0.0, 0.0, 0.0, 0u32, 0u32, 0u32, 0usize, 0.0);
        let (mut posle, mut longov, mut verno) = (0u32, 0u32, 0u32);
        let mut rng = Rng(999);
        // все игры экзамена одной партией: (монета, старт) для каждого куска по 4 часа
        let n_ekz = n_mon.min(16); // экзамен не больше чем на 16 монетах, чтобы не тормозить учёбу
        let mut starty: Vec<(usize, usize)> = Vec::new();
        for j in 0..(dl_ekz / dl_e) {
            let i0 = if videl { MIN_I + dl_uch - dl_ekz - dl_e + j * dl_e } else { MIN_I + dl_uch + j * dl_e };
            for m in 0..n_ekz { starty.push((m, i0)); }
        }
        let mut ex = Sreda::ekzamen_starty(&monety, &okna, n_e.clone(), nag, &starty);
        let (igry_e, st) = uch.ekzamen_hod(&mut ex, zhadno, &|m, i| (1..=3).any(|d| monety[m].q[i - d] > 3.2e5));
        if !zhadno && !videl { println!("   подсказка знака хода 15 мин: все минуты {:.3} ({}), после всплеска {:.3} ({})", st[1] as f64 / st[0].max(1) as f64, st[0], st[3] as f64 / st[2].max(1) as f64, st[2]); }
        for g in igry_e {
            let i0 = g.i0;
            let r = &monety[g.moneta].rynok;
            s_bot += g.kapital(r) - n_e.depozit; sd += g.n_sdelok; if !g.zhiv { sm += 1; } k += 1;
            let plan = plan_iz_igry(&g);
            dlit += plan.iter().map(|p| p.2).sum::<usize>();
            val += g.sdelki.iter().map(|s| s.valovoj).sum::<f64>();
            let (q, tbq) = (&monety[g.moneta].q, &monety[g.moneta].tbq);
            for s in &g.sdelki {
                if s.storona > 0 { longov += 1; }
                if let Some(d) = (1..=3).find(|&d| q[s.i_vhod - d] > 3.2e5) {
                    posle += 1;
                    let vverh = tbq[s.i_vhod - d] / q[s.i_vhod - d] > 0.5;
                    if vverh == (s.storona > 0) { verno += 1; }
                }
            }
            for _ in 0..5 { s_sl += po_planu(r, &n_e, i0, &sluchajnyj_plan(&plan, i0, dl_e, &mut rng)).itog / 5.0; }
            s_nich += nichego(r, &n_e, i0).itog;
        }
        let kf = k as f64;
        (s_bot / kf, s_sl / kf, s_nich / kf, sd as f64 / kf, sm, if sd > 0 { dlit as f64 / sd as f64 } else { 0.0 }, if sd > 0 { val / sd as f64 } else { 0.0 }, if sd > 0 { posle as f64 / sd as f64 } else { 0.0 }, if sd > 0 { longov as f64 / sd as f64 } else { 0.0 }, if posle > 0 { verno as f64 / posle as f64 } else { 0.0 })
    };
    println!("обн | учёба: итог $/игру, сделок/игру, смертей, энтропия, шагов/с | экзамен: бот $, случайный $, ничего $, сделок/игру, смертей, мин/сделку, валовой $/сделку");
    let t0 = std::time::Instant::now();
    // лестница комиссии: в учёбе комиссии и проскальзывание растут от 0 до полных за `lest` обновлений (0 = выключено).
    // Экзамен всегда с полной комиссией (у него свои настройки `n`).
    let lest = arg(22, 0.0);
    if lest > 0.0 { println!("ЛЕСТНИЦА КОМИССИИ: 0 → полная за {lest} обновлений, экзамен всегда с полной"); }
    for ob in 1..=obn {
        if lest > 0.0 {
            let k = ((ob - 1) as f64 / lest).min(1.0);
            sr.n.taker = n.taker * k; sr.n.maker = n.maker * k; sr.n.proskalzyvanie = n.proskalzyvanie * k;
        }
        let s = uch.obnovlenie(&mut sr);
        if ob % 10 == 0 || ob == 1 || ob == obn {
            let e = ekzamen(&uch, true, false);
            let v = ekzamen(&uch, false, false);
            let w = ekzamen(&uch, false, true);
            // автостоп: к этому обновлению бот в срыве «вошёл и сразу закрыл» (сделки в среднем короче 2 минут) и не лучше случайного
            if arg(23, 0.0) > 0.0 && ob >= arg(23, 0.0) as usize && v.3 > 0.0 && v.5 < 2.0 && v.0 <= v.1 + 0.05 {
                println!("СРЫВ на {ob}: сделки {:.1} мин, бот {:+.2}, случайный {:+.2}", v.5, v.0, v.1);
                println!("ИТОГ подсадки: бот {:+.2} $/игру, случайный {:+.2}, ничего {:+.2} → НЕ НАШЁЛ (срыв, снят на {ob})", v.0, v.1, v.2);
                return;
            }
            println!("{ob:4} | {:8.2} {:6.2} {:4} {:5.2} {:8.0} | {:8.2} {:8.2} {:6.2} {:6.2} {:3} {:6.1} {:7.2} | с выбором по вероятности: {:8.2} сл {:8.2} сд {:5.2} вал {:6.2} мин {:.1} после всплеска {:.2} из них по стороне {:.2} лонгов {:.2} | то же на виденных днях: {:8.2} сд {:5.2} | подсказка {:.3} | игра {:.2} с, мозг {:.2} с, учёба {:.2} с | {:.0} с",
                s.itog_sr, s.sdelok_na_igru, s.smertej, s.entropiya, s.shagov_v_sek, e.0, e.1, e.2, e.3, e.4, e.5, e.6, v.0, v.1, v.3, v.6, v.5, v.7, v.9, v.8, w.0, w.3, s.poterya_hod, s.sek_igra, s.sek_mozg, s.sek_ucheba, t0.elapsed().as_secs_f64());
        }
    }
    let e = ekzamen(&uch, false, false); // судим бота таким, каким он учился: с выбором по вероятности
    let ok = e.0 > 0.0 && e.0 > e.1 + 1.0 && e.0 > e.2;
    println!("ИТОГ подсадки: бот {:+.2} $/игру, случайный {:+.2}, ничего {:+.2} → {}", e.0, e.1, e.2, if ok { "НАШЁЛ (проверка пройдена)" } else { "НЕ НАШЁЛ" });
}
