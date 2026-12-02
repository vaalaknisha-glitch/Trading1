//! Тесты игры: каждая цифра посчитана руками по правилам из истории (раздел 6).
use super::*;

fn rynok(c: &[(f64, f64, f64, f64)]) -> Rynok {
    Rynok {
        imya: "T".into(),
        t: (0..c.len() as i64).map(|k| k * 60).collect(),
        open: c.iter().map(|x| x.0).collect(),
        high: c.iter().map(|x| x.1).collect(),
        low: c.iter().map(|x| x.2).collect(),
        close: c.iter().map(|x| x.3).collect(),
        funding: vec![0.0; c.len()],
    }
}
fn ploskij(n: usize, p: f64) -> Vec<(f64, f64, f64, f64)> { vec![(p, p, p, p); n] }
fn blizko(a: f64, b: f64) { assert!((a - b).abs() < 1e-9, "{a} != {b}"); }

#[test]
fn chislo_dejstvij_i_rasshifrovka() {
    let n = Nastrojki::v1(10.0);
    assert_eq!(n.n_dejstvij(), 24);
    assert_eq!(Dejstvie::iz_nomera(4, 4), Dejstvie::LimitVhod { storona: 1, otstup: 0, sledovat: false });
    assert_eq!(Dejstvie::iz_nomera(11, 4), Dejstvie::LimitVhod { storona: 1, otstup: 3, sledovat: true });
    assert_eq!(Dejstvie::iz_nomera(12, 4), Dejstvie::LimitVhod { storona: -1, otstup: 0, sledovat: false });
    assert_eq!(Dejstvie::iz_nomera(19, 4), Dejstvie::LimitVhod { storona: -1, otstup: 3, sledovat: true });
    assert_eq!(Dejstvie::iz_nomera(20, 4), Dejstvie::LimitVyhod { otstup: 0 });
    assert_eq!(Dejstvie::iz_nomera(23, 4), Dejstvie::LimitVyhod { otstup: 3 });
}

#[test]
fn prostoj_rastyot() {
    // без сделки: минута стоит 0.01/60 × (1 + часы простоя). Первый час = сумма k=0..59.
    let n = Nastrojki::v1(10.0);
    let r = rynok(&ploskij(200, 100.0));
    let mut g = Igra::novaya(0, 0, &n);
    let mut s = 0.0;
    for _ in 0..120 { s += g.shag(0, &r, &n).d_kapital; }
    let ozhid: f64 = (0..120).map(|k| 0.01 / 60.0 * (1.0 + k as f64 / 60.0)).sum();
    blizko(-s, ozhid);
    blizko(g.balans, 500.0 - ozhid);
    assert!(ozhid > 0.039 && ozhid < 0.041); // 2 часа простоя ≈ 4 цента (1 + 3 − поправка)
}

#[test]
fn rynok_long_krug() {
    // 10x: позиция 500 $. Вход по открытию 100 +0.025 % = 100.025, выход по открытию 101 −0.025 % = 100.97475.
    let n = Nastrojki::v1(10.0);
    let mut c = ploskij(10, 100.0);
    c[3] = (101.0, 101.0, 101.0, 101.0); c[4] = (101.0, 101.0, 101.0, 101.0);
    let r = rynok(&c);
    let mut g = Igra::novaya(0, 0, &n); g.pisat_sdelki = true;
    g.shag(2, &r, &n);            // решение в минуте 0, вход в минуте 1
    assert_eq!(g.storona, 1); blizko(g.cena_vhod, 100.025);
    g.shag(0, &r, &n);            // минута 2 держим
    g.shag(1, &r, &n);            // решение в минуте 2, выход по открытию минуты 3 = 101
    assert_eq!(g.storona, 0);
    let sd = &g.sdelki[0];
    let cena_vyh = 101.0 * (1.0 - 0.00025);
    let val = 500.0 * (cena_vyh / 100.025 - 1.0);
    let kom = 500.0 * 0.001 + 500.0 * cena_vyh / 100.025 * 0.001;
    blizko(sd.valovoj, val); blizko(sd.komissiya, kom);
    blizko(sd.shtraf, 0.03);      // минуты 1, 2, 3 = 3 цента
    blizko(g.balans, 500.0 + val - kom - 0.03);
    assert_eq!(sd.prichina, Prichina::Bot);
}

#[test]
fn rynok_short_bez_dvizheniya_stoit_komissiyu() {
    // цена не двигается: круг по рынку стоит 0.2 % комиссии + 0.05 % проскальзывания ≈ 0.25 % позиции
    let n = Nastrojki::v1(10.0);
    let r = rynok(&ploskij(10, 200.0));
    let mut g = Igra::novaya(0, 0, &n); g.pisat_sdelki = true;
    g.shag(3, &r, &n); g.shag(1, &r, &n);
    let sd = &g.sdelki[0];
    let poterya = -(sd.valovoj - sd.komissiya);
    assert!((poterya / 500.0 - 0.0025).abs() < 2e-6, "{}", poterya / 500.0);
}

#[test]
fn limit_tolko_skvoz_cenu() {
    // лимит лонг с отступом 0.1 % от 100 = 99.9. Касание 99.9 ровно НЕ исполняет; 99.89 исполняет по 99.9.
    let n = Nastrojki::v1(5.0);
    let mut c = ploskij(10, 100.0);
    c[1] = (100.0, 100.0, 99.9, 100.0);
    c[2] = (100.0, 100.0, 99.89, 100.0);
    let r = rynok(&c);
    let mut g = Igra::novaya(0, 0, &n);
    g.shag(4 + 2, &r, &n);        // лимит лонг, отступ №2 = 0.1 %, без следования
    assert_eq!(g.storona, 0); assert!(g.order.is_some());
    g.shag(0, &r, &n);
    assert_eq!(g.storona, 1); blizko(g.cena_vhod, 99.9);
    // комиссия мейкера 0.05 % от 250 $
    blizko(g.kom, 250.0 * 0.0005);
}

#[test]
fn limit_otmena_po_vremeni_i_rukami() {
    let n = Nastrojki::v1(5.0);
    let r = rynok(&ploskij(40, 100.0));
    let mut g = Igra::novaya(0, 0, &n);
    g.shag(4 + 3, &r, &n);
    for _ in 0..13 { g.shag(0, &r, &n); assert!(g.order.is_some()); }
    g.shag(0, &r, &n);            // 15-я минута жизни: отмена
    assert!(g.order.is_none());
    g.shag(12 + 1, &r, &n); assert!(g.order.is_some());
    g.shag(1, &r, &n); assert!(g.order.is_none()); assert_eq!(g.storona, 0);
}

#[test]
fn limit_so_sledovaniem_perestavlyaetsya() {
    // шорт-лимит со следованием 0.2 %: цена падает 100 -> 90, лимит идёт за ней и исполняется на отскоке
    let n = Nastrojki::v1(5.0);
    let mut c = ploskij(10, 100.0);
    c[1] = (100.0, 100.0, 90.0, 90.0);
    c[2] = (90.0, 90.0, 90.0, 90.0);
    c[3] = (90.0, 90.5, 90.0, 90.4);
    let r = rynok(&c);
    let mut g = Igra::novaya(0, 0, &n);
    g.shag(12 + 4 + 3, &r, &n);   // шорт, следование, отступ 0.2 %: цена 100.2
    blizko(g.order.unwrap().cena, 100.2);
    g.shag(0, &r, &n);            // перед минутой 2 переставлен на 90 × 1.002 = 90.18
    blizko(g.order.unwrap().cena, 90.18);
    g.shag(0, &r, &n);            // минута 3: хай 90.5 > 90.18 → исполнен по 90.18
    assert_eq!(g.storona, -1); blizko(g.cena_vhod, 90.18);
}

#[test]
fn likvidaciya_10x_teryaet_marzhu() {
    // 10x: порог 9.5 %. Лонг по 100.025, лоу 90 → ликвидация, −50 $ и комиссия входа.
    let n = Nastrojki::v1(10.0);
    let mut c = ploskij(10, 100.0);
    c[2] = (100.0, 100.0, 90.0, 95.0);
    let r = rynok(&c);
    let mut g = Igra::novaya(0, 0, &n); g.pisat_sdelki = true;
    g.shag(2, &r, &n);
    let s = g.shag(0, &r, &n);
    assert_eq!(g.storona, 0);
    assert_eq!(g.sdelki[0].prichina, Prichina::Likvidaciya);
    blizko(g.sdelki[0].valovoj, -50.0);
    blizko(g.balans, 500.0 - 0.5 - 50.0 - 0.02);
    assert!(!s.smert);
}

#[test]
fn na_1x_likvidacii_net() {
    let n = Nastrojki::v1(1.0);
    let mut c = ploskij(10, 100.0);
    c[2] = (100.0, 100.0, 40.0, 50.0);
    let r = rynok(&c);
    let mut g = Igra::novaya(0, 0, &n);
    g.shag(2, &r, &n); g.shag(0, &r, &n);
    assert_eq!(g.storona, 1);
}

#[test]
fn smert_kogda_nechem_vojti() {
    // 9 ликвидаций подряд на 10x: баланс падает ниже 50 $ → смерть
    let n = Nastrojki::v1(10.0);
    let mut c = Vec::new();
    for _ in 0..30 { c.push((100.0, 100.0, 100.0, 100.0)); c.push((100.0, 100.0, 80.0, 100.0)); }
    let r = rynok(&c);
    let mut g = Igra::novaya(0, 0, &n);
    let mut smert = false; let mut k = 0;
    while !smert && k < 50 {
        let a = if g.storona == 0 { 2 } else { 0 };
        let s = g.shag(a, &r, &n); smert = s.smert; k += 1;
        if s.smert { assert!(s.konec); }
    }
    assert!(smert); assert!(!g.zhiv); assert!(g.balans < 50.0);
}

#[test]
fn konec_sutok_zakryvaet_poziciyu() {
    let mut n = Nastrojki::v1(5.0); n.dlina_igry = 5;
    let r = rynok(&ploskij(10, 100.0));
    let mut g = Igra::novaya(0, 0, &n); g.pisat_sdelki = true;
    g.shag(2, &r, &n);
    let mut konec = false;
    for _ in 0..4 { konec = g.shag(0, &r, &n).konec; }
    assert!(konec); assert_eq!(g.storona, 0);
    assert_eq!(g.sdelki[0].prichina, Prichina::KonecIgry);
    blizko(g.sdelki[0].shtraf, 0.05);
}

#[test]
fn funding_spisyvaetsya_s_longa() {
    let n = Nastrojki::v1(10.0);
    let mut r = rynok(&ploskij(10, 100.0));
    r.funding[3] = 0.0001;       // 0.01 %: лонг платит 500 × 0.0001 = 0.05 $
    let mut g = Igra::novaya(0, 0, &n);
    g.shag(2, &r, &n); g.shag(0, &r, &n);
    let b = g.balans; g.shag(0, &r, &n);
    blizko(g.balans, b - 0.05 - 0.01);
}

#[test]
fn summa_nagrad_ravna_izmeneniyu_kapitala() {
    // сумма d_kapital по шагам = итоговый капитал − 500 (игра = сутки, награда за итог сверх 500 $)
    let n = Nastrojki::v1(5.0);
    let mut c = Vec::new(); let mut p = 100.0f64;
    for k in 0..300 { let q = p * (1.0 + 0.003 * ((k * 7 % 11) as f64 - 5.0) / 5.0); c.push((p, p.max(q) * 1.001, p.min(q) * 0.999, q)); p = q; }
    let r = rynok(&c);
    let mut g = Igra::novaya(0, 0, &n);
    let mut s = 0.0;
    for k in 0..250 {
        let mut m = vec![false; n.n_dejstvij()]; g.maska(&n, &mut m);
        let mut a = (k * 5 + 3) % n.n_dejstvij(); while !m[a] { a = (a + 1) % n.n_dejstvij(); }
        s += g.shag(a, &r, &n).d_kapital;
    }
    blizko(s, g.kapital(&r) - 500.0);
}

#[test]
fn maska_po_sostoyaniyam() {
    let n = Nastrojki::v1(5.0);
    let r = rynok(&ploskij(10, 100.0));
    let mut g = Igra::novaya(0, 0, &n);
    let mut m = vec![false; 24];
    g.maska(&n, &mut m);
    assert!(m[0] && !m[1] && m[2] && m[19] && !m[20]);
    g.shag(2, &r, &n); g.maska(&n, &mut m);
    assert!(m[0] && m[1] && !m[2] && m[20] && m[23]);
    g.shag(20, &r, &n); g.maska(&n, &mut m);   // стоит лимит на выход
    assert!(m[0] && m[1] && !m[20]);
}

#[test]
fn rynok_ispolnyaetsya_po_otkrytiyu_sleduyushchej_minuty() {
    // Решение принято на закрытии минуты 0 (цена 99). Вход обязан пройти по ОТКРЫТИЮ минуты 1 (100), а не по 99.
    // То же для выхода: решение на закрытии минуты 2 (105), выход по открытию минуты 3 (103).
    let n = Nastrojki::v1(10.0);
    let mut c = ploskij(10, 100.0);
    c[0] = (99.0, 99.0, 99.0, 99.0);
    c[2] = (100.0, 105.0, 100.0, 105.0);
    c[3] = (103.0, 103.0, 103.0, 103.0);
    let r = rynok(&c);
    let mut g = Igra::novaya(0, 0, &n); g.pisat_sdelki = true;
    g.shag(2, &r, &n);
    blizko(g.cena_vhod, 100.0 * 1.00025);
    g.shag(0, &r, &n);
    g.shag(1, &r, &n);
    let sd = &g.sdelki[0];
    blizko(sd.cena_vyhod, 103.0 * (1.0 - 0.00025));
    assert_eq!(sd.i_vhod, 1); assert_eq!(sd.i_vyhod, 3);
}
