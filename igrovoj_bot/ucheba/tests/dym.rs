//! Дымовой тест: два обновления PPO на синтетическом рынке проходят, числа конечны, экзамен отдаёт игры.
use dannye::okna::Okna;
use dannye::priznaki::MIN_I;
use igra::Nastrojki;
use nagrada::Nagrada;
use tch::Device;
use ucheba::sreda::{Okno, Sreda};
use ucheba::{sintetika, UchebaNastrojki, Uchenik};

#[test]
fn dva_obnovleniya_i_ekzamen() {
    let t = MIN_I + 4000;
    let monety = vec![sintetika::rynok(t, 1, 0.0, 0), sintetika::rynok(t, 2, 0.0, 0)];
    let okna: Vec<Okna> = monety.iter().map(|m| Okna::novye(&m.rynok.open, &m.rynok.high, &m.rynok.low, &m.rynok.close, &m.q, &m.tbq, &m.liq_long, &m.liq_short)).collect();
    let mut n = Nastrojki::v1(10.0); n.dlina_igry = 60;
    let okno = Okno { monety: vec![0, 1], dni: Okno::vesa_svezhesti(&[(MIN_I, MIN_I + 1440), (MIN_I + 1440, MIN_I + 2880)], 3.0), konec: MIN_I + 2880 };
    assert_eq!(okno.dni[1].2, 3.0);
    let nag = Nagrada { masshtab: 10.0, ..Nagrada::v1() };
    let mut sr = Sreda::ucheba(&monety, &okna, n.clone(), nag, okno, 32, 5);
    let u = UchebaNastrojki { n_igr: 32, shagov: 80, paket_igr: 16, ..Default::default() };
    let mut uch = Uchenik::novyj(Device::Cpu, Default::default(), u, 0);
    for _ in 0..2 {
        let s = uch.obnovlenie(&mut sr);
        assert!(s.poterya_cennost.is_finite() && s.entropiya.is_finite() && s.entropiya > 0.1);
        assert!(s.igr_koncheno >= 32, "игр кончено {}", s.igr_koncheno);
        // старты только внутри окна учёбы и игра целиком до его конца
        assert!(sr.igry.iter().all(|g| g.i0 >= MIN_I && g.i0 + 61 < MIN_I + 2880));
    }
    uch.szhat_i_vstryahnut(0.9, 0.01);
    let mut ex = Sreda::ekzamen(&monety, &okna, n, nag, &[0, 1], MIN_I + 2880);
    let igry = uch.ekzamen(&mut ex, true);
    assert_eq!(igry.len(), 2);
    assert!(igry.iter().all(|g| g.i - g.i0 == 60 || !g.zhiv));
    assert!(igry.iter().all(|g| g.storona == 0));
}
