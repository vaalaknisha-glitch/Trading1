//! Файлы настроек проката должны разбираться без ошибок.
#[test]
fn prokat_toml_razbiraetsya() {
    let t = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../nastrojki/prokat_v1_10x.toml")).unwrap();
    let p: cikl::Prokat = toml::from_str(&t).expect("разбор");
    assert_eq!(p.igra.plecho, 10.0);
    assert_eq!(p.ves_svezhego, 3.0);
    assert_eq!(p.ucheba.n_igr, 4096);
}
