//! Даты без внешних библиотек: "ГГГГ-ММ-ДД" ↔ секунды UTC.

/// Дней от 1970-01-01 (алгоритм Говарда Хиннанта).
pub fn dnej(g: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { g - 1 } else { g };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}

pub fn sekundy(den: &str) -> i64 {
    let p: Vec<i64> = den.split('-').map(|x| x.parse().expect("дата ГГГГ-ММ-ДД")).collect();
    dnej(p[0], p[1], p[2]) * 86400
}

pub fn den(sek: i64) -> String {
    let z = sek.div_euclid(86400) + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    format!("{:04}-{:02}-{:02}", if m <= 2 { y + 1 } else { y }, m, d)
}

/// "ГГГГ-ММ-ДД ЧЧ:ММ" по UTC.
pub fn minuta(sek: i64) -> String {
    let s = sek.rem_euclid(86400);
    format!("{} {:02}:{:02}", den(sek), s / 3600, s % 3600 / 60)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tuda_i_obratno() {
        assert_eq!(sekundy("2026-11-10"), 1794268800);
        assert_eq!(den(1794268800), "2026-11-10");
        assert_eq!(minuta(1794268800 + 3600 * 5 + 60 * 7), "2026-11-10 05:07");
        assert_eq!(den(sekundy("2024-02-29")), "2024-02-29");
        assert_eq!(sekundy("1970-01-01"), 0);
    }
}
