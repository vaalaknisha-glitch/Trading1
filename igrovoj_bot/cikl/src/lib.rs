//! Цикл игрового бота: «учёба на прошлых днях → заморозка → экзамен на следующем дне», день за днём.
pub mod fon;
pub mod vremya;
pub mod zagruzka;

use serde::{Deserialize, Serialize};

/// Настройки проката (один .toml = одна версия, повторяется точно).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Prokat {
    pub nazvanie: String,
    pub igra: igra::Nastrojki,
    pub papka: String,          // E:\VivaBook
    pub sklejka: String,        // папка npz-склейки минуток
    pub bars: String,           // папка минуток бота Vivaly (свежие дни)
    pub monety: String,         // файл со списком монет игры
    pub vyhod: String,          // куда писать результаты
    pub dannye_s: String,       // с какого дня грузить данные (нужен запас 17 дней до учёбы)
    pub ucheba_s: String,       // первый день учёбы
    pub ekzamen_s: String,      // первый день экзамена
    pub ekzamen_po: String,     // последний день экзамена (включительно)
    pub okno_dnej: usize,       // 0 = все дни с начала учёбы; 7 = только последние 7
    pub ves_svezhego: f64,      // вес самого свежего дня (самый старый = 1, между ними линейно); 1 = поровну
    pub obn_pervyj: usize,      // обновлений PPO перед первым экзаменом
    pub obn_v_den: usize,       // обновлений PPO перед каждым следующим
    pub zerno: u64,
    pub szhatie: f64,           // shrink-and-perturb после каждого дня: веса × szhatie + шум; 1 и 0 = выключено
    pub shum: f64,
    pub zerkalo: bool,          // контроль: цена вверх ногами
    pub sluchajnyh: usize,      // сколько случайных ботов на каждую игру экзамена
    pub nagrada: nagrada::Versiya,
    pub masshtab: f64,
    pub ucheba: ucheba::UchebaNastrojki,
    pub mozg: mozg::MozgNastrojki,
    /// Длина игры на учёбе, минут (v1б). Нет = как на экзамене (`igra.dlina_igry`, сутки).
    /// Проверка «подложенный сигнал» 02.12: на игре 240 минут бот учится, на игре в сутки срывается.
    #[serde(default)]
    pub dlina_igry_ucheba: Option<u32>,
    /// Файл «монета,тик» (шаг цены из exchangeInfo): цены лимиток и рыночного исполнения ставятся на сетку тика.
    #[serde(default)]
    pub tiki: Option<String>,
    /// П13, сторож: последний день перед экзаменом не учим, а меряем на нём бота каждые `storozh_shag` обновлений
    /// (storozh.csv); мозг с лучшим итогом на отложенном дне сдаёт экзамен отдельной строкой «storozh_luchshij».
    #[serde(default)]
    pub storozh: bool,
    #[serde(default)]
    pub storozh_shag: usize,
    /// П13: каждый день учить новый мозг с нуля (`obn_v_den` обновлений) вместо продолжения вчерашнего.
    #[serde(default)]
    pub s_nulya: bool,
}
