//! Игра (симулятор биржи) игрового бота. Правила Ивана 02.12.2026, спецификация раздел «Игра».
//!
//! Шаг = 1 минута. Бот видит данные до закрытия минуты `t`, решает, ордер исполняется в минуте `t+1`.
//! Порядок внутри минуты `t+1`:
//!   1) рыночные ордера по цене открытия ± проскальзывание, комиссия тейкера;
//!   2) ликвидация по хаю/лоу минуты (теряется вся маржа);
//!   3) лимитные ордера: исполнен, только если цена прошла СКВОЗЬ лимит; цена = лимит; комиссия мейкера;
//!      только что открытая лимитом позиция тоже проверяется на ликвидацию (худший случай);
//!   4) фандинг, если минута `t+1` — время фандинга и бот в сделке;
//!   5) штраф за время: в сделке фиксированный, без сделки растущий со временем простоя;
//!   6) смерть: капитал ≤ 0 или без сделки баланс меньше маржи одной сделки;
//!   7) конец игры через `dlina_igry` минут: позиция закрывается по рынку по закрытию минуты.
//! Исполнение считаем строже реальности (хуже, а не лучше).

use serde::{Deserialize, Serialize};

/// Минутные данные одной монеты. Все векторы одной длины.
#[derive(Clone, Debug, Default)]
pub struct Rynok {
    pub imya: String,
    pub t: Vec<i64>, // время открытия минуты, секунды UTC
    pub open: Vec<f64>,
    pub high: Vec<f64>,
    pub low: Vec<f64>,
    pub close: Vec<f64>,
    /// Ставка фандинга, начисляемая в начале этой минуты (0, если не время фандинга).
    pub funding: Vec<f64>,
    /// Лучшая цена покупателей и продавцов в конце минуты (последний снимок стакана). Пусто или NaN = записи нет.
    pub bid: Vec<f64>,
    pub ask: Vec<f64>,
    /// Половина обычного спреда монеты (доля цены): замена, когда снимка стакана в минуте нет.
    pub pol_spreda: f64,
    /// Шаг цены монеты (тик). 0 = без сетки (синтетика, зеркало).
    pub tik: f64,
}

impl Rynok {
    /// Цена на сетке тика: `vverh` = округлить вверх, иначе вниз. Допуск на неточность записи цены (f32 в стакане).
    pub fn na_setku(&self, cena: f64, vverh: bool) -> f64 {
        if !(self.tik > 0.0) { return cena; }
        let k = cena / self.tik;
        let dop = 1e-3 + 2e-7 * k;
        (if vverh { (k - dop).ceil() } else { (k + dop).floor() }) * self.tik
    }
    /// Цена лимитки: своя сторона стакана ± отступ, на сетке тика в худшую для исполнения сторону (покупка вниз, продажа вверх).
    pub fn cena_limita(&self, i: usize, storona: i8, otstup: f64) -> f64 {
        self.na_setku(self.svoya_storona(i, storona) * (1.0 - storona as f64 * otstup), storona < 0)
    }
    /// Цена рыночного исполнения: база ± проскальзывание, на сетке тика в худшую сторону (покупка вверх, продажа вниз).
    pub fn cena_rynka(&self, baza: f64, storona: i8, proskalzyvanie: f64) -> f64 {
        self.na_setku(baza * (1.0 + storona as f64 * proskalzyvanie), storona > 0)
    }

    pub fn len(&self) -> usize {
        self.close.len()
    }
    pub fn is_empty(&self) -> bool {
        self.close.is_empty()
    }
    /// Цена «своей» стороны стакана в конце минуты `i`: покупатель встаёт в bid, продавец в ask.
    /// Нет снимка (или он явно битый) = последняя цена ∓ половина обычного спреда монеты.
    pub fn svoya_storona(&self, i: usize, storona: i8) -> f64 {
        let c = self.close[i];
        let v = if storona > 0 { self.bid.get(i) } else { self.ask.get(i) }.copied().unwrap_or(f64::NAN);
        if v.is_finite() && (v / c - 1.0).abs() < 0.01 { v } else { c * (1.0 - storona as f64 * self.pol_spreda) }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Nastrojki {
    pub nazvanie: String,
    pub depozit: f64,
    pub marzha: f64,
    pub plecho: f64,
    pub taker: f64,
    pub proskalzyvanie: f64,
    pub maker: f64,
    pub otstupy: Vec<f64>,
    pub limit_zhizn: u32,
    /// Штраф за минуту в сделке как доля позиции (Иван 02.12 03:55 ПК: 0,002 % позиции в минуту = 1 цент при 10x,
    /// 0,5 цента при 5x, 0,1 цента при 1x).
    pub shtraf_sdelka_dolya: f64,
    pub shtraf_prostoj: f64,
    /// Штраф простоя как доля позиции за час (Иван 02.12 06:16 ПК: 0,002 % позиции в час = 1 цент при 10x, 0,5 при 5x,
    /// 0,1 при 1x; рост прежний). Если больше 0, заменяет `shtraf_prostoj` в долларах.
    #[serde(default)]
    pub shtraf_prostoj_dolya: f64,
    /// Учёба кусками суток без обрыва: в конце куска позиция закрывается как в конце игры (схема подсадки pb1).
    /// false = обрыв куска с оценкой остатка (схема pb2, Н2).
    #[serde(default)]
    pub bez_obryva: bool,
    pub rost_prostoj: f64,
    pub zapas_likvidacii: f64,
    pub shtraf_smert: f64,
    pub dlina_igry: u32,
}

impl Nastrojki {
    /// Правила Ивана v1 для заданного плеча (совпадает с nastrojki/v1_*.toml).
    pub fn v1(plecho: f64) -> Self {
        Self {
            nazvanie: format!("v1_{}x", plecho),
            depozit: 500.0,
            marzha: 50.0,
            plecho,
            taker: 0.001,
            proskalzyvanie: 0.00025,
            maker: 0.0005,
            otstupy: vec![0.0, 0.0005, 0.001, 0.002],
            limit_zhizn: 15,
            shtraf_sdelka_dolya: 0.00002,
            shtraf_prostoj: 0.01,
            shtraf_prostoj_dolya: 0.00002,
            bez_obryva: false,
            rost_prostoj: 1.0,
            zapas_likvidacii: 0.005,
            shtraf_smert: 500.0,
            dlina_igry: 1440,
        }
    }
    /// Размер позиции, $.
    pub fn poziciya(&self) -> f64 {
        self.marzha * self.plecho
    }
    /// Ход против позиции (доля), при котором ликвидация.
    /// Штраф за одну минуту в сделке, $.
    pub fn shtraf_sdelka(&self) -> f64 {
        self.poziciya() * self.shtraf_sdelka_dolya
    }
    pub fn porog_likvidacii(&self) -> f64 {
        1.0 / self.plecho - self.zapas_likvidacii
    }
    /// Число действий: 0 ждать/держать, 1 закрыть по рынку (или отменить лимит на вход),
    /// 2 лонг рынок, 3 шорт рынок, далее лимиты на вход: лонг × отступы × {обычный, со следованием},
    /// шорт × то же; далее лимит на выход × отступы.
    pub fn n_dejstvij(&self) -> usize {
        4 + 4 * self.otstupy.len() + self.otstupy.len()
    }
    /// Штраф за одну минуту простоя, если бот уже стоит без сделки `minut` минут.
    pub fn shtraf_prostoj_min(&self, minut: u32) -> f64 {
        let chas = if self.shtraf_prostoj_dolya > 0.0 { self.poziciya() * self.shtraf_prostoj_dolya } else { self.shtraf_prostoj };
        chas / 60.0 * (1.0 + self.rost_prostoj * minut as f64 / 60.0)
    }
}

/// Действие бота в расшифрованном виде.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Dejstvie {
    Zhdat,
    /// В сделке: закрыть по рынку (ордер на выход снимается). Без сделки с лимитом на вход: отменить его.
    Zakryt,
    Rynok { storona: i8 },
    LimitVhod { storona: i8, otstup: usize, sledovat: bool },
    LimitVyhod { otstup: usize },
}

impl Dejstvie {
    pub fn iz_nomera(a: usize, n_otst: usize) -> Dejstvie {
        match a {
            0 => Dejstvie::Zhdat,
            1 => Dejstvie::Zakryt,
            2 => Dejstvie::Rynok { storona: 1 },
            3 => Dejstvie::Rynok { storona: -1 },
            _ => {
                let k = a - 4;
                if k < 4 * n_otst {
                    let storona = if k < 2 * n_otst { 1 } else { -1 };
                    let r = k % (2 * n_otst);
                    Dejstvie::LimitVhod { storona, otstup: r % n_otst, sledovat: r >= n_otst }
                } else {
                    Dejstvie::LimitVyhod { otstup: k - 4 * n_otst }
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Order {
    pub storona: i8, // +1 купить, −1 продать
    pub vyhod: bool, // ордер на выход из сделки
    pub otstup: f64,
    pub sledovat: bool,
    pub cena: f64,
    pub ostalos: u32, // минут до отмены
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Prichina {
    Bot,         // бот закрыл по рынку
    Limit,       // выход лимитом
    Likvidaciya, // ликвидация
    KonecIgry,   // конец суток
    Smert,       // капитал кончился
}

/// Закрытая сделка (для отчёта, просмотрщика и формулы).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Sdelka {
    pub moneta: usize,
    pub storona: i8,
    pub i_vhod: usize,
    pub i_vyhod: usize,
    pub cena_vhod: f64,
    pub cena_vyhod: f64,
    pub vhod_limit: bool,
    pub poziciya: f64,
    pub valovoj: f64,  // $ до комиссий и штрафов
    pub komissiya: f64, // $ вход + выход (проскальзывание уже в ценах)
    pub funding: f64,  // $ (плюс = получил)
    pub shtraf: f64,   // $ штраф за время в сделке
    pub mfe: f64,      // лучший ход в нашу сторону, % цены
    pub mae: f64,      // худший ход против, % цены
    pub prichina: Prichina,
}

impl Sdelka {
    pub fn chistyj(&self) -> f64 {
        self.valovoj - self.komissiya + self.funding - self.shtraf
    }
}

/// Что произошло за шаг.
#[derive(Clone, Copy, Debug, Default)]
pub struct Shag {
    pub d_kapital: f64, // изменение капитала за минуту, $ (уже с комиссиями и штрафами)
    pub smert: bool,
    pub konec: bool, // игра кончилась (смерть или сутки)
    pub zakryta: bool,
    /// v1б: кусок суточной игры оборвался (это не конец игры: позиция не закрыта, будущее оценивает ценность положения).
    pub obryv: bool,
}

/// Одна игра: одна монета, свой депозит, одна сделка за раз.
#[derive(Clone, Debug)]
pub struct Igra {
    pub moneta: usize,
    pub i: usize,  // текущая минута (данные до её закрытия бот уже видел)
    pub i0: usize, // минута старта
    pub balans: f64,
    pub storona: i8, // 0 нет сделки
    pub cena_vhod: f64,
    pub poziciya: f64,
    pub v_sdelke_min: u32,
    pub prostoj_min: u32,
    pub order: Option<Order>,
    pub zhiv: bool,
    // учёт текущей сделки
    i_vhod: usize,
    vhod_limit: bool,
    kom: f64,
    fund: f64,
    mfe: f64,
    mae: f64,
    pub sdelki: Vec<Sdelka>,
    pub pisat_sdelki: bool,
    /// Сколько сделок закрыто за игру (считается всегда, даже без записи сделок).
    pub n_sdelok: u32,
    /// v1б, учёба кусками суток: сколько минут «суточной игры» уже прошло до старта куска (0 = обычная игра).
    pub sdvig: u32,
    /// Полная длина игры, от которой считается вход «осталось игры» (0 = `Nastrojki::dlina_igry`).
    pub dlina_polnaya: u32,
    /// Баланс на старте (в куске суток может быть не равен депозиту).
    pub balans0: f64,
    /// Риск (Иван 02.12 06:16 ПК): пик капитала внутри игры, наибольшая просадка от пика ($) и число ликвидаций.
    pub pik: f64,
    pub prosadka: f64,
    pub n_likv: u32,
}

impl Igra {
    pub fn novaya(moneta: usize, i0: usize, n: &Nastrojki) -> Self {
        Self {
            moneta, i: i0, i0, balans: n.depozit, storona: 0, cena_vhod: 0.0, poziciya: 0.0, v_sdelke_min: 0,
            prostoj_min: 0, order: None, zhiv: true, i_vhod: 0, vhod_limit: false, kom: 0.0, fund: 0.0, mfe: 0.0,
            mae: 0.0, sdelki: Vec::new(), pisat_sdelki: false, n_sdelok: 0, sdvig: 0, dlina_polnaya: 0, balans0: n.depozit, pik: n.depozit, prosadka: 0.0, n_likv: 0,
        }
    }

    pub fn nereal(&self, cena: f64) -> f64 {
        if self.storona == 0 { 0.0 } else { self.storona as f64 * self.poziciya * (cena / self.cena_vhod - 1.0) }
    }

    pub fn kapital(&self, r: &Rynok) -> f64 {
        self.balans + self.nereal(r.close[self.i])
    }

    /// Какие действия разрешены сейчас.
    pub fn maska(&self, n: &Nastrojki, m: &mut [bool]) {
        let k = n.otstupy.len();
        for x in m.iter_mut() { *x = false; }
        m[0] = true;
        if self.storona != 0 {
            m[1] = true; // закрыть по рынку
            if self.order.is_none() {
                for j in 0..k { m[4 + 4 * k + j] = true; } // лимит на выход
            }
        } else if self.order.is_some() {
            m[1] = true; // отменить лимит на вход
        } else {
            for x in m.iter_mut().take(4 + 4 * k).skip(2) { *x = true; }
        }
    }

    fn otkryt(&mut self, storona: i8, cena: f64, kom_stavka: f64, limit: bool, n: &Nastrojki, i: usize) {
        self.storona = storona;
        self.cena_vhod = cena;
        self.poziciya = n.poziciya();
        let kom = self.poziciya * kom_stavka;
        self.balans -= kom;
        self.kom = kom;
        self.fund = 0.0;
        self.mfe = 0.0;
        self.mae = 0.0;
        self.i_vhod = i;
        self.vhod_limit = limit;
        self.v_sdelke_min = 0;
        self.prostoj_min = 0;
        self.order = None;
    }

    fn zakryt(&mut self, cena: f64, kom_stavka: f64, prichina: Prichina, i: usize, valovoj_fix: Option<f64>) {
        let valovoj = valovoj_fix.unwrap_or_else(|| self.nereal(cena));
        let kom = if valovoj_fix.is_some() { 0.0 } else { self.poziciya * cena / self.cena_vhod * kom_stavka };
        self.balans += valovoj - kom;
        self.n_sdelok += 1;
        if self.pisat_sdelki {
            self.sdelki.push(Sdelka {
                moneta: self.moneta, storona: self.storona, i_vhod: self.i_vhod, i_vyhod: i, cena_vhod: self.cena_vhod,
                cena_vyhod: cena, vhod_limit: self.vhod_limit, poziciya: self.poziciya, valovoj, komissiya: self.kom + kom,
                funding: self.fund, shtraf: 0.0, mfe: self.mfe * 100.0, mae: self.mae * 100.0, prichina,
            });
        }
        self.storona = 0;
        self.poziciya = 0.0;
        self.order = None;
        self.v_sdelke_min = 0;
    }

    fn obnovit_mfe(&mut self, hi: f64, lo: f64) {
        let (luch, hud) = if self.storona > 0 { (hi / self.cena_vhod - 1.0, lo / self.cena_vhod - 1.0) }
                          else { (1.0 - lo / self.cena_vhod, 1.0 - hi / self.cena_vhod) };
        if luch > self.mfe { self.mfe = luch; }
        if hud < self.mae { self.mae = hud; }
    }

    /// Ликвидация по экстремуму минуты. true = ликвидирован.
    fn proverit_likvidaciyu(&mut self, hi: f64, lo: f64, n: &Nastrojki, i: usize) -> bool {
        if self.storona == 0 { return false; }
        let protiv = if self.storona > 0 { lo / self.cena_vhod - 1.0 } else { 1.0 - hi / self.cena_vhod };
        if protiv <= -n.porog_likvidacii() {
            let cena = self.cena_vhod * (1.0 - self.storona as f64 * n.porog_likvidacii());
            self.mae = self.mae.min(-n.porog_likvidacii());
            self.zakryt(cena, 0.0, Prichina::Likvidaciya, i, Some(-n.marzha));
            self.n_likv += 1;
            return true;
        }
        false
    }

    /// Один шаг игры: действие `a` (номер) в минуте `i`, переход к `i+1`.
    pub fn shag(&mut self, a: usize, r: &Rynok, n: &Nastrojki) -> Shag {
        debug_assert!(self.zhiv);
        let kap0 = self.kapital(r);
        let i = self.i;
        let j = i + 1;
        let (o, h, l, c) = (r.open[j], r.high[j], r.low[j], r.close[j]);
        let mut out = Shag::default();
        let n_sd0 = self.sdelki.len();
        let n_sd_do = self.n_sdelok;
        let bylo_v_sdelke = self.storona != 0;
        let mut rynok_vhod: Option<i8> = None;
        let mut rynok_vyhod = false;
        let mut otkryl = false;
        // --- действие ---
        match Dejstvie::iz_nomera(a, n.otstupy.len()) {
            Dejstvie::Zhdat => {}
            Dejstvie::Zakryt => {
                if self.storona != 0 { rynok_vyhod = true; self.order = None; } else { self.order = None; }
            }
            Dejstvie::Rynok { storona } => {
                if self.storona == 0 && self.order.is_none() { rynok_vhod = Some(storona); }
            }
            Dejstvie::LimitVhod { storona, otstup, sledovat } => {
                if self.storona == 0 && self.order.is_none() {
                    let ot = n.otstupy[otstup];
                    self.order = Some(Order { storona, vyhod: false, otstup: ot, sledovat,
                        cena: r.cena_limita(i, storona, ot), ostalos: n.limit_zhizn });
                }
            }
            Dejstvie::LimitVyhod { otstup } => {
                if self.storona != 0 && self.order.is_none() {
                    let ot = n.otstupy[otstup];
                    let st = -self.storona; // продать лонг выше цены, откупить шорт ниже
                    self.order = Some(Order { storona: st, vyhod: true, otstup: ot, sledovat: false,
                        cena: r.cena_limita(i, st, ot), ostalos: n.limit_zhizn });
                }
            }
        }
        // лимит со следованием: переставить на тот же отступ от последней цены (кроме минуты постановки)
        if let Some(ord) = self.order.as_mut() {
            if ord.sledovat && ord.ostalos < n.limit_zhizn {
                ord.cena = r.cena_limita(i, ord.storona, ord.otstup);
            }
        }
        // --- 1) рынок ---
        if rynok_vyhod {
            let cena = r.cena_rynka(o, -self.storona, n.proskalzyvanie);
            self.zakryt(cena, n.taker, Prichina::Bot, j, None);
        }
        if let Some(st) = rynok_vhod {
            let cena = r.cena_rynka(o, st, n.proskalzyvanie);
            self.otkryt(st, cena, n.taker, false, n, j);
            otkryl = true;
        }
        // --- 2) ликвидация ---
        if self.storona != 0 {
            self.obnovit_mfe(h, l);
            self.proverit_likvidaciyu(h, l, n, j);
        }
        // --- 3) лимиты ---
        if let Some(ord) = self.order {
            let proshla = if ord.storona > 0 { l < ord.cena } else { h > ord.cena };
            // лимит оказался «за рынком» уже на открытии минуты (покупка выше цены открытия, продажа ниже):
            // в жизни он исполнился бы сразу встречной заявкой, то есть как рыночный: цена открытия, комиссия тейкера, проскальзывание
            let za_rynkom = if ord.storona > 0 { ord.cena > o } else { ord.cena < o };
            let cena_r = r.cena_rynka(o, ord.storona, n.proskalzyvanie);
            if ord.vyhod {
                if self.storona == 0 {
                    self.order = None; // позиции уже нет (ликвидация)
                } else if za_rynkom {
                    self.zakryt(cena_r, n.taker, Prichina::Bot, j, None);
                    self.order = None;
                } else if proshla {
                    self.zakryt(ord.cena, n.maker, Prichina::Limit, j, None);
                }
            } else if za_rynkom {
                self.otkryt(ord.storona, cena_r, n.taker, false, n, j);
                otkryl = true;
                self.obnovit_mfe(h, l);
                self.proverit_likvidaciyu(h, l, n, j);
            } else if proshla {
                self.otkryt(ord.storona, ord.cena, n.maker, true, n, j);
                otkryl = true;
                self.obnovit_mfe(h, l);
                self.proverit_likvidaciyu(h, l, n, j);
            }
        }
        if let Some(ord) = self.order.as_mut() {
            ord.ostalos = ord.ostalos.saturating_sub(1);
            if ord.ostalos == 0 { self.order = None; }
        }
        // --- 4) фандинг ---
        if self.storona != 0 && r.funding[j] != 0.0 {
            let f = -(self.storona as f64) * self.poziciya * r.funding[j];
            self.balans += f;
            self.fund += f;
        }
        // --- 5) штраф за время ---
        let shtraf;
        if self.storona != 0 || bylo_v_sdelke || otkryl {
            // минута, в которой позиция была открыта хотя бы часть времени = минута в сделке
            shtraf = n.shtraf_sdelka();
            if self.storona != 0 { self.v_sdelke_min += 1; }
            self.prostoj_min = 0;
        } else {
            shtraf = n.shtraf_prostoj_min(self.prostoj_min);
            self.prostoj_min += 1;
        }
        self.balans -= shtraf;
        self.i = j;
        {
            let k = self.kapital(r);
            if k > self.pik { self.pik = k; }
            if self.pik - k > self.prosadka { self.prosadka = self.pik - k; }
        }
        // --- 6) смерть ---
        let kap = self.kapital(r);
        if kap <= 0.0 || (self.storona == 0 && self.balans < n.marzha) {
            if self.storona != 0 {
                self.zakryt(c, 0.0, Prichina::Smert, j, None);
            }
            self.zhiv = false;
            out.smert = true;
            out.konec = true;
        } else if (j - self.i0) as u32 >= n.dlina_igry && !n.bez_obryva && self.dlina_polnaya > 0 && self.sdvig + n.dlina_igry < self.dlina_polnaya {
            // --- 7а) обрыв куска суточной игры (v1б, только учёба): позицию и лимит не трогаем, игра просто перестаёт наблюдаться
            out.konec = true;
            out.obryv = true;
        } else if (j - self.i0) as u32 >= n.dlina_igry {
            // --- 7) конец суток ---
            if self.storona != 0 {
                let cena = r.cena_rynka(c, -self.storona, n.proskalzyvanie);
                self.zakryt(cena, n.taker, Prichina::KonecIgry, j, None);
            }
            self.order = None;
            out.konec = true;
        }
        if self.sdelki.len() > n_sd0 {
            // штраф за время сделки: минуты от минуты входа до минуты выхода включительно
            let sd = self.sdelki.last_mut().unwrap();
            sd.shtraf = n.shtraf_sdelka() * (j - sd.i_vhod + 1) as f64;
        }
        out.zakryta = self.n_sdelok > n_sd_do;
        out.d_kapital = self.kapital(r) - kap0;
        out
    }
}

#[cfg(test)]
mod tests;
