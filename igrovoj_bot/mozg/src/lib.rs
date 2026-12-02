//! Мозг игрового бота (tch-rs, libtorch, видеокарта). Одна сеть из частей, каждую можно менять отдельно:
//!   1) глаз свечей: один и тот же свёрточный блок смотрит на каждый таймфрейм (1м, 15м, 1ч, 4ч, 8ч, 12ч);
//!   2) глаз стакана: 8 минутных снимков по 43 числа (если стакан записан);
//!   3) сутки + ликвидации + своё состояние;
//!   4) память GRU: помнит последние минуты;
//!   5) головы: действие (24 кнопки, включая тип ордера и отступ лимита), ценность, подсказка «размер хода за 15 мин».

use dannye::chtenie::KN;
use dannye::okna::TFS;
use dannye::priznaki::{KB, NPS, NSV, N_KNIGA, N_LIQ, N_SOST, N_SUTKI, N_SVECHI, N_VSEGO};
use serde::{Deserialize, Serialize};
use tch::nn::{self, Module, RNN};
use tch::{Device, Kind, Tensor};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MozgNastrojki {
    pub kanaly: i64,   // каналов в свёртке глаза свечей
    pub glaz: i64,     // выход глаза свечей на таймфрейм
    pub kniga: i64,    // выход глаза стакана
    pub prochee: i64,  // выход блока «сутки + ликвидации + состояние»
    pub stvol: i64,    // ширина ствола
    pub pamyat: i64,   // размер памяти GRU
    pub n_dejstvij: i64,
    /// Стартовая склонность к действию «ждать / держать» (добавка к его логиту). 0 = все действия поровну.
    /// Нужна, чтобы случайные сделки в начале учёбы длились десятки минут, а не 3–4: иначе ход не успевает покрыть комиссию.
    #[serde(default)]
    pub sklonnost_zhdat: f64,
    /// Стартовая добавка к логитам лимиток на вход. Лимиток на вход 16, входов по рынку 2: при −2.08 (= −ln 8)
    /// в начале учёбы бот пробует вход по рынку так же часто, как все лимитки одной стороны вместе. 0 = все действия поровну.
    #[serde(default)]
    pub sklonnost_limit: f64,
    /// Половинная точность (autocast) для «глаз» сети: свёртки и линейные слои. Память GRU, головы и потери в полной точности.
    /// Включать только после сверки на подсадке с полной точностью.
    #[serde(default)]
    pub polovinnaya: bool,
    /// Нормировка слоя (LayerNorm) в стволе: на входе ствола (блоки разного масштаба) и на его выходе перед памятью.
    #[serde(default)]
    pub sloj_norma: bool,
}

impl Default for MozgNastrojki {
    fn default() -> Self {
        Self { kanaly: 32, glaz: 64, kniga: 64, prochee: 32, stvol: 256, pamyat: 256, n_dejstvij: 24, sklonnost_zhdat: 0.0, sklonnost_limit: 0.0, polovinnaya: false, sloj_norma: false }
    }
}

/// Windows: без явной загрузки torch_cuda.dll линковщик её выбрасывает и CUDA «не видна».
pub fn podgotovit_cuda() -> Device {
    #[cfg(windows)]
    unsafe {
        extern "system" { fn LoadLibraryA(name: *const u8) -> *mut core::ffi::c_void; }
        LoadLibraryA(b"torch_cuda.dll\0".as_ptr());
    }
    if tch::Cuda::is_available() { Device::Cuda(0) } else { Device::Cpu }
}

pub struct Mozg {
    pub n: MozgNastrojki,
    c1: nn::Conv1D,
    c2: nn::Conv1D,
    glaz: nn::Linear,
    kn1: nn::Linear,
    kn2: nn::Linear,
    pr: nn::Linear,
    stvol: nn::Linear,
    ln: Option<(nn::LayerNorm, nn::LayerNorm)>,
    gru: nn::GRU,
    pi: nn::Linear,
    v: nn::Linear,
    hod: nn::Linear,
}

/// Выход мозга за один шаг.
pub struct Vyhod {
    pub logits: Tensor, // [B, n_dejstvij] до маски
    pub cennost: Tensor, // [B]
    pub hod: Tensor,     // [B, 2] подсказки: размер хода за 15 мин в сигмах и тот же ход со знаком
    pub pamyat: Tensor,  // [B, pamyat] новая память
}

impl Mozg {
    pub fn novyj(p: &nn::Path, n: MozgNastrojki) -> Self {
        let cc = nn::ConvConfig { padding: 1, ..Default::default() };
        let n_tf = TFS.len() as i64;
        let vhod_stvola = n_tf * n.glaz + n.kniga + n.prochee;
        let pi_cfg = nn::LinearConfig { ws_init: nn::Init::Const(0.0) /* с нуля: на старте лонг и шорт строго поровну */, ..Default::default() };
        let pi = nn::linear(p / "pi", n.pamyat, n.n_dejstvij, pi_cfg);
        tch::no_grad(|| {
            if let Some(b) = &pi.bs {
                let _ = b.shallow_clone().fill_(0.0); // веса и смещения кнопок с нуля: случайный старт давал до 13 % перекоса лонг/шорт
                if n.sklonnost_zhdat != 0.0 { let _ = b.narrow(0, 0, 1).fill_(n.sklonnost_zhdat); }
                let n_lim = (n.n_dejstvij - 4) / 5 * 4; // лимитки на вход: действия 4 .. 4 + n_lim
                if n.sklonnost_limit != 0.0 { let _ = b.narrow(0, 4, n_lim).fill_(n.sklonnost_limit); }
            }
        });
        Self {
            c1: nn::conv1d(p / "c1", NPS as i64, n.kanaly, 3, cc),
            c2: nn::conv1d(p / "c2", n.kanaly, n.kanaly, 3, cc),
            glaz: nn::linear(p / "glaz", n.kanaly * NSV as i64, n.glaz, Default::default()),
            kn1: nn::linear(p / "kn1", KN as i64, 32, Default::default()),
            kn2: nn::linear(p / "kn2", 32 * KB as i64, n.kniga, Default::default()),
            pr: nn::linear(p / "pr", (N_SUTKI + N_LIQ + 1 + N_SOST) as i64, n.prochee, Default::default()),
            stvol: nn::linear(p / "stvol", vhod_stvola, n.stvol, Default::default()),
            ln: if n.sloj_norma { Some((nn::layer_norm(p / "ln1", vec![vhod_stvola], Default::default()), nn::layer_norm(p / "ln2", vec![n.stvol], Default::default()))) } else { None },
            gru: nn::gru(p / "gru", n.stvol, n.pamyat, Default::default()),
            pi,
            v: nn::linear(p / "v", n.pamyat, 1, Default::default()),
            hod: nn::linear(p / "hod", n.pamyat, 2, Default::default()),
            n,
        }
    }

    pub fn pustaya_pamyat(&self, b: i64, dev: Device) -> Tensor {
        Tensor::zeros([b, self.n.pamyat], (Kind::Float, dev))
    }

    /// Части 1–3: вход [B, N_VSEGO] → признаки ствола [B, stvol].
    pub fn glaza(&self, x: &Tensor) -> Tensor {
        if self.n.polovinnaya { return tch::autocast(true, || self.glaza_polnye(x)).to_kind(Kind::Float); }
        self.glaza_polnye(x)
    }

    fn glaza_polnye(&self, x: &Tensor) -> Tensor {
        let b = x.size()[0];
        let n_tf = TFS.len() as i64;
        let (sv, su, lq, kg) = (N_SVECHI as i64, N_SUTKI as i64, N_LIQ as i64, N_KNIGA as i64);
        // свечи: [B, 6 тф, 32 свечи, 6 чисел] → [B·6, 6 каналов, 32]
        let s = x.narrow(1, 0, sv).reshape([b * n_tf, NSV as i64, NPS as i64]).transpose(1, 2);
        let s = s.apply(&self.c1).relu().apply(&self.c2).relu().flatten(1, -1);
        let s = self.glaz.forward(&s).relu().reshape([b, n_tf * self.n.glaz]);
        // стакан: [B, 8, 43] → 64; последний элемент блока = флаг «стакан есть»
        let k = x.narrow(1, sv + su + lq, kg - 1).reshape([b, KB as i64, KN as i64]);
        let flag = x.narrow(1, sv + su + lq + kg - 1, 1);
        let k = self.kn1.forward(&k).relu().flatten(1, -1);
        let k = self.kn2.forward(&k).relu() * &flag;
        // прочее: сутки, ликвидации, флаг стакана, состояние
        let p = Tensor::cat(&[x.narrow(1, sv, su + lq), flag.shallow_clone(), x.narrow(1, sv + su + lq + kg, N_SOST as i64)], 1);
        let p = self.pr.forward(&p).relu();
        let z = Tensor::cat(&[s, k, p], 1);
        match &self.ln {
            Some((l1, l2)) => self.stvol.forward(&z.apply(l1)).apply(l2).relu(),
            None => self.stvol.forward(&z).relu(),
        }
    }

    /// Один шаг: вход [B, N_VSEGO], память [B, pamyat].
    pub fn shag(&self, x: &Tensor, pamyat: &Tensor) -> Vyhod {
        debug_assert_eq!(x.size()[1], N_VSEGO as i64);
        self.shag_z(&self.glaza(x), pamyat)
    }

    /// Тот же шаг, но «глаза» уже посчитаны (z = glaza(x)). В учёбе глаза считаются сразу на много минут одним пакетом:
    /// результат тот же, видеокарта работает без простоев.
    pub fn shag_z(&self, z: &Tensor, pamyat: &Tensor) -> Vyhod {
        let st = self.gru.step(z, &nn::GRUState(pamyat.unsqueeze(0)));
        let h = st.0.squeeze_dim(0);
        Vyhod {
            logits: self.pi.forward(&h),
            cennost: self.v.forward(&h).squeeze_dim(1),
            hod: self.hod.forward(&h),
            pamyat: h,
        }
    }
}

/// Логиты с маской запрещённых действий.
pub fn s_maskoj(logits: &Tensor, maska: &Tensor) -> Tensor {
    logits.masked_fill(&maska.logical_not(), -1e9)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tch::nn::OptimizerConfig;

    #[test]
    fn formy_i_obuchenie() {
        let dev = Device::Cpu;
        let vs = nn::VarStore::new(dev);
        let m = Mozg::novyj(&vs.root(), MozgNastrojki::default());
        let b = 16;
        let x = Tensor::randn([b, N_VSEGO as i64], (Kind::Float, dev));
        let h0 = m.pustaya_pamyat(b, dev);
        let o = m.shag(&x, &h0);
        assert_eq!(o.logits.size(), [b, 24]);
        assert_eq!(o.cennost.size(), [b]);
        assert_eq!(o.hod.size(), [b, 2]);
        assert_eq!(o.pamyat.size(), [b, 256]);
        // память работает: тот же вход с другой памятью даёт другой ответ
        let o2 = m.shag(&x, &o.pamyat);
        assert!((&o2.cennost - &o.cennost).abs().sum(Kind::Float).double_value(&[]) > 1e-6);
        // сеть учится: ценность подгоняется под цель
        let mut opt = nn::Adam::default().build(&vs, 1e-3).unwrap();
        let cel = Tensor::randn([b], (Kind::Float, dev));
        let l0 = (m.shag(&x, &h0).cennost - &cel).pow_tensor_scalar(2).mean(Kind::Float).double_value(&[]);
        for _ in 0..60 { let l = (m.shag(&x, &h0).cennost - &cel).pow_tensor_scalar(2).mean(Kind::Float); opt.backward_step(&l); }
        let l1 = (m.shag(&x, &h0).cennost - &cel).pow_tensor_scalar(2).mean(Kind::Float).double_value(&[]);
        assert!(l1 < l0 * 0.2, "{l0} -> {l1}");
    }

    #[test]
    fn maska_zapreshchaet() {
        let lg = Tensor::zeros([2, 24], (Kind::Float, Device::Cpu));
        let mut mk = vec![false; 48]; mk[0] = true; mk[24 + 5] = true;
        let mt = Tensor::from_slice(&mk).view([2, 24]);
        let a = s_maskoj(&lg, &mt).argmax(1, false);
        assert_eq!(Vec::<i64>::try_from(a).unwrap(), vec![0, 5]);
    }

    /// На старте кнопки лонг и шорт должны быть равновероятны (разница весов ~0,01): перекоса в мозге нет.
    #[test]
    fn start_long_i_short_porovnu() {
        for zerno in 0..5 {
            tch::manual_seed(zerno);
            let dev = Device::Cpu;
            let vs = nn::VarStore::new(dev);
            let m = Mozg::novyj(&vs.root(), MozgNastrojki { sklonnost_zhdat: 4.0, sklonnost_limit: -2.08, ..Default::default() });
            let x = Tensor::randn([512, N_VSEGO as i64], (Kind::Float, dev));
            let p = m.shag(&x, &m.pustaya_pamyat(512, dev)).logits.softmax(-1, Kind::Float).mean_dim(Some(&[0i64][..]), false, Kind::Float);
            let v: Vec<f32> = Vec::try_from(p).unwrap();
            let (lr, sr) = (v[2], v[3]);
            let (ll, sl): (f32, f32) = (v[4..12].iter().sum(), v[12..20].iter().sum());
            println!("зерно {zerno}: ждать {:.4}, лонг рынок {lr:.5}, шорт рынок {sr:.5}, лонг лимитки {ll:.5}, шорт лимитки {sl:.5}", v[0]);
            assert!((lr / sr - 1.0).abs() < 0.03 && (ll / sl - 1.0).abs() < 0.03);
        }
    }
}
