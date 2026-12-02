//! Учёба игрового бота: PPO с памятью (GRU), тысячи копий игры одновременно.
//! Игра считается на процессоре (rayon, все ядра), мозг на видеокарте (tch-rs).

pub mod sintetika;
pub mod sreda;

use dannye::priznaki::N_VSEGO;
use mozg::{s_maskoj, Mozg, MozgNastrojki};
use serde::{Deserialize, Serialize};
use sreda::Sreda;
use tch::nn::{self, OptimizerConfig};
use tch::{Device, Kind, Tensor};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UchebaNastrojki {
    pub n_igr: usize,        // копий игры одновременно
    pub shagov: usize,       // минут в одном сборе опыта
    pub epoh: usize,         // проходов по собранному опыту
    pub paket_igr: usize,    // игр в одном пакете обучения
    pub lr: f64,
    pub gamma: f64,
    pub lambda: f64,
    pub klip: f64,
    pub k_cennost: f64,
    pub k_entropiya: f64,
    pub k_hod: f64,          // вес подсказки «размер хода за 15 мин»
    pub l2: f64,
    pub grad_norma: f64,
    /// Минимальная доля минут «свободен», на которых бот в учёбе пробует войти (0 = без требования).
    /// Где именно пробовать, бот выбирает сам. Нужна, чтобы бот не ушёл в «не торговать совсем» раньше, чем найдёт, где входить.
    #[serde(default)]
    pub min_vhodov: f64,
    #[serde(default)]
    pub k_aktivnost: f64,
    /// Разогрев: столько первых обновлений бот играет как на старте (поведение не меняется), учатся только
    /// оценка положения и подсказки. Нужен, чтобы бот сначала научился видеть рынок, а уже потом решал, торговать ли.
    #[serde(default)]
    pub razogrev: usize,
    /// До какого обновления действует требование `min_vhodov` (0 = всегда). После него бот сам решает, сколько торговать:
    /// требование нужно только на время поиска, иначе вынужденные входы остаются в поведении и стоят комиссию.
    #[serde(default)]
    pub min_vhodov_do: usize,
    /// Нормировка ценности: сеть предсказывает доход в единицах его скользящего разброса, ошибка Хубера.
    /// Нужна, чтобы ошибка ценности не забивала сигнал поведения в общем стволе (градиент обрезается общий).
    #[serde(default)]
    pub norm_cennost: bool,
}

impl Default for UchebaNastrojki {
    fn default() -> Self {
        Self { n_igr: 4096, shagov: 64, epoh: 2, paket_igr: 512, lr: 3e-4, gamma: 0.999, lambda: 0.95, klip: 0.2,
               k_cennost: 0.5, k_entropiya: 0.01, k_hod: 0.1, l2: 1e-5, grad_norma: 0.5, min_vhodov: 0.0, k_aktivnost: 1.0, razogrev: 0, min_vhodov_do: 0, norm_cennost: false }
    }
}

/// Сводка одного обновления.
#[derive(Clone, Debug, Default, Serialize)]
pub struct Svodka {
    pub nagrada_shag: f64,   // средняя награда за шаг
    pub igr_koncheno: u64,
    pub smertej: u64,
    pub itog_sr: f64,        // средний итог законченной игры сверх депозита, $
    pub sdelok_na_igru: f64,
    pub dolya_vhodov: f64,   // доля шагов с действием «войти»
    pub entropiya: f64,
    pub poterya_cennost: f64,
    pub poterya_hod: f64,
    pub shagov_v_sek: f64,
    pub sek_igra: f64,       // секунд на игру и сбор входов (процессор)
    pub sek_mozg: f64,       // секунд на решения мозга при сборе опыта (видеокарта)
    pub sek_ucheba: f64,     // секунд на обновление PPO (видеокарта)
}

pub struct Uchenik {
    pub vs: nn::VarStore,
    pub mozg: Mozg,
    pub opt: nn::Optimizer,
    pub u: UchebaNastrojki,
    pub dev: Device,
    pamyat: Option<Tensor>,
    pub n_obn: usize,
    /// Скользящий разброс доходов (для нормировки ценности); 1.0, если нормировка выключена.
    pub sigma_dohoda: f64,
    /// П14: на экзамене вход разрешён, только если вероятность «не ждать» у свободного бота не ниже порога;
    /// тогда берётся самая вероятная кнопка входа. None = обычный экзамен.
    pub porog_vhoda: Option<f64>,
}

impl Uchenik {
    pub fn novyj(dev: Device, mn: MozgNastrojki, u: UchebaNastrojki, zerno: i64) -> Self {
        tch::manual_seed(zerno);
        let vs = nn::VarStore::new(dev);
        let mozg = Mozg::novyj(&vs.root(), mn);
        let opt = nn::Adam { wd: u.l2, ..Default::default() }.build(&vs, u.lr).expect("оптимизатор");
        Self { vs, mozg, opt, u, dev, pamyat: None, n_obn: 0, sigma_dohoda: 1.0, porog_vhoda: None }
    }

    /// Новая среда (новый день проката) = новые игры: память GRU прошлых игр к ним не относится.
    pub fn sbros_pamyati(&mut self) { self.pamyat = None; }

    /// «Сжать и встряхнуть» веса (shrink and perturb) против застывания при непрерывном доучивании.
    pub fn szhat_i_vstryahnut(&mut self, szhatie: f64, shum: f64) {
        tch::no_grad(|| {
            for mut v in self.vs.trainable_variables() {
                let n = Tensor::randn_like(&v) * shum;
                let nv = &v * szhatie + n;
                v.copy_(&nv);
            }
        });
    }

    /// Одно обновление: сбор `shagov` минут опыта во всех играх + обучение PPO.
    pub fn obnovlenie(&mut self, sr: &mut Sreda) -> Svodka {
        let t_nach = std::time::Instant::now();
        let (n, t_len, na) = (sr.igry.len(), self.u.shagov, sr.n.n_dejstvij());
        let dev = self.dev;
        let mut buf = vec![0f32; n * N_VSEGO];
        let mut mk = vec![false; n * na];
        let mut cel_hod = vec![0f32; n];
        let mut cel_znak = vec![0f32; n];
        let mut est_hod = vec![false; n];
        let mut nagr = vec![0f32; n];
        let mut konec = vec![false; n];
        let mut h = self.pamyat.take().unwrap_or_else(|| self.mozg.pustaya_pamyat(n as i64, dev));
        let h0 = h.shallow_clone();
        let (mut o_v, mut m_v, mut a_v, mut lp_v, mut v_v, mut r_v, mut d_v, mut ch_v, mut eh_v) =
            (vec![], vec![], vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
        let mut cz_v = vec![];
        sr.sbros_scheta();
        let mut vhodov = 0i64;
        let (mut sek_igra, mut sek_mozg) = (0f64, 0f64);
        let n_vh = 2 + 4 * sr.n.otstupy.len() as i64; // действий «войти»: 2 по рынку + лимитки
        for _ in 0..t_len {
            let t1 = std::time::Instant::now();
            sr.nablyudeniya(&mut buf, &mut mk, &mut cel_hod, &mut cel_znak, &mut est_hod);
            sek_igra += t1.elapsed().as_secs_f64();
            let t2 = std::time::Instant::now();
            let o = Tensor::from_slice(&buf).view([n as i64, N_VSEGO as i64]).to_device(dev);
            let m = Tensor::from_slice(&mk).view([n as i64, na as i64]).to_device(dev);
            let (a, lp, v, hn) = tch::no_grad(|| {
                let out = self.mozg.shag(&o, &h);
                let lg = s_maskoj(&out.logits, &m).log_softmax(-1, Kind::Float);
                let a = lg.exp().multinomial(1, true);
                let lp = lg.gather(1, &a, false).squeeze_dim(1);
                (a.squeeze_dim(1), lp, out.cennost * self.sigma_dohoda, out.pamyat)
            });
            let dejstviya: Vec<i64> = Vec::<i64>::try_from(a.to_device(Device::Cpu)).expect("действия");
            vhodov += dejstviya.iter().filter(|&&x| x >= 2 && x < 2 + n_vh).count() as i64;
            sek_mozg += t2.elapsed().as_secs_f64();
            let t3 = std::time::Instant::now();
            sr.shag(&dejstviya, &mut nagr, &mut konec);
            sek_igra += t3.elapsed().as_secs_f64();
            let mut r = Tensor::from_slice(&nagr).to_device(dev);
            let d = Tensor::from_slice(&konec).to_kind(Kind::Float).to_device(dev);
            // v1б: обрыв куска суточной игры не конец игры. Будущее оборванного положения = ценность этого положения
            // (с памятью после шага): добавляется к награде последней минуты куска, как v_sled при zhiv = 1.
            if sr.sutki > 0 {
                let idx: Vec<i64> = sr.obr.iter().enumerate().filter(|(_, &x)| x).map(|(k, _)| k as i64).collect();
                if !idx.is_empty() {
                    let mut ob = Vec::with_capacity(idx.len() * N_VSEGO);
                    for &k in &idx { ob.extend_from_slice(&sr.obs_obr[k as usize * N_VSEGO..(k as usize + 1) * N_VSEGO]); }
                    let it = Tensor::from_slice(&idx).to_device(dev);
                    let v_obr = tch::no_grad(|| {
                        let oo = Tensor::from_slice(&ob).view([idx.len() as i64, N_VSEGO as i64]).to_device(dev);
                        self.mozg.shag(&oo, &hn.index_select(0, &it)).cennost * self.sigma_dohoda
                    });
                    r = r.index_add(0, &it, &(v_obr.to_kind(Kind::Float) * self.u.gamma));
                }
            }
            h = &hn * (1.0f64 - &d).unsqueeze(1); // конец игры = память с чистого листа
            o_v.push(o); m_v.push(m); a_v.push(a); lp_v.push(lp); v_v.push(v); r_v.push(r); d_v.push(d);
            ch_v.push(Tensor::from_slice(&cel_hod).to_device(dev));
            cz_v.push(Tensor::from_slice(&cel_znak).to_device(dev));
            eh_v.push(Tensor::from_slice(&est_hod).to_kind(Kind::Float).to_device(dev));
        }
        // ценность состояния после последнего шага
        sr.nablyudeniya(&mut buf, &mut mk, &mut cel_hod, &mut cel_znak, &mut est_hod);
        let v_posl = tch::no_grad(|| {
            let o = Tensor::from_slice(&buf).view([n as i64, N_VSEGO as i64]).to_device(dev);
            self.mozg.shag(&o, &h).cennost * self.sigma_dohoda
        });
        self.pamyat = Some(h.detach());
        let t_uch = std::time::Instant::now();
        // --- GAE ---
        let (g, lam) = (self.u.gamma, self.u.lambda);
        let mut adv_v: Vec<Tensor> = Vec::with_capacity(t_len);
        let mut posl = Tensor::zeros([n as i64], (Kind::Float, dev));
        for t in (0..t_len).rev() {
            let v_sled = if t == t_len - 1 { &v_posl } else { &v_v[t + 1] };
            let zhiv: Tensor = 1.0f64 - &d_v[t]; // игра кончилась (сутки или смерть): будущего нет, итог уже в награде
            let delta = &r_v[t] + g * v_sled * &zhiv - &v_v[t];
            posl = delta + g * lam * &zhiv * &posl;
            adv_v.push(posl.shallow_clone());
        }
        adv_v.reverse();
        let adv = Tensor::stack(&adv_v, 0);
        let ret = &adv + Tensor::stack(&v_v, 0);
        if self.u.norm_cennost {
            let sd = ret.std(false).double_value(&[]).max(1e-6);
            self.sigma_dohoda = if self.n_obn == 0 { sd } else { 0.99 * self.sigma_dohoda + 0.01 * sd };
        }
        let sig = self.sigma_dohoda;
        let adv = (&adv - adv.mean(Kind::Float)) / (adv.std(false) + 1e-8);
        // --- обучение: пакеты по играм, память разворачивается по времени (BPTT) ---
        let (mut s_ent, mut s_vl, mut s_hl, mut k) = (0.0, 0.0, 0.0, 0);
        for _ in 0..self.u.epoh {
            let perest = Tensor::randperm(n as i64, (Kind::Int64, dev));
            let mut nach = 0i64;
            while nach < n as i64 {
                let dl = (self.u.paket_igr as i64).min(n as i64 - nach);
                let idx = perest.narrow(0, nach, dl);
                nach += dl;
                let mut hh = h0.index_select(0, &idx);
                let (mut lg_v, mut vv, mut hv) = (vec![], vec![], vec![]);
                for t in 0..t_len {
                    let out = self.mozg.shag(&o_v[t].index_select(0, &idx), &hh);
                    lg_v.push(s_maskoj(&out.logits, &m_v[t].index_select(0, &idx)).log_softmax(-1, Kind::Float));
                    vv.push(out.cennost); hv.push(out.hod);
                    hh = &out.pamyat * (1.0f64 - d_v[t].index_select(0, &idx)).unsqueeze(1);
                }
                let lg = Tensor::stack(&lg_v, 0); // [T, B, A]
                let vyb = |x: &Vec<Tensor>| Tensor::stack(&x.iter().map(|z| z.index_select(0, &idx)).collect::<Vec<_>>(), 0);
                let (a, lp0) = (vyb(&a_v), vyb(&lp_v));
                let advb = adv.index_select(1, &idx);
                let retb = ret.index_select(1, &idx);
                let lp = lg.gather(2, &a.unsqueeze(2), false).squeeze_dim(2);
                let otn = (&lp - &lp0).exp();
                let p1 = &otn * &advb;
                let p2 = otn.clamp(1.0 - self.u.klip, 1.0 + self.u.klip) * &advb;
                let poterya_pi = -p1.minimum(&p2).mean(Kind::Float);
                let v = Tensor::stack(&vv, 0);
                let poterya_v = if self.u.norm_cennost {
                    v.smooth_l1_loss(&(&retb / sig), tch::Reduction::Mean, 1.0)
                } else { (&v - &retb).pow_tensor_scalar(2).mean(Kind::Float) };
                let ent = -(lg.exp() * lg.clamp_min(-30.0)).sum_dim_intlist(-1, false, Kind::Float).mean(Kind::Float);
                let (ch, cz, eh) = (vyb(&ch_v), vyb(&cz_v), vyb(&eh_v));
                let cel = Tensor::stack(&[ch, cz], 2); // [T, B, 2]: размер хода и ход со знаком
                let poterya_h = ((Tensor::stack(&hv, 0) - &cel).pow_tensor_scalar(2).sum_dim_intlist(-1, false, Kind::Float) * &eh).sum(Kind::Float) / (eh.sum(Kind::Float) + 1.0);
                let greem = self.n_obn < self.u.razogrev;
                let mut poterya = self.u.k_cennost * &poterya_v + self.u.k_hod * &poterya_h;
                if !greem { poterya = poterya + &poterya_pi - self.u.k_entropiya * &ent; }
                if self.u.min_vhodov > 0.0 && !greem && (self.u.min_vhodov_do == 0 || self.n_obn < self.u.min_vhodov_do) {
                    // доля вероятности входа на минутах «свободен, ордера нет» (там разрешён вход по рынку, действие 2)
                    let mb = Tensor::stack(&m_v.iter().map(|z| z.index_select(0, &idx)).collect::<Vec<_>>(), 0);
                    let svoboden = mb.select(2, 2).to_kind(Kind::Float);
                    // требование отдельно на каждую сторону (половина минимума на лонги, половина на шорты):
                    // иначе бот находит одну сторону первой и вторую уже не пробует (прогоны Ж и И: только шорты)
                    let pe = lg.narrow(2, 2, n_vh).exp();
                    let nl = (n_vh - 2) / 2;
                    let p_long = pe.select(2, 0) + pe.narrow(2, 2, nl).sum_dim_intlist(-1, false, Kind::Float);
                    let p_short = pe.select(2, 1) + pe.narrow(2, 2 + nl, nl).sum_dim_intlist(-1, false, Kind::Float);
                    let pol = self.u.min_vhodov / 2.0;
                    for p_st in [p_long, p_short] {
                        let sr = (&p_st * &svoboden).sum(Kind::Float) / (svoboden.sum(Kind::Float) + 1.0);
                        let nehv: Tensor = ((pol - sr) / pol).relu();
                        poterya = poterya + self.u.k_aktivnost * nehv.pow_tensor_scalar(2);
                    }
                }
                self.opt.zero_grad();
                poterya.backward();
                self.opt.clip_grad_norm(self.u.grad_norma);
                self.opt.step();
                s_ent += ent.double_value(&[]); s_vl += poterya_v.double_value(&[]); s_hl += poterya_h.double_value(&[]); k += 1;
            }
        }
        self.n_obn += 1;
        let sch = &sr.schet;
        Svodka {
            nagrada_shag: Tensor::stack(&r_v, 0).mean(Kind::Float).double_value(&[]),
            igr_koncheno: sch.igr, smertej: sch.smertej,
            itog_sr: if sch.igr > 0 { sch.summa_itog / sch.igr as f64 } else { 0.0 },
            sdelok_na_igru: if sch.igr > 0 { sch.sdelok as f64 / sch.igr as f64 } else { 0.0 },
            dolya_vhodov: vhodov as f64 / (n * t_len) as f64,
            entropiya: s_ent / k as f64, poterya_cennost: s_vl / k as f64, poterya_hod: s_hl / k as f64,
            shagov_v_sek: (n * t_len) as f64 / t_nach.elapsed().as_secs_f64(),
            sek_igra, sek_mozg, sek_ucheba: t_uch.elapsed().as_secs_f64(),
        }
    }

    /// Экзамен: замороженный мозг играет заданные игры от начала до конца. `zhadno` = всегда самое вероятное действие.
    /// Возвращает сыгранные игры (со сделками).
    pub fn ekzamen(&self, sr: &mut Sreda, zhadno: bool) -> Vec<igra::Igra> { self.ekzamen_hod(sr, zhadno, &|_, _| false).0 }

    /// Экзамен + проверка подсказки «ход за 15 мин со знаком»: [минут всего, знак верен, минут по условию `f(монета, минута)`, знак верен].
    /// Подсказка в игре не используется, это только измерение: видит ли мозг направление.
    pub fn ekzamen_hod(&self, sr: &mut Sreda, zhadno: bool, f: &dyn Fn(usize, usize) -> bool) -> (Vec<igra::Igra>, [u64; 4]) {
        let mut st = [0u64; 4];
        let (n, na) = (sr.igry.len(), sr.n.n_dejstvij());
        let dev = self.dev;
        let mut buf = vec![0f32; n * N_VSEGO];
        let mut mk = vec![false; n * na];
        let (mut c, mut cz, mut e) = (vec![0f32; n], vec![0f32; n], vec![false; n]);
        let mut nagr = vec![0f32; n];
        let mut konec = vec![false; n];
        let mut h = self.mozg.pustaya_pamyat(n as i64, dev);
        sr.avtosbros = false;
        for g in sr.igry.iter_mut() { g.pisat_sdelki = true; }
        for _ in 0..sr.n.dlina_igry {
            if sr.igry.iter().all(|g| sr.konchena(g)) { break; }
            sr.nablyudeniya(&mut buf, &mut mk, &mut c, &mut cz, &mut e);
            let o = Tensor::from_slice(&buf).view([n as i64, N_VSEGO as i64]).to_device(dev);
            let m = Tensor::from_slice(&mk).view([n as i64, na as i64]).to_device(dev);
            let (a, hn, zn_t, ver_t) = tch::no_grad(|| {
                let out = self.mozg.shag(&o, &h);
                let lg = s_maskoj(&out.logits, &m);
                let a = if zhadno { lg.argmax(-1, false) } else { lg.softmax(-1, Kind::Float).multinomial(1, true).squeeze_dim(1) };
                (a, out.pamyat, out.hod.select(1, 1), lg.softmax(-1, Kind::Float))
            });
            h = hn;
            let zn: Vec<f32> = Vec::<f32>::try_from(zn_t.to_kind(Kind::Float).to_device(Device::Cpu)).expect("подсказка");
            for (k, g) in sr.igry.iter().enumerate() {
                if !e[k] || cz[k] == 0.0 { continue; }
                let verno = (zn[k] > 0.0) == (cz[k] > 0.0);
                st[0] += 1; if verno { st[1] += 1; }
                if f(g.moneta, g.i) { st[2] += 1; if verno { st[3] += 1; } }
            }
            let mut dejstviya: Vec<i64> = Vec::<i64>::try_from(a.to_device(Device::Cpu)).expect("действия");
            if let Some(por) = self.porog_vhoda {
                let ver: Vec<f32> = Vec::<f32>::try_from(ver_t.to_kind(Kind::Float).flatten(0, -1).to_device(Device::Cpu)).expect("вероятности");
                for k in 0..n {
                    if !mk[k * na + 2] { continue; } // вход сейчас невозможен (в сделке или стоит лимитка)
                    let v = &ver[k * na..(k + 1) * na];
                    if (1.0 - v[0] as f64) < por { dejstviya[k] = 0; continue; }
                    let mut luch = 2;
                    for j in 2..na { if mk[k * na + j] && v[j] > v[luch] { luch = j; } }
                    dejstviya[k] = luch as i64;
                }
            } else { let _ = &ver_t; }
            sr.shag(&dejstviya, &mut nagr, &mut konec);
        }
        (sr.igry.clone(), st)
    }
}
