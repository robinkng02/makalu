//! Numeric search parameters, each found by automatic tuning.
//!
//! Normally they are constants. With the feature `tune` they can be changed
//! at run time, so that a tuner can try values without a rebuild.

/// A parameter as the tuner sees it.
#[cfg(feature = "tune")]
pub struct Param {
    pub name: &'static str,
    pub default: i32,
    pub min: i32,
    pub max: i32,
    value: std::sync::atomic::AtomicI32,
}

#[cfg(feature = "tune")]
impl Param {
    pub fn set(&self, value: i32) {
        let value = value.clamp(self.min, self.max);
        self.value
            .store(value, std::sync::atomic::Ordering::Relaxed);
    }
}

macro_rules! params {
    ($($(#[$doc:meta])* $name:ident = $default:literal, $min:literal..=$max:literal;)*) => {
        $(
            $(#[$doc])*
            #[inline(always)]
            pub(crate) fn $name() -> i32 {
                #[cfg(feature = "tune")]
                return tunable::$name.value.load(std::sync::atomic::Ordering::Relaxed);
                #[cfg(not(feature = "tune"))]
                return $default;
            }
        )*

        #[cfg(feature = "tune")]
        #[allow(non_upper_case_globals)]
        mod tunable {
            $(pub(super) static $name: super::Param = super::Param {
                name: stringify!($name),
                default: $default,
                min: $min,
                max: $max,
                value: std::sync::atomic::AtomicI32::new($default),
            };)*
        }

        #[cfg(feature = "tune")]
        pub static ALL: &[&Param] = &[$(&tunable::$name),*];
    };
}

params! {
    /// Half the width of the first aspiration window.
    aspiration_delta = 25, 8..=60;
    /// Reverse futility pruning: margin per ply of depth.
    rfp_margin = 80, 30..=150;
    /// Null-move reduction in hundredths of a ply: base, and per ply of depth.
    nmp_base = 300, 200..=500;
    nmp_depth = 25, 10..=50;
    /// Futility pruning: margin = base + per ply of depth.
    fp_base = 100, 20..=250;
    fp_margin = 100, 40..=200;
    /// Tolerated loss of material per ply of depth.
    see_quiet = 50, 15..=120;
    see_noisy = 90, 30..=180;
    /// Late move pruning, in hundredths of a move: base + factor * depth².
    lmp_base = 300, 100..=800;
    lmp_factor = 100, 40..=200;
    /// Late move reductions in hundredths of a ply:
    /// base + ln(depth) * ln(index) / divisor.
    lmr_base = 75, 0..=200;
    lmr_divisor = 225, 150..=350;
    /// Adjustments in hundredths of a ply.
    lmr_cut_node = 100, 0..=250;
    lmr_not_improving = 100, 0..=250;
    lmr_pv_node = 100, 0..=250;
    lmr_killer = 100, 0..=250;
    /// History score per ply of reduction.
    lmr_history = 8192, 3000..=20000;
    /// History bonus per ply of depth, and its bound.
    history_bonus = 150, 50..=350;
    history_max_bonus = 1500, 500..=4000;
    /// Weight of the learned evaluation corrections in percent.
    correction_weight = 100, 40..=250;
    /// How fast corrections are learned.
    correction_rate = 128, 40..=300;
}
