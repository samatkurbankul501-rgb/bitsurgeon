//! Statistical certification core for the agentic passport (arXiv:2608.15046 recipe).
//! Paired binary outcomes: McNemar exact test, churn decomposition (drops vs leapfrogs),
//! TOST equivalence with explicit power warnings.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct PairedCounts {
    pub n: u64,
    pub both_correct: u64,
    pub drops: u64,     // base correct, quant wrong
    pub leapfrogs: u64, // base wrong, quant correct
    pub both_wrong: u64,
}

impl PairedCounts {
    pub fn from_pairs(base: &[bool], quant: &[bool]) -> PairedCounts {
        assert_eq!(base.len(), quant.len());
        let mut c = PairedCounts {
            n: base.len() as u64,
            both_correct: 0,
            drops: 0,
            leapfrogs: 0,
            both_wrong: 0,
        };
        for (&b, &q) in base.iter().zip(quant) {
            match (b, q) {
                (true, true) => c.both_correct += 1,
                (true, false) => c.drops += 1,
                (false, true) => c.leapfrogs += 1,
                (false, false) => c.both_wrong += 1,
            }
        }
        c
    }
    pub fn base_acc(&self) -> f64 {
        (self.both_correct + self.drops) as f64 / self.n as f64
    }
    pub fn quant_acc(&self) -> f64 {
        (self.both_correct + self.leapfrogs) as f64 / self.n as f64
    }
    pub fn delta_pp(&self) -> f64 {
        (self.quant_acc() - self.base_acc()) * 100.0
    }
    pub fn churn_pct(&self) -> f64 {
        (self.drops + self.leapfrogs) as f64 / self.n as f64 * 100.0
    }
}

/// Two-sided exact McNemar: X ~ Binomial(b+c, 0.5), p = 2 * P(X <= min(b,c)), capped at 1.
pub fn mcnemar_exact_p(drops: u64, leapfrogs: u64) -> f64 {
    let n = drops + leapfrogs;
    if n == 0 {
        return 1.0;
    }
    let k = drops.min(leapfrogs);
    let ln2 = 2.0f64.ln();
    let mut log_pmf = -(n as f64) * ln2; // P(X=0)
    let mut sum = log_pmf.exp();
    for i in 0..k {
        log_pmf += ((n - i) as f64).ln() - ((i + 1) as f64).ln();
        sum += log_pmf.exp();
    }
    (2.0 * sum).min(1.0)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TostResult {
    pub margin_pp: f64,
    pub mean_delta_pp: f64,
    pub se_pp: f64,
    pub ci95_low_pp: f64,
    pub ci95_high_pp: f64,
    pub equivalent: bool,
    pub n_required_80pct: u64,
    pub power_warning: Option<String>,
}

/// TOST equivalence on paired per-task score differences (quant - base), margin in p.p.
/// Normal approximation (n >= 100); alpha=0.05 one-sided each, z=1.6449.
pub fn tost_paired(deltas_pp: &[f64], margin_pp: f64) -> TostResult {
    let n = deltas_pp.len();
    assert!(n >= 2);
    let mean = deltas_pp.iter().sum::<f64>() / n as f64;
    let var = deltas_pp.iter().map(|d| (d - mean).powi(2)).sum::<f64>() / (n - 1) as f64;
    let se = (var / n as f64).sqrt();
    let z = 1.6449;
    // Zero variance needs a finite-sample bound; otherwise n=2 identical pairs
    // would be declared equivalent. The rule-of-three bound is conservative.
    let equivalent = n >= 100
        && if se == 0.0 {
            let observed_max = deltas_pp.iter().map(|d| d.abs()).fold(0.0f64, f64::max);
            let max_abs = if observed_max == 0.0 {
                100.0
            } else {
                observed_max
            };
            let slack = margin_pp - mean.abs();
            slack > 0.0 && (n as f64) * slack > 3.0 * max_abs
        } else {
            (mean + margin_pp) / se > z && (margin_pp - mean) / se > z
        };
    // n for 80% power at this margin, given observed discordance variance (approx)
    let n_req = if margin_pp > 0.0 {
        if se == 0.0 {
            let observed_max = deltas_pp.iter().map(|d| d.abs()).fold(0.0f64, f64::max);
            let max_abs = if observed_max == 0.0 {
                100.0
            } else {
                observed_max
            };
            let slack = margin_pp - mean.abs();
            if slack > 0.0 {
                ((3.0 * max_abs / slack).floor() as u64 + 1).max(100)
            } else {
                u64::MAX
            }
        } else {
            (((1.6449 + 0.8416) * (1.6449 + 0.8416) * var / (margin_pp * margin_pp)).ceil() as u64)
                .max(100)
        }
    } else {
        u64::MAX
    };
    let power_warning = if (n as u64) < n_req {
        Some(format!("n={} < ~{} needed for reliable +/-{:.1} p.p. equivalence; treat 'equivalent' as unproven", n, n_req, margin_pp))
    } else {
        None
    };
    TostResult {
        margin_pp,
        mean_delta_pp: mean,
        se_pp: se,
        ci95_low_pp: mean - 1.96 * se,
        ci95_high_pp: mean + 1.96 * se,
        equivalent,
        n_required_80pct: n_req,
        power_warning,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PassportStats {
    pub counts: PairedCounts,
    pub mcnemar_p: f64,
    pub tost: TostResult,
}

pub fn certify(base: &[bool], quant: &[bool], margin_pp: f64) -> PassportStats {
    let counts = PairedCounts::from_pairs(base, quant);
    let p = mcnemar_exact_p(counts.drops, counts.leapfrogs);
    let deltas: Vec<f64> = base
        .iter()
        .zip(quant)
        .map(|(&b, &q)| (q as i8 - b as i8) as f64 * 100.0)
        .collect();
    let tost = tost_paired(&deltas, margin_pp);
    PassportStats {
        counts,
        mcnemar_p: p,
        tost,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn churn_hidden_behind_tiny_delta() {
        // audit example: -0.58 p.p. net hides ~17.66% churn (9.12% drops, 8.54% leapfrogs)
        let n = 1000;
        let mut base = vec![false; n];
        let mut quant = vec![false; n];
        for i in 0..742 {
            base[i] = true;
            quant[i] = true;
        } // both correct
        for i in 742..833 {
            base[i] = true;
            quant[i] = false;
        } // 91 drops
        for i in 833..918 {
            base[i] = false;
            quant[i] = true;
        } // 85 leapfrogs
        let s = certify(&base, &quant, 2.0);
        assert_eq!(s.counts.drops, 91);
        assert_eq!(s.counts.leapfrogs, 85);
        assert!((s.counts.delta_pp() - (-0.6)).abs() < 0.01);
        assert!((s.counts.churn_pct() - 17.6).abs() < 0.01);
        assert!(
            s.mcnemar_p > 0.05,
            "tiny net delta must NOT look significant: p={}",
            s.mcnemar_p
        );
        assert!(
            !s.tost.equivalent,
            "n=1000 cannot prove +/-2pp with this churn"
        );
        assert!(s.tost.power_warning.is_some());
    }

    #[test]
    fn mcnemar_known_values() {
        assert!((mcnemar_exact_p(0, 0) - 1.0).abs() < 1e-12);
        // b=10, c=0: p = 2 * 2^-10 = 0.001953
        assert!((mcnemar_exact_p(10, 0) - 2.0 * 2f64.powi(-10)).abs() < 1e-9);
        // symmetric -> p = 1
        assert!((mcnemar_exact_p(50, 50) - 1.0).abs() < 1e-9);
        // b=30, c=10: clearly significant
        assert!(mcnemar_exact_p(30, 10) < 0.01);
    }

    #[test]
    fn tost_detects_real_equivalence() {
        // 2000 tasks, zero discordance except tiny noise -> equivalent at 2pp
        let mut d = vec![0.0f64; 2000];
        for i in 0..20 {
            d[i] = 100.0;
            d[2000 - 1 - i] = -100.0;
        }
        let r = tost_paired(&d, 2.0);
        assert!(r.equivalent);
        assert!(r.power_warning.is_none());
    }

    #[test]
    fn tost_zero_variance_is_trivially_equivalent() {
        // degenerate case: perfect paired agreement (the 1.7B passport outcome)
        let d = vec![0.0f64; 160];
        let r = tost_paired(&d, 2.0);
        assert!(r.equivalent);
        assert_eq!(r.se_pp, 0.0);
        assert!(r.power_warning.is_none());
        // but a constant shift outside the margin must NOT be equivalent
        let d2 = vec![3.0f64; 160];
        assert!(!tost_paired(&d2, 2.0).equivalent);
    }

    #[test]
    fn tost_zero_variance_requires_adequate_sample() {
        let tiny = tost_paired(&[0.0, 0.0], 2.0);
        assert!(!tiny.equivalent);
        assert!(tiny.power_warning.is_some());

        let adequate = tost_paired(&vec![0.0; 160], 2.0);
        assert!(adequate.equivalent);
        assert!(adequate.power_warning.is_none());
    }

    #[test]
    fn tost_rejects_degraded_model() {
        let mut d = vec![0.0f64; 1000];
        for item in d.iter_mut().take(100) {
            *item = -100.0;
        } // -10 p.p.
        let r = tost_paired(&d, 2.0);
        assert!(!r.equivalent);
        assert!(r.ci95_high_pp < -2.0);
    }
}
