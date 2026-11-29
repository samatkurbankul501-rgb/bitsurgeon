use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

use crate::quant::{Backend, Quant};

/// Isolated per-tensor-format damage scores produced by the fdiag worker.
/// scores are fdiag-weighted quantization errors (proxy for isolated KLD contribution).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorScores {
    pub name: String,
    pub numel: u64,
    pub ne0: u64,
    pub scores: BTreeMap<String, f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScoreFile {
    pub model: String,
    #[serde(default)]
    pub ceiling: Option<f64>,
    pub tensors: Vec<TensorScores>,
}

#[derive(Debug, Clone)]
pub struct Choice {
    pub quant: Quant,
    pub bytes: u64,
    pub b: f64, // log-headroom weight
}

#[derive(Debug, Clone)]
pub struct Group {
    pub name: String,
    pub numel: u64,
    pub choices: Vec<Choice>, // sorted by bytes asc
    pub forced: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Profile {
    Quality,
    Speed,
    LongCtx,
}

/// a_i = s_i / c, clamped to [0, 1). b_i = -ln(1 - a_i).
/// NOTE (arXiv:2607.12266 caveat): the coverage model was validated on W4A4 NVFP4;
/// for GGUF weight-only we treat c as a calibratable hyperparameter and refine the
/// recipe against joint KLD on the search split (2-opt + auto-bump).
pub fn log_headroom(s: f64, c: f64) -> f64 {
    let a = (s / c).clamp(0.0, 0.999);
    -(-a).ln_1p() // -ln(1-a)
}

/// Fitted coverage calibration (scripts/calibrate_2opt.py). "linear" keeps b convex in S
/// (a = alpha_t*S/c clamped); "exponential" is the ablation where b = alpha_t*S/s0 (linear).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Calibration {
    pub c: f64,
    #[serde(default)]
    pub s0: Option<f64>,
    #[serde(default = "default_generator")]
    pub generator: String,
    #[serde(default)]
    pub alpha_by_tier: BTreeMap<String, f64>,
    #[serde(default)]
    pub alpha_by_format: BTreeMap<String, f64>,
}

fn default_generator() -> String {
    "linear".into()
}

pub fn tier_of(name: &str) -> &'static str {
    if name.contains("token_embd") || name == "output.weight" {
        "embd"
    } else if name.contains("attn_q") {
        "attn_q"
    } else if name.contains("attn_k") {
        "attn_k"
    } else if name.contains("attn_v") {
        "attn_v"
    } else if name.contains("attn_output") {
        "attn_o"
    } else if name.contains("ffn_gate") {
        "ffn_gate"
    } else if name.contains("ffn_up") {
        "ffn_up"
    } else if name.contains("ffn_down") {
        "ffn_down"
    } else {
        "other"
    }
}

pub fn headroom_weight(
    s: f64,
    tier: &str,
    fmt: &str,
    cal: Option<&Calibration>,
    fallback_c: f64,
) -> f64 {
    match cal {
        Some(k) => {
            let alpha = k.alpha_by_tier.get(tier).copied().unwrap_or(1.0)
                * k.alpha_by_format.get(fmt).copied().unwrap_or(1.0);
            if k.generator == "exponential" {
                alpha * s / k.s0.unwrap_or(k.c)
            } else {
                let a = (alpha * s / k.c).clamp(0.0, 0.999);
                -(-a).ln_1p()
            }
        }
        None => log_headroom(s, fallback_c),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn build_groups(
    tensors: &[TensorScores],
    ceiling: f64,
    backend: Backend,
    profile: Profile,
    min_bpw16_high: u64, // embeddings/output floor (Q6_K = 105)
    allow_imatrix: bool,
    output_floor_bpw16: u64,
    cal: Option<&Calibration>,
    hw: Option<crate::quant::HwProfile>,
) -> Result<Vec<Group>> {
    if ceiling <= 0.0 {
        bail!("ceiling must be > 0");
    }
    let mut groups = Vec::new();
    for t in tensors {
        let protected_full = t.name.contains("ffn_gate_inp")
            || t.name.contains("shexp")
            || t.name.contains("ssm_out")
            || t.name.contains("ssm_conv1d");
        let protected_high = t.name.ends_with("token_embd.weight") || t.name == "output.weight";
        let mut choices = Vec::new();
        if protected_full {
            let q = Quant::F16;
            let bytes = q.checked_bytes_for(t.numel).ok_or_else(|| {
                anyhow::anyhow!(
                    "tensor {}: invalid size {} for {}",
                    t.name,
                    t.numel,
                    q.name()
                )
            })?;
            choices.push(Choice {
                quant: q,
                bytes,
                b: 0.0,
            });
            groups.push(Group {
                name: t.name.clone(),
                numel: t.numel,
                choices,
                forced: true,
            });
            continue;
        }
        for (fname, &s) in &t.scores {
            let Some(q) = Quant::from_name(fname) else {
                continue;
            };
            if !q.compatible(t.ne0) {
                continue;
            }
            if q.needs_imatrix() && !allow_imatrix {
                continue;
            }
            let pen = backend.kernel_penalty(q);
            if pen.is_infinite() {
                continue;
            }
            if let Some(h) = hw {
                if !h.allows(q) {
                    continue;
                }
            }
            if profile == Profile::Speed
                && (pen > 1.25 || (q.name().starts_with("IQ") && q.bpw16() < 64))
            {
                continue;
            }
            let floor = if t.name == "output.weight" {
                output_floor_bpw16
            } else {
                min_bpw16_high
            };
            if protected_high && q.bpw16() < floor {
                continue;
            }
            if !(s.is_finite() && s >= 0.0) {
                continue;
            }
            let bytes = q.checked_bytes_for(t.numel).ok_or_else(|| {
                anyhow::anyhow!(
                    "tensor {}: invalid size {} for {}",
                    t.name,
                    t.numel,
                    q.name()
                )
            })?;
            choices.push(Choice {
                quant: q,
                bytes,
                b: headroom_weight(s, tier_of(&t.name), &q.name().to_lowercase(), cal, ceiling),
            });
        }
        if choices.is_empty() {
            // nothing compatible: keep F16 (always legal) so the model stays loadable
            let q = Quant::F16;
            let bytes = q.checked_bytes_for(t.numel).ok_or_else(|| {
                anyhow::anyhow!(
                    "tensor {}: invalid size {} for {}",
                    t.name,
                    t.numel,
                    q.name()
                )
            })?;
            choices.push(Choice {
                quant: q,
                bytes,
                b: 0.0,
            });
        }
        choices.sort_by_key(|c| c.bytes);
        choices.dedup_by(|a, b| a.bytes == b.bytes && a.b >= b.b);
        groups.push(Group {
            name: t.name.clone(),
            numel: t.numel,
            choices,
            forced: false,
        });
    }
    Ok(groups)
}

pub struct SolveResult {
    pub assignment: Vec<(String, Quant)>,
    pub total_bytes: u64,
    pub total_b: f64,
    pub granularity: u64,
    pub dp_states: u64,
}

/// Exact integer MCKP DP on a byte grid, then exact-byte greedy repair of the slack.
pub fn solve_mckp(groups: &[Group], budget_bytes: u64) -> Result<SolveResult> {
    let min_total: u64 = groups.iter().map(|g| g.choices[0].bytes).sum();
    if min_total > budget_bytes {
        bail!("budget {:.2} GiB < minimum legal recipe {:.2} GiB (protected tensors + lowest formats); \
               raise VRAM limit, drop ctx, or detach MTP",
            budget_bytes as f64 / crate::vram::GIB as f64, min_total as f64 / crate::vram::GIB as f64);
    }
    // grid: keep states <= 32768 so 448 groups x 9 choices stays ~1e8 transitions.
    // CEIL weights: DP solutions are always byte-feasible; slack is reclaimed by upgrades below.
    let gran = (budget_bytes / 32768).max(1).next_power_of_two();
    let w_cap = (budget_bytes / gran) as usize;
    let ceil_w = |bytes: u64| bytes.div_ceil(gran) as usize;
    let n = groups.len();
    let inf = f64::INFINITY;
    let mut dp = vec![inf; w_cap + 1];
    dp[0] = 0.0;
    let mut back: Vec<Vec<u8>> = Vec::with_capacity(n);
    for g in groups {
        let mut ndp = vec![inf; w_cap + 1];
        let mut bp = vec![u8::MAX; w_cap + 1];
        for (j, &cost) in dp.iter().enumerate() {
            if !cost.is_finite() {
                continue;
            }
            for (ci, ch) in g.choices.iter().enumerate() {
                let w = ceil_w(ch.bytes);
                if j + w > w_cap {
                    continue;
                }
                let nc = cost + ch.b;
                if nc < ndp[j + w] {
                    ndp[j + w] = nc;
                    bp[j + w] = ci as u8;
                }
            }
        }
        dp = ndp;
        back.push(bp);
    }
    let mut best_j = 0;
    let mut best = inf;
    for (j, &c) in dp.iter().enumerate() {
        if c < best {
            best = c;
            best_j = j;
        }
    }
    if !best.is_finite() {
        bail!("DP found no feasible assignment");
    }
    let mut idx = vec![0usize; n];
    let mut j = best_j;
    for g in (0..n).rev() {
        let ci = back[g][j];
        if ci == u8::MAX {
            bail!("DP backtrace broken at group {}", g);
        }
        idx[g] = ci as usize;
        j -= ceil_w(groups[g].choices[ci as usize].bytes);
    }
    let mut assignment: Vec<(String, Quant)> = groups
        .iter()
        .zip(&idx)
        .map(|(g, &i)| (g.name.clone(), g.choices[i].quant))
        .collect();
    let mut total_bytes: u64 = groups
        .iter()
        .zip(&idx)
        .map(|(g, &i)| g.choices[i].bytes)
        .sum();
    let mut total_b: f64 = groups.iter().zip(&idx).map(|(g, &i)| g.choices[i].b).sum();

    // exact-byte repair: floor-grid left slack; buy quality upgrades with the remainder
    loop {
        let leftover = budget_bytes.saturating_sub(total_bytes);
        if leftover == 0 {
            break;
        }
        let mut best_gain = 0.0f64;
        let mut best_t = usize::MAX;
        let mut best_ci = 0usize;
        for (t, g) in groups.iter().enumerate() {
            let cur = &g.choices[idx[t]];
            for (ci, ch) in g.choices.iter().enumerate() {
                if ch.bytes <= cur.bytes || ch.b >= cur.b {
                    continue;
                }
                let db = ch.bytes - cur.bytes;
                if db > leftover {
                    continue;
                }
                let gain = (cur.b - ch.b) / db as f64;
                if gain > best_gain {
                    best_gain = gain;
                    best_t = t;
                    best_ci = ci;
                }
            }
        }
        if best_t == usize::MAX {
            break;
        }
        let g = &groups[best_t];
        total_bytes += g.choices[best_ci].bytes - g.choices[idx[best_t]].bytes;
        total_b += g.choices[best_ci].b - g.choices[idx[best_t]].b;
        idx[best_t] = best_ci;
        assignment[best_t].1 = g.choices[best_ci].quant;
    }
    if total_bytes > budget_bytes {
        bail!("internal: repair exceeded budget");
    }
    Ok(SolveResult {
        assignment,
        total_bytes,
        total_b,
        granularity: gran,
        dp_states: w_cap as u64,
    })
}

/// Default ceiling: worst isolated score consumes ~95% of headroom.
pub fn default_ceiling(tensors: &[TensorScores]) -> f64 {
    let max_s = tensors
        .iter()
        .flat_map(|t| t.scores.values().copied())
        .fold(0.0f64, f64::max);
    (max_s / 0.95).max(1e-12)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk(name: &str, numel: u64, ne0: u64, scores: &[(&str, f64)]) -> TensorScores {
        TensorScores {
            name: name.into(),
            numel,
            ne0,
            scores: scores.iter().map(|(k, v)| (k.to_string(), *v)).collect(),
        }
    }

    #[test]
    fn moe_expert_tiers_are_not_default() {
        assert_eq!(tier_of("blk.0.ffn_gate_exps.weight"), "ffn_gate");
        assert_eq!(tier_of("blk.0.ffn_up_exps.weight"), "ffn_up");
        assert_eq!(tier_of("blk.0.ffn_down_exps.weight"), "ffn_down");
        assert_eq!(tier_of("blk.0.ffn_gate_inp.weight"), "ffn_gate");
        assert_eq!(tier_of("token_embd.weight"), "embd");
        assert_eq!(tier_of("output.weight"), "embd");
    }

    #[test]
    fn headroom_identity() {
        // f(S) = c(1 - prod(1-a_i))  <=>  sum b_i = -ln(1 - f(S)/c)
        let c = 1.0;
        let a = [0.015, 0.03, 0.045];
        let f = c * (1.0 - a.iter().map(|x| 1.0 - x).product::<f64>());
        let sum_b: f64 = a.iter().map(|&x| log_headroom(x * c, c)).sum();
        let target = -(1.0 - f / c).ln();
        assert!(
            (sum_b - target).abs() < 1e-12,
            "sum_b={} target={} diff={}",
            sum_b,
            target,
            sum_b - target
        );
    }

    #[test]
    fn additive_overestimate_reproduced() {
        // 48 layers @ ~3% isolated damage: naive sum vs coverage model
        let a: Vec<f64> = (0..48).map(|i| 0.015 + 0.03 * (i as f64 / 47.0)).collect();
        let naive: f64 = a.iter().sum();
        let true_f = 1.0 - a.iter().map(|x| 1.0 - x).product::<f64>();
        let over = naive / true_f - 1.0;
        assert!(
            over > 0.85 && over < 1.0,
            "overestimate {:.1}%",
            over * 100.0
        );
    }

    #[test]
    fn dp_beats_greedy_and_respects_budget() {
        // two tensors, tight budget where greedy-by-ratio fails
        let tensors = vec![
            mk(
                "a",
                256 * 1024,
                256,
                &[("q8_0", 0.001), ("q4_k", 0.01), ("q2_k", 0.09)],
            ),
            mk(
                "b",
                256 * 1024,
                256,
                &[("q8_0", 0.002), ("q4_k", 0.05), ("q2_k", 0.06)],
            ),
        ];
        let c = default_ceiling(&tensors);
        let groups = build_groups(
            &tensors,
            c,
            Backend::Cuda,
            Profile::Quality,
            105,
            true,
            105,
            None,
            None,
        )
        .unwrap();
        let budget = Quant::Q4_K.bytes_for(256 * 1024) + Quant::Q8_0.bytes_for(256 * 1024);
        let r = solve_mckp(&groups, budget).unwrap();
        assert!(r.total_bytes <= budget);
        // optimal: a=q4_k (cheap damage), b=q8_0 (expensive damage) — not a=q8_0
        let am = r.assignment.iter().find(|(n, _)| n == "a").unwrap().1;
        let bm = r.assignment.iter().find(|(n, _)| n == "b").unwrap().1;
        assert_eq!(am, Quant::Q4_K);
        assert_eq!(bm, Quant::Q8_0);
    }

    #[test]
    fn dp_matches_brute_force() {
        let tensors = vec![
            mk(
                "t0",
                256 * 64,
                256,
                &[
                    ("q8_0", 0.001),
                    ("q5_k", 0.004),
                    ("q4_k", 0.01),
                    ("q3_k", 0.03),
                    ("q2_k", 0.08),
                ],
            ),
            mk(
                "t1",
                256 * 64,
                256,
                &[
                    ("q8_0", 0.002),
                    ("q5_k", 0.003),
                    ("q4_k", 0.02),
                    ("q3_k", 0.05),
                    ("q2_k", 0.07),
                ],
            ),
            mk(
                "t2",
                256 * 64,
                256,
                &[
                    ("q8_0", 0.001),
                    ("q5_k", 0.006),
                    ("q4_k", 0.009),
                    ("q3_k", 0.04),
                    ("q2_k", 0.09),
                ],
            ),
        ];
        let c = default_ceiling(&tensors);
        let groups = build_groups(
            &tensors,
            c,
            Backend::Cuda,
            Profile::Quality,
            105,
            true,
            105,
            None,
            None,
        )
        .unwrap();
        for budget in [16128u64, 18000, 22000, 30000, 45000] {
            let r = solve_mckp(&groups, budget).unwrap();
            // brute force
            let mut best = f64::INFINITY;
            for i in 0..groups[0].choices.len() {
                for j in 0..groups[1].choices.len() {
                    for k in 0..groups[2].choices.len() {
                        let bytes = groups[0].choices[i].bytes
                            + groups[1].choices[j].bytes
                            + groups[2].choices[k].bytes;
                        if bytes > budget {
                            continue;
                        }
                        let b = groups[0].choices[i].b
                            + groups[1].choices[j].b
                            + groups[2].choices[k].b;
                        if b < best {
                            best = b;
                        }
                    }
                }
            }
            assert!(
                r.total_b <= best + 1e-9,
                "budget {}: dp {} > brute {}",
                budget,
                r.total_b,
                best
            );
            assert!(r.total_bytes <= budget);
        }
    }

    #[test]
    fn divisibility_excluded_and_protected_forced() {
        let tensors = vec![
            mk(
                "blk.0.attn_q.weight",
                4096 * 4096,
                4096,
                &[("q4_k", 0.01), ("q2_k", 0.05)],
            ),
            mk(
                "output.weight",
                4096 * 151936,
                151936,
                &[
                    ("q4_k", 0.01),
                    ("q2_k", 0.05),
                    ("q6_k", 0.002),
                    ("q8_0", 0.001),
                ],
            ),
            mk(
                "blk.0.ffn_gate_inp.weight",
                128 * 4096,
                4096,
                &[("q4_k", 0.01)],
            ),
        ];
        let c = default_ceiling(&tensors);
        let groups = build_groups(
            &tensors,
            c,
            Backend::Cuda,
            Profile::Quality,
            105,
            true,
            105,
            None,
            None,
        )
        .unwrap();
        // output.weight ne0=151936 not /256: K-quants excluded, only q8_0 (and >=Q6_K floor)
        let out = groups.iter().find(|g| g.name == "output.weight").unwrap();
        assert!(out
            .choices
            .iter()
            .all(|ch| ch.quant != Quant::Q4_K && ch.quant != Quant::Q2_K));
        assert!(out.choices.iter().all(|ch| ch.quant.bpw16() >= 105));
        let router = groups
            .iter()
            .find(|g| g.name.contains("ffn_gate_inp"))
            .unwrap();
        assert!(router.forced);
        assert_eq!(router.choices[0].quant, Quant::F16);
    }

    #[test]
    fn kleidi_speed_profile_drops_iquants() {
        let tensors = vec![mk(
            "t",
            256 * 256,
            256,
            &[("iq3_s", 0.001), ("q4_0", 0.01), ("q8_0", 0.0005)],
        )];
        let c = default_ceiling(&tensors);
        let gq = build_groups(
            &tensors,
            c,
            Backend::ArmKleidi,
            Profile::Quality,
            105,
            true,
            105,
            None,
            None,
        )
        .unwrap();
        assert!(gq[0].choices.iter().all(|ch| ch.quant != Quant::IQ3_S));
        let gs = build_groups(
            &tensors,
            c,
            Backend::Cuda,
            Profile::Speed,
            105,
            true,
            105,
            None,
            None,
        )
        .unwrap();
        assert!(gs[0].choices.iter().all(|ch| ch.quant != Quant::IQ3_S));
    }

    #[test]
    fn infeasible_budget_errors() {
        let tensors = vec![mk(
            "blk.0.ffn_gate_inp.weight",
            256 * 256,
            256,
            &[("q4_k", 0.01)],
        )];
        let c = default_ceiling(&tensors);
        let groups = build_groups(
            &tensors,
            c,
            Backend::Cuda,
            Profile::Quality,
            105,
            true,
            105,
            None,
            None,
        )
        .unwrap();
        assert!(solve_mckp(&groups, 1024).is_err());
    }
}
