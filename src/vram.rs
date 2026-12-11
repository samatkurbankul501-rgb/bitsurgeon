use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

use crate::gguf::Gguf;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum KvQuant {
    F32,
    F16,
    BF16,
    Q8_0,
    Q4_0,
}

impl KvQuant {
    pub fn from_name(s: &str) -> Option<KvQuant> {
        Some(match s.to_ascii_lowercase().as_str() {
            "f32" => KvQuant::F32,
            "f16" => KvQuant::F16,
            "bf16" => KvQuant::BF16,
            "q8_0" => KvQuant::Q8_0,
            "q4_0" => KvQuant::Q4_0,
            _ => return None,
        })
    }
    pub fn bytes_per_elem(self) -> f64 {
        match self {
            KvQuant::F32 => 4.0,
            KvQuant::F16 | KvQuant::BF16 => 2.0,
            KvQuant::Q8_0 => 34.0 / 32.0,
            KvQuant::Q4_0 => 18.0 / 32.0,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            KvQuant::F32 => "f32",
            KvQuant::F16 => "f16",
            KvQuant::BF16 => "bf16",
            KvQuant::Q8_0 => "q8_0",
            KvQuant::Q4_0 => "q4_0",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelDims {
    pub arch: String,
    pub n_layers: u64,
    pub n_embd: u64,
    pub n_heads: u64,
    pub n_kv_heads: u64,
    pub head_dim: u64,
    pub n_ffn: u64,
    pub n_vocab: u64,
    pub swa_window: Option<u64>,
    pub swa_layers: Vec<bool>,
    pub full_attention_interval: Option<u64>,
    pub kv_layers: Vec<bool>,
    pub n_experts: Option<u64>,
}

impl ModelDims {
    pub fn from_gguf(g: &Gguf) -> Result<ModelDims> {
        let arch = g.arch().unwrap_or("unknown").to_string();
        let n_layers = g.arch_u64("block_count").unwrap_or(0);
        let n_embd = g.arch_u64("embedding_length").unwrap_or(0);
        let n_heads = g.arch_u64("attention.head_count").unwrap_or(0);
        let n_kv_heads = g.arch_u64("attention.head_count_kv").unwrap_or(n_heads);
        let head_dim = g
            .arch_u64("attention.key_length")
            .filter(|d| *d > 0)
            .unwrap_or_else(|| n_embd.checked_div(n_heads).unwrap_or(0));
        let n_ffn = g.arch_u64("feed_forward_length").unwrap_or(0);
        let n_vocab = g
            .arch_u64("vocab_size")
            .or_else(|| {
                g.tensors
                    .iter()
                    .find(|t| t.name == "token_embd.weight")
                    .map(|t| t.dims[1])
            })
            .unwrap_or(0);
        if n_layers == 0 || n_embd == 0 || head_dim == 0 {
            bail!("GGUF missing architecture dims (layers={}, embd={}, head_dim={}); cannot budget VRAM",
                n_layers, n_embd, head_dim);
        }
        let swa_window = g.swa_window();
        let swa_layers = g.swa_layers(n_layers);
        let full_attention_interval = g.arch_u64("full_attention_interval").filter(|&v| v > 0);
        let hybrid = full_attention_interval.is_some()
            || g.tensors.iter().any(|t| t.name.contains(".ssm_out."));
        let kv_layers = if hybrid {
            (0..n_layers)
                .map(|i| {
                    let k = format!("blk.{}.attn_k.weight", i);
                    let v = format!("blk.{}.attn_v.weight", i);
                    g.tensors.iter().any(|t| t.name == k) && g.tensors.iter().any(|t| t.name == v)
                })
                .collect()
        } else {
            vec![true; n_layers as usize]
        };
        let n_experts = g.arch_u64("expert_count").filter(|e| *e > 0);
        Ok(ModelDims {
            arch,
            n_layers,
            n_embd,
            n_heads,
            n_kv_heads,
            head_dim,
            n_ffn,
            n_vocab,
            swa_window,
            swa_layers,
            full_attention_interval,
            kv_layers,
            n_experts,
        })
    }

    /// KV cache bytes for a context length, honoring per-layer sliding windows.
    pub fn kv_bytes(&self, ctx: u64, kvq: KvQuant) -> u64 {
        let per_token_per_layer =
            2.0 * self.n_kv_heads as f64 * self.head_dim as f64 * kvq.bytes_per_elem();
        let mut total = 0.0;
        for (&has_kv, &is_swa) in self.kv_layers.iter().zip(&self.swa_layers) {
            if !has_kv {
                continue;
            }
            let tokens = if is_swa {
                ctx.min(self.swa_window.unwrap_or(ctx))
            } else {
                ctx
            };
            total += per_token_per_layer * tokens as f64;
        }
        total as u64
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VramPlan {
    pub limit_bytes: u64,
    pub kv_bytes: u64,
    pub compute_bytes: u64,
    pub driver_bytes: u64,
    pub weights_budget_bytes: u64,
    pub ctx: u64,
    pub kv_quant: KvQuant,
    pub compute_is_estimate: bool,
}

pub const MIB: u64 = 1024 * 1024;
pub const GIB: u64 = 1024 * MIB;

/// Compute-buffer heuristic (llama.cpp CUDA graph worst case). Labelled as estimate;
/// calibrate against llama-bench "CUDA0 compute buffer size" on the target box.
pub fn estimate_compute_bytes(d: &ModelDims, n_ubatch: u64, ctx: u64) -> u64 {
    let logits = n_ubatch as f64 * d.n_vocab as f64 * 4.0;
    let acts = n_ubatch as f64 * d.n_embd as f64 * 24.0;
    let mlp = n_ubatch as f64 * d.n_ffn as f64 * 8.0;
    let fa_ws = d.n_kv_heads as f64 * d.head_dim as f64 * ctx as f64 * 0.05;
    let total = logits + acts + mlp + fa_ws;
    (total as u64).clamp(256 * MIB, 6 * GIB)
}

/// Hardware probe: run stock llama-bench briefly and parse the REAL compute buffer
/// size from stderr, replacing the heuristic. Returns None if the line is absent.
pub fn probe_compute_bytes(
    bench: &std::path::Path,
    model: &std::path::Path,
    ubatch: u64,
    ctx: u64,
) -> Option<u64> {
    let parse = |s: &str| -> Option<u64> {
        let mut total = 0.0f64;
        let mut found = false;
        let mut rest = s;
        while let Some(pos) = rest.find("compute buffer size") {
            rest = &rest[pos..];
            if let Some(eq) = rest.find('=') {
                let tok: String = rest[eq + 1..].split_whitespace().take(1).collect();
                if let Ok(v) = tok.parse::<f64>() {
                    total += v;
                    found = true;
                }
            }
            rest = &rest[1..];
        }
        if found {
            Some((total * MIB as f64) as u64)
        } else {
            None
        }
    };
    let gpu = std::env::var("BS_PROBE_GPU").unwrap_or_else(|_| "1".into());
    let out = std::process::Command::new(bench)
        .env("CUDA_VISIBLE_DEVICES", &gpu)
        .arg("-m")
        .arg(model)
        .arg("-p")
        .arg("32")
        .arg("-n")
        .arg("0")
        .arg("-r")
        .arg("1")
        .arg("-ub")
        .arg(ubatch.to_string())
        .arg("-fa")
        .arg("on")
        .output()
        .ok()?;
    if let Some(v) = parse(&String::from_utf8_lossy(&out.stderr)) {
        return Some(v);
    }
    // llama-bench may not print buffer sizes; llama-cli prints them at load
    let cli = bench.with_file_name("llama-cli");
    let out = std::process::Command::new(cli)
        .env("CUDA_VISIBLE_DEVICES", &gpu)
        .arg("-m")
        .arg(model)
        .arg("-p")
        .arg("32")
        .arg("-n")
        .arg("0")
        .arg("-ngl")
        .arg("99")
        .arg("-fa")
        .arg("on")
        .arg("-c")
        .arg(ctx.to_string())
        .arg("-ub")
        .arg(ubatch.to_string())
        .arg("-v")
        .output()
        .ok()?;
    parse(&String::from_utf8_lossy(&out.stderr))
        .or_else(|| parse(&String::from_utf8_lossy(&out.stdout)))
}

pub fn plan_vram(
    d: &ModelDims,
    limit_bytes: u64,
    ctx: u64,
    kvq: KvQuant,
    n_ubatch: u64,
    driver_mib: u64,
    compute_override_mib: Option<u64>,
) -> Result<VramPlan> {
    let kv_bytes = d.kv_bytes(ctx, kvq);
    let (compute_bytes, compute_is_estimate) = match compute_override_mib {
        Some(m) => (m * MIB, false),
        None => (estimate_compute_bytes(d, n_ubatch, ctx), true),
    };
    let driver_bytes = driver_mib * MIB;
    let reserved = kv_bytes + compute_bytes + driver_bytes;
    if reserved >= limit_bytes {
        bail!("KV ({:.2} GiB) + compute ({:.2} GiB) + driver ({:.2} GiB) = {:.2} GiB already exceeds the {:.2} GiB limit; \
               reduce --ctx, switch --kv q8_0, or lower --ubatch",
            kv_bytes as f64 / GIB as f64, compute_bytes as f64 / GIB as f64,
            driver_bytes as f64 / GIB as f64, reserved as f64 / GIB as f64, limit_bytes as f64 / GIB as f64);
    }
    Ok(VramPlan {
        limit_bytes,
        kv_bytes,
        compute_bytes,
        driver_bytes,
        weights_budget_bytes: limit_bytes - reserved,
        ctx,
        kv_quant: kvq,
        compute_is_estimate,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn qwen32b() -> ModelDims {
        ModelDims {
            arch: "qwen3".into(),
            n_layers: 64,
            n_embd: 5120,
            n_heads: 40,
            n_kv_heads: 8,
            head_dim: 128,
            n_ffn: 27648,
            n_vocab: 152064,
            swa_window: None,
            swa_layers: vec![false; 64],
            full_attention_interval: None,
            kv_layers: vec![true; 64],
            n_experts: None,
        }
    }

    #[test]
    fn kv_32k_fp16_is_8gib() {
        let d = qwen32b();
        let kv = d.kv_bytes(32768, KvQuant::F16);
        assert!(
            (kv as f64 / GIB as f64 - 8.0).abs() < 0.01,
            "got {} GiB",
            kv as f64 / GIB as f64
        );
        let kv8 = d.kv_bytes(32768, KvQuant::Q8_0);
        assert!((kv8 as f64 / GIB as f64 - 4.25).abs() < 0.01);
    }

    #[test]
    fn t4_budget_matches_audit() {
        let d = qwen32b();
        // 15 GiB T4, 32K ctx, F16 KV: audit says ~5.15 GiB left for weights
        let p = plan_vram(&d, 15 * GIB, 32768, KvQuant::F16, 512, 400, Some(1536)).unwrap();
        let left = p.weights_budget_bytes as f64 / GIB as f64;
        assert!((left - 5.15).abs() < 0.2, "got {:.2}", left);
        // Q8_0 KV returns ~8.90 GiB
        let p8 = plan_vram(&d, 15 * GIB, 32768, KvQuant::Q8_0, 512, 400, Some(1536)).unwrap();
        let left8 = p8.weights_budget_bytes as f64 / GIB as f64;
        assert!((left8 - 8.90).abs() < 0.2, "got {:.2}", left8);
    }

    #[test]
    fn swa_caps_local_layers() {
        let mut d = qwen32b();
        d.swa_window = Some(4096);
        d.swa_layers = (0..64).map(|i| i % 6 != 5).collect(); // 5/6 local
        let kv = d.kv_bytes(32768, KvQuant::F16);
        let full = 64.0 * 2.0 * 8.0 * 128.0 * 2.0 * 32768.0;
        let capped = (54.0 * 4096.0 + 10.0 * 32768.0) * 2.0 * 8.0 * 128.0 * 2.0;
        assert!((kv as f64 - capped).abs() < 1.0);
        assert!((kv as f64 / full - 0.2617).abs() < 0.001); // 54/64 local @1/8 window + 10/64 full
    }

    #[test]
    fn hybrid_kv_counts_only_full_attention_layers() {
        let dims = ModelDims {
            arch: "qwen35".into(),
            n_layers: 8,
            n_embd: 5120,
            n_heads: 24,
            n_kv_heads: 4,
            head_dim: 256,
            n_ffn: 17408,
            n_vocab: 248320,
            swa_window: None,
            swa_layers: vec![false; 8],
            full_attention_interval: Some(4),
            kv_layers: vec![false, false, false, true, false, false, false, true],
            n_experts: None,
        };
        assert_eq!(
            dims.kv_bytes(32768, KvQuant::F16),
            2 * 2 * 4 * 256 * 2 * 32768
        );
    }

    #[test]
    fn impossible_budget_fails_loudly() {
        let d = qwen32b();
        assert!(plan_vram(&d, 8 * GIB, 32768, KvQuant::F16, 512, 400, None).is_err());
    }
}
