use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;

use crate::quant::{Backend, Quant};
use crate::vram::VramPlan;

fn default_embedding_floor() -> String {
    "iq3_s".into()
}
fn default_output_floor() -> String {
    "q6_k".into()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Recipe {
    pub version: u32,
    pub source_gguf: String,
    pub source_sha256: String,
    pub arch: String,
    pub backend: String,
    pub profile: String,
    pub ceiling: f64,
    pub vram: VramPlan,
    pub total_weight_bytes: u64,
    pub linear_bpw: f64,
    pub total_log_headroom: f64,
    pub dp_granularity_bytes: u64,
    pub tensors: BTreeMap<String, String>,
    pub launch_flags: Vec<String>,
    pub engine: String,
    #[serde(default = "default_embedding_floor")]
    pub embedding_floor: String,
    #[serde(default = "default_output_floor")]
    pub output_floor: String,
    #[serde(default)]
    pub calib_fit: Option<String>,
    #[serde(default)]
    pub hw_profile: Option<String>,
    pub caveats: Vec<String>,
}

pub fn sha256_file(path: &Path) -> Result<String> {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    let mut f = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

pub fn write_tensor_type_file(path: &Path, tensors: &BTreeMap<String, String>) -> Result<()> {
    let mut f = std::fs::File::create(path)?;
    for (name, q) in tensors {
        // exact-name regex: escape dots so stock llama-quantize matches only this tensor
        let escaped = name.replace('.', "\\.");
        writeln!(f, "{}={}", escaped, q.to_ascii_lowercase())?;
    }
    Ok(())
}

pub fn write_recipe(path: &Path, recipe: &Recipe) -> Result<()> {
    let yaml = serde_yaml::to_string(recipe)?;
    std::fs::write(path, yaml)?;
    Ok(())
}

pub fn default_launch_flags(kv: &str) -> Vec<String> {
    // ggml 1.0: -fit on/off controls auto-fitting; -fitt only sets its target margin.
    vec![
        "-fa".into(),
        "on".into(),
        "-fit".into(),
        "off".into(),
        "-ctk".into(),
        kv.into(),
        "-ctv".into(),
        kv.into(),
        "-lm".into(),
        "mmap".into(),
    ]
}

#[allow(clippy::too_many_arguments)]
pub fn make_recipe(
    source: &Path,
    arch: &str,
    backend: Backend,
    profile: &str,
    ceiling: f64,
    source_sha256: Option<&str>,
    plan: &VramPlan,
    assignment: &[(String, Quant)],
    total_weight_bytes: u64,
    linear_numel: u64,
    total_b: f64,
    gran: u64,
    engine: &str,
    embedding_floor: &str,
    output_floor: &str,
    calib_fit: Option<&str>,
    hw_profile: Option<&str>,
) -> Result<Recipe> {
    let tensors: BTreeMap<String, String> = assignment
        .iter()
        .map(|(n, q)| (n.clone(), q.name().to_string()))
        .collect();
    let linear_bpw = if linear_numel > 0 {
        total_weight_bytes as f64 * 8.0 / linear_numel as f64
    } else {
        0.0
    };
    Ok(Recipe {
        version: 1,
        source_gguf: source.display().to_string(),
        source_sha256: match source_sha256 {
            Some(value) => value.to_string(),
            None => sha256_file(source)?,
        },
        arch: arch.into(),
        backend: format!("{:?}", backend).to_lowercase(),
        profile: profile.into(),
        ceiling,
        vram: plan.clone(),
        total_weight_bytes,
        linear_bpw,
        total_log_headroom: total_b,
        dp_granularity_bytes: gran,
        tensors,
        launch_flags: default_launch_flags(plan.kv_quant.name()),
        engine: engine.into(),
        embedding_floor: embedding_floor.into(),
        output_floor: output_floor.into(),
        calib_fit: calib_fit.map(str::to_string),
        hw_profile: hw_profile.map(str::to_string),
        caveats: vec![
            "log-headroom coverage model calibrated on W4A4 (arXiv:2607.12266); GGUF weight-only use is an extrapolation — verify against joint KLD on the search split".into(),
            "compute buffer is a heuristic estimate; calibrate with llama-bench CUDA0 compute buffer size".into(),
            "IQ2/IQ1 formats require an importance matrix; stock llama-quantize bails without it".into(),
        ],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_known_vectors() {
        use sha2::{Digest, Sha256};
        let h = |b: &[u8]| format!("{:x}", Sha256::digest(b));
        assert_eq!(
            h(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            h(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            h(&vec![b'a'; 1_000_000]),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );
    }

    #[test]
    fn legacy_recipe_without_new_provenance_fields_deserializes() {
        let yaml = r#"
version: 1
source_gguf: model.gguf
source_sha256: abc
arch: qwen3
backend: cuda
profile: quality
ceiling: 1.0
vram:
  limit_bytes: 100
  kv_bytes: 10
  compute_bytes: 10
  driver_bytes: 10
  weights_budget_bytes: 70
  ctx: 8192
  kv_quant: Q8_0
  compute_is_estimate: true
total_weight_bytes: 60
linear_bpw: 4.0
total_log_headroom: 0.1
dp_granularity_bytes: 1024
tensors: {}
launch_flags: []
engine: llama.cpp
caveats: []
"#;
        let r: Recipe = serde_yaml::from_str(yaml).unwrap();
        assert_eq!(r.embedding_floor, "iq3_s");
        assert_eq!(r.output_floor, "q6_k");
        assert!(r.calib_fit.is_none());
        assert!(r.hw_profile.is_none());
    }

    #[test]
    fn tensor_type_file_escapes_dots() {
        let mut m = BTreeMap::new();
        m.insert("blk.0.attn_q.weight".to_string(), "Q4_K".to_string());
        let p = std::env::temp_dir().join(format!("bs_tt_{}.txt", std::process::id()));
        write_tensor_type_file(&p, &m).unwrap();
        let s = std::fs::read_to_string(&p).unwrap();
        assert_eq!(s.trim(), "blk\\.0\\.attn_q\\.weight=q4_k");
        std::fs::remove_file(&p).ok();
    }
}
