use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use bitsurgeon::gguf::Gguf;
use bitsurgeon::quant::{Backend, Quant};
use bitsurgeon::recipe::{make_recipe, sha256_file, write_recipe, write_tensor_type_file};
use bitsurgeon::solver::{build_groups, default_ceiling, solve_mckp, Profile, ScoreFile};
use bitsurgeon::vram::{plan_vram, KvQuant, ModelDims, GIB, MIB};

#[derive(Parser)]
#[command(
    name = "bitsurgeon",
    version,
    about = "Per-layer mixed-precision GGUF compiler under a real VRAM budget"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
#[allow(clippy::large_enum_variant)]
enum Cmd {
    /// Inspect a GGUF: dims, divisibility, protected tensors, real VRAM budget
    Preflight {
        gguf: PathBuf,
        #[arg(long, default_value_t = 15.0)]
        vram_gib: f64,
        #[arg(long, default_value_t = 8192)]
        ctx: u64,
        #[arg(long, default_value = "f16")]
        kv: String,
        #[arg(long, default_value = "cuda")]
        backend: String,
        #[arg(long, default_value_t = 512)]
        ubatch: u64,
        #[arg(long, default_value_t = 400)]
        driver_mib: u64,
        #[arg(long)]
        compute_mib: Option<u64>,
        #[arg(long, default_value_t = false)]
        probe_vram: bool,
        #[arg(long)]
        llama_bench: Option<PathBuf>,
        #[arg(long)]
        json: Option<PathBuf>,
    },
    /// Solve the log-headroom MCKP from fdiag scores and emit recipe.yaml + tensor-type-file
    Solve {
        gguf: PathBuf,
        #[arg(long)]
        scores: PathBuf,
        #[arg(long, default_value_t = 15.0)]
        vram_gib: f64,
        #[arg(long, default_value_t = 8192)]
        ctx: u64,
        #[arg(long, default_value = "q8_0")]
        kv: String,
        #[arg(long, default_value = "cuda")]
        backend: String,
        #[arg(long, default_value = "quality")]
        profile: String,
        #[arg(long)]
        ceiling: Option<f64>,
        #[arg(long)]
        source_sha256: Option<String>,
        #[arg(long, default_value_t = 512)]
        ubatch: u64,
        #[arg(long, default_value_t = 400)]
        driver_mib: u64,
        #[arg(long)]
        compute_mib: Option<u64>,
        #[arg(long, default_value = "recipe.yaml")]
        out: PathBuf,
        #[arg(long, default_value = "tensor-types.txt")]
        tensor_types: PathBuf,
        #[arg(long, default_value = "llama.cpp>=b12177 (ggml>=1.0.0)")]
        engine: String,
        #[arg(long, default_value_t = false)]
        no_imatrix: bool,
        #[arg(long)]
        calib_fit: Option<PathBuf>,
        #[arg(long, default_value = "iq3_s")]
        embedding_floor: String,
        #[arg(long, default_value = "q6_k")]
        output_floor: String,
        #[arg(long)]
        hw_profile: Option<String>,
        #[arg(long, default_value_t = false)]
        probe_vram: bool,
        #[arg(long)]
        llama_bench: Option<PathBuf>,
    },
    /// Run stock llama-quantize with the recipe's tensor-type-file, then verify every tensor
    Export {
        source: PathBuf,
        #[arg(long)]
        recipe: PathBuf,
        #[arg(long)]
        llama_quantize: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        imatrix: Option<PathBuf>,
        #[arg(long, default_value_t = 16)]
        threads: u32,
        #[arg(long, default_value = "q8_0")]
        base_ftype: String,
    },
    /// Remove a complete MTP/nextn block without re-quantizing tensor bytes
    StripMtp {
        source: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Certify paired base/quant tool-call outcomes: whether-to-call, which-tool, JSON-valid
    Certify {
        #[arg(long)]
        pairs: PathBuf,
        #[arg(long, default_value_t = 2.0)]
        margin_pp: f64,
        #[arg(long)]
        out: Option<PathBuf>,
    },
}

fn parse_backend(s: &str) -> Result<Backend> {
    Backend::from_name(s)
        .with_context(|| format!("unknown backend '{}' (cuda|metal|vulkan|cpu|arm)", s))
}
fn parse_kv(s: &str) -> Result<KvQuant> {
    KvQuant::from_name(s)
        .with_context(|| format!("unknown KV quant '{}' (f32|f16|bf16|q8_0|q4_0)", s))
}
fn parse_profile(s: &str) -> Result<Profile> {
    Ok(match s {
        "quality" => Profile::Quality,
        "speed" => Profile::Speed,
        "long-ctx" | "longctx" => Profile::LongCtx,
        _ => bail!("unknown profile '{}' (quality|speed|long-ctx)", s),
    })
}

fn preflight(
    g: &Gguf,
    dims: &ModelDims,
    plan: &bitsurgeon::vram::VramPlan,
    backend: Backend,
) -> Result<()> {
    let total = g.total_bytes()?;
    let linear: Vec<_> = g.tensors.iter().filter(|t| t.is_linear()).collect();
    let linear_numel: u64 = linear.iter().map(|t| t.numel()).sum();
    println!("== BitSurgeon preflight ==");
    println!(
        "arch: {}  layers: {}  embd: {}  heads: {}/{} (kv)  head_dim: {}  ffn: {}  vocab: {}",
        dims.arch,
        dims.n_layers,
        dims.n_embd,
        dims.n_heads,
        dims.n_kv_heads,
        dims.head_dim,
        dims.n_ffn,
        dims.n_vocab
    );
    if let Some(w) = dims.swa_window {
        let n_local = dims.swa_layers.iter().filter(|x| **x).count();
        println!("SWA: window {} on {}/{} layers", w, n_local, dims.n_layers);
    }
    if let Some(interval) = dims.full_attention_interval {
        let full = dims.kv_layers.iter().filter(|&&x| x).count();
        println!(
            "Hybrid attention: full KV on {}/{} layers (interval {})",
            full, dims.n_layers, interval
        );
    }
    if let Some(e) = dims.n_experts {
        println!(
            "MoE: {} experts (3D expert tensors are single allocation units)",
            e
        );
    }
    println!(
        "tensors: {} ({} linear, {:.2}B params in linear)",
        g.tensors.len(),
        linear.len(),
        linear_numel as f64 / 1e9
    );
    println!(
        "source size: {:.2} GiB  ({:.2} bpw linear)",
        total as f64 / GIB as f64,
        if linear_numel > 0 {
            total as f64 * 8.0 / linear_numel as f64
        } else {
            0.0
        }
    );
    let unsupported: Vec<_> = g.tensors.iter().filter(|t| t.quant.is_none()).collect();
    if !unsupported.is_empty() {
        let bytes: u64 = unsupported.iter().map(|t| t.bytes()).sum();
        println!(
            "WARN: {} tensors use unsupported custom GGUF types ({:.2} GiB stored); stock re-quantization is unavailable",
            unsupported.len(),
            bytes as f64 / GIB as f64
        );
    }
    println!();
    println!(
        "VRAM budget @ {:.2} GiB limit, ctx {}, KV {}:",
        plan.limit_bytes as f64 / GIB as f64,
        plan.ctx,
        plan.kv_quant.name()
    );
    println!(
        "  KV cache:      {:>8.2} GiB",
        plan.kv_bytes as f64 / GIB as f64
    );
    println!(
        "  compute buf:   {:>8.2} GiB{}",
        plan.compute_bytes as f64 / GIB as f64,
        if plan.compute_is_estimate {
            "  (ESTIMATE — calibrate with llama-bench)"
        } else {
            ""
        }
    );
    println!(
        "  driver:        {:>8.2} GiB",
        plan.driver_bytes as f64 / GIB as f64
    );
    println!(
        "  weights left:  {:>8.2} GiB  -> {:.2} bpw linear ceiling",
        plan.weights_budget_bytes as f64 / GIB as f64,
        plan.weights_budget_bytes as f64 * 8.0 / linear_numel.max(1) as f64
    );
    println!();
    let protected: Vec<_> = g.tensors.iter().filter(|t| t.is_protected()).collect();
    println!("protected ({}):", protected.len());
    for t in &protected {
        println!(
            "  {}  {:?}  {:.1} MiB",
            t.name,
            t.dims,
            t.bytes() as f64 / MIB as f64
        );
    }
    let mtp = g.mtp_tensors();
    if !mtp.is_empty() {
        let mtp_bytes: u64 = mtp.iter().map(|t| t.bytes()).sum();
        println!(
            "MTP head: {} tensors, {:.2} GiB — detach candidate for sub-4-bit recipes",
            mtp.len(),
            mtp_bytes as f64 / GIB as f64
        );
    }
    let mut fallback_warnings = 0;
    let mut menu_hist: BTreeMap<String, usize> = BTreeMap::new();
    for t in &linear {
        let menu: Vec<Quant> = Quant::ALL
            .iter()
            .copied()
            .filter(|q| q.compatible(t.ne0()) && !backend.kernel_penalty(*q).is_infinite())
            .collect();
        *menu_hist.entry(format!("{}", menu.len())).or_default() += 1;
        if let Some(cur) = t.quant {
            if !cur.compatible(t.ne0()) {
                if fallback_warnings < 5 {
                    println!("WARN: {} current {} incompatible with ne0={} — stock llama-quantize would silently fall back to {:?}",
                        t.name, cur, t.ne0(), cur.silent_fallback());
                }
                fallback_warnings += 1;
            }
        }
    }
    if fallback_warnings > 5 {
        println!("... {} more fallback warnings", fallback_warnings - 5);
    }
    println!(
        "compatible-menu sizes (formats per linear tensor): {:?}",
        menu_hist
    );
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Preflight {
            gguf,
            vram_gib,
            ctx,
            kv,
            backend,
            ubatch,
            driver_mib,
            compute_mib,
            probe_vram,
            llama_bench,
            json,
        } => {
            let g = Gguf::open(&gguf)?;
            let dims = ModelDims::from_gguf(&g)?;
            let backend = parse_backend(&backend)?;
            let kvq = parse_kv(&kv)?;
            let compute_mib = if probe_vram {
                let bench = llama_bench
                    .clone()
                    .unwrap_or_else(|| PathBuf::from("llama-bench"));
                match bitsurgeon::vram::probe_compute_bytes(&bench, &gguf, ubatch, ctx) {
                    Some(b) => {
                        println!(
                            "probe: compute buffer = {:.2} GiB (measured)",
                            b as f64 / GIB as f64
                        );
                        Some(b / MIB)
                    }
                    None => {
                        println!(
                            "probe: no compute-buffer line in llama-bench stderr; keeping estimate"
                        );
                        compute_mib
                    }
                }
            } else {
                compute_mib
            };
            let plan = plan_vram(
                &dims,
                (vram_gib * GIB as f64) as u64,
                ctx,
                kvq,
                ubatch,
                driver_mib,
                compute_mib,
            )?;
            preflight(&g, &dims, &plan, backend)?;
            if let Some(p) = json {
                let out = serde_json::json!({
                    "dims": dims, "vram": plan, "metadata": g.metadata,
                    "tensors": g.tensors.iter().map(|t| serde_json::json!({
                        "name": t.name, "dims": t.dims, "quant": t.quant.map(|q| q.name()),
                        "raw_type": t.raw_type, "supported_type": t.quant.is_some(),
                        "bytes": t.bytes(), "linear": t.is_linear(), "protected": t.is_protected(),
                        "mtp": g.is_mtp_tensor(t),
                        "menu": Quant::ALL.iter().filter(|q| q.compatible(t.ne0()) && !backend.kernel_penalty(**q).is_infinite())
                            .map(|q| q.name()).collect::<Vec<_>>(),
                    })).collect::<Vec<_>>(),
                    "mtp": g.mtp_tensors().iter().map(|t| serde_json::json!({
                        "name": t.name, "dims": t.dims, "raw_type": t.raw_type, "bytes": t.bytes(),
                    })).collect::<Vec<_>>(),
                });
                std::fs::write(&p, serde_json::to_string_pretty(&out)?)?;
                println!("JSON written: {}", p.display());
            }
        }
        Cmd::Solve {
            gguf,
            scores,
            vram_gib,
            ctx,
            kv,
            backend,
            profile,
            ceiling,
            source_sha256,
            ubatch,
            driver_mib,
            compute_mib,
            out,
            tensor_types,
            engine,
            no_imatrix,
            calib_fit,
            embedding_floor,
            output_floor,
            hw_profile,
            probe_vram,
            llama_bench,
        } => {
            let g = Gguf::open(&gguf)?;
            if g.tensors.iter().any(|t| t.quant.is_none()) {
                bail!("source contains unsupported custom GGUF tensor types; stock llama-quantize cannot re-quantize it");
            }
            let dims = ModelDims::from_gguf(&g)?;
            let backend = parse_backend(&backend)?;
            let profile = parse_profile(&profile)?;
            let hw = match &hw_profile {
                Some(s) => Some(bitsurgeon::quant::HwProfile::from_name(s).with_context(|| {
                    format!(
                        "unknown hw profile '{}' (cuda-batch|cuda-single|metal|cpu-ik|arm-kleidi)",
                        s
                    )
                })?),
                None => None,
            };
            let cal: Option<bitsurgeon::solver::Calibration> = match &calib_fit {
                Some(p) => Some(
                    serde_json::from_str(&std::fs::read_to_string(p)?)
                        .with_context(|| format!("parse calib-fit {}", p.display()))?,
                ),
                None => None,
            };
            let compute_mib = if probe_vram {
                let bench = llama_bench
                    .clone()
                    .unwrap_or_else(|| PathBuf::from("llama-bench"));
                match bitsurgeon::vram::probe_compute_bytes(&bench, &gguf, ubatch, ctx) {
                    Some(b) => {
                        println!(
                            "probe: compute buffer = {:.2} GiB (measured)",
                            b as f64 / GIB as f64
                        );
                        Some(b / MIB)
                    }
                    None => {
                        println!(
                            "probe: no compute-buffer line in llama-bench stderr; keeping estimate"
                        );
                        compute_mib
                    }
                }
            } else {
                compute_mib
            };
            let (ctx, kvq) = if profile == Profile::LongCtx {
                (ctx.max(32768), KvQuant::Q8_0)
            } else {
                (ctx, parse_kv(&kv)?)
            };
            let plan = plan_vram(
                &dims,
                (vram_gib * GIB as f64) as u64,
                ctx,
                kvq,
                ubatch,
                driver_mib,
                compute_mib,
            )?;
            let sf: ScoreFile = serde_json::from_str(&std::fs::read_to_string(&scores)?)
                .with_context(|| format!("parse scores {}", scores.display()))?;
            let embedding_floor = Quant::from_name(&embedding_floor)
                .with_context(|| format!("unknown embedding floor '{}'", embedding_floor))?;
            let output_floor = Quant::from_name(&output_floor)
                .with_context(|| format!("unknown output floor '{}'", output_floor))?;
            let ceiling = ceiling
                .or(sf.ceiling)
                .unwrap_or_else(|| default_ceiling(&sf.tensors));

            // tensors without scores keep their source format; their bytes are fixed overhead
            let scored_names: std::collections::HashSet<&str> =
                sf.tensors.iter().map(|t| t.name.as_str()).collect();
            let mut fixed_bytes = 0u64;
            let mut fixed_assign: Vec<(String, Quant)> = Vec::new();
            for t in &g.tensors {
                if scored_names.contains(t.name.as_str()) {
                    continue;
                }
                // unscored linear weights: conservative Q8_0 regardless of source container format
                // (F16 source is packaging, not a quality decision); norms keep their format
                let q = if t.is_linear() {
                    if t.name.contains("ffn_gate_inp")
                        || t.name.contains("shexp")
                        || t.name.contains("ssm_out")
                    {
                        Quant::F32
                    } else {
                        Quant::Q8_0
                    }
                } else {
                    t.quant.unwrap_or(Quant::F32)
                };
                let bytes = q.bytes_for(t.numel());
                fixed_bytes += bytes;
                fixed_assign.push((t.name.clone(), q));
            }
            if fixed_bytes >= plan.weights_budget_bytes {
                bail!("unscored tensors alone need {:.2} GiB >= weights budget {:.2} GiB; score all linear tensors",
                    fixed_bytes as f64 / GIB as f64, plan.weights_budget_bytes as f64 / GIB as f64);
            }
            let solver_budget = plan.weights_budget_bytes - fixed_bytes;
            let groups = build_groups(
                &sf.tensors,
                ceiling,
                backend,
                profile,
                embedding_floor.bpw16(),
                !no_imatrix,
                output_floor.bpw16(),
                cal.as_ref(),
                hw,
            )?;
            let t0 = std::time::Instant::now();
            let res = solve_mckp(&groups, solver_budget)?;
            let dt = t0.elapsed();
            let mut assignment = res.assignment;
            assignment.extend(fixed_assign);
            assignment.sort_by(|a, b| a.0.cmp(&b.0));
            let total_bytes = res.total_bytes + fixed_bytes;
            let linear_numel: u64 = g
                .tensors
                .iter()
                .filter(|t| t.is_linear())
                .map(|t| t.numel())
                .sum();
            let profile_name = match profile {
                Profile::Quality => "quality",
                Profile::Speed => "speed",
                Profile::LongCtx => "long-ctx",
            };
            let mut recipe = make_recipe(
                &gguf,
                &dims.arch,
                backend,
                profile_name,
                ceiling,
                source_sha256.as_deref(),
                &plan,
                &assignment,
                total_bytes,
                linear_numel,
                res.total_b,
                res.granularity,
                &engine,
                embedding_floor.name(),
                output_floor.name(),
                calib_fit.as_ref().and_then(|p| p.to_str()),
                hw_profile.as_deref(),
            )?;
            recipe.vram.weights_budget_bytes = plan.weights_budget_bytes;
            write_recipe(&out, &recipe)?;
            let tt: BTreeMap<String, String> = recipe.tensors.clone();
            write_tensor_type_file(&tensor_types, &tt)?;
            println!("== BitSurgeon solve ==");
            println!(
                "profile: {}  backend: {:?}  ceiling: {:.6}",
                profile_name, backend, ceiling
            );
            println!(
                "DP: {} states, gran {} KiB, {:.1} ms",
                res.dp_states,
                res.granularity / 1024,
                dt.as_secs_f64() * 1000.0
            );
            println!(
                "weights: {:.2} GiB / {:.2} GiB budget  ({:.3} bpw linear)",
                total_bytes as f64 / GIB as f64,
                plan.weights_budget_bytes as f64 / GIB as f64,
                total_bytes as f64 * 8.0 / linear_numel.max(1) as f64
            );
            println!("total log-headroom: {:.6}", res.total_b);
            let mut hist: BTreeMap<&str, usize> = BTreeMap::new();
            for (_, q) in &assignment {
                *hist.entry(q.name()).or_default() += 1;
            }
            println!("format histogram: {:?}", hist);
            println!(
                "recipe: {}  tensor-types: {}",
                out.display(),
                tensor_types.display()
            );
        }
        Cmd::Export {
            source,
            recipe,
            llama_quantize,
            out,
            imatrix,
            threads,
            base_ftype,
        } => {
            let r: bitsurgeon::recipe::Recipe =
                serde_yaml::from_str(&std::fs::read_to_string(&recipe)?)?;
            let source_hash = sha256_file(&source)?;
            if !source_hash.eq_ignore_ascii_case(&r.source_sha256) {
                bail!(
                    "source SHA mismatch: recipe {}, actual {}",
                    r.source_sha256,
                    source_hash
                );
            }
            let source_g = Gguf::open(&source)?;
            if source_g.tensors.iter().any(|t| t.quant.is_none()) {
                bail!("source contains unsupported custom GGUF tensor types; stock llama-quantize cannot re-quantize it");
            }
            source_g.validate_data_bounds()?;
            let expected: BTreeSet<&str> = r.tensors.keys().map(String::as_str).collect();
            let source_names: BTreeSet<&str> =
                source_g.tensors.iter().map(|t| t.name.as_str()).collect();
            if expected != source_names {
                let missing: Vec<_> = source_names.difference(&expected).copied().collect();
                let extra: Vec<_> = expected.difference(&source_names).copied().collect();
                bail!(
                    "recipe tensor map mismatch: missing={:?} extra={:?}",
                    missing,
                    extra
                );
            }
            let mut expected_bytes = 0u64;
            for t in &source_g.tensors {
                let want = r.tensors.get(&t.name).expect("validated tensor map");
                let quant = Quant::from_name(want).ok_or_else(|| {
                    anyhow::anyhow!("unknown recipe format {} for {}", want, t.name)
                })?;
                expected_bytes = expected_bytes
                    .checked_add(quant.checked_bytes_for(t.numel()).ok_or_else(|| {
                        anyhow::anyhow!("invalid size for {} {}", t.name, quant.name())
                    })?)
                    .ok_or_else(|| anyhow::anyhow!("recipe byte total overflow"))?;
            }
            if expected_bytes != r.total_weight_bytes {
                println!(
                    "WARNING: recipe byte prediction {} differs from exact tensor bytes {}",
                    r.total_weight_bytes, expected_bytes
                );
            }
            let tt_path = recipe.with_file_name("tensor-types.txt");
            let tt_path = if tt_path.exists() {
                tt_path
            } else {
                // regenerate next to recipe from its tensor map
                let p = recipe.with_extension("tensor-types.txt");
                write_tensor_type_file(&p, &r.tensors)?;
                p
            };
            let mut cmd = std::process::Command::new(&llama_quantize);
            cmd.arg("--tensor-type-file").arg(&tt_path);
            if let Some(im) = &imatrix {
                cmd.arg("--imatrix").arg(im);
            }
            cmd.arg(&source)
                .arg(&out)
                .arg(&base_ftype)
                .arg(threads.to_string());
            println!("running: {:?}", cmd);
            let status = cmd.status().context("spawn llama-quantize")?;
            if !status.success() {
                bail!("llama-quantize exited with {}", status);
            }
            // verify: every source tensor must exist and carry exactly the recipe's format
            let g = Gguf::open(&out)?;
            g.validate_data_bounds()?;
            let mut deviations = Vec::new();
            let mut actual_bytes = 0u64;
            let mut actual_names = BTreeSet::new();
            for t in &g.tensors {
                if !actual_names.insert(t.name.as_str()) {
                    bail!("duplicate output tensor {}", t.name);
                }
                actual_bytes = actual_bytes
                    .checked_add(t.bytes())
                    .ok_or_else(|| anyhow::anyhow!("output tensor byte total overflow"))?;
                let want = r
                    .tensors
                    .get(&t.name)
                    .ok_or_else(|| anyhow::anyhow!("unexpected output tensor {}", t.name))?;
                let got = t
                    .quant
                    .map(|q| q.name().to_string())
                    .unwrap_or_else(|| format!("type{}", t.raw_type));
                if !got.eq_ignore_ascii_case(want) {
                    deviations.push(format!("{}: recipe {} -> actual {}", t.name, want, got));
                }
            }
            let missing: Vec<_> = expected.difference(&actual_names).copied().collect();
            if !missing.is_empty() {
                bail!("output is missing recipe tensors: {:?}", missing);
            }
            println!("== export verification ==");
            println!(
                "output: {}  {:.2} GiB (recipe predicted {:.2} GiB)",
                out.display(),
                actual_bytes as f64 / GIB as f64,
                r.total_weight_bytes as f64 / GIB as f64
            );
            if !deviations.is_empty() {
                println!("DEVIATIONS ({}):", deviations.len());
                for d in deviations.iter().take(20) {
                    println!("  {}", d);
                }
                bail!(
                    "stock llama-quantize deviated from the recipe — inspect divisibility/imatrix"
                );
            }
            if actual_bytes != expected_bytes {
                bail!(
                    "output tensor bytes {} differ from exact recipe bytes {}",
                    actual_bytes,
                    expected_bytes
                );
            }
            println!(
                "OK: all {} tensors honored byte-for-byte, no silent fallback",
                r.tensors.len()
            );
        }
        Cmd::StripMtp { source, out } => {
            let report = bitsurgeon::strip::strip_mtp(&source, &out)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::Certify {
            pairs,
            margin_pp,
            out,
        } => {
            #[derive(serde::Deserialize)]
            struct Outcome {
                called: bool,
                tool: Option<String>,
                json_ok: bool,
                #[serde(default)]
                ast_valid: Option<bool>,
            }
            #[derive(serde::Deserialize)]
            struct Pair {
                expect_call: bool,
                expect_tool: Option<String>,
                base: Outcome,
                quant: Outcome,
            }
            let ps: Vec<Pair> = serde_json::from_str(&std::fs::read_to_string(&pairs)?)?;
            let mut report = serde_json::Map::new();
            let mut metrics = vec![
                ("whether_to_call", 0usize, 0usize),
                ("which_tool", 1, 1),
                ("json_valid", 2, 2),
            ];
            if ps
                .iter()
                .any(|p| p.base.ast_valid.is_some() || p.quant.ast_valid.is_some())
            {
                metrics.push(("ast_valid", 3, 3));
            }
            for (name, filter, correct) in metrics {
                let mut b = Vec::new();
                let mut q = Vec::new();
                for p in &ps {
                    let include = match filter {
                        0 => true,
                        1 | 3 => p.expect_call,
                        _ => p.base.called && p.quant.called,
                    };
                    if !include {
                        continue;
                    }
                    let ok = |o: &Outcome| match correct {
                        0 => o.called == p.expect_call,
                        1 => o.tool.as_deref() == p.expect_tool.as_deref(),
                        2 => o.json_ok,
                        _ => o.ast_valid.unwrap_or(false),
                    };
                    b.push(ok(&p.base));
                    q.push(ok(&p.quant));
                }
                if b.len() < 2 {
                    continue;
                }
                let s = bitsurgeon::stats::certify(&b, &q, margin_pp);
                println!("== {} (n={}) ==", name, b.len());
                println!("  base {:.2}% -> quant {:.2}%  delta {:+.2} p.p.  churn {:.2}% (drops {}, leapfrogs {})",
                    s.counts.base_acc() * 100.0, s.counts.quant_acc() * 100.0, s.counts.delta_pp(),
                    s.counts.churn_pct(), s.counts.drops, s.counts.leapfrogs);
                println!(
                    "  McNemar exact p={:.4}  TOST +/-{:.1} p.p.: {}  CI95 [{:+.2}, {:+.2}]",
                    s.mcnemar_p,
                    margin_pp,
                    if s.tost.equivalent {
                        "EQUIVALENT"
                    } else {
                        "not proven"
                    },
                    s.tost.ci95_low_pp,
                    s.tost.ci95_high_pp
                );
                if let Some(w) = &s.tost.power_warning {
                    println!("  POWER: {}", w);
                }
                report.insert(name.into(), serde_json::to_value(&s)?);
            }
            if let Some(p) = out {
                std::fs::write(&p, serde_json::to_string_pretty(&report)?)?;
                println!("passport: {}", p.display());
            }
        }
    }
    Ok(())
}
