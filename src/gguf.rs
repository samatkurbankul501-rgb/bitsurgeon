use anyhow::{bail, Context, Result};
use memmap2::Mmap;
use serde::Serialize;
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use crate::quant::Quant;

#[derive(Debug, Clone, Serialize)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    U64(u64),
    I64(i64),
    F64(f64),
    Array(Vec<Value>),
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        Some(match self {
            Value::U8(v) => *v as u64,
            Value::I8(v) => *v as u64,
            Value::U16(v) => *v as u64,
            Value::I16(v) => *v as u64,
            Value::U32(v) => *v as u64,
            Value::I32(v) => *v as u64,
            Value::U64(v) => *v,
            Value::I64(v) => *v as u64,
            _ => return None,
        })
    }
    pub fn as_f64(&self) -> Option<f64> {
        Some(match self {
            Value::F32(v) => *v as f64,
            Value::F64(v) => *v,
            Value::U32(v) => *v as f64,
            Value::I32(v) => *v as f64,
            Value::U64(v) => *v as f64,
            Value::I64(v) => *v as f64,
            _ => return None,
        })
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Value::Array(a) => Some(a),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>, // dims[0] = ne0 = row length
    pub quant: Option<Quant>,
    pub raw_type: u32,
    pub offset: u64, // relative to data section
    pub stored_bytes: u64,
}

impl TensorInfo {
    pub fn checked_numel(&self) -> Option<u64> {
        self.dims
            .iter()
            .try_fold(1u64, |acc, &d| acc.checked_mul(d))
    }
    pub fn numel(&self) -> u64 {
        self.checked_numel().expect("tensor dimensions overflow")
    }
    pub fn ne0(&self) -> u64 {
        self.dims[0]
    }
    pub fn bytes(&self) -> u64 {
        self.stored_bytes
    }

    pub fn validate(&self, alignment: u64) -> Result<()> {
        if self.dims.contains(&0) {
            bail!("tensor {}: zero dimension", self.name);
        }
        let numel = self
            .checked_numel()
            .ok_or_else(|| anyhow::anyhow!("tensor {}: dimensions overflow", self.name))?;
        if numel == 0 || self.stored_bytes == 0 {
            bail!("tensor {}: empty data range", self.name);
        }
        if !self.offset.is_multiple_of(alignment) {
            bail!(
                "tensor {}: offset {} is not aligned to {}",
                self.name,
                self.offset,
                alignment
            );
        }
        self.offset
            .checked_add(self.stored_bytes)
            .ok_or_else(|| anyhow::anyhow!("tensor {}: data range overflow", self.name))?;
        Ok(())
    }
    /// 2D+ weight matrices that participate in bit allocation (excludes norms, biases, 1D).
    pub fn is_linear(&self) -> bool {
        self.dims.len() >= 2
            && !self.name.ends_with(".weight_norm")
            && !self.name.contains("norm")
            && !self.name.ends_with(".bias")
    }
    pub fn is_protected(&self) -> bool {
        let n = self.name.as_str();
        n.contains("ffn_gate_inp") // MoE router
            || n.contains("ffn_gate_shexp") || n.contains("ffn_up_shexp") || n.contains("ffn_down_shexp") // shared experts
            || n.contains("ssm_out") || n.contains("ssm_conv1d") // Mamba/SSM recurrent output
            || n.ends_with("token_embd.weight")
            || n == "output.weight" || n.ends_with(".output.weight")
    }
    pub fn is_mtp(&self) -> bool {
        let n = self.name.as_str();
        n.contains("nextn") || n.contains("mtp") || n.contains("eh_proj")
    }
}

pub struct Gguf {
    pub mmap: Mmap,
    pub version: u32,
    pub metadata: HashMap<String, Value>,
    pub tensors: Vec<TensorInfo>,
    pub data_start: u64,
    pub alignment: u64,
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if self
            .pos
            .checked_add(n)
            .is_none_or(|end| end > self.buf.len())
        {
            bail!("GGUF truncated at offset {} (need {} bytes)", self.pos, n);
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into()?))
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into()?))
    }
    fn i8(&mut self) -> Result<i8> {
        Ok(self.take(1)?[0] as i8)
    }
    fn i16(&mut self) -> Result<i16> {
        Ok(i16::from_le_bytes(self.take(2)?.try_into()?))
    }
    fn i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into()?))
    }
    fn i64(&mut self) -> Result<i64> {
        Ok(i64::from_le_bytes(self.take(8)?.try_into()?))
    }
    fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into()?))
    }
    fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into()?))
    }
    fn string(&mut self) -> Result<String> {
        let len = self.u64()? as usize;
        if len > 64 * 1024 * 1024 {
            bail!("implausible string length {}", len);
        }
        let bytes = self.take(len)?;
        String::from_utf8(bytes.to_vec()).context("GGUF string not UTF-8")
    }
    fn value(&mut self, ty: u32) -> Result<Value> {
        Ok(match ty {
            0 => Value::U8(self.u8()?),
            1 => Value::I8(self.i8()?),
            2 => Value::U16(self.u16()?),
            3 => Value::I16(self.i16()?),
            4 => Value::U32(self.u32()?),
            5 => Value::I32(self.i32()?),
            6 => Value::F32(self.f32()?),
            7 => Value::Bool(self.u8()? != 0),
            8 => Value::Str(self.string()?),
            9 => {
                let elem_ty = self.u32()?;
                let n = self.u64()? as usize;
                if n > 16 * 1024 * 1024 {
                    bail!("implausible array length {}", n);
                }
                let mut v = Vec::with_capacity(n.min(1024 * 1024));
                for _ in 0..n {
                    v.push(self.value(elem_ty)?);
                }
                Value::Array(v)
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(self.i64()?),
            12 => Value::F64(self.f64()?),
            _ => bail!("unknown GGUF value type {}", ty),
        })
    }
}

impl Gguf {
    pub fn open(path: &Path) -> Result<Gguf> {
        let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let mmap = unsafe { Mmap::map(&file)? };
        let mut r = Reader { buf: &mmap, pos: 0 };
        let magic = r.take(4)?;
        if magic != b"GGUF" {
            bail!("not a GGUF file (magic {:?})", magic);
        }
        let version = r.u32()?;
        if version != 3 {
            bail!("unsupported GGUF version {} (need v3)", version);
        }
        let tensor_count = r.u64()?;
        let kv_count = r.u64()?;
        if tensor_count > 1_000_000 || kv_count > 1_000_000 {
            bail!(
                "implausible counts: {} tensors, {} kv",
                tensor_count,
                kv_count
            );
        }
        let mut metadata = HashMap::new();
        for _ in 0..kv_count {
            let key = r.string()?;
            let ty = r.u32()?;
            let val = r.value(ty)?;
            metadata.insert(key, val);
        }
        let mut tensors = Vec::with_capacity(tensor_count as usize);
        for _ in 0..tensor_count {
            let name = r.string()?;
            let n_dims = r.u32()?;
            if n_dims == 0 || n_dims > 4 {
                bail!("tensor {}: bad n_dims {}", name, n_dims);
            }
            let mut dims = Vec::with_capacity(n_dims as usize);
            for _ in 0..n_dims {
                dims.push(r.u64()?);
            }
            let raw_type = r.u32()?;
            let offset = r.u64()?;
            tensors.push(TensorInfo {
                name,
                dims,
                quant: Quant::from_ggml_id(raw_type),
                raw_type,
                offset,
                stored_bytes: 0,
            });
        }
        let alignment = metadata
            .get("general.alignment")
            .and_then(|v| v.as_u64())
            .unwrap_or(32);
        if alignment == 0 || !alignment.is_power_of_two() {
            bail!("invalid GGUF alignment {}", alignment);
        }
        let pos = r.pos as u64;
        let data_start = pos
            .div_ceil(alignment)
            .checked_mul(alignment)
            .ok_or_else(|| anyhow::anyhow!("GGUF data start overflow"))?;
        if data_start > mmap.len() as u64 {
            bail!(
                "GGUF data start {} exceeds file size {}",
                data_start,
                mmap.len()
            );
        }
        let mut order: Vec<usize> = (0..tensors.len()).collect();
        order.sort_by_key(|&i| tensors[i].offset);
        for (rank, &idx) in order.iter().enumerate() {
            let start = tensors[idx].offset;
            let end = if rank + 1 < order.len() {
                tensors[order[rank + 1]].offset
            } else {
                mmap.len() as u64 - data_start
            };
            let range = end.checked_sub(start).ok_or_else(|| {
                anyhow::anyhow!("tensor {}: invalid data range", tensors[idx].name)
            })?;
            let stored_bytes = match tensors[idx].quant {
                Some(q) => q.checked_bytes_for(tensors[idx].numel()).ok_or_else(|| {
                    anyhow::anyhow!("tensor {}: invalid quantized size", tensors[idx].name)
                })?,
                None => range,
            };
            if stored_bytes > range {
                bail!(
                    "tensor {}: stored bytes {} exceed data range {}",
                    tensors[idx].name,
                    stored_bytes,
                    range
                );
            }
            tensors[idx].stored_bytes = stored_bytes;
        }
        for tensor in &tensors {
            tensor.validate(alignment)?;
        }
        Ok(Gguf {
            mmap,
            version,
            metadata,
            tensors,
            data_start,
            alignment,
        })
    }

    pub fn meta(&self, key: &str) -> Option<&Value> {
        self.metadata.get(key)
    }
    pub fn meta_u64(&self, key: &str) -> Option<u64> {
        self.metadata.get(key).and_then(|v| v.as_u64())
    }
    pub fn arch(&self) -> Option<&str> {
        self.metadata
            .get("general.architecture")
            .and_then(|v| v.as_str())
    }
    pub fn arch_key(&self, suffix: &str) -> Option<&Value> {
        let arch = self.arch()?;
        self.metadata.get(&format!("{}.{}", arch, suffix))
    }
    pub fn arch_u64(&self, suffix: &str) -> Option<u64> {
        self.arch_key(suffix).and_then(|v| v.as_u64())
    }

    pub fn mtp_block_start(&self) -> Option<u64> {
        let layers = self.arch_u64("block_count")?;
        let mtp_layers = self.arch_u64("nextn_predict_layers")?;
        if mtp_layers > 0 && mtp_layers <= layers {
            Some(layers - mtp_layers)
        } else {
            None
        }
    }

    pub fn is_mtp_tensor(&self, tensor: &TensorInfo) -> bool {
        tensor.is_mtp()
            || self
                .mtp_block_start()
                .is_some_and(|start| tensor.name.starts_with(&format!("blk.{}.", start)))
    }

    pub fn mtp_tensors(&self) -> Vec<&TensorInfo> {
        self.tensors
            .iter()
            .filter(|t| self.is_mtp_tensor(t))
            .collect()
    }

    pub fn total_bytes(&self) -> Result<u64> {
        self.tensors.iter().try_fold(0u64, |acc, t| {
            acc.checked_add(t.bytes())
                .ok_or_else(|| anyhow::anyhow!("GGUF tensor byte total overflow"))
        })
    }

    pub fn validate_data_bounds(&self) -> Result<()> {
        for t in &self.tensors {
            let end = self
                .data_start
                .checked_add(t.offset)
                .and_then(|x| x.checked_add(t.bytes()))
                .ok_or_else(|| anyhow::anyhow!("tensor {}: data range overflow", t.name))?;
            if end > self.mmap.len() as u64 {
                bail!(
                    "tensor {}: data range {}..{} exceeds file size {}",
                    t.name,
                    self.data_start + t.offset,
                    end,
                    self.mmap.len()
                );
            }
        }
        Ok(())
    }

    /// Per-layer sliding-window cap in tokens, if the architecture declares SWA.
    /// Reads <arch>.attention.sliding_window and optional per-layer pattern
    /// (string like "LLLG" or bool array); None = full attention on every layer.
    pub fn swa_window(&self) -> Option<u64> {
        self.arch_u64("attention.sliding_window").filter(|w| *w > 0)
    }

    /// Which layers are sliding-window (true) vs full (false). Pattern string:
    /// 'L'/'S'/'1' = local/SWA, 'F'/'G'/'0' = full/global; bool array used directly.
    pub fn swa_layers(&self, n_layers: u64) -> Vec<bool> {
        let Some(window) = self.swa_window() else {
            return vec![false; n_layers as usize];
        };
        let _ = window;
        match self.arch_key("attention.sliding_window_pattern") {
            Some(Value::Array(arr)) => {
                let mut v: Vec<bool> = arr.iter().map(|x| matches!(x, Value::Bool(true))).collect();
                v.resize(n_layers as usize, false);
                v
            }
            Some(Value::Str(s)) => {
                let chars: Vec<char> = s.chars().filter(|c| !c.is_whitespace()).collect();
                if chars.is_empty() {
                    return vec![true; n_layers as usize];
                }
                (0..n_layers as usize)
                    .map(|i| matches!(chars[i % chars.len()], 'L' | 'S' | '1' | 'l' | 's'))
                    .collect()
            }
            Some(Value::U64(v)) => {
                // integer pattern: every v-th layer is full (Gemma-style)
                let v = *v as usize;
                (0..n_layers as usize)
                    .map(|i| v == 0 || (i + 1) % v != 0)
                    .collect()
            }
            _ => vec![true; n_layers as usize],
        }
    }
}

#[cfg(test)]
pub(crate) mod testutil {
    use super::*;

    pub struct Writer {
        pub buf: Vec<u8>,
    }
    impl Writer {
        pub fn new() -> Writer {
            Writer { buf: Vec::new() }
        }
        pub fn u32(&mut self, v: u32) {
            self.buf.extend_from_slice(&v.to_le_bytes());
        }
        pub fn u64(&mut self, v: u64) {
            self.buf.extend_from_slice(&v.to_le_bytes());
        }
        pub fn str(&mut self, s: &str) {
            self.u64(s.len() as u64);
            self.buf.extend_from_slice(s.as_bytes());
        }
        pub fn kv_u32(&mut self, k: &str, v: u32) {
            self.str(k);
            self.u32(4);
            self.u32(v);
        }
        pub fn kv_u64(&mut self, k: &str, v: u64) {
            self.str(k);
            self.u32(10);
            self.u64(v);
        }
        pub fn kv_array_u32(&mut self, k: &str, values: &[u32]) {
            self.str(k);
            self.u32(9);
            self.u32(4);
            self.u64(values.len() as u64);
            for &v in values {
                self.u32(v);
            }
        }
        pub fn kv_array_str(&mut self, k: &str, values: &[&str]) {
            self.str(k);
            self.u32(9);
            self.u32(8);
            self.u64(values.len() as u64);
            for &v in values {
                self.str(v);
            }
        }
        pub fn kv_str(&mut self, k: &str, v: &str) {
            self.str(k);
            self.u32(8);
            self.str(v);
        }
        pub fn tensor(&mut self, name: &str, dims: &[u64], ty: u32, offset: u64) {
            self.str(name);
            self.u32(dims.len() as u32);
            for d in dims {
                self.u64(*d);
            }
            self.u32(ty);
            self.u64(offset);
        }
    }

    /// Build a minimal synthetic GGUF v3 in memory (header only + fake data section).
    pub fn synthetic_gguf(
        tensors: &[(&str, Vec<u64>, u32)],
        kv: &[(&str, u64)],
        arch: &str,
    ) -> Vec<u8> {
        let mut w = Writer::new();
        w.buf.extend_from_slice(b"GGUF");
        w.u32(3);
        w.u64(tensors.len() as u64);
        w.u64(kv.len() as u64 + 1);
        w.kv_str("general.architecture", arch);
        for (k, v) in kv {
            w.kv_u64(k, *v);
        }
        let mut off = 0u64;
        for (name, dims, ty) in tensors {
            w.tensor(name, dims, *ty, off);
            let numel: u64 = dims.iter().product();
            let q = Quant::from_ggml_id(*ty).unwrap();
            off += q.bytes_for(numel);
        }
        while !w.buf.len().is_multiple_of(32) {
            w.buf.push(0);
        }
        let data_len = off as usize;
        w.buf.resize(w.buf.len() + data_len, 0);
        w.buf
    }

    pub fn write_temp(bytes: &[u8], tag: &str) -> std::path::PathBuf {
        let p = std::env::temp_dir().join(format!("bs_test_{}_{}.gguf", tag, std::process::id()));
        std::fs::write(&p, bytes).unwrap();
        p
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use testutil::*;

    #[test]
    fn parse_synthetic() {
        let bytes = synthetic_gguf(
            &[
                ("token_embd.weight", vec![4096, 32000], 1),
                ("blk.0.attn_q.weight", vec![4096, 4096], 12),
                ("blk.0.attn_k.weight", vec![4096, 1024], 12),
                ("blk.0.ffn_gate.weight", vec![4096, 11008], 12),
                ("blk.0.attn_norm.weight", vec![4096], 0),
            ],
            &[
                ("llama.block_count", 32),
                ("llama.embedding_length", 4096),
                ("llama.attention.head_count", 32),
                ("llama.attention.head_count_kv", 8),
            ],
            "llama",
        );
        let p = write_temp(&bytes, "parse");
        let g = Gguf::open(&p).unwrap();
        assert_eq!(g.version, 3);
        assert_eq!(g.tensors.len(), 5);
        assert_eq!(g.arch(), Some("llama"));
        assert_eq!(g.arch_u64("block_count"), Some(32));
        assert_eq!(g.arch_u64("attention.head_count_kv"), Some(8));
        assert_eq!(g.tensors[1].ne0(), 4096);
        assert_eq!(g.tensors[1].quant, Some(Quant::Q4_K));
        assert!(g.tensors[0].is_protected());
        assert!(!g.tensors[4].is_linear());
        assert!(g.tensors[1].is_linear());
        assert_eq!(g.data_start % g.alignment, 0);
        std::fs::remove_file(&p).ok();
    }

    #[test]
    fn rejects_invalid_quantized_size() {
        let mut w = Writer::new();
        w.buf.extend_from_slice(b"GGUF");
        w.u32(3);
        w.u64(1);
        w.u64(1);
        w.kv_str("general.architecture", "llama");
        w.tensor("bad.weight", &[4095, 4095], 12, 0);
        while !w.buf.len().is_multiple_of(32) {
            w.buf.push(0);
        }
        let p = write_temp(&w.buf, "bad-size");
        assert!(Gguf::open(&p).is_err());
        std::fs::remove_file(&p).ok();
    }

    #[test]
    fn rejects_zero_alignment() {
        let bytes = synthetic_gguf(
            &[("blk.0.attn_q.weight", vec![256, 256], 8)],
            &[("general.alignment", 0)],
            "llama",
        );
        let p = write_temp(&bytes, "bad-align");
        assert!(Gguf::open(&p).is_err());
        std::fs::remove_file(&p).ok();
    }

    #[test]
    fn header_only_is_rejected() {
        let bytes = synthetic_gguf(&[("blk.0.attn_q.weight", vec![256, 256], 8)], &[], "llama");
        let p = write_temp(&bytes, "header-only");
        let header_len = Gguf::open(&p).unwrap().data_start as usize;
        std::fs::write(&p, &bytes[..header_len]).unwrap();
        assert!(Gguf::open(&p).is_err());
        std::fs::remove_file(&p).ok();
    }

    #[test]
    fn unknown_type_uses_stored_data_range() {
        let mut w = Writer::new();
        w.buf.extend_from_slice(b"GGUF");
        w.u32(3);
        w.u64(1);
        w.u64(1);
        w.kv_str("general.architecture", "qwen35");
        w.tensor("custom.weight", &[256, 256], 143, 0);
        while !w.buf.len().is_multiple_of(32) {
            w.buf.push(0);
        }
        w.buf.resize(w.buf.len() + 1024, 0);
        let p = write_temp(&w.buf, "unknown-type");
        let g = Gguf::open(&p).unwrap();
        assert!(g.tensors[0].quant.is_none());
        assert_eq!(g.tensors[0].stored_bytes, 1024);
        assert_eq!(g.total_bytes().unwrap(), 1024);
        std::fs::remove_file(&p).ok();
    }

    #[test]
    fn unknown_type_sorts_nonmonotonic_offsets() {
        let mut w = Writer::new();
        w.buf.extend_from_slice(b"GGUF");
        w.u32(3);
        w.u64(2);
        w.u64(1);
        w.kv_str("general.architecture", "qwen35");
        w.tensor("later.weight", &[256, 256], 143, 64);
        w.tensor("earlier.weight", &[256, 256], 143, 0);
        while !w.buf.len().is_multiple_of(32) {
            w.buf.push(0);
        }
        w.buf.resize(w.buf.len() + 128, 0);
        let p = write_temp(&w.buf, "nonmonotonic");
        let g = Gguf::open(&p).unwrap();
        assert_eq!(g.tensors[0].stored_bytes, 64);
        assert_eq!(g.tensors[1].stored_bytes, 64);
        assert_eq!(g.total_bytes().unwrap(), 128);
        std::fs::remove_file(&p).ok();
    }

    #[test]
    fn unknown_type_last_range_includes_alignment_padding() {
        let mut w = Writer::new();
        w.buf.extend_from_slice(b"GGUF");
        w.u32(3);
        w.u64(1);
        w.u64(1);
        w.kv_str("general.architecture", "qwen35");
        w.tensor("custom.weight", &[256, 256], 143, 0);
        while !w.buf.len().is_multiple_of(32) {
            w.buf.push(0);
        }
        w.buf.resize(w.buf.len() + 1024 + 64, 0);
        let p = write_temp(&w.buf, "last-padding");
        let g = Gguf::open(&p).unwrap();
        assert_eq!(g.tensors[0].stored_bytes, 1088);
        std::fs::remove_file(&p).ok();
    }

    #[test]
    fn mtp_inventory_includes_whole_nextn_block() {
        let bytes = synthetic_gguf(
            &[
                ("blk.4.attn_q.weight", vec![256, 256], 8),
                ("blk.4.nextn.eh_proj.weight", vec![256, 256], 8),
            ],
            &[
                ("qwen35.block_count", 5),
                ("qwen35.nextn_predict_layers", 1),
            ],
            "qwen35",
        );
        let p = write_temp(&bytes, "mtp-block");
        let g = Gguf::open(&p).unwrap();
        assert_eq!(g.mtp_block_start(), Some(4));
        assert_eq!(g.mtp_tensors().len(), 2);
        std::fs::remove_file(&p).ok();
    }

    #[test]
    fn swa_pattern() {
        let bytes = synthetic_gguf(&[("blk.0.attn_q.weight", vec![256, 256], 8)], &[], "gemma3");
        // append extra kv is complex; instead test swa_layers via direct metadata injection
        let p = write_temp(&bytes, "swa");
        let mut g = Gguf::open(&p).unwrap();
        g.metadata
            .insert("gemma3.attention.sliding_window".into(), Value::U64(512));
        g.metadata.insert(
            "gemma3.attention.sliding_window_pattern".into(),
            Value::Str("LLLG".into()),
        );
        let layers = g.swa_layers(6);
        assert_eq!(layers, vec![true, true, true, false, true, true]);
        std::fs::remove_file(&p).ok();
    }

    #[test]
    fn rejects_garbage() {
        let p = write_temp(b"NOTGGUF1234567890", "garbage");
        assert!(Gguf::open(&p).is_err());
        std::fs::remove_file(&p).ok();
    }
}
