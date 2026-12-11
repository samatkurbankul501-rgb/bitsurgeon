use anyhow::{bail, ensure, Context, Result};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::io::{Seek, Write};
use std::path::Path;

use crate::gguf::{Gguf, TensorInfo, Value};
use crate::vram::ModelDims;

#[derive(Debug, Serialize)]
pub struct StripReport {
    pub source: String,
    pub output: String,
    pub arch: String,
    pub old_block_count: u64,
    pub new_block_count: u64,
    pub old_full_attention_layers: usize,
    pub new_full_attention_layers: usize,
    pub removed_tensors: usize,
    pub removed_payload_bytes: u64,
    pub remaining_tensors: usize,
    pub verified_tensor_hashes: usize,
}

#[derive(Debug, Clone, Copy)]
struct RawRange {
    index: usize,
    start: u64,
    end: u64,
}

impl RawRange {
    fn len(self) -> u64 {
        self.end - self.start
    }
}

fn block_index(name: &str) -> Option<u64> {
    let rest = name.strip_prefix("blk.")?;
    rest.split('.').next()?.parse().ok()
}

fn raw_ranges(g: &Gguf) -> Result<Vec<RawRange>> {
    let mut order: Vec<usize> = (0..g.tensors.len()).collect();
    order.sort_by_key(|&i| g.tensors[i].offset);
    let mut ranges = Vec::with_capacity(order.len());
    for (rank, &index) in order.iter().enumerate() {
        let start = g
            .data_start
            .checked_add(g.tensors[index].offset)
            .ok_or_else(|| {
                anyhow::anyhow!("tensor {}: absolute offset overflow", g.tensors[index].name)
            })?;
        let end = if rank + 1 < order.len() {
            g.data_start
                .checked_add(g.tensors[order[rank + 1]].offset)
                .ok_or_else(|| {
                    anyhow::anyhow!("tensor {}: next offset overflow", g.tensors[index].name)
                })?
        } else {
            g.mmap.len() as u64
        };
        ensure!(
            end >= start,
            "tensor {}: invalid raw range",
            g.tensors[index].name
        );
        ensure!(
            end <= g.mmap.len() as u64,
            "tensor {}: raw range exceeds file",
            g.tensors[index].name
        );
        ranges.push(RawRange { index, start, end });
    }
    Ok(ranges)
}

fn hash_range(g: &Gguf, range: RawRange) -> String {
    let mut h = Sha256::new();
    h.update(&g.mmap[range.start as usize..range.end as usize]);
    format!("{:x}", h.finalize())
}

fn write_u32(out: &mut File, value: u32) -> Result<()> {
    out.write_all(&value.to_le_bytes())?;
    Ok(())
}

fn write_u64(out: &mut File, value: u64) -> Result<()> {
    out.write_all(&value.to_le_bytes())?;
    Ok(())
}

fn write_string(out: &mut File, value: &str) -> Result<()> {
    write_u64(out, value.len() as u64)?;
    out.write_all(value.as_bytes())?;
    Ok(())
}

fn value_type(value: &Value) -> Result<u32> {
    Ok(match value {
        Value::U8(_) => 0,
        Value::I8(_) => 1,
        Value::U16(_) => 2,
        Value::I16(_) => 3,
        Value::U32(_) => 4,
        Value::I32(_) => 5,
        Value::F32(_) => 6,
        Value::Bool(_) => 7,
        Value::Str(_) => 8,
        Value::Array(_) => 9,
        Value::U64(_) => 10,
        Value::I64(_) => 11,
        Value::F64(_) => 12,
    })
}

fn element_type(value: &Value) -> Result<u32> {
    ensure!(
        !matches!(value, Value::Array(_)),
        "nested GGUF arrays are unsupported"
    );
    value_type(value)
}

fn write_value_payload(out: &mut File, value: &Value) -> Result<()> {
    match value {
        Value::U8(v) => out.write_all(&[*v])?,
        Value::I8(v) => out.write_all(&v.to_le_bytes())?,
        Value::U16(v) => out.write_all(&v.to_le_bytes())?,
        Value::I16(v) => out.write_all(&v.to_le_bytes())?,
        Value::U32(v) => write_u32(out, *v)?,
        Value::I32(v) => out.write_all(&v.to_le_bytes())?,
        Value::F32(v) => out.write_all(&v.to_le_bytes())?,
        Value::Bool(v) => out.write_all(&[u8::from(*v)])?,
        Value::Str(v) => write_string(out, v)?,
        Value::Array(values) => {
            let first = values
                .first()
                .ok_or_else(|| anyhow::anyhow!("cannot encode empty GGUF array"))?;
            let ty = element_type(first)?;
            ensure!(
                values.iter().all(|v| element_type(v).ok() == Some(ty)),
                "GGUF array has mixed element types"
            );
            write_u32(out, ty)?;
            write_u64(out, values.len() as u64)?;
            for value in values {
                write_value_payload(out, value)?;
            }
        }
        Value::U64(v) => write_u64(out, *v)?,
        Value::I64(v) => out.write_all(&v.to_le_bytes())?,
        Value::F64(v) => out.write_all(&v.to_le_bytes())?,
    }
    Ok(())
}

fn write_value(out: &mut File, value: &Value) -> Result<()> {
    write_u32(out, value_type(value)?)?;
    write_value_payload(out, value)
}

fn write_header(
    out: &mut File,
    metadata: &HashMap<String, Value>,
    tensors: &[TensorInfo],
    alignment: u64,
) -> Result<()> {
    out.write_all(b"GGUF")?;
    write_u32(out, 3)?;
    write_u64(out, tensors.len() as u64)?;
    write_u64(out, metadata.len() as u64)?;
    let keys: BTreeSet<&String> = metadata.keys().collect();
    for key in keys {
        write_string(out, key)?;
        write_value(out, &metadata[key])?;
    }
    for tensor in tensors {
        write_string(out, &tensor.name)?;
        write_u32(out, tensor.dims.len() as u32)?;
        for &dim in &tensor.dims {
            write_u64(out, dim)?;
        }
        write_u32(out, tensor.raw_type)?;
        write_u64(out, tensor.offset)?;
    }
    let pos = out.stream_position()?;
    let pad = (alignment - pos % alignment) % alignment;
    out.write_all(&vec![0u8; pad as usize])?;
    Ok(())
}

pub fn strip_mtp(source: &Path, output: &Path) -> Result<StripReport> {
    ensure!(source != output, "source and output must differ");
    let g = Gguf::open(source)?;
    let arch = g
        .arch()
        .ok_or_else(|| anyhow::anyhow!("GGUF missing general.architecture"))?
        .to_string();
    let block_count = g
        .arch_u64("block_count")
        .ok_or_else(|| anyhow::anyhow!("GGUF missing {}.block_count", arch))?;
    let mtp_layers = g
        .arch_u64("nextn_predict_layers")
        .or_else(|| g.arch_u64("mtp_predict_layers"))
        .or_else(|| g.arch_u64("mtp_layers"))
        .unwrap_or(0);
    ensure!(
        mtp_layers <= block_count,
        "MTP layer count exceeds block count"
    );
    let block_start = block_count - mtp_layers;
    let removed_indices: BTreeSet<usize> = g
        .tensors
        .iter()
        .enumerate()
        .filter(|(_, t)| {
            (mtp_layers > 0
                && block_index(&t.name).is_some_and(|i| i >= block_start && i < block_count))
                || t.name.starts_with("mtp.")
                || t.name.starts_with("nextn.")
                || t.name.contains(".nextn.")
                || t.name.contains(".mtp.")
        })
        .map(|(i, _)| i)
        .collect();
    ensure!(!removed_indices.is_empty(), "no MTP tensors found");
    ensure!(
        removed_indices.len() < g.tensors.len(),
        "strip would remove every tensor"
    );

    let ranges = raw_ranges(&g)?;
    let by_index: HashMap<usize, RawRange> = ranges.iter().map(|r| (r.index, *r)).collect();
    let remaining: Vec<usize> = ranges
        .iter()
        .map(|r| r.index)
        .filter(|i| !removed_indices.contains(i))
        .collect();
    let mut tensors: Vec<TensorInfo> = remaining.iter().map(|&i| g.tensors[i].clone()).collect();
    let mut layout = Vec::with_capacity(remaining.len());
    let mut cursor = 0u64;
    for (pos, &index) in remaining.iter().enumerate() {
        let pad = (g.alignment - cursor % g.alignment) % g.alignment;
        cursor = cursor
            .checked_add(pad)
            .ok_or_else(|| anyhow::anyhow!("output offset overflow"))?;
        ensure!(
            cursor.is_multiple_of(g.alignment),
            "internal alignment error"
        );
        let range = by_index[&index];
        tensors[pos].offset = cursor;
        layout.push((range, pad));
        cursor = cursor
            .checked_add(range.len())
            .ok_or_else(|| anyhow::anyhow!("output data size overflow"))?;
    }

    let mut metadata = g.metadata.clone();
    let mtp_prefixes = [format!("{}.nextn_", arch), format!("{}.mtp_", arch)];
    let remove_keys: Vec<String> = metadata
        .keys()
        .filter(|key| mtp_prefixes.iter().any(|prefix| key.starts_with(prefix)))
        .cloned()
        .collect();
    for key in remove_keys {
        metadata.remove(&key);
    }
    let new_block_count = block_count - mtp_layers;
    let block_key = format!("{}.block_count", arch);
    let new_count_value = match metadata.get(&block_key) {
        Some(Value::U32(_)) => {
            Value::U32(u32::try_from(new_block_count).context("block_count exceeds u32")?)
        }
        Some(Value::I32(_)) => {
            Value::I32(i32::try_from(new_block_count).context("block_count exceeds i32")?)
        }
        Some(Value::U64(_)) | None => Value::U64(new_block_count),
        Some(Value::I64(_)) => {
            Value::I64(i64::try_from(new_block_count).context("block_count exceeds i64")?)
        }
        Some(_) => bail!("unsupported {}.block_count metadata type", arch),
    };
    metadata.insert(block_key, new_count_value);

    let mut out = File::create(output).context("create stripped GGUF")?;
    write_header(&mut out, &metadata, &tensors, g.alignment)?;
    for (range, pad) in layout {
        out.write_all(&vec![0u8; pad as usize])?;
        out.write_all(&g.mmap[range.start as usize..range.end as usize])?;
    }
    out.flush()?;
    drop(out);

    let stripped = Gguf::open(output)?;
    ensure!(
        stripped.arch_u64("block_count") == Some(new_block_count),
        "stripped block_count mismatch"
    );
    ensure!(
        stripped.mtp_tensors().is_empty(),
        "stripped GGUF still contains MTP tensors"
    );
    ensure!(
        !metadata
            .keys()
            .any(|key| mtp_prefixes.iter().any(|prefix| key.starts_with(prefix))),
        "stripped metadata still contains MTP keys"
    );
    let old_dims = ModelDims::from_gguf(&g)?;
    let new_dims = ModelDims::from_gguf(&stripped)?;
    let old_full = old_dims.kv_layers.iter().filter(|&&x| x).count();
    let new_full = new_dims.kv_layers.iter().filter(|&&x| x).count();
    let removed_blocks: BTreeSet<u64> = removed_indices
        .iter()
        .filter_map(|&i| block_index(&g.tensors[i].name))
        .collect();
    let removed_full = removed_blocks
        .iter()
        .filter(|&&i| old_dims.kv_layers.get(i as usize).copied().unwrap_or(false))
        .count();
    ensure!(
        new_full == old_full - removed_full,
        "stripped full-attention layer count mismatch"
    );
    let output_names: BTreeSet<&str> = stripped.tensors.iter().map(|t| t.name.as_str()).collect();
    let expected_names: BTreeSet<&str> = remaining
        .iter()
        .map(|&i| g.tensors[i].name.as_str())
        .collect();
    ensure!(
        output_names == expected_names,
        "stripped tensor set mismatch"
    );
    let removed_payload_bytes: u64 = removed_indices
        .iter()
        .map(|&i| g.tensors[i].stored_bytes)
        .sum();
    ensure!(
        g.total_bytes()? - stripped.total_bytes()? == removed_payload_bytes,
        "stripped payload delta mismatch"
    );
    let out_ranges = raw_ranges(&stripped)?;
    let out_by_name: HashMap<&str, RawRange> = out_ranges
        .iter()
        .map(|r| (stripped.tensors[r.index].name.as_str(), *r))
        .collect();
    let mut verified = 0;
    for &index in &remaining {
        let name = g.tensors[index].name.as_str();
        let src_range = by_index[&index];
        let dst_range = out_by_name[name];
        ensure!(
            src_range.len() == dst_range.len(),
            "tensor {}: raw range length changed",
            name
        );
        ensure!(
            hash_range(&g, src_range) == hash_range(&stripped, dst_range),
            "tensor {}: raw SHA mismatch",
            name
        );
        verified += 1;
    }

    Ok(StripReport {
        source: source.display().to_string(),
        output: output.display().to_string(),
        arch,
        old_block_count: block_count,
        new_block_count,
        old_full_attention_layers: old_full,
        new_full_attention_layers: new_full,
        removed_tensors: removed_indices.len(),
        removed_payload_bytes,
        remaining_tensors: remaining.len(),
        verified_tensor_hashes: verified,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::testutil::{synthetic_gguf, write_temp};

    #[test]
    fn strip_dynamic_arch_and_preserve_tokenizer() {
        let bytes = synthetic_gguf(
            &[
                ("blk.0.attn_q.weight", vec![256, 256], 8),
                ("blk.1.attn_q.weight", vec![256, 256], 8),
                ("blk.2.attn_q.weight", vec![256, 256], 8),
                ("blk.2.nextn.eh_proj.weight", vec![256, 256], 8),
                ("nextn.extra.weight", vec![256, 256], 8),
            ],
            &[
                ("foo.block_count", 3),
                ("foo.nextn_predict_layers", 1),
                ("foo.nextn_extra", 7),
                ("foo.embedding_length", 256),
                ("foo.attention.head_count", 1),
                ("foo.attention.key_length", 256),
                ("tokenizer.keep", 9),
            ],
            "foo",
        );
        let src = write_temp(&bytes, "strip-src");
        let dst = write_temp(&[], "strip-dst");
        let report = strip_mtp(&src, &dst).unwrap();
        let g = Gguf::open(&dst).unwrap();
        assert_eq!(report.old_block_count, 3);
        assert_eq!(report.new_block_count, 2);
        assert_eq!(report.removed_tensors, 3);
        assert_eq!(report.verified_tensor_hashes, 2);
        assert_eq!(g.arch_u64("block_count"), Some(2));
        assert_eq!(g.arch_u64("nextn_predict_layers"), None);
        assert_eq!(g.arch_u64("nextn_extra"), None);
        assert_eq!(g.arch_u64("tokenizer.keep"), None);
        assert_eq!(g.meta_u64("tokenizer.keep"), Some(9));
        assert!(g.mtp_tensors().is_empty());
        std::fs::remove_file(&src).ok();
        std::fs::remove_file(&dst).ok();
    }

    #[test]
    fn strip_preserves_custom_type_raw_bytes() {
        use crate::gguf::testutil::Writer;
        let mut w = Writer::new();
        w.buf.extend_from_slice(b"GGUF");
        w.u32(3);
        w.u64(3);
        w.u64(8);
        w.kv_str("general.architecture", "foo");
        w.kv_u32("foo.block_count", 2);
        w.kv_u64("foo.nextn_predict_layers", 1);
        w.kv_u64("foo.embedding_length", 256);
        w.kv_u64("foo.attention.head_count", 1);
        w.kv_u64("foo.attention.key_length", 256);
        w.kv_array_u32("tokenizer.keep_array", &[1, 2, 3]);
        w.kv_array_str("tokenizer.keep_strings", &["a", "b"]);
        w.tensor("custom.weight", &[256, 256], 143, 0);
        w.tensor("blk.1.attn_q.weight", &[256, 256], 8, 1024);
        w.tensor("blk.1.nextn.eh_proj.weight", &[256, 256], 8, 1024 + 69632);
        while !w.buf.len().is_multiple_of(32) {
            w.buf.push(0);
        }
        w.buf.resize(w.buf.len() + 1024 + 69632 + 69632, 0);
        let src = write_temp(&w.buf, "strip-custom-src");
        let dst = write_temp(&[], "strip-custom-dst");
        let report = strip_mtp(&src, &dst).unwrap();
        let g = Gguf::open(&dst).unwrap();
        assert_eq!(report.removed_tensors, 2);
        assert_eq!(report.removed_payload_bytes, 139264);
        assert_eq!(report.verified_tensor_hashes, 1);
        assert!(g.tensors[0].quant.is_none());
        assert_eq!(g.tensors[0].stored_bytes, 1024);
        assert!(
            matches!(g.meta("foo.block_count"), Some(Value::U32(1))),
            "{:?}",
            g.meta("foo.block_count")
        );
        assert_eq!(
            g.meta("tokenizer.keep_array")
                .and_then(Value::as_array)
                .map(|a| a.len()),
            Some(3)
        );
        assert_eq!(
            g.meta("tokenizer.keep_strings")
                .and_then(Value::as_array)
                .map(|a| a.len()),
            Some(2)
        );
        std::fs::remove_file(&src).ok();
        std::fs::remove_file(&dst).ok();
    }

    #[test]
    fn strip_without_mtp_fails() {
        let bytes = synthetic_gguf(
            &[("blk.0.attn_q.weight", vec![256, 256], 8)],
            &[("foo.block_count", 1)],
            "foo",
        );
        let src = write_temp(&bytes, "strip-no-mtp");
        let dst = write_temp(&[], "strip-no-mtp-out");
        assert!(strip_mtp(&src, &dst).is_err());
        std::fs::remove_file(&src).ok();
        std::fs::remove_file(&dst).ok();
    }
}
