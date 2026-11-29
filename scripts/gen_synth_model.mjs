// Synthetic Qwen3-8B-shaped GGUF (header only, F16) + fdiag-like scores for pipeline smoke tests.
import fs from 'node:fs';
import path from 'node:path';

const outDir = process.argv[2] || 'testdata';
fs.mkdirSync(outDir, { recursive: true });
let seed = 0x5eed1234;
const rng = () => {
  seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
  return seed / 2 ** 32;
};

const L = 36, H = 4096, KV = 1024, FFN = 12288, V = 151936;
const tensors = [];
const push = (name, dims, ty) => tensors.push({ name, dims, ty });
push('token_embd.weight', [H, V], 1);
for (let i = 0; i < L; i++) {
  push(`blk.${i}.attn_norm.weight`, [H], 0);
  push(`blk.${i}.attn_q.weight`, [H, H], 1);
  push(`blk.${i}.attn_k.weight`, [H, KV], 1);
  push(`blk.${i}.attn_v.weight`, [H, KV], 1);
  push(`blk.${i}.attn_output.weight`, [H, H], 1);
  push(`blk.${i}.ffn_norm.weight`, [H], 0);
  push(`blk.${i}.ffn_gate.weight`, [H, FFN], 1);
  push(`blk.${i}.ffn_up.weight`, [H, FFN], 1);
  push(`blk.${i}.ffn_down.weight`, [FFN, H], 1);
}
push('output_norm.weight', [H], 0);
push('output.weight', [H, V], 1);

const buf = [];
const u32 = v => { const b = Buffer.alloc(4); b.writeUInt32LE(v); buf.push(b); };
const u64 = v => { const b = Buffer.alloc(8); b.writeBigUInt64LE(BigInt(v)); buf.push(b); };
const str = s => { u64(Buffer.byteLength(s)); buf.push(Buffer.from(s, 'utf8')); };
const kvU64 = (k, v) => { str(k); u32(10); u64(v); };
const kvStr = (k, v) => { str(k); u32(8); str(v); };

buf.push(Buffer.from('GGUF'));
u32(3);
u64(tensors.length);
const kv = [
  ['qwen3.block_count', L], ['qwen3.embedding_length', H],
  ['qwen3.attention.head_count', 32], ['qwen3.attention.head_count_kv', 8],
  ['qwen3.attention.key_length', 128], ['qwen3.feed_forward_length', FFN],
  ['qwen3.vocab_size', V],
];
u64(kv.length + 1);
kvStr('general.architecture', 'qwen3');
for (const [k, v] of kv) kvU64(k, v);
let off = 0;
const blockBytes = { 0: [1, 4], 1: [1, 2] };
for (const t of tensors) {
  str(t.name); u32(t.dims.length);
  for (const d of t.dims) u64(d);
  u32(t.ty); u64(off);
  const numel = t.dims.reduce((a, b) => a * b, 1);
  const [n, b] = blockBytes[t.ty];
  off += numel / n * b;
}
let header = Buffer.concat(buf);
const pad = (32 - header.length % 32) % 32;
header = Buffer.concat([header, Buffer.alloc(pad)]);
fs.writeFileSync(path.join(outDir, 'qwen3-8b-synth.gguf'), header);

// fdiag-like proxy scores: damage = base(role, depth) * format_factor
const fmt = { q8_0: 0.0005, q6_k: 0.002, q5_k: 0.005, iq4_xs: 0.011, q4_k: 0.012, iq3_s: 0.03, q3_k: 0.035, iq2_xxs: 0.08, q2_k: 0.09 };
const roleBase = n => {
  if (n.includes('attn_v') || n.includes('ffn_down')) return 1.8;
  if (n.includes('attn_q') || n.includes('attn_k')) return 1.2;
  if (n.includes('token_embd') || n === 'output.weight') return 1.5;
  return 1.0;
};
const scores = { model: 'qwen3-8b-synth', ceiling: null, tensors: [] };
for (const t of tensors) {
  if (t.dims.length < 2) continue;
  const depth = t.name.startsWith('blk.') ? parseInt(t.name.split('.')[1]) : L;
  const depthF = 1 + 0.6 * Math.exp(-depth / 6) + 0.4 * Math.exp(-(L - depth) / 6);
  const base = roleBase(t.name) * depthF * 0.01;
  const s = {};
  for (const [f, fac] of Object.entries(fmt)) s[f] = +(base * fac * (0.9 + 0.2 * rng())).toFixed(8);
  scores.tensors.push({ name: t.name, numel: t.dims.reduce((a, b) => a * b, 1), ne0: t.dims[0], scores: s });
}
fs.writeFileSync(path.join(outDir, 'scores-synth.json'), JSON.stringify(scores, null, 1));
console.log(`synthetic GGUF: ${tensors.length} tensors, header ${(header.length / 1024).toFixed(0)} KiB; scores: ${scores.tensors.length} tensors`);