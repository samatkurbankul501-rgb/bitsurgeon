# Nanbeige 4.3 3B · BitSurgeon GGUF

[Download both GGUF files](https://huggingface.co/abooka8/Nanbeige4.3-3B-BitSurgeon-GGUF)

Two experimental mixed-precision quantizations of [Nanbeige 4.3 3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B), converted from the [upstream BF16 GGUF](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF). Both retain the original architecture, tokenizer and chat template. The weights were quantized without fine-tuning. The upstream license is Apache 2.0.

**Control V2** passed all eight short Hermes tasks in one run. **V3** uses BitSurgeon's allocation solver and tracked the BF16 token distribution more closely than Control V2 on both text samples. The small evaluation cannot establish a general winner.

## Results

| Model | File bytes | WikiText KL ↓ | Docs KL ↓ | WikiText PPL ↓ | Docs PPL ↓ | Hermes | Tool choice |
|---|---:|---:|---:|---:|---:|---:|---:|
| Upstream Q4_K_M | 2,793,675,360 | 0.077191 | 0.168504 | 30.52 | 10.89 | 7/8 | 10/10 |
| Control V2 | 2,793,282,368 | 0.078405 | 0.200058 | 30.31 | 11.76 | 8/8 | 10/10 |
| V3 | 2,793,257,792 | 0.076658 | 0.169849 | 31.16 | 12.58 | 7/8 | 10/10 |

Mean KL measures divergence from BF16. PPL is the mean reported by llama-perplexity in KL mode. The upstream model had the lowest PPL on the documentation sample. The small KL differences between V3 and upstream are within the reported uncertainty.

- Text evaluation used 64 WikiText chunks and 32 chunks of the llama.cpp server README, 512 tokens each. WikiText was also sampled for calibration. The documentation sample was separate.
- Hermes used eight Russian prompts, temperature 0, seed 42, max reasoning effort and a 1,536-token reasoning budget. On task 5 the correct inventory was 305. Control V2 returned 305, V3 returned 205 and upstream returned 233.
- Tool choice scored six simulated calls with arguments and four decisions to skip a call. This measures routing only. No external actions were executed.
- The three candidates ran on a Tesla V100 32 GB with two 65,536-token slots and Q8_0 KV cache. Actual memory requirements depend on the runtime and context length.

## Quantization

Control V2 follows the upstream precision layout with one value projection reduced from Q5_K to Q4_K to fit the byte budget. V3 estimates diagonal sensitivity directly from the BF16 GGUF using six 128-token calibration windows. It accumulates contributions from both passes through the 22 shared blocks separately, ignoring cross terms. This is an approximation. The custom profiling path evaluates all weights in 156 matrices with BitSurgeon's ggml_ffi, then runs the quality solver with Q6_K floors for embeddings and output.

| Model | Q4_K | Q5_K | Q6_K | Q8_0 | F32 |
|---|---:|---:|---:|---:|---:|
| Control V2 | 89 | 11 | 52 | 4 | 45 |
| V3 | 75 | 44 | 13 | 24 | 45 |

Both exports use the same importance matrix from a mix of WikiText, code, Russian text and synthetic tool examples. The solver's 512-token VRAM entry is a file-size budgeting device. Use the measured serving settings above for context planning. The exact tensor overrides anchor each tensor name so output.weight cannot also match attn_output.weight.

## Run locally

Use a llama.cpp build with Nanbeige loop support. The test build identified itself as 64812a72b. Start with a short context and increase it as memory permits.

```sh
hf download abooka8/Nanbeige4.3-3B-BitSurgeon-GGUF Nanbeige4.3-3B-BitSurgeon-Control-V2.gguf --local-dir .
llama-server -m Nanbeige4.3-3B-BitSurgeon-Control-V2.gguf -c 8192 -np 1 --host 127.0.0.1 --port 8080
```

## Artifact integrity

See [SHA256SUMS](./SHA256SUMS) and [upstream checksums](./upstream.sha256). To verify both downloaded files, run `sha256sum -c SHA256SUMS`. The [per-tensor sensitivity scores](./scores.json), [Hermes prompts](./prompts.txt), [V3 recipe](./recipe.yaml) and exact overrides for [Control V2](./control-v2.txt) and [V3](./v3.txt) accompany the results. Full training or evaluation corpora are not included.
