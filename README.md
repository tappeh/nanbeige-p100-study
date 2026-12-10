# Nanbeige 3B on Tesla P100 (16 GB): engine, quantization, KV cache, and long-context study

I tested Nanbeige4.3-3B and Nanbeige4.1-3B at 128K and 256K context on a single 16 GB NVIDIA Tesla P100 (`sm_60`). The goal was to find out what fits in 16 GB of VRAM, which `llama.cpp` build and KV cache format run fastest on Pascal, whether `dflash2` speculative decoding or system RAM offload are viable, and how quality holds up across weight and KV quantizations.

The short version: **Nanbeige4.3-3B-Q4_K_M** (the official QAD + Online RL-QAT GGUF, 2.60 GiB) on a `sm_60`-tuned `llama.cpp` build is the clear standout. It ties `Q8_0` at 14/16 (87.5%) on the thinking eval, beats `Q6_K`, `Q5_K_M`, `IQ4_XS`, `IQ3_M`, `IQ3_S`, and `Nanbeige4.1-3B`, runs faster than every other `Nanbeige4.3-3B` quant, and fits 100% in 16 GB VRAM at both 128K (`q8_0/q8_0` KV) and 256K (`q4_0/q4_0` KV) while using under 1 GiB of host RAM.

> **Practical ceiling on Pascal:** On a P100, `Nanbeige4.3-3B` is best kept at 16K to 32K (where it hits 22 to 60 tok/s). To run `Nanbeige4.3-3B` fast at 128K to 256K, you'd want a Tensor-Core GPU (`sm_80+`, such as an RTX 3090, 4090, or 5090 with 100 to 300+ TFLOPS of FP16 Tensor Cores, 10x to 20x more prefill compute than a P100).

## Test machine

- **GPU:** NVIDIA Tesla P100 PCIe 16 GB (16,269 MiB usable, Pascal `sm_60`, 732 GB/s HBM2, no Tensor Cores, no `dp4a`, PCIe Gen2 x16)
- **CPU:** 12 vCPUs (x86-64, AVX2, FMA)
- **Memory:** 17 GiB system RAM, 11 GiB swap
- **OS and stack:** Ubuntu 26.04.1 LTS (Linux 7.0.0-44-generic), NVIDIA driver 580.196.07, CUDA 12.4.131
- **Test date:** December 10, 2026

## Quick Q&A

<details>
<summary>Which quant performed best on a 16 GB P100?</summary>

Official `Nanbeige4.3-3B-Q4_K_M` (2.60 GiB). Because it was trained with QAD + Online RL-QAT, it tied `Q8_0` at 14/16 (87.5%) in thinking mode, ran fastest across all 7 `Nanbeige4.3-3B` quants (46.2 tok/s at 4K, 22.2 at 32K, 8.9 at 105K), and fit 100% in VRAM at both 128K (`q8_0/q8_0` KV) and 256K (`q4_0/q4_0` KV).

</details>

<details>
<summary>Does 256K context actually fit in 16 GB VRAM without RAM offload?</summary>

Yes. `Nanbeige4.3-3B-Q4_K_M` with `q4_0/q4_0` KV and `-ub 512` used 15,579 MiB VRAM and 922 MiB host RAM, kept the same 14/16 (87.5%) thinking score, and passed needle retrieval (deepest tested run was 160K tokens on `IQ4_XS` at 6.3 tok/s, needle PASS).

</details>

<details>
<summary>Is offloading layers or KV cache to system RAM viable at 256K?</summary>

No. Moving even 4 of 44 layers to CPU (`-ngl 40`), offloading FFN layers (`-ot`), or placing KV in RAM (`-nkvo`) dropped decode speed by 6x to 37x (from 22.3 tok/s down to 0.6 to 3.6 tok/s).

</details>

<details>
<summary>How much faster is <code>Kmic-68/llama.cpp</code> (<code>p100-moe</code>) than upstream <code>llama.cpp</code>?</summary>

1.55x to 2.01x faster on `sm_60` across 0K to 32K prefill and decode. Compiling with extended `GGML_CUDA_FA_QUANTS` also unlocked fast `q8_0/q4_0` FlashAttention, which leaves ~2.4 to 3.1 GiB of VRAM free at 128K even with `Q8_0` or `Q6_K`.

</details>

<details>
<summary>Which KV cache formats run fast on Pascal?</summary>

`q8_0/q8_0`, `q8_0/q4_0`, and `q4_0/q4_0`. Every 5-bit KV format (`q5_0`, `q5_1`) lost roughly 20% prefill speed on `sm_60` because the Pascal FlashAttention fast paths specialize `q8_0` and `q4_0`.

</details>

<details>
<summary>Does <code>dflash2</code> speculative decoding speed up long-context generation?</summary>

No. It helped at 4K (45.3 to 59.5 tok/s at `n-max=2`), then slowed 32K and 105K decode by 20% to 34%. On `sm_60`, `ggml-cuda/fattn.cu` leaves the in-place quantized VEC kernel whenever `Q->ne[1] > 2`, dequantizing all 44 KV layers to FP16 on every verification step.

</details>

<details>
<summary>How did <code>Nanbeige4.1-3B</code> and 3-bit <code>IQ3</code> quants hold up?</summary>

Poorly. `IQ3_M` and `IQ3_S` dropped to 56.2% on the eval and decoded slower than `Q4_K_M` because the P100 lacks `dp4a`. `Nanbeige4.1-3B` generated tokens 2x to 3x faster, but ignored `enable_thinking=False`, spent 4.3x more tokens per answer, and scored half as well (43.8% vs 87.5%).

</details>

<details>
<summary>How long does a cold prefill take at long context?</summary>

Because Nanbeige4.3-3B executes 44 full-attention layers with no sliding window and the P100 has no Tensor Cores, cold prefill took ~6 seconds at 4K, ~84 seconds at 32K, ~11 minutes at 105K, and ~24.6 minutes at 160K. Follow-up turns reuse the cached prefix in slot 0.

</details>

## Summary of top configurations

| Profile | Model and quant | KV cache (`K/V`) | Peak VRAM | Peak RAM | 4K (`pp` / `tg`) | 32K (`pp` / `tg`) | Deep context (`pp` / `tg`) | Eval (no-think / think) |
| :--- | :--- | :---: | ---: | ---: | :---: | :---: | :---: | :---: |
| Best overall at 128K | `Nanbeige4.3-3B-Q4_K_M` | `q8_0 / q8_0` | 15,215 MiB | 965 MiB | 699 / 46.2 | 360 / 22.2 | 105K: 158 / 8.9 | 68.8% / 87.5% |
| 128K with ~3 GiB VRAM free | `Nanbeige4.3-3B-Q8_0` (or `Q6_K`) | `q8_0 / q4_0` | 13,847 MiB (13,167) | 997 MiB (1,082) | 717 / 38.7 (687 / 42.1) | 357 / 20.6 (354 / 21.3) | 105K (`Q6_K`): 159 / 9.0 | 68.8% / 87.5% (81.2% `Q6_K`) |
| Best overall at 256K (pure VRAM) | `Nanbeige4.3-3B-Q4_K_M` | `q4_0 / q4_0` | 15,579 MiB | 922 MiB | 615 / 45.6 | 346 / 22.3 | 160K (`IQ4_XS`): 109 / 6.3 | 68.8% / 87.5% |
| Short context (<8K) max decode | `Nanbeige4.3-3B-Q4_K_M` + `dflash2-Q4_K_M` | `q4_0 / q4_0` | 10,979 MiB | 1,464 MiB | 586 / 59.5 (`n-max=2`) | 329 / 17.9 (slower) | 105K: 157 / 5.9 (-34%) | Same |
| 256K raw speed only (weak quality) | `Nanbeige4.1-3B-Q6_K_M` | `q8_0 / q8_0` | 12,133 MiB | 883 MiB | 914 / 86.6 | 1,041 / 44.0 | 220K: 260 / 8.1 | N/A / 43.8% |

All numbers above use the custom `p100-moe` FlashAttention build (`build-p100-fa`) with `-ngl 99 -np 1 --fit off --cache-ram 0 -fa on -b 2048` (`-ub 1024` at 128K, `-ub 512` at 256K). Speeds are in tokens/sec (`pp` = prompt processing, `tg` = token generation).

<details>
<summary>Why Nanbeige4.3-3B uses so much KV cache (architecture note)</summary>

Nanbeige4.3-3B is a 22-layer looped transformer that executes its physical stack twice per token (`num_loops: 2`), giving an effective depth of 44 full-attention layers with 48 query heads, 8 KV heads, `head_dim = 128`, and no sliding window. Because KV is not shared across loop passes, 128K context requires **22.0 GiB** in FP16 KV alone, and 256K requires **44.0 GiB**.

That makes KV quantization mandatory on a 16 GB GPU and explains the quadratic cold-prefill wall times on a card without Tensor Cores (~6 s at 4K, ~84 s at 32K, ~11 min at 105K, ~24.6 min at 160K). Once a prompt is cached in slot 0, multi-turn follow-ups reuse the prefix.

</details>

## Engine builds and 9-way KV cache throughput

![Engine build speedup and 9-way KV cache throughput on Tesla P100](charts/01_engine_and_kv_speed.png)

`build-p100-fa` ([Kmic-68/llama.cpp](https://github.com/Kmic-68/llama.cpp) `p100-moe`, commit `a85436b` with 9 compiled FlashAttention KV pairs) ran **1.55x to 2.01x faster** than upstream [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (`master`, commit `2ed8d09`). On `sm_60`, `q8_0/q8_0`, `q8_0/q4_0`, and `q4_0/q4_0` all sit in the fast tier, while every 5-bit KV format (`q5_0`, `q5_1`) drops prefill speed by roughly 20%.

<details>
<summary>Engine shootout table (<code>llama-bench</code>, 0K to 32K)</summary>

Measured with `llama-bench` on `Nanbeige4.3-3B-Q4_K_M` (`-fa 1 -ub 1024 -b 2048`):

| Engine | KV type | `pp1024 @ 0K` | `tg128 @ 0K` | `pp1024 @ 16K` | `tg128 @ 16K` | `pp1024 @ 32K` | `tg128 @ 32K` |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `build-p100-fa` | `q4_0/q4_0` | 862.5 | 61.7 | 389.4 | 32.1 | 241.7 | 21.7 |
| `build-p100-fa` | `q8_0/q8_0` | 838.4 | 62.1 | 374.6 | 31.9 | 232.9 | 21.6 |
| `llama-upstream` | `q8_0/q8_0` | 756.0 | 39.8 | 208.9 | 21.1 | 123.2 | 14.3 |
| `llama-upstream` | `q4_0/q4_0` | 767.2 | 39.7 | 212.2 | 20.1 | 120.4 | 13.8 |
| `build-upstream-fa` | `f8_e4m3/f8_e4m3` | 747.6 | 40.2 | 210.0 | 23.0 | - | - |
| Speedup (`p100-fa` vs `upstream`) | `q4_0/q4_0` | 1.12x | 1.55x | 1.84x | 1.60x | 2.01x | 1.57x |

Compiling with the extra `GGML_CUDA_FA_QUANTS` pairs also unlocks fast `q8_0/q4_0` FlashAttention, which is missing from the default `p100-moe` build.

</details>

<details>
<summary>FlashAttention, microbatch (<code>-ub</code>), batch (<code>-b</code>), and thread (<code>-t</code>) sweep</summary>

Measured with `llama-bench` on `Nanbeige4.3-3B-Q4_K_M` (`build-p100-fa`):

| Sweep | Config | `pp1024 @ 0K` | `tg128 @ 0K` | `pp1024 @ 16K` | `tg128 @ 16K` | 128K VRAM | `CUDA_Host` buffer |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| FlashAttention (`f16` KV) | `-fa 0` | 763.6 | 64.9 | 170.7 | 8.3 | - | - |
| FlashAttention (`f16` KV) | `-fa 1` | 798.0 | 77.3 | 305.8 (1.79x) | 46.7 (5.63x) | - | - |
| Microbatch (`q8_0` KV, `-b 2048`) | `-ub 256` | 651.8 | 62.1 | 317.0 | 31.8 | ~15,120 MiB | ~76 MiB |
| | `-ub 512` | 730.9 | 61.8 | 343.8 | 31.8 | 15,209 MiB | 152 MiB |
| | `-ub 1024` | 785.1 | 61.6 | 364.7 | 31.7 | 15,385 MiB | 304 MiB |
| | `-ub 2048` | 780.2 | 61.8 | 360.3 | 31.8 | 15,737 MiB | 608 MiB |
| Batch (`-ub 2048`) | `-b 4096` | 800.3 | 61.7 | 364.0 | 31.8 | Higher | Higher |
| CPU threads (`-ub 1024`) | `-t 4 / 8 / 12` | 798 / 798 / 803 | 62.0 / 61.9 / 61.6 | - | - | Identical | Identical |

`-ub 2048` runs slightly slower than `-ub 1024` while doubling `CUDA_Host` RAM to 608 MiB and adding 352 MiB of VRAM overhead. `-ub 1024` peaked on throughput at 128K, while `-ub 512` gave the extra VRAM margin needed for 256K.

</details>

<details>
<summary>All 9 KV cache formats table (VRAM, speed, and perplexity)</summary>

Speed measured via `llama-bench` (`Q4_K_M`, `-fa 1 -ub 1024`). Perplexity measured via `llama-perplexity` on `Q6_K` over a 50.6 KB non-repeating corpus of docs and Python code (20 chunks, `-c 512`).

| KV format (`K / V`) | 128K KV VRAM | 256K KV VRAM | `pp1024 @ 0K` | `tg128 @ 0K` | `pp1024 @ 16K` | `tg128 @ 16K` | PPL (`Q6_K`) | Delta vs `f16` | P100 speed tier |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `f16 / f16` | 22.00 GiB | 44.00 GiB | 811.8 | 78.0 | 319.0 | 46.8 | 24.67 +/- 1.35 | baseline | OOM at 128K |
| `q8_0 / q8_0` | 11.69 GiB | 23.38 GiB | 787.9 | 62.1 | 373.0 | 31.6 | 24.72 +/- 1.36 | +0.20% | Fast tier (128K) |
| `q8_0 / q4_0` | 8.94 GiB | 17.88 GiB | 802.7 | 59.2 | 363.8 | 31.9 | 24.91 +/- 1.36 | +0.97% | Fast tier (128K headroom) |
| `q4_0 / q4_0` | 6.19 GiB | 12.38 GiB | 778.8 | 61.5 | 371.8 | 32.0 | 25.17 +/- 1.37 | +2.03% | Fast tier (256K) |
| `q8_0 / q5_1` | 9.97 GiB | 19.94 GiB | 795.4 | 57.5 | 300.0 | 30.7 | 24.82 +/- 1.36 | +0.62% | Slow (-20% pp) |
| `q5_0 / q4_0` | 7.22 GiB | 14.44 GiB | 782.9 | 56.9 | 299.7 | 30.1 | 24.41 +/- 1.33 | -1.05% | Slow (-20% pp) |
| `q5_0 / q5_0` | 8.25 GiB | 16.50 GiB | 821.9 | 56.2 | 297.4 | 28.7 | 24.58 +/- 1.33 | -0.35% | Slow (-20% pp) |
| `q5_1 / q5_1` | 8.25 GiB | 16.50 GiB | 804.2 | 55.7 | 298.9 | 25.9 | 24.11 +/- 1.31 | -2.28% | Slow (-20% pp, -19% tg) |
| `f8_e4m3 / f8_e4m3` (upstream) | 11.00 GiB | 22.00 GiB | 747.6 | 40.2 | 210.0 | 23.0 | 24.85 +/- 1.36 | +0.75% | Upstream only (slow) |

</details>

## 128K context (`-c 131072`) and `dflash2` speculative decoding

![Long-context scaling from 4K to 160K and dflash2 speculative decoding crossover](charts/02_context_scaling_and_dflash2.png)

Pure-VRAM decode on `Nanbeige4.3-3B` scales linearly with filled context (~46 tok/s at 4K, ~22 at 32K, ~9 at 105K, ~6.3 at 160K) with exact needle retrieval throughout. Because the P100 lacks `dp4a`, 3-bit `IQ3_M` and `IQ3_S` decode slower than both `Q4_K_M` and `Q6_K`. `dflash2` helps at 4K (`59.5 tok/s` at `n-max=2`) and then loses 20% to 34% at 32K to 105K because `ggml-cuda/fattn.cu` (lines 870 to 906) drops out of `BEST_FATTN_KERNEL_VEC` whenever `Q->ne[1] > 2`, dequantizing all 44 KV layers to FP16 on every verification step.

<details>
<summary>Full 128K server matrix (20 weight quant and KV configs, no drafter)</summary>

All server tests ran over HTTP `/v1/chat/completions` on `build-p100-fa` with `-ngl 99 -np 1 --fit off --cache-ram 0 -fa on`, generating 128 tokens at `temperature=0` with a needle passcode at 50% prompt depth.

| Config | Weight size | `-ub` | Idle / peak VRAM | Peak RSS | 4K (`pp` / `tg`) | 32K (`pp` / wall / `tg`) | 32K needle |
| :--- | ---: | ---: | :---: | ---: | :---: | :---: | :---: |
| `Q8_0` + `q8_0/q8_0` | 4.13 GiB | 512 | OOM (>16 GB) | - | - | - | - |
| `Q8_0` + `q8_0/q5_1` | 4.13 GiB | 512 | 14,295 / 14,435 MiB | 960 MiB | 655.2 / 37.9 | 281.5 (106.6s) / 20.2 | PASS |
| `Q8_0` + `q5_1/q5_1` | 4.13 GiB | 1024 | 12,623 / 12,767 MiB | 1,010 MiB | 699.2 / 35.7 | 293.5 (102.2s) / 16.6 | PASS |
| `Q8_0` + `q8_0/q4_0` | 4.13 GiB | 1024 | 13,327 / 13,847 MiB | 997 MiB | 716.9 / 38.7 | 356.5 (84.2s) / 20.6 | PASS |
| `Q8_0` + `q4_0/q4_0` | 4.13 GiB | 1024 | 10,511 / 11,031 MiB | 996 MiB | 708.4 / 38.9 | 356.1 (84.3s) / 20.4 | PASS |
| `Q6_K` + `q8_0/q8_0` | 3.47 GiB | 512 | 15,375 / 15,643 MiB | 1,033 MiB | 659.2 / 43.0 | 356.2 (84.3s) / 21.0 | PASS |
| `Q6_K` + `q8_0/q5_1` | 3.47 GiB | 1024 | 13,703 / 13,847 MiB | 1,095 MiB | 693.1 / 41.8 | 290.6 (103.3s) / 20.8 | PASS |
| `Q6_K` + `q5_1/q5_1` | 3.47 GiB | 1024 | 11,943 / 12,087 MiB | 1,095 MiB | 673.4 / 38.1 | 289.5 (103.7s) / 17.1 | PASS |
| `Q6_K` + `q8_0/q4_0` | 3.47 GiB | 1024 | 12,647 / 13,167 MiB | 1,082 MiB | 687.3 / 42.1 | 354.1 (84.8s) / 21.3 | PASS |
| `Q6_K` + `q4_0/q4_0` | 3.47 GiB | 1024 | 9,831 / 10,351 MiB | 1,082 MiB | 692.0 / 42.4 | 353.6 (84.9s) / 21.4 | PASS |
| `Q5_K_M` + `q8_0/q5_1` | 3.16 GiB | 1024 | 13,503 / 13,647 MiB | 978 MiB | 699.7 / 40.4 | 299.1 (100.3s) / 20.8 | PASS |
| `Q5_K_M` + `q4_0/q4_0` | 3.16 GiB | 1024 | 9,631 / 10,151 MiB | 965 MiB | 703.8 / 41.6 | 353.4 (84.9s) / 21.4 | PASS |
| `Q4_K_M` + `q8_0/q8_0` | 2.60 GiB | 1024 | 14,695 / 15,215 MiB | 965 MiB | 699.1 / 46.2 | 359.9 (83.4s) / 22.2 | PASS |
| `Q4_K_M` + `q8_0/q5_1` | 2.60 GiB | 1024 | 12,935 / 13,079 MiB | 978 MiB | 651.5 / 43.6 | 286.7 (104.7s) / 21.6 | PASS |
| `Q4_K_M` + `q5_1/q5_1` | 2.60 GiB | 1024 | 11,175 / 11,319 MiB | 978 MiB | 654.2 / 40.6 | 287.1 (104.5s) / 17.6 | PASS |
| `Q4_K_M` + `q4_0/q4_0` | 2.60 GiB | 1024 | 9,063 / 9,583 MiB | 965 MiB | 680.9 / 45.3 | 348.6 (86.1s) / 22.3 | PASS |
| `IQ4_XS` + `q8_0/q8_0` | 2.31 GiB | 1024 | 14,457 / 14,977 MiB | 899 MiB | 702.4 / 44.0 | 361.4 (83.0s) / 22.1 | PASS |
| `IQ3_M` + `q8_0/q8_0` | 2.02 GiB | 1024 | 14,229 / 14,749 MiB | 838 MiB | 689.4 / 40.8 | 358.2 (83.8s) / 21.1 | PASS |
| `IQ3_S` + `q8_0/q8_0` | 1.83 GiB | 1024 | 14,029 / 14,549 MiB | 838 MiB | 686.7 / 41.0 | 358.6 (83.7s) / 21.3 | PASS |
| `Nanbeige4.1-3B Q6_K_M` + `q8_0/q8_0` | 3.01 GiB | 1024 | 7,551 / 7,781 MiB | 852 MiB | 1,536.6 / 86.7 | 1,038.4 (28.9s) / 42.4 | PASS at >=710t |

</details>

<details>
<summary>Speculative decoding table (<code>dflash2</code> and <code>ngram-cache</code> at 128K)</summary>

| Config (`-ub 512`, `-ctkd q4_0 -ctvd q4_0`) | Peak VRAM | Peak RSS | 4K (`pp` / `tg` / acc) | 32K (`pp` / `tg` / acc) | vs no drafter at 32K |
| :--- | ---: | ---: | :---: | :---: | :---: |
| Baseline: `Q4_K_M` `q4_0/q4_0` (no drafter) | 9,583 MiB | 965 MiB | 680.9 / 45.3 | 348.6 / 22.3 | baseline |
| `Q4_K_M` `q4/q4` + `dflash2-Q4` `n-max=2` | 10,979 MiB | 1,464 MiB | 585.6 / 59.5 (62/127) | 329.3 / 17.9 (57/138) | -19.7% slower |
| `Q4_K_M` `q4/q4` + `dflash2-Q4` `n-max=4` | 10,979 MiB | 1,448 MiB | 590.0 / 48.4 (69/223) | 340.0 / 14.9 (63/250) | -33.2% slower |
| `Q4_K_M` `q4/q4` + `dflash2-Q4` `n-max=6` | 10,981 MiB | 1,468 MiB | 585.3 / 40.1 (67/344) | 330.1 / 15.8 (71/323) | -29.1% slower |
| `Q4_K_M` `q8/q4` + `dflash2-Q4` `n-max=4` | 13,795 MiB | 1,471 MiB | 584.7 / 51.2 (63/204) | 329.9 / 15.1 (62/255) | -32.0% slower |
| `Q4_K_M` `q5_1/q5_1` + `dflash2-Q4` `n-max=4` | 12,965 MiB | 1,474 MiB | 567.6 / 43.5 (61/224) | 258.5 / 13.9 (71/219) | -21.0% slower |
| `Q6_K` `q4/q4` + `dflash2-Q4` `n-max=4` | 11,747 MiB | 1,584 MiB | 617.6 / 42.0 (59/267) | 349.2 / 16.9 (71/217) | -21.0% slower |
| `Q6_K` `q4/q4` + `dflash2-Q8` `n-max=4` | 12,145 MiB | 1,262 MiB | 72.0 / 4.1 (58/271) | 339.9 / 17.0 (72/213) | -20.6% slower |
| `Q8_0` `q4/q4` + `dflash2-Q4` `n-max=4` | OOM | - | - | - | - |
| `Q6_K` `q8/q5_1` + `ngram-cache` | 13,847 MiB | 1,099 MiB | 705.7 / 18.3 (5/56) | 294.2 / 7.6 (36/160) | -63.5% slower |
| `upstream-fa`: `Q6_K` `q4/q4` + `draft-dflash2` | 12,603 MiB | 1,287 MiB | 555.9 / 30.9 (65/241) | 194.0 / 12.8 (63/250) | -40.2% slower |

</details>

<details>
<summary>Deep ~105K filled-context results (<code>105,127</code> actual tokens)</summary>

| Config (`-c 131072`) | Peak VRAM | Peak RSS | Prefill speed and wall time | Decode at 105K | 105K needle |
| :--- | ---: | ---: | :---: | ---: | :---: |
| `Q6_K` + `q8_0/q4_0` (no drafter) | 13,167 MiB | 1,111 MiB | 159.4 tok/s (11.0 min) | 9.0 tok/s | PASS |
| `Q4_K_M` + `q8_0/q8_0` (no drafter) | 15,215 MiB | 993 MiB | 157.8 tok/s (11.1 min) | 8.9 tok/s | PASS |
| `Q6_K` + `q4_0/q4_0` + `dflash2` (`n-max=4`) | 15,289 MiB | 1,596 MiB | 156.5 tok/s (11.2 min) | 5.9 tok/s (-34%) | PASS (70/224 acc) |
| `Q6_K` + `q8_0/q5_1` (no drafter) | 13,703 MiB | 1,027 MiB | 132.8 tok/s at 98K (hit default 600s timeout at 94%) | - | - |

</details>

## 256K context (`-c 262144`): pure VRAM vs system RAM offload

![256K context pure 16 GB VRAM vs system RAM offload throughput](charts/03_256k_vram_vs_ram_offload.png)

Pure VRAM with `Nanbeige4.3-3B-Q4_K_M` and `q4_0/q4_0` KV fits 256K inside 16 GB with ~690 MiB to spare (15,579 MiB peak VRAM, 922 MiB RSS) and holds 22.3 tok/s at 32K. Every system RAM offload strategy (`-nkvo`, `-ot`, `-ngl 40` down to `-ngl 22`) collapsed decode by **6x to 37x** (0.6 to 3.6 tok/s).

<details>
<summary>Pure 100% VRAM 256K table (8 configs, tested up to 160K and 220K filled)</summary>

| Config (`-c 262144`, `-ngl 99`) | `-ub` | Idle / peak VRAM | Peak RSS | 4K (`pp` / `tg`) | 32K (`pp` / wall / `tg`) | Deep context (`pp` / wall / `tg`) | Needle |
| :--- | ---: | :---: | ---: | :---: | :---: | :---: | :---: |
| `NB4.3 Q4_K_M` + `q4_0/q4_0` | 512 | 15,311 / 15,579 MiB | 922 MiB | 615.2 / 45.6 | 346.1 (86.7s) / 22.3 | - | PASS |
| `NB4.3 Q4_K_M` + `q4_0/q4_0` | 256 | 15,267 / 15,497 MiB | 897 MiB | 534.2 / 45.6 | 300.9 (99.8s) / 22.3 | - | PASS |
| `NB4.3 Q6_K` + `q4_0/q4_0` | 256 | 16,035 / 16,265 MiB (4 MiB free) | 1,014 MiB | 591.3 / 42.5 | 320.6 (93.6s) / 21.2 | - | PASS |
| `NB4.3 Q5_K_M` + `q4_0/q4_0` | 256 | 15,835 / 16,065 MiB | 873 MiB | 580.6 / 42.3 | 319.6 (93.9s) / 21.4 | - | PASS |
| `NB4.3 IQ4_XS` + `q4_0/q4_0` | 512 | 15,073 / 15,341 MiB | 857 MiB | 627.7 / 42.8 | 347.3 (86.4s) / 22.0 | 160K: 108.7 (24.6m) / 6.3 | PASS at 160K |
| `NB4.3 IQ3_M` + `q4_0/q4_0` | 512 | 14,845 / 15,113 MiB | 795 MiB | 609.5 / 40.1 | 347.0 (86.5s) / 21.3 | - | PASS |
| `NB4.3 IQ3_S` + `q4_0/q4_0` | 512 | 14,645 / 14,913 MiB | 797 MiB | 605.3 / 40.8 | 357.8 (83.9s) / 21.5 | - | PASS |
| `NB4.1 Q6_K_M` + `q8_0/q8_0` | 1024 | 11,903 / 12,133 MiB | 883 MiB | 914.3 / 86.6 | 1,041.1 (28.8s) / 44.0 | 64K: 604 / 25.4; 220K: 260.1 (14.1m) / 8.1 | PASS at >=710t |

</details>

<details>
<summary>System RAM offload table at 256K (<code>-nkvo</code>, <code>-ot</code>, <code>-ngl</code>)</summary>

| Strategy (`-c 262144`, `-ub 512`) | Model + KV | Peak VRAM | Peak host RAM | 4K (`pp` / `tg`) | 16K/32K (`pp` / `tg`) | Speed vs pure VRAM |
| :--- | :--- | ---: | ---: | :---: | :---: | :---: |
| Pure VRAM baseline (`-ngl 99`) | `Q4_K_M` + `q4_0/q4_0` | 15,579 MiB | 922 MiB | 615.2 / 45.6 | 346.1 / 22.3 (32K) | 1.0x |
| `-nkvo` (100% RAM KV, GPU weights) | `Q4_K_M` + `q4_0/q4_0` | 3,155 MiB | 13,593 MiB | 534.4 / 5.9 | 412.0 / 3.6 (16K) | 6x slower |
| `-nkvo` (100% RAM KV, GPU weights) | `Q6_K` + `q4_0/q4_0` | 3,923 MiB | 13,202 MiB | 428.1 / 5.5 | 429.3 / 3.6 (16K) | 6x slower |
| `-ot` (FFN layers 16-21 + output on CPU, GPU KV) | `Q6_K` + `q4_0/q4_0` | 15,803 MiB | 4,067 MiB | 552.6 / 4.0 | 340.2 / 3.5 (32K) | 6.4x slower |
| `-ot` (FFN layers 12-21 + output on CPU) | `Q8_0` + `q4_0/q4_0` | 16,259 MiB | 4,625 MiB | OOM / dropped | - | Unstable |
| `-ngl 40` (4 of 44 layers on CPU) | `Q6_K` + `q4_0/q4_0` | 15,105 MiB | 3,079 MiB | 559.9 / 5.1 | 330.1 / 3.1 (32K) | 7.2x slower |
| `-ngl 36` (8 layers on CPU) | `Q6_K` + `q4_0/q4_0` | 13,957 MiB | 4,685 MiB | 508.3 / 3.0 | 318.1 / 1.8 (32K) | 12x slower |
| `-ngl 34` (10 layers on CPU) | `Q8_0` + `q4_0/q4_0` | 14,031 MiB | 5,708 MiB | 465.8 / 2.3 | 302.7 / 1.5 (32K) | 15x slower |
| `-ngl 30` (14 layers on CPU) | `Q4_K_M` + `q5_1/q5_1` | 14,229 MiB | 8,006 MiB | 429.8 / 1.7 | 234.3 / 0.8 (32K) | 28x slower |
| `-ngl 22` (22 layers on CPU) | `Q4_K_M` + `q8_0/q8_0` | 14,803 MiB | 15,208 MiB | 407.6 / 1.3 | 265.2 / 0.6 (32K) | 37x slower |

</details>

## Quality, perplexity, and knowledge/reasoning/coding eval

![Quality, perplexity, and speed across all 8 tested models and quants](charts/04_quality_vs_size_and_speed.png)

- **Official `Nanbeige4.3-3B-Q4_K_M` punches above its bit width.** Trained with QAD + Online RL-QAT, it tied `Q8_0` at 14/16 (87.5%) in thinking mode and 11/16 (68.8%) in non-thinking mode, even with `q4_0/q4_0` KV.
- **Community `IQ3_M` and `IQ3_S` lose on both axes on a P100.** They drop to 9/16 (56.2%), raise perplexity to 25.7 to 26.4, and decode slower than `Q4_K_M` without `dp4a`.
- **`Nanbeige4.1-3B` looks fast on paper and disappoints in practice.** It ignores `enable_thinking=False`, burns 4.3x more tokens per answer (11,764 vs 2,589 to 2,823 across the 16 prompts), needs at least 710 thinking tokens to return a 4K needle, and scores 43.8% vs 87.5%.

<details>
<summary>Full perplexity and 16-prompt eval table (all 8 models)</summary>

Perplexity ran with `llama-perplexity` (`f16` KV, `-c 512`, 20 chunks) on a 50.6 KB non-repeating corpus of documentation and Python stdlib source. The 16-prompt eval ran at `temperature=0` via [scripts/eval_quality.py](scripts/eval_quality.py).

| Model and quant | Size | Source | Perplexity (lower is better) | 16-prompt eval (no-think) | 16-prompt eval (thinking) | Thinking tokens |
| :--- | ---: | :--- | :---: | :---: | :---: | ---: |
| `Nanbeige4.3-3B-Q4_K_M` | 2.60 GiB | Official (QAD + RL-QAT) | 23.30 +/- 1.23 | 11/16 (68.8%) | 14/16 (87.5%) (`q8/q5_1` and `q4/q4`) | 2,589 to 2,823 |
| `Nanbeige4.3-3B-Q8_0` | 4.13 GiB | Official | 24.33 +/- 1.33 | 11/16 (68.8%) | 14/16 (87.5%) (`q8/q4`) | 2,779 |
| `Nanbeige4.3-3B-Q6_K` | 3.47 GiB | Official (QAD + RL-QAT) | 24.67 +/- 1.35 | 11/16 (68.8%) (10/16 w/ `q4/q4`) | 13/16 (81.2%) (`q8/q5_1` and `q8/q4`) | 2,422 to 2,487 |
| `Nanbeige4.3-3B-Q5_K_M` | 3.16 GiB | Community (`maternion`) | 25.01 +/- 1.37 | 10/16 (62.5%) | - | - |
| `Nanbeige4.3-3B-IQ4_XS` | 2.31 GiB | Community (`maternion`) | 23.26 +/- 1.23 | 10/16 (62.5%) | - | - |
| `Nanbeige4.3-3B-IQ3_M` | 2.02 GiB | Community (`maternion`) | 25.66 +/- 1.37 | 9/16 (56.2%) | - | - |
| `Nanbeige4.3-3B-IQ3_S` | 1.83 GiB | Community (`maternion`) | 26.43 +/- 1.40 | 9/16 (56.2%) | - | - |
| `Nanbeige4.1-3B-Q6_K_M` | 3.01 GiB | Community (`Mungert`) | 26.43 +/- 1.54 | N/A (ignores no-think) | 7/16 (43.8%) | 11,764 (4.3x) |

</details>

## Model files tested

- Official `Q4_K_M`, `Q6_K`, `Q8_0`: [Nanbeige/Nanbeige4.3-3B-GGUF](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF)
- Community `Q5_K_M`, `IQ4_XS`, `IQ3_M`, `IQ3_S`: [maternion/Nanbeige4.3-3B-GGUF](https://huggingface.co/maternion/Nanbeige4.3-3B-GGUF)
- `dflash2` draft weights (`Q4_K_M`, `Q8_0`): [aj9o9/Nanbeige4.3-3B-Dflash2-GGUF](https://huggingface.co/aj9o9/Nanbeige4.3-3B-Dflash2-GGUF)
- `Nanbeige4.1-3B-Q6_K_M`: [Mungert/Nanbeige4.1-3B-GGUF](https://huggingface.co/Mungert/Nanbeige4.1-3B-GGUF)

## Methodology and reproducing the tests

Every number above comes from four reproducible stages in `scripts/` ([build_p100_fa.sh](scripts/build_p100_fa.sh), [bench_long_context.py](scripts/bench_long_context.py), [eval_quality.py](scripts/eval_quality.py)), with raw JSON outputs preserved in `results/`. Expand any section below for what each test runs, what it measures, and what to watch out for.

<details>
<summary>0. Engine build (<code>sm_60</code> with 9 FlashAttention KV pairs)</summary>

Both engines were compiled from source for CUDA `sm_60` (`CMAKE_CUDA_ARCHITECTURES=60`, `GGML_CUDA_FA=ON`):

- `build-p100-fa`: [Kmic-68/llama.cpp](https://github.com/Kmic-68/llama.cpp) (`p100-moe`, commit `a85436b`) built with [scripts/build_p100_fa.sh](scripts/build_p100_fa.sh), which passes `-DGGML_CUDA_FA_QUANTS="q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16;q8_0-q5_1;q5_1-q5_1;q8_0-q4_0;q5_0-q5_0;q5_0-q4_0"` so every tested KV cache pair has compiled `sm_60` FlashAttention kernels.
- `llama-upstream` / `build-upstream-fa`: [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (`master`, commit `2ed8d09`), built with the same flags plus `f8_e4m3-f8_e4m3`.

</details>

<details>
<summary>1. Kernel microbenchmarks (<code>llama-bench</code>)</summary>

- **What it does:** Runs `llama-bench` on `Nanbeige4.3-3B-Q4_K_M` with `-p 1024 -n 128` at context depths `-d 0`, `-d 16384`, and `-d 32768`, varying one parameter at a time: engine binary, FlashAttention (`-fa 0` vs `-fa 1`), microbatch (`-ub 256/512/1024/2048`), batch (`-b 2048/4096`), CPU threads (`-t 4/8/12`), and KV formats (`-ctk`/`-ctv` across all 9 pairs).
- **What it tests for:** Raw CUDA prefill (`pp1024`) and decode (`tg128`) throughput without HTTP, chat-template, or sampling overhead. This isolates which kernels actually have fast `sm_60` paths (for example, showing the 20% prefill penalty on 5-bit KV and the 1.55x to 2.01x gain of `p100-moe` over upstream).
- **Command:**

```bash
./build-p100-fa/bin/llama-bench -m ./Nanbeige4.3-3B-Q4_K_M.gguf \
  -fa 1 -b 2048 -ub 1024 -ctk q8_0 -ctv q8_0 -p 1024 -n 128 -d 0,16384,32768
```

</details>

<details>
<summary>2. End-to-end 128K and 256K server matrix and RAM offload tests</summary>

- **What it does:** [scripts/bench_long_context.py](scripts/bench_long_context.py) launches a fresh `llama-server` instance per configuration (`-np 1 --fit off --cache-ram 0 -fa on`), polls `/health` until loaded, records idle VRAM (`nvidia-smi`) and host RSS (`ps`), and sends `/v1/chat/completions` requests at target lengths (4K, 32K, 105K, 160K, or 220K tokens) with `temperature=0.0` and `max_tokens=128`. Each prompt embeds a unique verification passcode at 50% depth inside filler text and asks for the passcode followed by a short paragraph. After each response, the script records `prompt_per_second`, `predicted_per_second`, wall time, peak VRAM, peak RSS, and whether the passcode appears in `content` (and separately in `reasoning_content`).
- **What it tests for:** Real memory ceilings under full 128K/256K allocation, cold prefill and deep-context decode scaling, needle retrieval under aggressive KV quantization (`q4_0/q4_0`), speculative decoding impact (`dflash2` and `ngram-cache`) at short vs long context, and the real throughput cost of system RAM offload (`-ngl`, `-ot`, `-nkvo`).
- **Command:**

```bash
python3 scripts/bench_long_context.py \
  --server ./build-p100-fa/bin/llama-server \
  --model ./Nanbeige4.3-3B-Q4_K_M.gguf \
  --ctx 131072 --ctk q8_0 --ctv q8_0 --ub 1024 \
  --lengths 4096 32000 105000
```

Pass extra flags after `--extra` to test offload or speculative decoding:
- Layer or KV offload: `--extra -ngl 40` or `--extra -nkvo`
- `dflash2` on `build-p100-fa`: `--extra -md ./dflash2-Q4_K_M.gguf --spec-type draft-dflash --spec-draft-n-max 4 -ctkd q4_0 -ctvd q4_0` (use `--spec-type draft-dflash2` on upstream `llama.cpp`)

</details>

<details>
<summary>3. Perplexity across weight and KV quantizations</summary>

- **What it does:** `scripts/eval_quality.py --perplexity-bin ...` builds a ~50 KB non-repeating corpus from local documentation (`README*`) and Python stdlib source (`email/*.py`, `urllib/*.py`), then runs `llama-perplexity` with `-ngl 99 -fa on -c 512 -b 512 -ub 512 --chunks 20`. Weight quants are compared with KV fixed at `f16/f16`; KV formats are compared with weights fixed at `Nanbeige4.3-3B-Q6_K`.
- **What it tests for:** Relative token-prediction loss across weight quantizations and KV cache quantizations, independent of chat templates or regex grading.
- **Command:**

```bash
python3 scripts/eval_quality.py \
  --server ./build-p100-fa/bin/llama-server \
  --perplexity-bin ./build-p100-fa/bin/llama-perplexity \
  --model ./Nanbeige4.3-3B-Q4_K_M.gguf \
  --ctk f16 --ctv f16
```

Pass `--corpus /path/to/text.txt` if you want an identical corpus across different machines or operating systems.

</details>

<details>
<summary>4. 16-prompt knowledge, reasoning, and coding eval</summary>

- **What it does:** [scripts/eval_quality.py](scripts/eval_quality.py) runs 16 deterministic (`temperature=0.0`) prompts over `/v1/chat/completions` and grades each `content` response by regex: 6 factual knowledge questions (`K1` to `K6`: history, chemistry, biology, algorithms, geography, physics), 5 reasoning problems (`R1` to `R5`: multiplication, algebra, probability, syllogism, number sequence), and 5 technical prompts (`C1` to `C5`: Python evaluation, bitwise shift, SQL, CUDA warp size, strict JSON). Each model is tested in non-thinking mode (`enable_thinking=False`, `max_tokens=128`) and thinking mode (`enable_thinking=True`, `max_tokens=1024`), while summing total generated tokens.
- **What it tests for:** Practical accuracy regressions across quants and KV types, instruction following (including strict formatting like raw JSON), whether a model respects `enable_thinking=False`, and how many thinking tokens it spends to reach an answer.
- **Command:**

```bash
python3 scripts/eval_quality.py \
  --server ./build-p100-fa/bin/llama-server \
  --model ./Nanbeige4.3-3B-Q4_K_M.gguf \
  --ctk q8_0 --ctv q8_0 --thinking
```

Omit `--thinking` for the non-thinking pass.

</details>

<details>
<summary>What to look out for when reproducing (8 measurement caveats)</summary>

- **Never run perplexity on repeated synthetic text.** An earlier pass using repeated filler blocks collapsed `Nanbeige4.1-3B` perplexity to ~1.16 and distorted the quant ranking with wide error bars. Only a non-repeating real text/code corpus produced clean separation. Absolute PPL values depend on the exact corpus, so keep the same `--corpus` file when comparing models across machines.
- **Lock `llama-server` memory and timeout flags.** Default `--cache-ram 8192` copies multi-GB KV snapshots to host RAM on request switches; default multi-slot allocation multiplies KV size; `--fit on` can silently offload layers or fail to measure draft models; `-ub 2048` adds 352 MiB VRAM and doubles `CUDA_Host` to 608 MiB without speeding up prefill; and the default 600-second HTTP timeout drops cold 100K+ prefills partway through (as happened at 94% on the 98K `q8_0/q5_1` run).
- **Watch for prefix-cache reuse between lengths.** When `bench_long_context.py` runs 4K and 32K sequentially on the same server, the first half of the 32K prompt shares filler text with the 4K prompt before the needle, though the 4K prefix is a small fraction of 32K. For strict cold-prefill timing on repeated runs at the same length, restart `llama-server` or vary the filler text so slot 0 does not serve cached KV.
- **Always quantize draft KV when testing `dflash2`.** Omitting `-ctkd` and `-ctvd` makes `dflash2` allocate 2,560 MiB of unquantized FP16 KV at 128K (5 layers) plus up to 1,469 MiB of compute buffer at `-ub 2048`, which OOMs a 16 GB card or invalidates VRAM comparisons.
- **Do not judge `dflash2` from short-context runs alone.** On `sm_60`, `dflash2` (`n-max=2`) looks great at 4K (59.5 vs 45.3 tok/s) but regresses 32K and 105K decode by 20% to 34% because `Q->ne[1] > 2` triggers the FP16-dequantizing tile kernel in `ggml-cuda/fattn.cu`. Always measure at both short and filled long context.
- **Watch for models that ignore `enable_thinking=False`.** `Nanbeige4.1-3B` ignored `enable_thinking=False` and burned 700+ thinking tokens before emitting final `content`. Under `max_tokens=128`, it scores 0/16 and misses the 4K needle in `content`, even though it retrieves the needle once given `max_tokens=1536`. Always inspect `reasoning_content` and `completion_tokens` alongside `content`.
- **Wait for full process exit between sweep runs.** Running many configs back to back on the same port can race against a previous `llama-server` that has not released the socket yet, producing false `0/16` scores or `LOAD_FAIL` entries. Verify the previous process is dead before polling `/health`.
- **Treat the 16-prompt eval as a regression check, not a leaderboard.** With 16 items, a 1-question flip is 6.25%. Use it alongside perplexity and needle retrieval to catch real drops (like `IQ3` at 56.2% or `Nanbeige4.1-3B` at 43.8%), not to over-interpret tiny differences.

</details>

<details>
<summary>Raw JSON outputs in <code>results/</code></summary>

- [results/128k_matrix.json](results/128k_matrix.json): full 128K server sweep across quants, KV pairs, `dflash2`, `ngram-cache`, and 105K deep-context runs.
- [results/256k_matrix.json](results/256k_matrix.json): full 256K pure-VRAM, 160K/220K deep-context, and RAM offload (`-nkvo`, `-ot`, `-ngl`) runs.
- [results/quality_eval_initial.json](results/quality_eval_initial.json): initial quality sweep (includes individual prompt outputs across all quants; its perplexity section used repeated synthetic filler and was superseded by the clean pass below).
- [results/quality_and_perplexity_clean.json](results/quality_and_perplexity_clean.json): clean non-repeating 50.6 KB corpus perplexity across all 8 models and 9 KV formats, plus retries for the two startup timeouts and winning thinking-mode combos.

</details>
