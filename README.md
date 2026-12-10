# Nanbeige 3B on Tesla P100 (16 GB): engine, quantization, KV cache, and long-context study

I tested Nanbeige4.3-3B and Nanbeige4.1-3B at 128K and 256K context on a single 16 GB NVIDIA Tesla P100 (`sm_60`). The study measures what fits in 16 GB of VRAM, how much faster a Pascal-tuned `llama.cpp` build runs than upstream, which weight quants and KV cache formats preserve logit fidelity on WikiText-2 (paired KL-divergence), whether `dflash2` speculative decoding or system RAM offload are viable, and how each model behaves on synthetic passkey retrieval and a 16-prompt smoke test.

The short version: there are two clear winners depending on whether you want **maximum fidelity at 128K** or **maximum speed / pure-VRAM 256K**:

- **128K fidelity winner:** `Nanbeige4.3-3B-Q8_0` (or `Q6_K`) + `q8_0/q4_0` KV on a `sm_60`-tuned `llama.cpp` build hits **`0.0485`** (or `0.0622`) mean KLD vs `Q8_0 (f16/f16)` on WikiText-2 (`93.5%` / `91.8%` same top-1), uses only 13.8 / 13.2 GiB VRAM, stays in the fast Pascal KV tier, and beats FP8 (`f8_e4m3`) KV on KLD, speed, and VRAM simultaneously.
- **128K speed & 256K pure-VRAM winner:** Official `Nanbeige4.3-3B-Q4_K_M` (QAD + Online RL-QAT, 2.60 GiB) is the fastest `Nanbeige4.3-3B` quant (46.2 tok/s at 4K, 22.2 at 32K, 8.9 at 105K), nearly 2x more faithful than community `IQ4_XS` (`0.0821` vs `0.1465` KLD), and fits 100% in 16 GB VRAM at both 128K (`q8_0/q8_0` KV, `0.0838` KLD) and 256K (`q4_0/q4_0` KV, `0.1906` KLD) using under 1 GiB of host RAM.

> **Practical ceiling on Pascal:** On a P100, `Nanbeige4.3-3B` is best kept at 16K to 32K (where it hits 22 to 60 tok/s). To run `Nanbeige4.3-3B` fast at 128K to 256K, you'd want a Tensor-Core GPU (`sm_80+`, such as an RTX 3090, 4090, or 5090 with 100 to 300+ TFLOPS of FP16 Tensor Cores, 10x to 20x more prefill compute than a P100).

## Test machine

- **GPU:** NVIDIA Tesla P100 PCIe 16 GB (16,269 MiB usable, Pascal `sm_60`, 732 GB/s HBM2, no Tensor Cores, no `dp4a`, PCIe Gen2 x16)
- **CPU:** 12 vCPUs (x86-64, AVX2, FMA)
- **Memory:** 17 GiB system RAM, 11 GiB swap
- **OS and stack:** Ubuntu 26.04.1 LTS (Linux 7.0.0-44-generic), NVIDIA driver 580.196.07, CUDA 12.4.131
- **Test date:** December 10, 2026

## Quick Q&A

<details>
<summary>Which configuration had the best fidelity vs speed tradeoff at 128K on a 16 GB P100?</summary>

For fidelity with VRAM headroom: `Nanbeige4.3-3B-Q8_0` + `q8_0/q4_0` KV (`0.0485` mean KLD vs `Q8_0 f16/f16`, `93.5%` top-1 agreement, 13.8 GiB VRAM, 38.7 / 20.6 tok/s at 4K/32K) or `Q6_K` + `q8_0/q4_0` KV (`0.0622` KLD, 13.2 GiB VRAM, 42.1 / 21.3 / 9.0 tok/s at 4K/32K/105K). For maximum decode speed: official `Q4_K_M` + `q8_0/q8_0` KV (`0.0838` KLD, 15.2 GiB VRAM, 46.2 / 22.2 / 8.9 tok/s).

</details>

<details>
<summary>Does 256K context actually fit in 16 GB VRAM without RAM offload?</summary>

Yes. Official `Nanbeige4.3-3B-Q4_K_M` with `q4_0/q4_0` KV and `-ub 512` used 15,579 MiB VRAM and 922 MiB host RAM, held 22.3 tok/s at 32K, and scored 15/16 (93.8%) on the thinking smoke test (deepest verified passkey run was 160K tokens on `IQ4_XS` at 6.3 tok/s). The tradeoff is higher logit drift from 4-bit Keys (`0.1906` combined KLD, `83.2%` top-1).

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
<summary>Which KV cache formats are best on Pascal (speed AND fidelity)?</summary>

`q8_0/q8_0` (`0.0081` KLD) and `q8_0/q4_0` (`0.0485` KLD). On `sm_60`, `q8_0` and `q4_0` sit in the fast FlashAttention tier while every 5-bit KV format (`q5_0`, `q5_1`) loses ~20% prefill speed. On WikiText-2 KLD, K-cache is ~4x more sensitive to quantization than V-cache (`q8_0/q5_1` is `0.0193` KLD vs `q5_1/q5_1` at `0.0652`), and `q8_0/q4_0` beats FP8 `f8_e4m3` (`0.0622` KLD) on KLD, speed, and VRAM.

</details>

<details>
<summary>Does <code>dflash2</code> speculative decoding speed up long-context generation?</summary>

No. It helped at 4K (45.3 to 59.5 tok/s at `n-max=2`), then slowed 32K and 105K decode by 20% to 34%. On `sm_60`, `ggml-cuda/fattn.cu` leaves the in-place quantized VEC kernel whenever `Q->ne[1] > 2`, dequantizing all 44 KV layers to FP16 on every verification step.

</details>

<details>
<summary>How did <code>Nanbeige4.1-3B</code> and 3-bit <code>IQ3</code> quants hold up?</summary>

`IQ3_M` (`0.2903` KLD, `76.7%` top-1) and `IQ3_S` (`0.4197` KLD, `71.4%` top-1) suffered severe logit drift and decoded slower than `Q4_K_M` because the P100 lacks `dp4a`. `Nanbeige4.1-3B` had higher WikiText-2 PPL (`46.83` vs `36.07`), ignored `enable_thinking=False`, and burned **8.1x more thinking tokens** across the 16-prompt smoke test (21,949 vs 2,697 tokens, wiping out its 2x to 3x tok/s speed edge in wall-clock time).

</details>

<details>
<summary>How long does a cold prefill take at long context?</summary>

Because Nanbeige4.3-3B executes 44 full-attention layers with no sliding window and the P100 has no Tensor Cores, cold prefill took ~6 seconds at 4K, ~84 seconds at 32K, ~11 minutes at 105K, and ~24.6 minutes at 160K. Follow-up turns reuse the cached prefix in slot 0.

</details>

## Summary of top configurations

| Profile | Model and quant | KV cache (`K/V`) | Peak VRAM | Peak RAM | 4K (`pp` / `tg`) | 32K (`pp` / `tg`) | Deep context (`pp` / `tg`) | WikiText-2 KLD (vs `Q8_0 f16`) | 16-prompt smoke test (no-think / think) |
| :--- | :--- | :---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: |
| Highest fidelity at 128K (headroom) | `Nanbeige4.3-3B-Q8_0` | `q8_0 / q4_0` | 13,847 MiB | 997 MiB | 717 / 38.7 | 357 / 20.6 | - | `0.0485` (93.5% top-1) | 75.0% / 93.8% |
| Balanced fidelity + speed at 128K | `Nanbeige4.3-3B-Q6_K` | `q8_0 / q4_0` | 13,167 MiB | 1,082 MiB | 687 / 42.1 | 354 / 21.3 | 105K: 159 / 9.0 | `0.0622` (91.8% top-1) | 75.0% / 87.5% |
| Fastest overall at 128K | `Nanbeige4.3-3B-Q4_K_M` | `q8_0 / q8_0` | 15,215 MiB | 965 MiB | 699 / 46.2 | 360 / 22.2 | 105K: 158 / 8.9 | `0.0838` (88.7% top-1) | 75.0% / 93.8% |
| Pure-VRAM 256K (16 GB fit) | `Nanbeige4.3-3B-Q4_K_M` | `q4_0 / q4_0` | 15,579 MiB | 922 MiB | 615 / 45.6 | 346 / 22.3 | 160K (`IQ4_XS`): 109 / 6.3 | `0.1906` (83.2% top-1) | 68.8% / 93.8% |
| Short context (<8K) max decode | `Nanbeige4.3-3B-Q4_K_M` + `dflash2-Q4_K_M` | `q4_0 / q4_0` | 10,979 MiB | 1,464 MiB | 586 / 59.5 (`n-max=2`) | 329 / 17.9 (-20%) | 105K (`Q6_K`): 157 / 5.9 (-34%) | Same weights + KV | Same |
| 256K raw tok/s (8.1x verbose) | `Nanbeige4.1-3B-Q6_K_M` | `q8_0 / q8_0` | 12,133 MiB | 883 MiB | 914 / 86.6 | 1,041 / 44.0 | 220K: 260 / 8.1 | PPL `46.83` (vs `36.07`) | 18.8% / 81.2% (21.9K tok) |

All numbers above use `build-p100-fa` with `-ngl 99 -np 1 --fit off --cache-ram 0 -fa on -b 2048` (`-ub 1024` at 128K, `-ub 512` at 256K). Speeds are in tokens/sec (`pp` = prompt processing, `tg` = token generation). Note: `Q6_K + q8_0/q8_0` (`15,643 MiB` VRAM, `-ub 512`) also fits at 128K with 43.0 / 21.0 tok/s and estimated combined KLD ~`0.024`.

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
<summary>All 9 KV cache formats table (VRAM, speed, and WikiText-2 KLD)</summary>

Speed measured via `llama-bench` (`Q4_K_M`, `-fa 1 -ub 1024`). Paired KL-divergence measured via `llama-perplexity --kl-divergence` on `Nanbeige4.3-3B-Q8_0` over 120 chunks of `wiki.test.raw` (`-c 512`, 30,720 evaluated predictions) against `f16/f16` KV.

| KV format (`K / V`) | 128K KV VRAM | 256K KV VRAM | `pp1024 @ 0K` | `tg128 @ 0K` | `pp1024 @ 16K` | `tg128 @ 16K` | Mean KLD vs `f16` | Same top-1 | P100 speed tier |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :--- |
| `f16 / f16` | 22.00 GiB | 44.00 GiB | 811.8 | 78.0 | 319.0 | 46.8 | `0.0000` (base) | 100.0% | OOM at 128K |
| `q8_0 / q8_0` | 11.69 GiB | 23.38 GiB | 787.9 | 62.1 | 373.0 | 31.6 | `0.0081 +/- 0.0008` | 98.15% | Fast tier (128K) |
| `q8_0 / q5_1` | 9.97 GiB | 19.94 GiB | 795.4 | 57.5 | 300.0 | 30.7 | `0.0193 +/- 0.0013` | 96.37% | Slow (-20% pp) |
| `q8_0 / q4_0` | 8.94 GiB | 17.88 GiB | 802.7 | 59.2 | 363.8 | 31.9 | `0.0485 +/- 0.0023` | 93.48% | Fast tier (128K headroom) |
| `f8_e4m3 / f8_e4m3` (upstream) | 11.00 GiB | 22.00 GiB | 747.6 | 40.2 | 210.0 | 23.0 | `0.0622 +/- 0.0023` | 90.14% | Upstream only (slow) |
| `q5_1 / q5_1` | 8.25 GiB | 16.50 GiB | 804.2 | 55.7 | 298.9 | 25.9 | `0.0652 +/- 0.0025` | 92.28% | Slow (-20% pp, -19% tg) |
| `q5_0 / q5_0` | 8.25 GiB | 16.50 GiB | 821.9 | 56.2 | 297.4 | 28.7 | `0.0663 +/- 0.0026` | 91.92% | Slow (-20% pp) |
| `q5_0 / q4_0` | 7.22 GiB | 14.44 GiB | 782.9 | 56.9 | 299.7 | 30.1 | `0.0817 +/- 0.0029` | 90.53% | Slow (-20% pp) |
| `q4_0 / q4_0` | 6.19 GiB | 12.38 GiB | 778.8 | 61.5 | 371.8 | 32.0 | `0.1437 +/- 0.0038` | 86.88% | Fast tier (256K) |

</details>

## 128K context (`-c 131072`) and `dflash2` speculative decoding

![Long-context scaling from 4K to 160K and dflash2 speculative decoding crossover](charts/02_context_scaling_and_dflash2.png)

Pure-VRAM decode on `Nanbeige4.3-3B` scales linearly with filled context (~46 tok/s at 4K, ~22 at 32K, ~9 at 105K, ~6.3 at 160K) with synthetic passkey retrieval passing throughout. Because the P100 lacks `dp4a`, 3-bit `IQ3_M` and `IQ3_S` decode slower than both `Q4_K_M` and `Q6_K`. `dflash2` helps at 4K (`59.5 tok/s` at `n-max=2`) and then loses 20% to 34% at 32K to 105K because `ggml-cuda/fattn.cu` (lines 870 to 906) drops out of `BEST_FATTN_KERNEL_VEC` whenever `Q->ne[1] > 2`, dequantizing all 44 KV layers to FP16 on every verification step.

<details>
<summary>Full 128K server matrix (20 weight quant and KV configs, no drafter)</summary>

All server tests ran over HTTP `/v1/chat/completions` on `build-p100-fa` with `-ngl 99 -np 1 --fit off --cache-ram 0 -fa on`, generating 128 tokens at `temperature=0` with a synthetic passkey placed at 50% prompt depth.

| Config | Weight size | `-ub` | Idle / peak VRAM | Peak RSS | 4K (`pp` / `tg`) | 32K (`pp` / wall / `tg`) | 32K passkey |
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
| `Nanbeige4.1-3B Q6_K_M` + `q8_0/q8_0` | 3.01 GiB | 1024 | 7,551 / 7,781 MiB | 852 MiB | 1,536.6 / 86.7 | 1,038.4 (28.9s) / 42.4 | In `<think>` only (truncated @ 2048t) |

On a dedicated re-test with `max_tokens=2048`, `Nanbeige4.1-3B` found the exact passkey in `reasoning_content` at both 4K and 32K, but exhausted all 2,048 tokens before closing `</think>` to emit final `content` (on a bare "State ONLY the passcode" prompt at 4K it emitted `content` after 710 tokens).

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
| `Q6_K` `q4/q4` + `dflash2-Q8` `n-max=4` *(re-tested)* | 12,145 MiB | 1,262 MiB | 617.6 / 48.6 (73/213) | 350.4 / 14.2 (62/252) | -33.6% slower |
| `Q8_0` `q4/q4` + `dflash2-Q4` `n-max=4` | OOM | - | - | - | - |
| `Q6_K` `q8/q5_1` + `ngram-cache` | 13,847 MiB | 1,099 MiB | 705.7 / 18.3 (5/56) | 294.2 / 7.6 (36/160) | -63.5% slower |
| `upstream-fa`: `Q6_K` `q4/q4` + `draft-dflash2` | 12,603 MiB | 1,287 MiB | 555.9 / 30.9 (65/241) | 194.0 / 12.8 (63/250) | -40.2% slower |

Note: the initial `dflash2-Q8` 4K sweep run hit a transient anomaly (`72.0 / 4.1` in `results/128k_matrix.json`); the clean re-test in `results/eval_16prompt_and_retests.json` confirmed `617.6 / 48.6` at 4K and `350.4 / 14.2` at 32K.

</details>

<details>
<summary>Deep ~105K filled-context results (<code>105,127</code> actual tokens)</summary>

| Config (`-c 131072`) | Peak VRAM | Peak RSS | Prefill speed and wall time | Decode at 105K | 105K passkey |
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

| Config (`-c 262144`, `-ngl 99`) | `-ub` | Idle / peak VRAM | Peak RSS | 4K (`pp` / `tg`) | 32K (`pp` / wall / `tg`) | Deep context (`pp` / wall / `tg`) | Passkey |
| :--- | ---: | :---: | ---: | :---: | :---: | :---: | :---: |
| `NB4.3 Q4_K_M` + `q4_0/q4_0` | 512 | 15,311 / 15,579 MiB | 922 MiB | 615.2 / 45.6 | 346.1 (86.7s) / 22.3 | - | PASS (4K, 32K) |
| `NB4.3 Q4_K_M` + `q4_0/q4_0` | 256 | 15,267 / 15,497 MiB | 897 MiB | 534.2 / 45.6 | 300.9 (99.8s) / 22.3 | - | PASS (4K, 32K) |
| `NB4.3 Q6_K` + `q4_0/q4_0` | 256 | 16,035 / 16,265 MiB (4 MiB free) | 1,014 MiB | 591.3 / 42.5 | 320.6 (93.6s) / 21.2 | - | PASS (4K, 32K) |
| `NB4.3 Q5_K_M` + `q4_0/q4_0` | 256 | 15,835 / 16,065 MiB | 873 MiB | 580.6 / 42.3 | 319.6 (93.9s) / 21.4 | - | PASS (4K, 32K) |
| `NB4.3 IQ4_XS` + `q4_0/q4_0` | 512 | 15,073 / 15,341 MiB | 857 MiB | 627.7 / 42.8 | 347.3 (86.4s) / 22.0 | 160K: 108.7 (24.6m) / 6.3 | PASS at 160K |
| `NB4.3 IQ3_M` + `q4_0/q4_0` | 512 | 14,845 / 15,113 MiB | 795 MiB | 609.5 / 40.1 | 347.0 (86.5s) / 21.3 | - | PASS (4K, 32K) |
| `NB4.3 IQ3_S` + `q4_0/q4_0` | 512 | 14,645 / 14,913 MiB | 797 MiB | 605.3 / 40.8 | 357.8 (83.9s) / 21.5 | - | PASS (4K, 32K) |
| `NB4.1 Q6_K_M` + `q8_0/q8_0` | 1024 | 11,903 / 12,133 MiB | 883 MiB | 914.3 / 86.6 | 1,041.1 (28.8s) / 44.0 | 64K: 604 / 25.4; 220K: 260.1 (14.1m) / 8.1 | Truncated @ 128t (unverified @ 220K) |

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

## Quantization fidelity: WikiText-2 KL-divergence and 16-prompt smoke test

![WikiText-2 paired KL-divergence across weight quants, KV formats, and combined configs](charts/04_wikitext2_kld_weights_and_kv.png)

- **Paired WikiText-2 KLD separates every quant cleanly.** Across 120 chunks (`30,720` evaluated predictions against `Q8_0 f16/f16`, standard errors `±0.0008` to `±0.0053`), weight quants order strictly monotonically: `Q6_K` (`0.0161`) < `Q5_K_M` (`0.0290`) < official QAT `Q4_K_M` (`0.0821`) < community `IQ4_XS` (`0.1465`) < `IQ3_M` (`0.2903`) < `IQ3_S` (`0.4197`).
- **Official `Q4_K_M` is nearly 2x closer to `Q8_0` than community `IQ4_XS`.** Nanbeige's QAD + Online RL-QAT quantization cuts mean KLD from `0.1465` to `0.0821` and lifts top-1 agreement from `83.1%` to `88.9%`.
- **Higher weights + `q8_0/q4_0` KV beats `Q4_K_M + q8_0/q8_0` on fidelity at 128K.** `Q8_0 + q8_0/q4_0` (`0.0485` KLD, 13.8 GiB) and `Q6_K + q8_0/q4_0` (`0.0622` KLD, 13.2 GiB) both land significantly closer to `Q8_0 f16/f16` than `Q4_K_M + q8_0/q8_0` (`0.0838` KLD, 15.2 GiB) while using 1.4 to 2.0 GiB less VRAM.
- **K-cache is ~4x more sensitive than V-cache, and `q8_0/q4_0` beats FP8 (`f8_e4m3`).** On `Q8_0`, `q8_0/q5_1` is `0.0193` KLD vs `q5_1/q5_1` at `0.0652`, and `q8_0/q4_0` (`0.0485` KLD) beats `f8_e4m3/f8_e4m3` (`0.0622` KLD) while using less VRAM and running ~1.7x faster on Pascal. Quantizing K to `q4_0` (`q4_0/q4_0`) triples KV KLD to `0.1437`, driving `Q4_K_M + q4_0/q4_0` (256K) to `0.1906` KLD.
- **Why the 16-prompt smoke test alone is not enough:** Once we fixed LaTeX grading (`\frac{1}{9}`) and raised thinking budgets to `4,096` tokens, all `Nanbeige4.3-3B` quants saturated at `14/16` to `16/16` (`IQ3_S` hit `16/16` by burning 72% more thinking tokens: 4,654 vs 2,697). `Nanbeige4.1-3B` reached `13/16` (`81.2%`), proving its real problem is **8.1x token verbosity** (`21,949` tokens, still truncating 2 prompts at 4,096 tokens) plus higher WikiText-2 PPL (`46.83` vs `36.07`) and ignoring `enable_thinking=False`.

<details>
<summary>Full WikiText-2 KLD and 16-prompt smoke test table (all 8 models and combined configs)</summary>

WikiText-2 KLD ran on 120 chunks of `wiki.test.raw` (`-c 512`, `30,720` evaluated predictions, `Q8_0 f16/f16` reference PPL = `36.07 +/- 0.79`). The 16-prompt smoke test ran at `temperature=0` with `max_tokens=256` (no-think) and `max_tokens=4096` (thinking).

| Model / config | Size | Source | WikiText-2 KLD vs `Q8_0 f16` | Same top-1 | 16-prompt (no-think) | 16-prompt (thinking) | Thinking tokens (16 prompts) |
| :--- | ---: | :--- | :---: | :---: | :---: | :---: | ---: |
| `NB4.3 Q8_0` (`f16/f16` KV) | 4.13 GiB | Official | `0.0000` (PPL `36.07 ± 0.79`) | 100.0% | - | - | - |
| `NB4.3 Q8_0` (`q8_0/q4_0` KV) | 4.13 GiB | Official | `0.0485 +/- 0.0023` | 93.48% | 12/16 (75.0%) | 15/16 (93.8%) | 2,779 |
| `NB4.3 Q6_K` (`f16/f16` KV) | 3.47 GiB | Official (QAT) | `0.0161 +/- 0.0010` | 96.12% | - | - | - |
| `NB4.3 Q6_K` (`q8_0/q4_0` KV) | 3.47 GiB | Official (QAT) | `0.0622 +/- 0.0026` | 91.77% | 12/16 (75.0%) | 14/16 (87.5%) | 2,422 |
| `NB4.3 Q5_K_M` (`f16` / `q8_0/q4_0`) | 3.16 GiB | Community (`maternion`) | `0.0290 +/- 0.0013` (`f16`) | 93.59% | 12/16 (75.0%) | 14/16 (87.5%) | 2,436 |
| `NB4.3 Q4_K_M` (`f16/f16` KV) | 2.60 GiB | Official (QAT) | `0.0821 +/- 0.0023` | 88.89% | - | - | - |
| `NB4.3 Q4_K_M` (`q8_0/q8_0` KV) | 2.60 GiB | Official (QAT) | `0.0838 +/- 0.0023` | 88.72% | 12/16 (75.0%) | 15/16 (93.8%) | 2,697 |
| `NB4.3 Q4_K_M` (`q4_0/q4_0` KV) | 2.60 GiB | Official (QAT) | `0.1906 +/- 0.0042` | 83.23% | 11/16 (68.8%) | 15/16 (93.8%) | 2,589 |
| `NB4.3 IQ4_XS` (`f16` / `q8_0/q8_0`) | 2.31 GiB | Community (`maternion`) | `0.1465 +/- 0.0029` (`f16`) | 83.14% | 11/16 (68.8%) | 14/16 (87.5%) | 2,672 |
| `NB4.3 IQ3_M` (`f16` / `q8_0/q8_0`) | 2.02 GiB | Community (`maternion`) | `0.2903 +/- 0.0043` (`f16`) | 76.71% | 11/16 (68.8%) | 15/16 (93.8%) | 3,226 |
| `NB4.3 IQ3_S` (`f16` / `q8_0/q8_0`) | 1.83 GiB | Community (`maternion`) | `0.4197 +/- 0.0053` (`f16`) | 71.38% | 11/16 (68.8%) | 16/16 (100.0%) | 4,654 (+72%) |
| `NB4.1 Q6_K_M` (`f16` / `q8_0/q8_0`) | 3.01 GiB | Community (`Mungert`) | PPL `46.83 ± 1.10` (`f16`) | N/A | 3/16 (13 trunc) | 13/16 (2 trunc) | 21,949 (8.1x) |

</details>

## Model files tested

- Official `Q4_K_M`, `Q6_K`, `Q8_0`: [Nanbeige/Nanbeige4.3-3B-GGUF](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF)
- Community `Q5_K_M`, `IQ4_XS`, `IQ3_M`, `IQ3_S`: [maternion/Nanbeige4.3-3B-GGUF](https://huggingface.co/maternion/Nanbeige4.3-3B-GGUF)
- `dflash2` draft weights (`Q4_K_M`, `Q8_0`): [aj9o9/Nanbeige4.3-3B-Dflash2-GGUF](https://huggingface.co/aj9o9/Nanbeige4.3-3B-Dflash2-GGUF)
- `Nanbeige4.1-3B-Q6_K_M`: [Mungert/Nanbeige4.1-3B-GGUF](https://huggingface.co/Mungert/Nanbeige4.1-3B-GGUF)

## Methodology and reproducing the tests

Every number above comes from four reproducible stages in `scripts/` ([build_p100_fa.sh](scripts/build_p100_fa.sh), [bench_long_context.py](scripts/bench_long_context.py), [eval_quality.py](scripts/eval_quality.py)), with raw JSON outputs preserved in `results/`.

<details>
<summary>Which tests are industry standards vs custom checks?</summary>

- **Industry standard (`llama.cpp` ecosystem):** `llama-bench` (Stage 1) and WikiText-2 paired KL-divergence + perplexity via `llama-perplexity --kl-divergence` on `wikitext-2-raw/wiki.test.raw` (Stage 3). Paired KLD is the primary quantization-fidelity metric used across `llama.cpp`, `ik_llama.cpp`, and community GGUF releases because corpus variance cancels out across identical token positions.
- **Standard concept, synthetic variant:** Long-context passkey retrieval (Stage 2) tests exact recall at 50% depth inside repeated filler text. It verifies KV cache integrity and real memory/speed scaling at 4K to 160K, though it is simpler than multi-needle or non-repeating essay benchmarks such as RULER.
- **Custom smoke test (not an industry benchmark):** The 16-prompt knowledge/reasoning/coding suite (Stage 4) is a small deterministic check for instruction following, thinking-mode compliance, and token verbosity, not a replacement for MMLU, GPQA, or SWE-bench.

</details>

<details>
<summary>0. Engine build (<code>sm_60</code> with 9 FlashAttention KV pairs)</summary>

Both engines were compiled from source for CUDA `sm_60` (`CMAKE_CUDA_ARCHITECTURES=60`, `GGML_CUDA_FA=ON`):

- `build-p100-fa`: [Kmic-68/llama.cpp](https://github.com/Kmic-68/llama.cpp) (`p100-moe`, commit `a85436b`) built with [scripts/build_p100_fa.sh](scripts/build_p100_fa.sh), which checks out `a85436b` by default and passes `-DGGML_CUDA_FA_QUANTS="q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16;q8_0-q5_1;q5_1-q5_1;q8_0-q4_0;q5_0-q5_0;q5_0-q4_0"`.
- `llama-upstream` / `build-upstream-fa`: [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (`master`, commit `2ed8d09`), built with the same flags plus `f8_e4m3-f8_e4m3`.

</details>

<details>
<summary>1. Kernel microbenchmarks (<code>llama-bench</code>)</summary>

- **What it does:** Runs `llama-bench` on `Nanbeige4.3-3B-Q4_K_M` with `-p 1024 -n 128` at context depths `-d 0`, `-d 16384`, and `-d 32768`, varying one parameter at a time: engine binary, FlashAttention (`-fa 0` vs `-fa 1`), microbatch (`-ub 256/512/1024/2048`), batch (`-b 2048/4096`), CPU threads (`-t 4/8/12`), and KV formats (`-ctk`/`-ctv` across all 9 pairs).
- **What it tests for:** Raw CUDA prefill (`pp1024`) and decode (`tg128`) throughput without HTTP, chat-template, or sampling overhead.
- **Command:**

```bash
./build-p100-fa/bin/llama-bench -m ./Nanbeige4.3-3B-Q4_K_M.gguf \
  -fa 1 -b 2048 -ub 1024 -ctk q8_0 -ctv q8_0 -p 1024 -n 128 -d 0,16384,32768
```

</details>

<details>
<summary>2. End-to-end 128K and 256K server matrix and RAM offload tests</summary>

- **What it does:** [scripts/bench_long_context.py](scripts/bench_long_context.py) launches a fresh `llama-server` instance per configuration (`-np 1 --fit off --cache-ram 0 -fa on`), polls `/health` until loaded, records idle VRAM (`nvidia-smi`) and host RSS (`ps`), and sends `/v1/chat/completions` requests at target lengths (4K, 32K, 105K, 160K, or 220K tokens) with `temperature=0.0` and `max_tokens=128`. Each prompt embeds a unique verification passcode at 50% depth inside filler text and records `prompt_per_second`, `predicted_per_second`, wall time, peak VRAM, peak RSS, and passkey hits in `content` and `reasoning_content` separately.
- **What it tests for:** Real memory ceilings under full 128K/256K allocation, cold prefill and deep-context decode scaling, synthetic passkey retrieval under quantized KV, speculative decoding impact (`dflash2` and `ngram-cache`), and system RAM offload penalties (`-ngl`, `-ot`, `-nkvo`).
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
<summary>3. WikiText-2 perplexity and paired KL-divergence (<code>llama-perplexity</code>)</summary>

- **What it does:** Downloads the standard `ggml-org/ci` WikiText-2 test split (`wikitext-2-raw/wiki.test.raw`, SHA-256 `173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08`). Generates FP16 reference logits (~10.2 GB on disk) for 120 chunks (`-c 512`, `30,720` evaluated predictions) using `Nanbeige4.3-3B-Q8_0.gguf` (`f16/f16` KV), then evaluates `--kl-divergence` against those saved logits for every weight quant, every KV cache format on `Q8_0`, and the combined 128K/256K configs. `Nanbeige4.1-3B-Q6_K_M` (different architecture/model) is measured by standard 120-chunk WikiText-2 perplexity.
- **What it tests for:** Direct next-token probability distribution drift (`Mean KLD`, `Median KLD`, `99% KLD`, `Same top p`, `RMS Δp`) caused by weight quantization, KV cache quantization, and their combination, with sub-0.005 standard error.
- **Commands:**

```bash
# 1. Save Q8_0 f16/f16 reference logits (requires ~10.2 GB free disk)
./build-p100-fa/bin/llama-perplexity \
  -m ./Nanbeige4.3-3B-Q8_0.gguf -f ./wiki.test.raw \
  -ngl 99 -fa on -c 512 -b 512 -ub 512 -ctk f16 -ctv f16 \
  --chunks 120 --save-all-logits base_q8_f16.kld

# 2. Measure paired KLD for any weight quant or KV format
./build-p100-fa/bin/llama-perplexity \
  -m ./Nanbeige4.3-3B-Q4_K_M.gguf -f ./wiki.test.raw \
  -ngl 99 -fa on -c 512 -b 512 -ub 512 -ctk q8_0 -ctv q8_0 \
  --chunks 120 --kl-divergence --kl-divergence-base base_q8_f16.kld
```

</details>

<details>
<summary>4. Custom 16-prompt smoke test (knowledge, reasoning, coding)</summary>

- **What it does:** [scripts/eval_quality.py](scripts/eval_quality.py) runs 16 deterministic (`temperature=0.0`) prompts over `/v1/chat/completions` and grades each `content` response by regex (accepting both plain fractions and LaTeX `\frac{...}{...}`): 6 factual questions (`K1` to `K6`), 5 math/logic problems (`R1` to `R5`), and 5 technical prompts (`C1` to `C5`). Every model runs in both non-thinking mode (`enable_thinking=False`, `max_tokens=256`) and thinking mode (`enable_thinking=True`, `max_tokens=4096`), recording `passed`, `wrong`, `truncated_empty` (hit token cap mid-thought), `finish_reason`, and total completion tokens.
- **What it tests for:** Instruction compliance, whether a model obeys `enable_thinking=False`, and thinking-token efficiency (exposing `Nanbeige4.1-3B`'s 8.1x verbosity and `IQ3_S`'s +72% extra thinking tokens).
- **Command:**

```bash
python3 scripts/eval_quality.py \
  --server ./build-p100-fa/bin/llama-server \
  --model ./Nanbeige4.3-3B-Q4_K_M.gguf \
  --ctk q8_0 --ctv q8_0 --thinking
```

</details>

<details>
<summary>What to look out for when reproducing (measurement caveats)</summary>

- **Use paired KLD on `wiki.test.raw`, not small custom PPL snippets.** An earlier 20-chunk PPL check on local docs/code had +/-5.5% error bars where `Q4_K_M` and `Q8_0` overlapped inside noise. Paired WikiText-2 KLD over 120 chunks (`30,720` tokens) cuts standard error to `±0.0008` to `±0.0053` and orders every quant monotonically.
- **Note the KLD reference base.** All KLD numbers use `Nanbeige4.3-3B-Q8_0` (`f16/f16` KV) as the reference rather than `BF16` (`Q8_0` is typically `< 0.0005` KLD from `BF16`, well below all measured deltas here).
- **Lock `llama-server` memory and timeout flags.** Default `--cache-ram 8192` copies multi-GB KV snapshots to host RAM; default multi-slot allocation multiplies KV size; `--fit on` can silently offload layers or fail to measure draft models; `-ub 2048` adds 352 MiB VRAM and doubles `CUDA_Host` to 608 MiB; and the default 600-second HTTP timeout drops cold 100K+ prefills partway through.
- **Always quantize draft KV when testing `dflash2`, and measure beyond 4K.** Omitting `-ctkd`/`-ctvd` makes `dflash2` allocate 2,560 MiB of FP16 KV at 128K. On `sm_60`, `dflash2` looks faster at 4K (`59.5` vs `45.3` tok/s) while regressing 32K and 105K by 20% to 34% due to the `Q->ne[1] > 2` fallback in `ggml-cuda/fattn.cu`.
- **Give thinking models ample token headroom and grade LaTeX.** Under a 1,024-token cap, `Nanbeige4.1-3B` truncated 7 of 16 prompts mid-thought (43.8%); raising the cap to 4,096 tokens lifted it to 13/16 (81.2%) while proving its real bottleneck is 8.1x token verbosity (21,949 tokens). Plain regexes like `1/9` also reject valid LaTeX `\frac{1}{9}` outputs.
- **Wait for full process exit between sweep runs.** Back-to-back server launches on the same port can race against a dying process and record false failures; wait until the socket is free before starting the next config.

</details>

<details>
<summary>Raw JSON outputs in <code>results/</code></summary>

- [results/128k_matrix.json](results/128k_matrix.json): full 128K server sweep across quants, KV pairs, `dflash2`, `ngram-cache`, and 105K deep-context runs.
- [results/256k_matrix.json](results/256k_matrix.json): full 256K pure-VRAM, 160K/220K deep-context, and RAM offload (`-nkvo`, `-ot`, `-ngl`) runs.
- [results/wikitext2_kld.json](results/wikitext2_kld.json): 120-chunk `wiki.test.raw` paired KL-divergence and top-1 agreement across all 7 `Nanbeige4.3-3B` weight quants, all 9 KV cache formats, combined 128K/256K configs, and `Nanbeige4.1-3B` WikiText-2 PPL.
- [results/eval_16prompt_and_retests.json](results/eval_16prompt_and_retests.json): fixed 16-prompt smoke test (all 8 models + `Q4_K_M q4/q4`, both modes, full per-prompt answers and token counts) plus the `dflash2-Q8` 4K/32K and `Nanbeige4.1-3B` 4K/32K passkey re-tests.

</details>
