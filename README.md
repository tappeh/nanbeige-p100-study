# Nanbeige 3B on Tesla P100 (16 GB): Long-Context, KV Cache & Quantization Study

An end-to-end benchmark of **Nanbeige4.3-3B** and **Nanbeige4.1-3B** at 128K and 256K context on a single 16 GB NVIDIA Tesla P100 (`sm_60`). Covers Pascal-tuned `llama.cpp` builds, 9 KV cache formats, weight quantization fidelity (WikiText-2 paired KL-divergence), `dflash2` speculative decoding, and pure-VRAM vs. system-RAM offload.

> **Why a 3B model is tricky on 16 GB VRAM:** Nanbeige4.3-3B is a 22-layer **looped transformer** (`num_loops: 2`) that runs its stack twice per token without sharing KV cache—effectively **44 full-attention layers** with no sliding window. Unquantized FP16 KV takes **22.0 GiB at 128K** and **44.0 GiB at 256K**, making KV quantization mandatory on a 16 GB card.
>
> **Practical Pascal ceiling:** On a P100 (no Tensor Cores), Nanbeige4.3-3B is snappiest at **16K–32K** (22–60 tok/s). Cold prefills scale quadratically (~6s at 4K, ~84s at 32K, ~11 min at 105K, ~24.6 min at 160K); for fast 128K–256K prefills you want an `sm_80+` GPU (RTX 3090/4090/5090).

![Tesla P100 Decision Map: Fidelity vs. Speed & VRAM Fit](charts/00_hero_pareto_and_vram.png)

---

## TL;DR: Which setup should you run?

All winners run **100% in VRAM** on `build-p100-fa` ([scripts/build_p100_fa.sh](scripts/build_p100_fa.sh)) using under 1.1 GiB of host RAM.

| Goal | Weights + KV (`K/V`) | Peak VRAM *(of 15.9 GiB)* | Decode (`4K` / `32K`) | Fidelity vs. `Q8_0 f16` | Pick this when... |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **128K Max Fidelity** | `Q8_0` + `q8_0/q4_0` | **13.5 GiB** *(2.4 free)* | 38.7 / 20.6 tok/s | **93.5% top-1** (`0.049` KLD) | You want top quality + VRAM headroom |
| **128K Balanced** | `Q6_K` + `q8_0/q4_0` | **12.9 GiB** *(3.0 free)* | 42.1 / 21.3 tok/s | **91.8% top-1** (`0.062` KLD) | Best all-rounder (9.0 tok/s @ 105K) |
| **128K Fastest** | `Q4_K_M` + `q8_0/q8_0` | **14.9 GiB** *(1.0 free)* | **46.2 / 22.2 tok/s** | **88.7% top-1** (`0.084` KLD) | Speed matters most; official QAT holds up well |
| **256K Pure VRAM** | `Q4_K_M` + `q4_0/q4_0` | **15.2 GiB** *(0.7 free)* | 45.6 / 22.3 tok/s | 83.2% top-1 (`0.191` KLD) | You need 256K without a 6x–37x RAM slowdown |
| **Short (<8K) Speed** | `Q4_K_M` + `dflash2-Q4` | **10.7 GiB** *(5.2 free)* | **59.5** / 17.9 tok/s | Same as base | Prompts stay ≤4K *(hurts speed past 4K)* |

*Units: `1 GiB = 1,024 MiB`. Usable P100 VRAM is `16,269 MiB` (`15.89 GiB`). `Q6_K + q8_0/q8_0` (`15.3 GiB`, `-ub 512`) also fits 128K at 43.0 / 21.0 tok/s.*

### Ready-to-run `llama-server` commands

First build the Pascal-tuned binary with all 9 FlashAttention KV pairs: `./scripts/build_p100_fa.sh`

```bash
# 1) 128K Max Fidelity (Q8_0 + q8_0/q4_0 KV — 13.5 GiB VRAM, 0.049 KLD)
./build-p100-fa/bin/llama-server -m ./Nanbeige4.3-3B-Q8_0.gguf \
  -ngl 99 -np 1 -c 131072 -fa on -ctk q8_0 -ctv q4_0 \
  -b 2048 -ub 1024 --fit off --cache-ram 0 --timeout 2400

# 2) 128K Fastest (Official QAT Q4_K_M + q8_0/q8_0 KV — 14.9 GiB VRAM, 46.2 / 22.2 tok/s)
./build-p100-fa/bin/llama-server -m ./Nanbeige4.3-3B-Q4_K_M.gguf \
  -ngl 99 -np 1 -c 131072 -fa on -ctk q8_0 -ctv q8_0 \
  -b 2048 -ub 1024 --fit off --cache-ram 0 --timeout 2400

# 3) 256K Pure VRAM (Official QAT Q4_K_M + q4_0/q4_0 KV — 15.2 GiB VRAM, 22.3 tok/s @ 32K)
./build-p100-fa/bin/llama-server -m ./Nanbeige4.3-3B-Q4_K_M.gguf \
  -ngl 99 -np 1 -c 262144 -fa on -ctk q4_0 -ctv q4_0 \
  -b 2048 -ub 512 --fit off --cache-ram 0 --timeout 2400
```

> **Why these flags are non-negotiable on a 16 GB VM:** `--cache-ram 0` stops `llama-server` from copying 8 GiB of KV snapshots into host RAM; `-np 1` prevents multi-slot KV multiplication; `--fit off` stops silent CPU offloading; `-ub 1024` (or `512` at 256K) avoids `-ub 2048`'s extra 352 MiB VRAM + 608 MiB `CUDA_Host` buffer; `--timeout 2400` keeps long cold prefills from dropping at the default 600s cap.

---

## 1. Engine Build & KV Cache Speed

![Engine build speedup and 9-way KV cache throughput on Tesla P100](charts/01_engine_and_kv_speed.png)

- **`p100-moe` is 1.55x–2.01x faster than upstream `llama.cpp` on Pascal:** Compiling [Kmic-68/llama.cpp](https://github.com/Kmic-68/llama.cpp) (`p100-moe`, commit `a85436b`) with 9 FlashAttention KV pairs doubles 32K prefill (`242` vs `120` tok/s) and lifts decode by ~1.6x everywhere.
- **Stick to `q8_0` and `q4_0` KV on `sm_60`:** `q8_0/q8_0`, `q4_0/q4_0`, and `q8_0/q4_0` all sit in the fast Pascal FlashAttention tier (~364–373 pp / 32 tg at 16K). Every 5-bit KV format (`q5_0`, `q5_1`) drops prefill by **~20%**, and upstream `f8_e4m3` is both slower and worse on KLD.
- **FlashAttention (`-fa on`) is mandatory:** Turning it off slashes 16K decode by **5.6x** (`46.7` → `8.3` tok/s). Microbatch `-ub 1024` peaks on throughput (`-ub 2048` is slightly slower and uses more RAM/VRAM).

<details>
<summary>Raw tables: Engine shootout, flag sweeps (-fa / -ub / -b / -t), and all 9 KV formats</summary>

### Engine shootout (`llama-bench`, `Nanbeige4.3-3B-Q4_K_M`, `-fa 1 -ub 1024 -b 2048`)

| Engine | KV type | `pp1024 @ 0K` | `tg128 @ 0K` | `pp1024 @ 16K` | `tg128 @ 16K` | `pp1024 @ 32K` | `tg128 @ 32K` |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `build-p100-fa` | `q4_0/q4_0` | 862.5 | 61.7 | 389.4 | 32.1 | 241.7 | 21.7 |
| `build-p100-fa` | `q8_0/q8_0` | 838.4 | 62.1 | 374.6 | 31.9 | 232.9 | 21.6 |
| `llama-upstream` | `q8_0/q8_0` | 756.0 | 39.8 | 208.9 | 21.1 | 123.2 | 14.3 |
| `llama-upstream` | `q4_0/q4_0` | 767.2 | 39.7 | 212.2 | 20.1 | 120.4 | 13.8 |
| `build-upstream-fa` | `f8_e4m3/f8_e4m3` | 747.6 | 40.2 | 210.0 | 23.0 | - | - |
| **Speedup (`p100-fa` vs `upstream`)** | `q4_0/q4_0` | **1.12x** | **1.55x** | **1.84x** | **1.60x** | **2.01x** | **1.57x** |

### FlashAttention, microbatch (`-ub`), batch (`-b`), and thread (`-t`) sweep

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

### All 9 KV cache formats (VRAM, speed on `Q4_K_M`, KLD on `Q8_0`)

| KV format (`K / V`) | 128K KV VRAM | 256K KV VRAM | `pp1024 @ 0K` | `tg128 @ 0K` | `pp1024 @ 16K` | `tg128 @ 16K` | Mean KLD vs `f16` | Same top-1 | P100 tier |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :--- |
| `f16 / f16` | 22.00 GiB | 44.00 GiB | 811.8 | 78.0 | 319.0 | 46.8 | `0.0000` (base) | 100.0% | OOM at 128K |
| `q8_0 / q8_0` | 11.69 GiB | 23.38 GiB | 787.9 | 62.1 | 373.0 | 31.6 | `0.0081 ± 0.0008` | 98.15% | Fast tier (128K) |
| `q8_0 / q5_1` | 9.97 GiB | 19.94 GiB | 795.4 | 57.5 | 300.0 | 30.7 | `0.0193 ± 0.0013` | 96.37% | Slow (-20% pp) |
| `q8_0 / q4_0` | 8.94 GiB | 17.88 GiB | 802.7 | 59.2 | 363.8 | 31.9 | `0.0485 ± 0.0023` | 93.48% | Fast tier (128K headroom) |
| `f8_e4m3 / f8_e4m3` (upstream) | 11.00 GiB | 22.00 GiB | 747.6 | 40.2 | 210.0 | 23.0 | `0.0622 ± 0.0023` | 90.14% | Upstream only (slow) |
| `q5_1 / q5_1` | 8.25 GiB | 16.50 GiB | 804.2 | 55.7 | 298.9 | 25.9 | `0.0652 ± 0.0025` | 92.28% | Slow (-20% pp, -19% tg) |
| `q5_0 / q5_0` | 8.25 GiB | 16.50 GiB | 821.9 | 56.2 | 297.4 | 28.7 | `0.0663 ± 0.0026` | 91.92% | Slow (-20% pp) |
| `q5_0 / q4_0` | 7.22 GiB | 14.44 GiB | 782.9 | 56.9 | 299.7 | 30.1 | `0.0817 ± 0.0029` | 90.53% | Slow (-20% pp) |
| `q4_0 / q4_0` | 6.19 GiB | 12.38 GiB | 778.8 | 61.5 | 371.8 | 32.0 | `0.1437 ± 0.0038` | 86.88% | Fast tier (256K) |

</details>

---

## 2. Long-Context Scaling & Why `dflash2` Backfires Past 4K

![Long-context scaling from 4K to 160K and dflash2 speculative decoding crossover](charts/02_context_scaling_and_dflash2.png)

- **Predictable decode scaling, passing passkeys up to 160K:** Pure-VRAM decode scales cleanly with KV bandwidth (~46 tok/s at 4K → ~22 at 32K → ~9 at 105K → 6.3 at 160K), with 50%-depth passkey retrieval passing on every `Nanbeige4.3-3B` run. Multi-turn follow-ups reuse the cached prefix in slot 0.
- **`dflash2` helps at 4K (+31%), then hurts by 20%–34% at 32K–105K:** On `sm_60`, `ggml-cuda/fattn.cu` (lines 870–906) leaves the in-place quantized VEC kernel whenever `Q->ne[1] > 2`, dequantizing all 44 KV layers to FP16 on every verification step. `ngram-cache` is worse (-63.5%).
- **3-bit `IQ3` quants decode slower than `Q4_K_M` and `Q6_K`:** Because the P100 lacks `dp4a` integer dot-product instructions, extra dequantization overhead makes `IQ3_M` and `IQ3_S` slower *and* much lower quality.

<details>
<summary>Raw tables: Full 128K matrix (20 configs), speculative decoding (dflash2 / ngram), and 105K runs</summary>

### Full 128K server matrix (`build-p100-fa`, `-ngl 99 -np 1 --fit off --cache-ram 0 -fa on`)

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
| `Nanbeige4.1-3B Q6_K_M` + `q8_0/q8_0` | 3.01 GiB | 1024 | 7,551 / 7,781 MiB | 852 MiB | 1,536.6 / 86.7 | 1,038.4 (28.9s) / 42.4 | In `<think>` only (trunc @ 2048t) |

### Speculative decoding (`dflash2` and `ngram-cache` at 128K)

| Config (`-ub 512`, `-ctkd q4_0 -ctvd q4_0`) | Peak VRAM | Peak RSS | 4K (`pp` / `tg` / acc) | 32K (`pp` / `tg` / acc) | vs. no drafter @ 32K |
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

*Note: the initial `dflash2-Q8` 4K sweep run hit a transient anomaly (`72.0 / 4.1` in `results/128k_matrix.json`); the clean re-test in `results/eval_16prompt_and_retests.json` confirmed `617.6 / 48.6` at 4K and `350.4 / 14.2` at 32K.*

### Deep ~105K filled-context results (`105,127` actual tokens)

| Config (`-c 131072`) | Peak VRAM | Peak RSS | Prefill speed and wall time | Decode at 105K | 105K passkey |
| :--- | ---: | ---: | :---: | ---: | :---: |
| `Q6_K` + `q8_0/q4_0` (no drafter) | 13,167 MiB | 1,111 MiB | 159.4 tok/s (11.0 min) | 9.0 tok/s | PASS |
| `Q4_K_M` + `q8_0/q8_0` (no drafter) | 15,215 MiB | 993 MiB | 157.8 tok/s (11.1 min) | 8.9 tok/s | PASS |
| `Q6_K` + `q4_0/q4_0` + `dflash2` (`n-max=4`) | 15,289 MiB | 1,596 MiB | 156.5 tok/s (11.2 min) | 5.9 tok/s (-34%) | PASS (70/224 acc) |
| `Q6_K` + `q8_0/q5_1` (no drafter) | 13,703 MiB | 1,027 MiB | 132.8 tok/s at 98K (hit 600s default timeout) | - | - |

</details>

---

## 3. 256K Context: Pure VRAM vs. System RAM Offload

![256K context pure 16 GB VRAM vs system RAM offload throughput](charts/03_256k_vram_vs_ram_offload.png)

- **256K fits 100% inside 16 GB VRAM:** `Nanbeige4.3-3B-Q4_K_M` + `q4_0/q4_0` KV (`-ub 512`) peaks at **15.2 GiB** (`15,579 MiB`, 690 MiB free) and only 922 MiB host RAM, holding **22.3 tok/s** at 32K. Deepest verified passkey run: **160K filled** on `IQ4_XS` at `6.3 tok/s` (PASS).
- **Never spill layers or KV to system RAM:** Moving KV to RAM (`-nkvo`), offloading FFN layers (`-ot`), or spilling even 4 of 44 layers (`-ngl 40` down to `-ngl 22`) collapsed decode by **6x to 37x** (`0.6`–`3.6` tok/s).
- **The 256K fidelity tradeoff:** Fitting 256K in VRAM forces 4-bit Keys (`q4_0/q4_0`), which pushes combined KLD to `0.191` (`83.2%` top-1)—usable for long-document retrieval, but noticeably noisier than 128K `q8_0` Keys.

<details>
<summary>Raw tables: Pure-VRAM 256K configs (8 runs) and System RAM offload (-nkvo / -ot / -ngl)</summary>

### Pure 100% VRAM 256K (`-c 262144`, `-ngl 99`)

| Config | `-ub` | Idle / peak VRAM | Peak RSS | 4K (`pp` / `tg`) | 32K (`pp` / wall / `tg`) | Deep context (`pp` / wall / `tg`) | Passkey |
| :--- | ---: | :---: | ---: | :---: | :---: | :---: | :---: |
| `NB4.3 Q4_K_M` + `q4_0/q4_0` | 512 | 15,311 / 15,579 MiB | 922 MiB | 615.2 / 45.6 | 346.1 (86.7s) / 22.3 | - | PASS (4K, 32K) |
| `NB4.3 Q4_K_M` + `q4_0/q4_0` | 256 | 15,267 / 15,497 MiB | 897 MiB | 534.2 / 45.6 | 300.9 (99.8s) / 22.3 | - | PASS (4K, 32K) |
| `NB4.3 Q6_K` + `q4_0/q4_0` | 256 | 16,035 / 16,265 MiB (4 MiB free) | 1,014 MiB | 591.3 / 42.5 | 320.6 (93.6s) / 21.2 | - | PASS (4K, 32K) |
| `NB4.3 Q5_K_M` + `q4_0/q4_0` | 256 | 15,835 / 16,065 MiB | 873 MiB | 580.6 / 42.3 | 319.6 (93.9s) / 21.4 | - | PASS (4K, 32K) |
| `NB4.3 IQ4_XS` + `q4_0/q4_0` | 512 | 15,073 / 15,341 MiB | 857 MiB | 627.7 / 42.8 | 347.3 (86.4s) / 22.0 | 160K: 108.7 (24.6m) / 6.3 | PASS at 160K |
| `NB4.3 IQ3_M` + `q4_0/q4_0` | 512 | 14,845 / 15,113 MiB | 795 MiB | 609.5 / 40.1 | 347.0 (86.5s) / 21.3 | - | PASS (4K, 32K) |
| `NB4.3 IQ3_S` + `q4_0/q4_0` | 512 | 14,645 / 14,913 MiB | 797 MiB | 605.3 / 40.8 | 357.8 (83.9s) / 21.5 | - | PASS (4K, 32K) |
| `NB4.1 Q6_K_M` + `q8_0/q8_0` | 1024 | 11,903 / 12,133 MiB | 883 MiB | 914.3 / 86.6 | 1,041.1 (28.8s) / 44.0 | 64K: 604 / 25.4; 220K: 260.1 (14.1m) / 8.1 | Trunc @ 128t (unverified @ 220K) |

### System RAM offload at 256K (`-c 262144`, `-ub 512`)

| Strategy | Model + KV | Peak VRAM | Peak host RAM | 4K (`pp` / `tg`) | 16K/32K (`pp` / `tg`) | vs. pure VRAM |
| :--- | :--- | ---: | ---: | :---: | :---: | :---: |
| Pure VRAM baseline (`-ngl 99`) | `Q4_K_M` + `q4_0/q4_0` | 15,579 MiB | 922 MiB | 615.2 / 45.6 | 346.1 / 22.3 (32K) | 1.0x |
| `-nkvo` (100% RAM KV, GPU weights) | `Q4_K_M` + `q4_0/q4_0` | 3,155 MiB | 13,593 MiB | 534.4 / 5.9 | 412.0 / 3.6 (16K) | 6x slower |
| `-nkvo` (100% RAM KV, GPU weights) | `Q6_K` + `q4_0/q4_0` | 3,923 MiB | 13,202 MiB | 428.1 / 5.5 | 429.3 / 3.6 (16K) | 6x slower |
| `-ot` (FFN L16-21 + output on CPU) | `Q6_K` + `q4_0/q4_0` | 15,803 MiB | 4,067 MiB | 552.6 / 4.0 | 340.2 / 3.5 (32K) | 6.4x slower |
| `-ot` (FFN L12-21 + output on CPU) | `Q8_0` + `q4_0/q4_0` | 16,259 MiB | 4,625 MiB | OOM / dropped | - | Unstable |
| `-ngl 40` (4 of 44 layers on CPU) | `Q6_K` + `q4_0/q4_0` | 15,105 MiB | 3,079 MiB | 559.9 / 5.1 | 330.1 / 3.1 (32K) | 7.2x slower |
| `-ngl 36` (8 layers on CPU) | `Q6_K` + `q4_0/q4_0` | 13,957 MiB | 4,685 MiB | 508.3 / 3.0 | 318.1 / 1.8 (32K) | 12x slower |
| `-ngl 34` (10 layers on CPU) | `Q8_0` + `q4_0/q4_0` | 14,031 MiB | 5,708 MiB | 465.8 / 2.3 | 302.7 / 1.5 (32K) | 15x slower |
| `-ngl 30` (14 layers on CPU) | `Q4_K_M` + `q5_1/q5_1` | 14,229 MiB | 8,006 MiB | 429.8 / 1.7 | 234.3 / 0.8 (32K) | 28x slower |
| `-ngl 22` (22 layers on CPU) | `Q4_K_M` + `q8_0/q8_0` | 14,803 MiB | 15,208 MiB | 407.6 / 1.3 | 265.2 / 0.6 (32K) | 37x slower |

</details>

---

## 4. Quantization Fidelity: WikiText-2 KL-Divergence

![WikiText-2 paired KL-divergence across weight quants, KV formats, and combined configs](charts/04_wikitext2_kld_weights_and_kv.png)

- **Bigger weights + `q8_0/q4_0` KV beats `Q4_K_M + q8_0/q8_0` on fidelity *and* VRAM:** `Q8_0 + q8_0/q4_0` (`0.049` KLD, 13.5 GiB) and `Q6_K + q8_0/q4_0` (`0.062` KLD, 12.9 GiB) both stay closer to `Q8_0 f16/f16` than `Q4_K_M + q8_0/q8_0` (`0.084` KLD, 14.9 GiB) while freeing 1.4–2.0 GiB of VRAM.
- **Official QAT `Q4_K_M` is nearly 2x cleaner than community `IQ4_XS`:** Nanbeige's QAD + Online RL-QAT quantization cuts weight KLD from `0.147` to `0.082` (`88.9%` vs `83.1%` top-1). Drop to 3-bit (`IQ3_M` / `IQ3_S`) and KLD explodes to `0.290`–`0.420`.
- **Protect K-cache first; `q8_0/q4_0` beats FP8 everywhere:** K-cache is ~4x more sensitive than V-cache (`q8_0/q5_1` = `0.019` vs `q5_1/q5_1` = `0.065`). Pairing 8-bit Keys with 4-bit Values (`q8_0/q4_0`, `0.049` KLD) beats `f8_e4m3` (`0.062` KLD) while using less VRAM and running ~1.7x faster on Pascal.

---

## 5. Smoke Test & Why `Nanbeige4.1-3B` Loses in Wall-Clock Time

![16-prompt thinking smoke test and token verbosity comparison](charts/05_smoke_test_and_verbosity.png)

- **`Nanbeige4.1-3B` is faster per token, but 2.5x–4x slower per answer:** Across 16 deterministic prompts (`max_tokens=4096`), it burned **21,949 tokens** (**8.1x** `NB4.3 Q4_K_M`'s 2,697 tokens), still truncated 2 prompts mid-thought (`13/16`), had worse WikiText-2 perplexity (`46.83` vs `36.07`), and ignored `enable_thinking=False`.
- **Small smoke tests saturate—paired KLD tells the real story:** Once LaTeX answers (`\frac{1}{9}`) were graded properly, every `NB4.3` quant hit `14/16`–`16/16`. Even `IQ3_S` scored `16/16`—by rambling **+73% more tokens** (`4,654` vs `2,697`) despite severe `0.420` KLD drift.

<details>
<summary>Raw table: Full WikiText-2 KLD and 16-prompt smoke test (all 8 models + combined configs)</summary>

WikiText-2 KLD ran on 120 chunks of `wiki.test.raw` (`-c 512`, `30,720` predictions; `Q8_0 f16/f16` reference PPL = `36.07 ± 0.79`). The 16-prompt smoke test ran at `temperature=0` with `max_tokens=256` (no-think) and `max_tokens=4096` (thinking).

| Model / config | Size | Source | WikiText-2 KLD vs `Q8_0 f16` | Same top-1 | 16-prompt (no-think) | 16-prompt (thinking) | Thinking tokens (16 prompts) |
| :--- | ---: | :--- | :---: | :---: | :---: | :---: | ---: |
| `NB4.3 Q8_0` (`f16/f16` KV) | 4.13 GiB | Official | `0.0000` (PPL `36.07 ± 0.79`) | 100.0% | - | - | - |
| `NB4.3 Q8_0` (`q8_0/q4_0` KV) | 4.13 GiB | Official | `0.0485 ± 0.0023` | 93.48% | 12/16 (75.0%) | 15/16 (93.8%) | 2,779 |
| `NB4.3 Q6_K` (`f16/f16` KV) | 3.47 GiB | Official (QAT) | `0.0161 ± 0.0010` | 96.12% | - | - | - |
| `NB4.3 Q6_K` (`q8_0/q4_0` KV) | 3.47 GiB | Official (QAT) | `0.0622 ± 0.0026` | 91.77% | 12/16 (75.0%) | 14/16 (87.5%) | 2,422 |
| `NB4.3 Q5_K_M` (`f16` / `q8_0/q4_0`) | 3.16 GiB | Community (`maternion`) | `0.0290 ± 0.0013` (`f16`) | 93.59% | 12/16 (75.0%) | 14/16 (87.5%) | 2,436 |
| `NB4.3 Q4_K_M` (`f16/f16` KV) | 2.60 GiB | Official (QAT) | `0.0821 ± 0.0023` | 88.89% | - | - | - |
| `NB4.3 Q4_K_M` (`q8_0/q8_0` KV) | 2.60 GiB | Official (QAT) | `0.0838 ± 0.0023` | 88.72% | 12/16 (75.0%) | 15/16 (93.8%) | 2,697 |
| `NB4.3 Q4_K_M` (`q4_0/q4_0` KV) | 2.60 GiB | Official (QAT) | `0.1906 ± 0.0042` | 83.23% | 11/16 (68.8%) | 15/16 (93.8%) | 2,589 |
| `NB4.3 IQ4_XS` (`f16` / `q8_0/q8_0`) | 2.31 GiB | Community (`maternion`) | `0.1465 ± 0.0029` (`f16`) | 83.14% | 11/16 (68.8%) | 14/16 (87.5%) | 2,672 |
| `NB4.3 IQ3_M` (`f16` / `q8_0/q8_0`) | 2.02 GiB | Community (`maternion`) | `0.2903 ± 0.0043` (`f16`) | 76.71% | 11/16 (68.8%) | 15/16 (93.8%) | 3,226 |
| `NB4.3 IQ3_S` (`f16` / `q8_0/q8_0`) | 1.83 GiB | Community (`maternion`) | `0.4197 ± 0.0053` (`f16`) | 71.38% | 11/16 (68.8%) | 16/16 (100.0%) | 4,654 (+73%) |
| `NB4.1 Q6_K_M` (`f16` / `q8_0/q8_0`) | 3.01 GiB | Community (`Mungert`) | PPL `46.83 ± 1.10` (`f16`) | N/A | 3/16 (13 trunc) | 13/16 (2 trunc) | 21,949 (8.1x) |

</details>

---

## Test Machine & Model Files

- **Hardware:** NVIDIA Tesla P100 PCIe 16 GB (`16,269 MiB` usable, Pascal `sm_60`, 732 GB/s HBM2, no Tensor Cores, no `dp4a`, PCIe Gen2 x16) · 12 vCPUs (x86-64 AVX2/FMA) · 17 GiB RAM + 11 GiB swap
- **Software:** Ubuntu 26.04.1 LTS (Linux 7.0.0-44-generic) · NVIDIA driver 580.196.07 · CUDA 12.4.131 · Test date: December 10, 2026
- **Weights tested:**
  - Official `Q4_K_M`, `Q6_K`, `Q8_0`: [Nanbeige/Nanbeige4.3-3B-GGUF](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF)
  - Community `Q5_K_M`, `IQ4_XS`, `IQ3_M`, `IQ3_S`: [maternion/Nanbeige4.3-3B-GGUF](https://huggingface.co/maternion/Nanbeige4.3-3B-GGUF)
  - `dflash2` draft weights (`Q4_K_M`, `Q8_0`): [aj9o9/Nanbeige4.3-3B-Dflash2-GGUF](https://huggingface.co/aj9o9/Nanbeige4.3-3B-Dflash2-GGUF)
  - `Nanbeige4.1-3B-Q6_K_M`: [Mungert/Nanbeige4.1-3B-GGUF](https://huggingface.co/Mungert/Nanbeige4.1-3B-GGUF)

---

## Methodology, Reproducing & Caveats

All scripts live in `scripts/` ([build_p100_fa.sh](scripts/build_p100_fa.sh), [bench_long_context.py](scripts/bench_long_context.py), [eval_quality.py](scripts/eval_quality.py), [generate_charts.py](scripts/generate_charts.py)) and all raw outputs are preserved in `results/`.

<details>
<summary>Which tests are industry standards vs. custom checks?</summary>

- **Industry standard (`llama.cpp` ecosystem):** `llama-bench` (Stage 1) and WikiText-2 paired KL-divergence + perplexity via `llama-perplexity --kl-divergence` on `wikitext-2-raw/wiki.test.raw` (Stage 3). Paired KLD cancels corpus variance across identical token positions.
- **Standard concept, synthetic variant:** Long-context passkey retrieval (Stage 2) checks exact recall at 50% depth inside repeated filler text to verify KV integrity and real memory/speed scaling at 4K–160K (simpler than multi-needle benchmarks like RULER).
- **Custom smoke test:** The 16-prompt suite (Stage 4) checks instruction compliance, `enable_thinking=False` adherence, and thinking-token verbosity; it is not a replacement for MMLU, GPQA, or SWE-bench.

</details>

<details>
<summary>Reproduce Stages 0–4 (build, microbench, long-context server, WikiText-2 KLD, smoke test)</summary>

### 0. Engine build (`sm_60` + 9 FlashAttention KV pairs)

- `build-p100-fa`: [Kmic-68/llama.cpp](https://github.com/Kmic-68/llama.cpp) (`p100-moe`, commit `a85436b`) via [scripts/build_p100_fa.sh](scripts/build_p100_fa.sh) (`CMAKE_CUDA_ARCHITECTURES=60`, `GGML_CUDA_FA=ON`, `-DGGML_CUDA_FA_QUANTS="q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16;q8_0-q5_1;q5_1-q5_1;q8_0-q4_0;q5_0-q5_0;q5_0-q4_0"`).
- `llama-upstream` / `build-upstream-fa`: [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (`master`, commit `2ed8d09`), same flags plus `f8_e4m3-f8_e4m3`.

### 1. Kernel microbenchmarks (`llama-bench`)

```bash
./build-p100-fa/bin/llama-bench -m ./Nanbeige4.3-3B-Q4_K_M.gguf \
  -fa 1 -b 2048 -ub 1024 -ctk q8_0 -ctv q8_0 -p 1024 -n 128 -d 0,16384,32768
```

### 2. End-to-end 128K / 256K server matrix & offload tests

```bash
python3 scripts/bench_long_context.py \
  --server ./build-p100-fa/bin/llama-server \
  --model ./Nanbeige4.3-3B-Q4_K_M.gguf \
  --ctx 131072 --ctk q8_0 --ctv q8_0 --ub 1024 \
  --lengths 4096 32000 105000
```

Pass extra flags after `--extra` for offload (`--extra -ngl 40` / `-nkvo`) or `dflash2` (`--extra -md ./dflash2-Q4_K_M.gguf --spec-type draft-dflash --spec-draft-n-max 4 -ctkd q4_0 -ctvd q4_0`; use `--spec-type draft-dflash2` on upstream).

### 3. WikiText-2 paired KL-divergence (`llama-perplexity`)

Uses `ggml-org/ci` `wikitext-2-raw/wiki.test.raw` (SHA-256 `173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08`).

```bash
# 1. Save Q8_0 f16/f16 reference logits (~10.2 GB disk)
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

### 4. 16-prompt smoke test & chart generation

```bash
python3 scripts/eval_quality.py \
  --server ./build-p100-fa/bin/llama-server \
  --model ./Nanbeige4.3-3B-Q4_K_M.gguf \
  --ctk q8_0 --ctv q8_0 --thinking

python3 scripts/generate_charts.py
```

</details>

<details>
<summary>Measurement caveats & pitfalls to watch out for</summary>

- **Use paired KLD on `wiki.test.raw`, not small custom PPL snippets:** An earlier 20-chunk PPL check had ±5.5% error bars where `Q4_K_M` and `Q8_0` overlapped inside noise. 120-chunk paired KLD cuts standard error to `±0.0008`–`±0.0053`.
- **KLD reference base:** All KLD numbers compare against `Nanbeige4.3-3B-Q8_0 (f16/f16 KV)` rather than `BF16` (`Q8_0` is typically `< 0.0005` KLD from `BF16`, well below all deltas measured here).
- **Lock `llama-server` memory and timeout flags:** Default `--cache-ram 8192`, multi-slot allocation, `--fit on`, `-ub 2048`, and the 600s timeout each caused OOMs, silent CPU offloads, or dropped 100K+ prefills during sweeps.
- **Always quantize `dflash2` draft KV (`-ctkd`/`-ctvd`), and test past 4K:** Omitting `-ctkd`/`-ctvd` allocates 2,560 MiB of FP16 draft KV at 128K. Short 4K tests look 31% faster while 32K–105K regress by 20%–34%.
- **Give thinking models ample headroom and grade LaTeX:** Under a 1,024-token cap, `Nanbeige4.1-3B` truncated 7/16 prompts (43.8%); raising the cap to 4,096 lifted it to 13/16 (81.2%) while exposing its 8.1x verbosity. Plain regexes like `1/9` also reject valid `\frac{1}{9}`.
- **Wait for full process exit between sweep runs:** Back-to-back launches on the same port can race against a dying server process.

</details>

<details>
<summary>Raw JSON outputs in <code>results/</code></summary>

- [results/128k_matrix.json](results/128k_matrix.json): full 128K server sweep across quants, KV pairs, `dflash2`, `ngram-cache`, and 105K deep-context runs.
- [results/256k_matrix.json](results/256k_matrix.json): full 256K pure-VRAM, 160K/220K deep-context, and RAM offload (`-nkvo`, `-ot`, `-ngl`) runs.
- [results/wikitext2_kld.json](results/wikitext2_kld.json): 120-chunk `wiki.test.raw` paired KL-divergence and top-1 agreement across all 7 `Nanbeige4.3-3B` weight quants, all 9 KV formats, combined 128K/256K configs, and `Nanbeige4.1-3B` WikiText-2 PPL.
- [results/eval_16prompt_and_retests.json](results/eval_16prompt_and_retests.json): fixed 16-prompt smoke test (all 8 models + `Q4_K_M q4/q4`, both modes, full per-prompt answers and token counts) plus `dflash2-Q8` 4K/32K and `Nanbeige4.1-3B` 4K/32K passkey re-tests.

</details>
