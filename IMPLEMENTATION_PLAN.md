# SVT-AV1 Vulkan Compute Hybrid Offload — Implementation Plan

> **Repository:** `SVT-AV1_hybrid/`  
> **Upstream Base:** `SVT-AV1 v4.3.1-g534665c` (commit `997cac9`)  
> **Primary Target:** **Preset 5 (`--preset 5`) @ 1080p**, 100% **bit-exact** output vs. baseline  
> **Baseline Binary:** `OriginalBin/ffmpeg_builds/SvtAv1EncApp` (built from clean `997cac9` with exact `FFmpeg-Builds` `linux64` flags: `SVT_AV1_LTO=OFF, PGO=OFF, NATIVE=OFF, ENABLE_STACK_PROTECTOR=ON`). *Historical `h_v2.32`–`h_v3.1` runs used `OriginalBin/lto_on_pgo_off/` (`LTO=ON, PGO=OFF, NATIVE=ON, SP=ON`) at 15W TDP; `h_v0.x`–`h_v2.31` used `OriginalBin/lto_off_pgo_off/` (`LTO=OFF, PGO=OFF`) at 12W TDP.*  
> **Hybrid Output Dir:** `HybridBin/` (built with **`LTO=ON, PGO=OFF, ENABLE_STACK_PROTECTOR=OFF, NATIVE=OFF`** via `tools/hybrid_bench/build_hybrid.sh`; PGO dropped due to ~10.6 min build time and mixed target content; `NATIVE=OFF` kept everywhere to streamline portability, `~0.23%–0.30%` user CPU vs `NATIVE=ON`).  
> **TDP Lock:** **15W** (`PL1=PL2=15000000` µW, `Tau=100s`). Build/profile/bench power-lock commands are documented in [README.md](README.md#building--packaging).  
> **Hybrid Versioning:** `h_v*.*` (starting at `h_v0.1`), printed both in `--help` and alongside `SVT [version]: SVT-AV1 Encoder Lib ...` at runtime.  
> **Live Pipeline Status & Reverted Experiments:** [OPTIMIZATION_STATUS.md](OPTIMIZATION_STATUS.md)
> **Doc Split:** Live CPU breakdown, remaining `AVX2` items, and **all reverted experiments** live in [OPTIMIZATION_STATUS.md](OPTIMIZATION_STATUS.md) (never duplicate them here). Initial design/roadmap (`§2`–`§6`) and `h_v0.4`–`h_v2.31` (12W / `LTO=OFF`) are archived in [docs/HISTORY_12W.md](docs/HISTORY_12W.md). Log new versions here concisely (what shipped, why, SHA-256, bench delta) and put reverted trials in `OPTIMIZATION_STATUS.md` Section 4.

---

## 1. Target Hardware & Bit-Exact Capability Snapshot

| Component | Spec / Vulkan Capability | Design Impact |
|---|---|---|
| **CPU** | Intel Core i7-1185G7 (Tiger Lake-LP, 4C/8T, **AVX-512F/BW/VL/VNNI/VBMI**, 12 MiB L3) | 4 physical cores saturate quickly on M0–M6, **but** already run AVX-512 for several hot kernels. |
| **iGPU** | Intel Iris Xe (TGL GT2, 96 EUs), **Vulkan 1.4.354 / Mesa 26.2.1** | Strong wide integer SIMD throughput; shares LPDDR4x bandwidth & package TDP with CPU. |
| **Memory** | Unified memory: `memoryTypes[2]` = `DEVICE_LOCAL \| HOST_VISIBLE \| HOST_COHERENT \| HOST_CACHED` (`0x000f`) + `VK_EXT_external_memory_host` | **Zero-copy** shared buffers eliminate PCIe copy overhead. |
| **Integer ISA** | `shaderInt8`, `shaderInt16`, `shaderInt64`, `storageBuffer8BitAccess`, `storageBuffer16BitAccess`, **`integerDotProduct4x8BitPacked*`** (`dp4a`), `subgroupSize = 32` (`BALLOT`/`SHUFFLE`/`ARITHMETIC`/`CLUSTERED`/`QUAD`/`ROTATE`), **48 KiB SLM**, `bufferDeviceAddress = true` | Exact bit-for-bit integer arithmetic matching C/AVX2/AVX-512; fast hardware `dp4a` and subgroup reductions. |
| **Critical Limit** | **`shaderFloat64 = false`** | Any IEEE-754 `double` solver (SGR 2×2 solve, Wiener linear solve, `ransac`, `noise_model`) **must stay on CPU**. |

### Key Architectural Principles for Guaranteed Bit-Exactness
- Use **exact integer arithmetic** (`int8`/`uint8`/`int16`/`int32`/`int64`/`uint64`) matching SVT-AV1's C/SIMD rounding, shifts, and clamping.
- Preserve **deterministic reduction and tie-breaking order** matching CPU loop order (e.g., strict `<` in raster `(y, x)` order — pack `(cost << tie_bits) | cand_idx` when using parallel `argmin`).
- Keep tiny IEEE-754 `double` solvers on CPU (`< 20 ns`/unit), offloading only the heavy pixel/matrix-accumulation kernels to Vulkan.
- **Frame-level command batching:** Submit 1–3 command buffers per frame/plane rather than tiny per-block dispatches, overlapping iGPU execution with CPU encoding via SVT-AV1's existing FIFO pipeline.

---

## 2–6. Initial Design, CLI, Tooling & Archived History

> *Superseded planning sections (`§2`–`§6`, `h_v0.1`–`h_v0.3`) and `h_v0.4`–`h_v2.31` (12W / `LTO=OFF`) live verbatim in [docs/HISTORY_12W.md](docs/HISTORY_12W.md).*
> - **Current CLI flags, build/dist/verify/profile/bench commands & release guide:** [README.md](README.md)
> - **Live 100% pipeline CPU breakdown, remaining `AVX2` symbols & reverted experiments:** [OPTIMIZATION_STATUS.md](OPTIMIZATION_STATUS.md)

---

## Tooling & Profiler Reference

### Profiler Metrics: `SIGPROF` `samples` vs Probe `M`
- **`SIGPROF` `samples`:** `prof_sigprof.c` arms a `1 ms` (`1,000,000 ns`, `1,000 Hz`) `CLOCK_THREAD_CPUTIME_ID` timer per thread and records the executing instruction pointer (`PC`) each tick. **1 sample ≈ 1 ms of CPU time** on one thread (normal run-to-run noise is roughly `10–30` samples per function).
- **Probe `M`:** Used in earlier inline `RDTSC` cycle-counter probes (e.g., `OB simple = 6,538.1M` = `6,538.1 million` CPU cycles summed across all threads, **not** million calls). Note: earlier `_Atomic` loop probes could inflate inner-loop readings due to contention, which is why we switched to `SIGPROF` sampling.

| Metric | Unit | Approximate Meaning at ~1.9–2.3 GHz |
|---|---|---|
| `SIGPROF` `samples` | 1 ms CPU ticks | `1,000 samples ≈ 1.0 s` total CPU time (all threads) |
| Probe `M` | 1,000,000 CPU cycles | `1,900M ≈ 1.0 s` (12W) / `2,300M ≈ 1.0 s` (15W) total CPU time (all threads) |

> For `build_hybrid.sh`, `verify_dist.sh`, `profile_p5_1080p.sh`, `verify_bitexact.sh`, `bench_p5_1080p.sh`, and `prof_*.py` usage, see [README.md](README.md#building--packaging).

---

## 57. `h_v2.32` — Switch to `LTO=ON, PGO=OFF` Baseline & 15W TDP Lock

### Changes
1. **Build & Benchmark Transition (`LTO=ON, PGO=OFF` + 15W TDP Lock):**
   - Built clean upstream baseline **`OriginalBin/lto_on_pgo_off/`** (formerly `OriginalBin_LTO_on_PGO_off/`) from commit `997cac9` (`--enable-lto --disable-pgo`, default `ENABLE_STACK_PROTECTOR=ON`, `stack_chk_fail=1`, `8.0M`).
   - Dropped `PGO=ON` after measuring clean build times: `LTO=OFF, PGO=OFF` = **`134.98s` (`2m 15s`)** vs `LTO=ON, PGO=ON` (`H_10s.y4m` training) = **`637.37s` (`10m 37s`, `472.2%`, `4.72×` slower)**, with no representative mixed training corpus.
   - *(LTO linkage fix already amended into `h_v2.31` `7b11d6b`: changed `static` → `visibility("hidden")` on `convolve_x_sr_w8_16_vnni` and `jnt_convolve_x_w8_16_vnni` in `convolve_2d_avx512icl.c`.)*
2. **`tools/hybrid_bench/build_hybrid.sh`:**
   - Switched to `--enable-lto --disable-pgo` (keeps `-DENABLE_STACK_PROTECTOR=OFF`, `stack_chk_fail=0`).
   - Added `fan_yoga_gen6 level 7` + `cpuguard clear-override-conf-flag` before build, and `EXIT`-trapped restore (`fan_yoga_gen6 level 3`, `cpuguard set 15 15 100 --override-conf`, `sleep 2`) after build.
3. **`tools/hybrid_bench/bench_p5_1080p.sh` & `verify_bitexact.sh`:**
   - Switched default `BASE_DIR` to `OriginalBin/lto_on_pgo_off/` (overridable via `BASE_DIR=...`).
4. **`Source/API/EbSvtAv1Enc.h`:** bumped `SVT_AV1_HYBRID_VERSION` to `h_v2.32`.
5. **`IMPLEMENTATION_PLAN.md`:** updated baseline/build/TDP rules to `OriginalBin/lto_on_pgo_off/` + 15W TDP lock, moved **Tooling & Profiler Reference** right after `§6. Risk Checklist`, removed `(h_v2.25)` from its heading, and updated its contents.

### Verified 15W Benchmarks (`H_10s.y4m` only, Preset 5, CRF 34, `OriginalBin/lto_on_pgo_off` vs `HybridBin`)
- **Quick check (`WARMUP=1`, `RUNS=3`, `h_v2.31_lto_15w_quick`, `69s`):**
  - PL1=PL2=`15000000` µW, `2303 → 2272 MHz`, `76.5 → 76.4°C`, 0 outliers, Bit-exact: YES
  - Wall: `8.9200 → 8.0800s` (**90.58%**, **10.40% faster**); FPS: `28.458 → 31.519` (**110.76%**, **10.76% faster**); User CPU: `57.29 → 51.32s` (**89.58%**, **11.63% faster**, `5.97s` saved).
- **Official 10-round benchmark (`WARMUP=2`, `RUNS=10`, `h_v2.32`, `204s`):**
  - PL1=PL2=`15000000` µW, `2302 → 2309 MHz`, **`74.8 → 74.8°C`**, **0 outliers**, **Bit-exact: YES** (`be178d39abd6ba73...`), `vk_stage_prof=0`, `stack_chk_fail=0`
  - **Wall: `8.7550 → 7.9350s` (90.63%, 10.33% faster; best round `7.87s`!)**
  - **FPS: `28.995 → 32.035` (110.49%, 10.49% faster; peak `32.298 fps`!)**
  - **User CPU: `56.60 → 50.70s` (89.58%, 11.64% faster; `5.90s` saved; best round `50.53s`!)**

### Isolated Build-Flag Impact Reference (15W TDP, `H_10s.y4m`, Preset 5, CRF 34, `WARMUP=2`, `RUNS=6`)
All comparisons bit-exact (`be178d39abd6ba73...`), `PL1=PL2=15000000` µW:

| Comparison | Wall (`Base → New`) | FPS (`Base → New`) | User CPU (`Base → New`) |
|---|---|---|---|
| Clean `997cac9`: `LTO=ON` vs `LTO=OFF` (`PGO=OFF`, `SP=ON`) | `9.1450 → 8.8100s` (**96.34%**, **3.80% faster**) | `27.757 → 28.796` (**103.74%**, **3.74% faster**) | `58.46 → 56.48s` (**96.62%**, **3.50% faster**, `1.98s` saved) |
| Clean `997cac9`: `SP=OFF` vs `SP=ON` (`LTO=ON`, `PGO=OFF`) | `9.0250 → 8.9500s` (**99.17%**, **0.84% faster**) | `28.150 → 28.401` (**100.89%**, **0.89% faster**) | `57.12 → 56.61s` (**99.11%**, **0.90% faster**, `0.51s` saved) |
| `HybridBin h_v2.32`: `LTO=ON` vs `LTO=OFF` (`PGO=OFF`, `SP=OFF`) | `8.9450 → 8.6950s` (**97.21%**, **2.88% faster**) | `28.337 → 29.203` (**103.05%**, **3.05% faster**) | `56.93 → 55.45s` (**97.40%**, **2.67% faster**, `1.48s` saved) |
| Clean `997cac9`: `PGO=ON` vs `PGO=OFF` (`LTO=ON`, `SP=ON`) | `8.9000 → 8.6200s` (**96.85%**, **3.25% faster**) | `28.524 → 29.481` (**103.36%**, **3.36% faster**) | `56.50 → 55.07s` (**97.46%**, **2.61% faster**, `1.44s` saved) |

Overall takeaway: **`LTO=ON`** gives **2.7–3.8% faster** consistently across both clean and hybrid builds; **`ENABLE_STACK_PROTECTOR=OFF`** adds **~0.9% faster** (`0.51s` User CPU); **`PGO=ON`** (dropped due to `4.72×` slower clean build time and lack of mixed training corpus) adds **2.6–3.4% faster** (`1.44s` User CPU) on the same clip.

## 58. `h_v2.33` — Static LTO + Vulkan `pc` Linking, Clean RPATH & Split CLI Help
- Fixed static LTO fallback thunk linkage in `convolve_2d_avx512icl.c` (`convolve_x_sr_fallback_vnni`, `jnt_convolve_x_fallback_vnni` non-`static` hidden symbols), added `-lvulkan` to `PC_LIBS_PRIVATE` in `Source/Lib/CMakeLists.txt`, enforced `-DCMAKE_INSTALL_LIBDIR=lib` and `$ORIGIN` RUNPATH in `build_hybrid.sh`, removed leftover `HybridBin/libSvtAv1Enc.a`, added `HYB_TAR` support to `bench_p5_1080p.sh`, and split CLI `--help` into 3 sections plus `[recommended perf flags : ...]` runtime log (packaging-only; no benchmark change).

## 59. `h_v2.34` — Outlined `sad_16_pre_avx512_call`, Compact `optimize_b_fast` & Hot `idiv` Elimination

### Changes
1. **`Source/Lib/ASM_AVX512/compute_sad_intrin_avx512.c`:**
   - Outlined `sad_16_pre_avx512_call` (`__attribute__((noinline))`) inside `svt_sad_loop_16xh_sea_avx512` so `sea_lb16` keeps loop-invariant `s[0..3]` in registers (`ymm12..ymm15`) instead of spilling them under 32-ZMM pressure (`sad_16_pre_avx512_call`: `928 B`, `0` stack refs).
2. **`Source/Lib/Codec/full_loop.c`:**
   - Hoisted `if (bc0_16)` outside the outer loop of `update_coeff_eob_loop_2d_nz_noqm`.
   - Outlined cold non-`TX_CLASS_2D` / `iqmatrix` loops into `noinline` `update_coeff_eob_loop_generic` and `update_coeff_simple_loop_generic` (`0` samples on Preset 5), shrinking `svt_av1_optimize_b_fast.isra.0` from **`22,736 B → 4,880 B` (4.66× smaller)** and **`1,302 → 297` stack refs (4.38× fewer)**.
3. **`Source/Lib/Codec/src_ops_process.c` (`tpl_model_update_b`):**
   - Skipped the `mc_dep_dist` 64-bit `idiv` when numerator factors are `0` (`div_hits: 1 → 0`), and guarded `dst->mc_dep_dist`/`mc_dep_rate` writes with `if (add_dist || add_rate)` (peak sample share dropped `21.4% → 12.3%`).
4. **`Source/Lib/Codec/mcomp.c` & `Source/Lib/Codec/product_coding_loop.c`:**
   - Replaced hot `* 100 / denom` `idiv` compares with exact integer multiply-compares for `round_dev_th` (`div_hits: 2 → 0`, `divs: 24 → 22`), `pre_fp_pme_to_me_cost_th`, `post_fp_pme_to_me_cost_th`, and `mds3_cand_th` (with `~0` overflow guard).
5. **`Source/API/EbSvtAv1Enc.h`:** bumped `SVT_AV1_HYBRID_VERSION` to `"h_v2.34"`.

### Bit-Exact Verification & `SIGPROF` Proof (`H_10s.y4m` + `testsrc2`, Preset 5)
- **6/6 SHA-256 PASS** (`H_10s` CRF 24/32/36 + `testsrc2` CRF 24/32/36; `HybridBin/libSvtAv1Enc.so.4.3.1`: `9,192,880 → 9,184,856 B`, `8,024 B` smaller).
- `SIGPROF` share (`h_v2.33` `36,317` vs `h_v2.34` `41,009`, `drops=0`):
  - `svt_sad_loop_16xh_sea_avx512` + `sad_16_pre_avx512_call`: **`2.04% → 1.79%`** share (**88.1%** of previous share, **13.5% faster** relative share).
  - Combined `optb` family (`eob_2d`, `optb_fast`, `simple_2d`, `ge2`, `refresh_nz_ctx_2d`, `qiq`): **`7.63% → 6.85%`** share (**89.7%** of previous share, **11.5% faster** relative share).
  - `svt_av1_optimize_b_fast.isra.0`: **`1.63% → 0.93%`** share; `update_coeff_eob_loop_2d_nz_noqm`: **`2.17% → 1.87%`** share.

### Verified 15W Interleaved Benchmark (`H_10s.y4m` only, Preset 5, CRF 34, `WARMUP=2`, `RUNS=6`)
- `PL1=PL2=15000000` µW, `2347 → 2313 MHz`, `74.9 → 74.8°C`, **0 outliers**, **Bit-exact: YES** (`be178d39abd6ba73...`)
- **Wall:** `8.8750 → 8.0050s` (**90.20%** of baseline, **10.87% faster**)
- **FPS:** `28.594 → 31.741` (**111.00%** of baseline, **11.00% faster**)
- **User CPU:** `57.15 → 51.02s` (**89.28%** of baseline, **12.01% faster**, `6.13s` saved)

## 60. `h_v2.35` — `vpmaddubsw` `downsample_2d` & Zero-Spill AVX-512 `compute16x_m_sad_anyh`

### Changes
1. **`Source/Lib/ASM_AVX2/transforms_intrin_avx2.c` (`compute_sum`):**
   - Replaced 4× `unpacklo/hi_epi8` + 2× microcoded `vphaddw` in `svt_aom_downsample_2d_avx2` with 2× `vpmaddubsw` by `[1, 1]` (applies to both `decim_step == 2` and `4`).
   - Size `1,200 B → 1,120 B`, `SIGPROF` share `0.24% → 0.20%` (**81.6%** of `h_v2.33` share, **22.6% faster** relative share).
2. **`Source/Lib/ASM_AVX512/compute_sad_intrin_avx512.c` (`svt_nxm_sad_kernel_helper_avx512`):**
   - Replaced `case 16` AVX2 call with zero-spill `noinline` `compute16x_m_sad_anyh_avx512_intrin` (`384 B`, advancing `src`/`ref` row-by-row to eliminate red-zone stride reloads).
   - `svt_nxm_sad_kernel_helper_avx512` shrank to `704 B` with `0` stack refs; combined `nxm_sad + compute16` share dropped `0.91%` (`h_v2.33`) → `0.80%` (`h_v2.35`).
3. **Reverted:** `32x32_dct` stage-1 fusion (see [OPTIMIZATION_STATUS.md §4](OPTIMIZATION_STATUS.md#4-consolidated-tried--reverted--rejected-experiments)).
4. **`Source/API/EbSvtAv1Enc.h`:** bumped `SVT_AV1_HYBRID_VERSION` to `"h_v2.35"`.

### Bit-Exact Verification & 15W Interleaved Benchmark (`H_10s.y4m` + `testsrc2`, Preset 5)
- **Bit-exact SHA-256:** **6/6 PASS** (`H_10s` CRF 24/32/36 + `testsrc2` CRF 24/32/36).
- **15W TDP (`H_10s.y4m`, CRF 34, `WARMUP=2`, `RUNS=6`):** `2327 → 2318 MHz`, `75.2 → 75.2°C`, **Bit-exact: YES** (`be178d39abd6ba73...`; `base r3`/`r6` outliers replaced).
  - **Wall:** `8.9150 → 8.0500s` (**90.30%** of baseline, **10.75% faster**)
  - **FPS:** `28.437 → 31.586` (**111.08%** of baseline, **11.08% faster**)
  - **User CPU:** `57.17 → 50.97s` (**89.16%** of baseline, **12.16% faster**, `6.20s` saved)

## 61. `h_v2.36` — Skip Dead `rec_coeff`/`quant` Copies, Trim TPL `best_coeff` Copy & Early Return in `add_tpl_ref_mv*`

### Changes
1. **`Source/Lib/Codec/product_coding_loop.c` (`copy_txt_data`, `update_tx_cand_bf`):**
   - Skipped `rec_coeff` and `quant` `memcpy`s inside `copy_txt_data` when `eob == 0` (keeping full `tx_width * tx_height * sizeof(uint32_t)` copy when `eob > 0`; partial `eob == 1` copy broke CRF 32/36 due to stale `DCT_DCT` tail coefficients).
   - Guarded depth-1 and depth-2 `rec_coeff`/`quant` `memcpy`s in `update_tx_cand_bf` with `if (cand_bf->y_has_coeff)` (skips up to `32 KB` per `64×64` zero-coeff block).
2. **`Source/Lib/Codec/src_ops_process.c` (`tpl_mc_flow_dispenser_sb_generic`):**
   - Trimmed `memcpy(best_coeff, coeff, sizeof(best_coeff))` to `(size_t)tx_pix_num * sizeof(*best_coeff)` (`4×–16×` smaller on `16×16`/`8×8` blocks).
3. **`Source/Lib/Codec/adaptive_mv_pred.c` (`add_tpl_ref_mv_cached`, `add_tpl_ref_mv_fast`):**
   - Returned early on `ref_mv_stack` match, removing the redundant `idx == cnt` check after `weight += 2`.
4. **`Source/API/EbSvtAv1Enc.h`:** bumped `SVT_AV1_HYBRID_VERSION` to `"h_v2.36"`.

### Bit-Exact Verification & 15W Interleaved Benchmark (`H_10s.y4m` + `testsrc2`, Preset 5)
- **Bit-exact SHA-256:** **6/6 PASS** (`H_10s` CRF 24/32/36 + `testsrc2` CRF 24/32/36).
- `SIGPROF` (`h_v2.35` `39,405` vs `h_v2.36` `39,334`, `drops=0`): `tpl_mc_flow_dispenser_sb_generic` **`1.44% → 1.30%`** share (**90.5%** of previous share); `libc.so.6` `1,002 → 981` samples (**`2.54% → 2.49%`** share).
- **15W TDP (`H_10s.y4m`, CRF 34, `WARMUP=2`, `RUNS=6`):** `2347 → 2342 MHz`, `75.2 → 75.3°C`, **Bit-exact: YES** (`be178d39abd6ba73...`; `hyb r4` outlier replaced on attempt 2).
  - **Wall:** `8.8300 → 7.9500s` (**90.03%** of baseline, **11.07% faster**; best round `7.92s`)
  - **FPS:** `28.735 → 31.918` (**111.08%** of baseline, **11.08% faster**; peak `32.049 fps`)
  - **User CPU:** `57.00 → 50.87s` (**89.25%** of baseline, **12.05% faster**, `6.13s` saved)

## 62. `h_v2.37` — AVX-512BW 10-bit `highbd_dr_prediction_z2`

### Changes
1. **`Source/Lib/ASM_AVX512/intra_pred_avx512.c` (`svt_av1_highbd_dr_prediction_z2_avx512`):**
   - Added `highbd_dr_prediction_z2_hxw_avx512` (32 pixels/step for `W >= 32`, 2 rows/step for `W == 16`) and `highbd_dr_prediction_z2_small_avx512` (8 rows/step for `W == 4`, 4 rows/step for `W == 8`), reusing `z2_interp_avx512`, `z2_left_avx512`, and `z2_left_lanes_mask`.
   - Replaced AVX2's stack round-trip (`base_y_c[16]`) and 32 scalar `movzx` loads per 16 pixels with 4 masked 16-bit loads (`_mm512_maskz_loadu_epi16`) and in-register `_mm512_permutex2var_epi16` table lookups.
   - Falls back to `svt_av1_highbd_dr_prediction_z2_avx2` for `bd >= 12` or `bw < 16` with edge upsampling enabled.
2. **`Source/Lib/Codec/common_dsp_rtcd.h`, `Source/Lib/Codec/common_dsp_rtcd.c`:**
   - Declared and bound `svt_av1_highbd_dr_prediction_z2 = svt_av1_highbd_dr_prediction_z2_avx512` inside `svt_aom_enable_common_avx512_tx_opt()` under `EB_CPU_FLAGS_AVX512BW | EB_CPU_FLAGS_AVX512VL`.
3. **`tools/hybrid_bench/bench_p5_1080p.sh`:**
   - Added `OUTPUT_DEPTH` env override forwarding `--output-depth` to both baseline and hybrid `COMMON_ARGS` for fair 10-bit comparisons.
4. **`Source/API/EbSvtAv1Enc.h`:** bumped `SVT_AV1_HYBRID_VERSION` to `"h_v2.37"`.

> *Reverted `pack_unpack_avx512.c` trial: see [OPTIMIZATION_STATUS.md §4](OPTIMIZATION_STATUS.md#4-consolidated-tried--reverted--rejected-experiments).*

### Bit-Exact Verification & 15W Interleaved Benchmark (`H_10s.y4m` + `testsrc2`, Preset 5, `--output-depth 10`)
- **Bit-exact SHA-256:** **4/4 10-bit PASS** (`H_10s` CRF 24/32/36 + `testsrc2` CRF 34) + **8-bit PASS** (`H_10s` CRF 34).
- `SIGPROF` (`h_v2.36` vs `h_v2.37`, `--output-depth 10`, `drops=0`): `svt_av1_highbd_dr_prediction_z2` **`1,061` (`avx2`, `9,424 B`, `157` stack refs) → `187` (`avx512`, `2,992 B`, `26` stack refs)** (**5.67× faster**, **82.4%** sample reduction).
- **10-bit Baseline (`h_v2.36`, `WARMUP=1`, `RUNS=4`, 15W TDP):** wall `11.4150 → 10.5400s` (**92.33%** of baseline, **8.30% faster**), fps `22.204 → 24.092` (**108.50%**, **8.50% faster**), user CPU `71.81 → 66.15s` (**92.12%**, **8.56% faster**, `5.66s` saved).
- **10-bit `h_v2.37` (`H_10s.y4m`, CRF 34, `--output-depth 10`, `WARMUP=2`, `RUNS=6`, 15W TDP):** `2283 → 2304 MHz`, `74.9 → 74.9°C`, **Bit-exact: YES** (`fd47462b023a6b38...`; `hyb r5` outlier replaced on attempt 1).
  - **Wall:** `11.4900 → 10.5950s` (**92.21%** of baseline, **8.45% faster**)
  - **FPS:** `22.045 → 23.947` (**108.63%** of baseline, **8.63% faster**)
  - **User CPU:** `72.49 → 66.12s` (**91.22%** of baseline, **9.63% faster**, **`6.37s` saved**)

## 63. `h_v2.38` — AVX-512BW 10-bit `highbd_quantize_fp` & `highbd_quantize_b`

### Changes
1. **`Source/Lib/ASM_AVX512/av1_quantize_avx512.c` (`svt_av1_highbd_quantize_fp_avx512`, `svt_aom_highbd_quantize_b_avx512`):**
   - Added 16-wide `int32` AVX-512BW kernels (`2×` AVX2 width) with exact `mm512_mul_shift_epi32` and `mm512_sign_epi32_mask`.
   - Added an all-zero early-skip branch to `hbd_quantize_fp_16` (bypassing 64-bit multiplies, shifts, sign flips, and `iscan` loads on zero blocks) and kept `hbd_quantize_b_16`'s zbin early-skip.
2. **`Source/Lib/Codec/aom_dsp_rtcd.h`, `Source/Lib/Codec/aom_dsp_rtcd.c`:**
   - Declared and bound `svt_aom_highbd_quantize_b` and `svt_av1_highbd_quantize_fp` inside `svt_aom_enable_avx512_tx_opt()` under `CONFIG_ENABLE_HIGH_BIT_DEPTH` and `EB_CPU_FLAGS_AVX512BW | EB_CPU_FLAGS_AVX512VL`.
3. **`Source/API/EbSvtAv1Enc.h`:** bumped `SVT_AV1_HYBRID_VERSION` to `"h_v2.38"`.

### Bit-Exact Verification & 15W Interleaved Benchmark (`H_10s.y4m` + `testsrc2`, Preset 5, `--output-depth 10`)
- **Bit-exact SHA-256:** **4/4 10-bit PASS** (`H_10s` CRF 24/32/36 + `testsrc2` CRF 34).
- `SIGPROF` (`h_v2.37` vs `h_v2.38`, `--output-depth 10`, `drops=0`):
  - `svt_av1_highbd_quantize_fp`: **`595` (`avx2`) → `315` (`avx512`, `816 B`, `0` stack refs)** (**1.89× faster**).
  - `svt_aom_highbd_quantize_b`: **`191` (`avx2`) → `97` (`avx512`, `992 B`, `0` stack refs)** (**1.97× faster**).
- **10-bit `h_v2.38` (`H_10s.y4m`, CRF 34, `--output-depth 10`, `WARMUP=2`, `RUNS=6`, 15W TDP):** `2331 → 2307 MHz`, `75.1 → 75.1°C`, **0 outliers**, **Bit-exact: YES** (`fd47462b023a6b38...`).
  - **Wall:** `11.4850 → 10.5600s` (**91.95%** of baseline, **8.76% faster**; best round `10.52s`)
  - **FPS:** `22.071 → 24.038` (**108.91%** of baseline, **8.91% faster**; peak `24.113 fps`)
  - **User CPU:** `72.38 → 65.72s` (**90.81%** of baseline, **10.12% faster**, **`6.66s` saved**)

## 64. `h_v2.39` — AVX-512BW 10-bit `highbd_convolve_2d_sr` & `highbd_jnt_convolve_2d`

### Changes
1. **`Source/Lib/ASM_AVX512/highbd_convolve_avx512.c` (new, registered in `Source/Lib/ASM_AVX512/CMakeLists.txt`):**
   - Implemented 16-pixel-wide AVX-512BW horizontal and vertical 8-tap separable filters (`svt_av1_highbd_convolve_2d_sr_avx512`, `svt_av1_highbd_jnt_convolve_2d_avx512`) using zero-permute `pair_16rows_avx512` lane layout and 2-row sliding vertical windows (`se[0..3]`/`so[0..3]`).
   - Falls back cleanly to AVX2 for `w < 16 || (w & 15)`.
2. **`Source/Lib/Codec/common_dsp_rtcd.h`, `Source/Lib/Codec/common_dsp_rtcd.c`:**
   - Declared and bound both kernels inside `svt_aom_enable_common_avx512_tx_opt()` under `CONFIG_ENABLE_HIGH_BIT_DEPTH` and `EB_CPU_FLAGS_AVX512BW | EB_CPU_FLAGS_AVX512VL`.
3. **`Source/API/EbSvtAv1Enc.h`:** bumped `SVT_AV1_HYBRID_VERSION` to `"h_v2.39"`.

### Bit-Exact Verification & 15W Interleaved Benchmark (`H_10s.y4m` + `testsrc2`, Preset 5, `--output-depth 10`)
- **Bit-exact SHA-256:** **4/4 10-bit PASS** (`H_10s` CRF 24/32/36 + `testsrc2` CRF 34).
- `SIGPROF` (`h_v2.38` vs `h_v2.39`, `--output-depth 10`, `drops=0`):
  - `svt_av1_highbd_convolve_2d_sr`: **`575` (`avx2`) → `376` (`avx512`, `1,504 B`, `17` stack refs vs `34`)** (**1.53× faster**).
  - `svt_av1_highbd_jnt_convolve_2d`: **`574` (`avx2`, `168` stack refs) → `337` (`avx512`, `58` stack refs)** (**1.70× faster**).
- **10-bit `h_v2.39` (`H_10s.y4m`, CRF 34, `--output-depth 10`, `WARMUP=2`, `RUNS=6`, 15W TDP):** `2308 → 2322 MHz`, `74.8 → 75.1°C`, **Bit-exact: YES** (`fd47462b023a6b38...`; `hyb r2` outlier replaced on attempt 1).
  - **Wall:** `11.4900 → 10.5450s` (**91.78%** of baseline, **8.96% faster**; best round `10.49s`)
  - **FPS:** `22.056 → 24.062` (**109.10%** of baseline, **9.10% faster**; peak `24.198 fps`)
  - **User CPU:** `72.33 → 65.49s` (**90.53%** of baseline, **10.45% faster**, **`6.84s` saved**)

## 65. `h_v2.40` — AVX-512BW 10-bit `full_distortion_kernel16_bits`, `highbd_mse16x16` & `residual_kernel16bit`

### Changes
1. **`Source/Lib/ASM_AVX512/pic_operators_intrin_avx512.c`:**
   - Added `svt_full_distortion_kernel16_bits_avx512` (32-pixel-wide ZMM `vpsubw`/`vpmaddwd`, unified masked tail loop, reduced `sum32_to64_avx512` flushes).
   - Added `svt_residual_kernel16bit_avx512` (32-pixel-wide ZMM `vpsubw` for widths 32/64/128, AVX2 fallback for smaller widths).
   - Added `svt_aom_highbd_mse16x16_avx512` (2 rows/iter ZMM pass, 8 iterations instead of 16 SSE2 iterations).
2. **`Source/Lib/Codec/common_dsp_rtcd.{h,c}`, `Source/Lib/Codec/aom_dsp_rtcd.{h,c}`:**
   - Declared and bound all three kernels under `CONFIG_ENABLE_HIGH_BIT_DEPTH` and `EB_CPU_FLAGS_AVX512BW | EB_CPU_FLAGS_AVX512VL`.
3. **`Source/API/EbSvtAv1Enc.h`:** bumped `SVT_AV1_HYBRID_VERSION` to `"h_v2.40"`.

### Bit-Exact Verification & 15W Interleaved Benchmark (`H_10s.y4m` + `testsrc2`, Preset 5, `--output-depth 10`)
- **Bit-exact SHA-256:** **4/4 10-bit PASS** (`H_10s` CRF 24/32/36 + `testsrc2` CRF 34).
- `SIGPROF` (`h_v2.39` vs `h_v2.40`, `--output-depth 10`, `drops=0`):
  - `svt_aom_highbd_mse16x16`: **`152` (`sse2`) → `120` (`avx512`, `512 B`, `1` stack ref)** (**1.27× faster**).
  - `svt_residual_kernel16bit`: **`143` (`avx2`) → `113` (`avx512`, `1,440 B`, `2` stack refs)** (**1.27× faster**).
  - `svt_full_distortion_kernel16_bits`: **`332` (`avx2`) → `328` (`avx512`, `1,248 B`, `12` stack refs)** (flat; L2 load-latency bound).
- **10-bit `h_v2.40` (`H_10s.y4m`, CRF 34, `--output-depth 10`, `WARMUP=2`, `RUNS=6`, 15W TDP):** `2356 → 2322 MHz`, `74.8 → 74.8°C`, **Bit-exact: YES** (`fd47462b023a6b38...`; `base r4` outlier replaced on attempt 2).
  - **Wall:** `11.4450 → 10.5250s` (**91.96%** of baseline, **8.74% faster**; best round `10.45s`)
  - **FPS:** `22.158 → 24.112` (**108.82%** of baseline, **8.82% faster**; peak `24.288 fps`)
  - **User CPU:** `72.01 → 65.11s` (**90.40%** of baseline, **10.62% faster**, **`6.90s` saved**)

## 66. `h_v2.41` — AVX-512BW/VL 10-bit `highbd_wiener_convolve_add_src` & `cdef_filter_block_4xn_16`

### Changes
1. **`Source/Lib/ASM_AVX512/wiener_convolve_avx512.c`:**
   - Added `svt_av1_highbd_wiener_convolve_add_src_avx512` (32-pixel-wide ZMM horizontal and vertical filters with AVX2 fallback for `w < 32 || (w & 31)`).
2. **`Source/Lib/ASM_AVX512/cdef_block_avx512.c`, `Source/Lib/ASM_AVX2/cdef_block_avx2.c`:**
   - Added `svt_cdef_filter_block_4xn_16_avx512vl` (single-pass 256-bit AVX-512VL kernel handling 4:2:0 chroma `BLOCK_4X4` and `BLOCK_4X8`) and `svt_cdef_filter_block_4x8_16_avx512`, dispatched from `cdef_block_avx2.c` when `svt_cdef_filter_block_8bit == svt_cdef_filter_block_8bit_avx512`.
3. **`Source/Lib/Codec/common_dsp_rtcd.h`, `Source/Lib/Codec/common_dsp_rtcd.c`:**
   - Declared all three functions and bound `svt_av1_highbd_wiener_convolve_add_src` under `CONFIG_ENABLE_RESTORATION` / `CONFIG_ENABLE_HIGH_BIT_DEPTH` and `EB_CPU_FLAGS_AVX512BW | EB_CPU_FLAGS_AVX512VL`.
4. **`Source/API/EbSvtAv1Enc.h`:** bumped `SVT_AV1_HYBRID_VERSION` to `"h_v2.41"`.

### Bit-Exact Verification & 15W Interleaved Benchmark (`H_10s.y4m` + `testsrc2`, Preset 5, `--output-depth 10`)
- **Bit-exact SHA-256:** **4/4 10-bit PASS** (`H_10s` CRF 24/32/36 + `testsrc2` CRF 34).
- `SIGPROF` (`h_v2.40` vs `h_v2.41`, `--output-depth 10`, `51,208` samples, `drops=0`):
  - `svt_av1_highbd_wiener_convolve_add_src`: **`421` (`avx2`) → `255` (`avx512`, `1,168 B`, `9` stack refs)** (**1.65× faster**, zero AVX2 fallbacks).
  - `svt_cdef_filter_block_4xn_16`: **`459` (`avx2`, `2,336 B`, `61` stack refs) → `393` (`avx512vl`, `1,936 B`, `17` stack refs)** (**1.17× faster**, zero AVX2 fallbacks).
- **10-bit `h_v2.41` (`H_10s.y4m`, CRF 34, `--output-depth 10`, `WARMUP=2`, `RUNS=6`, 15W TDP):** `2301 → 2320 MHz`, `75.1 → 75.2°C`, **0 outliers**, **Bit-exact: YES** (`fd47462b023a6b38...`).
  - **Wall:** `11.5100 → 10.4800s` (**91.05%** of baseline, **9.83% faster**; best round `10.44s`)
  - **FPS:** `22.019 → 24.235` (**110.06%** of baseline, **10.06% faster**; peak `24.321 fps`)
  - **User CPU:** `72.29 → 65.07s` (**90.01%** of baseline, **11.10% faster**, **`7.22s` saved**)

## 67. `h_v2.42` — AVX-512VL 10-bit DLF (`lpf_vertical_14`, `lpf_horizontal_14`, `lpf_vertical_6`, `lpf_horizontal_6`) with Early-Exits

### Changes
1. **`Source/Lib/ASM_AVX512/highbd_dlf_avx512.c` (new, registered in `Source/Lib/ASM_AVX512/CMakeLists.txt`):**
   - Implemented `svt_aom_highbd_lpf_vertical_14_avx512` (256-bit YMM 4×16 load/transpose + 32-XMM-register core + `__mmask8` early-exits + 4×4 partial store path when `!k_flat`).
   - Implemented `svt_aom_highbd_lpf_horizontal_14_avx512` (deferred `p[4..6]`/`q[4..6]` loads only when `k_flat != 0`, conditional 2/3/6-row stores).
   - Implemented `svt_aom_highbd_lpf_vertical_6_avx512` and `svt_aom_highbd_lpf_horizontal_6_avx512` (`__mmask8` early-exits, 4×4 partial back-transpose & store on `s-2..s+1`).
   - Replaced SSE2 `subs_epu16`/`cmpeq`/`xor` masks with EVEX `_mm_cmple_epu16_mask`/`_mm_cmpgt_epu16_mask`, `_mm_abs_epi16(_mm_sub_epi16(...))`, and `_mm_mask_mov_epi16` blends, skipping `filter4` when all masked lanes are flat and skipping `filter8`/`filter16` when masks are empty.
2. **`Source/Lib/Codec/common_dsp_rtcd.h`, `Source/Lib/Codec/common_dsp_rtcd.c`:**
   - Declared and bound all four DLF kernels inside `svt_aom_enable_common_avx512_tx_opt()` under `CONFIG_ENABLE_HIGH_BIT_DEPTH` and `EB_CPU_FLAGS_AVX512BW | EB_CPU_FLAGS_AVX512VL`.
3. **`Source/API/EbSvtAv1Enc.h`:** bumped `SVT_AV1_HYBRID_VERSION` to `"h_v2.42"`.

### Bit-Exact Verification & 15W Interleaved Benchmark (`H_10s.y4m` + `testsrc2`, Preset 5, `--output-depth 10`)
- **Bit-exact SHA-256:** **4/4 10-bit PASS** (`H_10s` CRF 24/32/36 + `testsrc2` CRF 34).
- `SIGPROF` (`h_v2.41` vs `h_v2.42`, `--output-depth 10`, `51,208 → 47,568` samples, `drops=0`):
  - `svt_aom_highbd_lpf_vertical_14`: **`326` (`sse2`, `3,248 B`, `65` stack refs) → `204` (`avx512`, `2,112 B`, `6` stack refs)** (**1.60× faster**; 44.6% of remaining hits on first load).
  - `svt_aom_highbd_lpf_horizontal_14`: **`171` (`sse2`, `2,912 B`, `61` stack refs) → `94` (`avx512`, `2,336 B`, `42` stack refs)** (**1.82× faster**).
  - `svt_aom_highbd_lpf_vertical_6`: **`156` (`sse2`, `1,280 B`, `0` stack refs) → `115` (`avx512`, `800 B`, `0` stack refs)** (**1.36× faster**; 27.8% of remaining hits on first load).
  - `svt_aom_highbd_lpf_horizontal_6`: **`66` (`sse2`, `1,056 B`) → `65` (`avx512`, `800 B`)** (flat).
  - Top 3 combined: **`653 → 413` (`1.58×` faster)**.
- **10-bit `h_v2.42` (`H_10s.y4m`, CRF 34, `--output-depth 10`, `WARMUP=2`, `RUNS=6`, 15W TDP):** `2341 → 2356 MHz`, `74.2 → 74.2°C`, **0 outliers**, **Bit-exact: YES** (`fd47462b023a6b38...`).
  - **Wall:** `11.5150 → 10.4600s` (**90.84%** of baseline, **10.09% faster**; best round `10.43s`)
  - **FPS:** `22.024 → 24.261` (**110.16%** of baseline, **10.16% faster**; peak `24.334 fps`)
  - **User CPU:** `72.35 → 64.93s` (**89.75%** of baseline, **11.42% faster**, **`7.42s` saved**)

## 68. `h_v2.43` — AVX-512BW 10-bit `highbd_jnt_convolve_x`, `jnt_convolve_2d_copy`, `compute_cdef_dist_16bit`, `filter_intra_edge_high` & `highbd_10_variance`

### Changes
1. **`Source/Lib/ASM_AVX512/highbd_convolve_avx512.c`:**
   - Added `svt_av1_highbd_jnt_convolve_x_avx512` (16-pixel ZMM horizontal 8-tap reusing `convolve16_8tap_avx512`, AVX2 fallback for `w < 16 || (w & 15)`).
   - Added `svt_av1_highbd_jnt_convolve_2d_copy_avx512` (32-pixel ZMM non-averaging copy + 16-pixel ZMM `cvtusepi32_epi16` averaging path, AVX2 fallback for `w < 16 || (w & 15)`).
2. **`Source/Lib/ASM_AVX512/cdef_avx512.c`:**
   - Added `svt_aom_compute_cdef_dist_16bit_avx512` (4×8 ZMM for `BLOCK_8X8` and `BLOCK_8X4`, AVX2 fallback for `4xN`).
3. **`Source/Lib/ASM_AVX512/highbd_intra_pred_avx512.c`:**
   - Added `svt_av1_filter_intra_edge_high_avx512` (32-wide masked EVEX 3-tap/5-tap filter with shift/add taps for strengths 1/3 and overlap save for `sz > 33`).
4. **`Source/Lib/ASM_AVX512/variance_avx512.c`:**
   - Added 17 `svt_aom_highbd_10_variance*_avx512` kernels (direct ZMM 32-pixel / 2-row 16-pixel / 4-row 8-pixel loops without indirect tile callbacks).
5. **`Source/Lib/Codec/common_dsp_rtcd.{h,c}`, `Source/Lib/Codec/aom_dsp_rtcd.{h,c}`:**
   - Declared and bound all kernels under `CONFIG_ENABLE_HIGH_BIT_DEPTH` and `EB_CPU_FLAGS_AVX512BW | EB_CPU_FLAGS_AVX512VL`.
6. **`Source/API/EbSvtAv1Enc.h`:** bumped `SVT_AV1_HYBRID_VERSION` to `"h_v2.43"`.

### Bit-Exact Verification & 15W Interleaved Benchmark (`H_10s.y4m` + `testsrc2`, Preset 5, `--output-depth 10`)
- **Bit-exact SHA-256:** **4/4 10-bit PASS** (`H_10s` CRF 24/32/36 + `testsrc2` CRF 34).
- `SIGPROF` (`h_v2.42` `47,568` → `h_v2.43` `50,510`, `drops=0`):
  - `svt_aom_compute_cdef_dist_16bit`: **`148` (`avx2`) → `75` (`avx512`, `1,440 B`)** (**1.97× faster**).
  - `svt_av1_highbd_jnt_convolve_x`: **`178` (`avx2`, `82` stack refs) → `137` (`avx512`, `16` stack refs)** (**1.30× faster**).
  - `svt_av1_filter_intra_edge_high`: **`113` (`sse4_1`) → `97` (`avx512`, `992 B`, `1` stack ref)** (**1.16× faster**, last SSE\* symbol out of Top 120).
  - `svt_av1_highbd_jnt_convolve_2d_copy`: **`112` (`avx2`, `32` stack refs) → `108` (`avx512`, `13` stack refs)** (store-bandwidth bound).
  - `svt_aom_highbd_10_variance*`: **`206` (`avx2` core) → `170` total across top sizes** (`8×8`: 48, `16×16`: 44, `32×32`: 61, `64×64`: 17; `0` stack refs on `8×8`/`16×16`).
- **10-bit `h_v2.43` (`H_10s.y4m`, CRF 34, `--output-depth 10`, `WARMUP=2`, `RUNS=6`, 15W TDP):** `2342 → 2289 MHz`, `74.7 → 74.7°C`, **Bit-exact: YES** (`fd47462b023a6b38...`; `base r1` replaced attempt 1, `hyb r3` replaced attempt 2).
  - **Wall:** `11.3750 → 10.3000s` (**90.55%** of baseline, **10.44% faster**; best round `10.23s`)
  - **FPS:** `22.269 → 24.646` (**110.67%** of baseline, **10.67% faster**; peak `24.822 fps`)
  - **User CPU:** `72.11 → 64.60s` (**89.59%** of baseline, **11.63% faster**, **`7.51s` saved**)

## 69. `h_v2.44` — CDEF AVX-512 Tap/Spill Cleanup & Zero-Strength Skip

### Changes
1. **`Source/Lib/ASM_AVX512/cdef_block_avx512.c`:**
   - Replaced `vpmullw` tap multiplies and spilled ZMM/YMM tap constants (`pri_taps_*`, `sec_taps_*`, `duplicate_8`, `zero`) in both `svt_cdef_filter_block_8xn_16_avx512` and `svt_cdef_filter_block_4xn_16_avx512vl` with exact shift/add sequences (`pri_taps` is always `{4,2}` or `{3,3}`; `sec_taps` is always `{2,1}`).
   - Skipped `constrain16` work when `pri_strength == 0` or `sec_strength == 0` while preserving exact `min`/`max` neighbor clamping.
   - Replaced `_mm512_cmpgt_epi16_mask(zero, sum)` / `_mm256_cmpgt_epi16_mask(zero, sum)` with `_mm512_movepi16_mask(sum)` / `_mm256_movepi16_mask(sum)`.
2. **`Source/API/EbSvtAv1Enc.h`:** bumped `SVT_AV1_HYBRID_VERSION` to `"h_v2.44"`.

### Bit-Exact Verification & 15W Interleaved Benchmark (`H_10s.y4m` + `testsrc2`, Preset 5, `--output-depth 10`)
- **Bit-exact SHA-256:** **4/4 10-bit PASS** (`H_10s` CRF 24/32/36 + `testsrc2` CRF 34).
- `SIGPROF` (`h_v2.43` `50,510` → `h_v2.44` `50,860`, `drops=0`):
  - `svt_cdef_filter_block_8xn_16_avx512`: **`935` (`32` stack refs) → `795` (`4` stack refs)** (**1.18× faster**).
  - `svt_cdef_filter_block_4xn_16_avx512vl`: **`401` (`17` stack refs) → `274` (`1` stack ref)** (**1.46× faster**).
  - Combined: **`1,336 → 1,069` (`1.25×` faster, `49 → 5` stack refs)**.
- **10-bit `h_v2.44` (`H_10s.y4m`, CRF 34, `--output-depth 10`, `WARMUP=2`, `RUNS=6`, 15W TDP):** `2329 → 2304 MHz`, `74.9 → 74.6°C`, **0 outliers**, **Bit-exact: YES** (`fd47462b023a6b38...`).
  - **Wall:** `11.4550 → 10.3150s` (**90.05%** of baseline, **11.05% faster**; best round `10.26s`)
  - **FPS:** `22.120 → 24.624` (**111.32%** of baseline, **11.32% faster**; peak `24.762 fps`)
  - **User CPU:** `72.21 → 64.57s` (**89.42%** of baseline, **11.83% faster**, **`7.64s` saved**)

## 70. `h_v2.45` — `full_loop.c` Unified RDOQ `eob_loop` & Compact `base_cost16[0/1]` Lookups

### Changes
1. **`Source/Lib/Codec/full_loop.c`:**
   - Unified `update_coeff_eob_loop_2d_nz_noqm` into a single loop so `update_coeff_eob_fast_rdoq` is inlined once instead of twice, halving code size (`4,672 B → 2,512 B`) and stack refs (`318 → 156`).
   - Switched hot `abs_qc == 1` rate lookups in both `update_coeff_eob_fast_rdoq` and `update_coeff_simple_loop_2d_nz_noqm` to compact `txb_costs->base_cost16[0/1][coeff_ctx]` (`256 B`) instead of the 32-byte-stride `base_cost` table (`2,048 B`).
   - *(Reverted 4× zero-skip trial: see [OPTIMIZATION_STATUS.md §4](OPTIMIZATION_STATUS.md#4-consolidated-tried--reverted--rejected-experiments).)*
2. **`Source/API/EbSvtAv1Enc.h`:** bumped `SVT_AV1_HYBRID_VERSION` to `"h_v2.45"`.

### Bit-Exact Verification & 15W Interleaved Benchmark (`H_10s.y4m` + `testsrc2`, Preset 5)
- **Bit-exact SHA-256:** **4/4 10-bit PASS** (`H_10s` CRF 24/32/36 + `testsrc2` CRF 34; 8/8 incl. 8-bit also passed in `h_v2.45` test run).
- `SIGPROF` (`h_v2.44` vs `h_v2.45b`, `--output-depth 10`, `drops=0`):
  - `update_coeff_eob_loop_2d_nz_noqm`: **`1,005` (`4,672 B`, `318` stack refs) → `955` (`2,512 B`, `156` stack refs)** (**1.05× faster**, 46% smaller, 51% fewer stack refs).
  - `update_coeff_simple_loop_2d_nz_noqm`: **`551` (`880 B`, `27` stack refs) → `557` (`848 B`, `23` stack refs)** (flat).
- **10-bit `h_v2.45b` (`H_10s.y4m`, CRF 34, `--output-depth 10`, `WARMUP=2`, `RUNS=6`, 15W TDP):** `2322 → 2304 MHz`, `74.1 → 73.6°C`, **Bit-exact: YES** (`fd47462b023a6b38...`; `hyb r3` replaced attempt 1).
  - **Wall:** `11.4700 → 10.3700s` (**90.41%** of baseline, **10.61% faster**; best round `10.28s`)
  - **FPS:** `22.090 → 24.490` (**110.86%** of baseline, **10.86% faster**; peak `24.676 fps`)
  - **User CPU:** `72.37 → 64.68s` (**89.37%** of baseline, **11.89% faster**, **`7.69s` saved**)
- **8-bit `h_v2.45b` (`H_10s.y4m`, CRF 34, `WARMUP=2`, `RUNS=6`, 15W TDP):** `2300 → 2309 MHz`, `73.5 → 73.4°C`, **Bit-exact: YES** (`be178d39abd6ba73...`; `hyb r3` replaced attempt 1).
  - **Wall:** `8.8450 → 7.9900s` (**90.33%** of baseline, **10.70% faster**; best round `7.95s`)
  - **FPS:** `28.708 → 31.769` (**110.66%** of baseline, **10.66% faster**; peak `31.934 fps`)
  - **User CPU:** `56.84 → 50.76s` (**89.30%** of baseline, **11.98% faster**, **`6.08s` saved**)

## 71. `h_v2.46` — `highbd_dr_prediction_z1` STLF Fix, `highbd_convolve_x_sr_avx512` & `highbd_blend_a64_mask_avx512`

### Changes
1. **`Source/Lib/ASM_AVX2/intra_pred_intrin_avx2.c`:**
   - Replaced `_mm256_setr_epi16(base, base+1, ..., base+15)` in `highbd_dr_prediction_z1_{16,32,64}xn_avx2` with a constant `ramp16` vector and `_mm256_cmpgt_epi16(_mm256_set1_epi16(max_base_x - base - j), ramp16)`, eliminating 16 scalar stack stores and 16 `vpinsrw` store-to-load forwarding stalls per row.
2. **`Source/Lib/ASM_AVX512/highbd_convolve_avx512.c`:**
   - Added `svt_av1_highbd_convolve_x_sr_avx512` (16-pixel ZMM horizontal 8-tap reusing `convolve16_8tap_avx512`, AVX2 fallback for `w < 16 || (w & 15)`).
   - Added `svt_aom_highbd_blend_a64_mask_avx512` (32/16/8-wide fast paths for `bd == 8/10`, unsubsampled `w >= 8`, SSE4.1 fallback otherwise).
3. **`Source/Lib/Codec/common_dsp_rtcd.h`, `Source/Lib/Codec/common_dsp_rtcd.c`:**
   - Declared and bound both kernels inside `svt_aom_enable_common_avx512_tx_opt()` under `CONFIG_ENABLE_HIGH_BIT_DEPTH` and `EB_CPU_FLAGS_AVX512BW | EB_CPU_FLAGS_AVX512VL`.
4. **`Source/API/EbSvtAv1Enc.h`:** bumped `SVT_AV1_HYBRID_VERSION` to `"h_v2.46"`.

### Bit-Exact Verification & 15W Interleaved Benchmark (`H_10s.y4m` + `testsrc2`, Preset 5, `--output-depth 10`)
- **Bit-exact SHA-256:** **4/4 10-bit PASS** (`H_10s` CRF 24/32/36 + `testsrc2` CRF 34).
- `SIGPROF` (`h_v2.45b` `50,605` → `h_v2.46`, `drops=0`):
  - `highbd_dr_prediction_z1_16xn_avx2`: **`132` (`784 B`) → `51` (`496 B`)** (**2.59× faster**, STLF stall eliminated).
  - `svt_aom_highbd_blend_a64_mask`: **`117` (`sse4_1`) → `62` (`avx512`, `672 B`)** (**1.89× faster**, `blend_a64_mask_b10_w8n_sse4_1`: `0` samples).
  - `svt_av1_highbd_convolve_x_sr`: **`122` (`avx2`, `816 B`) → `108` (`avx512`, `560 B`, `0` stack refs)** (**1.13× faster**; 35.2% on first load).
  - Combined: **`371 → 221` (`1.68×` faster)**. All three left the Top 120, leaving **zero SSE\* symbols** in Top 120.
- **10-bit `h_v2.46` (`H_10s.y4m`, CRF 34, `--output-depth 10`, `WARMUP=2`, `RUNS=6`, 15W TDP):** `2323 → 2297 MHz`, `73.2 → 72.8°C`, **Bit-exact: YES** (`fd47462b023a6b38...`; `hyb r6` replaced attempt 1).
  - **Wall:** `11.3350 → 10.1500s` (**89.55%** of baseline, **11.67% faster**; best round `10.13s`)
  - **FPS:** `22.354 → 25.023` (**111.94%** of baseline, **11.94% faster**; peak `25.045 fps`)
  - **User CPU:** `71.96 → 63.79s` (**88.65%** of baseline, **12.81% faster**, **`8.17s` saved**)

## 72. `h_v2.47` — Neighbor-Array L1I De-bloating & `svt_aom_na_memcpy_small` Adoption

### Findings (Evidence-First Systemic Audit)
- `strace -f -c` showed `munmap` is primarily encoder shutdown cleanup (`1,411` calls at `frames=10` vs `1,667` at `frames=60`, ~5/frame during encoding). Raising `glibc.malloc.mmap_threshold` via `GLIBC_TUNABLES` simply shifted `munmap` (`69.7 ms → 10.6 ms`) into `madvise(MADV_DONTNEED)` (`17.7 ms → 50.6 ms`, ~9 ms delta on 60 frames), so allocator tuning was not pursued.
- `objdump` exposed massive `memcpy@plt` expansion inside `neighbor_arrays.h` (`svt_aom_copy_neighbour_arrays`: `60` calls, `mode_decision_update_neighbor_arrays`: `30` calls, `perform_tx_partitioning`: `17` calls, `encode_pass_update_recon_sample_neighbour_arrays`: `10` calls), inflating hot functions past L1I limits.

### Changes
1. **`Source/Lib/Codec/neighbor_arrays.h`, `Source/Lib/Codec/neighbor_arrays.c`:**
   - Extended `svt_aom_na_memcpy_small` to cover up to `256 B` (64-byte loop + overlapping tail stores).
   - Moved `svt_aom_update_recon_neighbor_array`, `svt_aom_update_recon_neighbor_array16bit`, `svt_aom_copy_neigh_arr`, `svt_aom_copy_neigh_arr_pu`, and `svt_aom_neighbor_array_unit16bit_sample_write` out-of-line (`__attribute__((noinline))`) using `svt_aom_na_memcpy_small`.
2. **`Source/API/EbSvtAv1Enc.h`:** bumped `SVT_AV1_HYBRID_VERSION` to `"h_v2.47"`.

### Measured Size / PLT Reduction, Verification & 15W Interleaved Benchmark
- **Code size & `memcpy@plt` reduction:**
  - `mode_decision_update_neighbor_arrays`: **`19,936 B → 5,164 B`** (**3.86× smaller**, `30 → 0` `memcpy@plt` calls).
  - `svt_aom_copy_neighbour_arrays`: **`8,496 B → 1,767 B`** (**4.81× smaller**, `60 → 0` `memcpy@plt` calls).
  - `perform_tx_partitioning`: **`9,056 B → 7,336 B`** (`17 → 11` `memcpy@plt` calls).
  - `encode_pass_update_recon_sample_neighbour_arrays`: `10 → 0` `memcpy@plt` calls (`202` total remaining across `.so`).
- **Bit-exact SHA-256:** **8/8 PASS** (4× 10-bit + 4× 8-bit on `H_10s` CRF 24/32/36 and `testsrc2` CRF 34).
- **8-bit `h_v2.47_8b` (`H_10s.y4m`, Preset 5, CRF 34, `WARMUP=2`, `RUNS=6`, 15W TDP):** `2340 → 2298 MHz`, `73.9 → 74.1°C`, **Bit-exact: YES** (`be178d39abd6ba73...`; `hyb r2` replaced attempt 1).
  - **Wall:** `8.7700 → 7.9250s` (**90.36%** of baseline, **10.66% faster**; best round `7.90s`)
  - **FPS:** `28.915 → 32.060` (**110.87%** of baseline, **10.87% faster**; peak `32.190 fps` — new 8-bit best)
  - **User CPU:** `56.79 → 50.71s` (**89.29%** of baseline, **11.99% faster**, **`6.08s` saved** — new 8-bit best)
- **10-bit `h_v2.47_10b` (`H_10s.y4m`, Preset 5, CRF 34, `--output-depth 10`, `WARMUP=2`, `RUNS=6`, 15W TDP):** `2320 → 2284 MHz`, `74.3 → 73.8°C`, **0 outliers**, **Bit-exact: YES** (`fd47462b023a6b38...`).
  - **Wall:** `11.3350 → 10.1600s` (**89.63%** of baseline, **11.56% faster**; best round `10.14s`)
  - **FPS:** `22.397 → 24.989` (**111.58%** of baseline, **11.58% faster**; peak `25.023 fps`)
  - **User CPU:** `72.00 → 63.86s` (**88.69%** of baseline, **12.75% faster**, **`8.14s` saved**)

---

## 73. `h_v2.48` — HBD Temporal Filter AVX-512, Hot `memcpy@plt` / `svt_memcpy` Inlining & TPL STLF Fix

### Findings (Evidence-First Audit)
- A 512-slot `LD_PRELOAD` `memcpy`/`memmove` tracer on 60 frames (10-bit Preset 5 CRF 34) revealed **`25,891,910` calls (`1.90 GB`)**, exposing that `svt_memcpy` on x86-64 dispatched through an indirect RTCD pointer → `svt_memcpy_intrin_avx2` → `memcpy@plt` → glibc `__memmove_evex_unaligned_erms` even for `1..256 B` copies:
  - `enc_intra_prediction.c` (`svt_av1_intra_prediction` + `build_intra_predictors_high`): ~`11.3M` calls (`332 MB`).
  - `coding_loop.c` (`svt_aom_store16bit_input_src`): `3.92M` calls (`376.1 MB`, exact `128 B` Y / `64 B` U,V rows for `sb_w == 64`).
  - `cdef.c` (`svt_cdef_filter_fb`): `3.55M` calls (`8..16 B`).
  - `rd_cost.c` (`svt_aom_get_tx_size_bits`): `2.05M` calls (`1..16 B`).
  - `cdef_copy.h` (`svt_aom_copy_rect`, 16-bit counterpart to `svt_cdef_copy_rect8`): `0.99M` calls (`124.5 MB`, `64..160 B`).
- `svt_av1_apply_temporal_filter_planewise_medium_hbd` had no AVX-512 implementation (only 8-bit did), leaving 10-bit on AVX2 (`0.48%`, 78% inside the `j += 8` accumulate loop with stack-spilled weights).
- `prof_disasm.py` on `tpl_mc_flow_dispenser_sb_generic` exposed a `13.3%` store-to-load forwarding (STLF) stall in inlined `result_model_store` (`WORD` stores at `[rbp-0x6680]` / `[rbp-0x667e]` followed by 16-byte `movdqa xmm0, [rbp-0x6680]`).

### Changes
1. **`Source/Lib/ASM_AVX512/temporal_filtering_avx512.c`, `Source/Lib/Codec/aom_dsp_rtcd.{h,c}`:**
   - Added `svt_av1_apply_temporal_filter_planewise_medium_hbd_avx512` (single-ZMM-per-row `sq_err_2x16xh_hbd_avx512`, YMM `sq_err_2x8xh_hbd_avx512`, unrolled 32 px/row two-ZMM and 16 px/row blended-ZMM accumulate loops with zero weight spills), wired under `EN_AVX512_SUPPORT && CONFIG_ENABLE_HIGH_BIT_DEPTH`.
2. **`Source/Lib/Codec/enc_intra_prediction.c`, `Source/Lib/Codec/rd_cost.c`:**
   - Replaced hot `svt_memcpy` calls with inline `svt_aom_na_memcpy_small` (`0..256 B`, zero indirect RTCD / PLT dispatch).
3. **`Source/Lib/Codec/coding_loop.c`, `Source/Lib/Codec/cdef.c`, `Source/Lib/Codec/cdef_copy.h`:**
   - Special-cased `sb_w == 64` / `128` row copies in `svt_aom_store16bit_input_src` into constant 64-byte `memcpy` chunks.
   - Branched `bsizex == 3` (`16 B`) vs `bsizex == 2` (`8 B`) in `svt_cdef_filter_fb`.
   - Added constant-size width dispatch (`h = 2, 32, 34, 36, 40, 64, 66, 68, 72, 80`) to `svt_aom_copy_rect`, mirroring `svt_cdef_copy_rect8`.
4. **`Source/Lib/Codec/src_ops_process.c`:**
   - Added inline `write_tpl_stats` in `result_model_store` to write fields directly to `dst_ptr` without mutating stack `tpl_stats` and bouncing through 16-byte `movdqa` loads.
5. **`Source/API/EbSvtAv1Enc.h`:** bumped `SVT_AV1_HYBRID_VERSION` to `"h_v2.48"`.

### Measured Profile Reduction, Verification & 15W Interleaved Benchmark
- **60-frame `memcpy`/`memmove` calls:** `25,891,910 → 5,082,202` (**5.1× fewer calls**).
- **`SIGPROF` shares (`sym_h_v247_10b.txt → sym_h_v248_10b.txt`):**
  - `__memmove_evex_unaligned_erms`: **`1.65% → 0.55%`** (**3.0× smaller**); `libc.so.6` total: **`2.88% → 1.73%`** (**1.66× smaller**).
  - `svt_av1_apply_temporal_filter_planewise_medium_hbd`: **`0.48% → 0.28%`** (`5,248 → 4,480 B`, `151 → 108` stack refs).
  - `tpl_mc_flow_dispenser_sb_generic`: **`1.18% → 1.01%`** (`941 → 899` stack refs; `[rbp-0x667e]` STLF stall eliminated).
- **Bit-exact SHA-256:** **8/8 PASS** with all 4 hybrid flags enabled (4× 10-bit + 4× 8-bit on `H_10s` CRF 24/32/36 and `testsrc2` CRF 34).
- **10-bit `h_v2.48_10b` (`H_10s.y4m`, Preset 5, CRF 34, `--output-depth 10`, `WARMUP=2`, `RUNS=6`, 15W TDP):** `2324 → 2294 MHz`, `74.2 → 73.9°C`, **0 outliers**, **Bit-exact: YES** (`fd47462b023a6b38...`).
  - **Wall:** `11.4600 → 10.2300s` (**89.27%** of baseline, **12.02% faster**; best round `10.15s` — new 10-bit best)
  - **FPS:** `22.108 → 24.815` (**112.25%** of baseline, **12.25% faster**; peak `25.004 fps` — new 10-bit best)
  - **User CPU:** `72.38 → 64.02s` (**88.45%** of baseline, **13.06% faster**, **`8.36s` saved** — new 10-bit best)
- **8-bit `h_v2.48_8b` (`H_10s.y4m`, Preset 5, CRF 34, `WARMUP=2`, `RUNS=6`, 15W TDP):** `2300 → 2298 MHz`, `74.4 → 74.3°C`, **Bit-exact: YES** (`be178d39abd6ba73...`; `hyb r1` replaced attempt 2).
  - **Wall:** `8.8950 → 8.0300s` (**90.28%** of baseline, **10.77% faster**; best round `8.02s` — new 8-bit wall best)
  - **FPS:** `28.554 → 31.647` (**110.83%** of baseline, **10.83% faster**; peak `31.759 fps`)
  - **User CPU:** `57.12 → 51.05s` (**89.37%** of baseline, **11.89% faster**, **`6.07s` saved**)

---

## 74. `h_v2.49` — Dead `memset` Removal, `upsample_intra_edge_high` AVX-512 & Remaining `memcpy` Inlining

### Findings (Evidence-First Audit)
- Tracing `memset@plt` on 60 frames (10-bit Preset 5 CRF 34) revealed **`8,731,713` calls (`3.34 GB`)**, of which **`7,110,966` calls (`81.4%`, `2.28 GB`)** were just two dead `memset(left_data/above_data, 0x80, 320)` lines at the top of `build_intra_predictors_high` (and similarly in 8-bit `build_intra_predictors`), since every sample read by intra prediction is explicitly populated afterward.
- Remaining top `memcpy`/`svt_memcpy` call sites in 60 frames:
  - `build_intra_predictors_high` (`svt_aom_highbd_filter_intra_predictor`): `1.32M` calls (`38.9 MB`) plus a dead 33-row `memset(buffer[r], 0, ...)` loop.
  - `perform_tx_partitioning` (`init_tx_cand_bf` / `update_tx_cand_bf`): `1.26M` calls (`54.1 MB`).
  - `svt_av1_upsample_intra_edge_high_c`: `0.86M` calls (`18.8 MB`, no SIMD implementation).
  - `cdef_seg_search` (`svt_aom_copy_rect`, `h = 48` / `96 B`): `0.19M` calls (`18.2 MB`).

### Changes
1. **`Source/Lib/Codec/enc_intra_prediction.c`:**
   - Removed dead `memset(left_data/above_data, 0x80, ...)` calls from both `build_intra_predictors_high` and `build_intra_predictors`.
   - Switched `svt_av1_upsample_intra_edge_high_c` call sites to RTCD `svt_av1_upsample_intra_edge_high`.
2. **`Source/Lib/ASM_AVX512/highbd_intra_pred_avx512.c`, `Source/Lib/Codec/common_dsp_rtcd.{h,c}`:**
   - Added `svt_av1_upsample_intra_edge_high_avx512` (single masked load, 32-bit ZMM filter, packed `{s, v2}` masked store for all `sz <= 16`; zero loop, zero stack copy, zero `memcpy@plt`; unit-tested **9,600/9,600** PASS across `bd=8,10,12`, `sz=1..16`).
3. **`Source/Lib/Codec/intra_prediction.c`:**
   - Removed the dead Jenkins `memset` loop in `svt_aom_highbd_filter_intra_predictor` and replaced its `svt_memcpy` calls with inline `svt_aom_na_memcpy_small`.
4. **`Source/Lib/Codec/product_coding_loop.c`:**
   - Replaced per-row `memcpy` calls in `init_tx_cand_bf` and `update_tx_cand_bf` with `svt_aom_na_memcpy_small`.
5. **`Source/Lib/Codec/cdef_copy.h`:**
   - Added `case 48: CDEF_RECT16_CW_2(96); return;` to `svt_aom_copy_rect`.
6. **`Source/API/EbSvtAv1Enc.h`:** bumped `SVT_AV1_HYBRID_VERSION` to `"h_v2.49"`.

### Measured Profile Reduction, Verification & 15W Interleaved Benchmark
- **60-frame libc call counts (`h_v2.47 → h_v2.48 → h_v2.49`):**
  - `memcpy`/`memmove`: `25,891,910 → 5,082,202 → 4,318,580` (**6.0× fewer calls**).
  - `memset`: `8,731,713 (3.34 GB) → 1,620,748 (1.07 GB)` (**5.39× fewer calls**, `2.28 GB` dead writes eliminated).
- **`SIGPROF` shares (`sym_h_v248_10b.txt → sym_h_v249_10b.txt`):**
  - `libc.so.6` total: **`1.73% → 1.55%`** (down from **`2.88%`** in `h_v2.47`).
  - `__memset_evex_unaligned_erms`: **`0.48% → 0.31%`** (**1.58× smaller**).
  - `build_intra_predictors_high`: **`1.36% → 1.21%`**.
  - `__memmove_evex_unaligned_erms`: **`0.55% → 0.52%`** (down from **`1.65%`** in `h_v2.47`).
- **Bit-exact SHA-256:** **8/8 PASS** with all 4 hybrid flags enabled (4× 10-bit + 4× 8-bit on `H_10s` CRF 24/32/36 and `testsrc2` CRF 34).
- **10-bit `h_v2.49_10b` (`H_10s.y4m`, Preset 5, CRF 34, `--output-depth 10`, `WARMUP=2`, `RUNS=6`, 15W TDP):** `2340 → 2346 MHz`, `74.1 → 73.7°C`, **Bit-exact: YES** (`fd47462b023a6b38...`; `hyb r2, r4` replaced attempt 1).
  - **Wall:** `11.4500 → 10.2250s` (**89.30%** of baseline, **11.98% faster**; best round `10.16s`)
  - **FPS:** `22.126 → 24.809` (**112.13%** of baseline, **12.13% faster**; peak `24.973 fps`)
  - **User CPU:** `72.15 → 63.71s` (**88.30%** of baseline, **13.25% faster**, **`8.44s` saved** — new 10-bit best; best round `63.41s`)
- **8-bit `h_v2.49_8b` (`H_10s.y4m`, Preset 5, CRF 34, `WARMUP=2`, `RUNS=6`, 15W TDP):** `2299 → 2335 MHz`, `74.2 → 74.2°C`, **Bit-exact: YES** (`be178d39abd6ba73...`; `base r5` replaced attempt 1).
  - **Wall:** `8.9050 → 8.0100s` (**89.95%** of baseline, **11.17% faster**; best round `7.98s` — new 8-bit best)
  - **FPS:** `28.512 → 31.716` (**111.24%** of baseline, **11.24% faster**; peak `31.818 fps` — new 8-bit best)
  - **User CPU:** `57.01 → 50.88s` (**89.26%** of baseline, **12.03% faster**, **`6.13s` saved** — new 8-bit best)

---

## 75. `h_v2.50` — `setup_ref_mv_list` Prefetch/Cache & Final Top-120 AVX2→AVX-512 Upgrades

### Findings (`sym_h_v249_10b.txt`)
- **`setup_ref_mv_list` (`#3`, `1.68%`, `1,007` samples):** `0x335ac` (`53` samples, `5.3%`) hit on `cmp [r8], INVALID_MV; je` inside the `tpl_mvs` loop (re-checking `col_start`/`col_end` per column + L2/L3 cache misses across rows); `0x3488c` (`11` samples) redundantly recomputed `order_hint` relative distance across compound refs sharing the same single ref.
- **Remaining Top-120 AVX2-only kernels (`0.99%`, `593` samples):**
  - `fdct8x8_avx2` (`0.29%`) + `svt_av1_fwd_txfm2d_8x8_avx2` (`0.22%`, `337` stack refs, `12` calls): `lowbd_fwd_txfm_small_avx512.c` fell back to AVX2 whenever `bd != 8`.
  - `svt_aom_variance16x16_avx2` (`0.27%`): no `variance16x16_avx512` existed.
  - `svt_av1_highbd_dr_prediction_z2_avx2` (`0.21%`): `intra_pred_avx512.c` fell back to AVX2 for `bw < 16` whenever `upsample_above || upsample_left`.

### Changes
1. **`Source/Lib/Codec/adaptive_mv_pred.c`:**
   - Hoisted `col_start`/`col_end` clamping outside the inner `blk_col` loop in `setup_ref_mv_list` and added `__builtin_prefetch` on the next `tpl_mvs` row.
   - Cached clamped `cur_offset` per single ref frame (`cur_offset_cache[REF_FRAMES]`) across `tot_refs`.
2. **`Source/Lib/ASM_AVX512/variance_avx512.c`, `Source/Lib/Codec/aom_dsp_rtcd.{h,c}`:**
   - Added `svt_aom_variance16x16_avx512` (packs 4×16-byte rows into one ZMM via `_mm512_inserti32x4`, `max_pixel=512`), wired via `SET_SSE2_AVX2_AVX512`.
3. **`Source/Lib/ASM_AVX512/lowbd_fwd_txfm_small_avx512.c`:**
   - Added exact 32-bit EVEX `svt_av1_fwd_txfm2d_8x8_hbd_avx512` covering all 16 `tx_type`s for `bd != EB_EIGHT_BIT`, keeping butterflies and 8×8 transpose in 32 YMM registers with zero out-of-line calls.
4. **`Source/Lib/ASM_AVX512/intra_pred_avx512.c`:**
   - Added `highbd_dr_prediction_z2_small_up_avx512` handling `upsample_above`/`upsample_left` for `bw < 16` (`bh <= 32`; unit-tested **800/800** PASS across AV1 zone-2 angles).
5. **`Source/API/EbSvtAv1Enc.h`:** bumped `SVT_AV1_HYBRID_VERSION` to `"h_v2.50"`.

### Measured Profile Reduction, Verification & 15W Interleaved Benchmark
- **`SIGPROF` (`sym_h_v249_10b.txt → sym_h_v250_10b.txt`):**
  - `setup_ref_mv_list`: **`1,007 (1.68%) → 952 (1.60%)`** (`INVALID_MV` hit dropped **`53 (5.3%) → 24 (2.5%)`**, `2.21×` smaller).
  - `svt_aom_variance16x16`: `avx2` **`159 (0.27%) → gone`**, `avx512` **`141 (0.24%)`** (`0` stack refs, `0` calls).
  - `svt_av1_fwd_txfm2d_8x8`: `fdct8x8_avx2` (`171`) + `8x8_avx2` (`130`) = **`301 (0.51%) → gone`**, `8x8_avx512` **`263 (0.44%)`** (`337 → 173` stack refs, `12 → 0` calls).
  - `svt_av1_highbd_dr_prediction_z2`: `avx2` **`125 (0.21%) → gone`**, combined `avx2 + avx512` **`367 (0.61%) → 279 (0.47%)`** (**24% fewer samples**).
- **Bit-exact SHA-256:** **8/8 PASS** with all 4 hybrid flags enabled (4× 10-bit + 4× 8-bit on `H_10s` CRF 24/32/36 and `testsrc2` CRF 34).
- **10-bit `h_v2.50_10b` (`H_10s.y4m`, Preset 5, CRF 34, `--output-depth 10`, `WARMUP=2`, `RUNS=6`, 15W TDP):** `2332 → 2296 MHz`, `72.6 → 72.3°C`, **0 outliers**, **Bit-exact: YES** (`fd47462b023a6b38...`).
  - **Wall:** `11.4000 → 10.1100s` (**88.68%** of baseline, **12.76% faster**; best round `10.08s` — new 10-bit best)
  - **FPS:** `22.237 → 25.118` (**112.95%** of baseline, **12.95% faster**; peak `25.170 fps` — new 10-bit best)
  - **User CPU:** `71.96 → 63.03s` (**87.59%** of baseline, **14.17% faster**, **`8.93s` saved** — new 10-bit best; best round `62.92s`)
- **8-bit `h_v2.50_8b` (`H_10s.y4m`, Preset 5, CRF 34, `WARMUP=2`, `RUNS=6`, 15W TDP):** `2326 → 2320 MHz`, `73.1 → 73.2°C`, **Bit-exact: YES** (`be178d39abd6ba73...`; `base r4` replaced attempt 1).
  - **Wall:** `8.8250 → 7.9300s` (**89.86%** of baseline, **11.29% faster**; best round `7.92s` — new 8-bit best)
  - **FPS:** `28.782 → 32.030` (**111.29%** of baseline, **11.29% faster**; peak `32.085 fps` — new 8-bit best)
  - **User CPU:** `56.90 → 50.63s` (**88.98%** of baseline, **12.38% faster**, **`6.27s` saved** — new 8-bit best)

---

## 76. `h_v2.51` — `fdct64_x32_eo` Compile-Time `cos_bit` Specialization & Direct Input Reads

### Findings (`sym_h_v250_10b.txt`)
- **`fdct64_x32_eo_avx512` (`1.38%`, `820` samples) + `svt_av1_fwd_txfm2d_64x64_energy_lbd_avx512` (`0.69%`, `411` samples) = `2.07%` (`1,231` samples):**
  - `fdct64_x32_eo_avx512` is only called with compile-time constants `cos_bit = 13` (column pass) and `cos_bit = 10` (row pass), yet took a runtime `int cos_bit`, forcing variable `vpsrad zmm, zmm, xmm` shifts (`264` per specialization) and runtime `cospi_arr` loads/packing.
  - Caller copied `cin[64]` / `rin[64]` (`4 KB × 3 = 12 KB` per 64×64 block) onto the stack immediately before calling `fdct64_x32_eo_avx512`, which read them straight back off the stack (`4.1%` hit).
- Reverted `jnt_convolve_2d_avx512vnni` `noinline` split: see [OPTIMIZATION_STATUS.md §4](OPTIMIZATION_STATUS.md#4-consolidated-tried--reverted--rejected-experiments).

### Changes
1. **`Source/Lib/ASM_AVX512/lowbd_fwd_txfm2d_avx512.c`:**
   - Added `static const int16_t cospi_q10_512[64]` and `cospi_q13_512[64]`.
   - Refactored `fdct64_x32_eo_avx512` into `static inline __attribute__((always_inline)) void fdct64_x32_eo_core(const int16_t* in_ptr, const int64_t in_stride, __m512i* output, const int16_t* c, const int cos_bit)` reading directly via `_mm512_loadu_si512` (eliminating `cin[64]`/`rin[64]` stack copies).
   - Wrapped in `static __attribute__((noinline))` specializations `fdct64_x32_eo_13(in_ptr, in_stride, output)` and `fdct64_x32_eo_10(in_ptr, output)` (fixed stride `64`). Using `always_inline` on the core was required so GCC LTO constant-folded `cos_bit = 13` as well as `cos_bit = 10`.
   - Removed `cin[64]` and `rin[64]` buffers/copy loops from `svt_av1_fwd_txfm2d_64x64_energy_lbd_avx512`.
2. **`Source/API/EbSvtAv1Enc.h`:** bumped `SVT_AV1_HYBRID_VERSION` to `"h_v2.51"`.

### Codegen, Verification & 15W Interleaved Benchmark
- **Disassembly (`objdump -d -M intel`):**
  - `fdct64_x32_eo_13`: `2,643 → 2,038` insns | `sub rsp: 4,040 B → 2,760 B` | `zmm_stack_refs: 154 → 129` | **`vpsrad_imm: 0 → 264`, `vpsrad_reg: 264 → 0`**.
  - `fdct64_x32_eo_10`: `1,931` insns | `sub rsp: 2,760 B` | `zmm_stack_refs: 126` | **`vpsrad_imm: 264`, `vpsrad_reg: 0`**.
  - `svt_av1_fwd_txfm2d_64x64_energy_lbd_avx512`: `sub rsp: 20,736 B → 16,704 B` (`4 KB` smaller).
- **`SIGPROF` (`sym_h_v250_10b.txt → sym_h_v251_10b.txt`, `59,431 → 60,527` total):**
  - `fdct64_x32_eo_13` (`336`) + `fdct64_x32_eo_10` (`365`) = **`701`** vs `fdct64_x32_eo_avx512` **`820`** (**85.49%** of prior, **14.51% fewer samples**).
  - `svt_av1_fwd_txfm2d_64x64_energy_lbd_avx512`: **`411 → 283`** (**68.86%** of prior, **31.14% fewer samples**).
  - **Combined target total:** **`1,231 (2.07%) → 984 (1.63%)`** (**79.94%** of `h_v2.50`, **`20.06%` fewer samples / `25.1%` faster**, `0.45 pp` lower share).
- **Bit-exact SHA-256:** **8/8 PASS** with all 4 hybrid flags enabled (4× 10-bit + 4× 8-bit on `H_10s` CRF 24/32/36 and `testsrc2` CRF 34).
- **10-bit `h_v2.51_10b` (`H_10s.y4m`, Preset 5, CRF 34, `--output-depth 10`, `WARMUP=2`, `RUNS=6`, 15W TDP):** `2322 → 2304 MHz`, `74.2 → 73.8°C`, **Bit-exact: YES** (`fd47462b023a6b38...`; `base r3` replaced attempt 1).
  - **Wall:** `11.4650 → 10.1700s` (**88.70%** of baseline, **12.73% faster**; best round `10.13s`)
  - **FPS:** `22.125 → 24.959` (**112.81%** of baseline, **12.81% faster**; peak `25.052 fps`)
  - **User CPU:** `72.25 → 63.42s` (**87.78%** of baseline, **13.92% faster**, **`8.83s` saved**)
- **8-bit `h_v2.51_8b` (`H_10s.y4m`, Preset 5, CRF 34, `WARMUP=2`, `RUNS=6`, 15W TDP):** `2310 → 2332 MHz`, `74.1 → 74.2°C`, **Bit-exact: YES** (`be178d39abd6ba73...`; `hyb r4` replaced attempt 1).
  - **Wall:** `8.8850 → 7.9950s` (**89.98%** of baseline, **11.13% faster**; best round `7.95s`)
  - **FPS:** `28.562 → 31.772` (**111.24%** of baseline, **11.24% faster**; peak `32.005 fps`)
  - **User CPU:** `57.19 → 50.90s` (**89.00%** of baseline, **12.36% faster**, **`6.29s` saved** — new 8-bit CPU savings high)

---

## 77. `h_v2.52` — `sub_pixel_tree_pruned` Division/Branch Fixes & `motion_estimation_b64` Pointer Hoisting

### Findings (`sym_h_v251_10b.txt`)
- **`svt_av1_find_best_sub_pixel_tree_pruned` (`1.26%`, `761` samples, `18,768 B` / `4,620` insns):**
  - `svt_mv_cost` (`mcomp.h`) triggered GCC's inverted branch layout on `CLIP3(MV_LOW, MV_UPP, diff.x)`, taking a `0xd43`-byte forward jump to `184e36` and a `0xd55`-byte jump back on in-range MVs (99.999% of lookups).
  - `check_better_fast_in_range` and `svt_check_better` emitted 64-bit hardware `div rcx` (`0x64` = `100`) on `bias_fp` (active at `104`/`110` on Preset 5) and division by `1000` on `early_exit_th`.
  - `AOM_FORCE_INLINE` on the fast-check helpers bloated the function to `18.8 KB`.
- **`svt_aom_motion_estimation_b64.isra.0` (`1.07%`, `645` samples, `26,016 B` / `6,286` insns):**
  - Top PC hits (`1bb00d`, `1ba6fc`, `1ba0d3`, `1b5ddb` — `7.0%` of the function) repeatedly reloaded the 5-level chain `pcs->pa_me_data->me_results[sb_index]->me_mv_array[...]` and `max_cand`/`max_refs`/`max_l0` after every store inside `construct_me_candidate_array_mrp_off`, `construct_me_candidate_array`, and `perform_gm_detection`.

### Changes
1. **`Source/Lib/Codec/mcomp.h`:**
   - Updated `svt_mv_cost` to use a single unsigned range check `(unsigned)(v - MV_LOW) > (unsigned)(MV_UPP - MV_LOW)` marked cold with `__builtin_expect(..., 0)` so in-range MVs fall straight through with zero taken jumps.
2. **`Source/Lib/Codec/mcomp.c`:**
   - Replaced `((uint64_t)cost * bias_fp) / 100 < *besterr` with exact integer multiply-compare `(uint64_t)cost * bias_fp < (uint64_t)*besterr * 100u` (with `!((best_mv->x | best_mv->y) & 7)`) in both `check_better_fast_in_range` and `svt_check_better`.
   - Replaced `early_exit_th` division by `1000` with exact multiply-compare `bestcost * 1000u > (uint64_t)*besterr * early_exit_th` for `early_exit_th >= 0`.
   - Combined the four `svt_av1_is_subpelmv_in_range` calls on the `cross_half` path into one bounding-box check and dropped `AOM_FORCE_INLINE` on the fast check helpers.
3. **`Source/Lib/Codec/motion_estimation.c`:**
   - Hoisted `pa_me_data`, `me_results`, `cand_base`, `mv_base`, `cand_cnt_base`, `max_cand`, `max_refs`, `max_l0`, `max_pus`, `enable_16x16/8x8`, `sad_l0/l1`, `mv_l0/l1`, `only_l_bwd`, and `num_l0/l1` outside the PU/ref loops in `construct_me_candidate_array_mrp_off` and `construct_me_candidate_array`, and hoisted `cand_base`/`max_cand` in `perform_gm_detection`.
   - Cached `&me_candidate_array[me_cand_offset]` per candidate and skipped empty `blk_do_ref[REF_LIST_0]` outer bipred iterations.
4. **`Source/API/EbSvtAv1Enc.h`:** bumped `SVT_AV1_HYBRID_VERSION` to `"h_v2.52"`.

### Codegen, Verification & 15W Interleaved Benchmark
- **Disassembly (`objdump -d -M intel`):**
  - `svt_av1_find_best_sub_pixel_tree_pruned`: `4,620 → 3,636` insns (`984` fewer) | `sub rsp: 184 B → 152 B` | all `div 100` (`bias_fp`) eliminated (only the cold `early_exit_th < 0` fallback `idiv 1000` remains).
  - `svt_aom_motion_estimation_b64.isra.0`: `[reg+0x5de0]` (`pa_me_data`) reduced to `5` entry-point loads (removed from all inner loops).
- **`SIGPROF` (`sym_h_v251_10b.txt → sym_h_v252_10b.txt`, `60,527 → 60,370` total):**
  - `svt_av1_find_best_sub_pixel_tree_pruned`: **`761 (1.26%) → 589 (0.98%)`** (**77.4%** of `h_v2.51`, **`22.6%` fewer samples / `29.2%` faster**).
  - `svt_aom_motion_estimation_b64.isra.0`: **`645 (1.07%) → 559 (0.93%)`** (**86.7%** of `h_v2.51`, **`13.3%` fewer samples / `15.4%` faster**).
  - **Combined target total:** **`1,406 (2.33%) → 1,148 (1.91%)`** (**81.65%** of `h_v2.51`, **`258` fewer samples / `22.5%` faster**).
- **Bit-exact SHA-256:** **8/8 PASS** with all 4 hybrid flags enabled (4× 10-bit + 4× 8-bit on `H_10s` CRF 24/32/36 and `testsrc2` CRF 34).
- **10-bit `h_v2.52_10b` (`H_10s.y4m`, Preset 5, CRF 34, `--output-depth 10`, `WARMUP=2`, `RUNS=6`, 15W TDP):** `2352 → 2264 MHz`, `74.5 → 74.0°C`, **Bit-exact: YES** (`fd47462b023a6b38...`; `base r6` replaced attempt 1).
  - **Wall:** `11.5000 → 10.3350s` (**89.87%** of baseline, **11.27% faster**; rounds 1, 5, 6 hit `10.11s`, `10.16s`, `10.11s`; rounds 2–4 dipped to `603–615%` CPU below the 4% outlier threshold)
  - **FPS:** `22.036 → 24.581` (**111.55%** of baseline, **11.55% faster**; peak `25.118 fps`)
  - **User CPU:** `72.62 → 63.27s` (**87.12%** of baseline, **14.78% faster**, **`9.35s` saved** — new all-time 10-bit user CPU record)
- **8-bit `h_v2.52_8b` (`H_10s.y4m`, Preset 5, CRF 34, `WARMUP=2`, `RUNS=6`, 15W TDP):** `2278 → 2350 MHz`, `74.3 → 74.3°C`, **Bit-exact: YES** (`be178d39abd6ba73...`; `base r2` replaced attempt 1).
  - **Wall:** `8.8900 → 7.9700s` (**89.65%** of baseline, **11.54% faster**; best round `7.94s` — new all-time 8-bit wall % record)
  - **FPS:** `28.532 → 31.848` (**111.62%** of baseline, **11.62% faster**; peak `32.021 fps` — new all-time 8-bit FPS % record)
  - **User CPU:** `57.37 → 50.52s` (**88.06%** of baseline, **13.56% faster**, **`6.85s` saved** — new all-time 8-bit user CPU record)

---

## 78. `h_v2.53` — `src_var` Transpose-Add Reductions & `sub_pixel_variance64xh` 2× Unroll

### Workflow Rules Locked In
- **Gate with `SIGPROF` first:** `Build → 10s SIGPROF → trim/revert noise/flat edits → 10-bit SHA-256 → 10-bit 15W bench → commit`.
- **10-bit only** for routine SHA-256 verification and 15W benchmarking (8-bit reserved for targeted regression checks or release builds).

### Screening of Top 9 Symbols (`sym_h_v252_10b.txt` → initial `h_v2.53` 10s `SIGPROF`)
- **Kept (clear wins):**
  - `svt_aom_src_var_avx512icl` (`1.37% → 1.27%`, `0.10 pp` lower share): replaced 3-uop `_mm_hadd_epi32` (`vphaddd`) horizontal reductions with 1-uop transpose-add / `vpshufd`+`vpaddd` (`vphaddd = 0`).
  - `svt_aom_sub_pixel_variance64xh_avx512vnni` (`1.49% → 1.41%`, `0.08 pp` lower share): 2×-unrolled all 9 row loops (`dec edx` was `56` samples).
- **Reverted (flat/noise):** see [OPTIMIZATION_STATUS.md §4](OPTIMIZATION_STATUS.md#4-consolidated-tried--reverted--rejected-experiments).
- **Left untouched:** `#1` `svt_enc_msb_pack2d_avx2_intrin_al` (previously reverted bandwidth-bound), `#3` `hor_6tap` (`filter_ptr` load latency), `#9` `16x16_N4_sub_dct` (`405` insns, `0` spills, single `64 B` stores).

### Changes Kept
1. **`Source/Lib/ASM_AVX512/variance_window_avx512icl.c`:**
   - Replaced `_mm_hadd_epi32` in `hsum4_epi32_128` / `hsum_epi32_128` (and delegated `hsum3_epi32`, `hsum4_epi32`, `hsum_epi32`, `hsum4_epi32_256`, `hsum_epi32_256`) with 1-uop `unpacklo/hi` + `add` and `shuffle` + `add` (`vphaddd = 0`).
2. **`Source/Lib/ASM_AVX512/variance_avx512icl.c`:**
   - 2×-unrolled all 9 loops in `svt_aom_sub_pixel_variance64xh_avx512vnni` with 1-row tails.
3. **`Source/API/EbSvtAv1Enc.h`:** bumped `SVT_AV1_HYBRID_VERSION` to `"h_v2.53"`.

### `SIGPROF`, Verification & 15W 10-bit Interleaved Benchmark
- **`SIGPROF` (`sym_h_v252_10b.txt → sym_h_v253_10b.txt`, `60,370 → 57,909` total, `95.92%` of `h_v2.52`):**
  - `svt_aom_sub_pixel_variance64xh_avx512vnni`: **`899 (1.49%) → 798 (1.38%)`** (**`88.8%` of `h_v2.52`**, `0.11 pp` lower share).
  - `svt_aom_src_var_avx512icl`: **`825 (1.37%) → 735 (1.27%)`** (**`89.1%` of `h_v2.52`**, `0.10 pp` lower share).
  - **Combined target total:** **`1,724 (2.86%) → 1,533 (2.65%)`** (**`88.9%` of `h_v2.52`**, `191` fewer samples, `0.21 pp` lower share).
- **Bit-exact SHA-256 (10-bit):** **4/4 PASS** with all 4 hybrid flags enabled (`H_10s` CRF 24/32/36 and `testsrc2` CRF 34).
- **10-bit `h_v2.53_10b` (`H_10s.y4m`, Preset 5, CRF 34, `--output-depth 10`, `WARMUP=2`, `RUNS=6`, 15W TDP):** `2320 → 2315 MHz`, `72.7 → 72.5°C`, **0 outliers**, **Bit-exact: YES** (`fd47462b023a6b38...`).
  - **Wall:** `11.2750 → 9.9750s` (**88.47%** of baseline, **13.03% faster**; best round `9.92s` — first sub-10s 10-bit median!)
  - **FPS:** `22.486 → 25.440` (**113.14%** of baseline, **13.14% faster**; peak `25.610 fps` — new all-time 10-bit FPS record!)
  - **User CPU:** `71.66 → 62.56s` (**87.30%** of baseline, **14.55% faster**, **`9.10s` saved**; best round `62.25s`)

## 79. h_v2.54 — Direct 10-bit SB Packing into `pcs->input_frame16bit`

### Screening & Inspection
- **`svt_aom_store16bit_input_src` (`343` samples, `0.59%` of 10-bit CPU):** compiled with SSE2 (`-mno-avx`) inside `Source/Lib/Codec/coding_loop.c`, copying `128 B`/`256 B` SB rows via 16-byte `movdqu`/`movups` loops.
- **`svt_sad_loop_kernel_avx512_intrin` (`488` samples, `0.84%`):** hottest loop (`0x62cd40..0x62cdb8`) uses `vdbpsadbw`/`vpermd`/`vpermq` with 2× trailing `vmovdqa64` register moves; secondary YMM loop (`0x628146..0x62818c`) uses `vmpsadbw`. Left untouched in this commit.
- **`pad_hbd_pictures()` (`Source/Lib/Codec/product_coding_loop.c:10487`):** only caller is `svt_aom_init_sb_data()` (line `11123`). It previously packed each SB into thread-local `ctx->input_sample16bit_buffer`, padded unconditionally, then copied the SB into `pcs->input_frame16bit` via `svt_aom_store16bit_input_src()` and returned `pcs->input_frame16bit`.

### Changes Kept
1. **`Source/Lib/Codec/product_coding_loop.c`:**
   - In `pad_hbd_pictures()`, pack Y/U/V directly into `pcs->input_frame16bit` at `(sb_org_x, sb_org_y)` using `dst_pic->{y,u,v}_stride`.
   - Guard `svt_aom_pad_input_picture_16bit()` behind `if (luma_pad_width || luma_pad_height)` and pad in-place on edge SBs.
   - Removed the redundant `svt_aom_store16bit_input_src()` copy call from the MD path.
2. **`Source/API/EbSvtAv1Enc.h`:** bumped `SVT_AV1_HYBRID_VERSION` to `"h_v2.54"`.

### `SIGPROF`, Verification & 15W 10-bit Interleaved Benchmark
- **`SIGPROF` (`sym_h_v253_10b.txt → sym_h_v254_directpack_10b.txt`, `57,909 → 58,422` total):**
  - `svt_aom_store16bit_input_src`: **`343 (0.59%) → 0`** (eliminated, `0` samples in Top 500).
  - `svt_compressed_packmsb_avx2_intrin`: `833 (1.44%) → 918 (1.57%)` (strided destination writes).
  - **Combined total:** **`1,176 (2.03%) → 918 (1.57%)`** (**`78.06%` of `h_v2.53`**, `258` fewer samples).
- **Bit-exact SHA-256 (10-bit):** **4/4 PASS** (`H_10s` CRF 24/32/34/36, 60 frames, all 4 hybrid flags enabled).
- **10-bit `h_v2.54_10b` (`H_10s.y4m`, Preset 5, CRF 34, `--output-depth 10`, `WARMUP=2`, `RUNS=6`, 15W TDP):** `2319 → 2346 MHz`, `72.6 → 72.1°C`, 1 base outlier rerun (`r1`: `11.85s → 11.40s`), **Bit-exact: YES** (`fd47462b023a6b38...`).
  - **Wall:** `11.3800 → 10.0050s` (**87.92%** of baseline, **13.74% faster**; best round `9.96s`)
  - **FPS:** `22.269 → 25.379` (**113.97%** of baseline, **13.97% faster**; peak `25.464 fps`)
  - **User CPU:** `71.82 → 62.57s` (**87.12%** of baseline, **14.78% faster**, **`9.25s` saved**; best round `62.32s`)

## 80. h_v3.0 — Dist Release, Reusable Verification Script & 10-run Benchmarks

### Changes
1. **`Source/API/EbSvtAv1Enc.h`:** bumped `SVT_AV1_HYBRID_VERSION` to `"h_v3.0"`.
2. **`tools/hybrid_bench/verify_dist.sh` (new standalone script):**
   - `--pre`: checks `SVT_AV1_HYBRID_VERSION`, scans all of `Source/**/*.{c,h}` for `@PLT` and inline `__asm__` named `call`/`jmp` targets, checks `-DCMAKE_INSTALL_LIBDIR=lib` in `build_hybrid.sh`, and checks `-lvulkan` in `PC_LIBS_PRIVATE` in `Source/Lib/CMakeLists.txt`.
   - `--post`: verifies `lib/` layout (no `lib64/`), `-lvulkan` in `SvtAv1Enc.pc` `Libs.private`, `--version` smoke run, real static link smoke test via `pkg-config --static --libs`, and `readelf -d` check for no `RPATH`/`RUNPATH` on shared `.so` and `SvtAv1EncApp`.
3. **`tools/hybrid_bench/build_hybrid.sh`:** calls `verify_dist.sh --pre` before and `verify_dist.sh --post` after `--dist` builds.
4. **`dist/svt-av1-hybrid-{static,shared}.tar.gz`:** rebuilt for `h_v3.0` (`LTO=ON, PGO=ON, ENABLE_STACK_PROTECTOR=OFF, SKIP_RPATH=ON, CMAKE_INSTALL_LIBDIR=lib`, `7m 20s`).
   - `--pre`: **5 passed, 0 failed**.
   - `--post`: **9 passed, 0 failed** (static link smoke test PASS, no `RPATH`/`RUNPATH`, both binaries report `h_v3.0`).

### 15W Interleaved Benchmarks (`H_10s.y4m`, Preset 5, CRF 34, `WARMUP=2, RUNS=10`, `HYB_TAR=dist/svt-av1-hybrid-shared.tar.gz`)
- **10-bit `h_v3.0_10b`:** `2327 → 2284 MHz`, `75.1 → 74.8°C`, **Bit-exact: YES** (`fd47462b023a6b38...`).
  - **Wall:** `11.3250 → 10.0350s` (**88.61%** of baseline, **12.86% faster**)
  - **FPS:** `22.370 → 25.296` (**113.08%** of baseline, **13.08% faster**)
  - **User CPU:** `72.1850 → 63.3700s` (**87.79%** of baseline, **12.21% less** / **13.91% faster**, **`8.82s` saved**)
- **8-bit `h_v3.0_8b`:** `2276 → 2300 MHz`, `74.6 → 74.6°C`, **Bit-exact: YES** (`be178d39abd6ba73...`).
  - **Wall:** `8.7400 → 7.8650s` (**89.99%** of baseline, **11.13% faster**)
  - **FPS:** `29.038 → 32.325` (**111.32%** of baseline, **11.32% faster**)
  - **User CPU:** `56.88 → 50.47s` (**88.73%** of baseline, **12.70% faster**, **`6.41s` saved**)

## 81. h_v3.1 — Inline `svt_av1_mv_bit_cost`, Remaining AVX2 Dispatch Gaps, Packed `log_scale > 0` Quantize, and `md_encode_block` Sort Cache

### Root Causes & Audits
- **Regression #1 (`svt_av1_mv_bit_cost`):** In `h_v2.33`, `svt_av1_mv_bit_cost` was inlined into callers. In `h_v3.0`, it became an out-of-line `175 B` function (`150` samples / `0.33%` on 8-bit, `172` samples / `0.29%` on 10-bit) clamping MV diffs via `MIN(MAX(...))` and calling `svt_mv_cost()`, which clamped a second time.
- **Regression #2 (`md_encode_block` & `setup_ref_mv_list`):**
  - `md_encode_block`'s class counting sort (`product_coding_loop.c`) strided `168` bytes (`0xa8`) across `ctx->fast_cand_array[i].cand_class` twice (counting pass + scatter pass).
  - `setup_ref_mv_list` hot PCs (`0x33586` `INVALID_MV` check on `tpl_mvs`, `0x34d40` 12-byte stack linear scan, `0x34d60` MV scaling) remain memory-latency bound; no low-risk structural change was kept in `h_v3.1`.
- **Regression #3 (`svt_aom_full_loop_uv`):** Flat PC distribution (`358` samples 8-bit / `458` 10-bit; top single PC only `7` / `13` samples), confirming no single hotspot regression to rewrite.
- **Remaining 8-bit AVX2 Top-120 Functions & Missed Dispatch Gaps:**
  - `svt_dav1d_inv_txfm_add_avx2` (`184` samples) allocated an `8 KB` `dqcoeff_16` frame and dynamic 32B realignment before DC-only / `TX_16X16 DCT_DCT` AVX-512 fast paths, with un-unrolled row copies.
  - `svt_av1_dr_prediction_z2_avx2` (`100` samples) handled `bw < 16 && (upsample_above || upsample_left)` from `svt_av1_dr_prediction_z2_avx512`.
  - `svt_aom_variance16x32` (`101` samples) and `svt_aom_variance16x64` were omitted from `variance_avx512.c` and `aom_dsp_rtcd.{c,h}` despite `variance16_avx512` already existing.
  - `svt_aom_downsample_2d` (`98` samples 8-bit, ~`78` 10-bit) lacked an AVX-512 `decim_step == 2` path.
  - `svt_av1_fwd_txfm2d_{16x32,32x16}_avx512` dispatched 8-bit `DCT_DCT` to AVX2 (`fdct32_x16_avx2`, `102` samples).
- **Quantize (`svt_aom_quantize_b_avx512`):** `log_scale > 0` (`32x32` / `64x64`) fell into 16-wide `int32` `quantize_b_16_epi32`. Reverted branchless `quantize_b_16_epi32`: see [OPTIMIZATION_STATUS.md §4](OPTIMIZATION_STATUS.md#4-consolidated-tried--reverted--rejected-experiments).

### Changes
1. **`Source/Lib/Codec/rd_cost.h` & `Source/Lib/Codec/rd_cost.c`:** Inlined `svt_av1_mv_bit_cost` as `static INLINE` with a single cold unsigned range check, indexing `mvjcost`/`mvcost` directly; removed the out-of-line definition from `rd_cost.c`.
2. **`Source/Lib/ASM_AVX512/intra_pred_avx512.c`:** Added 8-bit `dr_prediction_z2_small_up_avx512()` and dispatched `bw < 16 && (upsample_above || upsample_left)` (with `upsample_left && bh > 32` fallback to AVX2).
3. **`Source/Lib/ASM_AVX2/av1_inv_txfm_avx2.c`:** Outlined `dav1d_inv_txfm_add_body_avx2()` (`noinline`) so DC-only and `TX_16X16 DCT_DCT` AVX-512 fast paths skip the `8 KB` stack frame and dynamic realignment; 4x/2x-unrolled the `dst_r -> dst_w` row-copy loops.
4. **`Source/Lib/ASM_AVX512/variance_avx512.c`, `Source/Lib/Codec/aom_dsp_rtcd.{c,h}`:** Enabled `svt_aom_variance16x32_avx512` and `svt_aom_variance16x64_avx512`, and added `svt_aom_downsample_2d_avx512()` (`decim_step == 2`, 64-byte input / 32-byte `vpmovwb` output, masked tail; AVX2 fallback for other steps).
5. **`Source/Lib/ASM_AVX512/lowbd_fwd_txfm2d_avx512.c`, `Source/Lib/ASM_AVX512/highbd_fwd_txfm_AVX512.c`, `Source/Lib/Codec/aom_dsp_rtcd.h`:** Added native AVX-512 `fdct16_x32_avx512`, `round_shift_sqrt2_x32`, `svt_lbd_fwd_txfm2d_16x32_dct_avx512`, and `svt_lbd_fwd_txfm2d_32x16_dct_avx512`, replacing AVX2 calls for 8-bit `DCT_DCT`.
6. **`Source/Lib/ASM_AVX512/av1_quantize_avx512.c`:** Added `quantize_b_32_packed_ls()` for `log_scale > 0 && n_coeffs >= 32` using full unsigned 16x16 to 32 product (`mullo_epi16` + `mulhi_epu16`) shifted right by `log_scale` (no `int16` overflow), with `EB_UNLIKELY(keep)` so zero chunks execute a tight straight-line 13-instruction store loop (`0x613f20..0x613f6f`).
7. **`Source/Lib/Codec/product_coding_loop.c`:** Cached `uint8_t cand_cls[MODE_DECISION_CANDIDATE_MAX_COUNT]` during `md_encode_block`'s Pass 1 counting sort and added a `fast_candidate_total_count == 1` fast path.
8. **`Source/API/EbSvtAv1Enc.h`:** Bumped `SVT_AV1_HYBRID_VERSION` to `"h_v3.1"`.

### `SIGPROF` Summary (`H_10s.y4m`, Preset 5, CRF 34, 4 hybrid flags ON)
- `svt_av1_mv_bit_cost`: `172` to `0` (10-bit), `150` to `0` (8-bit).
- `svt_av1_dr_prediction_z2` (8-bit): `z2_avx2` `100` to `0`; combined `z2_avx2` + `z2_avx512` `278` to `217` (`78.06%`, `21.94%` fewer samples).
- `svt_dav1d_inv_txfm_add_avx2` (8-bit): `184` to `37` entry + `98` body = `135` (`73.37%`, `26.63%` fewer samples).
- `svt_aom_variance16x32`: `101` (AVX2) to `71` (AVX-512, 8-bit, `70.30%`); `55` (10-bit).
- `svt_aom_downsample_2d`: `98` (AVX2) to `71` (AVX-512, 8-bit, `72.45%`); `85` (10-bit).
- `fdct32_x16_avx2` (8-bit): `102` to `0` (inlined into `16x32` `40` + `32x16` `69`).
- `svt_aom_quantize_b_avx512`: `583` to `554` (8-bit, `95.03%`); `504` to `489` (10-bit, `97.02%`).
- `md_encode_block`: `969` to `890` (10-bit, `91.85%`); `831` to `857` (8-bit).
- Remaining non-AVX-512 Top-120 symbols: see [OPTIMIZATION_STATUS.md §3](OPTIMIZATION_STATUS.md#3-remaining-non-avx-512-avx2-symbols-in-top-120-prof_v31_15w_8b10b).

### Bit-Exact SHA-256 Verification (`H_10s.y4m`, Preset 5, 4 hybrid flags ON)
- **10/10 PASS** across CRFs `10, 24, 32, 34, 36` on both 8-bit and 10-bit (full-clip CRF 34 hashes: 8-bit `be178d39abd6ba73...`, 10-bit `fd47462b023a6b38...`; CRF 10: 8-bit `361bb333...`, 10-bit `614b5c3b...`).

### 15W Interleaved Benchmarks (`H_10s.y4m`, Preset 5, CRF 34, `WARMUP=1, RUNS=6`)
- **Baseline (`OriginalBin/lto_on_pgo_off`) vs `HybridBin` (`h_v3.1`):**
  - **8-bit (`2351` to `2336 MHz`, `71.2` to `71.3°C`, 1 base + 1 hyb outlier rerun, Bit-exact: YES):**
    - **Wall:** `8.8800` to `7.9550s` (**89.58%** of baseline, **11.63% faster**)
    - **FPS:** `28.5625` to `31.9365` (**111.81%** of baseline, **11.81% faster**)
    - **User CPU:** `56.5700` to `49.7250s` (**87.90%** of baseline, **12.10% less** / **13.77% faster**, **`6.85s` saved**)
  - **10-bit (`2352` to `2310 MHz`, `72.2` to `72.0°C`, Bit-exact: YES):**
    - **Wall:** `11.5400` to `10.1400s` (**87.87%** of baseline, **13.81% faster**)
    - **FPS:** `21.975` to `25.025` (**113.88%** of baseline, **13.88% faster**, new 10-bit FPS ratio record)
    - **User CPU:** `71.71` to `62.62s` (**87.32%** of baseline, **14.52% faster**, **`9.09s` saved**)
- **`h_v3.0` (`6a9ef0f:HybridBin`, PGO=OFF) vs `h_v3.1` (`HybridBin`, PGO=OFF, 4 hybrid flags on both):**
  - **8-bit:** wall `7.9150` to `7.8600s` (**99.31%**, **0.70% faster**), user CPU `49.72` to `49.62s` (**99.80%**, **0.20% faster**, 6/6 rounds lower user CPU).
  - **10-bit:** wall `10.0100` to `10.0100s` (**100.00%**), user CPU `62.53` to `62.52s` (**99.98%**, **0.02% faster**, 4/6 rounds lower user CPU).

*(Note: `dist/` tarballs were not rebuilt in this commit; still at `h_v3.0`.)*

## 82. `h_v3.2` — Fix 5 Latent Bugs & Portability Issues, Refresh `dist/` & Benchmark vs `OriginalBin/ffmpeg_builds`

### Changes
1. **`Source/Lib/Codec/aom_dsp_rtcd.c`:** Guarded `svt_aom_sub_pixel_variance_cross_half = svt_aom_sub_pixel_variance_cross_half_avx512;` with `if (flags & EB_CPU_FLAGS_AVX512F)` to avoid `SIGILL` on non-AVX-512 CPUs under `NATIVE=OFF`.
2. **`Source/Lib/Codec/common_dsp_rtcd.c`:** Moved `svt_av1_highbd_dr_prediction_z2 = svt_av1_highbd_dr_prediction_z2_avx512;` inside `#if CONFIG_ENABLE_HIGH_BIT_DEPTH`.
3. **`Source/Lib/Codec/pic_operators.c`:** Fixed `svt_aom_pack_2d_pic()` passing `v_stride` / `v_stride_bit_inc` instead of `u_stride` / `u_stride_bit_inc` for the U plane.
4. **`Source/Lib/Codec/full_loop.c`:** Moved `cb_full_distortion[DIST_SSIM]` and `cr_full_distortion[DIST_SSIM]` accumulation inside `if (ssim_level == SSIM_LVL_1 || ssim_level == SSIM_LVL_3)` so uninitialized `txb_full_distortion[DIST_SSIM]` is never read when `ssim_level == 0`.
5. **`Source/Lib/Codec/src_ops_process.c`:** Removed dead `double tp0 = scs->static_config.vk_hybrid_stats ? 0.0 : 0.0;` and `(void)tp0;`.
6. **`Source/API/EbSvtAv1Enc.h`:** Bumped `SVT_AV1_HYBRID_VERSION` to `"h_v3.2"`.
7. **`Build/pgohelper.cmake` & `tools/hybrid_bench/build_hybrid.sh` (PGO fix + targeted `10b P5 CRF 32/34/36` training):**
   - Root cause #1 (silent shared PGO skip): `-DCMAKE_SKIP_RPATH=ON` stripped build-tree RPATH from `Bin/Release/SvtAv1EncApp`, causing `PGOGenerateProfile` to load system `/lib64/libSvtAv1Enc.so.4` (`4.3.0`) instead of the PGO-instrumented `Bin/Release/libSvtAv1Enc.so.4` (`undefined symbol: __gcov_indirect_call`, `0` `.gcda`, `288` `-Wmissing-profile` warnings). Switched to `-DCMAKE_SKIP_INSTALL_RPATH=ON`, passed `LD_LIBRARY_PATH="$BIN_SRC_DIR"` to `RunPGO`, added a fail-fast `gcda_count == 0` guard in `build_hybrid.sh`, and checked `RESULT_VARIABLE` (plus empty video list) in `pgohelper.cmake`.
   - Root cause #2 (8-bit-only / Preset 2 dilution): first tested balanced 8b+10b P2+P5 passes (resolved the 10-bit regression vs `PGO=OFF`), then compared head-to-head (`1w 6r`, 15W) against targeted `10b P5 CRF 32/34/36` with all 4 hybrid flags ON on `stefan_sif.y4m`. Dropping the Preset 2 passes (which accounted for ~82% of training time with hybrid flags OFF) beat balanced training on **both** depths (`12/12` user CPU wins: 10b user `61.9950 → 61.0300s`, `98.44%`, `1.56% less`; 8b user `49.1350 → 48.6050s`, `98.92%`, `1.08% less`). Adopted `10b P5 CRF 32/34/36` as the `pgohelper.cmake` profile.
8. **Rebuilt `HybridBin/` (`LTO=ON, PGO=OFF, SP=OFF, NATIVE=OFF`, `1m 42s`) and `dist/svt-av1-hybrid-{static,shared}.tar.gz` (`LTO=ON, PGO=ON, SP=OFF, NATIVE=OFF, SKIP_INSTALL_RPATH=ON`, `7m 19s`, `30M` / `3.7M`; `static` `287` `.gcda` / `1` `-Wmissing-profile` for `vector.c`, `shared` `288` `.gcda` / `0` `-Wmissing-profile`).**

### Verification
- `verify_dist.sh --pre`: **5 passed, 0 failed** | `verify_dist.sh --post`: **9 passed, 0 failed** (static link smoke test PASS, zero `RPATH`/`RUNPATH` on installed `libSvtAv1Enc.so.4.3.1` and `SvtAv1EncApp`, both tarballs report `h_v3.2`).
- **Bit-exact SHA-256 vs `OriginalBin/ffmpeg_builds` (`H_10s.y4m`, Preset 5, 4 hybrid flags ON):** **8/8 PASS** (8-bit & 10-bit across CRFs `24, 32, 34, 36`; CRF 34: 8b `be178d39abd6ba73...`, 10b `fd47462b023a6b38...`).
- **Portability & targeted checks:** `--asm avx2` 30f smoke PASS (8b & 10b); `--tune 2` SSIM 30f bit-exact PASS (`25e3a43e99a9faae...`); `--enable-vk-hybrid 1 --enable-tpl-hybrid 1` 20f smoke PASS.

### 15W Interleaved Benchmarks vs `OriginalBin/ffmpeg_builds` (`H_10s.y4m`, Preset 5, CRF 34, `WARMUP=1, RUNS=8`, 4 hybrid flags ON)
- **`HybridBin/` (`LTO=ON, PGO=OFF, SP=OFF, NATIVE=OFF`):**
  - **8-bit (`2330 → 2356 MHz`, `74.1 → 73.8°C`, Bit-exact: YES):**
    - **Wall:** `9.5100 → 7.9150s` (**83.23%** of baseline, **20.15% faster**)
    - **FPS:** `26.648 → 32.147` (**120.64%** of baseline, **20.64% faster**)
    - **User CPU:** `61.6900 → 50.1750s` (**81.33%** of baseline, **18.67% less** / **22.95% faster**, **`11.52s` saved**)
  - **10-bit (`2316 → 2304 MHz`, `74.0 → 74.0°C`, Bit-exact: YES):**
    - **Wall:** `12.2700 → 10.0700s` (**82.07%** of baseline, **21.85% faster**)
    - **FPS:** `20.625 → 25.198` (**122.17%** of baseline, **22.17% faster**)
    - **User CPU:** `77.9700 → 63.0200s` (**80.83%** of baseline, **19.17% less** / **23.72% faster**, **`14.95s` saved**)
- **`dist/svt-av1-hybrid-static.tar.gz` (`LTO=ON, PGO=ON, SP=OFF, NATIVE=OFF`, `287` `.gcda`, `10b P5 CRF 32/34/36`):**
  - **8-bit (`2328 → 2300 MHz`, `73.5 → 73.6°C`, Bit-exact: YES; 1 hyb outlier rerun):**
    - **Wall:** `9.3650 → 7.5150s` (**80.25%** of baseline, **24.62% faster**)
    - **FPS:** `27.064 → 33.807` (**124.92%** of baseline, **24.92% faster**)
    - **User CPU:** `61.3550 → 48.3100s` (**78.74%** of baseline, **21.26% less** / **27.00% faster**, **`13.05s` saved**)
  - **10-bit (`2308 → 2302 MHz`, `74.0 → 73.8°C`, Bit-exact: YES):**
    - **Wall:** `12.0750 → 9.6650s` (**80.04%** of baseline, **24.94% faster**)
    - **FPS:** `20.988 → 26.267` (**125.15%** of baseline, **25.15% faster**)
    - **User CPU:** `78.0450 → 61.0450s` (**78.22%** of baseline, **21.78% less** / **27.85% faster**, **`17.00s` saved**)
- **`dist/svt-av1-hybrid-shared.tar.gz` (`LTO=ON, PGO=ON, SP=OFF, NATIVE=OFF`, `288` `.gcda`, `10b P5 CRF 32/34/36`):**
  - **8-bit (`2322 → 2301 MHz`, `74.2 → 74.1°C`, Bit-exact: YES; 2 hyb outliers rerun):**
    - **Wall:** `9.3600 → 7.5650s` (**80.82%** of baseline, **23.73% faster**)
    - **FPS:** `27.099 → 33.541` (**123.78%** of baseline, **23.78% faster**)
    - **User CPU:** `61.6350 → 48.7050s` (**79.02%** of baseline, **20.98% less** / **26.55% faster**, **`12.93s` saved**)
  - **10-bit (`2303 → 2287 MHz`, `74.2 → 74.2°C`, Bit-exact: YES):**
    - **Wall:** `12.1300 → 9.7250s` (**80.17%** of baseline, **24.73% faster**)
    - **FPS:** `20.881 → 26.117` (**125.07%** of baseline, **25.07% faster**)
    - **User CPU:** `78.0650 → 61.4100s` (**78.67%** of baseline, **21.33% less** / **27.12% faster**, **`16.66s` saved**)

### Isolated PGO Gain: `HybridBin` (`PGO=OFF`) vs `dist/` (`PGO=ON`, `10b P5 CRF 32/34/36`, 4 hybrid flags ON on both, 15W, `WARMUP=1, RUNS=4`)
- **`dist/static` 8-bit:** wall `7.7400 → 7.4600s` (**96.38%**, **3.75% faster**), user `50.1700 → 48.5450s` (**96.76%**, **3.24% less** / **3.35% faster**, `1.62s` saved, **4/4** rounds faster).
- **`dist/static` 10-bit:** wall `9.8500 → 9.5950s` (**97.41%**, **2.66% faster**), user `63.1650 → 61.3200s` (**97.08%**, **2.92% less** / **3.01% faster**, `1.84s` saved, **4/4** rounds faster).
- **`dist/shared` 8-bit:** wall `7.7050 → 7.5150s` (**97.53%**, **2.53% faster**), user `50.2300 → 48.8250s` (**97.20%**, **2.80% less** / **2.88% faster**, `1.40s` saved, **4/4** rounds faster).
- **`dist/shared` 10-bit:** wall `9.8800 → 9.6900s` (**98.08%**, **1.96% faster**), user `63.1250 → 61.2200s` (**96.98%**, **3.02% less** / **3.11% faster**, `1.91s` saved, **4/4** rounds faster).
*(Previously: 8-bit-only `dist/static` regressed 10-bit wall `9.7500 → 9.8850s` (`101.38%`, `0/4` wins); balanced 8b+10b P2+P5 recovered `1.48%` less 10b / `1.97%` less 8b user CPU on `static`; switching to `10b P5 CRF 32/34/36` improved further to `2.92%` less 10b / `3.24%` less 8b user CPU.)*

## 83. `h_v3.3` — Tier 1 Redundancy Removal Batch (9 Structural Wins, `#6` Reverted)

### Changes
1. **#1 TPL duplicate `N4_sub_dct` + subpel reuse (`Source/Lib/Codec/src_ops_process.c`):** When `pcs->tpl_src_data_ready == 0 && best_mode == NEWMV && !ref_in_slide_window`, reuses `dqcoeff`, `src_eob`, `recon_error`, `sse`, `src_rate_cost`, and `compensated_blk` (when `use_sad_in_src_search && subpel_mv`) instead of repeating `tpl_residual_fwd_txfm`, `get_quantize_error`, `rate_estimator`, and `svt_aom_enc_make_inter_predictor`.
2. **#2 10-bit axis-specific `INTERPOLATION_OFFSET` packing (`Source/Lib/Codec/inter_prediction.c`, `Source/Lib/Codec/enc_inter_prediction.c`):** For unscaled blocks, packs `ox = subpel_x ? 4 : 0`, `oy = subpel_y ? 4 : 0` (keeping `8` when scaled) instead of unconditionally packing an 8-px halo on all 4 sides.
3. **#3 Skip redundant `set_unscaled_input_16bit` (`Source/Lib/Codec/cdef_process.c`):** Skipped when `enhanced_unscaled_pic->bit_depth > 8`, `enhanced_unscaled_pic == enhanced_pic`, `resize_mode == RESIZE_NONE`, and `!frame_superres_enabled`.
4. **#4 Eliminated redundant 10-bit EncDec SB repack & 48 KB/SB copy (`Source/Lib/Codec/enc_dec_process.c`, `Source/Lib/Codec/coding_loop.c`):** Skips packing when `hbd_md == 1` (already packed in `pcs->input_frame16bit`), packs directly into `pcs->input_frame16bit` when `hbd_md == 0`, and reads `pcs->input_frame16bit` directly in `av1_encode_loop`.
5. **#5 Interior-only 10-bit TF pack/unpack (`Source/Lib/Codec/pic_operators.h`, `Source/Lib/Codec/pic_operators.c`, `Source/Lib/Codec/temporal_filtering.c`):** Added `svt_aom_pack_highbd_pic_interior` (interior pack + `svt_aom_generate_padding16_bit`) and `svt_aom_unpack_highbd_pic_interior` (interior unpack only; `pad_and_decimate_filtered_pic` re-pads borders immediately after).
6. **#7 Hoisted outer neighbor scans in `setup_ref_mv_list` (`Source/Lib/Codec/adaptive_mv_pred.c`):** Split the per-ref loop after temporal MFMV so `TOP-LEFT`, `ROW-3/5`, and `COL-3/5` run once via `scan_*_mbmi_all(..., count_newmv=0)`. Deleted now-dead `add_ref_mv_candidate`, `scan_row_mbmi`, `scan_col_mbmi`, and `scan_blk_mbmi`.
7. **#9 `svt_aom_inter_pu_prediction_av1` light path for 10-bit (`Source/Lib/Codec/enc_inter_prediction.c`):** Guarded `ref_pic_list1` lookup on `is_compound`, extended `plain_chroma_inter_prediction` to accept `hbd_md`, and dropped the `!hbd_md` guard so plain 10-bit base frames route through `av1_inter_prediction_light_pd1`.
8. **#10 Hoisted / reused spatial SSE & SSIM (`Source/Lib/Codec/product_coding_loop.c`, `Source/Lib/Codec/full_loop.c`):** Caches `DIST_CALC_PREDICTION` across `tx_type` iterations in `tx_type_search`, and reuses `DIST_CALC_RESIDUAL = DIST_CALC_PREDICTION` when `eob == 0` in `tx_type_search`, luma `full_loop`, and Cb/Cr `full_loop`.
9. **#14 Removed dead 72 KB/block TF `memset`s (`Source/Lib/Codec/temporal_filtering.c`):** Deleted unconditional `accumulator`/`counter` zeroing in `produce_temporally_filtered_pic[_ld]` (overwritten by `apply_filtering_central[_highbd]`).
10. **`Source/API/EbSvtAv1Enc.h`:** Bumped `SVT_AV1_HYBRID_VERSION` to `"h_v3.3"`.

### Reverted
- **#6 (`hor_6tap` `vpdpbusd` in `convolve_2d_avx512icl.c`):** Regressed `SIGPROF` (`971 → 1063` in 10b, `109.47%`; `935 → 1033` in 8b, `110.48%`). Microbenchmark confirmed 6 overlapping unaligned loads + `int32 → int16` pack/unpack overhead lose to `vpshufb`/`vpmaddubsw` on Tiger Lake (`w == 64`: `716.2 → 839.6 cyc` at `off=2`, `117.2%`; `w == 32`: `389.9 → 522.1 cyc` at `off=2`, `133.9%`). Reverted cleanly.

### Verification
- **`SIGPROF` (15W, `WARMUP=1`, `sym_v33_b1n6` / `sym_v33_b2` vs `sym_v31_15w`):**
  - 10b `svt_enc_msb_pack2d_avx2_intrin_al`: `1128 → 911` (**80.76%**, **23.82% faster**)
  - 10b `svt_compressed_packmsb_avx2_intrin`: `827 → 744` (**89.96%**, **11.16% faster**)
  - 10b `svt_spatial_full_distortion_kernel_avx512vnni`: `499 → 438` (**87.78%**, **13.93% faster**)
  - 10b `svt_full_distortion_kernel16_bits_avx512`: `372 → 324` (**87.10%**, **14.81% faster**)
  - 10b `prepare_input_picture.lto_priv.0`: `303` samples (`0.52%`) → dropped out of Top 80
  - 8b / 10b `setup_ref_mv_list`: `984 → 804` (**81.71%**, **22.39% faster**) / `928 → 852` (**91.81%**, **8.92% faster**)
- **Bit-exact SHA-256 vs `OriginalBin/ffmpeg_builds`:** `H_10s.y4m` P5 CRF 34 **10b** PASS (`fd47462b023a6b38...`), **8b** PASS (`be178d39abd6ba73...`), `--tune 2` SSIM 10b 30f PASS (`474f5d2de15cad8a...`).

### 15W Interleaved Benchmarks (`H_10s.y4m`, Preset 5, CRF 34, `WARMUP=1, RUNS=6`, 4 hybrid flags ON)
- **`HybridBin/` (`h_v3.3`, `LTO=ON, PGO=OFF, SP=OFF, NATIVE=OFF`) vs `OriginalBin/ffmpeg_builds/`:**
  - **10-bit (`2329 → 2317 MHz`, `72.2 → 71.8°C`, Bit-exact: YES; 1 base outlier rerun):**
    - **Wall:** `11.9600 → 9.6850s` (**80.98%** of baseline, **23.49% faster**)
    - **FPS:** `21.177 → 26.234` (**123.88%** of baseline, **23.88% faster**)
    - **User CPU:** `77.07 → 61.21s` (**79.42%** of baseline, **20.58% less** / **25.91% faster**, **`15.86s` saved**)
  - **8-bit (`2384 → 2338 MHz`, `72.9 → 72.8°C`, Bit-exact: YES; 1 base + 1 hyb outlier rerun):**
    - **Wall:** `9.3050 → 7.7100s` (**82.86%** of baseline, **20.69% faster**)
    - **FPS:** `27.237 → 32.927` (**120.89%** of baseline, **20.89% faster**)
    - **User CPU:** `60.90 → 49.40s` (**81.12%** of baseline, **18.88% less** / **23.28% faster**, **`11.50s` saved**)
- **Isolated A/B `h_v3.2` (`PGO=OFF`) vs `h_v3.3` (`PGO=OFF`, `1w 6r`, 15W, 4 flags ON):**
  - **10-bit:** wall `10.0300 → 9.8350s` (**98.06%**, **1.98% faster**, 5/6 wins), user `62.6250 → 61.3700s` (**98.00%**, **2.00% less**, `1.25s` saved, **6/6** wins).
  - **8-bit:** wall `7.9050 → 7.8400s` (**99.18%**, **0.83% faster**, 4/6 wins), user `49.9150 → 49.8300s` (**99.83%**, **0.17% less**, `0.09s` saved, 4/6 wins).

*(Note: `dist/` tarballs were not rebuilt in this commit; still at `h_v3.2`.)*

## 84. `h_v3.4` — 10-bit Luma Intra Edge Cache (`#8`) & Tier 2 CDEF / SIMD Wins (`#13`, `#17`)

### Changes
1. **#8 10-bit luma intra edge cache (`Source/Lib/Codec/md_process.h`, `Source/Lib/Codec/enc_intra_prediction.c`):** Extended `IntraEdgeCache` and `DrEdgeSlot` with `uint16_t` edge buffers, added `prepare_dr_edges_high` and `build_dr_predictor_cached_high`, and enabled caching for `is_16bit && !plane`. Eliminates `get_intra_edge_px`, double stack copies, and redundant `filter_intra_edge_high`/`upsample_intra_edge_high` across angle deltas.
2. **#13 CDEF 10-bit (`Source/Lib/ASM_AVX2/cdef_block_avx2.c`, `Source/Lib/Codec/cdef_process.c`):** Dispatched `BLOCK_8X4` through RTCD `svt_cdef_filter_block_8xn_16` instead of hardcoding AVX2, and replaced indirect `svt_memset` with direct `memset` for the per-FB sentinel reset.
3. **#17 SIMD kernels (`Source/Lib/ASM_AVX512/pic_operators_intrin_avx512.c`, `Source/Lib/ASM_AVX512/spatial_dist_avx512icl.c`):**
   - `residual32x2_avx512` and `residual64_avx512`: replaced cross-lane `permutexvar_epi64` + `unpack(zero)` with direct `_mm512_cvtepu8_epi16`.
   - `svt_full_distortion_kernel16_bits_avx512`: added `area_width == 128` path flushing `sum32_to64_avx512` every 8 rows instead of every row.
   - `svt_spatial_full_distortion_kernel_avx512vnni`: added `case 4:` using `_mm256_dpwssd_epi32` so 4-wide blocks stop bouncing to non-VNNI.
4. **`Source/API/EbSvtAv1Enc.h`:** Bumped `SVT_AV1_HYBRID_VERSION` to `"h_v3.4"`.

### Verification
- **`SIGPROF` (15W, `WARMUP=1`, `sym_v34_{10b,8b}.txt` vs `sym_v33_b2_{10b,8b}.txt`):**
  - 10b total samples: `58310 → 57007` (**97.77%**, **2.28% faster**)
  - 10b `build_intra_predictors_high`: `711 → 496` (**69.76%**, **43.35% faster**)
  - 10b `get_intra_edge_px`: `461` samples (`0.79%`) → dropped completely out of Top 200
- **Bit-exact SHA-256 vs `OriginalBin/ffmpeg_builds`:** `H_10s.y4m` P5 CRF 34 **10b** PASS (`fd47462b023a6b38...`), **8b** PASS (`be178d39abd6ba73...`).

### 15W Interleaved Benchmarks (`H_10s.y4m`, Preset 5, CRF 34, `WARMUP=1, RUNS=6`, 4 hybrid flags ON)
- **`HybridBin/` (`h_v3.4`, `LTO=ON, PGO=OFF, SP=OFF, NATIVE=OFF`) vs `OriginalBin/ffmpeg_builds/`:**
  - **8-bit (`2342 → 2316 MHz`, `73.2 → 73.3°C`, Bit-exact: YES; 1 base + 1 hyb outlier rerun):**
    - **Wall:** `9.4750 → 7.8750s` (**83.11%** of baseline, **16.89% less**)
    - **FPS:** `26.763 → 32.322` (**120.77%** of baseline, **20.77% faster**)
    - **User CPU:** `61.49 → 49.87s` (**81.10%** of baseline, **18.90% less**, **`11.62s` saved**)
  - **10-bit (`2356 → 2288 MHz`, `72.4 → 72.2°C`, Bit-exact: YES; 1 base outlier rerun):**
    - **Wall:** `12.1700 → 9.7150s` (**79.83%** of baseline, **20.17% less**)
    - **FPS:** `20.825 → 26.133` (**125.49%** of baseline, **25.49% faster**)
    - **User CPU:** `77.57 → 60.97s` (**78.60%** of baseline, **21.40% less**, **`16.60s` saved**)

### Packaged `dist/` Refresh (`h_v3.4`, `LTO=ON, PGO=ON, SP=OFF, NATIVE=OFF, SKIP_INSTALL_RPATH=ON`, `10b P5 CRF 32/34/36` training)
- `dist/svt-av1-hybrid-static.tar.gz` (`30M`, `g82cb21a`) and `dist/svt-av1-hybrid-shared.tar.gz` (`3.7M`, `g82cb21a`, `288` `.gcda`).
- `verify_dist.sh --pre`: **5 passed, 0 failed** | `verify_dist.sh --post`: **9 passed, 0 failed** (zero `RPATH`/`RUNPATH`, `lib/` layout, `-lvulkan` in `SvtAv1Enc.pc` `Libs.private`, static link smoke test PASS).
- **Vs `OriginalBin/ffmpeg_builds` (`H_10s.y4m`, Preset 5, CRF 34, 15W, fan 3, 4 hybrid flags ON):**
  - **`dist/static` 8-bit (`1w 8r`):** wall `9.6400 → 7.9800s` (**82.78%**, **17.22% less**), fps `26.323 → 31.871` (**121.07%**, **21.07% faster**), user `61.56 → 49.94s` (**81.11%**, **18.89% less**, `11.62s` saved), SHA-256 PASS (`be178d39...`).
  - **`dist/static` 10-bit (`1w 8r`):** wall `12.3750 → 9.8850s` (**79.88%**, **20.12% less**), fps `20.466 → 25.708` (**125.62%**, **25.62% faster**), user `77.55 → 61.05s` (**78.72%**, **21.28% less**, `16.50s` saved), SHA-256 PASS (`fd47462b...`).
  - **`dist/shared` 10-bit (`1w 4r`):** wall `12.3900 → 9.8800s` (**79.74%**, **20.26% less**), fps `20.482 → 25.698` (**125.46%**, **25.46% faster**), user `77.93 → 61.24s` (**78.59%**, **21.41% less**, `16.69s` saved), SHA-256 PASS (`fd47462b...`).

### Isolated PGO Gain (`h_v3.4` `HybridBin` `PGO=OFF` vs `dist/static`, `dist/shared` `PGO=ON`, 4 hybrid flags ON on both, `-b /dev/null`)

| Bit Depth | Runs | `HybridBin` (`PGO=OFF`) | `dist/` (`PGO=ON`) | Gain (`dist/` vs `HybridBin`) | Wins (W / U) |
| :--- | :---: | :---: | :---: | :--- | :---: |
| **`dist/static` 8-bit** | `1w 8r` | `7.840s` / `32.347` / `49.87s` | `7.595s` / `33.454` / `48.30s` | Wall **3.12% less**, FPS **3.42% faster**, User **3.13% less** | `6/8` / `8/8` |
| **`dist/static` 10-bit** | `1w 8r` | `9.750s` / `25.988` / `61.06s` | `9.435s` / `26.866` / `59.31s` | Wall **3.23% less**, FPS **3.38% faster**, User **2.87% less** | `8/8` / `8/8` |
| **`dist/shared` 10-bit** | `1w 4r` | `9.755s` / `25.983` / `61.20s` | `9.485s` / `26.724` / `59.48s` | Wall **2.77% less**, FPS **2.85% faster**, User **2.81% less** | `3/4` / `4/4` |

### Direct Same-Session `1w 8r` Progression (`v3.2 → v3.3 → v3.4`, 4 hybrid flags ON on both, `-b /dev/null`)
- **`v3.2 → v3.3` `HybridBin`:** 8b user **99.66%** (`7/8`); 10b wall **98.07%** / fps **101.88%** / user **98.53%** (`7/8`, `8/8`).
- **`v3.2 → v3.3` `dist/static`:** 8b user **99.80%** (`5/8`); 10b wall **97.68%** / fps **102.43%** / user **98.27%** (`7/8`, `8/8`).
- **`v3.3 → v3.4` `HybridBin`:** 8b user **100.29%** (`1/8`); 10b wall **99.38%** / fps **100.75%** / user **99.25%** (`7/8`, `8/8`).
- **`v3.3 → v3.4` `dist/static`:** 8b user **100.22%** (`3/8`); 10b wall **99.32%** / fps **100.73%** / user **99.21%** (`5/8`, `8/8`).
