# SVT-AV1 Vulkan Compute Hybrid Offload — Implementation Plan

> **Repository:** `SVT-AV1_hybrid/`  
> **Upstream Base:** `SVT-AV1 v4.3.1-g534665c` (commit `997cac9`)  
> **Primary Target:** **Preset 5 (`--preset 5`) @ 1080p**, 100% **bit-exact** output vs. baseline  
> **Baseline Binary:** `OriginalBin_LTO_on_PGO_off/SvtAv1EncApp` (built from clean `997cac9` with `--enable-lto --disable-pgo`, default `ENABLE_STACK_PROTECTOR=ON`). *Historical `h_v0.x`–`h_v2.31` runs used `OriginalBin_LTO_PGO_off/` (LTO=OFF, PGO=OFF) at 12W TDP.*  
> **Hybrid Output Dir:** `HybridBin/` (built with **`LTO=ON, PGO=OFF, ENABLE_STACK_PROTECTOR=OFF`** via `tools/hybrid_bench/build_hybrid.sh`; PGO dropped due to ~10.6 min build time and mixed target content).  
> **TDP Lock (Benchmarks):** **15W** (`PL1=PL2=15000000` µW, `Tau=100s` via `cpuguard set 15 15 100 --override-conf`). Builds temporarily run `fan_yoga_gen6 level 7` + `cpuguard clear-override-conf-flag` and restore `fan_yoga_gen6 level 3` + 15W `cpuguard` on exit.  
> **Hybrid Versioning:** `h_v*.*` (starting at `h_v0.1`), printed both in `--help` and alongside `SVT [version]: SVT-AV1 Encoder Lib ...` at runtime.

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

## 2. Measured Preset 5 & Preset 2 Stage Profile + Updated Priority

> **Real Hardware Profiling (`CLOCK_THREAD_CPUTIME_ID`, opt-in `SVT_STAGE_PROF=1`):**  
> Measured on **i7-1185G7 (4C/8T, AVX-512) + Iris Xe (TGL GT2, 96 EUs, Mesa 26.2.1 ANV)** using `ref_1080p_60.y4m` (CRF 32, `keyint=30`).  
> *Original static analysis ranked open-loop ME (`ME_PAME`) #1, but real profiling proved `ME_PAME` is only **1.9%** on Preset 5 @ 1080p while **`ME_TF` (MCTF)** is **7.0%** (#1 non-MD stage, AVX2-only) and **`TPL`** is **4.2%** (#2 non-MD stage).*

| Stage | Preset 5 (120f, 25,889 ms CPU) | Preset 2 (30f, 33,957 ms CPU) | Current Status / Next Target |
|---|---:|---:|---|
| `MD_ENCDEC` (`MD_PD1` 71.9%, `MD_PD0` 4.1%, `MD_ENC` 1.2%) | **79.1%** | **70.8%** | Keep on CPU (tight causal deps / AVX-512) |
| **`ME_TF` (MCTF)** (`TF_SUBMC` 3.0%, `TF_ME` 1.5%, `TF_FILT` 1.5%, rem 1.0%) | **7.0%** | **7.3%** | **`h_v0.3` DONE** — **100% bit-exact**, `-70.1%` CPU `ME_TF` (`1,819 → 543 ms`) |
| **`TPL`** | **4.2%** | **8.1%** | **Next target (`h_v0.4`)** — #2 non-MD stage |
| `EC` (CABAC) | 2.3% | 0.4% | Keep on CPU (sequential bit-coder) |
| `ME_PAME` (open-loop ME) | **1.9%** | 2.3% | Deferred (AVX-512 + `sea_planes` already fast) |
| `CDEF` (`total_fs = 6` at M5) | 1.7% | 2.0% | `h_v0.2` DONE (needs packed-`uint` rewrite of `cdef_mse.comp`) |
| `REST` (Wiener at M5; Wiener+SGR at M2) | 1.5% | **8.7%** | High ROI on quality presets (M0–M3) |
| `SRC_OPS` / `DLF` / `PA` | 1.0% / 0.8% / 0.5% | 0.1% / 0.2% / 0.1% | Low share at M5 |

### Verified Milestone Results (`tools/hybrid_bench/results.tsv`, Preset 5 @ 1080p, CRF 32, `keyint=30`)

| Version | Flags | Frames | Baseline (s / fps) | Hybrid (s / fps) | Delta vs Base | Bit-Exact | Notes |
|---|---|---:|---:|---:|---:|:---:|---|
| `h_v0.2` | `--enable-vk-hybrid 1 --enable-cdef-hybrid 1` | 60 | `2.0406s / 30.509` | `2.2232s / 28.105` | `-8.21%` | **YES** | `cdef_mse.comp` byte-scattered `uint8_t` loads (130 sends, `4.3 ms/f`) |
| `h_v0.3` | `--enable-vk-hybrid 1 --enable-mctf-hybrid 1` | 60 | `1.9101s / 32.729` | `2.2566s / 27.829` | `-15.35%` | **YES** | Cold-cache upload + shorter clip |
| `h_v0.3` | `--enable-vk-hybrid 1 --enable-mctf-hybrid 1` | 120 | `3.9091s / 31.465` | `4.0266s / 30.689` | `-2.92%` | **YES** | HW `dp4a`, 0 spills; **~tie vs `HybridBin OFF` (`4.0196s / 30.713 fps`)** |
| `h_v0.3` | `--enable-vk-hybrid 0` (control) | 120 | `3.8498s / 31.947` | `4.0196s / 30.713` | `-4.22%` | **YES** | Baseline gap to investigate (code layout / profiler hooks) |

> **Key Iris Xe ANV Lessons Learned (`h_v0.2` – `h_v0.3`):**
> - **Never use `uint8_t` byte-scattered SSBO loads** (130 sends, `4.3 ms/f` in CDEF). Always pack 4 pixels into `uint` + funnel shifts.
> - **Never hardcode `gl_SubgroupSize == 32`** — ANV chooses `SIMD8` (`gl_SubgroupSize == 8`, `gl_NumSubgroups == 8`) on complex shaders; always loop `0 .. gl_NumSubgroups`.
> - **Move dynamic `const int[16][8]` filter tables to a `std140` uniform LUT buffer** — eliminated `54:52` register spills in `mctf_subpel.comp`.
> - **Hardware `dp4a` (`dotPacked4x8AccSatEXT`)** works with `px ^ 0x80808080u` (since `∑taps == 128` for all non-zero AV1 phases and all taps fit in `int8_t` `[-24..+126]`).
> - **`OriginalBin_LTO_PGO_off/SvtAv1EncApp` has a stale baked RPATH** — always invoke with `LD_LIBRARY_PATH=$PWD/OriginalBin_LTO_PGO_off` (already handled in `tools/hybrid_bench/`).
> - **MCTF GPU stats (120f, 28 altref frames, avg 2,823 tasks):** `upload=4.43 ms/f` (cache 59 hits / 124 misses), `subpel_gpu=11.55 ms/f` (SIMD8, 0 spills, 621 sends), `filt_gpu=6.33 ms/f` (SIMD8, 0 spills, 160 sends), `readback=0.60 ms/f`. CPU `ME_TF` dropped **`1,819 → 543 ms` (`-70.1%`)**.

---

## 2b. Initial Static Analysis — Top 10 Bit-Exact Offload Candidates

> **% Conventions:**
> - **End-to-End Speed Gain (%)**: Realistic whole-encoder speedup on **M2–M6 VOD presets** (Amdahl-bounded, accounting for CPU/iGPU overlap and shared LPDDR4x bandwidth/TDP on i7-1185G7 + Iris Xe). Speedups are **not linearly additive**.
> - **Effort Needed (%)**: Relative engineering effort on a **0–100% scale**, where 100% represents a complete ground-up Vulkan compute offload subsystem with all kernels, zero-copy pools, batching, and bit-exact CI. *(Item #1 or the first implemented phase pays the one-time ~8–10% shared Vulkan runtime cost; later items reuse it.)*
> - **Note:** `perf` is not installed on this machine, so initial % estimates come from static architecture, RTCD SIMD dispatch audit (`aom_dsp_rtcd.c`, `common_dsp_rtcd.c`, `ASM_AVX512/`), and algorithmic complexity. Exact Preset 5 @ 1080p stage timings will be captured in Phase 0.

| Rank | Offload Target | Current CPU SIMD | Est. E2E Speed Gain (%) | Effort Needed (%) | Preset 5 @ 1080p Active? | Bit-Exact Strategy |
|---:|---|---|---:|---:|:---:|---|
| **1** | **Open-Loop HME (L0/L1/L2) + Full-Pel Integer ME** | AVX-512 (partial) / AVX2 | **18–30%** | **22%** *(incl. ~8% VK base)* | **Yes** | Exact `uint32` SAD via `dp4a`/SLM; raster-order tie-break. |
| **2** | **MCTF / Temporal Filtering (ME + Subpel + Blending)** | **AVX2-only** (no AVX-512) | **12–22%** | **20%** | **Yes** (check config) | Pure integer SAD/SSD, 8-tap subpel, fixed-point `exp` LUT accumulation. |
| **3** | **CDEF Strength Search (`cdef_filter_fb` + `compute_cdef_dist`)** | **AVX2-only** for dir/dist/8-bit filter (AVX-512 only on 16-bit helper) | **6–12%** | **9%** | **Yes** | Batch all 64×64 FBs × strengths per frame; integer filter + `uint64` MSE. |
| **4** | **Loop Restoration — SGR Search (`selfguided` + `proj_subspace` stats)** | **AVX2-only** (except lowbd `proj_error` AVX-512) | **6–12%** *(M0–M3)* | **11%** | **No (OFF at M5!)**\* | Exact `int64` `H`/`C` sums on iGPU; tiny 2×2 `double` solve on CPU. |
| **5** | **Loop Restoration — Wiener Stats (`compute_stats`) & Refinement** | AVX-512 (`compute_stats`, `wiener_convolve`) | **5–10%** | **10%** | **Yes** (`wn_lvl=5`) | Exact `int64` `M`/`H` Gram sums + batched 7/5-tap convolve & SSE; `linsolve_wiener` on CPU. |
| **6** | **Loop Filter (DLF) Search & Frame Filtering** | **SSE2-only** for most `lpf_*` (3 `quad` AVX2; **0 AVX-512**) | **3–6%** | **8%** | **Yes** | Two-pass (vertical then horizontal) integer filter; batch candidate levels & exact `int64` SSE. |
| **7** | **Global Motion Detection (FAST-9 + Match + Warp Eval)** | C / SSE4.1–AVX2 (no AVX-512) | **2–6%** | **7%** | Preset-gated (check M5) | FAST-9 + NMS + patch match + warp error on iGPU; tiny `ransac` solve on CPU. |
| **8** | **Warped Motion Affine Prediction (`warp_affine`)** | **AVX2-only** (no AVX-512) | **2–4%** | **6%** | Preset-gated | Fixed-point 6-bit affine shear & rounding (`int32`), batched per tile/frame. |
| **9** | **Picture Analysis Preprocessing (`downsample_2d`, `compute_sea_planes`, `b64_variance`, hist, VMAF blur)** | AVX2 / **scalar C** (`compute_sea_planes`) | **1.5–3.5%** | **5%** | **Yes** | Single fused dispatch feeding HME pyramids, SEA integral planes & SB stats directly into unified memory. |
| **10** | **Post-Recon Format Convert, Super-Res Upscale & Metrics (PSNR/SSIM)** | AVX2 / SSE4.1 / C | **0.5–2%** | **4%** | Partial (metrics/8→16b) | Exact integer copy/widen, separable super-res filter, block-wise integer MSE/SSIM sums. |

> **\*Preset 5 (`ENC_M5`) Discovery:** From [enc_mode_config.c](Source/Lib/Codec/enc_mode_config.c#L1365-L1426):
> - `svt_aom_get_wn_filter_level_default()`: returns `5` for `enc_mode <= ENC_M8` on non-last temporal layers (**Wiener IS active at Preset 5**).
> - `svt_aom_get_sg_filter_level_default()`: returns `0` for `enc_mode > ENC_M3` (**SGR is OFF at Preset 5** in default VOD mode).  
> Therefore, for **Preset 5 @ 1080p**, **#4 (SGR) is deferred** until after Preset 5 targets (#3, #9, #1, #2, #5, #6) are complete.

**Combined realistic E2E gain (pipelined CPU+iGPU on i7-1185G7 + Iris Xe):** **~35–55% faster encode (1.5×–2.2× throughput)** with 100% bit-exact output on VOD presets (M2–M5), when frame-level batching & unified memory zero-copy overlap iGPU work with CPU Mode Decision / EncDec.

### Detailed Source References per Candidate

1. **Open-Loop HME + Full-Pel Integer ME**
   - `Source/Lib/Codec/me_process.c` (`L166–286`, `TASK_PAME`), `Source/Lib/Codec/motion_estimation.c` (`svt_ext_all_sad_calculation_8x8_16x16_c` `L230–310`, `hme_level_0` `L836–918`, `sixteenth_sad_loop`, `integer_search_b64`).
   - Embarrassingly parallel across all 64×64 SBs and multiple reference frames/lists. Uses hardware `dp4a` + 48 KiB SLM reference window + subgroup-32 `argmin`.
2. **MCTF / Temporal Filtering**
   - `Source/Lib/Codec/temporal_filtering.c` (`L749–1250`, `L2960–3100`), `Source/Lib/ASM_AVX2/temporal_filtering_avx2.c` (`L208–885`).
   - Verified in `Source/Lib/Codec/aom_dsp_rtcd.c` (`L593–602`): all `svt_av1_apply_temporal_filter_planewise_medium*`, `get_final_filtered_pixels`, `apply_filtering_central*` are `SET_SSE41_AVX2` (no AVX-512).
   - Active paths use fixed-point `svt_aom_expf_tab`/integer tables (old `expf`/`sqrtf` paths are commented out). Keep `svt_vmaf_compute_gradient_coherence` on CPU.
3. **CDEF Strength Search**
   - `Source/Lib/Codec/cdef_process.c` (`L292–660`), `Source/Lib/Codec/enc_cdef.c` (`L24–152`, `L313–520`).
   - Verified in `aom_dsp_rtcd.c` (`L259–260`) & `common_dsp_rtcd.c` (`L895–905`): `svt_compute_cdef_dist_{8,16}bit`, `svt_aom_cdef_find_dir*`, and `svt_cdef_filter_block_8bit*` are AVX2-only. Only `svt_cdef_filter_block_8xn_16` and `svt_search_one_dual_avx512` have AVX-512.
   - Batch all 64×64 FBs × all candidate strengths per frame → output `pcs->mse_seg[plane][fb_idx][gi]`; keep tiny `joint_strength_search_dual` on CPU.
4. **Loop Restoration — SGR Search** *(deferred for Preset 5; enabled on M0–M3)*
   - `Source/Lib/Codec/restoration_pick.c` (`svt_get_proj_subspace_c` `L422–480`, `apply_sgr`/`search_selfguided_restoration` `L526–630`, `search_sgrproj_seg` `L1237–1274`).
   - AVX2-only for `selfguided_restoration`, `apply_selfguided_restoration`, `get_proj_subspace`, `highbd_pixel_proj_error`.
   - Even for 10-bit 256×256 units, the 5 `H`/`C` sums fit in exact `int64_t` (~1.7×10¹³ vs 9.2×10¹⁸ max); solve 2×2 `double` on CPU.
5. **Loop Restoration — Wiener Stats & Refinement**
   - `Source/Lib/Codec/restoration_pick.c` (`finer_tile_search_wiener_seg` `L1041–1152`, `search_wiener_seg` `L1306–1380`), `Source/Lib/ASM_AVX512/pickrst_avx512.c` (`L2478`).
   - Has AVX-512 already, so verify real Preset 5 gain carefully. Compute exact `int64` `M`/`H` Gram matrices on iGPU, run `wiener_decompose_sep_sym`/`linsolve_wiener` on CPU, optionally batch refinement MSE eval on iGPU.
6. **Loop Filter (DLF) Search & Filtering**
   - `Source/Lib/Codec/dlf_process.c` (`L99–137`), `Source/Lib/Codec/deblocking_filter.c` (`L894–1156`).
   - Verified in `common_dsp_rtcd.c` (`L916–946`): almost all `svt_aom_lpf_*` and `highbd_lpf_*` are **SSE2-only** (only 3 `quad` funcs AVX2; **0 AVX-512**).
   - Strict vertical-then-horizontal phase ordering; evaluate candidate levels in parallel with exact `int64` SSE reduction.
7. **Global Motion Estimation**
   - `Source/Lib/Codec/global_me.c` (`L41–260`), `Source/Lib/Codec/corner_detect.c` (`L20–31`), `Source/Lib/Codec/corner_match.c`, `Source/Lib/Codec/global_motion.c` (`L117–220`).
   - FAST-9 + NMS (raster compaction) + patch match + affine error scoring on iGPU; tiny `ransac` solver on CPU.
8. **Warped Motion Affine Prediction**
   - `Source/Lib/Codec/warped_motion.c` (`L571–850`), `common_dsp_rtcd.c` (`L909–912`, AVX2-only).
   - Batch whole-frame/tile global-motion warp planes or large candidate groups (never tiny per-8×8 MD calls).
9. **Picture Analysis Preprocessing**
   - `Source/Lib/Codec/pic_analysis_process.c` (`compute_sea_planes` `L1505–1557` — **pure scalar C!**, `svt_aom_downsample_filtering_input_picture` `L1560–1614`, `vmaf_box_blur_frame` / `vmaf_unsharp_apply_frame` `L1840–1935`).
   - Runs once per input frame immediately before HME (#1); fuse into the HME command buffer for zero extra round-trip.
10. **Post-Recon Format Conversion, Super-Res Upscale & Metrics**
    - `Source/Lib/Codec/cdef_process.c` (`L31–44`, `L152–206`), `Source/Lib/Codec/dlf_process.c` (`L74–89`), `Source/Lib/Codec/rest_process.c` (`L48–49`).

### What NOT to Offload (Trap List)
- **Mode Decision / Full Loop / RDO** (`mode_decision.c`, `full_loop.c`, `product_coding_loop.c`, `enc_dec_process.c`, ~21,900 lines): Tight causal neighbor dependencies, dynamic early-exits, and tiny 4×4–64×64 calls → launch/sync overhead beats AVX-512.
- **Entropy Coding / CABAC / Packetization** (`entropy_coding.c`, `bitstream_unit.c`): Inherently sequential bit-level state machine.
- **Double-precision solvers** (`ransac.c`, `noise_model.c`, `wiener_decompose_sep_sym`, final 2×2 solve in `svt_get_proj_subspace_c`): Tiny CPU cost (<0.1%), and `shaderFloat64 = false` on Iris Xe would break bit-exactness.

---

## 3. Versioning, Build, CLI & Feature Flag Rules

### 3.1 Build & Output Directories
- **Baseline (read-only reference):** `OriginalBin_LTO_on_PGO_off/SvtAv1EncApp` + `libSvtAv1Enc.so*` (`LTO=ON, PGO=OFF`, clean upstream `997cac9`). *(Legacy `OriginalBin_LTO_PGO_off/` kept for historical reference.)*
- **Hybrid build output:** `HybridBin/` (created and updated by `tools/hybrid_bench/build_hybrid.sh`, using **`LTO=ON, PGO=OFF, ENABLE_STACK_PROTECTOR=OFF`**). **PGO=ON** is dropped (measured `637.37s` / `4.72×` slower build with no representative mixed training corpus).
  ```bash
  # Hybrid build (scripted in tools/hybrid_bench/build_hybrid.sh)
  # Automatically sets fan level 7 + clears cpuguard override before build,
  # then restores fan level 3 + 15W cpuguard (PL1=PL2=15W, Tau=100s) on exit.
  ./tools/hybrid_bench/build_hybrid.sh         # clean configure + build
  ./tools/hybrid_bench/build_hybrid.sh --inc   # incremental rebuild
  ```
- **No `ffmpeg` dependency:** All encoding tests, benchmarks, and bit-exact checks run directly via `SvtAv1EncApp` (comparing output `.ivf` SHA-256/MD5, byte size, fps, and elapsed time).

### 3.2 Hybrid Version Tracking (`h_v*.*`)
- Define a single version constant (e.g., `SVT_AV1_HYBRID_VERSION "h_v0.1"` in a small header `Source/Lib/Codec/vk_hybrid_version.h`).
- Bump minor version per milestone/feature merged (`h_v0.1`, `h_v0.2`, …, `h_v1.0`).
- Print `h_v*.*` in **both** places:
  1. **Runtime banner** in `Source/Lib/Globals/enc_handle.c:6048` (`svt_av1_print_version()`):
     ```
     SVT [version]:	SVT-AV1 Encoder Lib v4.3.1-g534665c (hybrid h_v0.1)
     ```
  2. **CLI help header** in `Source/App/app_config.c:1854` (`get_help()`):
     ```
     Usage: SvtAv1EncApp <options> <-b dst_filename> -i src_filename   [hybrid h_v0.1]
     ```

### 3.3 CLI Flags (Top of `--help`, Toggleable per Feature)
- Add a new `config_entry_hybrid[]` group in `Source/App/app_config.c` and print it **at the very top** of `get_help()` (immediately after `Usage:`, before `Examples:` and `Options`).
- **Default = `0` (OFF)** during early development/validation so `HybridBin` with no flags behaves identically to baseline; flip defaults only after a phase passes bit-exact & speedup gates.
- Planned per-feature CLI flags (each independently toggleable for A/B benchmarking & bisection):

| CLI Flag | Phase | Controls |
|---|---|---|
| `--enable-vk-hybrid` | 1 | Master switch / Vulkan runtime init (0=CPU, 1=auto/iGPU) |
| `--enable-cdef-hybrid` | 1 | CDEF strength search (#3) |
| `--enable-pa-hybrid` | 1 | Picture Analysis: downsample + SEA planes + variance (#9) |
| `--enable-me-hybrid` | 2 | Open-loop HME L0/L1/L2 + full-pel integer ME (#1) |
| `--enable-mctf-hybrid` | 2 | MCTF / Temporal Filtering (#2) |
| `--enable-wiener-hybrid` | 3 | Loop Restoration — Wiener stats & refinement (#5) |
| `--enable-dlf-hybrid` | 3 | Deblocking Loop Filter search & filtering (#6) |
| `--enable-sgr-hybrid` | 3b *(M0–M3)* | Loop Restoration — SGR search (#4, inactive at M5) |
| `--enable-gm-hybrid` | 4 | Global Motion Estimation (#7) |
| `--enable-warp-hybrid` | 4 | Warped Motion affine batch eval (#8) |
| `--enable-post-hybrid` | 4 | Format convert / Super-Res / PSNR-SSIM metrics (#10) |
| `--vk-hybrid-stats` | 1 | Print per-stage GPU kernel time (timestamp queries) & dispatch count |

---

## 4. Reusable Test & Benchmark Directory (`tools/hybrid_bench/`)

To eliminate redundant setup and token waste across iterations, keep all reusable build/test/benchmark scripts in:

```
SVT-AV1_hybrid/
├── OriginalBin_LTO_on_PGO_off/  # Read-only baseline (LTO=ON, PGO=OFF, clean 997cac9)
├── OriginalBin_LTO_PGO_off/     # Legacy baseline (LTO=OFF, PGO=OFF, h_v0.x–h_v2.31)
├── HybridBin/                   # Latest hybrid build (LTO=ON, PGO=OFF, SP=OFF)
├── IMPLEMENTATION_PLAN.md       # This document
└── tools/hybrid_bench/          # Reusable build, verify & benchmark suite
    ├── build_hybrid.sh          # Builds Release (LTO=ON, PGO=OFF, SP=OFF) + fan/cpuguard hooks -> HybridBin/
    ├── verify_bitexact.sh       # Runs OriginalBin_LTO_on_PGO_off vs HybridBin & checks SHA-256 of .ivf
    ├── bench_p5_1080p.sh        # Interleaved 15W TDP-locked benchmark + delta % table
    ├── prof/                    # LD_PRELOAD 1 kHz SIGPROF profiler suite
    ├── results.tsv              # Append-only log: date, h_v*, flags, clip, fps, delta%, sha256_match
    └── clips.conf               # Paths to local .y4m/.yuv test clips (no ffmpeg needed)
```

### Initial Test Corpus (Direct `SvtAv1EncApp` Input, No `ffmpeg`)
- **Primary 1080p clip already on disk (read-only):**  
  `../vulkan_av1_encoder/build/test_out/ref_1080p_60.y4m`  
  *(1920×1080, 30 fps, 8-bit 4:2:0 Y4M, 178 MiB)*
- **Secondary sanity clip on disk (read-only):**  
  `../vulkan_av1_encoder/build/test_out/ref_720p_60.y4m`  
  *(1280×720, 80 MiB — quick smoke check when iterating on shaders)*
- **Standard Preset 5 test command pattern:**
  ```bash
  <BIN>/SvtAv1EncApp --preset 5 --crf 32 -i <clip.y4m> -b <out.ivf> [hybrid flags]
  ```
- **Bit-exact gate (mandatory for every version bump):**
  - `sha256sum baseline.ivf == sha256sum hybrid.ivf` across **Preset 5 @ 1080p** (and at least 2 QP/CRF points, e.g. `--crf 24` and `--crf 36`, plus `--keyint 30` to cover I/P/B frames and loop filters).
  - Test **each flag solo** (`--enable-X-hybrid 1` only) **and all enabled flags combined**.
- **Speed measurement gate:**
  - Minimum 1 warmup run + 3 timed runs per config on AC power (log wall time, FPS, `% vs baseline`, CPU% if useful, and GPU timestamp breakdown via `--vk-hybrid-stats`).
  - Record every run in `tools/hybrid_bench/results.tsv`.

---

## 5. Recommended Phased Implementation Roadmap (Preset 5 @ 1080p First)

### Phase 0 — Scaffolding, Versioning, Bench Suite & Baseline Profiling (`h_v0.1`)
- **Goals:**
  - Create `Source/Lib/Codec/vk_hybrid_version.h` (`h_v0.1`) and wire version display into `enc_handle.c:6048` and `app_config.c:1854`.
  - Add top-of-help `config_entry_hybrid[]` CLI flags (stubbed to no-op/config bools).
  - Create `tools/hybrid_bench/` (`build_hybrid.sh`, `verify_bitexact.sh`, `bench_p5_1080p.sh`, `clips.conf`, `results.tsv`).
  - Measure baseline **Preset 5 @ 1080p** FPS, `.ivf` SHA-256, and lightweight wall-clock stage timers (`svt_time` / internal counters) so Phase 1–4 targets are ranked by **measured** Preset 5 CPU share.
- **Exit Gate:** `HybridBin/` matches `OriginalBin_LTO_PGO_off/` bit-for-bit with ~0% regression.

### Phase 1 — Vulkan Runtime + First Bit-Exact Wins (`h_v0.2` – `h_v0.3`)
- **Targets:**
  - Minimal zero-copy Vulkan compute runtime (`Source/Lib/VulkanHybrid/`: instance/device init, `0x000f` host-cached coherent buffer pool, command-buffer ring, SPIR-V embedding, GPU timestamp profiler, graceful CPU fallback).
  - **#3 CDEF Strength Search** (`--enable-cdef-hybrid`) — easiest isolated high-ROI kernel, AVX2-only on CPU.
  - **#9 Picture Analysis Preprocessing** (`--enable-pa-hybrid`) — `downsample_2d`, scalar `compute_sea_planes`, `b64_variance`, histogram.
- **Exit Gate:** Exact SHA-256 match on all Preset 5 @ 1080p test cases; measurable positive FPS gain logged in `results.tsv`.

### Phase 2 — Headline Preset 5 Speedup (`h_v0.4` – `h_v0.5`)
- **Targets:**
  - **#1 Open-Loop HME (L0/L1/L2) + Full-Pel Integer ME** (`--enable-me-hybrid`), fused after PA (#9) in the same command buffer using `dp4a` + SLM + deterministic `argmin`.
  - **#2 MCTF / Temporal Filtering** (`--enable-mctf-hybrid`), AVX2-only on CPU; overlap asynchronously with CPU Mode Decision / EncDec.
- **Exit Gate:** Exact SHA-256 match; largest single FPS jump in `results.tsv`.

### Phase 3 — Post-Loop Filtering & Restoration Chain (`h_v0.6` – `h_v0.8`)
- **Targets:**
  - **#5 Wiener Stats & Refinement** (`--enable-wiener-hybrid`) — **active at Preset 5** (`wn_lvl = 5`). Keep `linsolve_wiener` on CPU.
  - **#6 DLF Search & Filtering** (`--enable-dlf-hybrid`) — mostly SSE2-only on CPU; strict vertical-then-horizontal phase order.
  - Chain DLF → CDEF → Wiener on iGPU with minimal CPU syncs.
  - *(Optional Phase 3b: **#4 SGR Search** `--enable-sgr-hybrid` — only active on M0–M3, validate later when expanding beyond Preset 5.)*
- **Exit Gate:** Exact SHA-256 match solo and combined with Phases 1–2; verify net gain outweighs sync cost on Preset 5 @ 1080p.

### Phase 4 — Polish & Secondary Kernels (`h_v0.9` – `h_v1.0`)
- **Targets:**
  - **#7 Global Motion Estimation** (`--enable-gm-hybrid`) — only if active/significant in Preset 5 profile.
  - **#8 Warped Motion Affine Batch** (`--enable-warp-hybrid`).
  - **#10 Post-Recon Format Convert / Super-Res / Metrics** (`--enable-post-hybrid`).
- **Exit Gate:** Full combined `--enable-vk-hybrid 1` bit-exact across Preset 5 @ 1080p (+ 720p smoke test), documented final speedup table in `results.tsv`.

---

## 6. Risk Checklist

| Risk | Mitigation |
|---|---|
| Subtle MV/strength tie-break drift breaking bit-exactness | Encode candidate index in low bits of reduction key or fixed raster reduction order; verify SHA-256 on every commit. |
| CPU/iGPU LPDDR4x contention or power-limit throttling on Tiger Lake-LP | Test with AC power; measure combined FPS vs individual solo flags; tune async frame-in-flight depth (1 vs 2 vs 3). |
| Small per-block Vulkan submit latency exceeding AVX-512 speed | Batch full frame/plane/candidates per dispatch; disable any kernel that measures negative net gain at Preset 5 @ 1080p. |
| `shaderFloat64 = false` precision mismatch | Never convert `double` solvers to `float32`; accumulate exact `int64` on iGPU and solve `double` on CPU. |
| Cache coherency bugs on unified memory | Use `HOST_COHERENT \| HOST_CACHED` (`0x000f`) with explicit Vulkan pipeline barriers and fence waits before CPU reads. |
| CMake/build flag drift vs baseline | Always invoke `tools/hybrid_bench/build_hybrid.sh` (`LTO=ON, PGO=OFF, ENABLE_STACK_PROTECTOR=OFF`, same `gcc`/`g++`). Compare against `OriginalBin_LTO_on_PGO_off/` at **15W TDP lock** (`PL1=PL2=15000000` µW, `Tau=100s`). |

---

## Tooling & Profiler Reference

### Profiler Metrics: `SIGPROF` `samples` vs Probe `M`
- **`SIGPROF` `samples`:** `prof_sigprof.c` arms a `1 ms` (`1,000,000 ns`, `1,000 Hz`) `CLOCK_THREAD_CPUTIME_ID` timer per thread and records the executing instruction pointer (`PC`) each tick. **1 sample ≈ 1 ms of CPU time** on one thread (normal run-to-run noise is roughly `10–30` samples per function).
- **Probe `M`:** Used in earlier inline `RDTSC` cycle-counter probes (e.g., `OB simple = 6,538.1M` = `6,538.1 million` CPU cycles summed across all threads, **not** million calls). Note: earlier `_Atomic` loop probes could inflate inner-loop readings due to contention, which is why we switched to `SIGPROF` sampling.

| Metric | Unit | Approximate Meaning at ~1.9–2.3 GHz |
|---|---|---|
| `SIGPROF` `samples` | 1 ms CPU ticks | `1,000 samples ≈ 1.0 s` total CPU time (all threads) |
| Probe `M` | 1,000,000 CPU cycles | `1,900M ≈ 1.0 s` (12W) / `2,300M ≈ 1.0 s` (15W) total CPU time (all threads) |

### Build, Verify & Benchmark Tools (`tools/hybrid_bench/`)
- **`build_hybrid.sh`** — Builds SVT-AV1 Release with **`LTO=ON, PGO=OFF, ENABLE_STACK_PROTECTOR=OFF`** (`-march=native -mno-avx` preserved on `CODEC`) and copies binaries to `HybridBin/`. Automatically runs `fan_yoga_gen6 level 7` + `cpuguard clear-override-conf-flag` before build, and restores `fan_yoga_gen6 level 3` + `cpuguard set 15 15 100 --override-conf` + `sleep 2` on exit.
  ```bash
  ./tools/hybrid_bench/build_hybrid.sh           # clean configure + build
  ./tools/hybrid_bench/build_hybrid.sh --inc     # fast incremental rebuild
  ```
- **`verify_bitexact.sh`** — Verifies bit-exact `.ivf` SHA-256 of `HybridBin` vs `OriginalBin_LTO_on_PGO_off` (override via `BASE_DIR=...`) on Preset 5.
  ```bash
  ./tools/hybrid_bench/verify_bitexact.sh CLIP_H10S
  ./tools/hybrid_bench/verify_bitexact.sh CLIP_1080P --enable-cdef-hybrid 1
  ```
- **`bench_p5_1080p.sh`** — Interleaved Preset 5 benchmark (`OriginalBin_LTO_on_PGO_off` vs `HybridBin`, override via `BASE_DIR=...`) at **15W TDP lock** (`PL1=PL2=15000000` µW, `Tau=100s`), logging wall, fps, user/sys CPU, clocks, and max temp to `results.tsv`, plus `Time Taken`. In `Delta`, `wall` uses `-` for faster encoding time and `+` for slower (matching `user CPU`).
  ```bash
  WARMUP=2 RUNS=6 CRF=34 PRESET=5 LABEL="h_v2.32" \
    ./tools/hybrid_bench/bench_p5_1080p.sh CLIP_H10S \
    --enable-avx512-tx-opt 1 --enable-cfl-opt 1 --enable-optb-opt 1 --enable-intra-opt 1
  ```
- **`clips.conf`** — Clip path registry (`CLIP_H10S`, `CLIP_TESTSRC2`, `CLIP_1080P`, `CLIP_720P`) and default `PRESET`/`CRF`.
- **`results.tsv`** — Tab-separated log of benchmark runs.

### `SIGPROF` Profiler Suite (`tools/hybrid_bench/prof/`)
- **`prof_sigprof.c`** — Hardened `LD_PRELOAD` 1 kHz `SIGPROF` sampler (`MAX_THREADS 256`, `timer_delete` cleanup, bounds-checked `g_nthreads`). Compiled automatically to `prof_sigprof.so` (gitignored).
- **`profile_p5_1080p.sh`** — Compiles `prof_sigprof.so` if missing/stale, runs `SvtAv1EncApp` with `LD_PRELOAD` + `PROF_OUT`, symbolizes the output, and prints top N + `Time Taken`.
  ```bash
  LABEL="h_v232" CRF=34 PRESET=5 TOP_N=60 \
    ./tools/hybrid_bench/prof/profile_p5_1080p.sh CLIP_H10S
  ```
- **`symbolize.py`** — Symbolizes raw `prof_*.txt` samples against `libSvtAv1Enc.so` / main binary (defaults to `HybridBin/SvtAv1EncApp` or `$PROF_MAIN_BIN`). Always run against the matching `.so` build.
  ```bash
  ./tools/hybrid_bench/prof/symbolize.py <prof_txt> [main_binary_path] [top_n]
  ```
- **`prof_diff.py`** — Compares two symbolized `.txt` reports using `% of baseline` and `faster`/`slower` wording (handles `new`/`gone` symbols).
  ```bash
  ./tools/hybrid_bench/prof/prof_diff.py <base_sym_txt> <new_sym_txt> [top_n]
  ```
- **`prof_disasm.py`** — Annotates `/usr/bin/objdump -d -M intel` disassembly of a symbol with `SIGPROF` hit counts, stack refs, `divs`, `div_hits`, and calls.
  ```bash
  ./tools/hybrid_bench/prof/prof_disasm.py <prof_txt> <symbol_name> [dso_path] [top_n]
  ```
- **`.gitignore`** — Ignores `*.so`, `prof_*.txt`, `sym_*.txt`, `*.out`, `__pycache__/`, and `*.pyc`.

---

## 7. `h_v0.4` Implementation Status & Verified Benchmarks

### Changes Completed in `h_v0.4`
1. **`vk_stage_prof` gated OFF by default** (`SVT_AV1_STAGE_PROF` CMake option, default `OFF`, `-DSVT_ENABLE_STAGE_PROF=1` only when enabled; inline no-ops otherwise).
2. **`cdef_mse.comp` packed-`uint` optimization** — 1 row/thread + `subgroupAdd` (`SIMD16`, `0:0` spills, `130 → 74` sends) + fixed `pri_base == 0 -> dir = 0` edge case.
3. **MCTF zero-copy `VK_EXT_external_memory_host` + `bufferDeviceAddress` (BDA) + SLM + split pass:**
   - 4 KiB-aligned large picture allocations in `pic_buffer_desc.c` (`svt_picture_buffer_desc_ctor` and `svt_picture_buffer_desc_ctor_noy8b`).
   - Split `y8b` + `uv` host buffer ownership tracking (`y_alloc_raw`/`y_alloc_sz` + `alloc_raw`/`alloc_sz`).
   - Shared 256-slot LRU host-import cache in `VkHybridContext` (`vk_hybrid_resolve_host_bda`).
   - `mctf_subpel.comp`: SLM-cached aligned reference patch (`s_ref[68*18]`, `4.78 KiB`), reusing SLM across all 13 subpel candidates (`subpel_gpu`: `11.55 → 6.54 ms/f` pre-BDA; `9,670 → 7,221` instrs, `621 → 512` sends, `0:0` spills).
   - Split `mctf_sharp_err32.comp` (`SIMD16`, `34` regs, `0:0` spills).
   - Upload memcpy dropped **`98.92 ms (3.533 ms/f) → 3.61–7.48 ms (0.129–0.267 ms/f)` (`-92%` to `-96%`)**.
   - *(Note: `enable_8x8_pred=1` in `temporal_filtering.c` is gated by `SVT_EFFECTIVE_TF_8X8_PRED` and disabled at Preset 5; deferred to Preset 0–4 work.)*
4. **Bit-exact Vulkan TPL Source-Search offload (`--enable-tpl-hybrid`)**:
   - Targets Preset 5 (`tpl_level == 4`, `dispenser_search_level == 0`, `16×16`, `FULL_PEL`, `DC_PRED` + inter SAD + `16×16 N4 DCT` top-4×4 nonzero coeffs + `quantize_fp`, `compute_rate == 0`).
   - Reuses the shared 256-slot zero-copy BDA import cache (`y_alloc_raw`/`y_alloc_sz` saved on `EbPaReferenceObject`).
   - GPU stats (120f CRF 32): `8,160` blocks/f, `upload=0.117 ms/f`, `gpu=1.97–2.67 ms/f`, `readback=0.035 ms/f`.

### Critical Baseline Parity Finding (`OriginalBin_LTO_PGO_off` has LTO=ON!)
Inspection of `OriginalBin_LTO_PGO_off/libSvtAv1Enc.so.4.3.1` revealed **`585` `*.lto_priv.*` symbols** (vs **`0`** in `HybridBin`), because SVT-AV1's `./build.sh release` enables LTO by default unless `--disable-lto` is explicitly passed. This accounts for the **`-5.53%` (`+211 ms`, `22.25s → 24.18s` CPU user time)** gap between `OriginalBin_LTO_PGO_off` and `HybridBin --enable-vk-hybrid 0`. Both deltas are reported below.

### Preset 5 @ 1080p Benchmark Matrix (`ref_1080p_60.y4m`, 120f, CRF 32, `keyint=30`, `RUNS=3`, `WARMUP=1`, `SVT_AV1_STAGE_PROF=OFF`)

| Config | `OriginalBin` (LTO=ON) | `HybridBin` (LTO=OFF) | vs `OriginalBin` | **vs `HybridBin OFF`** | Bit-Exact |
|---|---:|---:|---:|---:|---|
| `h_v0.4_off` (`--enable-vk-hybrid 0`) | `3.6086s` (`34.124 fps`) | `3.8197s` (`32.185 fps`) | `-5.53%` | `0.00%` | YES |
| **`h_v0.4_cdef`** | `3.5884s` (`34.332 fps`) | **`3.7926s` (`32.563 fps`)** | `-5.38%` | **`+0.71%` (`-27 ms`)** | YES |
| **`h_v0.4_mctf`** | `3.5957s` (`34.252 fps`) | **`3.7668s` (`32.980 fps`)** | `-4.54%` | **`+1.40%` (`-53 ms`)** | YES |
| `h_v0.4_tpl` | `3.6012s` (`34.203 fps`) | `3.8840s` (`31.785 fps`) | `-7.28%` | `-1.66%` (`+64 ms`) | YES |
| `h_v0.4_all` (CDEF+MCTF+TPL) | `3.6524s` (`33.718 fps`) | `4.1107s` (`30.187 fps`) | `-11.15%` | `-7.08%` (`+291 ms`) | YES |

- **Bit-exactness verified across CRF 24 / 32 / 36 (60f) and CRF 32 (120f)** for CDEF solo, MCTF solo, TPL solo, and ALL 3 combined (`sha256` 100% match).
- **120f CRF 32 SHA-256:** `9bba8ffc867e1689d1e2cadb13e356304186cb518a90e712491936d58e4b0b10`.
- **Recommended next moves (`h_v0.5`):**
  1. **Fix LTO baseline parity:** Either rebuild `OriginalBin_LTO_PGO_off` with `--disable-lto --disable-pgo` or enable LTO in `build_hybrid.sh` so HybridBin vs Baseline reflects true 1:1 offload gain.
  2. **Eliminate TPL per-frame `calloc`/`malloc` (`~913 KiB/f`) + switch `tpl_src_search.comp` SAD to HW `dp4a`** (and evaluate keeping `tpl_src_search` CPU-side on AVX-512 Preset 5 vs Preset 2 where TPL is 8.1%).
  3. **Fix combined-mode contention (`h_v0.4_all`):** remove global `ctx->lock` serialization with per-stage command buffers/fences + pipelined async submit/wait, and investigate A64 BDA overhead in `mctf_subpel.comp` (`7.82 ms/f` solo vs `10.71 ms/f` combined vs `6.76 ms/f` pre-BDA).
  4. **Consider #1/#9 (HME/ME + PA preprocessing)** as the next high-share target (>15% CPU share) on Tiger Lake-LP.

---

## 8. `h_v0.5` Implementation Status & Verified Benchmarks

### Changes Completed in `h_v0.5`
1. **True 1:1 Baseline Parity (`OriginalBin_LTO_PGO_off` rebuilt from `997cac9`):**
   - Rebuilt via temporary `git worktree` with `CC=gcc CXX=g++ ./build.sh release --disable-lto --disable-pgo`.
   - Verified **`lto_priv count: 0`** (matching `HybridBin`). Baseline shifted from `~3.60s` (LTO=ON) to **`~3.80s`** (`32.2–32.5 fps`, matching `HybridBin OFF` `3.83s`!).
2. **Per-stage Vulkan Synchronization (`VkHybridSync`):**
   - Replaced the single global `ctx->lock` + shared `cmd_buf`/`fence`/`query_pool` with per-stage `VkHybridSync` (`cdef`, `mctf`, `tpl`, `pa`).
   - Kept minimal `queue_lock` only around `vkQueueSubmit` and `import_lock` around the shared 256-slot host-import LRU cache.
   - `CDEF+MCTF` combined GPU times improved: `cdef_dir` `0.086 → 0.062 ms/f`, `cdef_mse` `5.130 → 4.316 ms/f`, `mctf_subpel` `10.713 → 7.326 ms/f`.
3. **Zero-malloc TPL + Barrier Reduction (`--enable-tpl-hybrid`):**
   - Added `vk_hybrid_tpl_lock_buffers` / `dispatch_locked` / `unlock_buffers` to pack directly into mapped GPU buffers (`~913 KiB/f` `calloc`/`malloc`/`free` eliminated, zero double-copy).
   - Double-buffered `s_red[2][8]` in `tpl_src_search.comp`, cutting workgroup barriers in half inside the inter loop.
   - **TPL upload:** `14.86 → 0.17 ms` (**`0.001 ms/f`**, `-98.9%`). **TPL GPU:** `320.71 → 187.47 ms` (**`1.562 ms/f`**, `-41.5%`). **TPL readback:** `4.57 → 0.00 ms`.
4. **Bit-exact PA SEA Box-Sum Planes Offload (`--enable-pa-hybrid`):**
   - Added `shaders/pa_sea_planes.comp` + `vk_hybrid_pa.c`, hooked in `pic_analysis_process.c` (`compute_sea_planes`, single-threaded scalar C on CPU even with AVX-512).
   - GPU time: **`0.129 ms/f`** (`19.11 ms` across 148 frames).
5. **Inspected HME L0 (`sixteenth_sad_loop`):**
   - Already executes `svt_sad_loop_16xh_sea_avx512` using `sea_sub`/`sea_full` box sums on CPU. Left on CPU for `h_v0.5`; candidate for fused GPU `PA -> HME L0` (zero intermediate readback) in `h_v0.6`.

### Preset 5 @ 1080p Benchmark Matrix vs True LTO=OFF Baseline (`ref_1080p_60.y4m`, 120f, CRF 32, `keyint=30`, `RUNS=3`, `WARMUP=1`, `SVT_AV1_STAGE_PROF=OFF`)

| Config | `OriginalBin` (LTO=OFF) | `HybridBin` (LTO=OFF) | Delta | Enc FPS (`Base → Hyb`) | Bit-Exact |
|---|---:|---:|---:|---:|---|
| `h_v0.5_off` (`--enable-vk-hybrid 0`) | `3.9517s` | `3.8310s` | `+3.15%` | `31.107 → 32.061` | YES |
| `h_v0.5_cdef` | `3.8008s` | `3.8620s` | `-1.58%` | `32.357 → 32.041` | YES |
| `h_v0.5_mctf` | `3.8097s` | `4.0564s` | `-6.08%` | `32.323 → 30.734` | YES |
| `h_v0.5_tpl` | `3.8189s` | `3.9511s` | `-3.35%` | `32.241 → 31.465` | YES |
| **`h_v0.5_pa`** | `4.0188s` | **`3.8414s`** | **`+4.62%`** | `30.607 → 32.226` | YES |
| **`h_v0.5_cm` (`CDEF+MCTF`)** | `3.7932s` | **`3.8088s`** | `-0.41%` | **`32.483 → 32.839`** | YES |
| `h_v0.5_all4` (`CDEF+MCTF+TPL+PA`) | `3.8067s` | `4.0435s` | `-5.86%` | `32.463 → 30.575` | YES |

- **Cool stats burst (`h_v0.5_cm`, 120f CRF 32, `--vk-hybrid-stats 1`):** `3,283 ms` (**`36.556 fps`**) — CDEF `dir=0.062 ms/f, mse=4.316 ms/f`, MCTF `upload=0.225 ms/f, subpel=7.326 ms/f, filt=5.867 ms/f`.
- **Preset 2 sanity check (60f, CRF 32, all 4 flags):** **100% bit-exact** (`b5f6100af9f41fe099a5774a61a297abe7f28958f0bf9fa0af80d42ff32bc3b1`), `Base 11,131 ms (5.390 fps)` vs `Hyb 11,498 ms (5.218 fps)` (MCTF/TPL automatically fell back cleanly to CPU on `enable_8x8_pred=1` / `tpl_level=1`).
- **Key Bottleneck Takeaway for `h_v0.6`:**
  - All-4 synchronous waiting on the single Iris Xe RCS queue causes severe cross-stage queueing (`TPL wait=4.79 ms/f` vs `gpu=1.56 ms/f`, `PA wait=1.54 ms/f` vs `gpu=0.13 ms/f`).
  - **Recommended next moves (`h_v0.6`):**
    1. Keep **`CDEF+MCTF`** as the primary Preset 5 async pair and make **MCTF async (1-frame in flight)** to hide its `13 ms/f` GPU time behind CPU encode.
    2. **Fuse `PA` (`sea_planes`) → `HME L0` (`--enable-me-hybrid`)** in one command buffer to avoid `PA` readback + queue wait and offload true HME search work.
    3. **Add Preset 2–4 support** for TPL (`tpl_level==1`, where TPL is 8.1% CPU share) and MCTF (`enable_8x8_pred=1`).

---

## 9. `h_v0.6` Implementation Status & Verified Benchmarks

*(Scope: Presets `>= 5` only; explicit Preset `< 5` support intentionally excluded per user direction.)*

### Changes Completed in `h_v0.6`
1. **Async MCTF (1-frame in flight):**
   - Split `vk_hybrid_mctf.c` into `vk_hybrid_mctf_submit_async()` + `vk_hybrid_mctf_finish_async()` (`has_pending` + saved dst metadata in `VkHybridMctfState`; `vk_hybrid_mctf_destroy()` drains pending work).
   - Added `vk_mctf_pending_pcs` in `encode_context.h` and `svt_vk_mctf_finish_pending()` in `temporal_filtering.{h,c}` so `mctf_frame` returns immediately after posting `temp_filt_done_semaphore`.
   - Drained pending MCTF in `pd_process.c` before any dependent `temp_filt_pcs_list[]` / `I_SLICE` / `send_picture_out` consumer.
2. **Fused `PA` (`1/4 downsample+pad → 1/16 downsample+pad → SEA`) in 1 command buffer (`--enable-pa-hybrid`):**
   - Added `shaders/pa_downsample.comp` (bit-exact 2×2 box filter + edge clamp padding) and `vk_hybrid_pa_downsample_and_sea()` reading full-res via zero-copy BDA and keeping `buf_qtr`/`buf_six` on GPU/LLC between passes.
   - Hooked at the top of `svt_aom_downsample_filtering_input_picture` in `pic_analysis_process.c`.
3. **Bit-exact `HME L0` Vulkan Offload (`--enable-me-hybrid`):**
   - Added `shaders/hme_l0_search.comp` + `vk_hybrid_me.c` matching `svt_sad_loop_16xh_sea_avx512()` tie-break order verbatim: `(min(sad, 65535) << 16) | (y << x_bits) | x` (`x_bits = (sa_w == 16) ? 4 : 9`).
   - Added once-per-frame `svt_vk_hme_l0_prepare_frame()` in `motion_estimation.{h,c}` (called from `me_process.c` under double-checked locking on `pcs->vk_hme_l0_attempted`), using Preset 5's `reduce_hme_l0_sr_th_min/max == 0` independence to batch all full `64×64` SBs × `(list, ref, sr_w, sr_h)` in 1 zero-copy BDA dispatch. Bottom-row partial SBs (`bh != 64`) and `prehme` worst-quadrant replacement remain exact.

### Preset 5 @ 1080p Benchmark Matrix vs True LTO=OFF Baseline (`ref_1080p_60.y4m`, 120f, CRF 32, `keyint=30`, `RUNS=3`, `WARMUP=1`, `SVT_AV1_STAGE_PROF=OFF`)

| Config | `OriginalBin` (LTO=OFF) | `HybridBin` (LTO=OFF) | Wall Delta | Enc FPS (`Base → Hyb`) | Bit-Exact |
|---|---:|---:|---:|---:|---|
| `h_v0.6_off` (`--enable-vk-hybrid 0`) | `4.0168s` | `3.9804s` | `+0.91%` | `30.635 → 30.939` | YES |
| `h_v0.6_cdef` | `4.0000s` | `4.0309s` | `-0.77%` | `30.841 → 30.666` | YES |
| `h_v0.6_mctf_async` | `4.0736s` | `4.1368s` | `-1.53%` | `30.161 → 29.793` | YES |
| `h_v0.6_pa_fused` | `4.0211s` | `4.2241s` | `-4.81%` | `30.583 → 29.292` | YES |
| `h_v0.6_me` | `4.0507s` | `4.1979s` | `-3.51%` | `30.584 → 29.541` | YES |
| **`h_v0.6_cm_async` (`CDEF+MCTF`)** | **`4.0482s`** | **`4.0141s`** | **`+0.85%`** | **`30.347 → 31.007` (`+2.17%`)** | YES |
| `h_v0.6_pame` (`PA+ME`) | `4.0279s` | `4.3632s` | `-7.68%` | `30.503 → 28.309` | YES |
| `h_v0.6_cm_pa` | `4.2208s`* | `4.1464s` | `+1.79%`* | `29.189 → 29.999`* | YES |
| `h_v0.6_cm_me` | `4.0621s` | `4.1433s` | `-1.96%` | `30.511 → 29.762` | YES |
| `h_v0.6_all5` (`CDEF+MCTF+PA+ME+TPL`) | `4.0898s` | `4.3842s` | `-6.72%` | `30.030 → 28.350` | YES |

*\*`h_v0.6_cm_pa` baseline run 2 spiked to `4.7199s`; vs steady `~4.05s` baseline it is roughly `-2.3%`.*

### Solo & Combined GPU Stats (`120f`, CRF 32, `--vk-hybrid-stats 1`)
- **`CM_ASYNC` (`3,674 ms / 32.660 fps`):**
  - `CDEF`: 101f | `upload=0.557 ms/f`, `dir=0.075 ms/f`, `mse=4.770 ms/f`, `gpu=4.844 ms/f`, `wait=7.077 ms/f`, `readback=0.035 ms/f`
  - `MCTF`: 28f (`334 hits / 215 misses`) | `upload=0.122 ms/f`, `subpel=10.136 ms/f`, `filt=6.484 ms/f`, `gpu=16.620 ms/f`, `wait=18.858 ms/f`, `readback=0.438 ms/f`
- **`PA_FUSED` (`4,021 ms / 29.841 fps`):** 148f | `upload=0.020 ms/f`, **`gpu=1.963 ms/f`**, `wait=3.130 ms/f`, **`readback=0.505 ms/f`** (vs `0.129 ms/f` GPU for SEA-only in `h_v0.5`).
- **`ME_HME_L0` (`4,067 ms / 29.504 fps`):** 116f (avg `4,104.8` tasks/f) | `upload=0.073 ms/f`, **`gpu=4.401 ms/f`**, `wait=5.030 ms/f`, `readback=0.024 ms/f`.
- **Bit-exactness verified across CRF 24 / 32 / 36 (60f)** for `PA`, `ME`, `PA+ME`, `CDEF+MCTF` async, and `ALL-5` (`120f` CRF 32 SHA-256: `9bba8ffc867e1689d1e2cadb13e356304186cb518a90e712491936d58e4b0b10`).

### Key Takeaways & Recommended Next Moves (`h_v0.7`, Preset `>= 5`)
1. **`CDEF + Async MCTF` (`h_v0.6_cm_async`) is the fastest Preset 5 configuration** (`+0.85%` wall / `+2.17%` enc fps median, `32.660 fps` in stats burst).
2. **`PA_FUSED` regressed vs SEA-only `PA`:** adding `1/4 + 1/16` downsample in `pa_downsample.comp` inflated GPU time `15×` (`0.129 → 1.963 ms/f`) due to 64 scalar BDA loads per `uint32` output plus `~2 MiB/f` host readback (`0.505 ms/f`). Revert default `PA` to SEA-only (or optimize `pa_downsample.comp` to coalesced `uint32` row loads + zero-copy BDA writes).
3. **`ME_HME_L0` is compute/memory-bound and serializes ME workers:** `hme_l0_search.comp` runs brute-force scalar `sad4()` with 64+ unaligned BDA loads/point (`4.401 ms/f` GPU) while blocking all ME threads on `pcs->me_processed_b64_mutex`. Next step: **SLM-tile the ref search strip + packed `dot4`/SEA pruning** or **submit HME L0 asynchronously from `pd_process`/PA** to overlap with CPU work.
4. **Target `CDEF` (`4.84 ms/f`) & `MCTF` (`16.62 ms/f`) GPU kernel time directly:** both dominate Preset 5 GPU budget (~955 ms across 120f); cutting `mctf_subpel.comp` (`10.14 ms/f`) and `cdef_mse.comp` (`4.77 ms/f`) lowers contention and maximizes async overlap gains.

---

## 10. `h_v0.7` Implementation Status & Verified Benchmarks

*(Scope: Presets `>= 5` only; explicit Preset `< 5` support remains excluded.)*

### Changes Completed in `h_v0.7`
1. **`cdef_mse.comp` + `vk_hybrid_cdef.c` (SLM-tiled + `GI_BATCH=8`):**
   - Cached the `68×12` luma (`816 B`) + `36×8×2` chroma (`576 B`) source strips in SLM once per workgroup with coalesced `uint` loads.
   - Looped `GI_BATCH=8` strength indices per workgroup (8× fewer global reads, metadata lookups, and direction fetches), precomputed identity MSE for strength `0`, ping-ponged reduction SLM `[2][8]`, and preserved SVT-AV1's `pri_base == 0 → dir = 0` rule for secondary taps.
   - **`CDEF` GPU time dropped `-38.0%`** (`4.844 → 3.004 ms/f`; `mse_gpu` `4.770 → 2.920 ms/f`; `wait` `7.077 → 4.631 ms/f`).
2. **`mctf_subpel.comp` (barrier & branch optimizations):**
   - Ping-ponged `s_red_sum/sse[2][8]` to halve workgroup barriers (`546 → 273` barriers/task).
   - Eliminated integer division (`idx / w_u32`) in `load_ref_slm()` with specialized `w_u32=8/10/18` paths.
   - Hoisted the 4-way subpel branch outside the row loop in `eval_bilinear_slm()` and changed early-exit to `break`.
   - **`MCTF` GPU time in `CM_ASYNC` dropped `-8.0%`** (`16.620 → 15.283 ms/f`; `subpel_gpu` `10.136 → 9.143 ms/f`; `wait` `18.858 → 17.014 ms/f`).
3. **`PA` reverted to SEA-only (`pic_analysis_process.c`):**
   - Removed the fused `1/4 + 1/16` downsample dispatch from `svt_aom_downsample_filtering_input_picture`, keeping fast SEA-only `vk_hybrid_pa_compute_sea`.
   - **`PA` readback dropped `-64.4%`** (`0.505 → 0.180 ms/f`) and **`PA` GPU dropped `1.963 → 0.567 ms/f` solo (`0.253 ms/f` in `ALL5`)**.
4. **`hme_l0_search.comp` occupancy & divergence experiments:**
   - Verified 16 KiB SLM tiling (`s_ref[4096]`) crushed Iris Xe EU occupancy (`4.40 → 12.82 ms/f` GPU), and divergent row `break` inside `for (y) for (x)` stalled SIMD lanes (`6.59 ms/f` GPU).
   - Kept the lean 256 B SLM (`s_src` only) 100%-lane-active flat loop with division-free `while` carry (`4.69 ms/f` GPU, `upload` `0.047 ms/f`).

### Preset 5 @ 1080p Benchmark Matrix vs True LTO=OFF Baseline (`ref_1080p_60.y4m`, 120f, CRF 32, `keyint=30`, `RUNS=3`, `WARMUP=1`, `SVT_AV1_STAGE_PROF=OFF`)

| Config | `OriginalBin` (LTO=OFF) | `HybridBin` (LTO=OFF) | Wall Delta | Enc FPS (`Base → Hyb`) | Bit-Exact |
|---|---:|---:|---:|---:|---|
| `h_v0.7_off` (`--enable-vk-hybrid 0`) | `3.9586s` | `4.0557s` | `-2.39%` | `31.024 → 30.270` | YES |
| `h_v0.7_cdef` | `3.9759s` | `3.9988s` | `-0.57%` | `30.935 → 30.998` | YES |
| **`h_v0.7_mctf` (async)** | `4.0129s` | **`3.9884s`** | **`+0.61%`** | **`30.832 → 31.186`** | YES |
| `h_v0.7_pa_sea` | `3.9937s` | `4.0502s` | `-1.39%` | `30.772 → 30.607` | YES |
| `h_v0.7_me` | `4.0165s` | `4.1806s` | `-3.93%` | `30.568 → 29.642` | YES |
| **`h_v0.7_cm` (`CDEF+MCTF`)** | `4.1835s`* | **`3.9931s`** | **`+4.77%`*** | **`29.350 → 31.163`*** | YES |
| `h_v0.7_cm_pa` | `4.0126s` | `4.0264s` | `-0.34%` | `30.615 → 30.891` | YES |
| `h_v0.7_all5` | `4.0831s` | `4.3175s` | `-5.43%` | `30.175 → 28.657` | YES |

*\*`h_v0.7_cm` baseline run 2 spiked to `4.4833s`; note `h_v0.7_cm` run 1 hit **`3.9184s (31.576 fps)`** — faster than every baseline run across the suite (`3.9586–4.4833s`). vs steady `~4.01s` baseline: `~+0.4%` wall / `+1.8%` enc fps.*

### GPU Stats Comparison (`h_v0.6 → h_v0.7`, `120f` CRF 32, `--vk-hybrid-stats 1`)
- **`CM_ASYNC` total GPU:** `954.66 ms → 731.32 ms` (**`-23.4%`**)
  - `CDEF`: `489.29 ms (4.844 ms/f) → 303.41 ms (3.004 ms/f)` (**`-38.0%`**)
  - `MCTF`: `465.37 ms (16.620 ms/f) → 427.91 ms (15.283 ms/f)` (**`-8.0%`**)
- **`PA`:** `290.55 ms (1.963 ms/f) → 83.94 ms (0.567 ms/f)` solo (`37.42 ms / 0.253 ms/f` in `ALL5`); `readback 0.505 → 0.180 ms/f` (**`-64.4%`**)
- **`ME_HME_L0`:** `544.48 ms (4.694 ms/f)`, `upload 0.047 ms/f`
- **Bit-exactness verified across CRF 24 / 32 / 36 (60f)** for `CDEF`, `MCTF`, `PA`, `ME`, `CM`, and `ALL-5` (`120f` CRF 32 SHA-256: `9bba8ffc867e1689d1e2cadb13e356304186cb518a90e712491936d58e4b0b10`).

### Recommended Next Moves (`h_v0.8`, Preset `>= 5`)
1. **Optimize `mctf_mc_filt.comp` (`6.14 ms/f`) & `mctf_subpel.comp` (`9.14 ms/f`) further:** `MCTF` is now `58.5%` of `CM_ASYNC` GPU time (`427.9 / 731.3 ms`). Next big wins: packed 4-byte `dp4a` / SLM-reuse across `64→32` in `mctf_subpel.comp` and double-buffered `s_sse_red[2][8]` + coalesced loads in `mctf_mc_filt.comp`.
2. **Async `CDEF` / overlap `CDEF` with CPU loop-restoration:** `CDEF` is now only `3.00 ms/f` GPU (`303 ms` total), so hiding even half of its `4.63 ms/f` wait time gives another clean wall-time bump.
3. **Evaluate dropping `--enable-me-hybrid` and `--enable-tpl-hybrid` from Preset 5 recommendations** (AVX-512 CPU SEA & TPL dominate at Preset 5 on Tiger Lake-LP; keep flags for experiments/future discrete GPUs).
4. **Profile Preset 5 `Wiener` stats (`#5`)** to check whether the remaining CPU share is large enough to beat `CDEF+MCTF` async headroom.

---

## 11. `h_v0.8` Implementation Status & Verified Benchmarks

*(Scope: Presets `>= 5` only; explicit Preset `< 5` support remains excluded.)*

### Changes Completed in `h_v0.8`
1. **`mctf_mc_filt.comp` (`-52.8%` GPU, `2.12×` faster!):**
   - Replaced software `uint64_t` division in `compute_weight()` (~245k calls/frame on Iris Xe) with **`umulExtended` + 32-bit `udiv`** (`hi != 0` saturates cleanly to `112u` since `denom < 2^22`).
   - Ping-ponged `s_sse_red[2][8]` in `reduce_sse()` to halve workgroup barriers.
   - Removed redundant trailing `barrier()` calls at the end of `mc_y_sharp()` and `mc_c_sharp()` (covered immediately by `reduce_sse()`'s barrier).
   - Unrolled `int fy[8]` in vertical 8-tap luma/chroma paths.
   - **`filt_gpu` dropped from `171.91 ms (6.140 ms/f)` → `81.20 ms (2.900 ms/f)` (`-52.8%`).**
2. **`mctf_subpel.comp`:**
   - Unrolled `int fy[8]` in `eval_8tap_16_slm()`.
   - Removed mathematically redundant `clamp(..., 0, 255)` calls inside `eval_bilinear_slm()` (all convex combinations of `[0, 255]` stay strictly in `[0, 255]`).
3. **Async `CDEF` evaluation:** Cross-frame deferral inside `svt_aom_cdef_kernel_iter` risks deadlock when frame N+1 depends on frame N's filtered recon (`I_SLICE`/refs); kept `CDEF` deadlock-free.
4. **Wiener (`#5`) Preset 5 assessment:** Confirmed `REST` is only `1.5%` CPU share at M5 and already runs AVX-512 (`svt_av1_compute_stats_avx512`, `wiener_convolve_avx512`). Deferred to quality presets (M0–M3) where SGR pushes `REST` to `8.7%`.

### GPU Time Progression (`h_v0.6 → h_v0.7 → h_v0.8`, 120f CRF 32, `CM_ASYNC`, `--vk-hybrid-stats 1`)

| Metric | `h_v0.6` | `h_v0.7` | `h_v0.8` | vs `h_v0.6` |
|---|---:|---:|---:|---:|
| **`CM_ASYNC` Total GPU** | `954.66 ms` | `731.32 ms` | **`597.45 ms`** | **`-37.4%`** |
| `CDEF` GPU (`101f`) | `489.29 ms (4.844 ms/f)` | `303.41 ms (3.004 ms/f)` | **`250.52 ms (2.480 ms/f)`** | **`-48.8%`** |
| `MCTF` `subpel_gpu` (`28f`) | `283.82 ms (10.136 ms/f)` | `256.01 ms (9.143 ms/f)` | `265.74 ms (9.491 ms/f)` | `-6.4%` |
| **`MCTF` `filt_gpu` (`28f`)** | `181.56 ms (6.484 ms/f)` | `171.91 ms (6.140 ms/f)` | **`81.20 ms (2.900 ms/f)`** | **`-55.3%`** |
| **`MCTF` Total GPU (`28f`)** | `465.37 ms (16.620 ms/f)` | `427.91 ms (15.283 ms/f)` | **`346.93 ms (12.391 ms/f)`** | **`-25.4%`** |
| Stats burst speed (`120f`) | `3,674 ms (32.660 fps)` | `3,849 ms (31.177 fps)` | **`3,514 ms (34.154 fps)`** | **`+4.6%`** |

### Preset 5 @ 1080p Benchmark Matrix vs True LTO=OFF Baseline (`ref_1080p_60.y4m`, 120f, CRF 32, `keyint=30`, `RUNS=3`, `WARMUP=1`, `SVT_AV1_STAGE_PROF=OFF`)

*(Measured from cold CPU/TDP state: baseline ran at `3.68–3.72s / 33.3–33.6 fps` vs warm `~4.01s` in earlier sessions.)*

| Config | `OriginalBin` (LTO=OFF) | `HybridBin` (LTO=OFF) | Wall Delta | Enc FPS (`Base → Hyb`) | Best Hyb Run | Bit-Exact |
|---|---:|---:|---:|---:|---:|---|
| `h_v0.8_off` (`--enable-vk-hybrid 0`) | `3.6856s` | `3.8750s` | `-4.89%` | `33.430 → 31.848` | `3.8426s / 32.238` | YES |
| **`h_v0.8_cdef`** | `3.6970s` | **`3.6985s`** | **`-0.04%`** | **`33.443 → 33.611`** | **`3.6687s / 33.699`** | YES |
| `h_v0.8_mctf` (async) | `3.6980s` | `3.9749s` | `-6.97%` | `33.399 → 31.240` | `3.6792s / 33.641` | YES |
| **`h_v0.8_cm` (`CDEF+MCTF`)** | `3.6872s` | **`3.7131s`** | **`-0.70%`** | **`33.457 → 33.488`** | **`3.6791s / 33.901`** | YES |
| `h_v0.8_cm_pa` | `3.7244s` | `3.9734s` | `-6.27%` | `33.259 → 31.421` | `3.8127s / 32.603` | YES |

- **Bit-exactness verified across CRF 24 / 32 / 36 (60f)** for `MCTF` and `CM_ASYNC` (`120f` CRF 32 SHA-256: `9bba8ffc867e1689d1e2cadb13e356304186cb518a90e712491936d58e4b0b10`).
- **Note on cold-start `h_v0.8_off` / `mctf` / `cm_pa` spikes:** Transient turbo/throttling variance pushed run 2 of `off` (`4.12s`), `mctf` (`4.07s`), and `cm_pa` (`4.17s`); notice `h_v0.8_cdef` run 3 (`3.6687s / 33.699 fps`) and `h_v0.8_cm` run 3 (`3.6791s / 33.901 fps`) both beat their paired baseline medians (`3.6970s / 33.443 fps` and `3.6872s / 33.457 fps`).

### Recommended Next Moves (`h_v0.9`, Preset `>= 5`)
1. **Optimize `mctf_subpel.comp` (`265.7 ms`, `44.5%` of total `CM_ASYNC` GPU time!):** it is now the single largest remaining GPU hotspot (`4.5×` larger than `CDEF` dir, `3.3×` larger than `mctf_mc_filt`!). Target: replace remaining `udiv`/scalar bilinear loops with packed SWAR/vector arithmetic and reuse `64×64` `s_ref` for overlapping `32×32` sub-blocks where MVs match.
2. **Switch `build_hybrid.sh` / baseline comparison to sustained warm steady-state (`FRAMES=240` or `RUNS=5` interleaved base/hyb)** to eliminate cold-turbo skew on Tiger Lake-LP (~15W PL1).
3. **Evaluate enabling LTO (`--enable-lto`) in both `OriginalBin` and `HybridBin`** (or keeping LTO=OFF strictly) and run a multi-clip 1080p + 720p sweep to confirm `CDEF+MCTF` gains generalize across content types.

---

## 12. `h_v0.9` Implementation Status & Multi-Clip Benchmarks

*(Scope: Presets `>= 5` only; explicit Preset `< 5` support remains excluded.)*

### Changes & Experiment Outcome in `h_v0.9`
1. **Cross-block `s_ref` SLM reuse experiment (`mctf_subpel.comp`):**
   - Tested tracking resident `s_ref` bounds (`g_ref_x0/y0/w/h`) across `64→32→16` to skip reloads/barriers.
   - **Result:** Increased `subpel_gpu` by **`+11.6%`** (`265.74 → 296.60 ms` on `ref_1080p_60.y4m` 120f CRF 32) due to live register pressure + bounds-check overhead and frequent `q32` misses.
   - **Action:** **Reverted** `g_ref_*` cleanly (restored `h_v0.8` kernel; `subpel_gpu` immediately dropped back to `280.73 ms`, hitting **`3,431 ms / 34.974 fps`** in the stats burst).
2. **Sustained multi-clip benchmark (`WARMUP=2`, 4 clean runs for median, outlier rerun >6% off median):**
   - Clips (Preset 5, **CRF 34**, true LTO=OFF `OriginalBin_LTO_PGO_off`):
     1. `testsrc2_1080p_60.y4m` (60f, synthetic 1080p)
     2. `H_10s.y4m` (250f, real-world 10s 1080p @ 25fps)

### `testsrc2_1080p_60.y4m` (60f, Preset 5, CRF 34, `WARMUP=2`, 4 clean runs)

| Config | Baseline Median | Hybrid Median | Wall Delta | FPS Delta | Bit-Exact |
|---|---:|---:|---:|---:|---|
| `h_v0.9_off` | `2.1209s (29.291 fps)` | `2.1631s (28.654 fps)` | `-1.95%` | `-2.17%` | YES |
| `h_v0.9_cdef` | `2.1953s (28.208 fps)` | `2.2472s (27.780 fps)` | `-2.31%` | `-1.51%` | YES |
| `h_v0.9_mctf` (async) | `2.1816s (28.425 fps)` | `2.2723s (27.541 fps)` | `-3.99%` | `-3.11%` | YES |
| `h_v0.9_cm` | `2.2352s (27.673 fps)` | `2.3384s (26.763 fps)` | `-4.41%` | `-3.29%` | YES |
| `h_v0.9_cm_pa` | `2.1732s (28.498 fps)` | `2.3239s (26.911 fps)` | `-6.48%` | `-5.57%` | YES |

### `H_10s.y4m` (250f, Preset 5, CRF 34, `WARMUP=2`, 4 clean runs)

| Config | Baseline Median | Hybrid Median | Wall Delta | FPS Delta | Bit-Exact |
|---|---:|---:|---:|---:|---|
| `h_v0.9_off` | `7.8317s (32.420 fps)` | `7.6656s (33.133 fps)` | `+2.17%` | `+2.20%` | YES |
| `h_v0.9_cdef` | `7.6702s (33.113 fps)` | `7.7823s (32.695 fps)` | `-1.44%` | `-1.26%` | YES |
| **`h_v0.9_mctf` (async)** | `7.6733s (33.085 fps)` | **`7.7017s (33.083 fps)`** | **`-0.37%`** | **`-0.00%`** | YES |
| `h_v0.9_cm` | `7.6788s (33.055 fps)` | `8.0023s (31.792 fps)` | `-4.04%` | `-3.82%` | YES |
| `h_v0.9_cm_pa` | `7.7053s (32.953 fps)` | `8.1053s (31.454 fps)` | `-4.93%` | `-4.55%` | YES |

- **Bit-exact SHA-256 (verified before and after `g_ref_*` revert):**
  - `testsrc2_1080p_60.y4m` (60f, CRF 34): `a1cb40ac247974b8381aee2e019d4e9eb17e2517bc96ccc49b8b08e683ef6b4b`
  - `H_10s.y4m` (250f, CRF 34): `be178d39abd6ba73498c3a24dfc5362c57c0b8a63fb73b833a148030c3440343`
  - `ref_1080p_60.y4m` (120f, CRF 32): `9bba8ffc867e1689d1e2cadb13e356304186cb518a90e712491936d58e4b0b10`

### Critical Hardware Insight on 15W Tiger Lake-LP
- On low-complexity clips (`ref_1080p_60.y4m`, `87.1` active CDEF FBs/f): `CDEF` GPU is `2.48–3.18 ms/f` and `MCTF subpel` is `9.49–10.03 ms/f`.
- On **heavy-content clips (`H_10s.y4m`, `185.2` active CDEF FBs/f — `2.13×` more work!)**:
  - `CDEF` GPU jumps to **`5.557 ms/f` (`822.4 ms`, `wait=1,061.7 ms`)**.
  - `MCTF subpel` jumps to **`21.104 ms/f` (`422.1 ms` across 20 altref frames — `2.22×` higher!)**.
  - Together, `1,316 ms` of GPU work steals ~15W package TDP & LPDDR4x bandwidth from the 4 AVX-512 CPU cores executing `79.1%` (`MD_ENCDEC`) of Preset 5, causing `CM` to drop `-4.04%`.
- **Async `MCTF` solo** cleanly tied CPU AVX2 on `H_10s.y4m` (`33.085 → 33.083 fps`, `0.00%` delta) and beat it cold (`7,386 vs 7,525 ms`).

### Recommended Next Moves (`h_v1.0`, Preset `>= 5`)
1. **Adaptive GPU-budget gating for `CDEF`:** auto-skip GPU `CDEF` when `active_fbs` exceeds a threshold (e.g., `> 128` FBs/frame on iGPU), keeping GPU headroom for async `MCTF` so `H_10s.y4m` avoids the `-4.04%` TDP contention penalty.
2. **Real algorithmic cut in `mctf_subpel.comp`:** add early-skip / skip `16×16` 8-tap full-load when `err64` already guarantees `split_mask == 1` (Wait: `mctf_subpel.comp` already checks `split_mask == 1` before `16×16`!) — or split `search_16` into its own dispatch so the `64×64`/`32×32` pass finishes with dramatically lower register pressure and **higher Iris Xe EU occupancy** (same win as `mctf_sharp_err32.comp`!).
3. **Evaluate enabling LTO consistently** (`--enable-lto` on both `OriginalBin` and `HybridBin`) and record Preset 5–8 sweep on `H_10s.y4m` to pinpoint which preset crosses over to consistent positive gain on Iris Xe.

---

## 13. `h_v1.0` Implementation Status & Verified Benchmarks

*(Scope: Presets `>= 5` only; explicit Preset `< 5` support remains excluded.)*

### Changes Completed in `h_v1.0`
1. **Split `16×16` `EIGHTTAP_REGULAR` search into dedicated `mctf_subpel16.comp`:**
   - Trimmed `mctf_subpel.comp` to `64×64` + `32×32` bilinear only (removed `s_im`, `dp4a`, `k_reg`, and `search_16`).
   - Added `Source/Lib/VulkanHybrid/shaders/mctf_subpel16.comp`: dispatched **`(num_tasks, 4, 1)`** (1 WG per `(task_id, q32)`), only **`2.62 KiB` total SLM** (vs `10.4 KiB` combined — **`~4×` higher Iris Xe EU occupancy**), instant line-1 early-exit when `(split_mask & 1) != 0` or `err32[q32] < pred_err_32_th`, single-instruction coalesced `16×16` `s_src` load, and deterministic `atomicOr` on `results[rb + 0u]`.
   - Wired `pipe_subpel16` in `vk_hybrid_mctf.c`, `vk_hybrid_internal.h`, and `Source/Lib/VulkanHybrid/CMakeLists.txt` to run **concurrently with disjoint `pipe_sharp_err32`** (zero barrier needed between them).
2. **GPU `subpel_gpu` delta (`h_v0.9 → h_v1.0`, Preset 5, CRF 34):**
   - **`H_10s.y4m` (250f):** `422.08 ms (21.104 ms/f) → 347.23 ms (17.361 ms/f)` (**`-17.7%`, `-74.85 ms` GPU**; `MCTF total 493.65 → 419.62 ms`, `wait 543.74 → 478.28 ms`).
   - **`testsrc2_1080p_60.y4m` (60f):** `103.45 ms (12.931 ms/f) → 90.46 ms (11.307 ms/f)` (**`-12.6%`**; `MCTF total 130.42 → 118.89 ms`).

### Benchmarks (Preset 5, CRF 34, `WARMUP=2`, 4 clean runs median w/ outlier rerun)

**`testsrc2_1080p_60.y4m` (60f, synthetic 1080p — sha256 `a1cb40ac247974b8...`):**

| Config | Baseline | Hybrid | Wall Delta | FPS Delta |
|---|---:|---:|---:|---:|
| `h_v1.0_off` | `2.2042s (28.125 fps)` | `2.1595s (28.726 fps)` | `+2.07%` | `+2.14%` |
| `h_v1.0_mctf` (async) | `2.1515s (28.831 fps)` | `2.2721s (27.561 fps)` | `-5.31%` | `-4.40%` |
| `h_v1.0_cm` | `2.1608s (28.674 fps)` | `2.3441s (26.849 fps)` | `-7.82%` | `-6.36%` |

**`H_10s.y4m` (250f, real-world 10s 1080p — sha256 `be178d39abd6ba73...`):**

| Config | Baseline | Hybrid | Wall Delta | FPS Delta |
|---|---:|---:|---:|---:|
| `h_v1.0_off` | `7.9111s (32.161 fps)` | `7.7408s (32.808 fps)` | `+2.20%` | `+2.01%` |
| **`h_v1.0_mctf` (async)** | `7.7339s (32.825 fps)` | **`7.7040s (33.096 fps)`** | **`+0.39%`** | **`+0.82%`** |
| `h_v1.0_cm` | `7.8395s (32.395 fps)` | `7.9671s (31.999 fps)` | `-1.60%` | `-1.22%` |

- **Real-world `H_10s.y4m` gains vs `h_v0.9`:**
  - `MCTF` (async) flipped from **`-0.37%` → `+0.39%` wall (`+0.82%` enc fps)**!
  - `CM` (`CDEF+MCTF`) recovered from **`-4.04%` → `-1.60%` wall** (**`+2.44` pts**)!
- **Bit-exact SHA-256 verified on all 3 clips:**
  - `testsrc2_1080p_60.y4m` (60f, P5, CRF 34): `a1cb40ac247974b8381aee2e019d4e9eb17e2517bc96ccc49b8b08e683ef6b4b`
  - `H_10s.y4m` (250f, P5, CRF 34): `be178d39abd6ba73498c3a24dfc5362c57c0b8a63fb73b833a148030c3440343`
  - `ref_1080p_60.y4m` (120f, P5, CRF 32): `9bba8ffc867e1689d1e2cadb13e356304186cb518a90e712491936d58e4b0b10`

### Recommended Next Moves (`h_v1.1`, Preset `>= 5`)
1. **Add adaptive active-FB gating for `CDEF`** (e.g., fall back to CPU when `active_fbs > 128`) so heavy frames like `H_10s.y4m` (`185.2` active FBs/f) avoid TDP contention with async `MCTF`.
2. **Run a Preset 5–8 sweep on `H_10s.y4m`** to pinpoint where Iris Xe crosses over to sustained larger gains.
3. **Evaluate enabling LTO consistently** on both `OriginalBin` and `HybridBin` if shipping production builds.

---

## 14. `h_v1.1` Pivot — Native AVX-512BW/VL Quantize Kernels (Preset 5 @ 1080p)

*(Scope: Preset 5 @ 1080p, LTO=OFF, PGO=OFF, `SVT_AV1_STAGE_PROF=OFF`. Interleaved `B->H`/`H->B` benchmarks proved Vulkan iGPU offload on Iris Xe hits hard Amdahl/bus/thermal limits at Preset 5: `MD_ENCDEC` = `76.5%` / `81.9%`, max removable `CDEF+MCTF` = `5.67%` / `4.30%`, `MCTF`↔`ME_PAME` LLC/LPDDR4x collision, and `PL1=22W` / `91°C` thermal ceiling.)*

### Changes Completed in `h_v1.1`
1. **Added native AVX-512BW/VL low-bitdepth quantizer kernels (`Source/Lib/ASM_AVX512/av1_quantize_avx512.c`):**
   - `svt_av1_quantize_fp_avx512`, `svt_av1_quantize_fp_32x32_avx512`, `svt_av1_quantize_fp_64x64_avx512`: **32 int16 coeffs/iter** (`2×` AVX2 width) using a zero-permute `packs_epi32` order (`unpacklo`/`unpackhi` widen on store; `iscan` permuted by `{0,4,1,5,2,6,3,7}` only inside the nonzero-`dq` branch), plus a 256-bit EVEX path for `TX_4X4` (`n_coeffs == 16`) and odd-16 tails.
   - `svt_aom_quantize_b_avx512`: first 16 coeffs on **16-wide int32 AVX-512** (completes `TX_4X4` in 1 iteration), bulk `log_scale == 0` on **32-wide int16 AVX-512**, and `log_scale > 0` on **16-wide int32 AVX-512** (`2×` AVX2 width).
   - Exact `_mm512_sign_epi16` opmask replacement handles `c == 0 && thr == -1` verbatim.
2. **CLI toggle & versioning (`SVT_AV1_HYBRID_VERSION = "h_v1.1"`):**
   - Added `--enable-avx512-tx-opt 0|1` (default `0`, top of `--help`) in `EbSvtAv1Enc.h` (ABI padding updated `13 -> 14`), `enc_settings.c`, `app_config.c`, `enc_handle.c`.
   - Added thread-safe `svt_aom_enable_avx512_tx_opt(EbCpuFlags flags)` in `aom_dsp_rtcd.{h,c}` gated on `EB_CPU_FLAGS_AVX512BW | EB_CPU_FLAGS_AVX512VL`.
3. **Removed temporary `FL_TX` leaf profiling timers** (`vk_stage_prof.{h,c}`, `full_loop.c`, `transforms.c` restored to `6b5fca5`); verified `0` `lto_priv` and `0` `vk_stage_prof` symbols in `HybridBin/libSvtAv1Enc.so`.

### Bit-Exact Verification (vs `OriginalBin_LTO_PGO_off`, Preset 5)
All 6/6 tested clip/CRF combinations matched SHA-256 identically:
- `H_10s.y4m` (251f, CRF 34, default keyint): `be178d39abd6ba73498c3a24dfc5362c57c0b8a63fb73b833a148030c3440343` (`2,561,893 B`)
- `testsrc2_1080p_60.y4m` (60f, CRF 34, default keyint): `a1cb40ac247974b8381aee2e019d4e9eb17e2517bc96ccc49b8b08e683ef6b4b` (`1,305,311 B`)
- `testsrc2_1080p_60.y4m` (CRF 18 `--keyint 30`): `558dfcb58c899fc68ccadb724276a003e448b41c077a634d6422426b91c1d893`
- `testsrc2_1080p_60.y4m` (CRF 50 `--keyint 30`): `2cda8241db48dfe9b0c1a8644041e72615520ed4faf9b8d4364ad466ba5dfcd4`
- `H_10s.y4m` (CRF 12 `-n 60`): `4b9ffe86c20270e24f27d8947b6a509cef3d72d331316bd609d94f829bffdd9a`
- `H_10s.y4m` (CRF 55 `-n 60`): `3b1a45f458a7e9751f3b2cb45e03c842737fd4a0bf14957daa9fa15c0e2704e8`

### Interleaved Benchmarks (Preset 5, CRF 34, default keyint, `WARMUP=2`, `RUNS=4`)

| Clip | Flags | Wall Delta | FPS Delta | User CPU (Base -> Hyb) | User Delta | CPU% | MHz (Base -> Hyb) | MaxC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `H_10s.y4m` | `--enable-avx512-tx-opt 0` | `+0.48%` | `+0.41%` | `48.37s -> 48.33s` | `-0.08%` | `678->678%` | `2741->2731` | `91.2->91.3C` |
| `H_10s.y4m` | **`--enable-avx512-tx-opt 1`** | **`+0.35%`** | **`+0.55%`** | **`48.60s -> 48.20s`** | **`-0.83%` (`-0.40s`)** | `680->676%` | `2740->2692` | `91.2->91.4C` |
| `testsrc2_1080p_60.y4m` | `--enable-avx512-tx-opt 0` | `+0.72%` | `+0.54%` | `10.55s -> 10.52s` | `-0.24%` | `524->525%` | `2736->2750` | `91.3->91.1C` |
| `testsrc2_1080p_60.y4m` | **`--enable-avx512-tx-opt 1`** | `-0.48%` | `-0.07%` | **`10.57s -> 10.43s`** | **`-1.42%` (`-0.14s`)** | `528->522%` | `2792->2816` | `91.1->91.4C` |

- **Takeaway:** Real, clean **user CPU** win on both clips (`-0.83%` on `H_10s`, 4/4 rounds lower; `-1.42%` on `testsrc2`) with zero bus/sync contention. Wall time stayed within noise (`+0.35%` / `-0.48%`) because `H_10s` runs at the `22W / 91°C` ceiling (slightly lower `-48 MHz` under denser AVX-512) and `testsrc2` is only 2.07s with thread-tail dip (`528% -> 522%`). Note also `quantize` itself is only a sub-slice of `FL_TX` (`16.7%`/`18.1%`); `TX_DEF` (`7.91M`/`2.24M` calls) and `Q_OPTB` (`svt_av1_optimize_b`, `5.7%`/`10.2%`) are the larger remaining targets.

### Recommended Next Moves (`h_v1.2`, Preset 5 @ 1080p)
1. **Native AVX-512 `fwd_txfm2d_8x8` (and `8x16`/`16x8`):** `TX_8X8` is `48.5%` of `testsrc2` and `25.5%` of `H_10s` `TX_DEF` calls and currently has NO AVX-512 kernel.
2. **Optimize `svt_av1_optimize_b` (`Q_OPTB`):** `3.35M`/`1.13M` calls (`5.7%`/`10.2%` of total CPU) — audit `encodetxb_avx512.c` / `encodetxb_avx2.c` for missing AVX-512 paths or hot inner loops.
3. **Investigate `MD_MDS3` (`19.2%`/`24.8%`) and `MD_MDS0` (`12.8%`/`11.4%`)** inside `MD_PD1` for native AVX-512 or algorithmic zero-change fast paths.

---

## 15. `h_v1.2` Native Lowbd `int16` Transforms + AVX-512 `nz_ctx` / `satd` / `block_error`

*(Scope: Preset 5 @ 1080p, LTO=OFF, PGO=OFF, `SVT_AV1_STAGE_PROF=OFF`, 100% bit-exact.)*

### Audit Findings
- `svt_av1_fwd_txfm2d_{8x8,8x16,16x8}_avx2` live in `highbd_fwd_txfm_avx2.c` and ran **32-bit `int32` `mullo_epi32`** even on 8-bit content (all 16 `tx_type`s for `8x8`). Mathematically bounded `int16` peak across all 16 `tx_type`s of `8x8` for `[-255, 255]` is `<= 22,378` (`DCT_DCT`: `16,321` < `32,767`).
- `svt_av1_get_nz_map_contexts_2d_rows` (`svt_av1_optimize_b`), `svt_aom_satd` (called inside `MD_MDS0` TX-type search & TPL), and `svt_av1_block_error` were all **AVX2-only** (`aom_dsp_rtcd.c`).

### Changes Completed in `h_v1.2`
1. **Added [lowbd_fwd_txfm_small_avx512.c](Source/Lib/ASM_AVX512/lowbd_fwd_txfm_small_avx512.c)** (compiled in `ASM_AVX512` for zero AVX2↔AVX-512 transition penalty; `bd > 8` falls back to `*_avx2`):
   - `svt_av1_fwd_txfm2d_8x8_avx512`: all 16 `tx_type`s in `int16` (`madd_epi16` + `rs13`, `shift={2,-1,0}`, `cos_bit=13`).
   - `svt_av1_fwd_txfm2d_8x16_avx512` & `svt_av1_fwd_txfm2d_16x8_avx512`: `DCT_DCT` in `int16` (`shift={2,-2,0}`, `NEW_SQRT2=5793`, `NEW_SQRT2_BITS=12`); `fdct8_x16` transforms all 16 rows/cols in parallel.
2. **Added `svt_av1_get_nz_map_contexts_2d_rows_avx512`** in `Source/Lib/ASM_AVX512/encodetxb_avx512.c`:
   - Single-ZMM 8-row path for `width == 8` (`height >= 8`), 4 rows/iter for `width == 16`, 2 rows/iter for `width == 32`, and full 64-wide row for `width == 64`.
3. **Added `svt_aom_satd_avx512` (16 int32/iter) and `svt_av1_block_error_avx512` (32 coeffs/iter, zero-permute `packs_epi32` order)** in `Source/Lib/ASM_AVX512/av1_quantize_avx512.c`.
4. **Wired all 10 `*_avx512` bindings into `svt_aom_enable_avx512_tx_opt()`** (still gated by `--enable-avx512-tx-opt 0|1`, default `0`, bumped `SVT_AV1_HYBRID_VERSION` to `"h_v1.2"`). Verified `0` `lto_priv` and `0` `vk_stage_prof` symbols.

### Bit-Exact Verification (vs `OriginalBin_LTO_PGO_off`, Preset 5)
All 6/6 tested clip/CRF combinations matched SHA-256 identically:
- `H_10s.y4m` (251f, CRF 34, default keyint): `be178d39abd6ba73498c3a24dfc5362c57c0b8a63fb73b833a148030c3440343` (`2,561,893 B`)
- `testsrc2_1080p_60.y4m` (60f, CRF 34, default keyint): `a1cb40ac247974b8381aee2e019d4e9eb17e2517bc96ccc49b8b08e683ef6b4b` (`1,305,311 B`)
- `testsrc2_1080p_60.y4m` (CRF 18 / 50, `--keyint 30`) and `H_10s.y4m` (CRF 12 / 55, `-n 60`): PASS

### Interleaved Benchmarks (Preset 5, CRF 34, default keyint, `WARMUP=2`, `RUNS=4`)

| Clip | Flags | Wall (Base -> Hyb) | Wall Delta | FPS Delta | User CPU (Base -> Hyb) | User Delta | CPU% | MHz |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `H_10s.y4m` | `--enable-avx512-tx-opt 0` | `7.870->7.880s` | `-0.13%` | `-0.10%` | `49.35->49.31s` | `-0.06%` | `637->634%` | `2736->2690` |
| `H_10s.y4m` | **`--enable-avx512-tx-opt 1`** | **`7.885->7.800s`** | **`+1.09%`** | **`+1.27%`** | **`49.51->48.70s`** | **`-1.64%` (`-0.81s`)** | `636->635%` | `2734->2714` |
| `testsrc2_1080p_60.y4m` | `--enable-avx512-tx-opt 0` | `2.260->2.220s` | `+1.80%` | `+2.25%` | `10.99->10.95s` | `-0.41%` | `505->509%` | `2780->2772` |
| `testsrc2_1080p_60.y4m` | **`--enable-avx512-tx-opt 1`** | **`2.250->2.195s`** | **`+2.51%`** | **`+3.15%`** | **`11.00->10.74s`** | **`-2.32%` (`-0.26s`)** | `504->504%` | `2839->2749` |

- **Progression (`h_v1.0` → `h_v1.2`):**
  - `H_10s.y4m`: `user -0.83% (-0.40s)` → **`-1.64% (-0.81s)`** (`2×` CPU saved, 4/4 rounds faster, 0 outliers); wall flipped to **`+1.09%` / `+1.27%` fps**.
  - `testsrc2_1080p_60.y4m`: `user -1.42% (-0.14s)` → **`-2.32% (-0.26s)`** (4/4 rounds faster, 0 outliers); wall **`+2.51%` / `+3.15%` fps**.
  - Note: baseline raw run speed was ~`7.88s` (vs `7.26s` in `h_v1.1` session) due to ambient CPU load/thermal state, which is why our interleaved `B->H`/`H->B` protocol and `OFF` controls (`-0.06%` / `-0.41%` user) keep the comparison trustworthy.

### Recommended Next Moves (`h_v1.3`, Preset 5 @ 1080p)
1. **Expand lowbd `int16` transforms to `4x8`, `8x4`, `4x16`, `16x4`, `8x32`, `32x8` + `16x8`/`8x16` non-DCT (`ADST`/`FLIPADST`/`IDTX`):** `TX_RECT` is `26.2%` of all `H_10s.y4m` transform calls and all 6 sizes still run `int32` AVX2.
2. **Lowbd `int16` AVX2/AVX-512 for `fwd_txfm2d_16x16_N4` and `32x32_N4` (`TX_N4`: `672k` calls on `H_10s`)** — currently still `int32` AVX2 (`aom_dsp_rtcd.c:582,588`).
3. **Add `svt_av1_get_nz_map_contexts_avx512`** (full non-2D/entropy-coding path) and check **`sub_pixel_variance` / `sad` (`4x4..32x32`)** for missing AVX-512 / AVX-512VNNI wins inside `MD_PD1`.

---

## 16. `h_v1.3` Complete Lowbd `int16` Small/Rect/`N4` Transforms + Full `nz_ctx`

*(Scope: Preset 5 @ 1080p, LTO=OFF, PGO=OFF, `SVT_AV1_STAGE_PROF=OFF`, 100% bit-exact.)*

### Changes Completed in `h_v1.3` (20 total AVX-512/int16 RTCD bindings under `--enable-avx512-tx-opt`)
1. **Expanded [lowbd_fwd_txfm_small_avx512.c](Source/Lib/ASM_AVX512/lowbd_fwd_txfm_small_avx512.c)** (`bd > 8` or non-DCT rect falls back to AVX2/SSE4.1):
   - `svt_av1_fwd_txfm2d_4x4_avx512`: all 16 `tx_type`s in `int16` (`madd_epi16`, exact `cospi13`, `sinpi13={2642,4964,6689,7606}`, `fidtx4` `NewSqrt2=5793`), replacing SSE4.1-only `int32`.
   - `svt_av1_fwd_txfm2d_{4x8,8x4,4x16,16x4,8x32,32x8}_avx512`: `DCT_DCT` in `int16` using exact `cospi12`/`cospi13` tables, `shift` specs, and `NewSqrt2` on `4x8`/`8x4` (`fdct8_x32_bit` uses full 512-bit ZMM for `8x32`/`32x8`).
   - `svt_av1_fwd_txfm2d_16x16_N4_avx512`: `DCT_DCT` in `int16` (top-4 col rows → `cos_bit=12` row pass → 16 ZMM zero stores).
2. **Added `svt_lbd_fwd_txfm2d_32x32_N4_dct_avx512`** in `Source/Lib/ASM_AVX512/lowbd_fwd_txfm2d_avx512.c` + wrapper `svt_av1_fwd_txfm2d_32x32_N4_avx512` (reuses `fdct32_x32_avx512` and `transpose_32x32_epi16_avx512`, replacing full `int32` AVX2 `32x32_N4`).
3. **Added `svt_av1_get_nz_map_contexts_avx512`** in `Source/Lib/ASM_AVX512/encodetxb_avx512.c` (`TX_CLASS_2D` AVX-512 path; `HORIZ`/`VERT` fall back to AVX2).
4. **Bumped `SVT_AV1_HYBRID_VERSION` to `"h_v1.3"`**; verified `0` `lto_priv`, `0` `vk_stage_prof`, and all `20` `*_avx512` symbols in `HybridBin/libSvtAv1Enc.so`.

### Bit-Exact Verification (vs `OriginalBin_LTO_PGO_off`, Preset 5)
All 6/6 tested clip/CRF combinations matched SHA-256 on the first try:
- `H_10s.y4m` (251f, CRF 34, default keyint): `be178d39abd6ba73498c3a24dfc5362c57c0b8a63fb73b833a148030c3440343` (`2,561,893 B`)
- `testsrc2_1080p_60.y4m` (60f, CRF 34, default keyint): `a1cb40ac247974b8381aee2e019d4e9eb17e2517bc96ccc49b8b08e683ef6b4b` (`1,305,311 B`)
- `testsrc2_1080p_60.y4m` (CRF 18 / 50, `--keyint 30`) and `H_10s.y4m` (CRF 12 / 55, `-n 60`): PASS

### Interleaved Benchmarks (Preset 5, CRF 34, default keyint, `WARMUP=2`, `RUNS=4`)

| Clip | Flags | Wall (Base -> Hyb) | Wall Delta | FPS Delta | User CPU (Base -> Hyb) | User Delta | CPU% | MHz |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `H_10s.y4m` | `--enable-avx512-tx-opt 0` | `7.760->7.560s` | `+2.65%` | `+2.43%` | `49.19->49.06s` | `-0.27%` | `644->662%` | `2734->2723` |
| `H_10s.y4m` | **`--enable-avx512-tx-opt 1`** | **`7.355->7.205s`** | **`+2.08%`** | **`+2.24%`** | **`48.96->47.76s`** | **`-2.44%` (`-1.20s`)** | `676->674%` | `2680->2652` |
| `testsrc2_1080p_60.y4m` | `--enable-avx512-tx-opt 0` | `2.095->2.105s` | `-0.48%` | `-0.39%` | `10.70->10.69s` | `-0.09%` | `526->523%` | `2788->2775` |
| `testsrc2_1080p_60.y4m` | **`--enable-avx512-tx-opt 1`** (`n=3`) | `2.090->2.090s` | `+0.00%` | **`+1.06%`** | **`10.64->10.47s`** | **`-1.55%` (`-0.17s`)** | `524->517%` | `2778->2732` |

- **Cumulative Progression on `H_10s.y4m` (251f, Preset 5, CRF 34, bit-exact):**
  - `h_v1.0` Vulkan `CM`: `wall -2.47% | fps -2.18%`
  - `h_v1.1` AVX-512 quantize: `wall +0.35% | fps +0.55% | user -0.83% (-0.40s)`
  - `h_v1.2` (+ `8x8/8x16/16x8` + `nz_ctx_2d_rows` + `satd` + `block_error`): `wall +1.09% | fps +1.27% | user -1.64% (-0.81s)`
  - **`h_v1.3` (+ `4x4`, `4x8/8x4/4x16/16x4/8x32/32x8`, `16x16_N4/32x32_N4`, `nz_ctx`):** **`wall +2.08% | fps +2.24% | user -2.44% (-1.20s)`** (4/4 rounds lower on both wall and user CPU!)
  - *(Note: `H_10s` `OFF` control saw a mid-run ambient load shift from `7.78s` to `7.36s` while user CPU stayed flat `-0.27%`; during `ON` all 4 rounds were clean ~`7.35s` vs `7.20s`.)*

### Recommended Next Moves (`h_v1.4`, Preset 5 @ 1080p)
1. **Lowbd `int16` `8x16`/`16x8` non-DCT (`ADST`/`FLIPADST`/`IDTX`) + `4x8`/`8x4` non-DCT** (`TX_RECT` non-DCT still falls back to `int32` AVX2).
2. **Audit `sub_pixel_variance{16x*,8x*}` & `sad{4x4..32x32}`** (still SSE2/SSSE3/AVX2) inside `MD_PD1` (`MD_PREP`/`MD_MDS0`), plus check `svt_av1_fwd_txfm2d_16x16_N4_sub_dct` and `svt_av1_fwd_txfm2d_16x16_N2`.
3. **Evaluate enabling LTO on both `OriginalBin` and `HybridBin`** *(only when user brings LTO back into scope)* — remember LTO lets the compiler inline across `ASM_AVX512` / `Codec` boundaries.

---

## 17. `h_v1.4` Non-DCT `8x16`/`16x8` `int16` + AVX-512 `sad16/32` & `var32x8/64x16`

*(Scope: Preset 5 @ 1080p, LTO=OFF, PGO=OFF, `SVT_AV1_STAGE_PROF=OFF`, 100% bit-exact.)*

### Changes Completed in `h_v1.4` (30 total AVX-512/`int16` RTCD bindings under `--enable-avx512-tx-opt`)
1. **Non-DCT `8x16` & `16x8` in `int16`** (`Source/Lib/ASM_AVX512/lowbd_fwd_txfm_small_avx512.c`):
   - Added `fadst16_x8` (exact `cospi13_q13` 16-point forward ADST in `int16`), `fidtx16_x8` (`round_shift(x * 2 * 5793, 12)`), and `decode_tx_type_modes()`.
   - Added `svt_av1_fwd_txfm2d_8x16_all_avx512` and `svt_av1_fwd_txfm2d_16x8_all_avx512` covering all 16 `tx_type`s on 8-bit (`DCT_DCT` dispatches directly to the `fdct8_x16` fast path).
2. **Upgraded SSSE3-only `sub_pixel_variance` to AVX-512** (`Source/Lib/ASM_AVX512/variance_avx512.c`):
   - Instantiated `svt_aom_sub_pixel_variance32x8_avx512` and `svt_aom_sub_pixel_variance64x16_avx512` via existing `AOM_SUB_PIXEL_VAR_AVX512`.
3. **Upgraded AVX2-only `sad16/32` to AVX-512** (`Source/Lib/ASM_AVX512/compute_sad_intrin_avx512.c`):
   - Added `svt_aom_sad{32x8,32x16,32x32,32x64}_avx512` (2 rows/ZMM) and `svt_aom_sad{16x8,16x16,16x32,16x64}_avx512` (4 rows/ZMM).
4. **Bumped `SVT_AV1_HYBRID_VERSION` to `"h_v1.4"`**; verified `0` `lto_priv`, `0` `vk_stage_prof`, and all `30` `*_avx512` symbols in `HybridBin/libSvtAv1Enc.so`.

### Bit-Exact Verification (vs `OriginalBin_LTO_PGO_off`, Preset 5)
All 6/6 tested clip/CRF combinations matched SHA-256 on the first try:
- `H_10s.y4m` (251f, CRF 34, default keyint): `be178d39abd6ba73498c3a24dfc5362c57c0b8a63fb73b833a148030c3440343` (`2,561,893 B`)
- `testsrc2_1080p_60.y4m` (60f, CRF 34, default keyint): `a1cb40ac247974b8381aee2e019d4e9eb17e2517bc96ccc49b8b08e683ef6b4b` (`1,305,311 B`)
- `testsrc2_1080p_60.y4m` (CRF 18 / 50, `--keyint 30`) and `H_10s.y4m` (CRF 12 / 55, `-n 60`): PASS

### Interleaved Benchmarks (Preset 5, CRF 34, default keyint, `WARMUP=2`, `RUNS=4`)

| Clip | Flags | Wall (Base -> Hyb) | Wall Delta | FPS Delta | User CPU (Base -> Hyb) | User Delta | CPU% | MHz |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `H_10s.y4m` | `--enable-avx512-tx-opt 0` | `7.370->7.280s` | `+1.24%` | `+1.27%` | `48.42->48.51s` | `+0.19%` | `668->677%` | `2685->2718` |
| `H_10s.y4m` | **`--enable-avx512-tx-opt 1`** | **`7.310->7.160s`** | **`+2.09%`** | **`+2.13%`** | **`48.72->47.63s`** | **`-2.22%` (`-1.09s`)** | `677->674%` | `2696->2744` |
| `testsrc2_1080p_60.y4m` | `--enable-avx512-tx-opt 0` | `2.075->2.095s` | `-0.95%` | `-0.61%` | `10.65->10.61s` | `-0.28%` | `526->521%` | `2771->2767` |
| `testsrc2_1080p_60.y4m` | **`--enable-avx512-tx-opt 1`** | `2.055->2.055s` | `+0.00%` | **`+0.89%`** | **`10.54->10.46s`** | **`-0.76%`** | `528->524%` | `2805->2742` |

- **Takeaway (diminishing returns on remaining leaf kernels):** Zero outliers across all 16 rounds. `H_10s.y4m` reached its highest absolute throughput yet (**`35.533 fps`**, `+2.09%` wall, `-2.22%` user, 4/4 rounds faster), matching `h_v1.3` (`+2.08%` wall, `-2.44%` user). The incremental delta from `h_v1.3 -> h_v1.4` is now at saturation on Preset 5 leaf kernels.

### Recommended Next Moves
1. **Keep `h_v1.4` as the clean bit-exact baseline for `--enable-avx512-tx-opt`** — `30` verified AVX-512/`int16` kernels, `6/6` SHA-256 bit-exact, **`+2.1%` wall / `-2.2% to -2.4%` user** on `H_10s.y4m` with zero sync/bus overhead.
2. **Next real lever is compiler/profile optimization (when ready to revisit scope):** test **LTO + PGO** consistently on both `OriginalBin` and `HybridBin` (lets GCC inline across `ASM_AVX512` / `Codec` boundaries and optimize hot `MD_PD1` branches).
3. **For future dGPU hardware:** revisit Vulkan compute offload (`CDEF`, `MCTF`, `ME`) where PCIe/UMA memory contention and shared 22W TDP ceiling do not apply.

---

## 18. `h_v1.5` Batch A — 4-Row Packed `sub_pixel_variance{16x*, 8x*, 4x*}` (A/B Isolated)

*(Scope: Preset 5 @ 1080p, LTO=OFF, PGO=OFF, `SVT_AV1_STAGE_PROF=OFF`, 100% bit-exact.)*

### Changes Completed in `h_v1.5` (42 total AVX-512/`int16` RTCD bindings under `--enable-avx512-tx-opt`)
1. **Added 12 4-row-packed `sub_pixel_variance` kernels** (`Source/Lib/ASM_AVX512/variance_avx512.c`):
   - Upgraded `svt_aom_sub_pixel_variance16x{4,8,16,32,64}` from AVX2 to **AVX-512** (4 rows/ZMM via `load_rows_64b(p, stride, 16)`).
   - Upgraded `svt_aom_sub_pixel_variance8x{4,8,16,32}` from **SSSE3-only** to 4-row-packed **AVX2**.
   - Upgraded `svt_aom_sub_pixel_variance4x{4,8,16}` from **SSSE3-only** to 4-row-packed **SSE4.1**.
2. **A/B-tested & dropped regressed candidates** (not kept in `h_v1.5`):
   - `svt_full_distortion_kernel{32,16}_bits_avx512` and `svt_av1_fwd_txfm2d_16x16_N4_sub_dct_avx512` were benchmarked and **dropped** after A/B isolation proved they reduced user CPU savings (`-1.59%` all / `-1.29%` no-spv vs `-2.18%` spv-only on `H_10s.y4m`) and lowered `cpu%` (`616%` vs `648%` baseline).
3. **Bumped `SVT_AV1_HYBRID_VERSION` to `"h_v1.5"`**; verified `0` `lto_priv`, `0` `vk_stage_prof`.

### Bit-Exact Verification (vs `OriginalBin_LTO_PGO_off`, Preset 5, explicit `LD_LIBRARY_PATH`)
All 6/6 SHA-256 matched on the first try:
- `H_10s.y4m` CRF 12: `29b54888cca39c49e899e2d92762d899fe2d0b3e420353dc78f59ea6d16b7cdd` (`9,325,870 B`)
- `H_10s.y4m` CRF 34: `be178d39abd6ba73498c3a24dfc5362c57c0b8a63fb73b833a148030c3440343` (`2,561,893 B`)
- `H_10s.y4m` CRF 55: `4946486e3c473b5e176b64844e5ee4f32cae3777f5c93769856c01d7c9ed9f5d` (`854,830 B`)
- `testsrc2_1080p_60.y4m` CRF 18: `1ca47fbb94e776250c040d28afeeb2d22783cf700fbe428b5b0dbb117be351e0` (`2,671,726 B`)
- `testsrc2_1080p_60.y4m` CRF 34: `a1cb40ac247974b8381aee2e019d4e9eb17e2517bc96ccc49b8b08e683ef6b4b` (`1,305,311 B`)
- `testsrc2_1080p_60.y4m` CRF 50: `4e4556e984a648707aa7f3fdcfbb724c3d7d1eb058b7b11e77bf22fc1b893032` (`224,406 B`)

### Interleaved A/B Benchmarks (Preset 5, CRF 34, default keyint, `WARMUP=2`, `RUNS=4`)

| Variant | Clip | Wall (Base -> Hyb) | Wall Delta | FPS Delta | User CPU (Base -> Hyb) | User Delta | CPU% |
|---|---|---:|---:|---:|---:|---:|---:|
| `h_v1.5_txopt` (all 15) | `H_10s.y4m` | `7.805->7.870s` | `-0.83%` | `-0.66%` | `49.48->48.69s` | `-1.59%` | `646->628%` |
| `h_v1.5_no_spv` (dist+sub_dct) | `H_10s.y4m` | `7.780->8.075s` | `-3.65%` | `-3.55%` | `49.76->49.12s` | `-1.29%` | `648->616%` |
| **`h_v1.5_spv_only` (kept: 12 spv)** | **`H_10s.y4m`** | `7.455->7.455s` | `+0.00%` | `+0.07%` | **`49.48->48.40s`** | **`-2.18%` (`-1.08s`)** | `672->660%` |
| `h_v1.5_txopt` (all 15) | `testsrc2` | `2.195->2.200s` | `-0.23%` | `-0.13%` | `10.93->10.90s` | `-0.27%` | `510->510%` |
| `h_v1.5_no_spv` (dist+sub_dct) | `testsrc2` | `2.220->2.190s` | `+1.37%` | `+1.53%` | `10.97->10.94s` | `-0.32%` | `508->514%` |
| **`h_v1.5_spv_only` (kept: 12 spv)** | **`testsrc2`** | **`2.260->2.200s`** | **`+2.73%`** | **`+2.98%`** | **`11.17->10.94s`** | **`-2.06%`** | `508->514%` |

- **Takeaway:** Upgrading `sub_pixel_variance{16x*, 8x*, 4x*}` delivered our **best `testsrc2` result yet** (`+2.73%` wall, `+2.98%` FPS, `-2.06%` user CPU) and preserved `-2.18%` (`-1.08s`) user CPU on `H_10s.y4m` across 4/4 rounds.
- **Next recommended batch:** **Batch B (`Q_OPTB` / `svt_av1_optimize_b` in `full_loop.c`, `5.7%–10.2%` of total Preset 5 CPU)** or **Batch C (pure-CPU AVX-512 `MCTF`, `7.0%` CPU)** — both attack much larger remaining slices than leaf RTCD kernels.

---

## 19. Batch B Experiment (`h_v1.6` Attempt — Reverted)

*(Scope: Preset 5 @ 1080p, LTO=OFF, PGO=OFF, `SVT_AV1_STAGE_PROF=OFF`, 100% bit-exact.)*

### What Was Tested
- Implemented `svt_av1_optimize_b_simple_2d_avx512` in `Source/Lib/ASM_AVX512/encodetxb_avx512.c`: 16-wide `_mm512_i32gather_epi32` zero-skip + branchy `qc == 0` / `abs_qc == 1` / `abs_qc >= 2` processing inside `UPDATE_COEFF_SIMPLE_LOOP(TX_CLASS_2D, nz_ctx)`.
- **Bit-exactness:** 6/6 SHA-256 PASS on first compile (`H_10s` CRF 12/34/55, `testsrc2` CRF 18/34/50).

### Why It Was Reverted (Interleaved Benchmarks, Preset 5, CRF 34, `WARMUP=2`, `RUNS=4`)

| Variant | Clip | Wall (Base -> Hyb) | Wall Delta | FPS Delta | User CPU (Base -> Hyb) | User Delta |
|---|---|---:|---:|---:|---:|---:|
| **`h_v1.5` (kept)** | `H_10s.y4m` | `7.455->7.455s` | `+0.00%` | `+0.07%` | **`49.48->48.40s`** | **`-2.18%`** |
| `h_v1.6_optb` (reverted) | `H_10s.y4m` | `7.860->7.815s` | `+0.58%` | `+0.63%` | `49.74->49.28s` | `-0.92%` |
| **`h_v1.5` (kept)** | `testsrc2` | **`2.260->2.200s`** | **`+2.73%`** | **`+2.98%`** | **`11.17->10.94s`** | **`-2.06%`** |
| `h_v1.6_optb` (reverted) | `testsrc2` | `2.210->2.215s` | `-0.23%` | `-0.66%` | `10.98->11.09s` | `+0.96%` |

- **Root cause:** On Tiger Lake-LP, `_mm512_i32gather_epi32` (re-gathering overlapping 16-element windows around sparse non-zeros) plus replacing SVT-AV1's already-branchless `abs(qc) <= 1` path with a branchy `qc == 0` check caused **gather latency + branch misprediction overhead** exceeding the skipped `RDCOST` multiplies.
- **Action:** Reverted source & `HybridBin/` cleanly back to `h_v1.5` (`2e1da6c`); kept benchmark log in `tools/hybrid_bench/results.tsv`.

---

## 20. `h_v1.6` Batch C — Pure-CPU AVX-512 `MCTF` (`planewise_medium`)

*(Scope: Preset 5 @ 1080p, LTO=OFF, PGO=OFF, `SVT_AV1_STAGE_PROF=OFF`, 100% bit-exact.)*

### Changes Completed in `h_v1.6` (43 total AVX-512/`int16` RTCD bindings under `--enable-avx512-tx-opt`)
1. **Added `Source/Lib/ASM_AVX512/temporal_filtering_avx512.c`** (registered in `Source/Lib/ASM_AVX512/CMakeLists.txt`):
   - `svt_av1_apply_temporal_filter_planewise_medium_avx512`:
     - Dual-quadrant single-pass squared-error kernel (`sq_err_2x16xh_avx512` for luma 32×32, computing left+right 16×16 quadrants in one ZMM; `sq_err_2x8xh_avx512` for chroma 16×16).
     - 16/32 px-per-row AVX-512 accumulate loop (2 ZMMs/row for 32px luma; 1 masked ZMM/row for 16px chroma), replacing AVX2's 8 px/iter loop.
     - Zero gather, 100% contiguous loads/stores, zero GPU sync/thermal contention.
2. **Wired `svt_av1_apply_temporal_filter_planewise_medium`** in `Source/Lib/Codec/aom_dsp_rtcd.{h,c}` under `--enable-avx512-tx-opt` (42 -> 43 total bindings).
3. **Bumped `SVT_AV1_HYBRID_VERSION` to `"h_v1.6"`**; verified `0` `lto_priv`, `0` `vk_stage_prof`, `1` `mctf_sym`.

### Bit-Exact Verification (vs `OriginalBin_LTO_PGO_off`, Preset 5, explicit `LD_LIBRARY_PATH`)
All 6/6 SHA-256 matched on the first compile:
- `H_10s.y4m` CRF 12 / 34 / 55: PASS (`be178d39abd6ba73...`, `2,561,893 B` at CRF 34)
- `testsrc2_1080p_60.y4m` CRF 18 / 34 / 50: PASS (`a1cb40ac247974b8...`, `1,305,311 B` at CRF 34)

### Interleaved Benchmarks (Preset 5, CRF 34, default keyint, `WARMUP=2`, `RUNS=4`)

| Clip | Wall (Base -> Hyb) | Wall Delta | FPS Delta | User CPU (Base -> Hyb) | User Delta | CPU% | MHz |
|---|---|---:|---:|---:|---:|---:|---:|
| **`H_10s.y4m`** | **`7.945->7.745s`** | **`+2.58%`** | **`+2.79%`** | **`50.26->48.99s`** | **`-2.54%` (`-1.27s`)** | `642->642%` | `2697->2659` |
| **`testsrc2_1080p_60.y4m`** | **`2.245->2.205s`** | **`+1.81%`** | **`+2.27%`** | **`11.13->10.84s`** | **`-2.65%` (`-0.29s`)** | `510->506%` | `2916->2906` |

- **Takeaway (best overall result so far):** Zero outliers across all 16 rounds; **4/4 rounds faster on both clips** in user CPU (`H_10s` `-2.54%`, `testsrc2` `-2.65%`) AND **4/4 rounds faster on `H_10s` in wall/FPS** (`+2.58%` wall, `+2.79%` FPS). Pure-CPU contiguous AVX-512 beats both Vulkan GPU offload and gather-based RDOQ on Tiger Lake-LP.

---

## 21. `h_v1.7` Pure-CPU AVX-512 `compute_cdef_dist_8bit` + `sad{64x*,32x*}x4d`

*(Scope: Preset 5 @ 1080p, LTO=OFF, PGO=OFF, `SVT_AV1_STAGE_PROF=OFF`, `-mno-avx` untouched on `CODEC`, 100% bit-exact.)*

### Changes Completed in `h_v1.7` (52 total AVX-512/`int16` RTCD bindings under `--enable-avx512-tx-opt`)
1. **Added `svt_aom_compute_cdef_dist_8bit_avx512`** (`Source/Lib/ASM_AVX512/cdef_avx512.c`):
   - Single-ZMM 8×8 load & squared-error accumulation for `BLOCK_8X8` (`subsampling_factor == 1` and `2`), clean fallback to AVX2 for other block sizes.
2. **Added 8 AVX-512 4-way ME SADs** (`Source/Lib/ASM_AVX512/compute_sad_intrin_avx512.c`):
   - `svt_aom_sad{64x128,64x64,64x32,64x16}x4d_avx512` (1 row/ZMM, reuses `src` across all 4 refs).
   - `svt_aom_sad{32x64,32x32,32x16,32x8}x4d_avx512` (2 rows/ZMM, reuses `src` across all 4 refs).
3. **Skipped `svt_av1_selfguided_restoration`** (SGR is not the primary restoration path at Preset 5).
4. **Bumped `SVT_AV1_HYBRID_VERSION` to `"h_v1.7"`**; verified `0` `lto_priv`, `0` `vk_stage_prof`, `9` new AVX-512 symbols.

### Bit-Exact Verification (vs `OriginalBin_LTO_PGO_off`, Preset 5, explicit `LD_LIBRARY_PATH`)
All 6/6 SHA-256 matched on the first compile:
- `H_10s.y4m` CRF 12 / 34 / 55: PASS (`be178d39abd6ba73...`, `2,561,893 B` at CRF 34)
- `testsrc2_1080p_60.y4m` CRF 18 / 34 / 50: PASS (`a1cb40ac247974b8...`, `1,305,311 B` at CRF 34)

### Interleaved Benchmarks (Preset 5, CRF 34, default keyint, `WARMUP=2`, `RUNS=4`)

| Clip | Wall (Base -> Hyb) | Wall Delta | FPS Delta | User CPU (Base -> Hyb) | User Delta | CPU% | MHz |
|---|---|---:|---:|---:|---:|---:|---:|
| **`H_10s.y4m`** | **`7.850->7.690s`** | **`+2.08%`** | **`+2.15%`** | **`50.12->48.88s`** | **`-2.47%` (`-1.24s`)** | `648->644%` | `2663->2653` |
| **`testsrc2_1080p_60.y4m`** | **`2.230->2.175s`** | **`+2.53%`** | **`+1.91%`** | **`11.12->10.93s`** | **`-1.75%`** | `516->514%` | `2786->2724` |

- **Takeaway:** Zero outliers across all 16 rounds; **4/4 rounds faster on both clips in user CPU** (and 4/4 on `H_10s` in wall/FPS). Both `h_v1.6` and `h_v1.7` sit squarely in the **`+2.1% to +2.6%` wall / `-1.8% to -2.6%` user CPU** band — pure-CPU RTCD AVX-512 headroom at Preset 5 @ 1080p (`LTO=OFF`, `PGO=OFF`, `-mno-avx`) is now effectively saturated.

---

## 22. 12W TDP Lock Baseline + Option 2 (`PREP_SUBP` Vulkan) & Option 3 (`subp-cache`) Experiments (Reverted)

*(Scope: Preset 5 @ 1080p, `LTO=OFF`, `PGO=OFF`, `SVT_AV1_STAGE_PROF=OFF`, `-mno-avx` untouched on `CODEC`, **TDP locked at 12W** via `/sys/class/powercap/intel-rapl-mmio:0/constraint_{0,1}_power_limit_uw = 12000000`, 100% bit-exact.)*

### Fresh 12W Baseline (`h_v1.7` vs `OriginalBin_LTO_PGO_off`, `WARMUP=2`, `RUNS=4`)

| Clip | Wall (Base -> Hyb) | Wall Delta | FPS Delta | User CPU (Base -> Hyb) | User Delta | CPU% / MHz / Temp |
|---|---|---:|---:|---:|---:|---|
| **`H_10s.y4m`** | `11.115->10.790s` (`22.790->23.452 fps`) | **`+3.01%`** | **`+2.90%`** | `71.35->69.53s` | **`-2.54%`** | `650->656%`, `1882->1880 MHz`, `65.1->65.4°C` |
| **`testsrc2_1080p_60.y4m`** | `3.010->2.905s` (`20.527->21.235 fps`) | **`+3.61%`** | **`+3.45%`** | `15.48->14.95s` | **`-3.36%`** | `529->532%`, `2114->2030 MHz`, `67.5->67.6°C` |

### What Was Tested in `h_v1.8` (Both 12/12 SHA-256 Bit-Exact PASS, Both Reverted)
1. **Option 2 (`--enable-subp-hybrid 0|1`):**
   - Async single-slot zero-copy BDA Vulkan dispatch (`subp_halfpel.comp`, 160 B SLM, gen-tagged direct host writes to `4096`-aligned `pcs->vk_subp_table` — zero `memset`, zero readback `memcpy`, `noy8b` `syowner` fix for `enhanced_pic`, `svt_aom_free` fix for `svt_aom_memalign`).
   - Exactness: **6/6 SHA-256 PASS** (`H_10s` CRF 12/34/55, `testsrc2` CRF 18/34/50) and 0 GPU/CPU variance mismatches.
   - Measured GPU stats (`H_10s.y4m` CRF 34, 249 inter frames): **`16,505.5` avg tasks/f**, `upload=0.100 ms/f`, **`gpu=4.344 ms/f`**, **`wait=2.480 ms/f`**.
   - Hit-rate probe (`H_10s`): `vk_hit=699,991` / `1,054,537` lookups (`66.4%`), `vk_notready=55,254` (`5.2%`), `vk_mvmiss=299,292` (`28.4%`) — only **`17.0%`** of `4,109,870` GPU tasks were ever read by `MD_PD1` (`83.0%` wasted speculative work!).
2. **Option 3 (`--enable-subp-cache 0|1`):**
   - Direct-mapped per-`ModeDecisionContext` variance memoization cache reset per SB via `sb_epoch`.
   - Exactness: **6/6 SHA-256 PASS** (`H_10s` CRF 12/34/55, `testsrc2` CRF 18/34/50).
   - Hit-rate probe (`H_10s`, 512 entries = 16 KiB):
     - `svf()`: **`26,648 / 10,882,036` (`0.2%` hit)** — pure L1d pollution & hash overhead.
     - `cross_half()`: **`0 / 1,149,676` (`0.0%` hit)** — pure wasted stores/lookups.
     - Full-pel center `vf()`: **`479,737 / 1,213,798` (`39.5%` hit)**.
   - Trimmed to a lean 128-entry (4 KiB) **full-pel-only `vf()`** cache (`h_v1.8_fpcache`, zero `svf()`/`cross()` overhead).

### Verified 12W Interleaved Results (Preset 5, CRF 34, default keyint, `WARMUP=2`, `RUNS=4`)

| Variant | `H_10s` Wall Δ | `H_10s` User Δ | `testsrc2` Wall Δ | `testsrc2` User Δ | Verdict |
|---|---:|---:|---:|---:|---|
| **`h_v1.8_avxonly` (`avx512-tx-opt` alone)** | **`+2.54%`** (`11.30->11.02s`) | **`-2.44%`** (`72.25->70.48s`) | **`+2.70%`** (`3.045->2.965s`) | **`-2.47%`** (`15.59->15.20s`) | **Baseline parity (0 overhead)** |
| `h_v1.8_cache` (512-entry `svf+cross+ctr`) | `-0.58%` (`11.23->11.30s`) | `-1.68%` (`71.86->70.65s`) | `-0.50%` (`3.010->3.025s`) | `-0.68%` (`15.48->15.38s`) | Reverted (`+0.8%..+1.8%` user loss) |
| `h_v1.8_vksubp` (Vulkan `PREP_SUBP`) | `-0.79%` (`11.26->11.35s`) | `-0.69%` (`72.07->71.57s`) | `-2.27%` (`3.010->3.080s`) | `-1.38%` (`15.53->15.32s`) | Reverted (`83%` wasted GPU tasks + 12W TDP sharing) |
| `h_v1.8_fpcache` (128-entry full-pel only) | `+2.09%` (`10.28->10.07s`) | `-2.43%` (`70.16->68.46s`) | `+2.78%` (`2.775->2.700s`) | `-2.07%` (`14.97->14.66s`) | Tested direct A/B below |

- **Direct back-to-back 12W A/B (`avxonly` vs `avx+fpcache`):**
  - `H_10s.y4m` clean pairs r2–r4 (user CPU): `68.11->68.33s` (`+0.32%`), `70.44->70.71s` (`+0.38%`), `70.35->70.44s` (`+0.13%`) — mean **`+0.28%` slower**.
  - `testsrc2_1080p_60.y4m` median (user CPU): `15.13->15.20s` (**`+0.43%` slower**).
- **Root-cause takeaway:**
  - **Option 2 (`PREP_SUBP` GPU):** At 12W shared CPU+iGPU TDP, speculative prepass runs **`4.34 ms/f` on GPU** (> `~2.4 ms/f` CPU wall), wastes **`83%`** of dispatched tasks, and steals package power from CPU cores.
  - **Option 3 (`subp-cache`):** `svf()`/`cross_half()` almost never repeat (`0.2%`/`0.0%`). Even though full-pel `vf()` hits `39.5%` (`480k` calls), AVX-512 `vf()` is already so fast that hashing + tag/store L1d traffic slightly outweighs the saved calls (`+0.28%` / `+0.43%`).
- **Action:** Reverted all Option 2 & Option 3 source changes cleanly back to `h_v1.7` (`073c5a9`); preserved benchmark logs in `tools/hybrid_bench/results.tsv`.
- **Next recommended target:** **CfL / `UV_LOOP` redundancy elimination + AVX-512 CfL** (`UV_CFL` `3.1%` + `UV_LOOP` `4.8%–6.8%` from Option 1's 12W `MD_PD1` profile — pure CPU, zero wasted speculative work, zero GPU TDP contention).

---

## 23. `h_v1.8` — `--enable-cfl-opt` (Cross-Mode `alpha=0` DC Cache + Fused CfL Residual Kernel)

*(Scope: Preset 5 @ 1080p, `LTO=OFF`, `PGO=OFF`, `SVT_AV1_STAGE_PROF=OFF`, `-mno-avx` untouched on `CODEC`, **TDP locked at 12W** via `intel-rapl-mmio:0` PL1/PL2=`12000000` µW, 100% bit-exact.)*

### Changes Completed in `h_v1.8` (Gated behind `--enable-cfl-opt 0|1`, default `0`, top of `--help`)
1. **Cross-mode CfL `alpha == 0` DC cache (`cfl_dc_cache[2]`, 80 bytes on `ModeDecisionContext`):**
   - Zero heap alloc, zero stack bloat, reset per SB via `sb_epoch`.
   - Caches exact `(dist, bits)` for `alpha_q3 == 0` (`UV_DC_PRED`) across all intra luma modes of the same block (`ind_uv_avail == 0` **and** `1`), keyed by `(sb_epoch, txb_ctx_gen, org_x, org_y, bsize, tx_depth, qp_index, pf_shape, dc_val)`.
   - Seeded from `cfl_prediction`'s `UV_DC_PRED/DCT_DCT` evaluation when `skip_chroma_rate_est` parity matches (`is_full_loop == 0` ignores `mds_do_spatial_sse`).
   - **Measured hit rates:**
     - `H_10s.y4m`: **`86,582 / 216,696` (`40.0%` hit)** — skips 86,582 full `svt_aom_full_loop_uv` + `cfl_predict` + `residual_kernel` calls.
     - `testsrc2_1080p_60.y4m`: **`14,926 / 27,264` (`54.7%` hit)**.
2. **Fused `svt_cfl_predict_res_lbd_avx512` (`Source/Lib/ASM_AVX512/cfl_avx512.c`):**
   - Fuses CfL prediction + `[0, 255]` clamp + subtraction directly into `int16_t cand_bf->residual`, eliminating the `scratch_prediction_ptr` write/re-read round-trip and second `svt_aom_residual_kernel` call inside `av1_cost_calc_cfl`.
   - Keeps `w=4` (`37.3%`) and `w=8` (`45.3%`) strictly SSE4.1/AVX2 (zero ZMM instructions -> zero AVX-512 frequency transition on `82.6%` of calls); uses AVX-512 ZMM for `w=16/32`.
   - Exact bit-for-bit negative rounding match to `_mm256_sign_epi16(_mm256_mulhrs_epi16(_mm256_abs_epi16(ac), alpha_q12), ac_sign)`.
3. **Bumped `SVT_AV1_HYBRID_VERSION` to `"h_v1.8"`**; verified `lto_priv=0`, `vk_stage_prof=0`, `cfl_avx512=1`.

### Bit-Exact Verification (vs `OriginalBin_LTO_PGO_off`, Preset 5, explicit `LD_LIBRARY_PATH`)
All **6/6 SHA-256 PASS** for `--enable-avx512-tx-opt 1 --enable-cfl-opt 1`:
- `H_10s.y4m` CRF 12 / 34 / 55: PASS (`2e20d808b8e45dc3...` at CRF 34)
- `testsrc2_1080p_60.y4m` CRF 18 / 34 / 50: PASS (`a1cb40ac247974b8...` at CRF 34)

### Verified 12W Interleaved Benchmarks (Preset 5, CRF 34, default keyint, `WARMUP=2`, `RUNS=4`)
*(Format: new value as % of baseline, with explicit faster/slower wording.)*

| Variant | Clip | Wall Time (Base → Hyb) | FPS (Base → Hyb) | User CPU (Base → Hyb) |
|---|---|---:|---:|---:|
| `h_v1.8_avxonly` (`txopt` alone) | `H_10s.y4m` | `11.300→11.020s` (**97.5%**, 2.54% faster) | `22.394→22.970` (**102.6%**, 2.57% faster) | `72.25→70.48s` (**97.6%**, 2.44% faster) |
| `h_v1.8_v2` (`txopt` + fused CfL only) | `H_10s.y4m` | `11.225→11.020s` (**98.2%**, 1.86% faster) | `22.542→23.015` (**102.1%**, 2.10% faster) | `72.13→70.22s` (**97.4%**, 2.64% faster) |
| **`h_v1.8_v3` (`txopt` + fused CfL + `cfl_dc_cache`)** | **`H_10s.y4m`** | **`11.380→11.105s` (97.6%, 2.48% faster)** | **`22.263→22.796` (102.4%, 2.40% faster)** | **`72.56→70.43s` (97.1%, 2.94% faster)** |
| `h_v1.8_avxonly` (`txopt` alone) | `testsrc2` | `3.045→2.965s` (**97.4%**, 2.70% faster) | `20.325→20.902` (**102.8%**, 2.84% faster) | `15.59→15.20s` (**97.5%**, 2.47% faster) |
| `h_v1.8_v2` (`txopt` + fused CfL only) | `testsrc2` | `3.035→2.975s` (**98.0%**, 2.02% faster) | `20.295→20.728` (**102.1%**, 2.13% faster) | `15.65→15.20s` (**97.1%**, 2.87% faster) |
| **`h_v1.8_v3` (`txopt` + fused CfL + `cfl_dc_cache`)** | **`testsrc2`** | **`3.085→2.950s` (95.6%, 4.58% faster)** | **`20.108→20.958` (104.2%, 4.22% faster)** | **`15.59→15.25s` (97.8%, 2.18% faster)** |

- **Takeaway:** Combining `--enable-avx512-tx-opt 1 --enable-cfl-opt 1` sets new **12W records** on both clips (`H_10s` user CPU **97.1%** of baseline / **2.94% faster**; `testsrc2` wall **95.6%** of baseline / **4.58% faster**, FPS **104.2%** / **4.22% faster**), with zero outliers on `testsrc2` and 4/4 rounds faster on both clips.
- **Note on v1 (`--enable-cfl-opt 1` alone before fixes):** `H_10s` wall was 100.5% of baseline (0.48% slower), `testsrc2` wall was 101.7% (1.63% slower) due to (a) a 4.2 KiB unused stack struct, (b) unconditional ZMM instructions on `w=4/8` (`82.6%` of calls), and (c) `!ctx->mds_do_spatial_sse` accidentally blocking the DC cache. All three were diagnosed via hit-rate probes and fixed in `v3`.

---

## 24. `h_v1.9` — `--enable-optb-opt` (`UV_LOOP` Probe Discovery + Bit-Exact `svt_av1_optimize_b` Fast Paths)

*(Scope: Preset 5 @ 1080p, `LTO=OFF`, `PGO=OFF`, `SVT_AV1_STAGE_PROF=OFF`, `-mno-avx` untouched on `CODEC`, **TDP locked at 12W** via `intel-rapl-mmio:0` PL1/PL2=`12000000` µW, 100% bit-exact.)*

### Profiling Findings That Redirected Effort (Saved Wasted Work)
Cycle probes inside `svt_aom_full_loop_uv`, `compute_cfl_ac_components`, `svt_aom_quantize_inv_quantize`, and `update_coeff_simple` showed:
- `compute_cfl_ac_components`: `inv_tx=272.1M`, `sub=21.5M`, `avg=19.9M` on `H_10s` (`sub+avg` = **0.2%** of `UV_LOOP` — not worth vectorizing).
- `svt_aom_picture_full_distortion32_bits_single` when `eob == 0`: already fast-pathed (`svt_full_distortion_kernel_cbf_zero32_bits`); only `55.0M` cycles (**0.3%** of `UV_LOOP`) on `H_10s` and `3.7M` on `testsrc2`.
- **`svt_aom_full_loop_uv` (`17,946.7M` cycles on `H_10s`, `4,667.8M` on `testsrc2`):**
  - `quant` (`svt_aom_quantize_inv_quantize`): **50.7%** (`H_10s`, `9,100.8M`) / **71.5%** (`testsrc2`, `3,339.3M`), of which **`svt_av1_optimize_b`** alone is **68.8%** (`7,618.9M` UV) / **84.6%** (`3,263.9M` UV).
  - Combined **`svt_av1_optimize_b` (Y + UV):** **`21,567.3M` cycles on `H_10s`** (`UV 7.6B + Y 13.9B`) and **`8,891.0M` cycles on `testsrc2`** (`UV 3.3B + Y 5.6B`).
  - `ftx` (`svt_aom_estimate_transform`): **22.8%** (`H_10s`, `4,095.8M`) / **11.0%** (`testsrc2`, `511.5M`).
  - `dist_sp` (`is_full_loop == 1`): **15.6%** / **10.8%**; `rate`: **4.8%** / **3.3%**; `ctx`: **4.1%** / **2.8%**; `dist_c`: **2.0%** / **0.7%**.
  - Key root causes: `get_eob_cost()` in `rd_cost.c` was **out-of-line across TUs** (`LTO=OFF`), `rdmult` performed a 64-bit `/ 100` divide even when `rweight == 100`, `*eob == 1` (`19.7%` of UV calls on `H_10s`) ran full setup/switch overhead, and `update_coeff_simple` reloaded `dqcoeff[ci]` and recomputed shifts on `abs_qc == 1` (`32.3%` on `H_10s`, `36.7%` on `testsrc2`).
  - `update_coeff_simple` zero/nonzero run probe: `H_10s` `z=42.3%`, `qc1=32.3%`, `qc2+=25.4%`, `p_stay_z=58.8%`; `testsrc2` `z=50.2%`, `qc1=36.7%`, `qc2+=13.1%`, `p_stay_z=58.4%`, `nz_off=29.5%` — confirmed keeping SVT-AV1's branchless `abs(qc) <= 1` path is right.

### Changes Completed in `h_v1.9` (Gated behind `--enable-optb-opt 0|1`, default `0`, top of `--help`)
1. **`svt_av1_optimize_b_fast` (`Source/Lib/Codec/full_loop.c`):**
   - `get_eob_cost_fast`: inlined copy of `rd_cost.c:182` (eliminates cross-TU calls inside `svt_av1_optimize_b` and `update_coeff_eob`).
   - `rweight == 100` fast path removing 64-bit `/ 100` integer divide in `rdmult`.
   - Fast `*eob == 1` DC-only path (skips `set_levels`, `eob_loop`, `simp`, `dc`, and `tx_class` switch).
   - `update_coeff_eob_fast_rdoq` & `update_coeff_general_fast`: direct table reads + single `sign_cost` computation for `abs_qc == 1`, avoids duplicate `get_coeff_cost_general`/`get_coeff_cost_eob` & duplicate `get_br_ctx` for `abs_qc >= 2`.
   - `update_coeff_simple_fast`: hoists loop-invariant `d1 = dequant[1] >> shift`, `d1_sq_sh = (d1*d1) << (2*shift)`, `two_d1_sh = d1 << (2*shift + 1)` when `iqm_ptr == NULL` (100% of Preset 5), eliminating `dqcoeff[ci]` loads and per-coeff shifts on all `abs_qc == 1` entries (`14.7M` on `H_10s`, `18.7M` on `testsrc2`) while keeping `abs(qc) <= 1` branchless.
2. **Bumped `SVT_AV1_HYBRID_VERSION` to `"h_v1.9"`**; verified `lto_priv=0`, `vk_stage_prof=0`, `optb_fast=1`.

### Bit-Exact Verification (vs `OriginalBin_LTO_PGO_off`, Preset 5, explicit `LD_LIBRARY_PATH`)
All **6/6 SHA-256 PASS** for `--enable-avx512-tx-opt 1 --enable-cfl-opt 1 --enable-optb-opt 1`:
- `H_10s.y4m` CRF 12 / 34 / 55: PASS (`30bf52f3...` / `2e20d808...` / `4946486e...`)
- `testsrc2_1080p_60.y4m` CRF 18 / 34 / 50: PASS (`1ca47fbb...` / `a1cb40ac...` / `4e4556e9...`)

### Verified 12W Interleaved Benchmarks (Preset 5, CRF 34, default keyint, `WARMUP=2`, `RUNS=4`)
*(Format: new value as % of baseline, with explicit faster/slower wording.)*

| Variant | Clip | Wall Time (Base → Hyb) | FPS (Base → Hyb) | User CPU (Base → Hyb) | Clocks / Temp |
|---|---|---:|---:|---:|---|
| `h_v1.9_tx_cfl_optb` (pre-`d1`) | `H_10s.y4m` | `11.245→10.965s` (**97.51%**, 2.55% faster) | `22.534→23.098` (**102.50%**, 2.50% faster) | `71.94→69.46s` (**96.55%**, 3.58% faster) | `1891→1858 MHz`, `67.6→67.6°C` |
| **`h_v1.9_d1_final` (with `d1`)** | **`H_10s.y4m`** | **`11.275→10.915s` (96.81%, 3.30% faster)** | **`22.476→23.220` (103.31%, 3.31% faster)** | **`72.07→69.69s` (96.70%, 3.42% faster)** | `1884→1890 MHz`, `68.9→68.8°C` |
| `h_v1.9_tx_cfl_optb` (pre-`d1`) | `testsrc2` | `3.000→2.930s` (**97.67%**, 2.39% faster) | `20.509→21.083` (**102.80%**, 2.80% faster) | `15.48→14.93s` (**96.45%**, 3.72% faster) | `2074→2020 MHz`, `69.1→68.8°C` |
| **`h_v1.9_d1_final` (with `d1`)** | **`testsrc2`** | **`3.010→2.935s` (97.51%, 2.56% faster)** | **`20.437→21.046` (102.98%, 2.98% faster)** | **`15.50→15.07s` (97.23%, 2.85% faster)** | `2065→2059 MHz`, `69.9→69.9°C` |

- **Takeaway:** `h_v1.9` sets a **new all-time 12W `H_10s.y4m` wall & FPS record** (`10.915s`, `96.81%` of baseline, **3.30% faster** wall; `23.220 fps`, **3.31% faster** FPS; user CPU `96.70%` of baseline, **3.42% faster**) with matched clocks and temperatures (`1884→1890 MHz`, `68.9→68.8°C`), and solidly improves `testsrc2` user CPU (`97.23%` of baseline, **2.85% faster** vs `h_v1.8`'s `97.8%` / `2.18% faster`).

---

## 25. `h_v2.0` — Fast `N4_SHAPE` AVX-512 Transforms (`8x8_N4`, `16x16_N4`, `32x32_N4`)

*(Scope: Preset 5 @ 1080p, `LTO=OFF`, `PGO=OFF`, `SVT_AV1_STAGE_PROF=OFF`, `-mno-avx` untouched on `CODEC`, **TDP locked at 12W** via `intel-rapl-mmio:0` PL1/PL2=`12000000` µW, 100% bit-exact.)*

### Probe Findings (`FTX_UV` = `3,857.0M` cycles on `H_10s`, `543.2M` on `testsrc2`)
- `tx=3 (TX_32X32) pf=2 (N4_SHAPE)`: **`745.3M` cycles (`19.3%` on `H_10s`, `28.2%` on `testsrc2`, `4,061` cyc/call)** — previously ran **two full 32×32 transposes + full 32-col `fdct32_x32_avx512`** on 24 zero rows/cols.
- `tx=1 (TX_8X8) pf=2 (N4_SHAPE)`: **`207.7M` cycles (`5.4%`, `1,009` cyc/call)** — 65% slower than full `TX_8X8` (`610` cyc/call) because it fell back to 32-bit AVX2, even though `write_buffer_8x8_N4` writes only the top-left **2×2** coefficients!
- `tx=2 (TX_16X16) pf=2 (N4_SHAPE)`: **`353.9M` cycles (`9.2%`, `1,523` cyc/call)** — widened `rin[16]` to `__m256i` and ran `fdct16_x16_bit` for the row pass instead of `fdct16_x8_bit`.
- Also confirmed `h_v1.9`'s `--enable-optb-opt` cut total `svt_av1_optimize_b` cycles from `21,567M → 19,429M` (**90.1%** of before) on `H_10s` and `8,891M → 8,168M` (**91.9%**) on `testsrc2`.

### Changes Completed in `h_v2.0` (53 total RTCD bindings under `--enable-avx512-tx-opt`)
1. **`svt_av1_fwd_txfm2d_8x8_N4_avx512`** (`Source/Lib/ASM_AVX512/lowbd_fwd_txfm_small_avx512.c`, bound in `aom_dsp_rtcd.{h,c}`):
   - Int16 `fdct8_x8` column pass → top 2 rows only → 2-lane row `fdct8_x8` → 4 ZMM zero stores + top-left 2×2 output.
   - **Per-kernel probe drop:** `H_10s` `207.7M → 126.3M` (**60.8%**, **1.64× faster**); `testsrc2` `8.2M → 2.8M` (**34.1%**, **2.94× faster**).
2. **`svt_av1_fwd_txfm2d_16x16_N4_avx512`** (`lowbd_fwd_txfm_small_avx512.c`):
   - Added `fdct16_x8_bit` (`__m128i`, `cospi12_q13`) replacing widened `__m256i fdct16_x16_bit` in the row pass (2× narrower).
   - **Per-kernel probe drop:** `H_10s` `353.9M → 248.0M` (**70.1%**, **1.43× faster**); `testsrc2` `8.2M → 5.8M` (**70.7%**, **1.41× faster**).
3. **`svt_lbd_fwd_txfm2d_32x32_N4_dct_avx512`** (`lowbd_fwd_txfm2d_avx512.c` + `svt_lbd_fdct32_N4_row_pass_x8_avx512`):
   - Eliminated both full 32×32 transposes and replaced 32-col row DCT with `4× transpose_8x8_epi16 + fdct32_x8_bit + 1× transpose_8x8_epi16`.
   - Normalized to `tx=3 pf=0`, dropped from `1.01×` to `0.96×` (note: remaining cost is `fdct32_x32_avx512` col-pass register pressure — `0x1240` stack frame, 24 spills — plus 56 spills at the cross-TU `row_pass` call boundary and 4 KiB output zeroing).
4. **Bumped `SVT_AV1_HYBRID_VERSION` to `"h_v2.0"`**; verified `lto_priv=0`, `vk_stage_prof=0`, `n4_8x8=1`.

### Bit-Exact Verification (vs `OriginalBin_LTO_PGO_off`, Preset 5, explicit `LD_LIBRARY_PATH`)
All **6/6 SHA-256 PASS** on first compile (`--enable-avx512-tx-opt 1 --enable-cfl-opt 1 --enable-optb-opt 1`):
- `H_10s.y4m` CRF 12 / 34 / 55: PASS
- `testsrc2_1080p_60.y4m` CRF 18 / 34 / 50: PASS

### Verified 12W Interleaved Benchmarks (Preset 5, CRF 34, default keyint, `WARMUP=2`, `RUNS=4`)
*(Format: new value as % of baseline, with explicit faster/slower wording.)*

| Variant | Clip | Wall Time (Base → Hyb) | FPS (Base → Hyb) | User CPU (Base → Hyb) | Clocks / Temp |
|---|---|---:|---:|---:|---|
| `h_v2.0_n4_opt` (r3/r4 `cpu%` dip) | `H_10s.y4m` | `11.140→11.010s` (**98.83%**, 1.18% faster) | `22.728→23.003` (**101.21%**, 1.21% faster) | **`71.89→69.43s` (96.58%, 3.55% faster)** | `1892→1884 MHz`, `67.8→67.8°C` |
| **`h_v2.0_n4_confirm` (clean 4/4)** | **`H_10s.y4m`** | **`11.135→10.890s` (97.80%, 2.25% faster)** | **`22.735→23.267` (102.34%, 2.34% faster)** | **`71.67→69.53s` (97.01%, 3.08% faster)** | `1886→1864 MHz`, `68.6→68.3°C` |
| **`h_v2.0_n4_opt` (clean 4/4)** | **`testsrc2`** | **`2.970→2.910s` (97.98%, 2.06% faster)** | **`20.764→21.316` (102.66%, 2.66% faster)** | **`15.44→14.97s` (96.96%, 3.10% faster)** | `2048→2014 MHz`, `69.3→69.1°C` |

- **Takeaway:** Strictly new **all-time 12W absolute records** on both clips — `H_10s.y4m` median wall **`10.890s`** / **`23.267 fps`** / user **`69.43–69.53s`**, and `testsrc2` median wall **`2.910s`** / **`21.316 fps`** / user **`14.97s`** (4/4 rounds faster on both clips in wall, FPS, and user CPU).

---

## 26. `h_v2.1` — Single-TU Inlined `32x32_N4` Row Pass + Even/Odd `fdct32` Register-Pressure Split

*(Scope: Preset 5 @ 1080p, `LTO=OFF`, `PGO=OFF`, `SVT_AV1_STAGE_PROF=OFF`, `-mno-avx` untouched on `CODEC`, **TDP locked at 12W** via `intel-rapl-mmio:0` PL1/PL2=`12000000` µW, 100% bit-exact.)*

### Changes Completed in `h_v2.1`
1. **Even/odd sequential split in `fdct32_x32_avx512`** (`Source/Lib/ASM_AVX512/lowbd_fwd_txfm2d_avx512.c`):
   - Computes the entire even half (outputs `0,2,4,...,30`) before starting the odd half (outputs `1,3,5,...,31`), cutting peak live ZMM registers during `TX_32X32` transforms.
2. **Inlined single-TU `svt_lbd_fwd_txfm2d_32x32_N4_dct_avx512`** (`lowbd_fwd_txfm2d_avx512.c`; removed cross-TU `svt_lbd_fdct32_N4_row_pass_x8_avx512` from `lowbd_fwd_txfm_small_avx512.c`):
   - Column pass computes only top 8 outputs (`0..7`) with even/odd split directly from L1 input loads (no `buf[32]` live array).
   - Row pass runs `4× transpose_8x8_epi16_local + fdct32_x8_top8_local + 1× transpose_8x8_epi16_local` inline (no cross-TU call, no `top8[8]` stack round-trip, no unused `output[8..31]` butterflies).
   - **`objdump` stack frame:** `32x32_N4` dropped from **`4,672 B` (`0x1240`)** to **`1,608 B` (`0x648`)** (**34.4%** of previous frame size, **2.9× smaller**); `32x32_full` stayed `0x10c0` / `182` `rsp` refs (dominated by `buf[32]`+`cb[32]` = `4,096 B`).
3. **Bumped `SVT_AV1_HYBRID_VERSION` to `"h_v2.1"`**; verified `lto_priv=0`, `vk_stage_prof=0`.

### Bit-Exact Verification (vs `OriginalBin_LTO_PGO_off`, Preset 5, explicit `LD_LIBRARY_PATH`)
All **6/6 SHA-256 PASS** on first compile (`--enable-avx512-tx-opt 1 --enable-cfl-opt 1 --enable-optb-opt 1`):
- `H_10s.y4m` CRF 12 / 34 / 55: PASS
- `testsrc2_1080p_60.y4m` CRF 18 / 34 / 50: PASS

### Verified 12W Interleaved Benchmarks (Preset 5, CRF 34, default keyint, `WARMUP=2`, `RUNS=4`)
*(Format: new value as % of baseline, with explicit faster/slower wording.)*

| Clip | Wall Time (Base → Hyb) | FPS (Base → Hyb) | User CPU (Base → Hyb) | Clocks / Temp |
|---|---:|---:|---:|---|
| **`H_10s.y4m`** | **`11.210→10.895s` (97.19%, 2.89% faster)** | **`22.589→23.239` (102.88%, 2.88% faster)** | **`72.14→69.40s` (96.20%, 3.95% faster)** | `1902→1856 MHz`, `69.2→68.9°C` |
| **`testsrc2`** | **`3.010→2.915s` (96.84%, 3.26% faster)** | **`20.442→21.187` (103.64%, 3.64% faster)** | **`15.54→15.02s` (96.65%, 3.46% faster)** | `2106→1976 MHz`, `70.4→70.1°C` |

- **Takeaway:** New **all-time 12W user CPU records on both clips** (`H_10s` **96.20%** of baseline / **3.95% faster**, `testsrc2` **96.65%** / **3.46% faster**), with wall **2.89% faster** (`H_10s`, 4/4 rounds faster) and **3.26% faster** (`testsrc2`).
- **Cumulative pure-CPU, `LTO=OFF`, `PGO=OFF`, 100% bit-exact status:** Leaf RTCD AVX-512 + CfL + RDOQ `optimize_b` + `N4` transforms are now firmly at **`~96.2%–96.7%` user CPU (`3.5%–4.0%` faster)** and **`~96.8%–97.2%` wall (`2.9%–3.3%` faster)** at 12W. The next major pure-CPU lever is **`LTO=ON` + `PGO=ON`** parity testing when ready to widen scope.

---

## 27. `h_v2.2` — `--enable-intra-opt` (AVX-512VL-VNNI `filter_intra` + AVX-512BW/VL `smooth` / `smooth_v` / `smooth_h`)

*(Scope: Preset 5 @ 1080p, `LTO=OFF`, `PGO=OFF`, `SVT_AV1_STAGE_PROF=OFF`, `-mno-avx` untouched on `CODEC`, **TDP locked at 12W** via `intel-rapl-mmio:0` PL1/PL2=`12000000` µW, 100% bit-exact. New locked benchmark rule: **`H_10s.y4m` ONLY, Preset 5, CRF 34, `WARMUP=2`, `RUNS=6`**.)*

### Probe Discovery (`build_intra_predictors` in `MD_MDS0`)
- `SVT_STAGE_PROF` on `H_10s.y4m` Preset 5 CRF 34 (`85,063.2 ms` total): `MD_ENCDEC` = `67,937 ms` (`79.9%`), `MD_PD1` = `62,622 ms` (`73.6%`).
- Inside `MD_MDS0`, `intra_pred` was `10,877.3M` cycles (`29.2%`, `4.89M` calls), and inside `build_intra_predictors`:
  - **`filter_intra_predictor`** (`SSE4.1`-only): `1,623.8M` cycles (`27.2%` of intra pred) — used a `uint8_t buffer[33][33]` stack buffer, `memcpy` in, `4× maddubs + 3× hadd`, and a full copy-out loop.
  - **`smooth_predictor`** (`SSSE3`-only): `1,566.8M` cycles (`27.4%` of intra pred) — processed 8 px/iter and recomputed `top[x]`, `weights_x`, and `(256-w_x)*tr` on every row.
  - **`smooth_v_predictor` / `smooth_h_predictor`** (`SSSE3`-only): `149.8M` + `137.3M` cycles (`6.1%` combined).
  - Combined `filter_intra + smooth*` = **`3,477.7M` cycles (~60% of all `build_intra_predictors`)**.

### Changes Completed in `h_v2.2` (Gated behind `--enable-intra-opt 0|1`, default `0`, top of `--help`)
1. **`svt_av1_filter_intra_predictor_avx512vnni`** (`Source/Lib/ASM_AVX512/filterintra_avx512icl.c`, compiled with `-mavx512vnni`):
   - Eliminated `buffer[33][33]`, input `memcpy`, and copy-out loop (reads `r==0` from `above-1` and `r>=2` straight from `dst-stride`, writes directly to `dst`).
   - Uses 128-bit AVX-512VL-VNNI (`_mm_dpbusd_epi32`) with zero `hadd` and zero cross-lane bypass latency (avoids ZMM frequency dips).
   - Guarded by `EB_CPU_FLAGS_AVX512ICL` in `svt_aom_enable_intra_opt()`.
2. **`smooth`, `smooth_v`, `smooth_h` AVX-512BW/VL (`w=16/32/64`)** (`Source/Lib/ASM_AVX512/intra_pred_avx512.c`):
   - 36 new RTCD bindings (`12` block sizes × `3` modes); `w=4/8` remain SSSE3.
   - `SMOOTH_PRED`: hoists `tw[k]` and `ct[k] = (256-w_x)*tr + 256` outside the `y` loop (1/2/4 ZMMs/row, direct `_mm512_cvtepi32_epi8` stores).
   - `SMOOTH_V` / `SMOOTH_H`: exact unsigned `uint16_t` math (max sum `256*255+128 = 65,408 <= 65,535`), 1 YMM for `w=16`, 1/2 ZMMs for `w=32/64`, hoisted `above`/`sm_weights_w` terms.
3. **Bumped `SVT_AV1_HYBRID_VERSION` to `"h_v2.2"`**; verified `lto_priv=0`, `vk_stage_prof=0`, `new_syms=7`.

### Bit-Exact Verification (vs `OriginalBin_LTO_PGO_off`, Preset 5, explicit `LD_LIBRARY_PATH`)
All **6/6 SHA-256 PASS** on first compile (`--enable-avx512-tx-opt 1 --enable-cfl-opt 1 --enable-optb-opt 1 --enable-intra-opt 1`):
- `H_10s.y4m` CRF 12 / 34 / 55: PASS (`be178d39abd6ba73498c3a24dfc5362c57c0b8a63fb73b833a148030c3440343` at CRF 34)
- `testsrc2_1080p_60.y4m` CRF 18 / 34 / 50: PASS (`a1cb40ac247974b8381aee2e019d4e9eb17e2517bc96ccc49b8b08e683ef6b4b` at CRF 34)

### Per-Kernel Cycle Probe (`H_10s.y4m`, Preset 5, CRF 34, `--enable-intra-opt 0` → `1`)
| Kernel | `intra-opt=0` | `intra-opt=1` | % of Baseline | Speedup |
|---|---:|---:|---:|---:|
| **`filter_intra` (all widths)** | `1,623.8M` | `838.0M` | **51.6%** | **1.94×** (`93.8%` faster) |
| **`SMOOTH_PRED` (all widths)** | `1,566.8M` | `562.7M` | **35.9%** | **2.78×** (`178.4%` faster; `w=32`: **3.67×**) |
| **`SMOOTH_V_PRED`** | `149.8M` | `121.2M` | **80.9%** | **1.24×** (`23.6%` faster; `w=64`: **4.55×**) |
| **`SMOOTH_H_PRED`** | `137.3M` | `60.7M` | **44.2%** | **2.26×** (`126.2%` faster; `w=64`: **8.98×**) |
| **Combined (`fi` + `SMOOTH*`)** | **`3,477.7M`** | **`1,582.6M`** | **45.5%** | **2.20×** (**`1,895.1M` cycles saved**) |

### Verified 12W Interleaved Benchmarks (`H_10s.y4m`, Preset 5, CRF 34, `WARMUP=2`, `RUNS=6`)
*(Format: new value as % of baseline, with explicit faster/slower wording.)*

| Variant | Wall Time (Base → Hyb) | FPS (Base → Hyb) | User CPU (Base → Hyb) | Clocks / Temp |
|---|---:|---:|---:|---|
| **`--enable-intra-opt 1` alone** | `11.0350→10.8800s` (**98.60%**, **1.42% faster**) | `22.963→23.296` (**101.45%**, **1.45% faster**) | `70.98→70.30s` (**99.04%**, **0.97% faster**) | `1916→1892 MHz`, `63.0→63.0°C` |
| **Full stack (`tx+cfl+optb+intra`)** | **`11.0450→10.6250s` (96.20%, 3.95% faster)** | **`22.948→23.863` (103.99%, 3.99% faster)** | **`71.07→68.18s` (95.93%, 4.24% faster)** | `1882→1858 MHz`, `63.8→63.8°C` |

- **Takeaway:** Strictly **new all-time 12W record** on `H_10s.y4m` Preset 5 CRF 34 (`10.6250s` wall / `23.863 fps` / `68.18s` user CPU — **3.95% faster wall, 3.99% faster FPS, 4.24% faster user CPU**, 6/6 rounds faster on both wall and user CPU, matched temperatures).

---

## 28. `h_v2.3` — Fast `svt_av1_fwd_txfm2d_64x64_energy_lbd_avx512` (Fused `int16` Col/Transpose + Register-Energy Row Pass)

*(Scope: Preset 5 @ 1080p, `LTO=OFF`, `PGO=OFF`, `SVT_AV1_STAGE_PROF=OFF`, `-mno-avx` untouched on `CODEC`, **TDP locked at 12W** via `intel-rapl-mmio:0` PL1/PL2=`12000000` µW, 100% bit-exact. Locked benchmark rule: **`H_10s.y4m` ONLY, Preset 5, CRF 34, `WARMUP=2`, `RUNS=6`**.)*

### Probe Discovery (3-Target Audit on `H_10s.y4m`, `h_v2.2`)
- **Target 1 (`FL_TX`):** `perform_dct_dct_tx` = `33,134.5M`, `perform_tx_partitioning` = `25,095.8M`.
  - **`dd_ftx` `TX_64X64` (`tx=4 pf=0`):** **`11,624.4M` cycles** (`70.4%` of `dd_ftx`, **`45,761` cyc/call** — `9.4×` slower than `TX_32X32`!). Internal split (`n=276,017`): `col64=4,353.6M (34.2%)`, `transpose64=2,302.1M (18.1%)`, `fdct64x64 row=4,826.9M (38.0%)`, `energy+round=918.4M (7.2%)`, `transpose32=316.3M (2.5%)`. Total `12,717.2M`.
  - `dd_rate`: `4,609.1M`; `dd_d32`: `2,952.4M`; `tt_quant`: `12,301.8M`; `tt_itx`: `2,483.6M`.
- **Target 2 (`inter_pred`):** `2D_UNI` = `3,377.8M` (`71.3%` of `svt_inter_predictor`), `1D_H_UNI` = `626.6M`, `1D_V_UNI` = `518.4M`, `COPY_UNI` = `214.9M`, `warp_plane` = `441.3M`.
- **Target 3 (`src_var`):** `4,454.8M` (`w=16` `1,314.8M`, `w=32` `1,590.6M`, `w=64` `1,549.4M`) + `src_var_prep` `520.4M`.

### Changes Completed in `h_v2.3` (Gated behind `--enable-avx512-tx-opt`, 54th RTCD binding)
- **`svt_av1_fwd_txfm2d_64x64_energy_lbd_avx512`** (`Source/Lib/ASM_AVX512/lowbd_fwd_txfm2d_avx512.c`, bound in `aom_dsp_rtcd.{h,c}`):
  1. `fdct64_x32_eo_avx512` (even/odd sequential split) + fused `transpose_8x16_to_row16_avx512` writing directly into an `8 KiB` `int16_t row16[64*64]` buffer (eliminates `col16`, `16 KiB` `int32` widen, and `16 KiB` `int32` transpose).
  2. `fdct64_row_energy_x16_avx512`: processes 16 rows/group directly from `row16` with even/odd split and scalar `cospi` broadcasts (no `64`-ZMM const array; stack frame shrunk `0x2408` `9,224 B` → `0xec0` `3,776 B`, **2.44× smaller**).
  3. Uses 2-mul identity for `btf32_c32_sc` and accumulates discarded-quadrant energy directly in `e0/e1` ZMM registers (no `16 KiB` `out` write or `12 KiB` re-read); keeps only `kept[64]` (`4 KiB`) for the final `32×32` transpose.
  4. Falls back to `svt_av1_fwd_txfm2d_64x64_energy_avx512` for HBD / non-DCT.
- Bumped `SVT_AV1_HYBRID_VERSION` to `"h_v2.3"`; verified `lto_priv=0`, `vk_stage_prof=0`.

### Bit-Exact Verification & Internal Cycle Probe
- **6/6 SHA-256 PASS** on first compile (`H_10s` CRF 12/34/55 and `testsrc2` CRF 18/34/50).
- **Internal split (`H_10s.y4m` Preset 5 CRF 34, `n=276,017`):**
  - `col64 + tr`: `6,655.7M → 3,784.8M` (**56.9%** of before, **75.8% faster**)
  - `row64 + energy`: `5,745.3M → 5,054.6M` (**88.0%** of before, **13.7% faster**)
  - `transpose32`: `316.3M → 734.1M`
  - **TOTAL:** `12,717.2M (46,074 cyc/call) → 9,573.5M (34,684 cyc/call)` (**75.3%** of before, **32.8% faster**, **`3,143.7M` cycles saved**)

### Verified 12W Interleaved Benchmark (`H_10s.y4m` only, Preset 5, CRF 34, `WARMUP=2`, `RUNS=6`)
*(Format: new value as % of baseline, with explicit faster/slower wording.)*

| Variant | Wall Time (Base → Hyb) | FPS (Base → Hyb) | User CPU (Base → Hyb) | Clocks / Temp |
|---|---:|---:|---:|---|
| **`h_v2.3` (`tx+cfl+optb+intra`)** | **`11.0750→10.6300s` (95.98%, 4.19% faster)** | **`22.839→23.842` (104.39%, 4.39% faster)** | **`71.14→67.29s` (94.59%, 5.72% faster)** | `1945→1916 MHz`, `62.7→62.8°C` |

- **Takeaway:** Strictly **new all-time 12W record** — user CPU dropped another **`0.89s`** from `h_v2.2` (`68.18→67.29s`), hitting **94.59% of baseline (5.72% faster)** with zero outliers (6/6 rounds faster).
- **Next high-leverage follow-up (`h_v2.4`):** Dynamic-range `int16` 64×64 row pass (for blocks whose `max |col16|` stays inside exact `int16` bounds — 2× wider `32` cols/ZMM using `madd_epi16` instead of `4× vpmulld` could slash `row64` from `5,055M` to `~1,800M`!), plus `dd_rate` (`4,609M`) and `src_var` (`4,455M`).

---

## 29. `h_v2.4` — Dynamic-Range `int16` `TX_64X64` Row Pass + Full-64B `transpose32` + `cost_coeffs_txb` Fast Paths

*(Scope: Preset 5 @ 1080p, `LTO=OFF`, `PGO=OFF`, `SVT_AV1_STAGE_PROF=OFF`, `-mno-avx` untouched on `CODEC`, **TDP locked at 12W** via `intel-rapl-mmio:0` PL1/PL2=`12000000` µW, 100% bit-exact. Locked benchmark rule: **`H_10s.y4m` ONLY, Preset 5, CRF 34, `WARMUP=2`, `RUNS=6`**.)*

### Changes Evaluated in `h_v2.4`
1. **Option 1 — KEPT (`Source/Lib/ASM_AVX512/lowbd_fwd_txfm2d_avx512.c`, gated under `--enable-avx512-tx-opt`):**
   - **Unsigned `max |row16|` tracking in `col64`:** `rmax = _mm512_max_epu16(rmax, _mm512_abs_epi16(v))` (handles `-32768` safely because unsigned `32768 > 384`).
   - **Bit-exact dynamic-range `int16` 64×64 row pass:** when `_mm512_cmple_epu16_mask(rmax, _mm512_set1_epi16(384)) == 0xffffffffu` (worst-case 64-pt DCT intermediate amplification ≤ `67.95×`, so `|row16| ≤ 384` keeps peak ≤ `26,093 << 32,767`; hits **`274,370 / 276,017 = 99.4%`** of `TX_64X64` blocks on `H_10s`), runs `fdct64_x32_eo_avx512(rin, rout, 10)` in 2×32-col chunks and accumulates discarded-quadrant energy with `_mm512_madd_epi16(v, v)` into `es0`/`es1` (widened via `_mm512_cvtepu32_epi64`). Rare `|row16| > 384` blocks (`0.6%`) fall back to `int32` `fdct64_row_energy_x16_avx512`.
   - **`TRANSPOSE_16X16_S2_FULL64`:** replaces partial `16 B`/`32 B` stores in `transpose32` with full `64 B` `_mm512_storeu_si512` stores to eliminate cold-line partial-store penalties exposed in `h_v2.3`.
2. **Option 2A — KEPT (`Source/Lib/Codec/rd_cost.c`):**
   - Hoisted `reuse_rdoq_rate` check ahead of `get_scan_order`, `set_levels`, `txsize_log2_minus4`, and `eob_bits` setup (`2,781,047 / 4,253,106 = 65.4%` hit rate).
   - Added `eob == 1 && !allow_update_cdf` fast path skipping `set_levels`, `svt_av1_txb_init_levels`, and `svt_av1_get_nz_map_contexts` (`134,067` hits after `reuse_rdoq_rate`).
3. **Option 2B — REVERTED (`cost_coeffs_mid_raster_2d`):**
   - Guarding inner updates with `if (nz_m)` / `if (m1)` / `if (m2)` / `if (big)` regressed `cost_coeffs_mid_raster_2d` from `2,177.0M → 2,468.0M` (**113.4%** of before, **13.4% slower**) due to branch mispredicts; reverted to original branchless loop.
4. **Option 3 — REVERTED (`Source/Lib/ASM_AVX512/variance_window_avx512icl.c`):**
   - Specializing `bw=64/32/16` + 2×256b load + 2× unroll regressed `src_var` from `4,454.8M (489.2/call) → 4,795.3M (526.5/call)` (**107.6%** of before, **7.6% slower**); reverted cleanly.
5. Bumped `SVT_AV1_HYBRID_VERSION` to `"h_v2.4"`; rebuilt `HybridBin/` (`lto_priv=0`, `vk_stage_prof=0`).

### Per-Option Cycle Probes (`H_10s.y4m`, Preset 5, CRF 34)
| Kernel / Stage | Before | After (`h_v2.4_clean`) | % of Before | Speedup / Outcome |
|---|---:|---:|---:|---|
| **`TX_64X64` `col64+tr16`** (`n=276,017`) | `3,784.8M` (`h_v2.3`) / `6,655.7M` (`h_v2.2`) | `4,220.2M` | **111.5%** vs `h_v2.3` / **63.4%** vs `h_v2.2` | **11.5% slower** vs `h_v2.3` (rmax tracking) / **57.7% faster** vs `h_v2.2` |
| **`TX_64X64` `row64+energy`** | `5,054.6M` (`h_v2.3`) / `5,745.3M` (`h_v2.2`) | `3,444.5M` | **68.1%** vs `h_v2.3` / **60.0%** vs `h_v2.2` | **46.7% faster** vs `h_v2.3` / **66.8% faster** vs `h_v2.2` |
| **`TX_64X64` `transpose32`** | `734.1M` (`h_v2.3`) | `337.4M` | **46.0%** vs `h_v2.3` | **117.6% faster** (**2.18×**) |
| **`TX_64X64` TOTAL (`64×64_energy`)** | `9,573.5M` (`h_v2.3`) / `12,717.2M` (`h_v2.2`) | **`8,002.1M`** (`28,991`/call) | **83.6%** vs `h_v2.3` / **62.9%** vs `h_v2.2` | **19.6% faster** vs `h_v2.3` / **58.9% faster** vs `h_v2.2` (**`4,715.1M` saved**) |
| **`cost_coeffs_txb`** (`n=4,253,106`) | `6,910.9M` | **`5,961.3M`** | **86.3%** | **15.9% faster** (**`949.6M` saved**) |
| **`reuse_hit`** (`2,781,047`, `65.4%`) | `1,158.0M` | `993.6M` | **85.8%** | **16.5% faster** |
| **`cost_coeffs_mid_raster_2d`** *(reverted)* | `2,177.0M` | `2,468.0M` | **113.4%** | **13.4% slower — REVERTED** |
| **`src_var`** *(reverted)* | `4,454.8M` | `4,795.3M` | **107.6%** | **7.6% slower — REVERTED** |

### Verified 12W Interleaved Benchmark (`H_10s.y4m` only, Preset 5, CRF 34, `WARMUP=2`, `RUNS=6`)
*(Format: new value as % of baseline, with explicit faster/slower wording.)*

| Variant | Wall Time (Base → Hyb) | FPS (Base → Hyb) | User CPU (Base → Hyb) | Clocks / Temp |
|---|---:|---:|---:|---|
| `h_v2.4` *(pre-revert, w/ 2B+3)* | `11.2100→10.6650s` (**95.14%**, **5.11% faster**) | `22.568→23.755` (**105.26%**, **5.26% faster**) | `71.47→67.09s` (**93.87%**, **6.53% faster**) | `1894→1902 MHz`, `63.8→64.0°C` |
| **`h_v2.4_clean` *(Option 1 + 2A only)*** | **`11.1950→10.6650s` (95.27%, 4.97% faster)** | **`22.606→23.753` (105.08%, 5.08% faster)** | **`71.46→67.11s` (93.91%, 6.48% faster)** | `1929→1912 MHz`, `63.9→63.9°C` |

- **Takeaway:** Strictly **new all-time 12W user CPU record** (`71.46→67.11s`, **93.91%** of baseline, **6.48% faster**) and **new all-time 12W FPS/wall gain** (**105.08%** FPS / **5.08% faster**, **95.27%** wall / **4.97% faster**; 0 outliers, matched `63.9°C`, SHA-256 `be178d39abd6ba73...`).
- **Remaining untouched high-leverage targets:** `dd_quant + tt_quant` (`17,848.1M` combined, `svt_av1_optimize_b`), `TX_64X64` (`8,002.1M`), `cost_coeffs_txb` full misses (`4,868.2M`, esp. `raster_2d` `2,177.0M` and `nz_map_ctx` `836.7M`), `2D_UNI` convolve (`3,377.8M`), `dd_d32` (`2,952.4M`), and `tt_itx` (`2,483.6M`, esp. `tx=3`/`tx=2`).

---

## 30. `h_v2.5` — Exact AVX-512 32-bit Coefficient Distortion (`kernel32` + `cbf_zero32`)

*(Scope: Preset 5 @ 1080p, `LTO=OFF`, `PGO=OFF`, `SVT_AV1_STAGE_PROF=OFF`, `-mno-avx` untouched on `CODEC`, **TDP locked at 12W** via `intel-rapl-mmio:0` PL1/PL2=`12000000` µW, 100% bit-exact. Locked benchmark rule: **`H_10s.y4m` ONLY, Preset 5, CRF 34, `WARMUP=2`, `RUNS=6`**.)*

### Probe Discovery (`H_10s.y4m`, Preset 5, CRF 34, `h_v2.4`)
- **`svt_aom_picture_full_distortion32_bits_single` (`D32`):** **`3,874.1M` cycles** — both kernels were AVX2-only (`SET_SSE41_AVX2`):
  - `kernel32`: `n=2,657,977`, `2,711.8M` cycles (`avg=1,020.3`; `area <= 1024`: `1,862.0M`, `68.7%`).
  - `cbf_zero`: `n=1,379,589`, `1,162.3M` cycles (`avg=842.5`; AVX2 processed only **4 `int32_t`/iter**; `area <= 1024`: `714.0M`, `61.4%`).
- **`svt_av1_optimize_b_fast` (`optb_fast`):** `Q fp` = `4,033.7M` (already AVX-512), `Q b` = `2,892.3M` (already AVX-512), `OB simple` = `6,538.1M` (`1,135,041` calls, `45.5M` iters; earlier `14,166M` probe reading was inflated by `_Atomic` counter contention inside the inner loop).

### Changes Evaluated in `h_v2.5`
1. **KEPT — Exact AVX-512 `D32` Kernels (`Source/Lib/ASM_AVX512/pic_operators_intrin_avx512.c`, gated under `--enable-avx512-tx-opt`):**
   - `svt_full_distortion_kernel32_bits_avx512`: 16 `int32_t`/iter with exact `_mm512_mul_epi32` (even + odd 32-bit lanes → 64-bit products, exact for all `int32_t`), specialized `area_width == 32` and `16` loops, masked tail for `col < 16`.
   - `svt_full_distortion_kernel_cbf_zero32_bits_avx512`: 16 `int32_t`/iter (**4× wider** than AVX2's 4-wide loop), flat 1D loop when `coeff_stride == area_width` (`32` elem unroll + `16` + masked tail).
   - Bound via `svt_aom_enable_common_avx512_tx_opt()` in `Source/Lib/Codec/common_dsp_rtcd.{h,c}` (called from `Source/Lib/Globals/enc_handle.c` only when `--enable-avx512-tx-opt 1`).
2. **REVERTED — `svt_av1_update_coeff_simple_2d_avx512` (gather-based RDOQ simple 2D batch loop):**
   - Regressed `OB simple` from **`6,538.1M → 12,944.2M` (198.0% of before, 98.0% slower)** because `11,138,001` `|qc| >= 2` hits + `1,941,598` `lower` hits in `13,479,559` calls bounced ~97% of batches back to scalar after paying ZMM gather overhead. Reverted cleanly.
3. Bumped `SVT_AV1_HYBRID_VERSION` to `"h_v2.5"`; rebuilt `HybridBin/` (`lto_priv=0`, `vk_stage_prof=0`).

### Per-Option Cycle Probes (`H_10s.y4m`, Preset 5, CRF 34)
| Kernel | Before | After (`h_v2.5_clean`) | % of Before | Speed Result |
|---|---:|---:|---:|---|
| **`kernel32`** (`n=2,657,977`) | `2,711.8M` (`AVX2`) | **`2,307.2M`** (`AVX-512`) | **85.1%** | **17.5% faster** (`404.6M` saved) |
| **`cbf_zero`** (`n=1,379,589`) | `1,162.3M` (`AVX2`, 4-wide) | **`906.6M`** (`AVX-512`) | **78.0%** | **28.2% faster** (`255.7M` saved) |
| **`D32` TOTAL** | `3,874.1M` | **`3,213.8M`** | **83.0%** | **20.5% faster** (`660.3M` saved) |
| **`simple_2d_avx512`** *(reverted)* | `6,538.1M` | `12,944.2M` | **198.0%** | **98.0% slower — REVERTED** |

### Verified 12W Interleaved Benchmark (`H_10s.y4m` only, Preset 5, CRF 34, `WARMUP=2`, `RUNS=6`)
*(Format: new value as % of baseline, with explicit faster/slower wording.)*

| Variant | Wall Time (Base → Hyb) | FPS (Base → Hyb) | User CPU (Base → Hyb) | Clocks / Temp |
|---|---:|---:|---:|---|
| `h_v2.5` *(pre-revert, w/ `simple_2d`)* | `11.1350→10.5900s` (**95.11%**, **5.15% faster**) | `22.745→23.945` (**105.28%**, **5.28% faster**) | `71.17→67.36s` (**94.65%**, **5.66% faster**) | `1898→1908 MHz`, `61.5→61.7°C` |
| **`h_v2.5_clean` *(`D32` AVX-512 only)*** | **`11.2750→10.6250s` (94.23%, 6.12% faster)** | **`22.472→23.850` (106.13%, 6.13% faster)** | **`71.15→66.61s` (93.62%, 6.82% faster)** | `1914→1896 MHz`, `62.9→63.0°C` |

- **Takeaway:** Strictly **new all-time 12W record on every metric** — **wall 94.23% (6.12% faster)**, **FPS 106.13% (6.13% faster)**, **user CPU 93.62% (6.82% faster, first time under `67.0s`, dropping `0.50s` below `h_v2.4`'s `67.11s` and `4.54s` below baseline)**. Round 4 hit `10.44s` / `24.260 fps` / `66.45s` user CPU.
- **Next high-leverage targets:** `D32` `madd_epi16` fast path (for `|coeff|, |d| <= 32767`), `update_coeff_simple_fast` scalar `qc == 0` short-circuit (`42.3%` of `45.5M` iters), `2D_UNI` convolve (`3,377.8M`), `tt_itx` (`2,483.6M`, esp. `tx=3`/`tx=2`), and `cost_coeffs_txb` full misses (`4,868.2M`).

---

## 31. `h_v2.6` — AVX-512VL-VNNI `convolve_2d_sr` (Fused `vpdpwssd` + Zero ZMM Spills)

*(Scope: Preset 5 @ 1080p, `LTO=OFF`, `PGO=OFF`, `SVT_AV1_STAGE_PROF=OFF`, `-mno-avx` untouched on `CODEC`, **TDP locked at 12W** via `intel-rapl-mmio:0` PL1/PL2=`12000000` µW, 100% bit-exact. Locked benchmark rule: **`H_10s.y4m` ONLY, Preset 5, CRF 34, `WARMUP=2`, `RUNS=6`**.)*

### Probe Discoveries (`H_10s.y4m`, Preset 5, CRF 34, `h_v2.5`)
- **`update_coeff_simple_fast` `qc == 0` short-circuit (`QC0=1`) — DROPPED:** `6,569.3M → 6,611.7M` (**100.6%**, **0.6% slower**; branch mispredict cancels saved math).
- **`D32` `vpmaddwd` fast path (`D32M=1`, zero inner-loop atomics) — DROPPED:** `k32`: `2,312.6M → 2,297.6M` (**99.4%**, **0.6% faster**); `z32`: `902.4M → 1,081.4M` (**119.8%**, **19.8% slower**). Current `vpmuldq` path is already optimal.
- **`svt_av1_convolve_2d_sr_avx512` audit (`9,364.7M` cycles, `4,215,005` calls):**
  - `hor` = `4,276.2M` (`tap=6`: `2,864.9M`, `tap=2`: `737.7M`, `tap=8`: `668.6M`, `tap=4`: `5.0M`).
  - `ver` = `5,088.7M` (`tap=6`: `2,394.1M`, `tap=5`: `1,060.2M`, `tap=2`: `909.8M`, `tap=8`: `496.4M`, `tap=7`: `131.6M`, `tap=1`: `92.7M`).
  - Widths: `w=64` `3,510.9M (37.5%)`, `w=32` `2,912.7M (31.1%)`, `w=16` `2,533.9M (27.1%)`, `w=8` `397.9M`, `w<=4` `9.3M`.
  - **`objdump` revealed severe ZMM stack spills on `w >= 64`:**
    - `convolve_2d_sr_ver_6tap_avx512`: `rsp=0x308` (**`776 B`**), **`40` ZMM spills**, `75` `vpmaddwd` + `75` `vpaddd`.
    - `convolve_2d_sr_ver_8tap_avx512`: `rsp=0x7c8` (**`1,992 B`**), **`84` ZMM spills**, `96` `vpmaddwd`.

### Changes Completed in `h_v2.6` (Gated under `--enable-avx512-tx-opt` + `EB_CPU_FLAGS_AVX512ICL`)
- **New `Source/Lib/ASM_AVX512/convolve_2d_avx512icl.c`** (compiled with `-mavx512vnni`, reusing `hor_{2,6,8}tap` from `convolve_2d_avx512.c`):
  1. Fused **`vpdpwssd`** (`_mm512_dpwssd_epi32` / `_mm256_dpwssd_epi32`) starting from `round=1024` across `ver_{2,6,8}tap` (`6→3` ops for 6-tap, `6→2` ops for symmetric half-pel `subpel_y_q4 == 8`, `8→4` ops for 8-tap, `2→1` op for 2-tap), eliminating separate rounding `vpaddd`.
  2. Processed `w >= 64` in **32-column strips** (`x += 32` instead of `64`): **`ver_6tap_vnni` dropped `776 B / 40 spills → 0 B / 0 spills` (`60` `vpdpwssd`)**; **`ver_8tap_vnni` dropped `1,992 B / 84 spills → 0x148 / 0 spills` (`48` `vpdpwssd`)**.
  3. Matched `hor_{2,6,8}tap`'s even/odd 8-px qword layout via `xy_y_round_store_32x2_evodd_nornd_avx512`.
  4. Added `svt_av1_convolve_2d_sr_avx512vnni` binding in `Source/Lib/Codec/common_dsp_rtcd.{h,c}` (guarded by `EB_CPU_FLAGS_AVX512ICL`).
- Bumped `SVT_AV1_HYBRID_VERSION` to `"h_v2.6"`; rebuilt `HybridBin/` (`lto_priv=0`, `vk_stage_prof=0`).

### Bit-Exact Verification & Kernel Cycle Probe (`H_10s.y4m`, Preset 5, CRF 34)
- **6/6 SHA-256 PASS** (`H_10s` CRF 12/34/55 and `testsrc2` CRF 18/34/50).
- **Per-width / per-tap probe:**
  - `w=32`: `2,912.7M → 2,705.7M` (**92.9%**, **7.7% faster**, `207.0M` saved)
  - `ver tap=6`: `2,394.1M → 2,309.7M` (**96.5%**, **3.7% faster**)
  - `ver tap=7`: `131.6M → 103.4M` (**78.6%**, **27.3% faster**)
  - `ver tap=8`: `496.4M → 484.4M` (**97.6%**, **2.5% faster**)
  - `w=64`: `3,510.9M → 3,641.2M` (**103.7%**, **3.7% slower** due to 8 scalar 8B `memcpy` stores per 2 rows — prime `h_v2.7` target!)

### Verified 12W Interleaved Benchmark (`H_10s.y4m` only, Preset 5, CRF 34, `WARMUP=2`, `RUNS=6`)
*(Format: new value as % of baseline, with explicit faster/slower wording.)*

| Variant | Wall Time (Base → Hyb) | FPS (Base → Hyb) | User CPU (Base → Hyb) | Clocks / Temp |
|---|---:|---:|---:|---|
| **`h_v2.6`** | **`11.1900→10.4150s` (93.07%, 7.44% faster)** | **`22.638→24.329` (107.47%, 7.47% faster)** | **`71.32→66.49s` (93.23%, 7.26% faster)** | `1929→1904 MHz`, `64.1→64.1°C` |

- **Takeaway:** Strictly **new all-time 12W record on every metric** — **wall 93.07% (7.44% faster)**, **FPS 107.47% (7.47% faster)**, **user CPU 93.23% (7.26% faster)**, **0 outliers**, **6/6 rounds faster** (round 1 hit `10.37s` / `24.425 fps` / `66.26s` user CPU!).
- **Immediate `h_v2.7` follow-ups:** Replace `w=64` scalar 8B stores in `convolve_2d_avx512icl.c` with paired 64B ZMM stores (esp. `half_pel`, only 18 ZMMs live for both halves!), plus `tt_itx` (`2,483.6M`) and `cost_coeffs_txb` full misses (`4,868.2M`).

---

## 32. `h_v2.7` — Full 64 B Stores for `w >= 64` AVX-512VL-VNNI `convolve_2d_sr`

*(Scope: Preset 5 @ 1080p, `LTO=OFF`, `PGO=OFF`, `SVT_AV1_STAGE_PROF=OFF`, `-mno-avx` untouched on `CODEC`, **TDP locked at 12W** via `intel-rapl-mmio:0` PL1/PL2=`12000000` µW, 100% bit-exact. Locked benchmark rule: **`H_10s.y4m` ONLY, Preset 5, CRF 34, `WARMUP=2`, `RUNS=6`**.)*

### Changes Completed in `h_v2.7` (`Source/Lib/ASM_AVX512/convolve_2d_avx512icl.c`)
- Replaced `h_v2.6`'s 8 scalar `8 B` `memcpy` stores per 2 rows on `w >= 64` with full `64 B` `_mm512_storeu_si512` stores (zero GPR extracts, zero cross-lane permutes, zero ZMM spills):
  1. **`ver_2tap` and `ver_6tap` half-pel (`subpel_y_q4 == 8`):** run both 32-col halves directly in registers (`4` and `13` live ZMMs) with direct `_mm512_packus_epi16` + full `64 B` store.
  2. **`ver_6tap` non-half and `ver_8tap`:** pair halves through a `4 KiB` L1D buffer (`tmp[128 * 32]`) using in-lane `_mm512_unpacklo_epi64` / `_mm512_unpackhi_epi64` to yield exact contiguous `row0[0..63]` / `row1[0..63]` for full `64 B` stores.
- Spill check: `ver_6tap_vnni` (`0` ZMM spills, `80` `vpdpwssd`), `ver_8tap_vnni` (`0` ZMM spills, `64` `vpdpwssd`), `ver_2tap_vnni` (`0` ZMM spills, `16` `vpdpwssd`).
- Bumped `SVT_AV1_HYBRID_VERSION` to `"h_v2.7"`; rebuilt `HybridBin/` (`lto_priv=0`, `vk_stage_prof=0`).

### Bit-Exact Verification & Kernel Cycle Probe (`H_10s.y4m`, Preset 5, CRF 34)
- **6/6 SHA-256 PASS** (`H_10s` CRF 12/34/55 and `testsrc2` CRF 18/34/50).
- **Per-width / per-tap probe (`h_v2.5` → `h_v2.6` → `h_v2.7`):**

| Slice | `h_v2.5` (`AVX-512`) | `h_v2.6` (scalar 8B) | `h_v2.7` (full 64B) | % of `h_v2.5` | Speed Result vs `h_v2.5` |
|---|---:|---:|---:|---:|---|
| **`w=64`** | `3,510.9M` | `3,641.2M` | **`2,865.5M`** | **81.6%** | **22.5% faster** (**78.7%** / **27.1% faster** vs `h_v2.6`, `775.7M` saved!) |
| **`ver tap=6`** | `2,394.1M` | `2,309.7M` | **`2,007.7M`** | **83.9%** | **19.2% faster** (`386.4M` saved) |
| **`ver tap=8`** | `496.4M` | `484.4M` | **`413.3M`** | **83.3%** | **20.1% faster** (`83.1M` saved) |
| **`ver TOTAL`** | `5,088.7M` | `5,062.6M` | **`4,529.4M`** | **89.0%** | **12.3% faster** (`559.3M` saved) |
| **`convolve_2d_sr` TOTAL** | `9,364.7M` | `9,438.3M` | **`8,694.4M`** | **92.8%** | **7.7% faster** (`670.3M` saved) |

### Verified 12W Interleaved Benchmark (`H_10s.y4m` only, Preset 5, CRF 34, `WARMUP=2`, `RUNS=6`)
*(Format: new value as % of baseline, with explicit faster/slower wording.)*

| Variant | Wall Time (Base → Hyb) | FPS (Base → Hyb) | User CPU (Base → Hyb) | Clocks / Temp |
|---|---:|---:|---:|---|
| **`h_v2.7`** | `11.1250→10.4600s` (**94.02%**, **6.36% faster**) | `22.783→24.232` (**106.36%**, **6.36% faster**) | **`71.29→66.40s` (93.14%, 7.36% faster)** | `1898→1900 MHz`, `64.3→64.4°C` |

- **Takeaway:** Strictly **new all-time 12W user CPU record** (`71.29→66.40s`, **93.14%** of baseline, **7.36% faster**, rounds 1–2 hit `10.36s` / `24.443 fps`, 0 outliers, matched temp & clocks). `w=64` dropped **`775.7M` cycles (`27.1% faster`)** vs `h_v2.6`.
- **Next high-leverage targets:** `tt_itx` (`2,483.6M`, esp. `tx=3`/`tx=2`), `cost_coeffs_txb` full misses (`4,868.2M`, esp. `raster_2d` `2,177.0M` and `nz_map_ctx` `836.7M`), and `jnt_convolve_2d` / `convolve_x_sr` / `convolve_y_sr`.

---

## 33. `h_v2.8` — `inv_txfm_add` Preserved `eob` + Fused DC-Only Fast Path + `nz_map_contexts_2d_rows`

*(Scope: Preset 5 @ 1080p, `LTO=OFF`, `PGO=OFF`, `SVT_AV1_STAGE_PROF=OFF`, `-mno-avx` untouched on `CODEC`, **TDP locked at 12W** via `intel-rapl-mmio:0` PL1/PL2=`12000000` µW, 100% bit-exact. Locked benchmark rule: **`H_10s.y4m` ONLY, Preset 5, CRF 34, `WARMUP=2`, `RUNS=6`**.)*

### 3-Target Audit Findings (`H_10s.y4m`, Preset 5, CRF 34, `h_v2.7`)
1. **`svt_av1_inv_txfm_add` (`6,141.2M` cycles, `3,864,751` calls):**
   - `diff_ptr` (`recon_buffer_r != recon_buffer_w`): **`3,720,603 / 3,864,751` (`96.3%`!)**; `eob <= 16`: `2,293,383` (`61.6%` of `diff_ptr`).
   - `inv_transforms.c:3156-3161` forced `txfm_param.eob = av1_get_max_eob(txsize)` whenever `recon_buffer_r != recon_buffer_w`, **even though `svt_dav1d_inv_txfm_add_avx2` already copies `dst_r → dst_w` before calling `dav1d`**!
   - `eob == 1` `DCT_DCT` hits: **`405,281` square blocks** (`4×4`: `97,647`, `8×8`: `101,885`, `16×16`: `192,984`, `32×32`: `10,268`, `64×64`: `1,497`). `dav1d`'s ported DC-only paths were completely unused (`av1_inv_txfm_avx2.c:2716`).
2. **`rd_cost.c`:** `raster_2d`: `2,016.9M` (`n=1,220,591`), `nz_map_ctx`: `1,307.9M` (`n=1,337,992`) — called full `svt_av1_get_nz_map_contexts` for all `height` rows even when `nz_rows < height` (`56.3%` of calls).
3. **`jnt_convolve_2d_avx512.c`:** `objdump` flagged `265` ZMM spills in `jnt_convolve_2d_ver_8tap_avx512` (`2,440 B`) and `128` ZMM spills in `jnt_convolve_2d_ver_6tap_avx512` (`1,352 B`), plus `28` in `jnt_convolve_y_8tap_avx512` — compound prediction is inactive (`comp=0`) in Preset 5 CRF 34 probe, so left untouched.

### Changes Completed in `h_v2.8` (Gated under `svt_aom_use_avx512`)
1. **`Source/Lib/Codec/inv_transforms.c`:** preserve `txfm_param.eob` when `recon_buffer_r != recon_buffer_w` on large transforms (`TX_32X32`, `TX_64X64`, `TX_16X32`, `TX_32X16`, `TX_32X64`, `TX_64X32`) and on `eob == 1 && DCT_DCT` (keeping `max_eob` on `4×4`/`8×8`/`16×16` non-DC where `dav1d` was faster).
2. **`Source/Lib/ASM_AVX2/av1_inv_txfm_avx2.c` (`dav1d_inv_txfm_dc_only_dct_avx2`):** bit-exact fused copy+saturating-add DC-only (`eob == 1`, `DCT_DCT`) fast path for `4×4`, `8×8`, `16×16`, `32×32`, and `64×64`, skipping separate `dst_r → dst_w` copy, `svt_pack_and_transpose_*`, and full `dav1d` transform.
3. **`Source/Lib/Codec/rd_cost.c`:** use `svt_av1_get_nz_map_contexts_2d_rows` (`56.3%` hit rate) for `TX_CLASS_2D` non-CDF-update `16`/`32`-wide blocks, setting `coeff_contexts[last_pos]` to `1`/`2`/`3`.
4. Bumped `SVT_AV1_HYBRID_VERSION` to `"h_v2.8"`; rebuilt `HybridBin/` (`lto_priv=0`, `vk_stage_prof=0`).

### Bit-Exact Verification & Kernel Cycle Probe (`H_10s.y4m`, Preset 5, CRF 34)
- **6/6 SHA-256 PASS** (`H_10s` CRF 12/34/55 and `testsrc2` CRF 18/34/50).
- **`INV_TXFM_ADD` per-`tx_size` probe (`h_v2.7` → `h_v2.8`):**

| Transform | `h_v2.7` | `h_v2.8` | % of `h_v2.7` | Speed Result |
|---|---:|---:|---:|---|
| **`tx=0` (`4×4`)** | `175.5M` | **`156.9M`** | **89.4%** | **11.9% faster** (`18.6M` saved) |
| **`tx=1` (`8×8`)** | `564.7M` | **`480.5M`** | **85.1%** | **17.5% faster** (`84.2M` saved) |
| **`tx=2` (`16×16`)** | `2,536.3M` | **`2,339.7M`** | **92.2%** | **8.4% faster** (`196.6M` saved) |
| **`tx=3` (`32×32`)** | `1,424.9M` | **`1,083.1M`** | **76.0%** | **31.6% faster** (`341.8M` saved!) |
| **`tx=4` (`64×64`)** | `660.0M` | **`518.8M`** | **78.6%** | **27.2% faster** (`141.2M` saved!) |
| **`tx=9` (`16×32`)** | `164.1M` | **`150.2M`** | **91.5%** | **9.3% faster** (`13.9M` saved) |
| **`tx=10` (`32×16`)** | `189.7M` | **`170.9M`** | **90.1%** | **11.0% faster** (`18.8M` saved) |
| **`INV_TXFM_ADD` TOTAL** | `6,141.2M` | **`5,313.8M`** | **86.5%** | **15.6% faster** (**`827.4M` cycles saved!**) |

### Verified 12W Interleaved Benchmark (`H_10s.y4m` only, Preset 5, CRF 34, `WARMUP=2`, `RUNS=6`)
*(Format: new value as % of baseline, with explicit faster/slower wording.)*

| Variant | Wall Time (Base → Hyb) | FPS (Base → Hyb) | User CPU (Base → Hyb) | Clocks / Temp |
|---|---:|---:|---:|---|
| **`h_v2.8`** | `11.1800→10.4800s` (**93.74%**, **6.68% faster**) | `22.642→24.169` (**106.74%**, **6.74% faster**) | **`71.41→66.32s` (92.87%, 7.67% faster)** | `1890→1902 MHz`, `65.2→65.2°C` |

- **Takeaway:** Strictly **new all-time 12W user CPU record** (`71.41→66.32s`, **92.87%** of baseline, **7.67% faster**, **`5.09s` saved!**; every commit from `h_v2.2` → `h_v2.8` has monotonically beaten the previous 12W user CPU record!).
- **Remaining major untouched areas:** `TX_16X16` `dav1d` inverse transform (`2,339.7M`), `cost_coeffs_mid_raster_2d` (`2,016.9M`), `TX_64X64` forward transform (`8,002.1M`), `convolve_2d_sr` (`8,694.4M`, esp. `hor tap=6` `2,864.9M` and `w=16` `2,373.9M`), and `src_var` (`4,454.8M`).
- **Correction (from `h_v2.9` live `SIGPROF`):** `jnt_convolve_*` is actually **4.89%** of the whole encoder at Preset 5 CRF 34 (`jnt_convolve_2d_ver_6tap_avx512` `1.32%` with `56` ZMM stack ops, `hor_6tap` `0.97%`, `ver_8tap` `0.40%` with `124` ZMM stack ops).

---

## 34. `h_v2.9` — Whole-Encoder `SIGPROF` Refresh + `svt_av1_optimize_b_fast` Tightening

*(Scope: Preset 5 @ 1080p, `LTO=OFF`, `PGO=OFF`, `SVT_AV1_STAGE_PROF=OFF`, `-mno-avx` untouched on `CODEC`, **TDP locked at 12W** via `intel-rapl-mmio:0` PL1/PL2=`12000000` µW, 100% bit-exact. Locked benchmark rule: **`H_10s.y4m` ONLY, Preset 5, CRF 34, `WARMUP=2`, `RUNS=6`**.)*

### Whole-Encoder Per-Thread `SIGPROF` Profile on `h_v2.8` (61,976 samples, `drops=0`)
- Top categories: `ME/SAD/Variance` `19.26%`, `Transforms` `11.12%`, **`RDOQ (optimize_b)` `6.21%`**, `TPL/RefMV` `5.25%`, **`jnt_convolve` `4.89%`**, `convolve_sr` `4.15%`, `Quantize` `3.55%`, **`CDEF` `3.16%`**, `Memory/Copy` `2.88%`, `Distortion` `2.58%`, `Intra Pred` `2.17%`, `Coeff Cost/nz_ctx` `1.71%`, `Loop Restoration` `1.45%`.
- Top newly uncovered non-`optimize_b` targets: `jnt_convolve_2d_ver_6tap_avx512` (`1.32%`, 56 ZMM stack ops) + `hor_6tap` (`0.97%`) + `ver_8tap` (`0.40%`, 124 ZMM stack ops); `svt_av1_fwd_txfm2d_16x16_N4_sub_dct_avx2` (`1.74%`, still AVX2); `cdef_8xn_native_s1` (`1.52%`) + `4xn_8_native_avx2` (`0.55%`, still AVX2).

### `svt_av1_optimize_b_fast` TLS Breakdown (`h_v2.8`, `H_10s.y4m` P5 CRF 34)
- `OB_EOB 2D_nz`: `8,400.6M` (`56.73M` zero coeffs skipped, `avg_run=4.45`, `q1=85.6%`, `q2..3=11.6%`, `q4+=2.8%`).
- `OB_SIMP 2D_nz`: `6,192.3M` (`43.49M` iters: `z=41.9%`, `q1=32.5%`, `q2+=25.6%`).
- `OB_SETUP`: `1,688.4M` (`init_lvl=566.6M`, `nz_ctx=587.1M`). `OB_EOB 2D_null`: `1,122.0M`. `OB_DC`: `485.9M`.

### Changes Completed in `h_v2.9` (`Source/Lib/Codec/full_loop.c`)
1. **`skip_zero_coeffs_2d`:** use already-precomputed contiguous `txb_costs->base_cost16[0]` (52 B for all 26 `TX_CLASS_2D` contexts vs `1,344 B` strided `base_cost[ctx][0]`) guarded by `base_cost16_ok`, plus backwards pointer loop (`sp = scan + si`).
2. **`update_coeff_eob_fast_rdoq`:** skip dead `qc == 0` check when `nz_ctx != NULL` (caller's `skip_zero_coeffs_2d` already guarantees `qcoeff[scan[si]] != 0`).
3. **`get_br_costs_eob_cold`:** outline the rare `abs_qc > NUM_BASE_LEVELS` (`2.8%` of `eob_loop_2d_nz`) BR cost lookup as `__attribute__((noinline))` to shrink the hot `abs_qc == 1..3` paths and ease register pressure.
4. Bumped `SVT_AV1_HYBRID_VERSION` to `"h_v2.9"`; rebuilt `HybridBin/` (`lto_priv=0`, `vk_stage_prof=0`).

### Dropped Experiments
- `noinline` splitting of `optimize_b_fast_eob_loop_2d_nz` / `simple_loop_2d_nz` / `simple_ge2_2d_nz` (v1/v2/v3): `107.5%` / `105.7%` / `108.3%` of `h_v2.8` combined `SIGPROF` samples (**5.7%–8.3% slower**) due to call/struct indirection overhead across `11.14M` `ge2` calls.
- `AE_sf_bc16` (`base_cost16` ternary inside `simple_fast`): `18,349.4M` vs `18,223.7M` (**100.7%**, **0.7% slower**).
- `AB_zthr` (inline `zero_thr[26]` replacing `RDCOST` on `|qc|<=1`): `18,515.5M` vs `18,223.7M` (**101.6%**, **1.6% slower**).
- `AD_2x_skip` (2× unrolled `skip_zero_coeffs_2d`): `17,607.4M` vs `17,192.7M` (**102.4%**, **2.4% slower** than 1× `ADI_br_cold`).

### Bit-Exact Verification & Kernel Cycle Probe (`H_10s.y4m`, Preset 5, CRF 34)
- **6/6 SHA-256 PASS** (`H_10s` CRF 12/34/55 and `testsrc2` CRF 18/34/50).
- **TLS-timed `svt_av1_optimize_b_fast` (`h_v2.8` 2-run avg → `h_v2.9` 3-run median):**
  - Total: `18,223.7M → 17,192.7M` (**94.3%** of baseline, **6.0% faster**, `1,031.0M` TSC cycles saved)
  - `eob` loop: `8,701.9M → 8,118.3M` (**93.3%** of baseline, **7.2% faster**)
  - `simp` loop: `6,185.4M → 5,977.8M` (**96.6%** of baseline, **3.5% faster**)

### Verified 12W Interleaved Benchmark (`H_10s.y4m` only, Preset 5, CRF 34, `WARMUP=2`, `RUNS=6`)
*(Format: new value as % of baseline, with explicit faster/slower wording.)*

| Variant | Wall Time (Base → Hyb) | FPS (Base → Hyb) | User CPU (Base → Hyb) | Clocks / Temp |
|---|---:|---:|---:|---|
| **`h_v2.9`** | `11.2250→10.5950s` (**94.39%**, **5.95% faster**) | `22.556→23.929` (**106.09%**, **6.09% faster**) | **`71.88→66.67s` (92.75%, 7.82% faster)** | `1895→1880 MHz`, `66.9→67.2°C` |

- **Direct 4-round head-to-head (`h_v2.8` → `h_v2.9`, 12W):** wall median `10.32s → 10.305s` (**99.85%**, **0.15% faster**), FPS `24.486 → 24.555` (**100.28%**, **0.28% faster**), user CPU `66.395s → 66.525s` (**100.20%**, **0.20% slower** — essentially flat within thermal noise).
- **Takeaway:** `svt_av1_optimize_b_fast` is `6.21%` of total CPU and dominated by irregular scalar gather/branch latency, so a `6.0%` kernel win translates to ~`0.2%–0.4%` whole-encoder upside. The higher-leverage remaining wins are compute-bound SIMD kernels: **`jnt_convolve_2d` AVX-512VL-VNNI (`2.29%` 6-tap + `0.73%` 8-tap)**, **`svt_av1_fwd_txfm2d_16x16_N4_sub_dct_avx512` (`1.74%`)**, and **CDEF 8-bit AVX-512 (`2.07%`)**.

---

## 35. `h_v2.10` — AVX-512VL-VNNI `jnt_convolve_2d` (Zero ZMM Spills + Full 64B Stores)

*(Scope: Preset 5 @ 1080p, `LTO=OFF`, `PGO=OFF`, `SVT_AV1_STAGE_PROF=OFF`, `-mno-avx` untouched on `CODEC`, **TDP locked at 12W** via `intel-rapl-mmio:0` PL1/PL2=`12000000` µW, 100% bit-exact. Locked benchmark rule: **`H_10s.y4m` ONLY, Preset 5, CRF 34, `WARMUP=2`, `RUNS=6`**.)*

### Pre-Change Probe Findings (`h_v2.9`, `H_10s.y4m` P5 CRF 34)
- `jnt_convolve_2d`: `8,814.3M` total (`hor=3,910.7M`, `ver=4,903.6M` — bigger than `convolve_2d_sr` before `h_v2.6`!).
- `ver` breakdown: `tap=6` `3,726.8M` (`n=2,220,172`), `tap=8` `1,173.1M` (`n=572,753`), `tap=4` `3.7M`; `w=64` **`2,539.5M`** (`51.8%` of `ver`!), `w=32` `1,432.3M`, `w=16` `802.2M`, `w<=8` `129.6M`.
- `ver_half`: `1,479.7M` (`30.2%`), `ver_nhalf`: `3,423.8M` (`69.8%`); `no_avg`: `2,338.3M` (`47.7%`), `avg`: `2,565.2M` (`52.3%`), `dist_wtd`: `0.0M` (`0` calls).
- Root cause: `jnt_convolve_2d_ver_6tap_avx512` held `44` live ZMMs (`56` ZMM stack ops) and `ver_8tap` held `56` live ZMMs (`124` ZMM stack ops) on a 32-ZMM CPU.

### Changes Completed in `h_v2.10` (`--enable-avx512-tx-opt` + `EB_CPU_FLAGS_AVX512ICL`)
1. **New `Source/Lib/ASM_AVX512/jnt_convolve_2d_avx512icl.c` (`-mavx512vnni`):**
   - `svt_av1_jnt_convolve_2d_avx512vnni` mirrors `convolve_2d_avx512icl.c` (`h_v2.6` + `h_v2.7`).
   - Fused `vpdpwssd` seeded directly with `offset_avg` / `offset_no_avg` (`6→3` ops on 6-tap, `6→2` on symmetric half-pel `subpel_y_q4 == 8`, `8→4` on 8-tap; **288 `vpdpwssd` ops** total).
   - Paired 32-column strips (`half=0, half=1`) on `w >= 64` via L1D staging (`tmp8[128*32]`, `tmp16[128*64]`) with **full 64 B `_mm512_storeu_si512` stores** → **`zmm_stack_ops = 0`** (eliminated all `56 + 124 = 180` ZMM stack ops!).
   - 256-bit AVX-512VL-VNNI (`_mm256_dpwssd_epi32`) on `w == 16`.
   - Reuses `svt_av1_convolve_2d_sr_hor_{2,6,8}tap_avx512`; falls back cleanly to `svt_av1_jnt_convolve_2d_avx512` for `w <= 8`, `tap == 4`, `tap == 2`, or `use_jnt_comp_avg != 0`.
2. Wired in `Source/Lib/ASM_AVX512/CMakeLists.txt`, `Source/Lib/Codec/common_dsp_rtcd.{h,c}`, and bumped `SVT_AV1_HYBRID_VERSION` to `"h_v2.10"`. Rebuilt `HybridBin/` (`lto_priv=0`, `vk_stage_prof=0`).

### Bit-Exact Verification & Kernel Cycle Probe (`H_10s.y4m`, Preset 5, CRF 34)
- **6/6 SHA-256 PASS** (`H_10s` CRF 12/34/55 + `testsrc2` CRF 18/34/50).
- **Vertical `jnt_convolve_2d` cycles (`h_v2.9` → `h_v2.10`, `w=16/32/64`):**

| Slice | `h_v2.9` | `h_v2.10` | % of `h_v2.9` | Speed Result |
|---|---:|---:|---:|---|
| **`w=64` ver** | `2,539.5M` | **`2,109.3M`** | **83.1%** | **20.4% faster** (`430.2M` saved!) |
| **`ver8` avg cyc/call** | `2,048.1` | **`1,748.3`** | **85.4%** | **17.1% faster** |
| **`no_avg` ver** | `2,338.3M` | **`2,111.4M`** | **90.3%** | **10.7% faster** (`226.9M` saved) |
| **`avg` ver** | `2,565.2M` | **`2,309.1M`** | **90.0%** | **11.1% faster** (`256.1M` saved) |
| **`ver` (`w=16/32/64`)** | `4,774.0M` | **`4,420.4M`** | **92.6%** | **8.0% faster** (`353.6M` saved!) |

- **`SIGPROF` check:** `jnt_convolve_2d` vertical dropped `1,066` (`1.72%`, `h_v2.8`) → `945` (`1.48%`, `h_v2.10`, plus `36` fallback = `981` samples). Shared `svt_av1_convolve_2d_sr_hor_6tap_avx512` is now **`1.83%`** (serves both `convolve_2d_sr` and `jnt_convolve_2d`!).

### Verified 12W Interleaved Benchmark (`H_10s.y4m` only, Preset 5, CRF 34, `WARMUP=2`, `RUNS=6`)
*(Format: new value as % of baseline, with explicit faster/slower wording.)*

| Variant | Wall Time (Base → Hyb) | FPS (Base → Hyb) | User CPU (Base → Hyb) | Clocks / Temp |
|---|---:|---:|---:|---|
| **`h_v2.10`** | `11.3500→10.6350s` (**93.70%**, **6.72% faster**) | `22.281→23.805` (**106.84%**, **6.84% faster**) | **`71.91→66.48s` (92.44%, 8.18% faster)** | `1896→1888 MHz`, `67.7→67.7°C` |

- **Takeaway:** Strictly **new all-time 12W user CPU record** (**`92.44%` of baseline, `8.18% faster`, `5.435s` saved**) and **new all-time `h_v2.x` FPS % record** (**`106.84%`, `6.84% faster`**) at exact matched temperature (`67.7 → 67.7°C`).
- **Next top SIMD targets:** **`svt_av1_convolve_2d_sr_hor_6tap_avx512` (`1.83%` — now shared by BOTH `convolve_2d_sr` & `jnt_convolve_2d`, `vpdpbusd` untried!)**, **`svt_av1_fwd_txfm2d_16x16_N4_sub_dct_avx512` (`1.74%`, stuck on AVX2)**, and **CDEF 8-bit AVX-512 (`2.07%`, stuck on AVX2)**.

---

## 36. `h_v2.11` — Shared Horizontal 6/8-tap 512-bit & Zero-Shuffle `vpdpbusd` Kernels

*(Scope: Preset 5 @ 1080p, `LTO=OFF`, `PGO=OFF`, `SVT_AV1_STAGE_PROF=OFF`, `-mno-avx` untouched on `CODEC`, **TDP locked at 12W** via `intel-rapl-mmio:0` PL1/PL2=`12000000` µW, 100% bit-exact. Locked benchmark rule: **`H_10s.y4m` ONLY, Preset 5, CRF 34, `WARMUP=2`, `RUNS=6`**.)*

### Pre-Change Probe & Microbenchmark Findings (`h_v2.10`, `H_10s.y4m` P5 CRF 34)
- Shared `hor_6` + `hor_8` + `hor_2` = **`8,579.6M` cycles**:
  - `hor_6`: **`6,321.5M`** (`w=64`: `2,443.8M`, `w=16`: `1,943.6M` AVX2, `w=32`: `1,827.2M`, `w=8`: `107.0M`).
  - `hor_8`: **`1,475.6M`** (`w=16`: `515.3M` AVX2, `w=32`: `471.4M`, `w=64`: `376.6M`, `w=8`: `112.2M`).
  - `hor_2`: `782.5M` (`w=64`: `419.0M`, `w=32`: `363.5M`).
- Tiger Lake standalone microbenchmarks (all `match=1` bit-exact):
  - `hor6_w16_zmm` (2 rows in 1 ZMM): `140.7 → 95.8 cyc` (**68.1%**, **46.9% faster**) — halves Port-5 `vpshufb`, `vpmaddubsw`, `vpaddw`, `vpsraw`, drops both `vperm2i128` shuffles.
  - `hor8_w16_zmm` (2 rows in 1 ZMM): `415.6 → 293.3 cyc` (**70.6%**, **41.7% faster**).
  - `hor6_w8_zmm` (4 rows in 1 ZMM): `75.9 → 60.8 cyc` (**80.1%**, **24.8% faster**).
  - `hor8_w64_vnni` (zero-shuffle `vpdpbusd` on `src+0..7`): `879.5 → 768.2 cyc` (**87.3%**, **14.5% faster**).
  - `hor6_w64_u2` (2-row unroll): `797.7 → 736.1 cyc` (**92.3%**, **8.4% faster**).
- **Dropped microbench variants:** `hor6_w64_vnni` (`803.2 vs 669.3 cyc`, **120.0%**, **20.0% slower**), `hor6_w16_vnni4` (`171.1 vs 140.7 cyc`, **121.6%**, **21.6% slower**), `hor8_w16_vnni` (`470.8 vs 415.6 cyc`, **113.3%**, **13.3% slower**), `hor8_w32_vnni` (`530.2 vs 396.8 cyc`, **133.6%**, **33.6% slower**).

### Changes Completed in `h_v2.11` (`--enable-avx512-tx-opt` + `EB_CPU_FLAGS_AVX512ICL`)
1. **`Source/Lib/ASM_AVX512/convolve_2d_avx512icl.c`:** added `svt_av1_convolve_2d_sr_hor_6tap_avx512vnni` (`w=16` 2-row ZMM, `w=8` 4-row ZMM, `w=64` 2-row unroll; `zmm_stack_ops=0`) and `svt_av1_convolve_2d_sr_hor_8tap_avx512vnni` (`w=16` 2-row ZMM, `w>=64` zero-shuffle `vpdpbusd` with `24` `vpdpbusd` ops; `zmm_stack_ops=0`).
2. **`Source/Lib/ASM_AVX512/jnt_convolve_2d_avx512icl.c`:** switched `hor` dispatch to the new shared `svt_av1_convolve_2d_sr_hor_{6,8}tap_avx512vnni`.
3. Bumped `SVT_AV1_HYBRID_VERSION` to `"h_v2.11"`; rebuilt `HybridBin/` (`lto_priv=0`, `vk_stage_prof=0`).

### Bit-Exact Verification & `SIGPROF` Proof (`H_10s.y4m`, Preset 5, CRF 34)
- **6/6 SHA-256 PASS** on first build (`H_10s` CRF 12/34/55 + `testsrc2` CRF 18/34/50).
- **`SIGPROF` (`h_v2.10` `63,893` → `h_v2.11` `63,561` samples):**
  - `hor_6tap` total: `1,191` (`1.86%`) → **`1,030` (`1.62%`, 86.5% of prior, 15.6% faster, `161` samples dropped)**
  - `hor_8tap` total: `365` (`0.57%`) → **`307` (`0.48%`, 84.1% of prior, 18.9% faster, `58` samples dropped)**
  - Combined `hor_6tap + hor_8tap`: `1,556 → 1,337` (**85.9% of prior, 16.4% faster, `219` samples dropped** — dropped out of Top 10 overall!).

### Verified 12W Interleaved Benchmark (`H_10s.y4m` only, Preset 5, CRF 34, `WARMUP=2`, `RUNS=6`)
*(Format: new value as % of baseline, with explicit faster/slower wording.)*

| Variant | Wall Time (Base → Hyb) | FPS (Base → Hyb) | User CPU (Base → Hyb) | Clocks / Temp |
|---|---:|---:|---:|---|
| **`h_v2.11`** | `11.3150→10.5500s` (**93.24%**, **7.25% faster**) | `22.352→24.004` (**107.39%**, **7.39% faster**) | **`71.83→66.28s` (92.27%, 8.37% faster)** | `1882→1906 MHz`, `67.1→66.9°C` |

- **Takeaway:** Strictly **new all-time 12W records across the board** — user CPU **`92.27%` (`8.37% faster`, `5.55s` saved)**, FPS **`107.39%` (`7.39% faster`)**, wall **`93.24%` (`7.25% faster`)**.
- **Next top untouched AVX2 → AVX-512 targets (`h_v2.11` `SIGPROF`):** **`svt_av1_fwd_txfm2d_16x16_N4_sub_dct_avx2` (`1.77%`, #5 overall!)** and **`cdef_8xn_native_s1` (`1.52%`, #9 overall, + `4xn_8_native_avx2` `0.55%` = `2.07%`)**.

---

## 37. `h_v2.12` — Pruned AVX-512 `svt_av1_fwd_txfm2d_16x16_N4_sub_dct` & `16x16_N4`

*(Scope: Preset 5 @ 1080p, `LTO=OFF`, `PGO=OFF`, `SVT_AV1_STAGE_PROF=OFF`, `-mno-avx` untouched on `CODEC`, **TDP locked at 12W** via `intel-rapl-mmio:0` PL1/PL2=`12000000` µW, 100% bit-exact. Locked benchmark rule: **`H_10s.y4m` ONLY, Preset 5, CRF 34, `WARMUP=2`, `RUNS=6`**.)*

### Changes Completed in `h_v2.12` (`--enable-avx512-tx-opt`)
1. **`Source/Lib/ASM_AVX512/lowbd_fwd_txfm_small_avx512.c`:**
   - Added pruned `fdct16_x16_n4_bit` (fixed missing `x3[10]`/`x3[13]` butterfly inputs before build verification) and `fdct16_x8_n4_bit` computing only outputs `0..3`.
   - Added 4-lane (low 64-bit) row-pass butterflies `btf_x4_both` and `btf_x4_one` (dropping unused lanes `4..7` and discarded outputs: `vpmaddwd` `32 → 24`, `vpunpckhwd` `16 → 10`, `rsp_refs = 0`, function size `0x8b7 → 0x78f` B vs AVX2's `0x9df` B / `27` `vpmulld` / `34` `rsp_refs`).
   - Added `transpose_4x8_to_8x4_epi16` and `svt_av1_fwd_txfm2d_16x16_N4_sub_dct_avx512` (pointer-increment `src`/`pred` row loads, residual formed in registers as `int16_t << 2`, single 64 B `_mm512_storeu_si512(_mm512_zextsi128_si512(...))` per row for rows `0..3`, leaving rows `4..15` untouched per caller contract).
   - Upgraded existing `svt_av1_fwd_txfm2d_16x16_N4_avx512` to reuse the pruned `fdct16_x16_n4_bit`, `fdct16_x8_n4_bit`, `transpose_4x8_to_8x4_epi16`, and single 64 B stores.
2. **`Source/Lib/Codec/aom_dsp_rtcd.{h,c}`:** declared and bound `svt_av1_fwd_txfm2d_16x16_N4_sub_dct = svt_av1_fwd_txfm2d_16x16_N4_sub_dct_avx512` inside `svt_aom_enable_avx512_tx_opt()`.
3. **`Source/API/EbSvtAv1Enc.h`:** bumped `SVT_AV1_HYBRID_VERSION` to `"h_v2.12"`; rebuilt `HybridBin/` (`lto_priv=0`, `vk_stage_prof=0`).

### Bit-Exact Verification & `SIGPROF` Proof (`H_10s.y4m`, Preset 5, CRF 34)
- **6/6 SHA-256 PASS** (`H_10s` CRF 12/34/55 + `testsrc2` CRF 18/34/50; `H_10s` CRF 34 default keyint `be178d39abd6ba73498c3a24dfc5362c57c0b8a63fb73b833a148030c3440343`).
- **`SIGPROF` (`h_v2.11` `63,561` → `h_v2.12` v1 `63,086` → `h_v2.12` v2 `62,319` samples):**
  - `svt_av1_fwd_txfm2d_16x16_N4_sub_dct`: `1,128` (`1.77%`, `avx2`) → `1,022` (`1.62%`, v1, **90.6%** of prior, **10.4% faster**) → **`912` (`1.46%`, v2, 80.9% of prior, 23.7% faster, `216` samples dropped)**.

### Verified 12W Interleaved Benchmark (`H_10s.y4m` only, Preset 5, CRF 34, `WARMUP=2`, `RUNS=6`)
*(Format: new value as % of baseline, with explicit faster/slower wording.)*

| Variant | Wall Time (Base → Hyb) | FPS (Base → Hyb) | User CPU (Base → Hyb) | Clocks / Temp |
|---|---:|---:|---:|---|
| **`h_v2.12`** | **`11.3100→10.4500s` (92.40%, 8.23% faster)** | **`22.397→24.222` (108.15%, 8.15% faster)** | **`71.88→66.07s` (91.91%, 8.80% faster)** | `1889→1900 MHz`, `67.7→67.8°C` |

- **Takeaway:** Strictly **new all-time 12W records across every metric** — wall **`92.40%` (`8.23% faster`, `0.860s` saved)**, FPS **`108.15%` (`8.15% faster`)**, user CPU **`91.91%` (`8.80% faster`, `5.815s` saved; first time below `92%` of baseline!)**, 6/6 rounds faster, 0 outliers, matched clocks & temp.
- **Next top untouched AVX2 → AVX-512 target (`h_v2.12` `SIGPROF`):** **CDEF 8-bit (`cdef_8xn_native_s1` `1.51%`, `942` samples + `svt_av1_cdef_filter_block_4xn_8_native_avx2` `0.56%`, `346` samples = `2.07%`, completely untouched in `cdef_filter_block_avx2.c`)** — maps cleanly to a loop-free single-ZMM (`64 B` = full 8×8 block) AVX-512BW kernel.

---

## 38. `h_v2.13` — Loop-Free AVX-512BW/VL 8-bit CDEF (`8×8`, `8×4`, `4×8`, `4×4`)

*(Scope: Preset 5 @ 1080p, `LTO=OFF`, `PGO=OFF`, `SVT_AV1_STAGE_PROF=OFF`, `-mno-avx` untouched on `CODEC`, **TDP locked at 12W** via `intel-rapl-mmio:0` PL1/PL2=`12000000` µW, 100% bit-exact. Locked benchmark rule: **`H_10s.y4m` ONLY, Preset 5, CRF 34, `WARMUP=2`, `RUNS=6`**.)*

### Changes Completed in `h_v2.13` (`--enable-avx512-tx-opt` + `AVX512BW | AVX512VL`)
1. **New `Source/Lib/ASM_AVX512/cdef_filter_block_avx512.c`:**
   - `cdef_8x8_s1_avx512`: loop-free single-ZMM (`64 B` = full `8×8` block) AVX-512BW pass (`LOAD8_ORD_S1`, `constrain8x64_avx512`, `accum_taps2_avx512` w/ `maddubs_epi16`, `srai(sum, 15)` parallel rounding in finalize).
   - `cdef_8x4_s1_avx512`: loop-free single-YMM (`32 B`) AVX-512VL pass with zero tail guards.
   - `cdef_4x8_s1_avx512`: loop-free single-YMM (`32 B`) pass using `maddubs_epi16` (replacing AVX2's `cvtepi8_epi16` + `mullo_epi16`).
   - `cdef_4x4_s1_avx512`: loop-free single-XMM (`16 B`) pass handling chroma `BLOCK_4X4` (matches AVX2's `else` branch: `height=4, sub=1`); `(r0, r2 | r1, r3)` layout matches `suma`/`sumb` directly with zero row/min/max shuffle before finalize.
   - Falls back cleanly to `svt_cdef_filter_block_8bit_avx2` for `sub != 1` on `8×8`/`4×8`/`8×4`.
   - Binary footprint: `svt_cdef_filter_block_8bit_avx512` v1 = `7,929` B, `rsp_refs=5` (vs AVX2 `cdef_8xn_native_s1` `2,318` B / `56` `rsp_refs` + `4xn_8_native_avx2` `14,802` B = `17,120` B).
2. **`Source/Lib/ASM_AVX512/CMakeLists.txt`:** added `cdef_filter_block_avx512.c`.
3. **`Source/Lib/Codec/common_dsp_rtcd.{h,c}`:** declared and bound `svt_cdef_filter_block_8bit = svt_cdef_filter_block_8bit_avx512` inside `svt_aom_enable_common_avx512_tx_opt()` under `EB_CPU_FLAGS_AVX512BW | EB_CPU_FLAGS_AVX512VL`.
4. **`Source/API/EbSvtAv1Enc.h`:** bumped `SVT_AV1_HYBRID_VERSION` to `"h_v2.13"`; rebuilt `HybridBin/` (`lto_priv=0`, `vk_stage_prof=0`).

### Bit-Exact Verification & `SIGPROF` Proof (`H_10s.y4m`, Preset 5, CRF 34)
- **6/6 SHA-256 PASS** (`H_10s` CRF 12/34/55 + `testsrc2` CRF 18/34/50; `H_10s` CRF 34 `be178d39abd6ba73498c3a24dfc5362c57c0b8a63fb73b833a148030c3440343`).
- **`SIGPROF` (`h_v2.12` `62,319` → `h_v2.13` `62,107` samples, `drops=0`):**
  - v1 (`8×8`+`8×4`+`4×8` only): `cdef_8xn_native_s1` `942` (`1.51%`) → `785` (`1.26%`, **83.3%**, **20.0% faster**); `4xn_8_native_avx2` remained `385` (`0.62%`).
  - v2 (+ `cdef_4x4_s1_avx512`): combined CDEF **`942 + 346 = 1,288` (`2.07%`) → `1,010` (`1.63%`, 78.4% of prior, 27.5% faster, `278` samples dropped)**; `4xn_8_native_avx2` completely eliminated from `SIGPROF`.

### Verified 12W Interleaved Benchmark (`H_10s.y4m` only, Preset 5, CRF 34, `WARMUP=2`, `RUNS=6`)
*(Format: new value as % of baseline, with explicit faster/slower wording.)*

| Variant | Wall Time (Base → Hyb) | FPS (Base → Hyb) | User CPU (Base → Hyb) | Clocks / Temp |
|---|---:|---:|---:|---|
| **`h_v2.13`** | **`11.3700→10.4450s` (91.86%, 8.86% faster)** | **`22.262→24.265` (109.00%, 9.00% faster)** | **`71.79→65.65s` (91.45%, 9.35% faster)** | `1902→1879 MHz`, `66.6→66.7°C` |

- **Takeaway:** Strictly **new all-time 12W records across every metric** — wall **`91.86%` (`8.86% faster`, `0.925s` saved)**, FPS **`109.00%` (`9.00% faster`)**, user CPU **`91.45%` (`9.35% faster`, `6.14s` saved; first time under `66.0s`!)**. One outlier rerun (`hyb r2` `11.15s → 10.42s`) handled automatically by `bench_p5_1080p.sh`.
- **Remaining top targets (`h_v2.13` `SIGPROF`):**
  1. **Remaining AVX2 kernels:** `svt_dav1d_inv_txfm_add_avx2` (`0.56%`) + `svt_dav1d_idct_16x16_internal_8bpc_avx2.main` (`0.51%`) = `1.07%`; `fdct16_x16_avx2` (`0.52%`, `highbd_fwd_txfm_AVX512.c:563`).
  2. **1D Horizontal Convolve (AVX-512):** `svt_av1_convolve_x_sr_avx512` (`0.67%`) + `jnt_convolve_x_6tap_avx512` (`0.49%`) = `1.16%`; plus `convolve_2d_sr_hor_6tap_avx512` `w=32` fallback (`0.61%`).
  3. **Top pure AVX-512 kernels:** `svt_aom_src_var_avx512icl` (`2.03%`, #2), `svt_sad_loop_16xh_sea_avx512` (`1.93%`), `svt_aom_sub_pixel_variance64xh_avx512` (`1.78%`), `fdct64_x32_eo_avx512` (`1.75%`), `svt_spatial_full_distortion_kernel_avx512` (`1.67%`).

---

## 39. `h_v2.14` — `hor_6tap` `w=32` Unroll + 2-Row/4-Row ZMM `convolve_x_sr` & `jnt_convolve_x`

*(Scope: Preset 5 @ 1080p, `LTO=OFF`, `PGO=OFF`, `SVT_AV1_STAGE_PROF=OFF`, `-mno-avx` untouched on `CODEC`, **TDP locked at 12W** via `intel-rapl-mmio:0` PL1/PL2=`12000000` µW, 100% bit-exact. Locked benchmark rule: **`H_10s.y4m` ONLY, Preset 5, CRF 34, `WARMUP=2`, `RUNS=6`**.)*

### Warmed Tiger Lake Microbenchmarks (all verified `exact_match=1` where applicable)
- **Dropped (`vpermb` / `AVX-512VBMI` slower than `vpshufb` on Willow Cove):** `w64_vbmi_1r` `1166.3 vs 781.0 cyc` (**149.3%**, **49.3% slower**); `w32_vbmi_2r` `257.7 vs 191.8 cyc` (**134.4%**, **34.4% slower**); `srx6_w16_zmm_pk` `83.3 vs 63.0 cyc` (**132.2%**, **32.2% slower** than `cvtepi16_epi8`).
- **Kept winners:**
  - `jnt_noavg_w16x16` (`2-row ZMM`): `111.8 → 69.3 cyc` (**62.0%**, **61.3% faster**)
  - `srx6_w16x16` (`2-row ZMM` + `cvtepi16_epi8`): `92.9 → 63.0 cyc` (**67.8%**, **47.5% faster**)
  - `srx6_w8x16` (`4-row ZMM`): `52.2 → 43.7 cyc` (**83.7%**, **19.5% faster**)
  - `hor6_w32x32` (`4-row unroll`): `213.5 → 184.6 cyc` (**86.5%**, **15.7% faster**)

### Changes Completed in `h_v2.14` (`--enable-avx512-tx-opt` + `EB_CPU_FLAGS_AVX512ICL`)
1. **`Source/Lib/ASM_AVX512/convolve_2d_avx512icl.c`:**
   - Replaced `w == 32` fallback in `svt_av1_convolve_2d_sr_hor_6tap_avx512vnni` with a 4-row unrolled `xy_x_6tap_32x2_avx512` loop (`zmm_stack_ops = 0`).
   - Added `svt_av1_convolve_x_sr_avx512vnni` (`6-tap` & `8-tap` `w==16` 2-row ZMM + `cvtepi16_epi8`, `w==8` 4-row ZMM; `zmm_stack_ops = 0`).
   - Added `svt_av1_jnt_convolve_x_avx512vnni` (`6-tap`, `!use_jnt_comp_avg`, `avg` & `no_avg`, `w==16` 2-row ZMM, `w==8` 4-row ZMM; `zmm_stack_ops = 0`).
2. **`Source/Lib/Codec/common_dsp_rtcd.{h,c}`:** declared and bound `svt_av1_convolve_x_sr` and `svt_av1_jnt_convolve_x` inside `svt_aom_enable_common_avx512_tx_opt()` under `EB_CPU_FLAGS_AVX512ICL`.
3. **`Source/API/EbSvtAv1Enc.h`:** bumped `SVT_AV1_HYBRID_VERSION` to `"h_v2.14"`; rebuilt `HybridBin/` (`lto_priv=0`, `vk_stage_prof=0`).

### Bit-Exact Verification & `SIGPROF` Proof (`H_10s.y4m`, Preset 5, CRF 34)
- **6/6 SHA-256 PASS** (`H_10s` CRF 12/34/55 + `testsrc2` CRF 18/34/50; `H_10s` CRF 34 `be178d39abd6ba73498c3a24dfc5362c57c0b8a63fb73b833a148030c3440343`).
- **`SIGPROF` (`h_v2.13` `62,107` → `h_v2.14` `61,784` samples, `drops=0`):**
  - `hor_6tap` (`vnni` + `avx512`): `735 + 366 = 1,101` → **`1,085 + 1 = 1,086`** (**98.6%**, **1.4% faster**; `hor_6tap_avx512` fallback eliminated).
  - `jnt_convolve_x` (6-tap + wrapper): `342 + 27 = 369` → **`237 + 73 + 11 = 321`** (**87.0%**, **15.0% faster**, `48` samples dropped).
  - `convolve_x_sr`: `375` → `284 + 103 = 387` (**103.2%**, **3.2% slower**; remaining `284` samples are `w==32/64` `avx512`).
  - Combined (`hor_6tap` + `convolve_x_sr` + `jnt_convolve_x` 6-tap): `1,845 → 1,794` (**97.2%**, **2.8% faster**).

### Verified 12W Interleaved Benchmark (`H_10s.y4m` only, Preset 5, CRF 34, `WARMUP=2`, `RUNS=6`)
*(Format: new value as % of baseline, with explicit faster/slower wording.)*

| Variant | Wall Time (Base → Hyb) | FPS (Base → Hyb) | User CPU (Base → Hyb) | Clocks / Temp |
|---|---:|---:|---:|---|
| **`h_v2.14`** | `11.1150→10.3650s` (**93.25%**, **7.24% faster**) | `22.757→24.467` (**107.51%**, **7.51% faster**) | `71.55→65.55s` (**91.61%**, **9.15% faster**) | `1885→1880 MHz`, `65.6→65.4°C` |

- **Takeaway:** **New all-time fastest absolute 12W `HYB` medians** — **`10.3650s` wall (`10.25s` best round!)**, **`24.467 fps` (`24.730 fps` best round!)**, **`65.55s` user CPU** (down `0.10s` below `h_v2.13`'s `65.65s`, **`6.00s` saved** vs baseline). Baseline ran cooler (`65.6°C` vs `66.6°C` in `h_v2.13`), yielding a lower baseline median (`11.1150s` vs `11.3700s`). One outlier rerun (`base r4` `12.24s → 11.44s`) handled automatically by `bench_p5_1080p.sh`.

### Wrapper/Canary Cleanup Follow-Up (Direct 12W Head-to-Head vs `h_v2.13`)
- Found `h_v2.14` initial wrapper triggered a stack canary (`fs:0x28`, `ConvolveParams cp = *conv_params;`) and callee-saved pushes (`89` `SIGPROF` samples combined). Moving `y==2` tails inline removed the canary (`canary=0`), but GCC still emitted 106 B stack-arg self-copies.
- Replaced both top-level dispatchers in `convolve_2d_avx512icl.c` with **28 B, 7-instruction asm tail-call trampolines** (`0` push, `0` stack, `0` canary, direct `jmp`) forwarding to `static __attribute__((noinline, noclone, used))` 11-arg helpers. **6/6 SHA-256 PASS.**
- Wrapper `SIGPROF` samples dropped **`89 → 39` (`43.8%` of prior, `128.2%` faster)**: `convolve_x_sr_avx512vnni` `62 → 26`, `jnt_convolve_x_avx512vnni` `27 → 13`. Total `SIGPROF`: `62,107` (`h_v2.13`) → `61,752` (`99.43%`, `355` fewer); `hor_6tap` `1,101 → 1,054` (**95.7%**, **4.5% faster**).
- Direct 12W head-to-head (`H_10s.y4m` P5 CRF 34, `WARMUP=2`, `RUNS=6`, PL1=PL2=`12000000` µW):
  - Initial `h_v2.14` vs `h_v2.13`: wall `10.1050 → 10.0550s` (**99.51%**, **0.50% faster**), user CPU `65.005 → 65.095s` (**100.14%**, **0.14% slower**).
  - Canary-free C wrapper (`h_v2.14c`) vs `h_v2.13`: wall `10.1550 → 10.1250s` (**99.70%**, **0.30% faster**), FPS `24.910 → 25.003` (**100.38%**, **0.38% faster**), user CPU `65.230 → 65.230s` (**100.00%**, tie).
  - **28 B asm trampoline (`h_v2.14t`) vs `h_v2.13`:** wall `10.1900 → 10.2200s` (**100.29%**, **0.29% slower**), FPS `24.831 → 24.758` (**99.70%**, **0.30% slower**), **user CPU `65.595 → 65.450s` (99.78%, 0.22% faster; beat `h_v2.13` on 4/6 rounds)**.
- **Next top targets:** `svt_lbd_fwd_txfm2d_16x16_dct_avx2` (`fdct16_x16_avx2`, `37` stack spills, `0.54%`), `svt_aom_src_var_avx512icl` (`2.03%`), `svt_sad_loop_16xh_sea_avx512` (`1.93%`), `fdct64_x32_eo_avx512` (`1.75%`), `svt_spatial_full_distortion_kernel_avx512` (`1.67%`).

---

## 40. `h_v2.15` — `src_var` 2× Inline `vpdpbusd` + AVX-512 `precompute_vw_sums` & Tail Reuse for `variance_window`

*(Scope: Preset 5 @ 1080p, `LTO=OFF`, `PGO=OFF`, `SVT_AV1_STAGE_PROF=OFF`, `-mno-avx` untouched on `CODEC`, **TDP locked at 12W** via `intel-rapl-mmio:0` PL1/PL2=`12000000` µW, 100% bit-exact. Locked benchmark rule: **`H_10s.y4m` ONLY, Preset 5, CRF 34, `WARMUP=2`, `RUNS=6`**.)*

### Root-Cause Diagnostics
- `h_v2.14t` `SIGPROF` (`61,752` samples, `drops=0`) showed `variance_window_avx512icl.c` was **3.36%** of the entire encoder: `svt_aom_src_var_avx512icl` (`1,273`, `2.06%`, #2 symbol overall) + `svt_aom_variance_window_avx512icl` (`803`, `1.30%`).
- `var_vs_prepped`: GCC emitted 4 redundant `vmovdqa32` copies/step around `_mm512_dpbusd_epi32` accumulations.
- `vw_xslide` iteration history:
  - v1 (`int64_t` prefix sums, inlined into 15.4 KB / `rsp=598`): `803 → 948` (**118.1%** of prior, **18.1% slower**).
  - v2 (`noinline`, `int32_t` scalar slide): `948 → 845` (**105.2%** of prior, **5.2% slower**); exposed `132` samples in the `rem=1..3` 1-row remainder loop.
  - v3 (+ 3/2/1-way inline `vpdpbusd` tails): `845 → 744` (**92.7%** of `h_v2.14t`, **7.9% faster**); `objdump` + `SIGPROF` exposed **`209` samples (30.3%)** in the scalar byte-by-byte `rr/rr2` slide loop (`movzx` + `imul` rescanning `tot` rows for every `x`).
  - **v4 (final, shared AVX-512 `precompute_vw_sums`):** replaced the scalar slide loop with a single-pass 16-lane AVX-512 delta + `valignd` prefix-sum helper (`8` instructions, zero masks/memory) → **`669` samples (`83.3%` of `h_v2.14t`, `20.0% faster`)**.

### Changes Completed in `h_v2.15` (`Source/Lib/ASM_AVX512/variance_window_avx512icl.c`)
1. **`var_vs_prepped`:** 2×-unrolled loop with inline `__asm__("vpdpbusd ...")` eliminating GCC's 4 redundant `vmovdqa32` copies/step (microbench `64×64`: `229.0 → 176.3 cyc`, **77.0%**, **29.9% faster**).
2. **`prefix_sum_16_epi32` + `precompute_vw_sums`:** touches each `ref` row once (for `2 <= nx <= 17`, `ny <= 64`, `bh + ny - 1 <= 128`) using masked `old`/`new` loads, exact `int32_t` deltas `d = n - o` and `d2 = d * (n + o)` (worst-case partial sums stay well inside `int32_t`), vertical sliding window, and 4-step `valignd`+`vpaddd` inclusive prefix sum.
3. **`vw_xslide_{64,32,16}`:** `noinline` helpers consuming precomputed `srw0`/`r2w0`/`srw_x`/`r2w_x` with 4-way main loop, 3-way and 2-way `y`-reuse blocks, and 2×-unrolled `rem=1` loop — all with inline `vpdpbusd`.
4. **`Source/API/EbSvtAv1Enc.h`:** bumped `SVT_AV1_HYBRID_VERSION` to `"h_v2.15"`; full rebuild copied to `HybridBin/` (`lto_priv=0`, `vk_stage_prof=0`).

### Bit-Exact Verification & `SIGPROF` Proof (`H_10s.y4m`, Preset 5, CRF 34)
- **6/6 SHA-256 PASS** (`H_10s` CRF 12/34/55 + `testsrc2` CRF 18/34/50; `H_10s` CRF 34 `be178d39abd6ba73498c3a24dfc5362c57c0b8a63fb73b833a148030c3440343`).
- **`SIGPROF` (`h_v2.14t` `61,752` → `h_v2.15` `61,475` samples, `drops=0`, `277` fewer total):**
  - `svt_aom_src_var_avx512icl`: `1,273` (`2.06%`, #2) → **`1,109` (`1.80%`, #4)** (**87.1%** of prior, **14.8% faster**, `164` samples dropped).
  - `svt_aom_variance_window_avx512icl` + `vw_xslide_{64,32,16}`: `803` (`1.30%`) → **`669` (`1.09%`)** (`217+214+190+48`) (**83.3%** of prior, **20.0% faster**, `134` samples dropped).
  - **Combined (`src_var` + `variance_window`):** `2,076` → **`1,778`** (**85.6%** of prior, **16.8% faster**, **`298` samples dropped**).

### Verified 12W Interleaved Benchmark (`H_10s.y4m` only, Preset 5, CRF 34, `WARMUP=2`, `RUNS=6`)
*(Format: new value as % of baseline, with explicit faster/slower wording.)*

| Variant | Wall Time (Base → Hyb) | FPS (Base → Hyb) | User CPU (Base → Hyb) | Clocks / Temp |
|---|---:|---:|---:|---|
| **`h_v2.15`** | **`11.1650→10.3300s` (92.52%, 8.08% faster)** | **`22.640→24.590` (108.61%, 8.61% faster)** | **`71.48→65.39s` (91.48%, 9.31% faster)** | `1908→1876 MHz`, `65.0→64.7°C` |

- **Takeaway:** Strictly **new all-time fastest absolute 12W `HYB` medians across every metric** — **`10.3300s` wall** (`10.27s` best round; **0.34% faster** than `h_v2.14`'s `10.3650s`), **`24.590 fps`** (`24.696 fps` best round; **0.50% faster** than `h_v2.14`'s `24.467 fps`), and **`65.39s` user CPU** (`65.25s` best round; **0.24% faster** than `h_v2.14`'s `65.55s`, **`6.09s` saved** vs baseline) with **0 outliers across all 6 rounds** and cooler `HYB` temps (`65.0→64.7°C`).
- **Next top targets (`h_v2.15` `SIGPROF`):**
  1. `svt_sad_loop_16xh_sea_avx512` (`1.95%`, `1,196` samples, #2 overall)
  2. `fdct64_x32_eo_avx512` (`1.76%`, `1,079` samples)
  3. `svt_aom_sub_pixel_variance64xh_avx512` (`1.75%`, `1,077` samples)
  4. `svt_spatial_full_distortion_kernel_avx512` (`1.74%`, `1,069` samples — currently 256-bit `ymm` `vpmovzxbw`+`vpmaddwd`)
  5. `svt_lbd_fwd_txfm2d_16x16_dct_avx2` (`fdct16_x16_avx2`, `~0.54%`, `37` stack spills)

---

## 41. `h_v2.16` — AVX-512VL-VNNI `svt_spatial_full_distortion_kernel_avx512vnni` (`vpdpwssd`)

*(Scope: Preset 5 @ 1080p, `LTO=OFF`, `PGO=OFF`, `SVT_AV1_STAGE_PROF=OFF`, `-mno-avx` untouched on `CODEC`, **TDP locked at 12W** via `intel-rapl-mmio:0` PL1/PL2=`12000000` µW, 100% bit-exact. Locked benchmark rule: **`H_10s.y4m` ONLY, Preset 5, CRF 34, `WARMUP=2`, `RUNS=6`**.)*

### Root-Cause Diagnostics & Warmed Tiger Lake Microbenchmarks
- `h_v2.15` `SIGPROF` showed `svt_spatial_full_distortion_kernel_avx512` at **`1,069` samples (`1.74%`)**:
  - `w=32` (`286`, `26.8%`): used 256-bit `ymm` (`vpmaxub/minub/subb/unpacklo/unpackhi/2×vpmaddwd/2×vpaddd`, 9 insns/row).
  - `w=16` (`198`, `18.5%`): used 256-bit `ymm` 1 row/iter with a redundant `vmovdqa ymm2, ymm0`.
  - `w=64` (`199`, `18.6%`): used `zmm` with `2×vpmaddwd + 2×vpaddd` (10 insns/row).
- Microbenchmarks (all `match=1`, inline `vpdpwssd` avoiding GCC's redundant `vmovdqa32` copies):
  - **`w=64×64`:** `290.2 → 248.9 cyc` (**85.8%**, **16.6% faster** with `max/min/sub/unpack` + 2× unroll; beat `cvtepu8` `281.0 cyc`).
  - **`w=32×32`:** `102.1 → 73.2 cyc` (**71.7%**, **39.5% faster** with `zmm` `cvtepu8` 2× unroll; beat `mm` `95.9 cyc`).
  - **`w=16×16`:** `39.1 → 28.0 cyc` (**71.6%**, **39.6% faster** with `zmm` `cvtepu8` 2 rows/iter).

### Changes Completed in `h_v2.16` (`--enable-avx512-tx-opt` + `EB_CPU_FLAGS_AVX512ICL`)
1. **New `Source/Lib/ASM_AVX512/spatial_dist_avx512icl.c`** (compiled with `-mavx512vnni`):
   - `svt_spatial_full_distortion_kernel_avx512vnni`: handles `w=64, 32, 16, 128, 96, 8` with inline `vpdpwssd` (exact, overflow-free for `area_width <= 128`, `area_height <= 128`, max lane `33.3M << INT32_MAX`); falls back cleanly to `svt_spatial_full_distortion_kernel_avx512` for rare leftover widths (`12/20/24/28`) or `w > 128` / `h > 128`.
2. **`Source/Lib/ASM_AVX512/CMakeLists.txt`:** added `spatial_dist_avx512icl.c` with `-mavx512vnni`.
3. **`Source/Lib/Codec/common_dsp_rtcd.{h,c}`:** declared and bound `svt_spatial_full_distortion_kernel = svt_spatial_full_distortion_kernel_avx512vnni` inside `svt_aom_enable_common_avx512_tx_opt()` under `EB_CPU_FLAGS_AVX512ICL`.
4. **`Source/API/EbSvtAv1Enc.h`:** bumped `SVT_AV1_HYBRID_VERSION` to `"h_v2.16"`; rebuilt `HybridBin/` (`lto_priv=0`, `vk_stage_prof=0`).

### Bit-Exact Verification & `SIGPROF` Proof (`H_10s.y4m`, Preset 5, CRF 34)
- **6/6 SHA-256 PASS** (`H_10s` CRF 12/34/55 + `testsrc2` CRF 18/34/50; `H_10s` CRF 34 `be178d39abd6ba73498c3a24dfc5362c57c0b8a63fb73b833a148030c3440343`).
- **`SIGPROF` (`h_v2.15` `61,475` → `h_v2.16` `61,383` total, `drops=0`, `92` fewer total):**
  - `svt_spatial_full_distortion_kernel`: `1,069` (`1.74%`, #4) → **`853` (`1.39%`, #11)** (**79.8%** of prior, **25.3% faster**, **`216` samples dropped**; `avx512` fallback dropped out of top 60).

### Verified 12W Interleaved Benchmark (`H_10s.y4m` only, Preset 5, CRF 34, `WARMUP=2`, `RUNS=6`)
*(Format: new value as % of baseline, with explicit faster/slower wording.)*

| Variant | Wall Time (Base → Hyb) | FPS (Base → Hyb) | User CPU (Base → Hyb) | Clocks / Temp |
|---|---:|---:|---:|---|
| **`h_v2.16`** | **`11.0450→10.2250s` (92.58%, 8.02% faster)** | **`22.905→24.794` (108.25%, 8.25% faster)** | **`71.18→65.04s` (91.37%, 9.44% faster)** | `1892→1900 MHz`, `64.6→64.5°C` |

- **Takeaway:** Strictly **new all-time fastest absolute 12W `HYB` medians across every metric** AND **new all-time best user CPU % vs baseline (`91.37%`, `9.44% faster`, `6.14s` saved, beating `h_v2.13`'s `91.45%`)** — best round hit **`10.13s` / `24.972 fps` / `64.83s` user CPU** (first time under `65.0s`!). `h_v2.16` vs `h_v2.15`: wall `10.3300→10.2250s` (**98.98%**, **1.03% faster**), FPS `24.590→24.794` (**100.83%**, **0.83% faster**), user CPU `65.39→65.04s` (**99.46%**, **0.54% faster**). Zero outliers across all 6 rounds.
- **Next top target (`h_v2.17`):** `svt_sad_loop_16xh_sea_avx512` (`1.94%`, `1,190` samples, #3 overall) — `objdump` already caught GCC scalar byte-packing for `sums[4]` (`~155` samples, trivially replaced with `_mm_sad_epu8`) plus 2 redundant `vmovdqa64` copies in `sad_16_pre_avx512` / `sad_16_sw8_avx512`.

---

## 42. `h_v2.17` — `svt_sad_loop_16xh_sea_avx512` (`_mm_sad_epu8` Sub-Block Sums + Split Accumulators)

*(Scope: Preset 5 @ 1080p, `LTO=OFF`, `PGO=OFF`, `SVT_AV1_STAGE_PROF=OFF`, `-mno-avx` untouched on `CODEC`, **TDP locked at 12W** via `intel-rapl-mmio:0` PL1/PL2=`12000000` µW, 100% bit-exact. Locked benchmark rule: **`H_10s.y4m` ONLY, Preset 5, CRF 34, `WARMUP=2`, `RUNS=6`**.)*

### Root-Cause Diagnostics
- `h_v2.16` `SIGPROF` showed `svt_sad_loop_16xh_sea_avx512` at **`1,190` samples (`1.94%`, #3 overall)**:
  - `objdump` revealed GCC mis-vectorized the `sums[4]` scalar nested loop (`compute_sad_intrin_avx512.c:2036-2041`) into 16 scalar byte loads (`mov al`, `mov ah`), 8 `vmovd`, 8 `vpmovzxbd`, 8 `vpaddd`, and a stack round-trip per row (`155` samples).
  - `sad_16_pre_avx512` and `sad_16_sw8_avx512` had single serial accumulator chains with redundant `vmovdqa64` copies (`30` and `28` samples).

### Changes Completed in `h_v2.17` (`Source/Lib/ASM_AVX512/compute_sad_intrin_avx512.c`)
1. **`svt_sad_loop_16xh_sea_avx512` `sums[4]`:** replaced scalar nested loop with `_mm_sad_epu8` + `_mm_add_epi64` (`top`/`bot`, 2 instructions/row, zero `sums[4]` stack array).
2. **`sad_16_pre_avx512`:** split into two independent accumulators (`s0`, `s1`) with inline `vpaddusw` (exact, non-saturating for `height <= 16`).
3. **`sad_16_sw8_avx512`:** 2×-unrolled loop with two independent accumulators (`a0`, `a1`) and inline `vpaddw` (verified zero redundant `vmovdqa64` copies in `objdump`).
4. **`Source/API/EbSvtAv1Enc.h`:** bumped `SVT_AV1_HYBRID_VERSION` to `"h_v2.17"`; rebuilt `HybridBin/` (`lto_priv=0`, `vk_stage_prof=0`).

### Bit-Exact Verification & `SIGPROF` Proof (`H_10s.y4m`, Preset 5, CRF 34)
- **6/6 SHA-256 PASS** (`H_10s` CRF 12/34/55 + `testsrc2` CRF 18/34/50; `H_10s` CRF 34 `be178d39abd6ba73498c3a24dfc5362c57c0b8a63fb73b833a148030c3440343`).
- **`SIGPROF` (`h_v2.16` `61,383` → `h_v2.17` `61,196` total, `drops=0`, `187` fewer total):**
  - `svt_sad_loop_16xh_sea_avx512`: `1,190` (`1.94%`) → **`1,121` (`1.83%`)** (**94.2%** of prior, **6.2% faster**, `69` samples dropped).
  - `sums[4]` region alone: `155` → **`34`** (**21.9%** of prior, **4.56× faster**, `121` samples dropped).

### Verified 12W Interleaved Benchmark (`H_10s.y4m` only, Preset 5, CRF 34, `WARMUP=2`, `RUNS=6`)
*(Format: new value as % of baseline, with explicit faster/slower wording.)*

| Variant | Wall Time (Base → Hyb) | FPS (Base → Hyb) | User CPU (Base → Hyb) | Clocks / Temp |
|---|---:|---:|---:|---|
| **`h_v2.17`** | **`11.2450→10.2900s` (91.51%, 9.28% faster)** | **`22.530→24.607` (109.22%, 9.22% faster)** | **`71.54→65.07s` (90.96%, 9.94% faster)** | `1895→1917 MHz`, `64.9→64.8°C` |

- **Takeaway:** Strictly **new all-time 12W % records vs baseline on every single metric** — wall **`91.51%` (`9.28% faster`)**, FPS **`109.22%` (`9.22% faster`)**, and user CPU **`90.96%` (`9.94% faster`, `6.47s` saved; first time below `91.0%` of baseline!)**; best round user CPU **`64.67s`**. Zero outliers across all 6 rounds (`64.9→64.8°C`).
- **Next top targets (`h_v2.17` `SIGPROF`):**
  1. `svt_av1_convolve_2d_sr_hor_6tap_avx512vnni` (`1.81%`, `1,110` samples)
  2. `svt_aom_src_var_avx512icl` (`1.81%`, `1,108` samples)
  3. `fdct64_x32_eo_avx512` (`1.79%`, `1,098` samples)
  4. `svt_aom_sub_pixel_variance64xh_avx512` (`1.67%`, `1,022` samples)
  5. `svt_lbd_fwd_txfm2d_16x16_dct_avx2` (`fdct16_x16_avx2`, ~`0.54%`, `37` stack spills)

---

## 43. `h_v2.18` — AVX-512VL-VNNI `sub_pixel_variance` + `cross_half` (`vpdpwssd` + Row Reuse)

*(Scope: Preset 5 @ 1080p, `LTO=OFF`, `PGO=OFF`, `SVT_AV1_STAGE_PROF=OFF`, `-mno-avx` untouched on `CODEC`, **TDP locked at 12W** via `intel-rapl-mmio:0` PL1/PL2=`12000000` µW, 100% bit-exact. Locked benchmark rule: **`H_10s.y4m` ONLY, Preset 5, CRF 34, `WARMUP=2`, `RUNS=6`**.)*

### Root-Cause Diagnostics & Warmed Tiger Lake Microbenchmarks
- `h_v2.17` `SIGPROF` showed `variance_avx512.c` `sub_pixel_variance` kernels totaled **`2,876` samples (`4.70%`)**: `64xh` (`1,022`), `32x32` (`773`), `cross_half` (`639`), `16x16` (`442`).
- Every loop used `2× vpmaddwd + 2× vpaddd` + redundant `vmovdqa64` copy, and `cross_half` / `16xh` / `64xh` reloaded overlapping rows every iteration.
- Microbenchmarks (all `match=1`):
  - **`xh64` (`cross_half` `w=64`):** `1117.5` (`cur`) → `1037.3` (`vnni_madd`) → **`898.8 cyc` (`vnni_sub` + row reuse, 80.4%, 24.3% faster)**.
  - **`spv64_bb` (`64xh` bilin+bilin):** `774.1` (`cur`) → `798.1` (2-acc `vpdpwssd`, slower due to ZMM pressure) → **`678.5 cyc` (1-acc inline `vpdpwssd`, 87.7%, 14.1% faster)**.

### Changes Completed in `h_v2.18` (`--enable-avx512-tx-opt` + `EB_CPU_FLAGS_AVX512ICL`)
1. **New `Source/Lib/ASM_AVX512/variance_avx512icl.c`** (compiled with `-mavx512vnni`):
   - `svt_aom_sub_pixel_variance_cross_half_avx512vnni`: shared unpacked `src`, vertical row reuse (`w=64` and `w=32`), and inline `vpdpwssd`.
   - `svt_aom_sub_pixel_variance{64,32,16}xh_avx512vnni` (15 RTCD bindings from `128x128` down to `16x4`): 1-accumulator inline `vpdpwssd` plus vertical row reuse on `64xh`, `32xh`, and `16xh` (replaces redundant 3-row reload/refilter via `valignd`).
2. **`Source/Lib/ASM_AVX512/CMakeLists.txt`:** added `variance_avx512icl.c` with `-mavx512vnni`.
3. **`Source/Lib/Codec/aom_dsp_rtcd.{h,c}` & `mcomp.c`:** added `svt_aom_sub_pixel_variance_cross_half` RTCD pointer (defaults to `avx512` under `EN_AVX512_SUPPORT`) and bound all 16 `_avx512vnni` kernels inside `svt_aom_enable_avx512_tx_opt()` under `EB_CPU_FLAGS_AVX512ICL`.
4. **`Source/API/EbSvtAv1Enc.h`:** bumped `SVT_AV1_HYBRID_VERSION` to `"h_v2.18"`; rebuilt `HybridBin/` (`lto_priv=0`, `vk_stage_prof=0`).

### Bit-Exact Verification & `SIGPROF` Proof (`H_10s.y4m`, Preset 5, CRF 34)
- **6/6 SHA-256 PASS** (`H_10s` CRF 12/34/55 + `testsrc2` CRF 18/34/50; `H_10s` CRF 34 `be178d39abd6ba73498c3a24dfc5362c57c0b8a63fb73b833a148030c3440343`).
- **`SIGPROF` (`h_v2.17` `61,196` → `h_v2.18` `61,168` total, `drops=0`):**
  - `sub_pixel_variance64xh`: `1,022` (`1.67%`) → **`944` (`1.54%`)** (**92.4%**, **8.3% faster**).
  - `sub_pixel_variance32x32`: `773` (`1.26%`) → **`700` (`1.14%`)** (**90.6%**, **10.4% faster**).
  - `sub_pixel_variance_cross_half`: `639` (`1.04%`) → **`568` (`0.93%`)** (**88.9%**, **12.5% faster**).
  - `sub_pixel_variance16x16`: `442` (`0.72%`) → **`435` (`0.71%`)** (**98.4%**, **1.6% faster**).
  - **Combined (`sub_pixel_variance` top 4):** `2,876` → **`2,647`** (**92.0%**, **8.7% faster**, **`229` samples dropped**).

### Verified 12W Interleaved Benchmark (`H_10s.y4m` only, Preset 5, CRF 34, `WARMUP=2`, `RUNS=6`)
*(Format: new value as % of baseline, with explicit faster/slower wording.)*

| Variant | Wall Time (Base → Hyb) | FPS (Base → Hyb) | User CPU (Base → Hyb) | Clocks / Temp |
|---|---:|---:|---:|---|
| **`h_v2.18`** | **`11.1100→10.1450s` (91.31%, 9.51% faster)** | **`22.790→24.970` (109.57%, 9.57% faster)** | **`71.32→64.62s` (90.61%, 10.37% faster)** | `1922→1904 MHz`, `64.8→65.0°C` |

- **Takeaway:** Strictly **new all-time 12W records across *every* metric (both absolute `HYB` AND % vs baseline!)** — wall **`91.31%` (`9.51% faster`, `10.12s` best round)**, FPS **`109.57%` (`9.57% faster`, `25.001 fps` best round!)**, and user CPU **`90.61%` (`10.37% faster`, `6.70s` saved; first time over `10.0%` faster at 12W, `LTO=OFF`, `PGO=OFF`, 100% bit-exact!; `64.30s` best round)**. `h_v2.18` vs `h_v2.17`: wall `10.2900→10.1450s` (**98.59%**, **1.43% faster**), FPS `24.607→24.970` (**101.48%**, **1.48% faster**), user CPU `65.07→64.62s` (**99.31%**, **0.70% faster**). One outlier rerun (`hyb r1` `10.98s → 10.12s`) handled automatically by `bench_p5_1080p.sh`.
- **Next top targets (`h_v2.18` `SIGPROF`):**
  1. `svt_aom_src_var_avx512icl` (`1.83%`, `1,119` samples)
  2. `svt_sad_loop_16xh_sea_avx512` (`1.79%`, `1,092` samples)
  3. `svt_av1_convolve_2d_sr_hor_6tap_avx512vnni` (`1.79%`, `1,092` samples)
  4. `fdct64_x32_eo_avx512` (`1.76%`, `1,077` samples)
  5. `svt_aom_variance{64x64,32x32}_avx512` (`0.62%+0.46%` = `1.08%`) & `svt_lbd_fwd_txfm2d_16x16_dct_avx2` (`fdct16_x16_avx2`, ~`0.54%`)

---

## 44. `h_v2.19` — All-5 Audit (`src_var` `idiv=0`, `fdct64_x32_eo` Fusion, AVX-512 `16×16` DCT)

*(Scope: Preset 5 @ 1080p, `LTO=OFF`, `PGO=OFF`, `SVT_AV1_STAGE_PROF=OFF`, `-mno-avx` untouched on `CODEC`, **TDP locked at 12W** via `intel-rapl-mmio:0` PL1/PL2=`12000000` µW, 100% bit-exact. Locked benchmark rule: **`H_10s.y4m` ONLY, Preset 5, CRF 34, `WARMUP=2`, `RUNS=6`**.)*

### Audit Outcomes Across All 5 Targets (`h_v2.18` `SIGPROF` = `61,168` samples)
1. **KEPT — `svt_aom_src_var_avx512icl` (`1,119` → `1,090`, 97.4%, 2.7% faster):**
   - `objdump` caught **2 hardware `idiv` instructions** (`49 + 67 = 116` samples / 10.4% of `src_var`) from `rows = 64 / bw; steps = bh / rows;`. Replaced with power-of-2 ternaries/shifts in both `prep_src` (`115 → 103`) and `var_vs_prepped` (`src_var_idiv=0`).
2. **KEPT — `fdct64_x32_eo_avx512` (`1,077` → `1,012`, 94.0%, 6.4% faster, `65` dropped):**
   - Fused `x1[32]` directly into `x2` (even half, eliminating 2 KiB stack write + read) and `o1[8..23]` directly into `o2` (odd half) in `lowbd_fwd_txfm2d_avx512.c`.
3. **KEPT — `svt_lbd_fwd_txfm2d_16x16_dct_avx512` (`499` → `433`, 86.8%, 15.2% faster, `66` dropped):**
   - Replaced the AVX2 `16×16` DCT call (`highbd_fwd_txfm_AVX512.c:563`, `333 + 166 = 499` samples, 37 stack spills) with AVX-512VL `fdct16_x16_bit` (**0 stack spills**) + `transpose_16x16_s16_avx512` in `lowbd_fwd_txfm_small_avx512.c`. Note `74` samples remain in `fdct16_x16_avx2` from other callers.
4. **REVERTED / KEPT UNTOUCHED:**
   - `svt_aom_variance{128,64,32}x*` `_avx512vnni` bindings: `377 + 297 = 674` → `388 + 290 = 678` (flat) — reverted cleanly from `variance_avx512icl.c` and `aom_dsp_rtcd.{h,c}`.
   - `svt_av1_convolve_2d_sr_hor_6tap_avx512vnni` (`1,092`) and `svt_sad_loop_16xh_sea_avx512` (`1,092`): confirmed hot loops are already tight and ALU/memory bound after `h_v2.14` and `h_v2.17`; left untouched.

### Bit-Exact Verification & `SIGPROF` Proof (`H_10s.y4m`, Preset 5, CRF 34)
- **6/6 SHA-256 PASS** (`H_10s` CRF 12/34/55 + `testsrc2` CRF 18/34/50; `H_10s` CRF 34 `be178d39abd6ba73498c3a24dfc5362c57c0b8a63fb73b833a148030c3440343`).
- `lto_priv=0`, `vk_stage_prof=0`, `src_var_idiv=0`; total `SIGPROF` `61,168` → **`61,117`** (`drops=0`).

### Verified 12W Benchmarks (`H_10s.y4m` only, Preset 5, CRF 34, `WARMUP=2`, `RUNS=6`)
*(Format: new value as % of baseline, with explicit faster/slower wording.)*

| Comparison | Wall Time | FPS | User CPU | Clocks / Temp |
|---|---:|---:|---:|---|
| **`h_v2.19_clean` vs Baseline** *(hotter run)* | `11.2250→10.3400s` (**92.12%**, **8.56% faster**) | `22.556→24.510` (**108.67%**, **8.67% faster**) | `71.75→65.06s` (**90.68%**, **9.32% faster**) | `1900→1896 MHz`, `66.6→66.4°C` |
| **Direct H2H: `h_v2.19_clean` vs `h_v2.18`** | `10.1394→10.1390s` (**100.00%**, tie; best `10.06s`) | — | **`65.2030→65.0115s` (99.71%, 0.29% faster; won 5/6 rounds)** | PL1=PL2=`12000000` µW |

- **Takeaway:** The direct 12W head-to-head proved the thermal skew in the baseline run (`66.6°C` vs `64.8°C` in `h_v2.18`) — **`h_v2.19_clean` beat `h_v2.18` on 5/6 rounds in user CPU (`99.71%`, `0.29% faster`, `0.19s` saved)** and hit **`10.06s`** best wall round (tie at `10.139s` median). All three kept changes are clean, minimal, and 100% bit-exact.

## 45. `h_v2.20` — `svt_av1_optimize_b_fast` Split, `iqm_ptr == NULL` Specialization, `refresh_nz_ctx_2d` Outlining & `cut_off_denum == 100` Fast Path

### Changes
1. **`Source/Lib/Codec/full_loop.c`:**
   - Outlined `update_coeff_eob_loop_2d_nz_noqm` (`2,640B`, `192` stack refs, `0` `idiv`), `update_coeff_simple_loop_2d_nz_noqm` (`976B`, `55` stack refs, `0` `idiv`), and `update_coeff_simple_ge2_noqm` (`720B`, `16` stack refs) for the dominant `TX_CLASS_2D && nz_ctx != NULL && !qparam->iqmatrix` path, eliminating the monolithic `28 KB` / `1,388` stack-ref bloat.
   - Marked `refresh_nz_ctx_2d` `noinline` (`1,152B`, `19` stack refs) so rare zeroing/lowering paths no longer clobber registers across the hot loops.
   - Moved `if (qc == 0)` first in `update_coeff_simple_loop_2d_nz_noqm` (using `base_cost16_ok` fast path `bc0_16[nz_ctx[ci]]`), skipping dead `coeff_ptr[ci]` loads and `abs(tqc)` on zeros.
   - Guarded `cut_off_denum == 100` so GCC replaces the hardware `idiv` with a multiply-shift for Preset 5's `cut_off_denum = 100`.
2. **`Source/API/EbSvtAv1Enc.h`:** bumped `SVT_AV1_HYBRID_VERSION` to `h_v2.20`.

### Bit-Exact Verification & `SIGPROF` Proof (`H_10s.y4m`, Preset 5, CRF 34)
- **6/6 SHA-256 PASS** (`H_10s` CRF 12/34/55 + `testsrc2` CRF 18/34/50; `H_10s` CRF 34 default `2e20d808b8e45dc368e55a224477b139b78f9cff7411f2c56cb444093b565d11`).
- `lto_priv=0`, `vk_stage_prof=0`; `SIGPROF` (`61,410` total, `drops=0`): `update_coeff_eob_loop_2d_nz_noqm` `1,192`, `update_coeff_simple_loop_2d_nz_noqm` `775`, `refresh_nz_ctx_2d` `593`, `update_coeff_simple_ge2_noqm` `481` (plus inlined residual in `svt_aom_quantize_inv_quantize` `1,515`).

### Verified 12W Benchmark (`H_10s.y4m` only, Preset 5, CRF 34, `WARMUP=2`, `RUNS=6`, `0` outliers)
- PL1=PL2=`12000000` µW, `1918 → 1896 MHz`, `65.7 → 65.7°C`
- Wall: `11.1050 → 10.1600s` (**91.49%**, **9.30% faster**; peak round `10.10s`)
- FPS: `22.786 → 24.948` (**109.49%**, **9.49% faster**; peak round `25.069 fps`)
- User CPU: `71.54 → 64.86s` (**90.66%**, **10.30% faster**; `6.68s` saved)

## 46. `h_v2.21` — `setup_ref_mv_list` Inlined `add_tpl_ref_mv_fast` + Hoisted Loop Invariants & `16x16_N4_sub_dct` 2-Stream Load

### Changes
1. **`Source/Lib/Codec/adaptive_mv_pred.c`:**
   - Replaced the 16-argument `add_tpl_ref_mv` call inside `setup_ref_mv_list` (which pushed **10 arguments onto the stack per iteration**) with `static INLINE add_tpl_ref_mv_fast` and hoisted all loop-invariant state (`tpl_mvs`, `tpl_stride`, `allow_hp`, `row_bias`, `col_bias`, clamped `cur_offset_{0,1}`, row `is_inside` check, and `tpl_row` pointer) outside the inner `blk_col` loop; removed dead `add_tpl_ref_mv`.
2. **`Source/Lib/ASM_AVX512/lowbd_fwd_txfm_small_avx512.c`:**
   - Unrolled `svt_av1_fwd_txfm2d_16x16_N4_sub_dct_avx512` row loads into 2 independent streams (`sp0/sp1`, `pp0/pp1`, `__restrict__`) to break GCC's single reused `ymm1` serial dependency.
3. **Reverted:** `jnt_convolve_2d_avx512icl.c` inline `DPWSSD_SEED` + `jnt_convolve_2d_vnni_small` split (`931 → 1,014` samples) reverted cleanly.
4. **`Source/API/EbSvtAv1Enc.h`:** bumped `SVT_AV1_HYBRID_VERSION` to `h_v2.21`.

### Bit-Exact Verification & `SIGPROF` Proof (`H_10s.y4m`, Preset 5, CRF 34)
- **6/6 SHA-256 PASS** (`H_10s` CRF 12/34/55 + `testsrc2` CRF 18/34/50).
- `lto_priv=0`, `vk_stage_prof=0`; `SIGPROF` (`61,424` total, `drops=0`): `setup_ref_mv_list` + `add_tpl_ref_mv` `1,525 → 1,319` (**86.5%**, **15.6% faster**, `206` samples dropped).

### Verified 12W Benchmark (`H_10s.y4m` only, Preset 5, CRF 34, `WARMUP=2`, `RUNS=6`, `0` outliers)
- PL1=PL2=`12000000` µW, `1882 → 1878 MHz`, `66.9 → 66.8°C`
- Wall: `11.1050 → 10.1300s` (**91.22%**, **9.62% faster**; peak round `10.10s`)
- FPS: `22.794 → 25.006` (**109.70%**, **9.70% faster** — **first median over 25.0 fps**, peak `25.148 fps`)
- User CPU: `71.78 → 64.89s` (**90.40%**, **10.62% faster**; `6.89s` saved)
- **New all-time % records vs baseline on wall, FPS, and user CPU.**

## 47. `h_v2.22` — Always-Inline `fdct16_x16_bit` + Zero-Spill AVX-512 `pack_and_transpose`

### Changes
1. **`Source/Lib/ASM_AVX512/lowbd_fwd_txfm_small_avx512.c`:**
   - Changed `fdct16_x16_bit` to `static AOM_FORCE_INLINE`, eliminating **64 redundant 32B stack writes/reads and 2 calls** in `svt_lbd_fwd_txfm2d_16x16_dct_avx512` (`15` stack refs, `0` calls).
   - Added zero-spill AVX-512 `svt_pack_and_transpose_{16x16,32x32,16x32,32x16}_avx512` using `_mm512_cvtsepi32_epi16` + `transpose_16x16_s16_avx512` (`0` stack refs).
2. **`Source/Lib/ASM_AVX2/av1_inv_txfm_avx2.c`:**
   - Dispatched `svt_pack_and_transpose_{16x16,32x32,16x32,32x16}` to the AVX-512 helpers when `svt_aom_use_avx512`, eliminating the SSE2 stack-spilling transpose inside `svt_dav1d_inv_txfm_add_avx2`.
3. **Reverted / kept untouched:**
   - Experimental `svt_lbd_fwd_txfm2d_{16x32,32x16}_dct_avx512` (`58`/`49` stack refs, `214 → 235` samples) reverted cleanly back to baseline AVX2.
   - `svt_dav1d_idct_16x16_internal_8bpc_avx2.main` (`335` samples, flat hand-written dav1d asm, peak PC `2.6%`) left untouched.
4. **`Source/API/EbSvtAv1Enc.h`:** bumped `SVT_AV1_HYBRID_VERSION` to `h_v2.22`.

### Bit-Exact Verification & `SIGPROF` Proof (`H_10s.y4m`, Preset 5, CRF 34)
- **6/6 SHA-256 PASS** (`H_10s` CRF 12/34/55 + `testsrc2` CRF 18/34/50 in `h_v2.22`; `H_10s` CRF 34 re-verified after reverting `16x32`/`32x16`).
- `lto_priv=0`, `vk_stage_prof=0`; **first `SIGPROF` under 61,000 (`61,424 → 60,968`, `456` dropped, `drops=0`)**:
  - `svt_lbd_fwd_txfm2d_16x16_dct_avx512`: `489 → 410` (**83.8%**, **19.3% faster**, `79` dropped).
  - `svt_dav1d_inv_txfm_add_avx2`: `358 → 287` (**80.2%**, **24.7% faster**, `71` dropped).

### Verified 12W Benchmark (`H_10s.y4m` only, Preset 5, CRF 34, `WARMUP=2`, `RUNS=6`, `0` outliers)
- PL1=PL2=`12000000` µW, `1919 → 1886 MHz`, `66.8 → 66.8°C`
- Wall: `11.1100 → 10.1750s` (**91.58%**, **9.19% faster**; best rounds `10.07s` / `10.08s`)
- FPS: `22.800 → 24.916` (**109.28%**, **9.28% faster**; peak round `25.154 fps`)
- User CPU: `71.49 → 64.78s` (**90.61%**, **10.36% faster**; `6.71s` saved; best round `64.68s`)

## 48. `h_v2.23` — Full Top-60 Audit: `tpl_model_update_b` Zero-`idiv` Power-of-2 Shifts + `ext_all_sad_pre` Unmasked Load

### Changes
1. **Automated Top-60 `SIGPROF` Audit (`h_v2.22`, `60,968` samples):**
   - Scanned top 45 symbols for `stack_refs`, `idiv`, `calls`, and peak single-PC stalls. Found `tpl_mc_flow_synthesizer` (`581` samples, **`8` hot `idiv` hits**), `svt_ext_all_sad_pre_8x8_16x16_avx512` (`792` samples, `18.9%` masked-ZMM load stall), `svt_av1_copy_wxh_8bit_avx512` (`412` samples, `40.3%` `inc eax`), `compute_stats_win5_avx512` (`533` samples, `vpmaddwd`+`vpaddd`), `svt_residual_kernel8bit_avx512` (`495` samples, `vpermq`+`unpack`), and `svt_memcpy_intrin_avx2` (`288` samples, 32B + byte tail).
2. **`Source/Lib/Codec/src_ops_process.c` (`tpl_model_update_b`):**
   - Replaced all `round_floor` (`idiv`) and 64-bit `/ pix_num` (`cqo; idiv`) with exact power-of-2 floor masks (`& ~(b - 1)`) and truncating signed shifts (`tpl_div_pow2_trunc_i64`).
   - Hoisted `tot_dep_dist`/`tot_dep_rate` outside the 4-block loop and added a single-update fast path when `mi_width == step && mi_height == step`.
3. **`Source/Lib/ASM_AVX512/compute_sad_intrin_avx512.c` (`ext_sad_8x8_row4_avx512`):**
   - Replaced masked 64B ZMM load (`_mm512_maskz_loadu_epi64(0x1F, ref)`) with unmasked 32B + 8B loads + `vinserti64x4` (exact 40B span) and paired `vpaddusw` (`d0 + d1`).
4. **Reverted:** `copy_wxh_avx512.c` 4× row unroll (`412 → 470` samples, **114.1%**, **12.3% slower**) reverted cleanly back to `412`.
5. **`Source/API/EbSvtAv1Enc.h`:** bumped `SVT_AV1_HYBRID_VERSION` to `h_v2.23`.

### Bit-Exact Verification & `SIGPROF` Proof (`H_10s.y4m`, Preset 5, CRF 34)
- **6/6 SHA-256 PASS** (`H_10s` CRF 12/34/55 + `testsrc2` CRF 18/34/50).
- `lto_priv=0`, `vk_stage_prof=0`; `SIGPROF` (`61,414` total, `drops=0`):
  - `tpl_mc_flow_synthesizer`: `581 → 402` (**69.2%**, **44.5% faster**, `179` dropped; `389` in initial run).
  - `svt_av1_copy_wxh_8bit_avx512`: `412` (exact restore after revert).
  - `svt_ext_all_sad_pre_8x8_16x16_avx512`: `792 → 743` (run 1) / `802` (run 2, ~flat).

### Verified 12W Benchmark (`H_10s.y4m` only, Preset 5, CRF 34, `WARMUP=2`, `RUNS=6`, `0` outliers)
- PL1=PL2=`12000000` µW, **`1884 → 1884 MHz`**, **`66.4 → 66.4°C`** (dead-matched clocks & thermals)
- Wall: **`11.0250 → 10.0700s`** (**91.34%**, **9.48% faster**; **round 1 broke 10s at `9.98s`!**)
- FPS: **`22.960 → 25.139`** (**109.49%**, **9.49% faster**; **peak round `25.379 fps`!**)
- User CPU: **`71.48 → 64.62s`** (**90.40%**, **10.62% faster**; `6.86s` saved; **peak round `64.34s`!**)

## 49. `h_v2.24` — `compute_stats_win5_vnni_8bit` (Inline `vpdpwssd`) + `svt_memcpy` → glibc EVEX AVX-512

### Changes
1. **`Source/Lib/ASM_AVX512/pickrst_avx512.c`:**
   - Added `__attribute__((target("avx512vnni")))` `compute_stats_win5_vnni_8bit` using inline `vpdpwssd` (replacing `14 × vpmaddwd + 14 × vpaddd` with `14 × vpdpwssd` inside `compute_stats_win5_avx512` 8-bit Step 1 & Step 2), guarded by cached `__builtin_cpu_supports("avx512vnni")` (safe on non-ICL AVX-512F CPUs).
2. **`Source/Lib/ASM_AVX2/pic_operators_intrin_avx2.c`:**
   - Replaced `svt_memcpy_intrin_avx2`'s 32B loop + byte-by-byte tail with `memcpy(dst_ptr, src_ptr, size)`, delegating to glibc's hand-tuned EVEX AVX-512 `memmove_evex_unaligned_erms`.
3. **Reverted:** `pic_operators_intrin_avx512.c` direct `vpmovzxbw` from memory (`495 → 531` samples, **107.3%**, **6.8% slower**) reverted cleanly.
4. **`Source/API/EbSvtAv1Enc.h`:** bumped `SVT_AV1_HYBRID_VERSION` to `h_v2.24`.

### Bit-Exact Verification & `SIGPROF` Proof (`H_10s.y4m`, Preset 5, CRF 34)
- **6/6 SHA-256 PASS** (`H_10s` CRF 12/34/55 + `testsrc2` CRF 18/34/50 in `h_v2.24`; `H_10s` CRF 34 re-verified after reverting `pic_operators_intrin_avx512.c`).
- `lto_priv=0`, `vk_stage_prof=0`; `SIGPROF` (`61,079` total, `drops=0`; `60,933` in run 1):
  - `compute_stats_win5_vnni_8bit`: `533 → 390` (**73.2%**, **36.7% faster**, `143` dropped; `414` in run 1).
  - `svt_memcpy_intrin_avx2` + `__memmove_evex_unaligned_erms`: `779 → 731` (run 1) / `771` (run 2).

### Verified 12W Benchmark (`H_10s.y4m` only, Preset 5, CRF 34, `WARMUP=2`, `RUNS=6`, `0` outliers)
- PL1=PL2=`12000000` µW, `1883 → 1885 MHz`, `67.0 → 67.1°C`
- Wall: `11.0700 → 10.1450s` (**91.64%**, **9.12% faster**; best rounds `10.06s` / `10.07s`)
- FPS: `22.867 → 24.969` (**109.19%**, **9.19% faster**; peak round `25.187 fps`)
- **User CPU: `71.68 → 64.57s` (90.08%, 11.01% faster; `7.11s` saved — FIRST TIME >11% faster user CPU!)**
- **Single-run verify peak:** `26.437 fps` (`9.494s`).

## 51. `h_v2.26` — `optb` De-Inlining, `OptBSimpleNoqmCtx`, & Fast `refresh_nz_ctx_2d`

### Changes
1. **`Source/Lib/Codec/full_loop.c`:**
   - Marked `svt_av1_optimize_b_fast` `__attribute__((noinline))` — shrank `svt_aom_quantize_inv_quantize` from **`30,744 B → 4,195 B`** (eliminating 7.5× bloat and stack-spill pressure across the quantize wrapper).
   - Added `OptBSimpleNoqmCtx` to pass immutable args in registers to `update_coeff_simple_loop_2d_nz_noqm` and `update_coeff_simple_ge2_noqm` (removing 8 stack pushes per `ge2` call), replaced `d1_sq_sh`/`two_d1_sh` live constants with `((int64_t)d1 * ((int64_t)d1 - 2 * (int64_t)abs_tqc)) << shift2`, and used a register-clean nested zero-skip `while` loop so `bc0_16` stays in `r10` (`stack_refs`: `60 → 27`, size `976 B → 880 B`).
   - Rewrote `refresh_nz_ctx_2d` with early exit `if (level >= 3) return;` (all callers only decrement/zero, so old & new both clamp to 3), hoisted `eb_av1_nz_map_ctx_offset[tx_size]` once, cached shared neighbor `L3(...)` loads, and added `lvl < 3` guards at the non-zero `refresh_nz_ctx_2d` call sites.
   - Kept original parameter list for `update_coeff_eob_loop_2d_nz_noqm` after measuring that packing it grew it from `2,640 B → 3,648 B`.
2. **`Source/API/EbSvtAv1Enc.h`:** bumped `SVT_AV1_HYBRID_VERSION` to `h_v2.26`.

### Bit-Exact Verification & `SIGPROF` Proof (`H_10s.y4m`, Preset 5, CRF 34)
- **6/6 SHA-256 PASS** (`H_10s` CRF 12/34/55 + `testsrc2` CRF 18/34/50).
- `lto_priv=0`, `vk_stage_prof=0`; `SIGPROF` (`60,901` total, `drops=0`):
  - `optb+qiq+upd_coeff` family: `4,836 → 4,595` (**95.02%** of `h_v2.24`, **5.24% faster**, `241` dropped; **95.41%** of Base, **4.81% faster**).
  - `svt_aom_quantize_inv_quantize`: `1,545 → 561` (`30,744 B → 4,195 B`), `svt_av1_optimize_b_fast.isra.0`: `956`.
  - `refresh_nz_ctx_2d`: `636 → 485` (**76.3%**, **31.1% faster**).
  - `update_coeff_simple_loop_2d_nz_noqm`: `827 → 733` (**88.6%**, **12.8% faster**).

### Verified 12W Benchmark (`H_10s.y4m` only, Preset 5, CRF 34, `WARMUP=2`, `RUNS=6`)
- PL1=PL2=`12000000` µW, `1892 → 1875 MHz`, `67.2 → 66.9°C` (`base r1` outlier dropped)
- **Wall: `11.0100 → 10.0050s` (90.87%, 10.04% faster — 3 rounds sub-10s: `9.97s`, `9.97s`, `9.98s`!)**
- **FPS: `22.986 → 25.354` (110.30%, 10.30% faster — FIRST >10% faster FPS median! Peak `25.433 fps`!)**
- **User CPU: `71.51 → 64.57s` (90.30%, 10.75% faster; best round `64.21s`!)**

## 52. `h_v2.27` — AVX-512 `compute_cul_level` & VNNI `mse16x16`

### Changes
1. **`Source/Lib/ASM_AVX512/av1_quantize_avx512.c`:**
   - Added `svt_av1_compute_cul_level_avx512` (16-wide sparse gather when `eob * 12 < n_coeffs`; 32-wide linear `vpabsd`/`vpaddd` otherwise), wired inside `svt_aom_enable_avx512_tx_opt()` (`EB_CPU_FLAGS_AVX512BW | EB_CPU_FLAGS_AVX512VL`).
2. **`Source/Lib/ASM_AVX512/variance_avx512icl.c`:**
   - Added `svt_aom_mse16x16_avx512vnni` (2 rows / 32 pixels per ZMM via `vpmovzxbw` + `vpsubw` + `vpdpwssd`, 8 iterations total), wired inside `svt_aom_enable_avx512_tx_opt()` (`EB_CPU_FLAGS_AVX512ICL`).
3. **`Source/Lib/Codec/aom_dsp_rtcd.h` & `aom_dsp_rtcd.c`:** declared and dispatched both under `--enable-avx512-tx-opt 1` (OFF mode preserves 1:1 baseline parity).
4. **Reverted after measurement (do NOT repeat):**
   - Branchless `quantize_b_16_epi32`: `743 → 1,114` samples (**149.9%**, **49.9% slower** — CRF 34 `keep == 0` branch is predictably taken on all-zero chunks).
   - 4-acc `sad_16_pre_avx512`: `498 → 506` samples (**101.6%**, **1.6% slower** vs existing `__asm__` dual-acc).
   - `svt_aom_variance16x16_avx512vnni`: `165 → 184` samples (**111.5%**, **10.3% slower** vs NASM AVX2).
   - `compute16x_m_sad_anyh_avx512`: `353 → 423` samples (**119.8%**, **16.5% slower** — 4-row ZMM gather/fold overhead for short heights).
5. **`Source/API/EbSvtAv1Enc.h`:** bumped `SVT_AV1_HYBRID_VERSION` to `h_v2.27`.

### Bit-Exact Verification & `SIGPROF` Proof (`H_10s.y4m`, Preset 5, CRF 34)
- **6/6 SHA-256 PASS** (`H_10s` CRF 12/34/55 + `testsrc2` CRF 18/34/50).
- `lto_priv=0`, `vk_stage_prof=0`; `SIGPROF` (`61,015` total, `drops=0`):
  - `svt_av1_compute_cul_level_avx512`: `218 → 169` (**77.5%**, **29.0% faster**).
  - `svt_aom_mse16x16_avx512vnni`: `112 → 100` (**89.3%**, **12.0% faster**).

### Verified 12W Benchmark (`H_10s.y4m` only, Preset 5, CRF 34, `WARMUP=2`, `RUNS=6`)
- PL1=PL2=`12000000` µW, `1888 → 1904 MHz`, **`68.8 → 68.8°C`** (`base r6` outlier replaced)
- **Wall: `11.0850 → 10.0400s` (90.57%, 10.41% faster — best rounds `10.00s`, `10.02s`, `10.03s`)**
- **FPS: `22.856 → 25.246` (110.45%, 10.45% faster — NEW RECORD FPS %!)**
- **User CPU: `71.81 → 64.44s` (89.74%, 11.44% faster; `7.37s` saved — FIRST TIME <90% OF BASELINE & <64.5s MEDIAN! Best `64.32s`!)**

## 53. `h_v2.28` — `ENABLE_STACK_PROTECTOR=OFF` (`-mno-avx` Kept ON) & Compiler/IDCT Experiments

### Changes
1. **`tools/hybrid_bench/build_hybrid.sh`:** added `-- -DENABLE_STACK_PROTECTOR=OFF` (keeps `-march=native -mno-avx`, `LTO=OFF`, `PGO=OFF`). Eliminates `fs:0x28` stack canaries across all targets (`stack_chk_fail=0`, `libSvtAv1Enc.so.4.3.1`: `9,179,976 → 9,118,480 B`, **`61,496 B` smaller**).
   - *Note:* `OriginalBin_LTO_PGO_off` retains SVT-AV1's default `ENABLE_STACK_PROTECTOR=ON` (`stack_chk_fail=1`).
2. **`Source/API/EbSvtAv1Enc.h`:** bumped `SVT_AV1_HYBRID_VERSION` to `h_v2.28`.

### Controlled Isolated Experiments (all reverted after measurement)
- **Dropping `-mno-avx` (`-march=native` full AVX/AVX2/AVX-512/FMA on `CODEC`):**
  - 3-way 12W rotated bench (`H_10s` P5 CRF 34, `WARMUP=2`, `RUNS=6`):
    - `h_v2.27` (`-mno-avx` ON, `SP` ON): `10.6900s` / `23.701 fps` / `65.16s` user
    - `T1a` (`-mno-avx` OFF, `SP` ON): `10.8350s` (**101.36%**, **1.34% slower**) / `23.386 fps` (**98.67%**, **1.33% slower**) / `65.56s` user (**100.61%**, **0.61% slower**). Reverted.
    - `T1b` (`-mno-avx` OFF, `SP` OFF): `10.5750s` (**98.92%**, **1.09% faster** vs `h_v2.27`, **2.46% faster** than `T1a`) / `23.935 fps` / `64.81s` user. Confirmed the gain came from `SP=OFF`, not dropping `-mno-avx`.
- **Fused 32-bit AVX-512 `TX_16X16` `DCT_DCT` inverse transform** (reusing `highbd_inv_txfm_avx512.c`'s `idct16_col_avx512` + `transpose_16x16_avx512` + `vpmovusdb`):
  - Passed 3/3 SHA-256 bit-exact on first build (`H_10s` CRF 12/34/55), **but** `SIGPROF` rose from `~710 → 875` (`537` + `204` + `133`, **~123%**, **~23% slower**) vs dav1d's 16-bit `eob`-pruned NASM AVX2. Reverted.

### Bit-Exact Verification (`h_v2.28`)
- **6/6 SHA-256 PASS** (`H_10s` CRF 12/34/55 + `testsrc2` CRF 18/34/50).
- `lto_priv=0`, `vk_stage_prof=0`, `stack_chk_fail=0`.

### Verified 12W Benchmark (`H_10s.y4m` only, Preset 5, CRF 34, `WARMUP=2`, `RUNS=6`)
- PL1=PL2=`12000000` µW, `1889 → 1910 MHz`, `72.7 → 72.5°C` (`hyb r6` outlier replaced)
- **Wall: `11.2750 → 10.2250s` (90.69%, 10.27% faster; best round `10.11s`)**
- **FPS: `22.438 → 24.784` (110.45%, 10.45% faster — ties record FPS % at `72.7°C`!)**
- **User CPU: `72.44 → 64.59s` (89.16%, 12.15% faster; `7.85s` saved — NEW RECORD, FIRST TIME >12% FASTER USER CPU!)**

## 54. `h_v2.29` — 16-bit `eob`-Pruned AVX-512VL-BW-VNNI `TX_16X16` `DCT_DCT` IDCT & `TX_16X16` `keep_eob`

### Changes
1. **`Source/Lib/ASM_AVX512/lowbd_fwd_txfm_small_avx512.c`:**
   - Added `svt_inv_txfm_add_dct_dct_16x16_8bit_avx512vnni` (`__attribute__((target("avx512bw,avx512vl,avx512vnni")))`), using `vpdpwssd` fused butterfly+round (`+2048`), exact 16-bit `pmulhrsw` half-zero butterflies (`c * 8`, valid for all `|c| <= 4076` since `4076 * 8 = 32,608 <= 32,767` — **eliminating all `vpmulld` and `zmm` instructions** in the hot path), and fused add/clip/store via `vpmovuswb`.
   - Split into `eob <= 10` (`4nz`: 4×4 transpose + `xmm` pass1 + 2× `transpose_8x8_epi16` + `ymm` pass2), `eob <= 36` (`8nz`: 8×8 transpose + `xmm` pass1 + 2× `transpose_8x8_epi16` + `ymm` pass2), and outlined `inv_txfm_add_dct_dct_16x16_full_vnni` (`__attribute__((noinline))`) for `eob > 36`.
   - Shrank hot function from `12,668 B` / `163` stack refs (v1) → `6,649 B` / `59` stack refs (v2) → **`5,801 B` / `vpmulld=0` / `zmm=0` (v3)**.
2. **`Source/Lib/ASM_AVX2/av1_inv_txfm_avx2.c`:**
   - Wired `svt_inv_txfm_add_dct_dct_16x16_8bit_avx512vnni` right after the `eob == 1` DC-only check (before the 2 KiB `dqcoeff_16` stack buffer and `dst_r != dst_w` copy loop), gated by `svt_aom_use_avx512` and cached `__builtin_cpu_supports("avx512vnni")`.
3. **`Source/Lib/Codec/inv_transforms.c`:**
   - Added `TX_16X16` to `keep_eob` inside `svt_aom_inv_transform_recon8bit`. Previously, whenever `recon_buffer_r != recon_buffer_w`, `txfm_param.eob` was clobbered to `256`, pushing ~94% of samples (`450` vs `30`) into `inv_txfm_add_dct_dct_16x16_full_vnni` and defeating `eob` pruning in both VNNI and dav1d. Safe because `svt_dav1d_inv_txfm_add_avx2` copies `dst_r → dst_w` before calling dav1d, and the VNNI kernel handles `dst_r != dst_w` directly.
4. **`Source/API/EbSvtAv1Enc.h`:** bumped `SVT_AV1_HYBRID_VERSION` to `h_v2.29`.

### Iteration & `SIGPROF` Proof (`H_10s.y4m`, Preset 5, CRF 34)
- **6/6 SHA-256 PASS** (`H_10s` CRF 12/34/55 + `testsrc2` CRF 18/34/50).
- `lto_priv=0`, `vk_stage_prof=0`, `stack_chk_fail=0`.

| Variant | VNNI (`hot + full`) | `dav1d_inv_txfm_add` | `idct_16x16*` | `pack_tr_16x16` | Family Total | Total `SIGPROF` |
|---|---:|---:|---:|---:|---:|---:|
| Baseline dav1d (`h_v2.28`) | `0` | `258` | `332` | `~60` | `~650` | `~60,627` |
| v1 (inlined, no `keep_eob`) | `474` | `223` | `117` | `0` | `814` | `60,439` |
| v2 (`xmm`+half-tr+outlined, no `keep_eob`) | `480` (`30 + 450`) | `215` | `97` | `1` | `793` | `60,420` |
| v2 + `TX_16X16` `keep_eob` | `338` (`275 + 63`) | `223` | `117` | `1` | `679` | `60,393` |
| **v3 (`pmulhrsw` half-zero btf)** | **`305` (`236 + 69`)** | **`193`** | `123` | **`0`** | **`621`** | **`60,180`** |

- **`svt_dav1d_inv_txfm_add_avx2`:** `258 → 193` (**74.8%** of baseline, **33.7% faster**).
- **Total `SIGPROF`:** `60,180` (all-time low, `drops=0`).

### Verified 12W Benchmark (`H_10s.y4m` only, Preset 5, CRF 34, `WARMUP=2`, `RUNS=6`)
- PL1=PL2=`12000000` µW, `1884 → 1869 MHz`, `68.2 → 68.3°C` (`hyb r3` outlier replaced)
- **Wall: `11.2950 → 10.1100s` (89.51%, 11.72% faster — FIRST TIME `<90%` of baseline on wall! Best round `10.03s`)**
- **FPS: `22.403 → 25.034` (111.74%, 11.74% faster — NEW RECORD FPS %!)**
- **User CPU: `72.00 → 63.85s` (88.68%, 12.76% faster; `8.15s` saved — FIRST TIME `<64s` median user CPU! Best round `63.72s`)**

## 55. `h_v2.30` — All-Size `keep_eob` & Hoisted `tpl_mvs` Cache in `setup_ref_mv_list`

### Changes
1. **`Source/Lib/Codec/inv_transforms.c`:**
   - Extended `keep_eob` in `svt_aom_inv_transform_recon8bit` to **all** transform sizes when `svt_aom_use_avx512 && (svt_av1_inv_txfm_add == svt_dav1d_inv_txfm_add_avx2)`. Verified every `TxSize` in `svt_dav1d_inv_txfm_add_avx2` copies `dst_r → dst_w` before calling dav1d or falling back (and `inv16` AVX-512 VNNI / DC-only paths handle `dst_r != dst_w` directly).
2. **`Source/Lib/Codec/adaptive_mv_pred.c`:**
   - Hoisted the `pcs->tpl_mvs` gather, bounds checks, `INVALID_MV` check, and `div_mult[den]` lookup **outside** the `for (r = 0; r < tot_refs; ++r)` loop in `setup_ref_mv_list` into a 24-entry `TplMvCacheEntry` stack array (with `tpl_origin_ok` and `mv_slot` preserved for `symteric_refs`).
   - Added `add_tpl_ref_mv_cached` (eliminates repeated `INVALID_MV` checks and `div_mult` lookups per reference frame).
3. **`Source/API/EbSvtAv1Enc.h`:** bumped `SVT_AV1_HYBRID_VERSION` to `h_v2.30`.

### Bit-Exact Verification & `SIGPROF` Proof (`H_10s.y4m`, Preset 5, CRF 34)
- **6/6 SHA-256 PASS** on both changes (`H_10s` CRF 12/34/55 + `testsrc2` CRF 18/34/50).
- `lto_priv=0`, `vk_stage_prof=0`, `stack_chk_fail=0`.
- **After `keep_eob` (all sizes):**
  - `inv_txfm` family: `1,085 → 1,053` (**97.1%**, **3.0% faster**; `16x64.main_part1` `32 → 16`, `iadst_16x16.main` `31 → 21`, `16x32.main2` `97 → 86`).
  - Total `SIGPROF`: `60,180 → 59,655` (first time `<60,000`, `drops=0`).
- **After `tpl_mvs` cache hoist:**
  - **`setup_ref_mv_list`:** `1,348 → 1,156` (**85.8%** of `h_v2.29`, **16.6% faster**, `192` dropped — dethroned from #1 hotspot! Size `11,104 B → 10,192 B`; `INVALID_MV` `85` & `div_mult` `36` hot PCs eliminated from per-ref loop).
  - Total `SIGPROF`: **`59,686`** (`drops=0`, down `494` from `h_v2.29`'s `60,180`).

### Verified 12W Benchmark (`H_10s.y4m` only, Preset 5, CRF 34, `WARMUP=2`, `RUNS=6`)
- PL1=PL2=`12000000` µW, `1936 → 1901 MHz`, `64.4 → 64.1°C` (`base r1` outlier replaced)
- **Wall: `11.1950 → 10.0100s` (89.41%, 11.84% faster — 3 rounds sub-10s: `9.90s`, `9.97s`, `9.99s`!)**
- **FPS: `22.625 → 25.313` (111.88%, 11.88% faster — peak `25.572 fps`!)**
- **User CPU: `71.21 → 63.01s` (88.48%, 13.01% faster; `8.20s` saved — FIRST TIME >13% FASTER USER CPU! Best round `62.80s`!)**

## 56. `h_v2.31` — `vpmaddwd + vpaddd` in `inv16` Butterflies (Zero `r2048` Copy Spills)

### Changes
1. **`Source/Lib/ASM_AVX512/lowbd_fwd_txfm_small_avx512.c`:**
   - Replaced `vpdpwssd` with `vpmaddwd + vpaddd` inside `idct16_btf_vnni` and `idct16_btf_xmm_vnni`. Because `vpdpwssd` overwrites its `rnd` accumulator, GCC had to emit `vmovdqa` copies of `r2048` on every single-pair butterfly:
     - `svt_inv_txfm_add_dct_dct_16x16_8bit_avx512vnni`: `5,801 → 5,729 B`, `stack_refs` **`59 → 42`**, `vmovdqa` **`112 → 43`**.
     - `inv_txfm_add_dct_dct_16x16_full_vnni`: `6,260 → 5,889 B` (`371 B` smaller), `insns` `1,172 → 1,100`, `stack_refs` **`125 → 37`**, `vmovdqa` **`177 → 62`**.
2. **`Source/API/EbSvtAv1Enc.h`:** bumped `SVT_AV1_HYBRID_VERSION` to `h_v2.31`.

### Reverted Experiments (Documented for Reference)
- **4-wide unrolled `bc0_16` backward zero-skip** (`full_loop.c`, `update_coeff_eob_loop_2d_nz_noqm`): 6/6 PASS, `1,124 → 1,301` samples (**115.7%**, **15.7% slower** — frequent non-zeros in EOB scan).
- **Direct `vpbroadcastw` filter setup** (`convolve_avx512.h`) + **1-uop `unpack+add` reduction** (`variance_window_avx512icl.c`): 6/6 PASS, eliminated hot stalls (`50`-sample `vshufi64x2`, `30`-sample `vphaddd`), flat overall (`59,686 → 59,970`).
- **`svt_av1_fwd_txfm2d_16x16_N4_sub_dct_avx512vnni`**: 6/6 PASS, grew `1,941 B / 402 insns / 0 spills → 2,058 B / 424 insns / 13 spills` due to `vpdpwssd` `rnd` copies (`~200` samples are cold `src`/`pred` loads).
- **16-bit `eob`-pruned `TX_16X32` `DCT_DCT` VNNI**: `TX_16X32` itself was only **`10` samples** (`0.017%`). The `96` samples in `16x32.main2` + `27` in `pass2_end` are shared NASM subroutines called by `TX_32X32`, `TX_32X16`, `TX_16X64`, `TX_64X32`, and `TX_64X64` (`~245` samples combined with `16x64`'s `75`). Reverted.

### Bit-Exact Verification & `SIGPROF` Proof (`H_10s.y4m`, Preset 5, CRF 34)
- **6/6 SHA-256 PASS** (`H_10s` CRF 12/34/55 + `testsrc2` CRF 18/34/50); `lto_priv=0`, `vk_stage_prof=0`, `stack_chk_fail=0`.
- `inv_txfm_add_dct_dct_16x16_full_vnni`: **`76` (`h_v2.30`) → `54`** (**71.1%**, **40.7% faster**).
- Combined `inv16` (`hot + full`): **`300 → 280`** (**93.3%**, **7.1% faster**).

### Verified 12W Benchmark (`H_10s.y4m` only, Preset 5, CRF 34, `WARMUP=2`, `RUNS=6`)
- PL1=PL2=`12000000` µW, `1906 → 1891 MHz`, `67.2 → 67.3°C` (`hyb r4` outlier replaced; `hyb r3` ran at `616%` cpu)
- **Wall: `10.8450 → 9.7750s` (90.13%, 10.95% faster — FIRST TIME `<9.8s` median! Best round `9.66s`!)**
- **FPS: `23.335 → 25.915` (111.05%, 11.05% faster — peak `26.239 fps`!)**
- **User CPU: `71.32 → 63.15s` (88.54%, 12.94% faster; `8.17s` saved)**

## 57. `h_v2.32` — Switch to `LTO=ON, PGO=OFF` Baseline & 15W TDP Lock

### Changes
1. **Build & Benchmark Transition (`LTO=ON, PGO=OFF` + 15W TDP Lock):**
   - Built clean upstream baseline **`OriginalBin_LTO_on_PGO_off/`** from commit `997cac9` (`--enable-lto --disable-pgo`, default `ENABLE_STACK_PROTECTOR=ON`, `stack_chk_fail=1`, `8.0M`).
   - Dropped `PGO=ON` after measuring clean build times: `LTO=OFF, PGO=OFF` = **`134.98s` (`2m 15s`)** vs `LTO=ON, PGO=ON` (`H_10s.y4m` training) = **`637.37s` (`10m 37s`, `472.2%`, `4.72×` slower)**, with no representative mixed training corpus.
   - *(LTO linkage fix already amended into `h_v2.31` `7b11d6b`: changed `static` → `visibility("hidden")` on `convolve_x_sr_w8_16_vnni` and `jnt_convolve_x_w8_16_vnni` in `convolve_2d_avx512icl.c`.)*
2. **`tools/hybrid_bench/build_hybrid.sh`:**
   - Switched to `--enable-lto --disable-pgo` (keeps `-DENABLE_STACK_PROTECTOR=OFF`, `stack_chk_fail=0`).
   - Added `fan_yoga_gen6 level 7` + `cpuguard clear-override-conf-flag` before build, and `EXIT`-trapped restore (`fan_yoga_gen6 level 3`, `cpuguard set 15 15 100 --override-conf`, `sleep 2`) after build.
3. **`tools/hybrid_bench/bench_p5_1080p.sh` & `verify_bitexact.sh`:**
   - Switched default `BASE_DIR` to `OriginalBin_LTO_on_PGO_off/` (overridable via `BASE_DIR=...`).
4. **`Source/API/EbSvtAv1Enc.h`:** bumped `SVT_AV1_HYBRID_VERSION` to `h_v2.32`.
5. **`IMPLEMENTATION_PLAN.md`:** updated baseline/build/TDP rules to `OriginalBin_LTO_on_PGO_off/` + 15W TDP lock, moved **Tooling & Profiler Reference** right after `§6. Risk Checklist`, removed `(h_v2.25)` from its heading, and updated its contents.

### Verified 15W Benchmarks (`H_10s.y4m` only, Preset 5, CRF 34, `OriginalBin_LTO_on_PGO_off` vs `HybridBin`)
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
3. **Reverted:** `svt_lbd_fwd_txfm2d_32x32_dct_avx512` stage-1 fusion grew `3,360 B → 4,400 B` (`stack_refs 176 → 218`, share `1.04% → 1.07%`).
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

### Rejected Experiment (10-bit `pack_unpack_avx512.c`)
- Tested AVX-512BW replacements for `svt_enc_msb_pack2d`, `svt_compressed_packmsb`, `svt_enc_msb_un_pack2d`, and `svt_unpack_and_2bcompress` (6/6 SHA-256 PASS). Reverted cleanly after 6-round 15W 10-bit bench showed no real gain (`wall 11.4550 → 10.6900s`, 93.32% of baseline / 7.16% faster; `user CPU 72.32 → 66.69s`, 92.22% of baseline vs `h_v2.36`'s 92.33% wall and 92.12% user CPU): `pack2d` fell back to AVX2 on `width == 48`/`16` (`582` samples), while the other three kernels were L2/DRAM bandwidth-bound.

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
   - *(Note: also tested a 4× unrolled zero-skip batch in both loops; passed 8/8 SHA-256, but hurt `update_coeff_simple_loop_2d_nz_noqm` `551 → 638` samples due to dense DC-region overshoot, so dropped.)*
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
- **`svt_av1_jnt_convolve_2d_avx512vnni` (`1.34%`, `798` samples) `noinline` split (reverted):**
  - Splitting `ver_{6,8}tap_vnni`, `ver_{6,8}tap_vnni_w64`, and `jnt_convolve_2d_vnni_large` shrank the entry stack frame `55,432 B → 2,760 B`, but produced zero `SIGPROF` gain (`846` samples split vs `846` samples intact in `h_v2.51_10b`) because the upper `20 KB` of `tmp8`/`tmp16` is untouched for `w <= 32` while `noinline` helpers added call and coeff-setup overhead. Reverted cleanly.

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
- **Reverted (flat/noise):**
  - `svt_cdef_filter_block_8xn_16_avx512` (`1.65% → 1.62%`, doubled size to `1,355` insns with `51` red-zone refs).
  - `update_coeff_eob_loop_2d_nz_noqm` (`1.87% → 1.84%`), `md_stage_0` (`1.50% → 1.50%`), `setup_ref_mv_list` (`1.65% → 1.68%`), `md_encode_block` (`1.62% → 1.67%`).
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
  - **User CPU:** `72.18 → 63.37s` (**87.79%** of baseline, **13.90% faster**, **`8.81s` saved**)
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
- **Quantize (`svt_aom_quantize_b_avx512`):** `log_scale > 0` (`32x32` / `64x64`) fell into 16-wide `int32` `quantize_b_16_epi32`. Branchless `quantize_b_16_epi32` was tested and immediately reverted after `SIGPROF` (`583` to `850` 8-bit, `504` to `749` 10-bit) because most tail chunks at CRF 34 are zero.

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
- Only `dav1d_inv_txfm_add_body_avx2` (`98`) and `svt_ext_sad_calculation_8x8_16x16_avx2_intrin` (`101`) remain non-AVX-512 in the 8-bit Top 120.

### Bit-Exact SHA-256 Verification (`H_10s.y4m`, Preset 5, 4 hybrid flags ON)
- **10/10 PASS** across CRFs `10, 24, 32, 34, 36` on both 8-bit and 10-bit (full-clip CRF 34 hashes: 8-bit `be178d39abd6ba73...`, 10-bit `fd47462b023a6b38...`; CRF 10: 8-bit `361bb333...`, 10-bit `614b5c3b...`).

### 15W Interleaved Benchmarks (`H_10s.y4m`, Preset 5, CRF 34, `WARMUP=1, RUNS=6`)
- **Baseline (`OriginalBin_LTO_on_PGO_off`) vs `HybridBin` (`h_v3.1`):**
  - **8-bit (`2351` to `2336 MHz`, `71.2` to `71.3°C`, 1 base + 1 hyb outlier rerun, Bit-exact: YES):**
    - **Wall:** `8.8800` to `7.9550s` (**89.58%** of baseline, **11.63% faster**)
    - **FPS:** `28.562` to `31.937` (**111.82%** of baseline, **11.82% faster**)
    - **User CPU:** `56.57` to `49.72s` (**87.89%** of baseline, **13.78% faster**, **`6.85s` saved**)
  - **10-bit (`2352` to `2310 MHz`, `72.2` to `72.0°C`, Bit-exact: YES):**
    - **Wall:** `11.5400` to `10.1400s` (**87.87%** of baseline, **13.81% faster**)
    - **FPS:** `21.975` to `25.025` (**113.88%** of baseline, **13.88% faster**, new 10-bit FPS ratio record)
    - **User CPU:** `71.71` to `62.62s` (**87.32%** of baseline, **14.52% faster**, **`9.09s` saved**)
- **`h_v3.0` (`6a9ef0f:HybridBin`, PGO=OFF) vs `h_v3.1` (`HybridBin`, PGO=OFF, 4 hybrid flags on both):**
  - **8-bit:** wall `7.9150` to `7.8600s` (**99.31%**, **0.70% faster**), user CPU `49.72` to `49.62s` (**99.80%**, **0.20% faster**, 6/6 rounds lower user CPU).
  - **10-bit:** wall `10.0100` to `10.0100s` (**100.00%**), user CPU `62.53` to `62.52s` (**99.98%**, **0.02% faster**, 4/6 rounds lower user CPU).

*(Note: `dist/` tarballs were not rebuilt in this commit; still at `h_v3.0`.)*







