# SVT-AV1 Hybrid — Optimization Status & Full-Encode CPU Tracker

> **Snapshot:** `h_v3.1` (`2e5c558`) | `H_10s.y4m`, Preset 5, CRF 34, 4 hybrid flags ON (`--enable-avx512-tx-opt 1 --enable-cfl-opt 1 --enable-optb-opt 1 --enable-intra-opt 1`)
> **Matched 15W `SIGPROF` Profiles:** Baseline [prof_base_15w_8b.txt](tools/hybrid_bench/prof/prof_base_15w_8b.txt) (`52,490` samples) & [prof_base_15w_10b.txt](tools/hybrid_bench/prof/prof_base_15w_10b.txt) (`66,854`) vs `h_v3.1` [prof_v31_15w_8b.txt](tools/hybrid_bench/prof/prof_v31_15w_8b.txt) (`45,797`) & [prof_v31_15w_10b.txt](tools/hybrid_bench/prof/prof_v31_15w_10b.txt) (`57,722`)
> **Chronological Changelog:** [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) (`h_v2.32`+, `LTO=ON, 15W`) | **Archived 12W History:** [docs/HISTORY_12W.md](docs/HISTORY_12W.md) (`h_v0.4`–`h_v2.31`)
> **Maintenance Rule:** Keep live pipeline tables, remaining `AVX2` lists, and new reverted experiments **here only** (never duplicate them into `IMPLEMENTATION_PLAN.md`).

> **Note on `% less` / `% more` in `Status`:** Computed directly from back-to-back 15W-locked `OriginalBin/lto_on_pgo_off` vs `HybridBin` (`h_v3.1`) `SIGPROF` sample counts (`8b`: `52,490 → 45,797`, **`12.8% less`**; `10b`: `66,854 → 57,722`, **`13.7% less`**). When code is split/inlined/renamed (e.g., `svt_av1_optimize_b` → `update_coeff_*`, or helpers inlined into `setup_ref_mv_list` / `Mode Decision` out of `Other / Misc`), individual symbols show `new/split` or `% more` while the parent total reflects the true net change.

> **Headline 15W Benchmarks (`h_v3.2` `HybridBin` & `dist/` vs `OriginalBin/ffmpeg_builds`):** See [README.md](README.md#performance-snapshot) and [IMPLEMENTATION_PLAN.md §82](IMPLEMENTATION_PLAN.md#82-h_v32--fix-5-latent-bugs--portability-issues-refresh-dist--benchmark-vs-originalbinffmpeg_builds). *(Table 1 `SIGPROF` captures remain from `h_v3.1`.)*

---

## 1. Full-Encode CPU Usage by Pipeline Area / Block (100% Accounting)

| Pipeline Area / Block | 8-bit | 10-bit | Status (vs Base `SIGPROF`) | Shipped Versions | Tried & Reverted / Rejected | Open / Remaining Notes |
| :--- | ---: | ---: | :--- | :--- | :--- | :--- |
| **Motion Estimation, SAD & Variance** | **18.70%** (`8,564`) | **15.72%** (`9,072`) | Mostly optimized (8b: 9.1% less, 10b: 9.5% less) | `h_v2.23`, `h_v2.43`, `h_v2.52`, `h_v2.53`, `h_v3.1` | 4 trials (§4) | `svt_ext_sad_calculation_8x8_16x16_avx2_intrin` only remaining compute AVX2 fn in 8b Top 120; ME drivers open |
| **Inter Prediction (Convolve / MC / OBMC)** | **12.88%** (`5,897`) | **13.39%** (`7,730`) | Mostly optimized (8b: 5.6% less, 10b: 12.7% less) | `h_v2.39`, `h_v2.43`, `h_v2.46` | 2 trials (§4) | Hot kernels on AVX-512/VNNI; `convolve_2d_sr_hor_6tap_avx512vnni` & `inter_pu_prediction` wrapper remain |
| **Transforms (Fwd & Inv DCT/ADST/IDTX)** | **12.74%** (`5,835`) | **11.87%** (`6,853`) | Optimized (8b: 15.6% less, 10b: 16.9% less) | `h_v2.22`, `h_v2.29`–`h_v2.31`, `h_v2.51`, `h_v3.1` | 4 trials (§4) | 8b `16x32`/`32x16` DCT_DCT native AVX-512; `dav1d_inv_txfm_add_body_avx2` outlined + unrolled |
| **Mode Decision, Partitioning & Orchestration** | **11.57%** (`5,301`) | **10.43%** (`6,020`) | Partially tuned / Open (8b: 3.6% less, 10b: 9.5% more) | `h_v2.36`, `h_v3.1` | `h_v3.2` + `h_v2.53` trials (§4) | Control-flow & candidate-loop bound (`md_encode_block`, `md_stage_0`, `full_loop_core`, `pick_partition_pd0`); `full_loop_uv` audited flat |
| **RDOQ, Optimize-B & Coeff Cost/Context** | **10.89%** (`4,986`) | **10.20%** (`5,889`) | Optimized (near ceiling) (8b: 5.9% less, 10b: 2.1% less) | `h_v2.26`, `h_v2.45` | 4-wide `bc0_16` + `h_v2.53` (§4) | Scalar/branch-heavy inner loops (`update_coeff_*`, `optimize_b_fast`, `cost_coeffs`, `refresh_nz_ctx_2d`) |
| **Picture Prep, 10b Pack/Unpack & Downsample** | **2.50%** (`1,144`) | **7.06%** (`4,075`) | Partially tuned / Bandwidth-bound (8b: 19.2% less, 10b: 0.3% less) | `h_v2.35`, `h_v2.54`, `h_v3.1` | Pack/unpack trials (§4) | Direct 10b SB pack & AVX-512 `downsample_2d` done; `unpack_and_2bcompress_avx2` & `msb_un_pack2d_avx2` untested individually |
| **Intra Prediction (Luma/Chroma/CFL/Edge)** | **4.68%** (`2,142`) | **5.94%** (`3,430`) | Mostly optimized (8b: 13.0% less, 10b: 30.0% less) | `h_v2.37`, `h_v2.46`, `h_v2.49`, `h_v3.1` | — | Hot 8b/10b `z2`/edge/filter kernels on AVX-512; `build_intra_predictors_high` driver still open |
| **Quantization & Inverse Quantization** | **3.99%** (`1,829`) | **3.82%** (`2,203`) | Optimized (8b: 30.2% less, 10b: 34.6% less) | `h_v2.36`, `h_v2.38`, `h_v3.1` | Branchless `16_epi32` (§4) | 32-wide packed `log_scale > 0` with `EB_UNLIKELY(keep)` straight-line zero loop done |
| **Residual & Distortion (SSE/MSE/Residual)** | **3.63%** (`1,664`) | **3.52%** (`2,031`) | Optimized (8b: 19.1% less, 10b: 15.4% less) | `h_v2.40` | — | All hot 8b/10b distortion, residual, and `mse16x16` kernels on AVX-512/VNNI |
| **In-Loop Filter: CDEF** | **2.86%** (`1,308`) | **3.20%** (`1,845`) | Optimized (8b: 20.7% less, 10b: 13.8% less) | `h_v2.41`, `h_v2.43`, `h_v2.44` | Stride spec + `h_v2.53` (§4) | Tap spills removed & zero-strength skipped |
| **MV Prediction & Reference MV List** | **3.85%** (`1,764`) | **3.14%** (`1,811`) | Partially tuned / Latency-bound (8b: 24.1% more, 10b: 22.6% more) | `h_v2.30`, `h_v2.50`, `h_v3.1` | — | `mv_bit_cost` inlined, `tpl_mvs` hoisted/prefetched; `setup_ref_mv_list` stalls are cache/memory-latency bound (shares grew as caller/inlining shifted) |
| **TPL (Flow Dispenser / Synthesizer / Stats)** | **3.29%** (`1,508`) | **2.99%** (`1,726`) | Partially tuned (8b: 36.5% less, 10b: 27.4% less) | `h_v2.23`, `h_v2.24`, `h_v2.36`, `h_v2.48` | `win5` Step-1 (§4) | VNNI `win5`, STLF fix, and trimmed copies done |
| **Other / Misc (unbucketed helpers)** | **2.94%** (`1,347`) | **2.60%** (`1,502`) | Low priority (8b: 46.7% less, 10b: 49.7% less) | — | — | Fragmented small codec helpers (each `< 0.15%`); fewer samples after inlining/cleanup |
| **In-Loop Filter: Deblocking (DLF)** | **1.04%** (`476`) | **1.65%** (`955`) | Optimized (8b: 3.3% less, 10b: 17.0% less) | `h_v2.42` | — | AVX-512VL 10-bit DLF kernels with early exits |
| **libc (memmove/memset/memcpy/pthread/etc.)** | **2.25%** (`1,030`) | **1.57%** (`907`) | Partially tuned (8b: 10.3% more, 10b: 30.6% less) | `h_v2.47`, `h_v2.48` | — | Hot small copies inlined; larger transfers use glibc EVEX `memmove`/`memset` |
| **In-Loop Filter: Loop Restoration (Wiener/SGR)** | **0.64%** (`295`) | **0.79%** (`455`) | Optimized (8b: 8.1% more, 10b: 24.0% less) | `h_v2.41` | — | AVX-512BW/VL 8b/10b `wiener_convolve_add_src`; tiny total CPU share |
| **Entropy Coding & Bitstream Packing** | **0.67%** (`309`) | **0.68%** (`394`) | Low priority (serial) (8b: 1.3% less, 10b: 3.0% less) | — | — | Serial range coder (`od_ec_encode_cdf_q15`); tiny share |
| **Temporal Filtering (ALTREF)** | **0.74%** (`341`) | **0.68%** (`395`) | Optimized (8b: 33.8% less, 10b: 30.9% less) | `h_v2.48` | — | AVX-512 8b/10b medium planewise filter done |
| **App / Input Y4M I/O (SvtAv1EncApp)** | **0.00%** (`0`) | **0.59%** (`343`) | Out of scope (I/O) (8b: 100.0% less, 10b: 3.4% less) | — | — | 10-bit Y4M read in `main` |
| **libm (math)** | **0.12%** (`57`) | **0.15%** (`86`) | Low priority (8b: 5.6% more, 10b: 3.4% less) | — | — | Negligible share |
| **TOTAL** | **100.00%** (`45,797`) | **100.00%** (`57,722`) | Overall (8b: 12.8% less, 10b: 13.7% less) | `h_v0.1`–`h_v3.1` | See Section 4 | 15W bench user CPU: 8b `13.77% faster`, 10b `14.52% faster` |

### Sub-Breakdowns by Pipeline Area

#### 1.1 Motion Estimation, SAD & Variance — 8-bit: **18.70%** (`8,564`) | 10-bit: **15.72%** (`9,072`) | 8b: 9.1% less, 10b: 9.5% less

| Symbol | 8-bit | 10-bit | Status (vs Base `SIGPROF`) | Shipped Versions | Tried & Reverted / Rejected | Open / Remaining Notes |
| :--- | ---: | ---: | :--- | :--- | :--- | :--- |
| `svt_aom_sub_pixel_variance64xh_avx512vnni.constprop.0` | `741` (`1.62%`) | `790` (`1.37%`) | Optimized (VNNI) (8b: new/split, 10b: new/split) | `h_v2.18`, `h_v2.53` | — | 2x unrolled; renamed from non-VNNI base |
| `svt_ext_all_sad_pre_8x8_16x16_avx512` | `693` (`1.51%`) | `705` (`1.22%`) | Optimized (8b: 1.8% more, 10b: 9.0% more) | `h_v2.23` | 4-accum (§4) | Unmasked load done |
| `svt_sad_loop_16xh_sea_avx512` | `575` (`1.26%`) | `625` (`1.08%`) | AVX-512 (8b: 48.2% less, 10b: 44.8% less) | `h_v2.17` | `sea_lb16_zmm` (§4) | Tight ZMM loop |
| `svt_aom_motion_estimation_b64.isra.0` | `578` (`1.26%`) | `542` (`0.94%`) | Partially tuned (8b: 1.2% less, 10b: 15.3% less) | `h_v2.52` | — | Hoisted ME candidate pointers |
| `svt_av1_find_best_sub_pixel_tree_pruned` | `549` (`1.20%`) | `569` (`0.99%`) | Partially tuned (8b: 21.3% less, 10b: 25.0% less) | `h_v2.52` | — | Subpel div/branch overhead removed |
| `svt_aom_sub_pixel_variance32x32_avx512vnni` | `490` (`1.07%`) | `530` (`0.92%`) | Active (8b: new/split, 10b: new/split) | — | — | — |
| `svt_sad_loop_kernel_avx512_intrin` | `495` (`1.08%`) | `497` (`0.86%`) | AVX-512 (8b: 1.9% more, 10b: 7.8% more) | — | `16_2sum` `+x` (§4) | Near ceiling |
| `svt_aom_sub_pixel_variance_cross_half_avx512vnni` | `423` (`0.92%`) | `403` (`0.70%`) | Active (8b: new/split, 10b: new/split) | — | — | — |
| `sad_loop_16xh_keys.constprop.0` | `409` (`0.89%`) | `400` (`0.69%`) | Active (8b: 3.0% more, 10b: 2.3% more) | — | — | — |
| `svt_aom_variance64x64_avx512` | `310` (`0.68%`) | `298` (`0.52%`) | Active (8b: 2.2% less, 10b: 5.4% less) | — | — | — |
| `svt_aom_sub_pixel_variance16x16_avx512vnni` | `287` (`0.63%`) | `318` (`0.55%`) | Active (8b: new/split, 10b: new/split) | — | — | — |
| `sad_16_pre_avx512_call` | `274` (`0.60%`) | `240` (`0.42%`) | Active (8b: new/split, 10b: new/split) | — | — | — |
| `svt_aom_variance32x32_avx512` | `248` (`0.54%`) | `253` (`0.44%`) | Active (8b: 1.6% less, 10b: 4.1% more) | — | — | — |
| `md_full_pel_search.constprop.0.isra.0` | `235` (`0.51%`) | `241` (`0.42%`) | Active (8b: 6.7% less, 10b: 12.0% less) | — | — | — |
| `vw_xslide_16` | `185` (`0.40%`) | `179` (`0.31%`) | Active (8b: new/split, 10b: new/split) | — | — | — |
| Remaining (62 smaller symbols) | `2,072` (`4.52%`) | `2,482` (`4.30%`) | Unlisted/replaced (8b: 55.3% less, 10b: 51.9% less) | — | — | Includes symbols replaced by AVX-512/VNNI or inlined |

#### 1.2 Inter Prediction (Convolve / MC / OBMC) — 8-bit: **12.88%** (`5,897`) | 10-bit: **13.39%** (`7,730`) | 8b: 5.6% less, 10b: 12.7% less

| Symbol | 8-bit | 10-bit | Status (vs Base `SIGPROF`) | Shipped Versions | Tried & Reverted / Rejected | Open / Remaining Notes |
| :--- | ---: | ---: | :--- | :--- | :--- | :--- |
| `svt_av1_convolve_2d_sr_hor_6tap_avx512vnni` | `935` (`2.04%`) | `971` (`1.68%`) | AVX-512 VNNI (8b: new/split, 10b: new/split) | `h_v2.11`, `h_v2.14` | `vpbroadcastw` (§4) | Renamed from non-VNNI base; open for micro-tuning |
| `svt_av1_jnt_convolve_2d_avx512vnni` | `738` (`1.61%`) | `832` (`1.44%`) | AVX-512 VNNI (8b: new/split, 10b: new/split) | `h_v2.10` | `noinline` split (§4) | Zero ZMM spills; 64B stores |
| `svt_aom_inter_pu_prediction_av1` | `599` (`1.31%`) | `568` (`0.98%`) | Open (wrapper) (8b: 51.3% more, 10b: 48.3% more) | — | — | Inter prediction dispatch wrapper |
| `convolve_2d_sr_ver_6tap_vnni` | `467` (`1.02%`) | `467` (`0.81%`) | Optimized (VNNI) (8b: new/split, 10b: new/split) | `h_v2.11` | — | Shared vertical 6-tap VNNI |
| `svt_av1_jnt_convolve_2d_copy_avx512` | `314` (`0.69%`) | `336` (`0.58%`) | Active (8b: 5.1% less, 10b: 0.0%) | — | — | — |
| `svt_av1_convolve_2d_copy_sr_avx512` | `229` (`0.50%`) | `233` (`0.40%`) | Active (8b: 5.4% less, 10b: 8.4% more) | — | — | — |
| `svt_av1_convolve_x_sr_avx512` | `244` (`0.53%`) | `213` (`0.37%`) | Active (8b: 16.2% less, 10b: 29.2% less) | — | — | — |
| `svt_av1_highbd_convolve_2d_sr_avx512` | `0` (`0.00%`) | `449` (`0.78%`) | Optimized (10b: new/split) | `h_v2.39` | — | AVX-512BW 10-bit 2D convolve |
| `svt_av1_convolve_y_sr_avx512` | `235` (`0.51%`) | `205` (`0.36%`) | Active (8b: 15.2% more, 10b: 3.0% more) | — | — | — |
| `jnt_convolve_x_6tap_avx512.lto_priv.0` | `219` (`0.48%`) | `216` (`0.37%`) | Active (8b: 9.9% less, 10b: 31.9% less) | — | — | — |
| `svt_av1_highbd_jnt_convolve_2d_avx512` | `0` (`0.00%`) | `408` (`0.71%`) | Optimized (10b: new/split) | `h_v2.39` | — | AVX-512BW 10-bit joint convolve |
| `svt_inter_predictor_light_pd1` | `206` (`0.45%`) | `193` (`0.33%`) | Active (8b: 5.9% less, 10b: 12.7% less) | — | — | — |
| `jnt_convolve_y_6tap_avx512.lto_priv.0` | `142` (`0.31%`) | `156` (`0.27%`) | Active (8b: 6.8% more, 10b: 0.6% less) | — | — | — |
| `convolve_2d_sr_ver_2tap_vnni` | `134` (`0.29%`) | `135` (`0.23%`) | Active (8b: new/split, 10b: new/split) | — | — | — |
| `svt_av1_convolve_2d_sr_hor_8tap_avx512vnni` | `130` (`0.28%`) | `109` (`0.19%`) | Active (8b: new/split, 10b: new/split) | — | — | — |
| Remaining (49 smaller symbols) | `1,305` (`2.85%`) | `2,239` (`3.88%`) | Unlisted/replaced (8b: 68.8% less, 10b: 66.7% less) | — | — | Includes symbols replaced by AVX-512/VNNI or inlined |

#### 1.3 Transforms (Fwd & Inv DCT/ADST/IDTX) — 8-bit: **12.74%** (`5,835`) | 10-bit: **11.87%** (`6,853`) | 8b: 15.6% less, 10b: 16.9% less

| Symbol | 8-bit | 10-bit | Status (vs Base `SIGPROF`) | Shipped Versions | Tried & Reverted / Rejected | Open / Remaining Notes |
| :--- | ---: | ---: | :--- | :--- | :--- | :--- |
| `svt_av1_fwd_txfm2d_16x16_N4_sub_dct_avx512` | `748` (`1.63%`) | `786` (`1.36%`) | Optimized (8b: new/split, 10b: new/split) | `h_v2.12`, `h_v2.21` | `vpdpwssd` VNNI (§4) | Renamed from AVX2 base; 2-stream load |
| `tx_type_search` | `309` (`0.67%`) | `402` (`0.70%`) | Active (8b: 9.6% less, 10b: 11.1% less) | — | — | — |
| `fdct64_x32_eo_13` | `347` (`0.76%`) | `321` (`0.56%`) | Optimized (8b: new/split, 10b: new/split) | `h_v2.51` | — | Compile-time `cos_bit=13` specialization |
| `fdct32_x32_avx512.lto_priv.0` | `374` (`0.82%`) | `284` (`0.49%`) | Active (8b: 24.7% more, 10b: 10.1% more) | — | — | — |
| `fdct64_x32_eo_10` | `341` (`0.74%`) | `312` (`0.54%`) | Optimized (8b: new/split, 10b: new/split) | `h_v2.51` | — | Compile-time `cos_bit=10` specialization |
| `svt_av1_fwd_txfm2d_64x64_energy_lbd_avx512` | `302` (`0.66%`) | `315` (`0.55%`) | Active (8b: new/split, 10b: new/split) | — | — | — |
| `svt_lbd_fwd_txfm2d_16x16_dct_avx512` | `309` (`0.67%`) | `211` (`0.37%`) | Optimized (8b: new/split, 10b: new/split) | `h_v2.19`, `h_v2.22` | — | Replaced AVX2 16x16 DCT |
| `av1_fdct64_new_avx512` | `263` (`0.57%`) | `215` (`0.37%`) | Active (8b: 73.6% less, 10b: 78.7% less) | — | — | — |
| `svt_av1_fwd_txfm2d_8x8_avx512` | `176` (`0.38%`) | `240` (`0.42%`) | Active (8b: new/split, 10b: new/split) | — | — | — |
| `svt_lbd_fwd_txfm2d_32x32_dct_avx512` | `217` (`0.47%`) | `183` (`0.32%`) | Optimized (8b: 10.7% more, 10b: 23.8% less) | — | — | Native AVX-512 32x32 DCT |
| `svt_inv_txfm_add_dct_dct_16x16_8bit_avx512vnni` | `174` (`0.38%`) | `156` (`0.27%`) | Optimized (VNNI) (8b: new/split, 10b: new/split) | `h_v2.29`, `h_v2.31` | Fused 32b IDCT (§4) | 16-bit `eob`-pruned; `vpmaddwd+vpaddd` |
| `transpose_16nx16m_inv_avx512.lto_priv.0` | `100` (`0.22%`) | `129` (`0.22%`) | Active (8b: 2.0% more, 10b: 15.2% more) | — | — | — |
| `perform_tx_partitioning.lto_priv.0` | `114` (`0.25%`) | `108` (`0.19%`) | Active (8b: 0.0%, 10b: 12.2% less) | — | — | — |
| `svt_av1_fwd_txfm2d_16x16_avx512` | `62` (`0.14%`) | `155` (`0.27%`) | Active (8b: 28.7% less, 10b: 3.7% less) | — | — | — |
| `fdct16x16_avx512.constprop.0` | `33` (`0.07%`) | `181` (`0.31%`) | Active (8b: 40.0% less, 10b: 18.5% less) | — | — | — |
| Remaining (214 smaller symbols) | `1,966` (`4.29%`) | `2,855` (`4.95%`) | Unlisted/replaced (8b: 58.4% less, 10b: 49.6% less) | — | — | Includes symbols replaced by AVX-512/VNNI or inlined |

#### 1.4 Mode Decision, Partitioning & Orchestration — 8-bit: **11.57%** (`5,301`) | 10-bit: **10.43%** (`6,020`) | 8b: 3.6% less, 10b: 9.5% more

| Symbol | 8-bit | 10-bit | Status (vs Base `SIGPROF`) | Shipped Versions | Tried & Reverted / Rejected | Open / Remaining Notes |
| :--- | ---: | ---: | :--- | :--- | :--- | :--- |
| `md_encode_block` | `848` (`1.85%`) | `932` (`1.61%`) | Partially tuned (8b: 7.1% less, 10b: 3.1% more) | `h_v3.1` | `h_v3.2` / `h_v2.53` (§4) | Counting sort cached + `count == 1` fast path |
| `md_stage_0.lto_priv.0` | `774` (`1.69%`) | `847` (`1.47%`) | Open (control flow) (8b: 0.5% less, 10b: 4.2% less) | — | `h_v3.2` / `h_v2.53` (§4) | Stage-0 candidate loop |
| `full_loop_core.lto_priv.0` | `529` (`1.16%`) | `621` (`1.08%`) | Open (control flow) (8b: 4.3% less, 10b: 13.3% more) | — | — | Full RD loop driver |
| `svt_aom_full_loop_uv` | `362` (`0.79%`) | `474` (`0.82%`) | Audited flat (8b: 38.7% more, 10b: 90.4% more) | — | — | Flat PC profile (top PC `7` / `13` samples) |
| `svt_aom_pick_partition_pd0` | `365` (`0.80%`) | `417` (`0.72%`) | Open (control flow) (8b: 14.5% less, 10b: 7.1% less) | — | — | ME MV lookups & bitfield RMW |
| `generate_md_stage_0_cand.isra.0` | `332` (`0.72%`) | `393` (`0.68%`) | Open (control flow) (8b: 8.3% less, 10b: 9.2% less) | — | `h_v3.2` (§4) | Stage-0 candidate generator |
| `svt_aom_inter_fast_cost` | `248` (`0.54%`) | `275` (`0.48%`) | Active (8b: 3.3% more, 10b: 4.2% more) | — | — | — |
| `svt_aom_pick_partition` | `219` (`0.48%`) | `244` (`0.42%`) | Active (8b: 6.8% more, 10b: 20.2% more) | — | — | — |
| `svt_av1_copy_wxh_8bit_avx512` | `333` (`0.73%`) | `116` (`0.20%`) | Active (8b: 4.6% less, 10b: 8.7% less) | — | — | — |
| `sort_fast_cost_based_candidates.isra.0` | `131` (`0.29%`) | `162` (`0.28%`) | Active (8b: 13.8% less, 10b: 11.0% more) | — | — | — |
| `init_md_scan` | `120` (`0.26%`) | `124` (`0.21%`) | Active (8b: 13.7% less, 10b: 14.5% less) | — | — | — |
| `copy_recon_md.lto_priv.0` | `126` (`0.28%`) | `115` (`0.20%`) | Active (8b: 23.5% more, 10b: 25.0% more) | — | — | — |
| `svt_aom_mode_decision_kernel_iter` | `85` (`0.19%`) | `140` (`0.24%`) | Active (8b: 22.7% less, 10b: 26.1% more) | — | — | — |
| `svt_aom_full_cost` | `110` (`0.24%`) | `93` (`0.16%`) | Active (8b: 14.6% more, 10b: 10.7% more) | — | — | — |
| `svt_aom_product_full_mode_decision` | `113` (`0.25%`) | `69` (`0.12%`) | Active (8b: 16.3% less, 10b: 0.0%) | — | — | — |
| Remaining (29 smaller symbols) | `606` (`1.32%`) | `998` (`1.73%`) | Unlisted/replaced (8b: 10.8% less, 10b: 26.2% more) | — | — | Includes symbols replaced by AVX-512/VNNI or inlined |

#### 1.5 RDOQ, Optimize-B & Coeff Cost/Context — 8-bit: **10.89%** (`4,986`) | 10-bit: **10.20%** (`5,889`) | 8b: 5.9% less, 10b: 2.1% less

| Symbol | 8-bit | 10-bit | Status (vs Base `SIGPROF`) | Shipped Versions | Tried & Reverted / Rejected | Open / Remaining Notes |
| :--- | ---: | ---: | :--- | :--- | :--- | :--- |
| `update_coeff_eob_loop_2d_nz_noqm.constprop.0` | `946` (`2.07%`) | `1,105` (`1.91%`) | Optimized (split) (8b: new/split, 10b: new/split) | `h_v2.26`, `h_v2.45` | 4-wide `bc0_16` / `h_v2.53` (§4) | Split out of `svt_av1_optimize_b` |
| `update_coeff_simple_loop_2d_nz_noqm` | `550` (`1.20%`) | `653` (`1.13%`) | Optimized (split) (8b: new/split, 10b: new/split) | `h_v2.26`, `h_v2.45` | — | Split out of `svt_av1_optimize_b` |
| `svt_av1_optimize_b_fast.isra.0` | `417` (`0.91%`) | `581` (`1.01%`) | Optimized (split) (8b: new/split, 10b: new/split) | `h_v2.26`, `h_v2.34` | — | Compact `OptBSimpleNoqmCtx` |
| `refresh_nz_ctx_2d` | `440` (`0.96%`) | `437` (`0.76%`) | Active (8b: new/split, 10b: new/split) | — | — | — |
| `update_coeff_simple_ge2_noqm` | `380` (`0.83%`) | `432` (`0.75%`) | Optimized (split) (8b: new/split, 10b: new/split) | `h_v2.26`, `h_v2.45` | — | Split out of `svt_av1_optimize_b` |
| `cost_coeffs_mid_raster_2d` | `363` (`0.79%`) | `383` (`0.66%`) | Active (8b: 4.3% more, 10b: 5.5% more) | — | — | — |
| `update_coeff_eob_loop_generic.constprop.0` | `283` (`0.62%`) | `381` (`0.66%`) | Active (8b: new/split, 10b: new/split) | — | — | — |
| `svt_av1_cost_coeffs_txb` | `245` (`0.53%`) | `295` (`0.51%`) | Active (8b: 28.8% less, 10b: 25.7% less) | — | — | — |
| `av1_write_coeffs_txb_1d` | `195` (`0.43%`) | `231` (`0.40%`) | Active (8b: 5.8% less, 10b: 1.3% more) | — | — | — |
| `svt_av1_get_nz_map_contexts_2d_rows_avx512` | `181` (`0.40%`) | `199` (`0.34%`) | Active (8b: new/split, 10b: new/split) | — | — | — |
| `svt_av1_compute_cul_level_avx512` | `131` (`0.29%`) | `185` (`0.32%`) | Active (8b: new/split, 10b: new/split) | — | — | — |
| `svt_aom_get_txb_ctx.isra.0` | `127` (`0.28%`) | `185` (`0.32%`) | Active (8b: 2.4% more, 10b: 2.8% more) | — | — | — |
| `svt_av1_txb_init_levels_avx512` | `145` (`0.32%`) | `153` (`0.27%`) | Active (8b: 7.4% more, 10b: 23.4% more) | — | — | — |
| `update_b` | `155` (`0.34%`) | `104` (`0.18%`) | Active (8b: 11.4% less, 10b: 14.3% more) | — | — | — |
| `svt_aom_txb_estimate_coeff_bits.isra.0` | `115` (`0.25%`) | `139` (`0.24%`) | Active (8b: 25.0% more, 10b: 28.7% more) | — | — | — |
| Remaining (8 smaller symbols) | `313` (`0.68%`) | `426` (`0.74%`) | Unlisted/replaced (8b: 91.9% less, 10b: 90.6% less) | — | — | Includes symbols replaced by AVX-512/VNNI or inlined |

#### 1.6 Picture Prep, 10b Pack/Unpack & Downsample — 8-bit: **2.50%** (`1,144`) | 10-bit: **7.06%** (`4,075`) | 8b: 19.2% less, 10b: 0.3% less

| Symbol | 8-bit | 10-bit | Status (vs Base `SIGPROF`) | Shipped Versions | Tried & Reverted / Rejected | Open / Remaining Notes |
| :--- | ---: | ---: | :--- | :--- | :--- | :--- |
| `svt_aom_src_var_avx512icl` | `813` (`1.78%`) | `741` (`1.28%`) | Optimized (8b: 21.1% less, 10b: 17.0% less) | `h_v2.15`, `h_v2.19`, `h_v2.53` | — | Transpose-add reductions; `idiv=0` |
| `svt_enc_msb_pack2d_avx2_intrin_al` | `0` (`0.00%`) | `1,128` (`1.95%`) | Bandwidth-bound (10b: 1.4% less) | `h_v2.54` (caller) | 32-px loop (§4) | 10-bit packing |
| `svt_compressed_packmsb_avx2_intrin` | `0` (`0.00%`) | `827` (`1.43%`) | Bandwidth-bound (10b: 1.3% less) | — | `pack_unpack_avx512` (§4) | 10-bit MSB compress |
| `svt_unpack_and_2bcompress_avx2` | `0` (`0.00%`) | `404` (`0.70%`) | Open (AVX2) (10b: 0.2% more) | — | — | Likely bandwidth bound; untested alone |
| `prepare_input_picture.lto_priv.0` | `0` (`0.00%`) | `323` (`0.56%`) | Active (10b: 1918.8% more) | — | — | — |
| `svt_enc_msb_un_pack2d_avx2_intrin` | `0` (`0.00%`) | `296` (`0.51%`) | Open (AVX2) (10b: 2.4% more) | — | — | Likely bandwidth bound; untested alone |
| `svt_aom_downsample_filtering_input_picture` | `92` (`0.20%`) | `95` (`0.16%`) | Active (8b: 13.2% less, 10b: 1.0% less) | — | — | — |
| `svt_aom_src_var_prep_avx512icl` | `80` (`0.17%`) | `79` (`0.14%`) | Active (8b: 20.8% less, 10b: 2.6% more) | — | — | — |
| `svt_aom_downsample_2d_avx512` | `79` (`0.17%`) | `70` (`0.12%`) | Optimized (8b: new/split, 10b: new/split) | `h_v2.35`, `h_v3.1` | — | Replaced `downsample_2d_avx2` (`decim_step == 2`) |
| `svt_aom_generate_padding` | `45` (`0.10%`) | `30` (`0.05%`) | Active (8b: 28.6% more, 10b: 3.2% less) | — | — | — |
| `svt_ext_all_sad_prep_src_avx512` | `35` (`0.08%`) | `29` (`0.05%`) | Active (8b: 12.5% less, 10b: 3.6% more) | — | — | — |
| `svt_aom_pack2d_src` | `0` (`0.00%`) | `27` (`0.05%`) | Active (10b: 58.8% more) | — | — | — |
| `svt_aom_generate_padding16_bit` | `0` (`0.00%`) | `16` (`0.03%`) | Active (10b: 33.3% more) | — | — | — |
| `svt_aom_generate_padding_compressed_10bit.part.0` | `0` (`0.00%`) | `8` (`0.01%`) | Active (10b: 20.0% less) | — | — | — |
| `svt_aom_picture_analysis_kernel_iter` | `0` (`0.00%`) | `2` (`0.00%`) | Active (10b: new/split) | — | — | — |

#### 1.7 Intra Prediction (Luma/Chroma/CFL/Edge) — 8-bit: **4.68%** (`2,142`) | 10-bit: **5.94%** (`3,430`) | 8b: 13.0% less, 10b: 30.0% less

| Symbol | 8-bit | 10-bit | Status (vs Base `SIGPROF`) | Shipped Versions | Tried & Reverted / Rejected | Open / Remaining Notes |
| :--- | ---: | ---: | :--- | :--- | :--- | :--- |
| `svt_av1_intra_prediction` | `486` (`1.06%`) | `483` (`0.84%`) | Active (8b: 6.6% more, 10b: 24.2% more) | — | — | — |
| `build_intra_predictors_high` | `0` (`0.00%`) | `741` (`1.28%`) | Partially tuned (10b: 0.1% more) | `h_v2.49` | — | Dead memset removed; driver still open |
| `get_intra_edge_px` | `142` (`0.31%`) | `424` (`0.73%`) | Active (8b: 6.0% more, 10b: 11.6% more) | — | — | — |
| `build_intra_predictors` | `229` (`0.50%`) | `98` (`0.17%`) | Active (8b: 4.6% more, 10b: 2.0% less) | — | — | — |
| `inject_intra_candidates.lto_priv.0` | `134` (`0.29%`) | `155` (`0.27%`) | Active (8b: 13.0% less, 10b: 11.9% less) | — | — | — |
| `svt_av1_highbd_dr_prediction_z2_avx512` | `0` (`0.00%`) | `279` (`0.48%`) | Optimized (10b: new/split) | `h_v2.37` | — | Replaced `highbd_dr_prediction_z2_avx2` |
| `svt_av1_filter_intra_predictor_avx512vnni` | `159` (`0.35%`) | `119` (`0.21%`) | Active (8b: new/split, 10b: new/split) | — | — | — |
| `svt_aom_intra_fast_cost` | `121` (`0.26%`) | `127` (`0.22%`) | Active (8b: 4.0% less, 10b: 18.6% less) | — | — | — |
| `svt_av1_dr_prediction_z2_avx512` | `239` (`0.52%`) | `0` (`0.00%`) | Optimized (8b: 11.7% more) | `h_v3.1` | — | Added 8-bit small-up AVX-512 |
| `svt_av1_predict_intra_block` | `33` (`0.07%`) | `124` (`0.21%`) | Active (8b: 13.2% less, 10b: 24.4% less) | — | — | — |
| `svt_aom_get_intra_uv_fast_rate.isra.0` | `54` (`0.12%`) | `75` (`0.13%`) | Active (8b: 22.7% more, 10b: 17.2% more) | — | — | — |
| `svt_av1_filter_intra_edge_high_avx512` | `0` (`0.00%`) | `120` (`0.21%`) | Active (10b: new/split) | — | — | — |
| `highbd_dr_prediction_z1_16xn_avx2.isra.0` | `0` (`0.00%`) | `73` (`0.13%`) | Active (10b: 54.7% less) | — | — | — |
| `svt_cfl_predict_hbd_avx2` | `0` (`0.00%`) | `70` (`0.12%`) | Active (10b: 79.5% more) | — | — | — |
| `smooth_pred_64xh_avx512.constprop.0` | `31` (`0.07%`) | `30` (`0.05%`) | Active (8b: new/split, 10b: new/split) | — | — | — |
| Remaining (87 smaller symbols) | `514` (`1.12%`) | `512` (`0.89%`) | Unlisted/replaced (8b: 52.3% less, 10b: 79.8% less) | — | — | Includes symbols replaced by AVX-512/VNNI or inlined |

#### 1.8 Quantization & Inverse Quantization — 8-bit: **3.99%** (`1,829`) | 10-bit: **3.82%** (`2,203`) | 8b: 30.2% less, 10b: 34.6% less

| Symbol | 8-bit | 10-bit | Status (vs Base `SIGPROF`) | Shipped Versions | Tried & Reverted / Rejected | Open / Remaining Notes |
| :--- | ---: | ---: | :--- | :--- | :--- | :--- |
| `svt_aom_quantize_b_avx512` | `594` (`1.30%`) | `498` (`0.86%`) | Optimized (8b: new/split, 10b: new/split) | `h_v3.1` | Branchless `16_epi32` (§4) | 32-wide packed `ls > 0` + straight-line zero loop |
| `svt_aom_quantize_inv_quantize` | `480` (`1.05%`) | `565` (`0.98%`) | Active (8b: 7.3% less, 10b: 12.8% less) | — | — | — |
| `svt_av1_quantize_fp_avx512` | `390` (`0.85%`) | `244` (`0.42%`) | Active (8b: new/split, 10b: new/split) | — | — | — |
| `svt_av1_highbd_quantize_fp_avx512` | `0` (`0.00%`) | `363` (`0.63%`) | Optimized (10b: new/split) | `h_v2.38` | — | AVX-512BW 10-bit quantize_fp |
| `svt_av1_quantize_fp_32x32_avx512` | `161` (`0.35%`) | `189` (`0.33%`) | Active (8b: new/split, 10b: new/split) | — | — | — |
| `svt_av1_block_error_avx512` | `112` (`0.24%`) | `120` (`0.21%`) | Active (8b: new/split, 10b: new/split) | — | — | — |
| `svt_aom_highbd_quantize_b_avx512` | `0` (`0.00%`) | `108` (`0.19%`) | Active (10b: new/split) | — | — | — |
| `svt_aom_satd_avx512` | `43` (`0.09%`) | `60` (`0.10%`) | Active (8b: new/split, 10b: new/split) | — | — | — |
| `svt_aom_quantize_inv_quantize_light.constprop.0.isra.0` | `26` (`0.06%`) | `30` (`0.05%`) | Active (8b: 40.9% less, 10b: 21.1% less) | — | — | — |
| `svt_av1_quantize_fp_64x64_avx512` | `10` (`0.02%`) | `13` (`0.02%`) | Active (8b: new/split, 10b: new/split) | — | — | — |
| Remaining (2 smaller symbols) | `13` (`0.03%`) | `13` (`0.02%`) | Unlisted/replaced (8b: 99.4% less, 10b: 99.5% less) | — | — | Includes symbols replaced by AVX-512/VNNI or inlined |

#### 1.9 Residual & Distortion (SSE/MSE/Residual) — 8-bit: **3.63%** (`1,664`) | 10-bit: **3.52%** (`2,031`) | 8b: 19.1% less, 10b: 15.4% less

| Symbol | 8-bit | 10-bit | Status (vs Base `SIGPROF`) | Shipped Versions | Tried & Reverted / Rejected | Open / Remaining Notes |
| :--- | ---: | ---: | :--- | :--- | :--- | :--- |
| `svt_spatial_full_distortion_kernel_avx512vnni` | `639` (`1.40%`) | `499` (`0.86%`) | Optimized (VNNI) (8b: new/split, 10b: new/split) | `h_v2.16` | — | Replaced non-VNNI distortion kernel |
| `svt_residual_kernel8bit_avx512` | `401` (`0.88%`) | `376` (`0.65%`) | Optimized (8b: 10.9% less, 10b: 3.6% more) | — | — | AVX-512 8-bit residual |
| `svt_full_distortion_kernel32_bits_avx512` | `293` (`0.64%`) | `313` (`0.54%`) | Active (8b: new/split, 10b: new/split) | — | — | — |
| `svt_full_distortion_kernel16_bits_avx512` | `0` (`0.00%`) | `372` (`0.64%`) | Optimized (10b: new/split) | `h_v2.40` | — | AVX-512BW 10-bit distortion |
| `svt_spatial_full_distortion_kernel_avx512` | `143` (`0.31%`) | `42` (`0.07%`) | Active (8b: 83.4% less, 10b: 93.4% less) | — | — | — |
| `svt_full_distortion_kernel_cbf_zero32_bits_avx512` | `80` (`0.17%`) | `98` (`0.17%`) | Active (8b: new/split, 10b: new/split) | — | — | — |
| `svt_residual_kernel16bit_avx512` | `0` (`0.00%`) | `147` (`0.25%`) | Optimized (10b: new/split) | `h_v2.40` | — | AVX-512BW 10-bit residual |
| `svt_aom_highbd_mse16x16_avx512` | `0` (`0.00%`) | `146` (`0.25%`) | Active (10b: new/split) | — | — | — |
| `svt_aom_mse16x16_avx512vnni` | `88` (`0.19%`) | `0` (`0.00%`) | Active (8b: new/split) | — | — | — |
| `svt_aom_highbd_sse_avx2` | `0` (`0.00%`) | `37` (`0.06%`) | Active (10b: 5.1% less) | — | — | — |
| Remaining (2 smaller symbols) | `20` (`0.04%`) | `1` (`0.00%`) | Unlisted/replaced (8b: 97.3% less, 10b: 99.9% less) | — | — | Includes symbols replaced by AVX-512/VNNI or inlined |

#### 1.10 In-Loop Filter: CDEF — 8-bit: **2.86%** (`1,308`) | 10-bit: **3.20%** (`1,845`) | 8b: 20.7% less, 10b: 13.8% less

| Symbol | 8-bit | 10-bit | Status (vs Base `SIGPROF`) | Shipped Versions | Tried & Reverted / Rejected | Open / Remaining Notes |
| :--- | ---: | ---: | :--- | :--- | :--- | :--- |
| `svt_cdef_filter_block_8xn_16_avx512` | `0` (`0.00%`) | `921` (`1.60%`) | Optimized (10b: 18.0% less) | `h_v2.44` | Stride spec / `h_v2.53` (§4) | Tap spills removed |
| `svt_cdef_filter_block_8bit_avx512` | `810` (`1.77%`) | `0` (`0.00%`) | Optimized (8b: new/split) | `h_v2.13`, `h_v2.44` | — | Replaced `cdef_8xn_native_s1` |
| `svt_cdef_filter_block_4xn_16_avx512vl` | `0` (`0.00%`) | `314` (`0.54%`) | Optimized (10b: new/split) | `h_v2.41` | — | AVX-512VL 10-bit chroma CDEF |
| `cdef_seg_search.isra.0` | `71` (`0.16%`) | `115` (`0.20%`) | Active (8b: 9.2% more, 10b: 155.6% more) | — | — | — |
| `svt_cdef_filter_fb.constprop.0` | `0` (`0.00%`) | `151` (`0.26%`) | Active (10b: 13.7% less) | — | — | — |
| `svt_cdef_filter_fb_lbd` | `112` (`0.24%`) | `0` (`0.00%`) | Active (8b: 17.6% less) | — | — | — |
| `svt_av1_cdef_frame` | `39` (`0.09%`) | `65` (`0.11%`) | Active (8b: 17.0% less, 10b: 209.5% more) | — | — | — |
| `svt_aom_compute_cdef_dist_16bit_avx512` | `0` (`0.00%`) | `85` (`0.15%`) | Active (10b: new/split) | — | — | — |
| `svt_sb_compute_cdef_list.isra.0` | `31` (`0.07%`) | `31` (`0.05%`) | Active (8b: 13.9% less, 10b: 8.8% less) | — | — | — |
| `cdef_filter_block_8xn_8_bounded_avx2` | `61` (`0.13%`) | `0` (`0.00%`) | Active (8b: 7.0% more) | — | — | — |
| Remaining (11 smaller symbols) | `184` (`0.40%`) | `163` (`0.28%`) | Unlisted/replaced (8b: 85.9% less, 10b: 78.0% less) | — | — | Includes symbols replaced by AVX-512/VNNI or inlined |

#### 1.11 MV Prediction & Reference MV List — 8-bit: **3.85%** (`1,764`) | 10-bit: **3.14%** (`1,811`) | 8b: 24.1% more, 10b: 22.6% more

| Symbol | 8-bit | 10-bit | Status (vs Base `SIGPROF`) | Shipped Versions | Tried & Reverted / Rejected | Open / Remaining Notes |
| :--- | ---: | ---: | :--- | :--- | :--- | :--- |
| `setup_ref_mv_list` | `980` (`2.14%`) | `979` (`1.70%`) | Partially tuned (8b: 36.5% more, 10b: 29.0% more) | `h_v2.30`, `h_v2.50` | — | Hoisted `tpl_mvs` cache & prefetch; latency bound |
| `svt_aom_choose_best_av1_mv_pred` | `258` (`0.56%`) | `265` (`0.46%`) | Active (8b: 41.0% more, 10b: 33.8% more) | — | — | — |
| `mv_is_already_injected.lto_priv.0` | `134` (`0.29%`) | `172` (`0.30%`) | Active (8b: 6.9% less, 10b: 8.2% more) | — | — | — |
| `add_ref_mv_candidate` | `138` (`0.30%`) | `129` (`0.22%`) | Active (8b: 2.2% more, 10b: 26.5% more) | — | — | — |
| `add_ref_mv_candidate_all_refs.constprop.0` | `102` (`0.22%`) | `115` (`0.20%`) | Active (8b: 16.4% less, 10b: 1.7% less) | — | — | — |
| `estimate_ref_frames_num_bits.isra.0` | `78` (`0.17%`) | `78` (`0.14%`) | Active (8b: 62.5% more, 10b: 34.5% more) | — | — | — |
| `derive_me_offsets.lto_priv.0` | `65` (`0.14%`) | `63` (`0.11%`) | Active (8b: 3.2% more, 10b: 14.9% less) | — | — | — |
| `svt_aom_gm_get_motion_vector_enc` | `9` (`0.02%`) | `9` (`0.02%`) | Active (8b: 28.6% more, 10b: 10.0% less) | — | — | — |
| `svt_aom_set_dist_based_ref_pruning_controls` | `0` (`0.00%`) | `1` (`0.00%`) | Active (8b: 100.0% less, 10b: new/split) | — | — | — |

#### 1.12 TPL (Flow Dispenser / Synthesizer / Stats) — 8-bit: **3.29%** (`1,508`) | 10-bit: **2.99%** (`1,726`) | 8b: 36.5% less, 10b: 27.4% less

| Symbol | 8-bit | 10-bit | Status (vs Base `SIGPROF`) | Shipped Versions | Tried & Reverted / Rejected | Open / Remaining Notes |
| :--- | ---: | ---: | :--- | :--- | :--- | :--- |
| `tpl_mc_flow_dispenser_sb_generic` | `613` (`1.34%`) | `604` (`1.05%`) | Partially tuned (8b: 6.8% less, 10b: 6.4% less) | `h_v2.36`, `h_v2.48` | — | Trimmed copies & STLF fix |
| `tpl_mc_flow_synthesizer` | `320` (`0.70%`) | `334` (`0.58%`) | Active (8b: 27.6% less, 10b: 24.9% less) | — | — | — |
| `compute_stats_win5_avx512.lto_priv.0` | `0` (`0.00%`) | `417` (`0.72%`) | Active (8b: 100.0% less, 10b: 4.5% more) | — | — | — |
| `compute_stats_win5_vnni_8bit.lto_priv.0` | `294` (`0.64%`) | `0` (`0.00%`) | Optimized (VNNI) (8b: new/split) | `h_v2.24` | Step-1 (§4) | Inline `vpdpwssd` |
| `motion_field_projection` | `121` (`0.26%`) | `130` (`0.23%`) | Active (8b: 9.7% less, 10b: 8.3% more) | — | — | — |
| `svt_av1_compute_stats_highbd_avx512` | `0` (`0.00%`) | `188` (`0.33%`) | Active (10b: 7.4% more) | — | — | — |
| `svt_av1_compute_stats_avx512` | `84` (`0.18%`) | `0` (`0.00%`) | Active (8b: 5.6% less) | — | — | — |
| `get_sb_tpl_inter_stats.isra.0` | `33` (`0.07%`) | `38` (`0.07%`) | Active (8b: 5.7% less, 10b: 2.7% more) | — | — | — |
| `compute_stats_win5_avx512.constprop.0` | `29` (`0.06%`) | `0` (`0.00%`) | Active (8b: 92.9% less, 10b: 100.0% less) | — | — | — |
| `svt_aom_tpl_disp_kernel_iter` | `6` (`0.01%`) | `10` (`0.02%`) | Active (8b: 60.0% less, 10b: 9.1% less) | — | — | — |
| Remaining (2 smaller symbols) | `8` (`0.02%`) | `5` (`0.01%`) | Unlisted/replaced (8b: 98.7% less, 10b: 99.1% less) | — | — | Includes symbols replaced by AVX-512/VNNI or inlined |

#### 1.13 Other / Misc (unbucketed helpers) — 8-bit: **2.94%** (`1,347`) | 10-bit: **2.60%** (`1,502`) | 8b: 46.7% less, 10b: 49.7% less

| Symbol | 8-bit | 10-bit | Status (vs Base `SIGPROF`) | Shipped Versions | Tried & Reverted / Rejected | Open / Remaining Notes |
| :--- | ---: | ---: | :--- | :--- | :--- | :--- |
| `svt_aom_dc_sad_avx2` | `56` (`0.12%`) | `60` (`0.10%`) | Active (8b: 3.7% more, 10b: 25.0% more) | — | — | — |
| `svt_aom_set_nics` | `50` (`0.11%`) | `49` (`0.08%`) | Active (8b: 6.4% more, 10b: 4.3% more) | — | — | — |
| `produce_temporally_filtered_pic.isra.0` | `48` (`0.10%`) | `40` (`0.07%`) | Active (8b: 29.7% more, 10b: 25.9% less) | — | — | — |
| `svt_copy_mi_map_grid_avx2` | `43` (`0.09%`) | `43` (`0.07%`) | Active (8b: 0.0%, 10b: 6.5% less) | — | — | — |
| `set_start_end_depth.constprop.0` | `38` (`0.08%`) | `47` (`0.08%`) | Active (8b: 15.6% less, 10b: 2.2% more) | — | — | — |
| `svt_aom_estimate_coefficients_rate` | `42` (`0.09%`) | `34` (`0.06%`) | Active (8b: 7.7% more, 10b: 15.0% less) | — | — | — |
| `svt_av1_count_overlappable_neighbors.isra.0` | `36` (`0.08%`) | `38` (`0.07%`) | Active (8b: 9.1% more, 10b: 17.4% less) | — | — | — |
| `determine_best_references.isra.0` | `38` (`0.08%`) | `35` (`0.06%`) | Active (8b: 0.0%, 10b: 40.0% more) | — | — | — |
| `av1_cost_calc_cfl.constprop.0` | `28` (`0.06%`) | `39` (`0.07%`) | Active (8b: 76.1% less, 10b: 78.7% less) | — | — | — |
| `svt_aom_rate_control_kernel_iter` | `31` (`0.07%`) | `34` (`0.06%`) | Active (8b: 8.8% less, 10b: 6.2% more) | — | — | — |
| Remaining (179 smaller symbols) | `937` (`2.05%`) | `1,083` (`1.88%`) | Unlisted/replaced (8b: 54.1% less, 10b: 55.3% less) | — | — | Includes symbols replaced by AVX-512/VNNI or inlined |

#### 1.14 In-Loop Filter: Deblocking (DLF) — 8-bit: **1.04%** (`476`) | 10-bit: **1.65%** (`955`) | 8b: 3.3% less, 10b: 17.0% less

| Symbol | 8-bit | 10-bit | Status (vs Base `SIGPROF`) | Shipped Versions | Tried & Reverted / Rejected | Open / Remaining Notes |
| :--- | ---: | ---: | :--- | :--- | :--- | :--- |
| `svt_av1_filter_block_plane_vert` | `131` (`0.29%`) | `188` (`0.33%`) | Active (8b: 4.0% more, 10b: 3.9% more) | — | — | — |
| `svt_av1_filter_block_plane_horz` | `129` (`0.28%`) | `149` (`0.26%`) | Active (8b: 22.9% more, 10b: 9.6% more) | — | — | — |
| `svt_aom_highbd_lpf_vertical_14_avx512` | `0` (`0.00%`) | `247` (`0.43%`) | Optimized (10b: new/split) | `h_v2.42` | — | AVX-512VL 10-bit DLF w/ early-exit |
| `svt_aom_highbd_lpf_vertical_6_avx512` | `0` (`0.00%`) | `136` (`0.24%`) | Active (10b: new/split) | — | — | — |
| `svt_aom_highbd_lpf_horizontal_14_avx512` | `0` (`0.00%`) | `95` (`0.16%`) | Active (10b: new/split) | — | — | — |
| `svt_aom_highbd_lpf_horizontal_6_avx512` | `0` (`0.00%`) | `66` (`0.11%`) | Active (10b: new/split) | — | — | — |
| `svt_aom_lpf_horizontal_14_quad_avx2` | `65` (`0.14%`) | `0` (`0.00%`) | Active (8b: 19.8% less) | — | — | — |
| `svt_aom_lpf_horizontal_6_quad_avx2` | `53` (`0.12%`) | `0` (`0.00%`) | Active (8b: 0.0%) | — | — | — |
| Remaining (15 smaller symbols) | `98` (`0.21%`) | `74` (`0.13%`) | Unlisted/replaced (8b: 22.8% less, 10b: 91.1% less) | — | — | Includes symbols replaced by AVX-512/VNNI or inlined |

#### 1.15 libc (memmove/memset/memcpy/pthread/etc.) — 8-bit: **2.25%** (`1,030`) | 10-bit: **1.57%** (`907`) | 8b: 10.3% more, 10b: 30.6% less

| Symbol | 8-bit | 10-bit | Status (vs Base `SIGPROF`) | Shipped Versions | Tried & Reverted / Rejected | Open / Remaining Notes |
| :--- | ---: | ---: | :--- | :--- | :--- | :--- |
| `__memmove_evex_unaligned_erms` | `549` (`1.20%`) | `307` (`0.53%`) | EVEX AVX-512 (8b: 25.9% more, 10b: 50.6% less) | `h_v2.24`, `h_v2.47`, `h_v2.48` | — | Larger memory ops stay on glibc EVEX |
| `__memset_evex_unaligned_erms` | `114` (`0.25%`) | `194` (`0.34%`) | EVEX AVX-512 (8b: 15.6% less, 10b: 25.4% less) | `h_v2.24`, `h_v2.47`, `h_v2.48` | — | Larger memory ops stay on glibc EVEX |
| Remaining `libc` symbols | `367` (`0.80%`) | `406` (`0.70%`) | Runtime (8b: 1.1% more, 10b: 4.2% less) | — | — | Threading/sync/small calls |

#### 1.16 In-Loop Filter: Loop Restoration (Wiener/SGR) — 8-bit: **0.64%** (`295`) | 10-bit: **0.79%** (`455`) | 8b: 8.1% more, 10b: 24.0% less

| Symbol | 8-bit | 10-bit | Status (vs Base `SIGPROF`) | Shipped Versions | Tried & Reverted / Rejected | Open / Remaining Notes |
| :--- | ---: | ---: | :--- | :--- | :--- | :--- |
| `svt_av1_highbd_wiener_convolve_add_src_avx512` | `0` (`0.00%`) | `289` (`0.50%`) | Optimized (10b: new/split) | `h_v2.41` | — | AVX-512BW/VL 10-bit wiener convolve |
| `search_wiener_seg` | `107` (`0.23%`) | `100` (`0.17%`) | Active (8b: 15.1% more, 10b: 8.7% more) | — | — | — |
| `svt_av1_wiener_convolve_add_src_avx512` | `127` (`0.28%`) | `0` (`0.00%`) | Optimized (8b: 2.3% less) | — | — | AVX-512 8-bit wiener convolve |
| `svt_search_one_dual_avx512` | `56` (`0.12%`) | `53` (`0.09%`) | Active (8b: 24.4% more, 10b: 8.2% more) | — | — | — |
| `svt_av1_loop_restoration_filter_unit` | `4` (`0.01%`) | `2` (`0.00%`) | Active (8b: 100.0% more, 10b: 66.7% less) | — | — | — |
| `svt_av1_loop_restoration_filter_frame.constprop.0` | `0` (`0.00%`) | `5` (`0.01%`) | Active (10b: 150.0% more) | — | — | — |
| `linsolve_wiener` | `0` (`0.00%`) | `3` (`0.01%`) | Active (8b: 100.0% less, 10b: 50.0% more) | — | — | — |
| `wiener_filter_stripe_highbd` | `0` (`0.00%`) | `2` (`0.00%`) | Active (10b: 100.0% more) | — | — | — |
| Remaining (2 smaller symbols) | `1` (`0.00%`) | `1` (`0.00%`) | Unlisted/replaced (8b: 50.0% less, 10b: 99.8% less) | — | — | Includes symbols replaced by AVX-512/VNNI or inlined |

#### 1.17 Entropy Coding & Bitstream Packing — 8-bit: **0.67%** (`309`) | 10-bit: **0.68%** (`394`) | 8b: 1.3% less, 10b: 3.0% less

| Symbol | 8-bit | 10-bit | Status (vs Base `SIGPROF`) | Shipped Versions | Tried & Reverted / Rejected | Open / Remaining Notes |
| :--- | ---: | ---: | :--- | :--- | :--- | :--- |
| `svt_od_ec_encode_cdf_q15` | `132` (`0.29%`) | `129` (`0.22%`) | Low priority (8b: 11.9% more, 10b: 24.0% more) | — | — | Serial range coder |
| `write_modes_b.isra.0` | `81` (`0.18%`) | `80` (`0.14%`) | Active (8b: 13.8% less, 10b: 9.6% more) | — | — | — |
| `encode_b.lto_priv.0` | `11` (`0.02%`) | `93` (`0.16%`) | Active (8b: 8.3% less, 10b: 24.4% less) | — | — | — |
| `svt_aom_encode_sb.part.0.isra.0` | `26` (`0.06%`) | `28` (`0.05%`) | Active (8b: 116.7% more, 10b: 12.5% less) | — | — | — |
| `svt_aom_entropy_coding_kernel_iter` | `19` (`0.04%`) | `31` (`0.05%`) | Active (8b: 29.6% less, 10b: 34.8% more) | — | — | — |
| `svt_od_ec_encode_bool_q15` | `21` (`0.05%`) | `17` (`0.03%`) | Active (8b: 25.0% less, 10b: 39.3% less) | — | — | — |
| `avg_cdf_symbol.constprop.0` | `18` (`0.04%`) | `13` (`0.02%`) | Active (8b: 38.5% more, 10b: 18.8% less) | — | — | — |
| `od_ec_enc_flush.lto_priv.0` | `1` (`0.00%`) | `3` (`0.01%`) | Active (8b: 88.9% less, 10b: 57.1% less) | — | — | — |

#### 1.18 Temporal Filtering (ALTREF) — 8-bit: **0.74%** (`341`) | 10-bit: **0.68%** (`395`) | 8b: 33.8% less, 10b: 30.9% less

| Symbol | 8-bit | 10-bit | Status (vs Base `SIGPROF`) | Shipped Versions | Tried & Reverted / Rejected | Open / Remaining Notes |
| :--- | ---: | ---: | :--- | :--- | :--- | :--- |
| `tf_subpel_search` | `100` (`0.22%`) | `94` (`0.16%`) | Active (8b: 10.7% less, 10b: 19.0% less) | — | — | — |
| `svt_av1_apply_temporal_filter_planewise_medium_hbd_partial_avx512` | `0` (`0.00%`) | `172` (`0.30%`) | Optimized (10b: new/split) | `h_v2.48` | — | AVX-512 10-bit TF |
| `svt_av1_apply_temporal_filter_planewise_medium_partial_avx512` | `166` (`0.36%`) | `0` (`0.00%`) | Optimized (8b: new/split) | — | — | AVX-512 8-bit TF |
| `svt_aom_get_final_filtered_pixels_avx2` | `23` (`0.05%`) | `47` (`0.08%`) | Active (8b: 11.5% less, 10b: 2.2% more) | — | — | — |
| `svt_aom_apply_filtering_central_highbd_avx2` | `0` (`0.00%`) | `63` (`0.11%`) | Active (10b: 8.6% more) | — | — | — |
| `svt_aom_apply_filtering_central_avx2` | `44` (`0.10%`) | `0` (`0.00%`) | Active (8b: 15.4% less) | — | — | — |
| `svt_av1_init_temporal_filtering.isra.0` | `0` (`0.00%`) | `10` (`0.02%`) | Active (10b: 16.7% less) | — | — | — |
| `svt_av1_apply_temporal_filter_planewise_medium_hbd_avx512` | `0` (`0.00%`) | `5` (`0.01%`) | Active (10b: new/split) | — | — | — |
| Remaining (4 smaller symbols) | `8` (`0.02%`) | `4` (`0.01%`) | Unlisted/replaced (8b: 97.5% less, 10b: 98.8% less) | — | — | Includes symbols replaced by AVX-512/VNNI or inlined |

#### 1.19 App / Input Y4M I/O (SvtAv1EncApp) — 8-bit: **0.00%** (`0`) | 10-bit: **0.59%** (`343`) | 8b: 100.0% less, 10b: 3.4% less

| Symbol | 8-bit | 10-bit | Status (vs Base `SIGPROF`) | Shipped Versions | Tried & Reverted / Rejected | Open / Remaining Notes |
| :--- | ---: | ---: | :--- | :--- | :--- | :--- |
| `main` (`SvtAv1EncApp`) | `0` (`0.00%`) | `343` (`0.59%`) | Out of scope (I/O) (8b: 100.0% less, 10b: 3.4% less) | — | — | 10-bit Y4M read in `main` |

#### 1.20 libm (math) — 8-bit: **0.12%** (`57`) | 10-bit: **0.15%** (`86`) | 8b: 5.6% more, 10b: 3.4% less

| Symbol | 8-bit | 10-bit | Status (vs Base `SIGPROF`) | Shipped Versions | Tried & Reverted / Rejected | Open / Remaining Notes |
| :--- | ---: | ---: | :--- | :--- | :--- | :--- |
| `libm.so.6` (aggregate) | `57` (`0.12%`) | `86` (`0.15%`) | Low priority (8b: 5.6% more, 10b: 3.4% less) | — | — | Negligible share |

---

## 2. High-Level Pipeline Rollup

| Group | 8-bit | 10-bit | Status (vs Base `SIGPROF`) |
| :--- | ---: | ---: | :--- |
| Core Block Encoding & MD/RDO Loop *(Inter MC + TX + MD + RDOQ + Intra + Quant + Dist + MVP)* | **64.24%** | **62.31%** | 8b: 9.6% less, 10b: 11.8% less |
| Motion Estimation & Analysis *(ME/HME/Subpel/SrcVar)* | **18.70%** | **15.72%** | 8b: 9.1% less, 10b: 9.5% less |
| Pre-Encode, Pack/Unpack, TPL & I/O *(PicPrep + TPL + TF + App I/O)* | **6.54%** | **11.33%** | 8b: 30.5% less, 10b: 11.5% less |
| In-Loop Filters *(CDEF + DLF + Loop Restoration)* | **4.54%** | **5.64%** | 8b: 13.9% less, 10b: 16.3% less |
| Entropy Coding & Bitstream | **0.67%** | **0.68%** | 8b: 1.3% less, 10b: 3.0% less |
| Runtime / Unbucketed *(`libc` + `libm` + Other/Misc)* | **5.31%** | **4.32%** | 8b: 30.8% less, 10b: 43.1% less |

*(Individual bucket percentages are rounded to 2 decimal places; sums may vary by `0.01%–0.02%`. `wiener_convolve_add_src` is counted under Loop Restoration rather than Inter Prediction.)*

---

## 3. Remaining Non-AVX-512 (`AVX2`) Symbols in Top 120 (`prof_v31_15w_{8b,10b}`)

> Filtered index — see linked sub-tables for full status, versions, and notes.

| Symbol | Area | 8-bit | 10-bit | Note |
| :--- | :--- | ---: | ---: | :--- |
| `svt_enc_msb_pack2d_avx2_intrin_al` | §1.6 | `0` (`0.00%`) | `1,128` (`1.95%`) | Bandwidth-bound (`§4`) |
| `svt_compressed_packmsb_avx2_intrin` | §1.6 | `0` (`0.00%`) | `827` (`1.43%`) | Bandwidth-bound (`§4`) |
| `svt_unpack_and_2bcompress_avx2` | §1.6 | `0` (`0.00%`) | `404` (`0.70%`) | Open; untested alone |
| `svt_enc_msb_un_pack2d_avx2_intrin` | §1.6 | `0` (`0.00%`) | `296` (`0.51%`) | Open; untested alone |
| `svt_ext_sad_calculation_8x8_16x16_avx2_intrin` | §1.1 *(rem.)* | `101` (`0.22%`) | `94` (`0.16%`) | Only compute AVX2 fn in 8b Top 120 |
| `dav1d_inv_txfm_add_body_avx2` | §1.3 *(rem.)* | `100` (`0.22%`) | `48` (`0.08%`) | Outlined + unrolled (`h_v3.1`) |

---

## 4. Consolidated Tried & Reverted / Rejected Experiments

| Area / Target | Experiment | Measured Result | Why Reverted |
| :--- | :--- | :--- | :--- |
| Compiler flags (`CMakeLists.txt`) | Drop `-mno-avx` (`-march=native` full AVX/AVX-512/FMA on `CODEC`) | `T1a` vs `h_v2.27` (12W): `10.6900 → 10.8350s` (`101.36%`, `1.34% slower`); 15W check: `10.0050 → 10.1300s` | Gain came from `SP=OFF`, not dropping `-mno-avx` |
| PGO training (`pgohelper.cmake`) | Train `h_v3.0` shared dist with all 4 hybrid flags | 10b user `63.05 → 63.02s` (`99.94%`); 8b user `50.50 → 50.41s` (`99.82%`) | Invalidated: `CMAKE_SKIP_RPATH=ON` silently skipped shared PGO (`0` `.gcda`); fixed in `h_v3.2` with `SKIP_INSTALL_RPATH=ON` + `10b P5 CRF 32/34/36` |
| Transforms (`TX_16X16` IDCT) | Fused 32-bit AVX-512 `TX_16X16` `DCT_DCT` IDCT | `SIGPROF`: `~710 → 875` (`~123%`) | Slower than dav1d 16-bit `eob`-pruned AVX2 |
| Transforms (`16x16_N4_sub_dct`) | `vpdpwssd` VNNI rewrite | `1,941 B / 0 spills → 2,058 B / 13 spills` | `rnd` register pressure; ~200 samples are cold loads |
| Transforms (`TX_16X32` IDCT) | 16-bit `eob`-pruned `TX_16X32` `DCT_DCT` VNNI | `TX_16X32` itself only `10` samples (`0.017%`) | Hot PCs were shared NASM subroutines |
| Transforms (`32x32_dct`, `h_v2.35`) | Stage-1 fusion in `svt_lbd_fwd_txfm2d_32x32_dct_avx512` | `3,360 B → 4,400 B`, `stack_refs 176 → 218`, share `1.04% → 1.07%` | Larger code & spill pressure |
| RDOQ (`full_loop.c`) | 4-wide unrolled `bc0_16` backward zero-skip | `SIGPROF`: `1,124 → 1,301` (`115.7%`) | Frequent non-zeros in EOB scan |
| Quantize (`av1_quantize_avx512.c`) | Branchless `quantize_b_16_epi32` | `SIGPROF`: `583 → 850` (8b), `504 → 749` (10b) | Most `log_scale > 0` tail chunks at CRF 34 are zero |
| Convolve (`convolve_avx512.h`) | Direct `vpbroadcastw` filter setup + `variance_window` 1-uop unpack+add | Total `59,686 → 59,970` | Flat overall |
| Inter MC (`jnt_convolve_2d`, `h_v2.51`) | `noinline` split (`ver_{6,8}tap_vnni`, `jnt_convolve_2d_vnni_large`) | Frame `55,432 B → 2,760 B`, `SIGPROF` `846` vs `846` | Flat (upper `20 KB` untouched for `w <= 32`; helper call overhead) |
| ME (`sad_loop_16xh_sea`) | `sea_lb16_zmm` | `SIGPROF`: `671 → 709` (`105.7%`) | Slower |
| ME (`ext_all_sad_pre`) | Shared loads + 4 accumulators | `668 → 630` `SIGPROF`, **but** 15W bench `10.0050 → 10.1150s` | Regressed wall/user CPU at 15W |
| ME (`sad_loop_kernel_16_2sum`) | Inline-asm `+x` accumulator | `0.85% → 0.86%` | Flat |
| TPL (`compute_stats_win5_avx512`) | Step-1 reduction | `SIGPROF`: `446 → 452` (`101.3%`) | Slower |
| CDEF (`cdef_block_avx512.c`) | Stride specialization | Flat | No measurable gain |
| 10b Pack/Unpack | `svt_enc_msb_pack2d_avx2_intrin_al` 32-px loop, tight `packed_buf` stride, OBMC stack shrink, `pack_unpack_avx512.c` (`h_v2.37`) | `1,109 → 1,168`; combined `2,681 → 2,768`; `h_v2.37` 15W wall `11.4550 → 10.6900s` (`93.32%`), user `72.32 → 66.69s` (`92.22%` vs `h_v2.36` `92.33%` / `92.12%`) | Memory-bandwidth bound (`pack2d` fell back on `w=48/16`) |
| Mode Decision (`h_v3.2` trial) | `md_stage_0` `prefetcht2` on next candidate | `0x203d91` became `#1` hot PC (`25` 8b / `22` 10b) | Array already L1/L2 hot |
| CDEF / RDOQ / MD / MVP (`h_v2.53` screen) | Trials on `cdef_filter_block_8xn_16`, `eob_loop_2d`, `md_stage_0`, `setup_ref_mv_list`, `md_encode_block` | `cdef` `1.65% → 1.62%` (`1,355` insns, `51` red-zone refs); `eob` `1.87% → 1.84%`; `md_stage_0` `1.50% → 1.50%`; `setup_ref_mv_list` `1.65% → 1.68%`; `md_encode_block` `1.62% → 1.67%` | Flat / noise or regressed |
| Mode Decision (`h_v3.2` trial) | `scale_th_q_round` + `__uint128_t` in `post_mds0/1/2` + `bwidth*bheight` mul/shift | 15W interleaved vs `h_v3.1`: 8b user `49.50 → 49.62s` (`100.25%`), wall `7.6500 → 7.9600s` (`104.05%`); 10b user `62.37 → 62.48s` (`100.18%`), wall `9.8700 → 9.8400s` (`99.70%`) | `div`s hidden by OoO; extra layout/branching offset micro-gain |
