# SVT-AV1_hybrid

Bit-exact **Vulkan Compute** + **AVX-512 / VNNI** hybrid fork of **SVT-AV1** (`v4.3.1`, upstream base commit `997cac9`), tuned primarily for **Preset 5 @ 1080p** on Intel Tiger Lake-LP (**Core i7-1185G7**, 4C/8T, AVX-512F/BW/VL/VNNI/VBMI + **Iris Xe** GT2 96 EUs, Vulkan 1.4 / Mesa ANV).

> For general SVT-AV1 documentation, encoder presets, architecture, and upstream usage, see the official [SVT-AV1 README](https://github.com/AOMediaCodec/SVT-AV1/blob/main/README.md) and the upstream [`Docs/`](Docs/) directory.

## Key Design Goals

- **100% bit-exact output:** Every active optimization (CPU SIMD, RDOQ, CfL, intra, and Vulkan compute offloads) is verified via SHA-256 against the unmodified upstream baseline (`OriginalBin/ffmpeg_builds/`, built from `997cac9` with exact `FFmpeg-Builds` `linux64` flags: `SVT_AV1_LTO=OFF, PGO=OFF, NATIVE=OFF, ENABLE_STACK_PROTECTOR=ON`).
- **Dual-path runtime toggles:** All Vulkan offloads and CPU/SIMD optimizations are gated behind explicit CLI flags (default `0`), keeping upstream behavior intact when disabled.
- **Repeatable 15W testing:** Build, profiling, and interleaved benchmark scripts lock power/fan limits on the target laptop (with automatic `EXIT` restore) so numbers stay comparable across versions.
- **FFmpeg-ready packaging:** `--dist` builds LTO+PGO static and shared tarballs with `lib/` layout, `-lvulkan` in `SvtAv1Enc.pc` `Libs.private`, and no baked `RPATH`/`RUNPATH`, guarded by automated pre/post verification.

---

## Performance Snapshot

Measured on `H_10s.y4m` (1080p), **Preset 5**, **CRF 34**, **15W TDP lock** (fan 3), `WARMUP=1, RUNS=8`, all 4 recommended CPU flags ON, vs **`OriginalBin/ffmpeg_builds`** (`997cac9`, exact `FFmpeg-Builds` `linux64` flags: `SVT_AV1_LTO=OFF, PGO=OFF, NATIVE=OFF, SP=ON`):

### Current `HEAD` / `HybridBin` (`h_v3.3`, `LTO=ON, PGO=OFF, SP=OFF, NATIVE=OFF`, `WARMUP=1, RUNS=6`)

| Bit Depth | Wall Time (s) | Enc FPS | User CPU (s) | SHA-256 Bit-Exact |
| :--- | :--- | :--- | :--- | :--- |
| **8-bit** | `9.3050 → 7.7100` (**82.86%**, **20.69% faster**) | `27.237 → 32.927` (**120.89%**, **20.89% faster**) | `60.90 → 49.40` (**81.12%**, **18.88% less** CPU / **23.28% faster**, `11.50s` saved) | PASS (`be178d39...`) |
| **10-bit** | `11.9600 → 9.6850` (**80.98%**, **23.49% faster**) | `21.177 → 26.234` (**123.88%**, **23.88% faster**) | `77.07 → 61.21` (**79.42%**, **20.58% less** CPU / **25.91% faster**, `15.86s` saved) | PASS (`fd47462b...`) |

### Packaged `dist/` (`h_v3.2`, `LTO=ON, PGO=ON, SP=OFF, NATIVE=OFF`, `10b P5 CRF 32/34/36` training, `WARMUP=1, RUNS=8`)

| Package / Bit Depth | Wall Time (s) | Enc FPS | User CPU (s) | SHA-256 Bit-Exact |
| :--- | :--- | :--- | :--- | :--- |
| **`static` 8-bit** (`287` `.gcda`) | `9.3650 → 7.5150` (**80.25%**, **24.62% faster**) | `27.064 → 33.807` (**124.92%**, **24.92% faster**) | `61.3550 → 48.3100` (**78.74%**, **21.26% less** CPU / **27.00% faster**, `13.05s` saved) | PASS (`be178d39...`) |
| **`static` 10-bit** (`287` `.gcda`) | `12.0750 → 9.6650` (**80.04%**, **24.94% faster**) | `20.988 → 26.267` (**125.15%**, **25.15% faster**) | `78.0450 → 61.0450` (**78.22%**, **21.78% less** CPU / **27.85% faster**, `17.00s` saved) | PASS (`fd47462b...`) |
| **`shared` 8-bit** (`288` `.gcda`) | `9.3600 → 7.5650` (**80.82%**, **23.73% faster**) | `27.099 → 33.541` (**123.78%**, **23.78% faster**) | `61.6350 → 48.7050` (**79.02%**, **20.98% less** CPU / **26.55% faster**, `12.93s` saved) | PASS (`be178d39...`) |
| **`shared` 10-bit** (`288` `.gcda`) | `12.1300 → 9.7250` (**80.17%**, **24.73% faster**) | `20.881 → 26.117` (**125.07%**, **25.07% faster**) | `78.0650 → 61.4100` (**78.67%**, **21.33% less** CPU / **27.12% faster**, `16.66s` saved) | PASS (`fd47462b...`) |

For the full 100% pipeline CPU breakdown (`SIGPROF`), per-symbol status, remaining AVX2 targets, and reverted experiments, see [OPTIMIZATION_STATUS.md](OPTIMIZATION_STATUS.md).

---

## Development & Release Flow

```mermaid
flowchart LR
    A["Edit Source (SIMD / Codec / Vulkan)"] --> B["build_hybrid.sh --inc --disable-pgo"]
    B --> C["prof/profile_p5_1080p.sh (15W SIGPROF)"]
    C --> D["verify_bitexact.sh (SHA-256)"]
    D --> E["bench_p5_1080p.sh (15W Interleaved)"]
    E --> F{"Release milestone?"}
    F -- "No" --> A
    F -- "Yes" --> G["build_hybrid.sh --dist (verify_dist --pre / --post)"]
    G --> H["Commit dist/*.tar.gz + git tag h_vX.Y + push"]
    H --> I["release.yml publishes GitHub Release"]
    I --> J["FFmpeg-Builds fetches latest tarball"]
```

---

## Project Layout

| Path | Purpose |
| :--- | :--- |
| `Source/Lib/VulkanHybrid/` | Zero-copy Vulkan compute runtime (`vk_hybrid_*.c/.h`) and GLSL shaders (`shaders/*.comp`: CDEF, MCTF, TPL, PA, HME) |
| `Source/Lib/ASM_AVX512/`, `Source/Lib/ASM_AVX2/` | Native AVX-512/VNNI kernels and dispatch cleanups (quantize, transforms, intra, convolve, variance, CDEF, DLF, loop restoration, temporal filter, downsample) |
| `Source/API/EbSvtAv1Enc.h` | Defines `SVT_AV1_HYBRID_VERSION` (printed by `--version` and runtime banner) |
| `tools/hybrid_bench/` | Build, verification, power-lock, clip config, and interleaved benchmark scripts + `results.tsv` |
| `tools/hybrid_bench/prof/` | `LD_PRELOAD` `SIGPROF` profiler (`prof_sigprof.c`, `profile_p5_1080p.sh`) and Python analysis scripts (`symbolize.py`, `prof_diff.py`, `prof_disasm.py`) |
| `dist/` | Packaged FFmpeg-compatible `svt-av1-hybrid-static.tar.gz` and `svt-av1-hybrid-shared.tar.gz` |
| `.github/workflows/` | `release.yml` (publishes `dist/*.tar.gz` on `h_v*` tag push); `basic.yml` and `extended.yml` (manual `workflow_dispatch` only) |

---

## CLI Reference

Current `HybridBin/SvtAv1EncApp --version`:

```text
SVT-AV1 v4.3.1-gc11ea0d (release, hybrid h_v3.3)
```

### Recommended Performance Flags

Printed in `--help` and in the runtime `Svt[info]` banner right after `[asm level selected ...]`:

```text
--enable-avx512-tx-opt 1 --enable-cfl-opt 1 --enable-optb-opt 1 --enable-intra-opt 1
```

### CPU & SIMD Optimization Options

| Flag | Default | Description |
| :--- | :---: | :--- |
| `--enable-avx512-tx-opt [0-1]` | `0` | Native AVX-512BW/VL quantize, lowbd int16 txfms, `nz_ctx`, `err`, `satd`, `sad16/32`, and `var32x8/64x16` (bit-exact 8-bit) |
| `--enable-cfl-opt [0-1]` | `0` | CfL redundancy elimination (DC/winner `UV_LOOP` reuse) + fused AVX-512 CfL residual (bit-exact 8-bit) |
| `--enable-optb-opt [0-1]` | `0` | Bit-exact RDOQ `optimize_b` fast paths (inline `get_eob_cost`, `eob==1` DC fast path, `rdmult` div removal, streamlined `eob_loop`) |
| `--enable-intra-opt [0-1]` | `0` | Bit-exact AVX-512VL-VNNI `filter_intra` (no stack buffer/`memcpy`) + AVX-512BW/VL `smooth`/`smooth_v`/`smooth_h` (`w=16/32/64`) |

> Note: Unflagged SIMD/codec improvements (10-bit AVX-512 kernels, `svt_av1_mv_bit_cost` inlining, packed `log_scale > 0` quantize, `downsample_2d` AVX-512, etc.) are always active when built on AVX-512 hardware.

### Vulkan Hybrid Options

| Flag | Default | Status | Description |
| :--- | :---: | :---: | :--- |
| `--enable-vk-hybrid [0-1]` | `0` | Active | Master Vulkan compute hybrid offload switch |
| `--enable-cdef-hybrid [0-1]` | `0` | Active | Offload CDEF strength search to Vulkan iGPU (bit-exact 8-bit 4:2:0 SB64) |
| `--enable-mctf-hybrid [0-1]` | `0` | Active | Offload MCTF / temporal filtering to Vulkan iGPU (bit-exact 8-bit 4:2:0) |
| `--enable-tpl-hybrid [0-1]` | `0` | Active | Offload TPL source search (`SAD`/`N4-DCT`/`quant`) to Vulkan iGPU (bit-exact 8-bit) |
| `--vk-hybrid-stats [0-1]` | `0` | Active | Print per-stage Vulkan GPU timings and dispatch stats |
| `--enable-pa-hybrid [0-1]` | `0` | `[stub]` | Offload picture analysis downsample/SEA/var to Vulkan iGPU |
| `--enable-me-hybrid [0-1]` | `0` | `[stub]` | Offload open-loop HME + full-pel integer ME to Vulkan iGPU |
| `--enable-wiener-hybrid [0-1]` | `0` | `[stub]` | Offload Wiener stats/refinement to Vulkan iGPU |
| `--enable-dlf-hybrid [0-1]` | `0` | `[stub]` | Offload DLF search & filtering to Vulkan iGPU |
| `--enable-sgr-hybrid [0-1]` | `0` | `[stub]` | Offload SGR restoration search (M0–M3) to Vulkan iGPU |
| `--enable-gm-hybrid [0-1]` | `0` | `[stub]` | Offload global motion detection to Vulkan iGPU |
| `--enable-warp-hybrid [0-1]` | `0` | `[stub]` | Offload warped motion affine batch eval to Vulkan iGPU |
| `--enable-post-hybrid [0-1]` | `0` | `[stub]` | Offload format convert/super-res/metrics to Vulkan iGPU |

### Encoding Examples

**`SvtAv1EncApp` (8-bit, from `HybridBin/` — `$ORIGIN` RPATH is embedded, no `LD_LIBRARY_PATH` required):**

```bash
./HybridBin/SvtAv1EncApp \
  --preset 5 --crf 34 \
  --enable-avx512-tx-opt 1 --enable-cfl-opt 1 --enable-optb-opt 1 --enable-intra-opt 1 \
  -i input.y4m -b output_8b.ivf
```

**`SvtAv1EncApp` (10-bit):**

```bash
./HybridBin/SvtAv1EncApp \
  --preset 5 --crf 34 --input-depth 10 --output-depth 10 \
  --enable-avx512-tx-opt 1 --enable-cfl-opt 1 --enable-optb-opt 1 --enable-intra-opt 1 \
  -i input_10b.y4m -b output_10b.ivf
```

**`SvtAv1EncApp` with active Vulkan compute stages + stats:**

```bash
./HybridBin/SvtAv1EncApp \
  --preset 5 --crf 34 \
  --enable-vk-hybrid 1 --enable-mctf-hybrid 1 --enable-tpl-hybrid 1 --enable-cdef-hybrid 1 \
  --vk-hybrid-stats 1 \
  -i input.y4m -b output_vk.ivf
```

**FFmpeg (`libsvtav1` built against `SVT-AV1_hybrid`):**

```bash
# 8-bit
ffmpeg -y -i input.mp4 \
  -c:v libsvtav1 -preset 5 -crf 34 -c:a copy \
  -svtav1-params "enable-avx512-tx-opt=1:enable-cfl-opt=1:enable-optb-opt=1:enable-intra-opt=1" \
  output_8b.mp4

# 10-bit
ffmpeg -y -i input.mp4 \
  -c:v libsvtav1 -preset 5 -crf 34 -pix_fmt yuv420p10le -c:a copy \
  -svtav1-params "enable-avx512-tx-opt=1:enable-cfl-opt=1:enable-optb-opt=1:enable-intra-opt=1" \
  output_10b.mp4
```

---

## Building & Packaging

All builds go through [`tools/hybrid_bench/build_hybrid.sh`](tools/hybrid_bench/build_hybrid.sh). During builds it temporarily sets `fan_yoga_gen6 level 7` and clears `cpuguard` overrides, then restores the previous state (with a 5s cooldown) on exit.

### Build Target Flag Matrix

| Flag / Setting | `OriginalBin/ffmpeg_builds` *(baseline)* | `HybridBin/` *(dev)* | `--dist` (`dist/*.tar.gz`) |
| :--- | :---: | :---: | :---: |
| **Source** | Clean `997cac9` | `HEAD` (`h_v3.2`) | `HEAD` (`h_vX.Y`) |
| **`CMAKE_BUILD_TYPE`** | `Release` (`-O3 -DNDEBUG`) | `Release` (`-O3 -DNDEBUG`) | `Release` (`-O3 -DNDEBUG`) |
| **`SVT_AV1_LTO`** | `OFF` | `ON` | `ON` |
| **`SVT_AV1_PGO`** | `OFF` | `OFF` *(via `--disable-pgo`)* | `ON` (`objective-1-fast`, `10b P5 CRF 32/34/36`) |
| **`NATIVE` (`-march=native`)** | `OFF` | `OFF` | `OFF` |
| **`ENABLE_STACK_PROTECTOR`** | `ON` (`-fstack-protector-strong`) | `OFF` | `OFF` |
| **`ENABLE_AVX512`** | `ON` | `ON` | `ON` |
| **`SVT_AV1_VULKAN`** | *(not in upstream)* | `ON` | `ON` |
| **`BUILD_SHARED_LIBS`** | `ON` *(for tooling)* | `ON` | `OFF` (`static`) + `ON` (`shared`) |
| **`BUILD_APPS` / `BUILD_TESTING`** | `ON` / `OFF` | `ON` / `OFF` | `ON` / `OFF` |
| **RPATH / `LIBDIR`** | `$ORIGIN` / `lib` | `$ORIGIN` / default | `CMAKE_SKIP_INSTALL_RPATH=ON` / `lib` |
| **Extra env flags** | `FFmpeg-Builds` `linux64` flags (`-static-libgcc -static-libstdc++ -pipe -fPIC -DPIC -D_FORTIFY_SOURCE=2 -fstack-protector-strong -fstack-clash-protection -pthread -fvisibility=hidden -fno-semantic-interposition`, `-Wl,-z,relro,-z,now -lm`) | CMake defaults (`-mno-avx`, `-fno-stack-clash-protection`) | CMake defaults (`-mno-avx`, `-fno-stack-clash-protection`) |

*(Legacy baselines kept under `OriginalBin/` for reference only: `lto_on_pgo_off`, `lto_off_pgo_off`, `lto_on_pgo_on` — built earlier with `NATIVE=ON, SP=ON`. For runtime encoder flags, see [CLI Reference](#cli-reference) above.)*

### Common Build Commands

```bash
# Fast incremental dev rebuild (LTO=ON, PGO=OFF must already be configured once)
./tools/hybrid_bench/build_hybrid.sh --inc --disable-pgo

# Clean Release configure + build into HybridBin/ (LTO=ON, PGO=OFF, SP=OFF, NATIVE=OFF, RPATH=$ORIGIN)
./tools/hybrid_bench/build_hybrid.sh --disable-pgo

# Release build with PGO (auto-fetches/caches objective-1-fast in tools/hybrid_bench/.pgo_cache/)
./tools/hybrid_bench/build_hybrid.sh --enable-pgo

# FFmpeg-compatible static + shared distribution tarballs into dist/
./tools/hybrid_bench/build_hybrid.sh --dist
```

### `build_hybrid.sh` Options

| Option | Description |
| :--- | :--- |
| `--release` / `--debug` | Build type (`Release` default; outputs to `HybridBin/` or `HybridBin_Debug/`) |
| `--inc` | Incremental rebuild in an existing configured build tree |
| `--dist` | Build `svt-av1-hybrid-static.tar.gz` and `svt-av1-hybrid-shared.tar.gz` (`LTO=ON, PGO=ON, ENABLE_STACK_PROTECTOR=OFF, NATIVE=OFF, CMAKE_SKIP_INSTALL_RPATH=ON, CMAKE_INSTALL_LIBDIR=lib`) and run `verify_dist.sh --pre` / `--post` |
| `--enable-lto` / `--disable-lto` | Toggle LTO (`ON` by default) |
| `--enable-pgo` / `--disable-pgo` | Toggle PGO (`ON` by default; caches `objective-1-fast`) |
| `--pgo-videos-dir <dir>` | Custom directory of `.y4m` clips for PGO training |
| `--out-dir <dir>` | Override output directory |

### CMake Flag

Vulkan support is controlled by `-DSVT_AV1_VULKAN=ON` (default `ON` in `Source/Lib/CMakeLists.txt`). When detected, `SVT_AV1_HAVE_VULKAN=1` is defined, `VULKAN_HYBRID` object files are linked into `SvtAv1Enc`, and `-lvulkan` is appended to `Libs.private` in `SvtAv1Enc.pc`.

> **Environment Note:** `power_env.sh` calls `fan_yoga_gen6` and `cpuguard` (Lenovo Yoga Gen 6 helpers on the development laptop). On other machines, either build with upstream `Build/linux/build.sh` directly or adapt `tools/hybrid_bench/power_env.sh`.

### Distribution Verification (`verify_dist.sh`)

`build_hybrid.sh --dist` automatically invokes [`tools/hybrid_bench/verify_dist.sh`](tools/hybrid_bench/verify_dist.sh), which can also be run standalone:

```bash
./tools/hybrid_bench/verify_dist.sh          # run both --pre and --post
./tools/hybrid_bench/verify_dist.sh --pre    # source/config checks before --dist
./tools/hybrid_bench/verify_dist.sh --post   # tarball/link/RPATH checks after --dist
```

- **`--pre` checks:** `SVT_AV1_HYBRID_VERSION` macro present; zero `@PLT` references in `Source/**/*.{c,h}` (unsafe for static LTO); inline `__asm__` named `call`/`jmp` audit; `-DCMAKE_INSTALL_LIBDIR=lib` in `build_hybrid.sh`; `-lvulkan` in `PC_LIBS_PRIVATE` (`Source/Lib/CMakeLists.txt`).
- **`--post` checks:** `lib/` layout only (no `lib64/`); `-lvulkan` in `SvtAv1Enc.pc` `Libs.private`; `--version` smoke run for both tarballs; real static link smoke test via `pkg-config --static --cflags --libs SvtAv1Enc`; `readelf -d` check verifying zero `RPATH`/`RUNPATH` in shared `libSvtAv1Enc.so.*.*.*` and `bin/SvtAv1EncApp`.

---

## Profiling, Verification & Benchmarking

Recommended iteration order after every code change: build → `SIGPROF` profile (check hotspot delta) → SHA-256 bit-exact check → 15W interleaved benchmark.

### 1. Hotspot Profiling (`SIGPROF`, 15W-locked)

[`tools/hybrid_bench/prof/profile_p5_1080p.sh`](tools/hybrid_bench/prof/profile_p5_1080p.sh) compiles `prof_sigprof.so` automatically, locks **fan level 3** and **15W TDP** (`LOCK_POWER=1`), runs **`WARMUP=1`** before sampling so sample counts stay repeatable across runs, and symbolizes results into `sym_<LABEL>.txt`.

```bash
# Profile HybridBin (8-bit) with recommended flags
LABEL=v31_15w_8b ./tools/hybrid_bench/prof/profile_p5_1080p.sh CLIP_H10S \
  --enable-avx512-tx-opt 1 --enable-cfl-opt 1 --enable-optb-opt 1 --enable-intra-opt 1

# Profile HybridBin (10-bit)
LABEL=v31_15w_10b ./tools/hybrid_bench/prof/profile_p5_1080p.sh CLIP_H10S \
  --input-depth 10 --output-depth 10 \
  --enable-avx512-tx-opt 1 --enable-cfl-opt 1 --enable-optb-opt 1 --enable-intra-opt 1

# Compare two symbolized profiles (no +/- signs; reports % of baseline)
python3 tools/hybrid_bench/prof/prof_diff.py \
  tools/hybrid_bench/prof/sym_base_15w_8b.txt \
  tools/hybrid_bench/prof/sym_v31_15w_8b.txt 40

# Inspect hot instruction PCs inside a specific symbol
python3 tools/hybrid_bench/prof/prof_disasm.py \
  tools/hybrid_bench/prof/prof_v31_15w_8b.txt svt_aom_quantize_b_avx512
```

### 2. Bit-Exact SHA-256 Verification

[`tools/hybrid_bench/verify_bitexact.sh`](tools/hybrid_bench/verify_bitexact.sh) compares `.ivf` SHA-256 hashes of `HybridBin/` against `OriginalBin/ffmpeg_builds/` across CRFs (default `CLIP_H10S`, `CRFS="24 32 36"`). Both sides accept directory, binary file, or tarball overrides (`BASE_DIR`/`BASE_BIN`/`BASE_TAR` and `HYB_DIR`/`HYB_BIN`/`HYB_TAR`).

```bash
CRFS="10 24 32 34 36" ./tools/hybrid_bench/verify_bitexact.sh CLIP_H10S \
  --enable-avx512-tx-opt 1 --enable-cfl-opt 1 --enable-optb-opt 1 --enable-intra-opt 1
```

### 3. Interleaved 15W Benchmarks

[`tools/hybrid_bench/bench_p5_1080p.sh`](tools/hybrid_bench/bench_p5_1080p.sh) defaults to **10-bit** (`OUTPUT_DEPTH=10`, forwarding `--output-depth 10` to both sides; pass `OUTPUT_DEPTH=8` for 8-bit) and `WARMUP=1, RUNS=4`, alternates `base/hyb` and `hyb/base` each round under fan 3 + 15W TDP lock, applies outlier rerun/drop checks, verifies SHA-256 match, captures avg CPU MHz and max temperature, and appends rows to [`tools/hybrid_bench/results.tsv`](tools/hybrid_bench/results.tsv).

Both baseline and hybrid sides can be overridden with a directory, executable file, or `.tar.gz` tarball: `BASE_DIR` / `BASE_BIN` / `BASE_TAR` and `HYB_DIR` / `HYB_BIN` / `HYB_TAR` (`BASE_DIR`/`HYB_DIR` also accept a direct executable path).

| Comparison (`H_10s.y4m`, P5, CRF 34, 15W, 4 hybrid flags ON) | Warmup / Runs | Bit Depths |
| :--- | :---: | :--- |
| **`HybridBin` vs `OriginalBin/ffmpeg_builds`** | `1w 6r` | **10-bit** default *(8-bit only for 8-bit changes, regression check, `--dist`, or when requested)* |
| **`dist/static` vs `OriginalBin/ffmpeg_builds`** | `1w 8r` | **10-bit and 8-bit** |
| **`dist/shared` vs `OriginalBin/ffmpeg_builds`** | `1w 4r` | **10-bit only** |

```bash
# Standard HybridBin vs OriginalBin/ffmpeg_builds (defaults to 10-bit, WARMUP=1; add OUTPUT_DEPTH=8 for 8-bit)
RUNS=6 LABEL=h_v3.2_10b ./tools/hybrid_bench/bench_p5_1080p.sh CLIP_H10S \
  --enable-avx512-tx-opt 1 --enable-cfl-opt 1 --enable-optb-opt 1 --enable-intra-opt 1

# Compare against an alternate baseline dir, binary, or tarball (and/or dist hybrid tar)
BASE_DIR=OriginalBin/lto_on_pgo_off HYB_TAR=dist/svt-av1-hybrid-shared.tar.gz \
  RUNS=4 NO_LOG=1 ./tools/hybrid_bench/bench_p5_1080p.sh CLIP_H10S \
  --enable-avx512-tx-opt 1 --enable-cfl-opt 1 --enable-optb-opt 1 --enable-intra-opt 1
```

Default clip paths and parameters (`CLIP_H10S`, `CLIP_TESTSRC2`, `DEFAULT_PRESET=5`, `DEFAULT_CRF=34`, `DEFAULT_KEYINT=""`) live in [`tools/hybrid_bench/clips.conf`](tools/hybrid_bench/clips.conf).

---

## GitHub Releases & FFmpeg Integration

### Release Workflow

- [`.github/workflows/release.yml`](.github/workflows/release.yml) runs on pushes of tags matching **`h_v*`** and publishes `dist/*.tar.gz` via `softprops/action-gh-release@v2`.
- Pushing `main` (or an amended commit on `main`) alone does **not** trigger a release.
- Upstream CI workflows ([`basic.yml`](.github/workflows/basic.yml) and [`extended.yml`](.github/workflows/extended.yml)) are set to **`workflow_dispatch:` only** (manual trigger).

To publish or republish a release after running `./tools/hybrid_bench/build_hybrid.sh --dist` and committing `dist/*.tar.gz`:

```bash
# New release tag (replace h_vX.Y with the current SVT_AV1_HYBRID_VERSION)
git push origin main
git tag h_vX.Y
git push origin h_vX.Y

# Move & republish an existing tag
git tag -f h_vX.Y
git push -f origin h_vX.Y
```

### Prebuilt Release URLs (for `FFmpeg-Builds` or standalone use)

- Static: `https://github.com/gstjee/SVT-AV1_hybrid/releases/latest/download/svt-av1-hybrid-static.tar.gz`
- Shared: `https://github.com/gstjee/SVT-AV1_hybrid/releases/latest/download/svt-av1-hybrid-shared.tar.gz`

Both tarballs extract directly into a prefix containing `bin/`, `include/svt-av1/`, `lib/`, `lib/cmake/SVT-AV1/`, and `lib/pkgconfig/SvtAv1Enc.pc`. `SvtAv1Enc.pc` records the build-time local `prefix=` (standard for CMake relocatable drops) and includes `Libs.private: -lm -lvulkan`; downstream build scripts (such as `FFmpeg-Builds`) rewrite `prefix=` to their target `$FFBUILD_PREFIX` after extraction:

```bash
tar -xzf svt-av1-hybrid-static.tar.gz -C "$PREFIX"
sed -i "s|^prefix=.*|prefix=$PREFIX|" "$PREFIX/lib/pkgconfig/SvtAv1Enc.pc"
```

---

## Documentation Map

- [OPTIMIZATION_STATUS.md](OPTIMIZATION_STATUS.md) — Live 100% full-encode pipeline CPU breakdown (8-bit & 10-bit), symbol-level sub-tables, remaining `AVX2` targets, and consolidated reverted-experiments log.
- [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) — Chronological engineering log for `LTO=ON, 15W` milestones (`h_v2.32`+), hardware capabilities, and tooling reference.
- [docs/HISTORY_12W.md](docs/HISTORY_12W.md) — Archived initial design/roadmap (`§2–§6`) and `h_v0.4`–`h_v2.31` (12W / `LTO=OFF`) sections.

## License

Same terms as upstream SVT-AV1: see [LICENSE.md](LICENSE.md), [LICENSE-BSD2.md](LICENSE-BSD2.md), and [PATENTS.md](PATENTS.md).
