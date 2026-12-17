# FlowScale Reference Neural (Windows C++ / Direct3D 11)

This document summarizes the `reference_neural` directory structure as a reference implementation guide for the FlowScale Rust + Metal macOS port team. The upstream project is written in C++ with Direct3D 11 (Windows), while the local Rust/Metal clone targets Apple Silicon.

## Quick Start

### Build (standard, no neural)
```powershell
cd reference_neural
cmake --preset windows-release
cmake --build --preset windows-release
```
Output: `build\Release\FlowScale.exe` with shaders copied next to it.

### Build with neural engine (ONNX Runtime)
```powershell
powershell -ExecutionPolicy Bypass -File scripts\fetch-onnxruntime.ps1
cmake -B build-neural -G "Visual Studio 17 2022" -A x64 `
    -DCMAKE_TOOLCHAIN_FILE="$env:VCPKG_ROOT\scripts\buildsystems\vcpkg.cmake" `
    -DFLOWSCALE_WITH_NEURAL=ON `
    -DONNXRUNTIME_ROOT_DIR="$PWD\_deps\onnxruntime-win-x64-1.30.1"
cmake --build build-neural --config Release
```

### Run
```powershell
.\build\Release\FlowScale.exe java
```

## Project Layout

### Main Source Directories
| Directory | Purpose | Key Files |
|-----------|---------|-----------|
| `src/app/` | Application entry point and main window | `App.cpp`, `MainWindow.cpp`, `main.cpp`, `FlowScale.rc` |
| `src/capture/` | DDA/WGC capture implementations | `ICapture.h`, `DDACapture.cpp`, `WGCCapture.cpp` |
| `src/core/` | Core utilities (Engine, Settings, Stats, Pacer) | `Engine.cpp`, `Settings.cpp`, `Stats.cpp`, `PacerMath.h` |
| `src/framegen/` | Frame generation shaders and logic | `FrameGen.cpp`, `flow_coarse.hlsl`, `flow_refine.hlsl`, `warp_blend.hlsl` |
| `src/gfx/` | Graphics pipeline (Device, Presenter, Hud) | `Device.cpp`, `Presenter.cpp`, `Hud.cpp` |
| `src/neural/` | Neural network engine with models | `NeuralEngine.cpp`, `RifeQuality.cpp`, `models/best.pt` |
| `src/scaling/` | Scaling implementation with HLSL shaders | `ScalerChain.cpp`, `lanczos3.hlsl`, `fs1.hlsl` |
| `src/util/` | Common utilities and logging | `Common.h`, `Log.h`, `Timer.h` |

### Documentation
| File | Purpose |
|------|---------|
| `docs/ARCHITECTURE.md` | System architecture and pipeline overview |
| `docs/BUILDING.md` | Build prerequisites and CMake setup |
| `docs/FRAME_DIAGNOSTICS.md` | Frame diagnostics and latency measurement |
| `docs/NEURAL_ENGINE.md` | Neural engine experimental features |
| `docs/ROADMAP.md` | Development roadmap and future features |
| `docs/SHADERS.md` | Frame generation shader passes |

### Model Training
| File | Purpose |
|------|---------|
| `Model_training/README.md` | Neural training guide with PyTorch |
| `Model_training/train_triplets.py` | Training script for triplet-based learning |
| `Model_training/export_hlsl_weights.py` | Export trained models to HLSL weights |
| `Model_training/quantize_and_bench.py` | Quantization and benchmarking |

### Shaders
| Directory | Description |
|-----------|-------------|
| `src/framegen/shaders/` | Core frame generation compute shaders (HLSL) |
| `src/scaling/shaders/` | Output scaling shaders (HLSL) |

### Tests
| File | Purpose |
|------|---------|
| `tests/math_tests.cpp` | Pure-math tests (pacing, flow, samplers) - OS-agnostic |

### Tools & Scripts
| File | Purpose |
|------|---------|
| `scripts/build.ps1` | Packaging script for portable builds |
| `scripts/fetch-onnxruntime.ps1` | Fetch ONNX Runtime with SHA-256 verification |
| `scripts/syntax-check.sh` | Cross-compile syntax check for Windows TUs |

### Build Configuration
| File | Purpose |
|------|---------|
| `CMakeLists.txt` | CMake project definition |
| `CMakePresets.json` | CMake build presets (Windows, Debug/Release) |
| `vcpkg.json` | Vcpkg dependency manifest |

### Other Key Files
| File | Purpose |
|------|---------|
| `CHANGELOG.md` | Release notes and version history |
| `LICENSE` | License text |
| `THIRD_PARTY_NOTICES.md` | Third-party library notices |

## Architecture Overview

FlowScale is a display-side frame-generation pipeline that watches a window and renders processed output into a borderless topmost window.

### Pipeline Stages
1. **Capture** — `src/capture/`: Two interchangeable backends:
   - **WGCCapture** — Windows.Graphics.Capture per-window capture (default)
   - **DDACapture** — DXGI Desktop Duplication for full-monitor targets or pre-19041 systems

2. **Output Fitting** — `src/gfx/Presenter.cpp`: Direct GPU copy or aspect-preserving bilinear sampling

3. **Frame Generation** — `src/framegen/`: Flow-based interpolation (block matching, occlusion-aware warp-blend)
   - Quality presets: Performance / Balanced / Quality (configurable grid, pyramid depth, search radius)

4. **Neural Experiments** — `src/neural/`: Optional ONNX Runtime wrapper (not called by default)
   - PyTorch training scripts in `Model_training/` and `src/neural/training/`

5. **Presentation** — Borderless SDR flip-model presenter, max frame latency 1, waitable pacing

### Threading Model
- **UI thread**: Win32 window, hotkeys, profiles
- **Capture callback**: Latest frame reference + timestamp
- **Present thread**: D3D11 immediate context, swapchain, compute passes

### Latency Budget
```
game renders → compositor → capture arrives ≤ 1 tick later → present scan
```
The HUD reports measured time between newest captured-frame timestamp and present submission.

## Quality Presets

| Preset | Grid (src px) | Pyramid | Search radius | Sub-pixel |
|--------|---------------|---------|---------------|-----------|
| Performance | 16 | 1/4 | 6 | no |
| Balanced | 16 | 1/4 + 1/2 | 8 / 3 | yes |
| Quality | 16 | 1/4 + 1/2 | 10 / 4 | yes |

## Development Workflow

### Cross-Compile Syntax Check
```bash
bash scripts/syntax-check.sh            # all Windows TUs
bash scripts/syntax-check.sh --neural   # + neural TU with real ONNX Runtime headers
```

### Pure-Math Tests (any OS)
```bash
cmake -B build-tests -DFLOWSCALE_BUILD_TESTS=ON && \
cmake --build build-tests && \
ctest --test-dir build-tests
```

### Packaging
```powershell
powershell -File scripts\build.ps1          # dist\FlowScale-portable.zip
powershell -File scripts\build.ps1 -Neural  # dist\FlowScale-portable-neural.zip
```

## Key Design Decisions

1. **Zero-Copy GPU Path**: Capture and processing stay on GPU; frames never round-trip through system memory.

2. **Borderless Flip-Model**: Presenter uses a borderless `WS_POPUP` window covering the target monitor.

3. **LS-Style UI**: Profile-based settings, per-exe configuration, global hotkeys.

4. **Modular Shaders**: HLSL compute shaders compiled at runtime (or from cached `.fscso` files).

5. **Pure-Math Tests**: OS-agnostic tests for pacing, flow reference math, and sampler math.

## Roadmap Highlights

### v0.1 (current) — Flow Core
- [x] WGC per-window capture + DDA monitor fallback
- [x] Minimal output fit (direct copy or bilinear sampling)
- [x] Flow-based frame generation x2/x3/x4
- [x] Borderless SDR flip-model presenter
- [x] LS-style UI, per-exe profiles, global hotkeys

### v0.2 (in progress) — Neural Research
- [ ] Neural engine default-on once reference models are trained
- [ ] Temporal (multi-frame) neural upscaler experiment
- [ ] Per-title neural model selection

### v1.0 (future) — Distribution
- [ ] Code-signing, installer, crash reporter
- [ ] Localization (EN first)
- [ ] CI: build + math tests on GitHub Actions

## Reference Links

- **Main README**: [`README.md`](README.md)
- **Architecture**: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- **Building**: [`docs/BUILDING.md`](docs/BUILDING.md)
- **Roadmap**: [`docs/ROADMAP.md`](docs/ROADMAP.md)
- **Shaders**: [`docs/SHADERS.md`](docs/SHADERS.md)
- **Neural Engine**: [`docs/NEURAL_ENGINE.md`](docs/NEURAL_ENGINE.md)
- **Model Training**: [`Model_training/README.md`](Model_training/README.md)

---

*This README summarizes the `reference_neural` directory (C++ / Direct3D 11 Windows) as the upstream reference for the FlowScale Rust + Metal macOS port.*
