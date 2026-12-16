# Tools

Helper scripts for building, running, and packaging FlowScale-macOS.

## `build_app.sh`

Builds the release binary and packages a standalone `FlowScale.app` bundle in
`dist/` (including `models/neural_hlsl_weights.bin` in `Contents/Resources/models/`).

```bash
chmod +x tools/build_app.sh
./tools/build_app.sh
open dist/FlowScale.app
```

## Common commands

```bash
cargo test                 # unit + GPU Metal tests
cargo check                # fast compile check
cargo run --release        # run with the Control Panel (press F6 to capture)
```
