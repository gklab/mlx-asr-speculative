# tinyasr_scout (CPU Draft Worker)

`tinyasr_scout` is a lightweight Rust binary built on top of [dkaraush/tinyasr](https://github.com/dkaraush/tinyasr) (Apache-2.0). It loads the EN/ZH TinyASR packs, Silero VAD, and `tinylid` once into RAM (~34 MB weights), performs a ready handshake on `stdout`, and streams one JSONL draft record per utterance while using 0% Metal GPU.

## Build Instructions

```bash
git clone https://github.com/dkaraush/tinyasr.git
mkdir -p tinyasr/src/bin
cp rust/tinyasr_scout/src/main.rs tinyasr/src/bin/tinyasr_scout.rs
cd tinyasr
cargo build --release --bin tinyasr_scout
```

The compiled binary will be located at `tinyasr/target/release/tinyasr_scout`.

## Expected Models Directory

Place the following TinyASR model files in `--models-dir`:
- `en-es-it-pt.tzf`
- `zh.tzf`
- `silero_vad.onnx`
- `tinylid.bin`
