# Reproducing the experiments

## Verify the archive with no GPU

From the repository root run `python3 verify.py` with Python 3.11 or newer. This requires only the standard library. It checks the data digests, reconstructs the original request schedule, verifies all six CPython answers, checks token counts against restored positions, rebuilds the tables in memory and runs the regression tests.

To regenerate the Markdown reports on disk, run the following commands.

```bash
python3 analysis.py
python3 report.py
python3 diagnostics.py
```

The plots are optional. The archived figures used Matplotlib 3.10.8.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install matplotlib==3.10.8
.venv/bin/python figures.py
```

## Build the checkpoint experiment

The live benchmark uses Linux, a CUDA GPU, CMake, Ninja, Git, a C++ compiler, and a local copy of both GGUF shards. The measured host had a Core Ultra 9 285K, approximately 61 GiB of usable system memory, and a 16 GB RTX 5080. It used GNU 15.2, CUDA 13.2.86, and NVIDIA driver 595.112.07. These measurements include CPU expert offload. The earlier layout experiment used the packaged CUDA 12.8 runtime and a different memory configuration.

The [model manifest](../results/checkpoints/weights.json) gives filenames, byte counts and SHA-256 digests. Set `QWEN_GGUF` to the path to the first shard with the second beside it. The build script downloads a pinned llama.cpp checkout, verifies the revision, applies the local patch, and compiles only the server and its dependencies. Build artifacts stay in `.work/`. The default CUDA architecture targets the test GPU. Use `CUDA_ARCH` to override it for another device and `JOBS` to change build parallelism.

```bash
bash build.sh
python3 checkpoint_bench.py --model "$QWEN_GGUF" --output runs/checkpoints
python3 report.py --input runs/checkpoints
```

The benchmark starts its own server on an ephemeral loopback port. It closes that process after each block and policy. The runner uses a new output directory and keeps logs local. The [saved config](../results/checkpoints/config.json) contains the flags, workload order, patch digest and driver. The server samples are matched by input hash. The report rejects incomplete data and unexpected restores. A double check of the build is to look for `study shared prefix` in the local trace when a follow-up runs.

## Run the exploratory diagnostics

Use the same binary and weights. These probes launch their own server processes, so run them sequentially on an otherwise idle machine.

```bash
python3 format_probe.py --model "$QWEN_GGUF" --output runs/format
python3 session_probe.py --model "$QWEN_GGUF" --output runs/session
mkdir -p runs/diagnostics
cp runs/format/format.jsonl runs/session/sessions.jsonl runs/diagnostics/
python3 diagnostics.py --input runs/diagnostics
```

## Replay the original client experiment

This separate path expects an already running llama.cpp endpoint. The original client used Qwen4-35B-A3B UD-Q4_K_XL, 32,768 context tokens, one slot, flash attention, Q8 key and value caches, 12 generation threads, 16 prompt threads, batch 2048, microbatch 512, reasoning off and automatic fit with a 1,024 MiB target. Device placement may vary with available memory. Use `--base-url` and `--model` if the defaults differ.

```bash
python3 layout_bench.py --replay-archive --dry-run
python3 layout_bench.py --pairs 12
```

Remove `--dry-run` from the first command to send all 2,588 requests in recorded order. Replaying the request schedule does not reproduce desktop load or server restarts. The [legacy archive](../legacy/README.md) contains the original pilots and their limitations.
