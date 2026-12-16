# Reproduce the item_59 investigation

Start with [the protocol](flip-protocol.md). The original prompt asks for `item_59()` in file 27 of the placement sweep. Its return value is `100`. The diagnostics repeat this selected case to probe why the first digit changes. The validation run tests a proposed workaround on separate files.

## Check the archive offline

Run these commands from the repository root with Python 3.11 or newer. They use the standard library and leave the published files intact.

```bash
python3 flip_input_report.py --check
python3 flip_control_report.py --check
python3 flip_layers.py --check
python3 flip_patch_report.py --check
python3 flip_windows_report.py --check
python3 flip_fusion_report.py --check
python3 flip_mmq_report.py --check
python3 flip_bisect_report.py --check
python3 flip_scalar.py --check
python3 flip_edge_report.py --check
python3 flip_router_report.py --check
python3 flip_validation_report.py --check
python3 flip_flag.py --check
python3 flip_generalize_report.py --check
python3 flip_stress_report.py --check
python3 flip_figure.py --check
python3 flip_kv16.py --check
python3 flip_identity.py --check
```

These checks compare reports with the records in [results/flip](../results/flip). They do not run inference or reconstruct the local tensor dumps. The layer check validates the archived summary and compares its endpoints with the controls. The bisection check compares endpoint hashes with the MMQ summary. Independently verifying all replacement hashes and recomputing activation differences requires fresh tensor captures. The flag check prints the setting, plain answer, scored answer and first-digit score gap. The CUDA backend tests below require hardware.

## Prepare a live run

Use Bash on Linux with Git, CMake, Ninja, a C++ compiler, the CUDA toolkit, `nvcc` and `nvidia-smi`. See the [host and build details](reproduce.md#build-the-checkpoint-experiment). The CUDA probes target the tested NVIDIA hardware. Changing GPU architecture can change which kernels run and whether the requested tile configurations are available.

Place both shards from the [weight manifest](../results/checkpoints/weights.json) together. Set `QWEN_GGUF` to the first shard. Keep the same shell for the rest of the guide. The commands below create a private directory under the ignored `runs/` tree. For a new attempt create another directory. The collectors expect fresh destination paths and do not resume partial runs.

```bash
set -eu
export QWEN_GGUF=/path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
mkdir -p runs
run=$(mktemp -d "$PWD/runs/flip.XXXXXXXX")
printf 'Run directory is %s\n' "$run"
```

Each collector verifies the weight hashes, starts its own loopback server, warms it up and uses a single slot. Only the generalization experiment requests cache reuse for selected follow-ups. Run one command at a time. Keep the logs, `config.json` and `rows.jsonl` together. Use `--input` to print a local report and `--output` for fresh extractions. Running a report with no arguments can rewrite its published copy.

### Choose the matching build

Each script checks out llama.cpp b12977 at `1579b02545274244eb159d204218d8dfab37baf0` and applies one patch in a dedicated source tree. Build only the variants needed for your experiment. The defaults are `CUDA_ARCH=120a-real` and `JOBS=6`.

| Build command | Server under the repository root | Used for |
|---|---|---|
| `bash build-placement.sh` | `.work/placement-build/bin/llama-server` | Original inputs and fresh-file validation |
| `bash build-flip.sh` | `.work/flip-build/bin/llama-server` | Controls, capture, swaps and windows |
| `bash build-fusion-probe.sh` | `.work/fusion-build/bin/llama-server` | CUDA fusion dispatch |
| `bash build-mmq-probe.sh` | `.work/mmq-build/bin/llama-server` | Quantized matrix multiplication, bisection, edge captures and router swaps |
| `bash build-scalar-probe.sh` | `.work/scalar-build/bin/llama-server` | Single-coordinate intervention with checkpoint writes |
| `bash build-nosplit.sh` | `.work/nosplit-build/bin/llama-server` | Standalone scheduling flag and generalization |

The diagnostic builds can record or replace internal model values. Keep them on a private, single-user server with trusted local files. Keep each executable beside its own shared libraries. When checking builds compare the library hashes as well as the launcher hash in the run configuration.

## Replay the inputs and controls

Use the placement build for the original prompt and its variants. Each policy gets one plain request plus 24 scored requests. Then use the flip build for the paired controls. Each condition runs plain first, then with scores. The checkpoint, split, cache precision and device controls repeat the same prompt.

```bash
python3 flip_bench.py --model "$QWEN_GGUF" --output "$run/inputs"
python3 flip_input_report.py --input "$run/inputs"
python3 flip_controls.py --model "$QWEN_GGUF" --output "$run/controls"
python3 flip_control_report.py --input "$run/controls"
```

The input report uses API log probabilities. The controls also trace raw first-token logits for `1` and `5`. A positive difference favors `1` over `5`. Neither a score gap nor one emitted digit establishes a correct full answer. If the control runner reports missing traces, check that the diagnostic build and its server library are loaded.

## Capture activations and test replacements

Complete the controls first. Use the same flip build and device configuration for capture and the downstream interventions. The original capture used about 5.7 GiB on disk. Allow additional space for build trees, probe outputs and temporary replacements. Use a Python interpreter compatible with the NumPy version recorded in the archived layer summary for live tensor analysis.

```bash
python3 -m venv "$run/venv"
numpy_version=$(python3 -c 'import json; print(json.load(open("results/flip/layers/summary.json"))["numpy"])')
"$run/venv/bin/python" -m pip install "numpy==$numpy_version"
python3 flip_capture.py --model "$QWEN_GGUF" --output "$run/capture"
"$run/venv/bin/python" flip_layers.py --extract "$run/capture" \
    --controls "$run/controls" --output "$run/layers"
```

The extractor writes `summary.json` and `report.md` under `$run/layers/`. Keep the complete `capture/` directory, including the `stock/` and `extra/` binary files and server logs. The layer summary alone cannot supply replacement values. Check the layer report against the no-write controls before interpreting any intervention.

```bash
python3 flip_patch.py --model "$QWEN_GGUF" --capture "$run/capture" --output "$run/swaps"
python3 flip_patch_report.py --input "$run/swaps"
python3 flip_windows.py --model "$QWEN_GGUF" --capture "$run/capture" --output "$run/windows"
python3 flip_windows_report.py --input "$run/windows"
```

Both runners stop after one token. The swap run replaces residuals or router scores. It writes back the recipient’s captured values outside the selected region. Multi-layer router swaps fix the scores at every listed layer. The window run tests all 32 combinations of five layer-zero regions per tensor and policy. It checks the original tensor against the capture and verifies that all five windows together reconstruct the donor. If either check fails, preserve the logs and investigate alignment before drawing conclusions.

## Probe CUDA execution

The fusion runner uses the fusion build. It discovers operation names from baseline dispatch counts and repeats requests with selected fusion starts skipped. The process-level counts include warm-up and graph capture. A skipped candidate does not establish that a fusion would have executed.

```bash
python3 flip_fusion.py --model "$QWEN_GGUF" --output "$run/fusion"
python3 flip_fusion_report.py --input "$run/fusion"
```

The MMQ runner uses the MMQ build. It varies tile widths and block scheduling for quantized matrix multiplication, with separate captured and uncaptured requests. Retain its logs and tensor subdirectories for extraction. Inspect the recorded shapes to see which requested interventions actually reached the first projection.

```bash
python3 flip_mmq.py --model "$QWEN_GGUF" --output "$run/mmq"
python3 flip_mmq_report.py --extract "$run/mmq" --output "$run/mmq-summary"
```

## Trace one change through the model

Use the MMQ build and the original `$run/mmq` directory. The search reads `linear_attn_out-0.bin` under both `stock-baseline-1/` and `stock-one-tile-1/`. Passing the same directory to the report lets it recompute each replacement hash and verify the two coordinate values in `edge.json`.

```bash
python3 flip_bisect.py --model "$QWEN_GGUF" --capture "$run/mmq" --output "$run/bisect"
python3 flip_bisect_report.py --input "$run/bisect" --capture "$run/mmq"
cat "$run/bisect/edge.json"
```

Bisection locates one change between adjacent donor prefix lengths. Earlier floats in both prefixes already come from the donor. Compare the direct single-value and whole-row tests on the baseline separately. The follow-up scripts assume the published coordinate, zero-based index 26,631 at prompt position 13 and channel 7, with an increase of two float32 steps. They do not adapt to a different search result.

The scalar build changes one float in place without reading any capture. It keeps stock checkpoint writes and allows up to 16 generated tokens. Compare the callback disabled, zero-step write, signed steps and neighboring channels. The same script collects and reports these trials.

```bash
python3 flip_scalar.py --model "$QWEN_GGUF" --output "$run/scalar"
python3 flip_scalar.py --input "$run/scalar"
```

Return to the MMQ build for the activation trace. Use the NumPy environment from the capture section. Allow about 6 GiB for the edge directory. This probe writes back the entire baseline projection with one coordinate adjusted, disables checkpoint writes and stops after one generated token.

```bash
python3 flip_edge_capture.py --model "$QWEN_GGUF" --capture "$run/mmq" --output "$run/edge"
"$run/venv/bin/python" flip_edge_report.py --extract "$run/edge" --output "$run/edge-summary"
"$run/venv/bin/python" flip_router.py --model "$QWEN_GGUF" --edge "$run/edge" --output "$run/router"
python3 flip_router_report.py --input "$run/router" --edge "$run/edge-summary/summary.json" --edge-dumps "$run/edge"
```

The command above checks the router run against your fresh edge summary, including the server and library hashes. It recomputes the expert pairs from your raw dumps. Using only `--input` with a new run permits rebuilt binaries but still compares the controls and route counts with the archived edge summary. Keep the raw `0/` and `2/` directories, including the projection replacement files. The router experiment reads both sets of layer 2 scores, finds positions where the top eight experts differ and records the exchanged expert IDs in `routes.json`. Each request fixes the full layer 2 score tensor to its captured condition and exchanges selected pairs of scores at no positions, one position or all affected positions.

## Validate the precision workaround separately

Return to the placement build. This step can run independently of the captures. It compares stock, extra, F16 values alone and F16 keys plus values. Each of 32 blocks includes eight fresh files and the original prompt under each policy. The original serves as a repeatability check. Report the 128 forced-`100` files and 128 other files separately. The runner reads the CUDA device 0 KV buffer allocation from startup logs, which gives one allocation and excludes other memory use.

```bash
python3 flip_validation.py --model "$QWEN_GGUF" --output "$run/validation"
python3 flip_validation_report.py --input "$run/validation"
```

Keep the diagnostic and validation results separate. Capturing tensors and changing the CUDA dispatcher can alter execution. The placement build provides the comparison without those probes.

## Test the standalone scheduling flag

Use the no-split build. It also builds `.work/nosplit-build/bin/test-backend-ops`. The first command exercises Q8_0 matrix multiplication and expert matrix multiplication on CUDA device 0 with the flag disabled and enabled. Check that both operation filters select tests and that the selected cases pass in both modes. No model weights are needed for this command.

```bash
bash test-nosplit.sh
python3 flip_flag.py --model "$QWEN_GGUF" --output "$run/flag"
```

The flag runner launches fresh servers with `GGML_CUDA_MMQ_NO_SPLIT_K` unset, set to `0`, then set to `1`, and repeats in reverse order. It checks and prints the plain and scored results automatically. Only `1` opts into one block per output tile on the affected NVIDIA MMQ path. The backend tests cover selected shapes and cannot establish invariance across all prompts.

The generalization runner crosses this setting with value-cache precision. Each block sends the same 16 fresh lookups, the original case and three sets of prime, cached follow-up and uncached control requests to all four policies. Use four blocks for one balanced cycle or change `--blocks` to 64 for the full target.

```bash
python3 flip_generalize.py --model "$QWEN_GGUF" --blocks 4 --output "$run/generalize"
python3 flip_generalize_report.py --input "$run/generalize"
```

The report accepts complete cycles only, from 4 to 64 blocks in multiples of four. The optional `--until` takes a Unix timestamp in seconds and may stop inside a block. Keep the raw run intact. If at least one cycle finished, use a separate directory with a copy of `config.json` and the longest complete prefix of `rows.jsonl` in multiples of 416 rows (four blocks × four policies × 26 requests). Report the retained block count and any discarded tail.

## Vary the prompt boundary

Use the MMQ diagnostic build. This sweep suppresses checkpoint writes and starts 180 servers in sequence. The exploratory F16 repeat adds 45 servers and compares with the published stock results.

```bash
python3 flip_stress.py --model "$QWEN_GGUF" --output "$run/stress"
python3 flip_stress_report.py --input "$run/stress"
python3 flip_kv16.py --model "$QWEN_GGUF" --output "$run/kv16"
python3 flip_kv16.py --input "$run/kv16"
```

## Separate names and positions

Use the first diagnostic build from `build-flip.sh` for this seven-schedule sweep.

```bash
python3 flip_identity.py --model "$QWEN_GGUF" --output "$run/identity"
python3 flip_identity.py --input "$run/identity"
```
