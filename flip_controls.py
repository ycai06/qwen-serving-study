"""Interventions on the original fresh request, each in a private server."""

from checkpoint_bench import FLAGS
from cpu_sessions import CPU_FLAGS
from flip_bench import BINARY, arguments, examples, launch, prepare, run, write


def controls():
    for policy in ("stock", "extra", "shift68", "shift32"):
        for skip in (False, True):
            yield (
                "no-write" if skip else "normal",
                policy,
                FLAGS,
                {"FLIP_NO_WRITE": 1} if skip else {},
            )
    for policy in ("stock", "extra"):
        yield "no-checkpoints", policy, FLAGS + ["--ctx-checkpoints", "0"], {}
        yield "fusion-off", policy, FLAGS, {"GGML_CUDA_DISABLE_FUSION": 1}
        for k, v, fa in [
            ("f16", "q8_0", "on"),
            ("q8_0", "f16", "on"),
            ("f16", "f16", "on"),
            ("f16", "f16", "off"),
        ]:
            flags = FLAGS.copy()
            for option, value in [
                ("--cache-type-k", k),
                ("--cache-type-v", v),
                ("--flash-attn", fa),
            ]:
                flags[flags.index(option) + 1] = value
            yield f"{k}-{v}-{fa}", policy, flags, {}
        yield "cpu", policy, CPU_FLAGS, {"CUDA_VISIBLE_DEVICES": ""}
    for split in [
        5,
        6,
        7,
        8,
        12,
        16,
        20,
        24,
        28,
        32,
        36,
        40,
        48,
        56,
        60,
        63,
        64,
        65,
        66,
        67,
        68,
        69,
        70,
        71,
        72,
        76,
        80,
        96,
        112,
        128,
        132,
        160,
        192,
        224,
        256,
        260,
        320,
        384,
        448,
        480,
        496,
        508,
        512,
        515,
    ]:
        yield (
            f"split-{split}",
            "stock",
            FLAGS,
            {"FLIP_SPLIT": split, "FLIP_NO_WRITE": 1},
        )


def collect(args):
    prepare(args.output, BINARY, args.model, "controls")
    case = examples()[0]
    with (args.output / "rows.jsonl").open("x") as out:
        for name, policy, flags, env in controls():
            log = args.output / f"{name}-{policy}.log"
            with launch(BINARY, args.model, policy, log, flags, env) as base:
                for scores in (False, True):
                    result = run(base, case["prompt"], log, scores=scores)
                    if len(result["raw"]) != 2 or not result["batches"]:
                        raise ValueError("Missing diagnostic traces")
                    write(
                        out, case, result, condition=name, policy=policy, scores=scores
                    )


if __name__ == "__main__":
    collect(arguments(selectable=False))
