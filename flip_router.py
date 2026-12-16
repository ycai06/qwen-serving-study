"""Exchange the ranks of selected and unselected experts in layer two."""

import argparse
import json
from pathlib import Path

from flip_bench import examples, launch, prepare, run, write
from flip_bisect import NAME
from flip_mmq import BINARY
from report import require

ROUTER = "ffn_moe_logits-2"


def collect(args):
    import numpy as np

    prepare(args.output, BINARY, args.model, "router")
    case = examples()[0]
    projections, logits = {}, {}
    for delta in [0, 2]:
        projections[delta] = (args.edge / str(delta) / (NAME + ".replace")).read_bytes()
        logits[delta] = np.fromfile(
            args.edge / str(delta) / (ROUTER + ".bin"), dtype="<f4"
        ).reshape(1381, 256)
    ranks = {d: np.argsort(-x, axis=1, kind="stable") for d, x in logits.items()}
    changed = np.flatnonzero(
        (np.sort(ranks[0][:, :8], axis=1) != np.sort(ranks[2][:, :8], axis=1)).any(
            axis=1
        )
    ).tolist()
    require(0 < len(changed) <= 100, "Unexpected router sensitivity")
    manifest = []
    for pos in changed:
        sets = [set(ranks[d][pos, :8].tolist()) for d in (0, 2)]
        diff = [sorted(sets[0] - sets[1]), sorted(sets[1] - sets[0])]
        require(len(diff[0]) == 1, "Multiple swaps per position")
        i, j = diff[0][0], diff[1][0]
        manifest.append(
            {
                "pos": pos,
                "base": i,
                "donor": j,
                "values": [[float(logits[d][pos, k]) for k in [i, j]] for d in [0, 2]],
            }
        )
    (args.output / "routes.json").write_text(json.dumps(manifest, indent=2) + "\n")
    log = args.output / "stock.log"
    directory = args.output / "swap"
    directory.mkdir()
    (directory / "select").touch()
    with (
        (args.output / "rows.jsonl").open("x") as out,
        launch(
            BINARY,
            args.model,
            "stock",
            log,
            env={"FLIP_DIR": directory.resolve(), "FLIP_NO_WRITE": 1},
        ) as base,
    ):
        for delta in [0, 2]:
            (directory / (NAME + ".replace")).write_bytes(projections[delta])
            for positions in [[], *[[p] for p in changed], changed]:
                modified = logits[delta].copy()
                for entry in manifest:
                    p, i, j = entry["pos"], entry["base"], entry["donor"]
                    if p in positions:
                        modified[p, [i, j]] = modified[p, [j, i]]
                modified.tofile(directory / (ROUTER + ".replace"))
                (directory / "armed").touch()
                try:
                    result = run(base, case["prompt"], log, max_tokens=1)
                finally:
                    (directory / "armed").unlink()
                require(
                    (directory / (ROUTER + ".bin")).read_bytes()
                    == logits[delta].tobytes(),
                    "Pre-swap router scores differ",
                )
                for name in (NAME, ROUTER):
                    (directory / (name + ".bin")).unlink()
                write(out, case, result, delta=delta, positions=positions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--edge", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    collect(parser.parse_args())
