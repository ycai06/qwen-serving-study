"""Follow-up diagnostic for the CPython cases. Keep the 16-token cap fixed."""

import argparse
import json
from pathlib import Path

from checkpoint_bench import ROOT, ask, server
from holdout import cases

# A response may contain any signed decimal integer. The rule knows no labels.
INTEGER = 'root ::= "-"? [0-9]+'


def collect(binary, model, output):
    output.mkdir(parents=True, exist_ok=False)
    with (output / "format.jsonl").open("x") as stream:
        for arm in ("stock-512", "extra-512"):
            log = output / f"{arm}.log"
            with server(binary, model, arm, log) as (base, _):
                ask(base, "Return only the number 7.", False, log)
                for case in cases():
                    for grammar in (None, INTEGER):
                        prime = ask(base, case["prime"], False, log, grammar=grammar)
                        follow = ask(base, case["follow"], True, log, grammar=grammar)
                        control = ask(base, case["follow"], False, log, grammar=grammar)
                        row = dict(
                            arm=arm,
                            id=case["id"],
                            grammar=grammar,
                            expected=case["expected"],
                            prime=prime,
                            follow=follow,
                            control=control,
                        )
                        print(json.dumps(row), file=stream, flush=True)
                        print(
                            arm,
                            case["id"],
                            bool(grammar),
                            follow["finish"],
                            repr(follow["answer"]),
                            flush=True,
                        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / ".work/build/bin/llama-server")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    collect(args.binary, args.model, args.output)
