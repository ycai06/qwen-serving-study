"""Prime the same reference before each arm. Alternate arm order by question."""

import json
from statistics import median

from benchmark import check_router, new_run, run


def main():
    check_router()
    rows = []
    with (new_run("paired") / "paired.jsonl").open("x", encoding="utf-8") as out:
        for index in range(20, 26):
            order = [False, True] if index % 2 == 0 else [True, False]
            for cache in order:
                prime = run(1, False)
                row = run(index, cache)
                rows.append(row)
                print(json.dumps(dict(prime=prime, measurement=row)), file=out, flush=True)
    for cache in [False, True]:
        arm = [r for r in rows if r["cache"] == cache]
        print(f"cache={cache}, median={median(r['seconds'] for r in arm):.3f}s, "
              f"exact={sum(r['correct'] for r in arm)}/{len(arm)}, "
              f"median reused={median(r['timings']['cache_n'] for r in arm)}")


if __name__ == "__main__":
    main()
