"""Pair complete cases only. All measurements in a run share one frozen plan."""

import csv
import json
import statistics as st
from pathlib import Path

from benchmarks.worker import check_path, write


def percentile(xs, p):
    xs = sorted(xs)
    at = p * (len(xs) - 1)
    lo = int(at)
    return xs[lo] + (at - lo) * (xs[min(lo + 1, len(xs) - 1)] - xs[lo])


def slowest_submit_ms(repeats, field="h2d_submit_us"):
    if not repeats[0]["ranks"][0].get(field):
        return None
    return st.median(max(sum(rank[field]) for rank in rep["ranks"]) / 1000 for rep in repeats)


def median_lead_ms(repeats, field="h2d_layer0_lead_us"):
    values = [x for rep in repeats for rank in rep["ranks"] for x in rank.get(field, [])]
    return st.median(values) / 1000 if values else None


def summarize(folder):
    plan = json.loads((folder / "manifest.json").read_text())
    rows, missing = [], []
    for case in plan["cases"]:
        key = case["case"]
        files = [folder / "records" / a / (key + ".json") for a in ("main", "dev")]
        if not all(p.exists() for p in files):
            missing.append(key)
            continue
        pair = [json.loads(p.read_text()) for p in files]
        for arm, data in zip(("main", "dev"), pair):
            if (
                data["case"] != case
                or data["arm"] != arm
                or data["revision"] != plan["revisions"][arm]
                or [r["rep"] for r in data["repeats"]] != list(range(1, plan["repeats"] + 1))
            ):
                raise ValueError(f"Incompatible record {arm} {key}")
            for r in data["repeats"]:
                if r["ttft_ms"] <= 0:
                    raise ValueError(f"Invalid time {key}")
                check_path(arm, case, r["cache"], r["ranks"], plan, case["history"])
        for a, b in zip(pair[0]["repeats"], pair[1]["repeats"]):
            for left, right in zip(a["ranks"], b["ranks"]):
                for field in (
                    "rank",
                    "main_shape",
                    "index_shape",
                    "index_layers",
                    "main_dtype",
                    "index_dtype",
                    "index_scale_dtype",
                    "layers",
                ):
                    if left[field] != right[field]:
                        raise ValueError(f"Different {field} in paired runs: {key}")
        times = [st.median(x["ttft_ms"] for x in data["repeats"]) for data in pair]
        tokens = [[x["first_token"] for x in data["repeats"]] for data in pair]
        chosen = [
            n / case["history"]
            for r in pair[1]["repeats"]
            for rank in r["ranks"]
            for n in rank["restores"][0]["selected"].values()
        ]
        baseline = [r["ranks"] for r in pair[0]["repeats"]]
        sparse = [rank for r in pair[1]["repeats"] for rank in r["ranks"]]
        # Host submission latency, not device completion. Old reports lack timers.
        runs = [rank["page_runs"] for ranks in baseline for rank in ranks if rank.get("page_runs")]
        index_runs = [r["page_runs"] for r in sparse if r.get("page_runs")]
        chunks = [
            sum(((n + cap - 1) // cap) * layers for cap, n, layers in rank["staging_groups"])
            for rank in sparse
            if "staging_groups" in rank
        ]
        rows.append(
            dict(
                case=key,
                history=case["history"],
                suffix=case["suffix"],
                sha256=case["sha256"],
                main_ms=times[0],
                dev_ms=times[1],
                speedup=times[0] / times[1],
                saved_ms=times[0] - times[1],
                first_token_agree=sum(x == y for x, y in zip(*tokens)),
                repeats=plan["repeats"],
                main_unique=len(set(tokens[0])),
                dev_unique=len(set(tokens[1])),
                main_tokens=str(tokens[0]),
                dev_tokens=str(tokens[1]),
                active_rank_groups=len(chosen),
                mean_rank_group_selected_fraction=st.mean(chosen),
                main_submit_ms_slowest_rank=slowest_submit_ms(pair[0]["repeats"]),
                dev_index_submit_ms_slowest_rank=slowest_submit_ms(pair[1]["repeats"]),
                main_dispatch_ms=slowest_submit_ms(pair[0]["repeats"], "h2d_dispatch_us"),
                dev_index_dispatch_ms=slowest_submit_ms(pair[1]["repeats"], "h2d_dispatch_us"),
                main_layer0_lead_ms=median_lead_ms(pair[0]["repeats"]),
                dev_index_layer0_lead_ms=median_lead_ms(pair[1]["repeats"]),
                dev_group_lead_ms=median_lead_ms(pair[1]["repeats"], "group_lead_us"),
                dev_index_mean_2d_calls=st.mean(r["calls"] for r in index_runs)
                if index_runs
                else None,
                main_mean_segments=st.mean(r["segments"] for r in runs) if runs else None,
                main_mean_2d_calls=st.mean(r["calls"] for r in runs) if runs else None,
                dev_mean_main_chunks=st.mean(chunks) if chunks else None,
                dev_main_fraction=sum(
                    rank["restores"][0]["selected"][str(a)] * (b - a)
                    for rank in sparse
                    for a, b in rank["group_spans"]
                )
                / (case["history"] * sum(rank["layers"] for rank in sparse)),
            )
        )
    summary = dict(
        model=plan["model"],
        target=plan["target"],
        tp=plan["profile"]["tp"],
        indexer=plan["indexer"],
        revisions=plan["revisions"],
        baseline=plan["baseline"],
        main_h2d=plan.get("main_h2d"),
        index_h2d=plan.get("index_h2d"),
        background_h2d=plan.get("background_h2d", False),
        chunk_size=plan.get("chunk_size"),
        planned=len(plan["cases"]),
        paired=len(rows),
        missing=missing,
        complete=not missing,
        order=plan["order"],
        repeats=plan["repeats"],
        groups={},
    )
    if rows:
        for name in ("all", "cd", "lb"):
            subset = [x for x in rows if name == "all" or x["case"].startswith(name + "-")]
            if not subset:
                continue
            speed = [x["speedup"] for x in subset]
            summary["groups"][name] = dict(
                cases=len(subset),
                main_median_ms=st.median(x["main_ms"] for x in subset),
                dev_median_ms=st.median(x["dev_ms"] for x in subset),
                speedup_median=st.median(speed),
                p10=percentile(speed, 0.10),
                p90=percentile(speed, 0.90),
                dev_wins=sum(s > 1 for s in speed),
                token_agreement=sum(x["first_token_agree"] for x in subset)
                / (plan["repeats"] * len(subset)),
            )
        with (folder / "paired.csv").open("w", newline="") as f:
            output = csv.DictWriter(f, fieldnames=list(rows[0]))
            output.writeheader()
            output.writerows(rows)
    write(folder / "summary.json", summary)
    print(
        folder,
        f"paired {len(rows)}/{summary['planned']}",
        json.dumps(summary["groups"].get("all", {})),
        flush=True,
    )
    return summary["complete"]


if __name__ == "__main__":
    import sys

    for path in sys.argv[1:]:
        summarize(Path(path))
