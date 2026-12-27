"""Rebuild replay inputs from local experiment tables and token arrays."""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["glm53", "hy4"], required=True)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--tokens", type=Path, required=True)
    args = parser.parse_args()
    model = args.model
    expected = {"glm53": 163, "hy4": 183}[model]
    cases, counts = {}, Counter()
    dest = root / "inputs" / model
    dest.mkdir(exist_ok=False, parents=True)
    with args.csv.open() as f:
        for r in csv.DictReader(f):
            if r["arm"] != "A":
                continue
            assert r["status"] == "ok" and r["pair_valid"] == "True"
            cid = r["case_id"]
            if not re.fullmatch(r"[A-Za-z0-9_-]+", cid):
                raise ValueError(f"Unexpected case ID: {cid!r}")
            item = dict(
                case=cid,
                history=int(r["host_hit_tokens"]),
                suffix=int(r["new_tokens"]),
                sha256=r["input_ids_sha256"],
            )
            assert r["host_hit_tokens"] == r["history_tokens"] and int(r["hbm_hit_tokens"]) == 0
            assert cases.setdefault(cid, item) == item
            counts[cid] += 1
    assert len(cases) == expected and set(counts.values()) == {5}
    for cid, item in cases.items():
        arr = np.load(args.tokens / (cid + ".npy"), allow_pickle=False)
        assert arr.shape == (item["history"] + item["suffix"],), (cid, arr.shape, item)
        assert hashlib.sha256(arr.tobytes()).hexdigest() == item["sha256"], cid
        assert item["history"] % 128 == 0
        np.save(dest / (cid + ".npy"), arr, allow_pickle=False)
    (dest / "cases.json").write_text(json.dumps(list(cases.values()), indent=2) + "\n")
    print(
        model,
        len(cases),
        Counter(key.split("-")[0] for key in cases),
        "max H",
        max(x["history"] for x in cases.values()),
        "suffix range",
        min(x["suffix"] for x in cases.values()),
        max(x["suffix"] for x in cases.values()),
        "cd-311",
        cases.get("cd-311"),
    )
