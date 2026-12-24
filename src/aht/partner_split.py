"""Reconstruct the seen / held-out partner split exactly as the driver does.

Used (a) in the pre-flight, to cross-check the partner_split.json the driver
writes against an independent reconstruction, and (b) for older runs that were
made before the driver wrote partner_split.json.

Run with the repository's virtualenv python (needs assistax + pandas).
"""
import argparse
import hashlib
import json
import os
import sys


def make_split(zoo_path, extreme_cfg, algorithms, scenario="scratchitch"):
    import pandas as pd
    from assistax.wrappers.aht import ZooManager
    from assistax.baselines.ZSC.aht_utils import split_partners_extreme

    zoo = ZooManager(zoo_path)
    partner_dict = {}
    for algo in algorithms:
        partner_dict[algo] = (
            zoo.index.query(f'algorithm == "{algo}"')
            .query(f'scenario == "{scenario}"')
            .query('scenario_agent_id == "human"')
        )
    all_partners = pd.concat(partner_dict.values(), ignore_index=True)
    extreme_set, remainder_set = split_partners_extreme(all_partners, extreme_cfg)
    if extreme_cfg.get("role", "test") == "test":
        test_partners, train_partners = extreme_set, remainder_set
    else:
        train_partners, test_partners = extreme_set, remainder_set

    def by_algo(df):
        return {a: [str(u) for u in df[df["algorithm"] == a].reset_index(drop=True).agent_uuid]
                for a in partner_dict}

    with open(os.path.join(zoo_path, "index.csv"), "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    return {
        "index_csv_sha256": sha,
        "algorithms": list(partner_dict.keys()),
        "seen": {"n": int(len(train_partners)), "uuids": by_algo(train_partners)},
        "heldout": {"n": int(len(test_partners)), "uuids": by_algo(test_partners)},
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--zoo", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    man = json.load(open(a.manifest))
    sp = man["split"]
    cfg = {"num_extreme": sp["num_extreme"], "role": sp["role"], "mode": sp["mode"],
           "column": sp["column"], "end": sp["end"]}
    split = make_split(a.zoo, cfg, sp["partner_algorithms"])
    json.dump(split, open(a.out, "w"), indent=1)
    print(f"seen={split['seen']['n']} heldout={split['heldout']['n']} -> {a.out}")
