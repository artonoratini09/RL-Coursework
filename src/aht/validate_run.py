"""Validate one run folder (and, optionally, consistency across run folders).

Checks the design, not just that files exist:
  * every required file is present and loads
  * the resolved config matches the manifest (Table 9, budget, seeds, eval, switches)
  * eval_updates are the expected checkpoints
  * returns / breakdown arrays have the expected shapes and are finite
  * the saved weights have the expected shapes and the expected robot input size
    (hidden cells see no preference vector, visible cells do)
  * the re-evaluation reproduces the repository's own scores
  * across cells: same partner split, same eval episodes and partners, same driver

Pure numpy + stdlib (+ safetensors to read shapes). Exit code 1 if any check fails.
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

REQUIRED = [
    "hyperparameters_used.json", "partner_split.json", "train_timing.json", "metrics.npy",
    "train_returns.npy", "test_returns.npy", "eval_updates.npy", "final_params.safetensors",
    "all_params.safetensors", "RUN_COMPLETE.txt", "run_record.json", "nvidia_smi.txt",
    "ppo_aht_patched.py", "pref_breakdown.npz", "pref_breakdown.meta.json", "training.log", "run_note.md",
]
BREAKDOWN_FIELDS = ["return_total", "total_pref_reward_sum", "speed_pref_reward_sum",
                    "force_pref_reward_sum", "touch_penalty_reward_sum"]
REPRO_FAIL_REL = 0.10  # mean relative difference above this fails
REPRO_WARN_REL = 0.02


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class Report:
    def __init__(self):
        self.rows = []

    def add(self, name, ok, detail="", warn=False):
        self.rows.append({"check": name, "status": "WARN" if (ok and warn) else ("PASS" if ok else "FAIL"),
                          "detail": str(detail)})

    @property
    def failed(self):
        return [r for r in self.rows if r["status"] == "FAIL"]

    def print(self, title):
        print(f"\n===== {title} =====")
        for r in self.rows:
            print(f"[{r['status']:4}] {r['check']}" + (f" — {r['detail']}" if r["detail"] else ""))
        print(f"{len(self.rows) - len(self.failed)}/{len(self.rows)} passed, {len(self.failed)} failed")


def tensor_shapes(path):
    from safetensors import safe_open
    out = {}
    with safe_open(str(path), framework="numpy") as f:
        for k in f.keys():
            out[k] = tuple(f.get_slice(k).get_shape())
    return out


def actor_input_dim(shapes):
    keys = [k for k in shapes if k.endswith("/kernel") and ("Dense_0/" in k or "actor_dense_1/" in k)]
    if len(keys) != 1:
        return None, keys
    return shapes[keys[0]][-2], keys


def validate_run(run_dir, man, cell, tiny=False):
    r = Report()
    d = Path(run_dir)
    cellcfg = man["cells"][cell]
    plan = man["tiny"] if tiny else man["budget"]
    exp_upd = man["tiny"]["expected_eval_updates"] if tiny else man["evaluation"]["expected_eval_updates"]
    n_upd = plan["num_updates"]
    seeds = man["budget"]["seeds"]
    E = man["evaluation"]["episodes"]

    missing = [f for f in REQUIRED if not (d / f).is_file()]
    r.add("required files present", not missing, f"missing: {missing}" if missing else f"{len(REQUIRED)} files")
    if missing and "hyperparameters_used.json" in missing:
        return r

    cfg = json.load(open(d / "hyperparameters_used.json"))
    t9 = man["table9"]
    for k, v in t9.items():
        r.add(f"config {k} == Table 9", math.isclose(float(cfg.get(k, float('nan'))), float(v), rel_tol=1e-9), f"{cfg.get(k)} vs {v}")
    b = man["budget"]
    for k, want in [("NUM_ENVS", b["num_envs"]), ("NUM_SEEDS", seeds), ("SEED", b["seed0"]),
                    ("NUM_EVAL_EPISODES", E)]:
        r.add(f"config {k}", cfg.get(k) == want, f"{cfg.get(k)} vs {want}")
    r.add("config TOTAL_TIMESTEPS", int(cfg.get("TOTAL_TIMESTEPS", -1)) == int(plan["total_timesteps"]),
          f"{cfg.get('TOTAL_TIMESTEPS')} vs {plan['total_timesteps']}")
    r.add("config USE_CCAC matches cell", bool(cfg.get("USE_CCAC")) == (cellcfg["algorithm"] == "CCAC"))
    r.add("config HIDE_PREFS matches cell", bool(cfg.get("HIDE_PREFS")) == bool(cellcfg["hide_preferences"]))
    r.add("config SCORE_EVERY_N_UPDATES",
          int(cfg.get("SCORE_EVERY_N_UPDATES", -1)) == int(plan.get("score_every_n_updates", man["evaluation"]["score_every_n_updates"])))
    es = cfg.get("EXTREME_SPLIT", {})
    sp = man["split"]
    r.add("config EXTREME_SPLIT", all(es.get(k) == sp[k] for k in ("num_extreme", "role", "mode", "column", "end")), es)

    eu = np.load(d / "eval_updates.npy")
    r.add("eval_updates are the expected checkpoints", list(map(int, eu)) == list(exp_upd), f"{list(map(int, eu))[:4]}... n={len(eu)}")
    C = len(exp_upd)

    for f in ("train_returns.npy", "test_returns.npy"):
        a = np.load(d / f)
        r.add(f"{f} shape/finite", a.shape == (seeds, C) and np.isfinite(a).all(), f"{a.shape} vs {(seeds, C)}")

    try:
        m = np.load(d / "metrics.npy", allow_pickle=True).item()
        us = np.asarray(m.get("update_step"))
        ok = us.ndim >= 2 and us.shape[0] == seeds and us.shape[1] == n_upd
        r.add("metrics.npy has every update for every seed", ok, f"update_step shape {us.shape}")
    except Exception as e:  # noqa: BLE001
        r.add("metrics.npy loads", False, repr(e))

    split = json.load(open(d / "partner_split.json"))
    r.add("partner split sizes", split["seen"]["n"] == sp["expected_seen"] and split["heldout"]["n"] == sp["expected_heldout"],
          f"seen={split['seen']['n']} heldout={split['heldout']['n']}")
    n_seen = sum(len(v) for v in split["seen"]["uuids"].values())
    n_held = sum(len(v) for v in split["heldout"]["uuids"].values())
    r.add("partner uuid lists match sizes", n_seen == split["seen"]["n"] and n_held == split["heldout"]["n"])

    # weights
    sh_all = tensor_shapes(d / "all_params.safetensors")
    lead = {v[:2] for v in sh_all.values()}
    r.add("all_params leading dims = (seeds, updates)", lead == {(seeds, n_upd)}, f"{sorted(lead)} vs {(seeds, n_upd)}")
    dim, keys = actor_input_dim(sh_all)
    r.add("robot actor input size", dim == cellcfg["expected_actor_input_dim"], f"{dim} vs {cellcfg['expected_actor_input_dim']} ({keys})")
    sh_fin = tensor_shapes(d / "final_params.safetensors")
    r.add("final_params leading dim = seeds", {v[0] for v in sh_fin.values()} == {seeds})

    # breakdown
    bd = np.load(d / "pref_breakdown.npz", allow_pickle=False)
    meta = json.load(open(d / "pref_breakdown.meta.json"))
    r.add("breakdown eval_updates match", list(map(int, bd["updates"])) == list(exp_upd))
    r.add("breakdown eval seed/episodes", meta["eval_seed"] == man["evaluation"]["seed"] and meta["episodes"] == E)
    for s in ("seen", "heldout"):
        shapes_ok, finite_ok = True, True
        for fld in BREAKDOWN_FIELDS:
            key = f"{s}__{fld}"
            if key not in bd.files:
                shapes_ok = False
                continue
            shapes_ok &= bd[key].shape == (seeds, C, E)
            finite_ok &= bool(np.isfinite(bd[key]).all())
        r.add(f"breakdown {s}: fields, shape (seeds, ckpts, episodes), finite", shapes_ok and finite_ok)
        pool = meta["sets"][s]["n_partners_in_pool"]
        pidx = bd[f"{s}__partner_idx"]
        r.add(f"breakdown {s}: partner index within pool", pidx.shape == (E,) and pidx.min() >= 0 and pidx.max() < pool,
              f"{len(set(pidx.tolist()))} distinct partners in {E} episodes (pool {pool})")
        chk = meta["sets"][s]["repro_check"]
        if chk.get("mean_rel_diff") is not None:
            rel = chk["mean_rel_diff"]
            r.add(f"re-evaluation reproduces repository score ({s})", rel < REPRO_FAIL_REL,
                  f"mean rel diff {rel:.4f}, max abs diff {chk['max_abs_diff']:.2f}", warn=rel >= REPRO_WARN_REL)
        else:
            r.add(f"re-evaluation reproduces repository score ({s})", False, f"not computed: {chk}")
    # decomposition sanity: task = total - preference
    tot, pref = bd["heldout__return_total"], bd["heldout__total_pref_reward_sum"]
    r.add("held-out task return (total minus preference) finite", bool(np.isfinite(tot - pref).all()))

    rec = json.load(open(d / "run_record.json"))
    for k in ("cell", "run_id", "gpu_model", "seeds", "config_sha256", "manifest_sha256", "seconds_per_update",
              "driver_sha256", "repo_script_sha256", "versions", "git_commit"):
        r.add(f"run_record has {k}", rec.get(k) not in (None, "", []), "")
    r.add("run_record cell matches", rec.get("cell") == cell)
    if (d / "hyperparameters_used.json").is_file():
        r.add("config hash in run_record is current", rec.get("config_sha256") == sha256_file(d / "hyperparameters_used.json"))
    return r


def validate_across(run_dirs, man):
    """run_dirs: {cell: path}. Only cells that exist are compared."""
    r = Report()
    if len(run_dirs) < 2:
        r.add("cross-cell checks", True, f"only {len(run_dirs)} cell(s) present, nothing to compare", warn=True)
        return r
    cells = sorted(run_dirs)

    def load(c, f):
        return json.load(open(Path(run_dirs[c]) / f))

    ref = cells[0]
    splits = {c: load(c, "partner_split.json") for c in cells}
    r.add("same partner split in every cell", all(splits[c]["seen"] == splits[ref]["seen"] and splits[c]["heldout"] == splits[ref]["heldout"] for c in cells))
    r.add("same zoo index in every cell", len({splits[c]["index_csv_sha256"] for c in cells}) == 1)
    recs = {c: load(c, "run_record.json") for c in cells}
    r.add("same patched driver in every cell", len({recs[c]["driver_sha256"] for c in cells}) == 1)
    r.add("same repository commit in every cell", len({recs[c]["git_commit"] for c in cells}) == 1)
    r.add("same manifest in every cell", len({recs[c]["manifest_sha256"] for c in cells}) == 1)
    cfgs = {c: load(c, "hyperparameters_used.json") for c in cells}
    r.add("same Table 9 values in every cell", all(all(cfgs[c][k] == cfgs[ref][k] for k in man["table9"]) for c in cells))
    ups = {c: tuple(map(int, np.load(Path(run_dirs[c]) / "eval_updates.npy"))) for c in cells}
    r.add("same scored checkpoints in every cell", len(set(ups.values())) == 1)
    bds = {c: np.load(Path(run_dirs[c]) / "pref_breakdown.npz") for c in cells}
    for s in ("seen", "heldout"):
        same = all(np.array_equal(bds[c][f"{s}__partner_idx"], bds[ref][f"{s}__partner_idx"]) for c in cells)
        r.add(f"paired evaluation: identical partner per eval episode ({s})", same)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--cell", required=True)
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--across-root", default=None, help="folder whose subfolders are cell names; adds cross-cell checks")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    man = json.load(open(a.manifest))
    rep = validate_run(a.run_dir, man, a.cell, tiny=a.tiny)
    rep.print(f"run validation: {a.cell}{' (tiny)' if a.tiny else ''}")
    rows = list(rep.rows)
    failed = len(rep.failed)
    if a.across_root:
        root = Path(a.across_root)
        dirs = {c: str(root / c) for c in man["cells"] if (root / c / "run_record.json").is_file()}
        ac = validate_across(dirs, man)
        ac.print("cross-cell validation")
        rows += ac.rows
        failed += len(ac.failed)
    if a.out:
        Path(a.out).write_text(json.dumps(rows, indent=2))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
