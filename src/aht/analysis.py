"""Analysis of the 2x2 from the saved pref_breakdown.npz files. numpy + scipy only.

Unit of replication is the training SEED (5 per cell). Eval episodes are the same
partner/episode draws in every cell (paired), but they are not independent replicates
of training, so every interval below is across seeds.

Reported per cell, for seen and held-out partners, at the final scored checkpoint
(primary) and the mean of the last three scored checkpoints (robustness):
  * total return as the repository scores it
  * summed preference reward and the estimated task return (total minus preference, see note)
  * speed / force / touch components, mean end-effector speed and force
Then pairwise contrasts between cells (Welch t, bootstrap CI of the difference).

Note on the task/preference split: the wrapper adds the preference reward to every agent
that appears in the reward dict, and the repository's total sums that dict. The number of
such agents is read from the saved return_agent_* keys; task_est = total - n_agents * pref.
The terminal step's preference reward is not in the saved metrics (env resets them on done),
so task_est carries a small bias of at most one step's preference reward per episode.
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

CELLS = ["ppo_visible", "ppo_hidden", "ccac_visible", "ccac_hidden"]


def t_ci(x, conf=0.95):
    x = np.asarray(x, float)
    n = len(x)
    m = x.mean()
    if n < 2:
        return m, np.nan, np.nan
    h = stats.t.ppf(0.5 + conf / 2, n - 1) * x.std(ddof=1) / math.sqrt(n)
    return m, m - h, m + h


def boot_diff(a, b, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = rng.choice(a, (n, len(a))).mean(1) - rng.choice(b, (n, len(b))).mean(1)
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def n_reward_agents(bd):
    return max(1, len([k for k in bd.files if k.startswith("heldout__return_agent_")]))


def per_seed(bd, split, mode):
    """dict metric -> (seeds,) at the chosen checkpoint rule. mode: 'final' or 'last3'."""
    k = n_reward_agents(bd)
    take = (lambda x: x[:, -1]) if mode == "final" else (lambda x: x[:, -3:].mean(1))
    ep = lambda name: take(bd[f"{split}__{name}"]).mean(-1)  # noqa: E731  mean over eval episodes
    out = {"return_total": ep("return_total"), "pref_sum": ep("total_pref_reward_sum")}
    out["task_est"] = out["return_total"] - out["pref_sum"]
    out["pref_share"] = out["pref_sum"] / np.where(out["return_total"] == 0, np.nan, out["return_total"])
    for name in ("speed_pref_reward_sum", "force_pref_reward_sum", "touch_penalty_reward_sum", "touch_events", "ee_speed_mean", "ee_force_mean", "episode_steps"):
        if f"{split}__{name}" in bd.files:
            out[name.replace("_sum", "")] = ep(name)
    return out


def summarise(runs_root):
    root = Path(runs_root)
    bds = {c: np.load(root / c / "pref_breakdown.npz", allow_pickle=False) for c in CELLS if (root / c / "pref_breakdown.npz").is_file()}
    table = {}
    for c, bd in bds.items():
        for split in ("seen", "heldout"):
            for mode in ("final", "last3"):
                ps = per_seed(bd, split, mode)
                for metric, v in ps.items():
                    m, lo, hi = t_ci(v)
                    table[(c, split, mode, metric)] = {"mean": float(m), "ci_lo": float(lo), "ci_hi": float(hi), "per_seed": [float(x) for x in v]}
    return bds, table


def contrasts(table, pairs, metrics=("return_total", "task_est", "pref_sum"), splits=("seen", "heldout"), mode="final"):
    rows = []
    for a, b in pairs:
        for split in splits:
            for metric in metrics:
                ka, kb = (a, split, mode, metric), (b, split, mode, metric)
                if ka not in table or kb not in table:
                    continue
                xa, xb = np.array(table[ka]["per_seed"]), np.array(table[kb]["per_seed"])
                t, p = stats.ttest_ind(xa, xb, equal_var=False)
                lo, hi = boot_diff(xa, xb)
                rows.append({"a": a, "b": b, "split": split, "metric": metric, "diff_a_minus_b": float(xa.mean() - xb.mean()),
                             "boot_ci95": [lo, hi], "welch_p": float(p), "n_a": len(xa), "n_b": len(xb)})
    return rows


DEFAULT_PAIRS = [
    ("ppo_hidden", "ppo_visible"),     # does hiding preferences matter for PPO?
    ("ccac_hidden", "ppo_hidden"),     # does the context encoder help when preferences are hidden?
    ("ccac_visible", "ppo_visible"),   # does it change anything when preferences are visible?
    ("ccac_hidden", "ppo_visible"),    # the confounded headline comparison (differs in two ways)
    ("ccac_hidden", "ccac_visible"),
]


def context_use(runs_root, cell, split="heldout"):
    """Normal vs blank vs shuffled history for a CCAC cell. Returns per-seed final-checkpoint returns."""
    root = Path(runs_root) / cell
    out = {}
    for mode in ("normal", "blank", "shuffle"):
        f = root / ("pref_breakdown.npz" if mode == "normal" else f"context_{mode}.npz")
        if f.is_file():
            bd = np.load(f, allow_pickle=False)
            out[mode] = bd[f"{split}__return_total"][:, -1].mean(-1)
    return out


def write_report(runs_root, out_json):
    bds, table = summarise(runs_root)
    rep = {"cells": sorted(bds), "n_reward_agents": {c: n_reward_agents(b) for c, b in bds.items()},
           "table": {"|".join(k): v for k, v in table.items()},
           "contrasts_final": contrasts(table, DEFAULT_PAIRS, mode="final"),
           "contrasts_last3": contrasts(table, DEFAULT_PAIRS, mode="last3"),
           "context_use": {c: {m: [float(x) for x in v] for m, v in context_use(runs_root, c).items()} for c in bds if c.startswith("ccac")}}
    Path(out_json).write_text(json.dumps(rep, indent=1))
    return rep


def print_report(rep):
    print("cells:", rep["cells"], "| reward agents counted per cell:", rep["n_reward_agents"])
    for split in ("seen", "heldout"):
        print(f"\n--- {split} partners, final checkpoint (mean [95% t-CI] over seeds) ---")
        for c in rep["cells"]:
            line = f"{c:13}"
            for metric in ("return_total", "task_est", "pref_sum"):
                v = rep["table"].get(f"{c}|{split}|final|{metric}")
                if v:
                    line += f" | {metric} {v['mean']:8.1f} [{v['ci_lo']:7.1f},{v['ci_hi']:7.1f}]"
            print(line)
    print("\n--- contrasts (final checkpoint; a - b; bootstrap CI over seeds) ---")
    for r in rep["contrasts_final"]:
        if r["metric"] == "return_total":
            print(f"{r['split']:8} {r['a']:13} - {r['b']:13}: {r['diff_a_minus_b']:8.1f}  CI [{r['boot_ci95'][0]:7.1f},{r['boot_ci95'][1]:7.1f}]  Welch p={r['welch_p']:.3f}")
    for c, d in rep["context_use"].items():
        if d:
            print(f"\ncontext use, {c} held-out final return per seed:", {m: [round(x, 1) for x in v] for m, v in d.items()})


if __name__ == "__main__":
    import sys
    rep = write_report(sys.argv[1], sys.argv[2])
    print_report(rep)
