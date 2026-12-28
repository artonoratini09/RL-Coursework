"""Pre-flight: check the manifest against the real repository, zoo, environment and instrumentation
BEFORE any expensive computation. Run with the repository virtualenv's python (imports assistax, hydra).

Exit code 1 if any check fails. Nothing here trains anything.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


class Rep:
    def __init__(self):
        self.rows = []

    def add(self, name, ok, detail="", warn=False):
        self.rows.append({"check": name, "status": "WARN" if (ok and warn) else ("PASS" if ok else "FAIL"), "detail": str(detail)})
        print(f"[{self.rows[-1]['status']:4}] {name}" + (f" — {detail}" if detail else ""), flush=True)

    @property
    def failed(self):
        return [r for r in self.rows if r["status"] == "FAIL"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--zoo", default=None)
    ap.add_argument("--ccac", default=None, help="path to ippo_ccac.py (needed for CCAC cells)")
    ap.add_argument("--work", required=True, help="writable output folder (disk check)")
    ap.add_argument("--min-free-gb", type=float, default=20.0)
    ap.add_argument("--cell", default=None, help="only require the files this cell needs (default: all cells)")
    ap.add_argument("--no-gpu", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    r = Rep()
    man = json.load(open(a.manifest))
    repo = Path(a.repo)
    b, t9, ev, sp = man["budget"], man["table9"], man["evaluation"], man["split"]

    # ---- 1. manifest arithmetic
    r.add("updates x steps x envs == total timesteps", b["num_updates"] * b["num_steps"] * b["num_envs"] == b["total_timesteps"], b)
    r.add("num_steps equals Table 9 NUM_STEPS", b["num_steps"] == t9["NUM_STEPS"])
    batch = b["num_steps"] * b["num_envs"]
    r.add("batch divisible by minibatches", batch % t9["NUM_MINIBATCHES"] == 0, f"{batch} / {t9['NUM_MINIBATCHES']} = {batch / t9['NUM_MINIBATCHES']}")
    r.add("scored checkpoints include the final update", ev["expected_eval_updates"][-1] == b["num_updates"], ev["expected_eval_updates"][-3:])
    r.add("hidden cells expect 42 robot inputs, visible 49 (PPO)",
          man["cells"]["ppo_hidden"]["expected_actor_input_dim"] == 42 and man["cells"]["ppo_visible"]["expected_actor_input_dim"] == 49)

    # ---- 2. repository
    import subprocess
    head = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    r.add("repository at pinned commit", head == man["repository"]["commit"], head)
    dirty = subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"], text=True).strip()
    r.add("repository has no tracked modifications", not dirty, dirty[:200])
    ppo_aht = repo / "assistax/baselines/ZSC/ppo_aht.py"
    r.add("repo ppo_aht.py present", ppo_aht.is_file())

    # ---- 3. driver patch applies (every anchor matches exactly once)
    import patch_driver
    try:
        patched = patch_driver.build_driver(ppo_aht.read_text())
        r.add("driver patch applies cleanly (all anchors found once)", True, f"{len(patched.splitlines())} lines")
    except AssertionError as e:
        r.add("driver patch applies cleanly (all anchors found once)", False, e)

    # ---- 4. CCAC module
    algos_needed = {man["cells"][a.cell]["algorithm"]} if a.cell else {c["algorithm"] for c in man["cells"].values()}
    if "CCAC" in algos_needed:
        ok = a.ccac and Path(a.ccac).is_file()
        r.add("ippo_ccac.py available", bool(ok), a.ccac)
        if ok:
            txt = Path(a.ccac).read_text()
            for name in ("def build_network_input", "def get_ccac_dimensions", "class CCACActorCritic", "def make_train",
                         "def make_evaluation", "class EvalInfoLogConfig", "def append_history"):
                r.add(f"ippo_ccac.py defines {name.split()[-1]}", name in txt)
            r.add("ippo_ccac.py does not append preference values itself", "Deliberately do not add the seven explicit preference values" in txt)
            for k, v in (("DEFAULT_HISTORY_LENGTH", "history_length"), ("DEFAULT_CONTEXT_DIM", "context_dim"), ("DEFAULT_CONTEXT_HIDDEN_DIM", "context_hidden_dim")):
                m = re.search(rf"{k}\s*=\s*(\d+)", txt)
                r.add(f"CCAC default {v} == manifest", bool(m) and int(m.group(1)) == man["ccac"][v], f"{m.group(1) if m else None} vs {man['ccac'][v]}")
            r.add("CCAC file sha256 recorded", True, sha(a.ccac)[:16])

    # ---- 5. instrumentation hooks exist in the repository
    wrap = (repo / "assistax/wrappers/aht.py").read_text()
    train = (repo / "assistax/wrappers/training.py").read_text()
    for key in ("speed_pref_reward", "force_pref_reward", "touch_penalty_reward", "total_pref_reward", "pref_raw_speed", "pref_raw_force"):
        r.add(f"preference term '{key}' is exposed as an env metric", key in train and key in wrap)
    r.add("partner chosen via reset_agent_index (per episode reset, not per environment)", "def reset_agent_index" in wrap and "ag_idx_re = self.reset_agent_index" in wrap)
    r.add("LoadAgentWrapper exposes _num_pref_obs", "_num_pref_obs" in wrap)
    ff = (repo / "assistax/baselines/IPPO/ippo_ff_nps.py").read_text()
    r.add("ippo_ff_nps exposes EvalInfoLogConfig.env_metrics", "env_metrics" in ff)
    r.add("PPO actor first layer is unnamed Dense_0 (validator reads it)", "nn.Dense(" in ff and 'name="actor_dense_1"' not in ff)

    # ---- 6. Hydra composes to the manifest for every cell
    import launch
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    cfgdir = str(repo / "assistax/baselines/ZSC/config")
    for cell in man["cells"]:
        for tiny in (False, True):
            ov = [o for o in launch.build_overrides(man, cell, "/tmp/x", a.zoo or "/tmp/zoo", tiny=tiny) if not o.startswith("hydra.run.dir")]
            try:
                with initialize_config_dir(config_dir=cfgdir, version_base=None):
                    c = OmegaConf.to_container(compose(config_name="ppo_aht", overrides=ov), resolve=False)
                good = all(abs(float(c[k]) - float(v)) < 1e-12 for k, v in t9.items())
                good &= c["NUM_ENVS"] == b["num_envs"] and c["NUM_SEEDS"] == b["seeds"] and c["NUM_EVAL_EPISODES"] == ev["episodes"]
                good &= bool(c["USE_CCAC"]) == (man["cells"][cell]["algorithm"] == "CCAC") and bool(c["HIDE_PREFS"]) == man["cells"][cell]["hide_preferences"]
                good &= all(c["EXTREME_SPLIT"][k] == sp[k] for k in ("num_extreme", "role", "mode", "column", "end"))
                good &= c["network"]["agent_param_sharing"] is False and c["network"]["recurrent"] is False
                good &= c["ANNEAL_LR"] is False
                r.add(f"Hydra composition {cell}{' (tiny)' if tiny else ''}", good,
                      f"updates={int(c['TOTAL_TIMESTEPS']) // c['NUM_STEPS'] // c['NUM_ENVS']}")
            except Exception as e:  # noqa: BLE001
                r.add(f"Hydra composition {cell}{' (tiny)' if tiny else ''}", False, repr(e)[:300])

    # ---- 7. zoo and partner split
    if a.zoo:
        zoo = Path(a.zoo)
        n_cfg = len(list((zoo / "config").glob("*.yaml")))
        n_par = len(list((zoo / "params").glob("*.safetensors")))
        r.add("zoo file counts", n_cfg == man["zoo"]["n_configs"] and n_par == man["zoo"]["n_params"], f"{n_cfg} configs, {n_par} params")
        try:
            import partner_split
            cfg = {k: sp[k] for k in ("num_extreme", "role", "mode", "column", "end")}
            split = partner_split.make_split(str(zoo), cfg, sp["partner_algorithms"])
            r.add("partner split sizes", split["seen"]["n"] == sp["expected_seen"] and split["heldout"]["n"] == sp["expected_heldout"],
                  f"seen={split['seen']['n']} heldout={split['heldout']['n']}")
            import pandas as pd
            idx = pd.read_csv(zoo / "index.csv").set_index("agent_uuid")
            allu = [u for v in split["seen"]["uuids"].values() for u in v]
            held = [u for v in split["heldout"]["uuids"].values() for u in v]
            pool = idx.loc[allu + held]
            seen_min = pool.loc[allu, sp["column"]].min()
            held_max = pool.loc[held, sp["column"]].max()
            r.add(f"seen partners are the {sp['num_extreme']} highest {sp['column']}", seen_min >= held_max, f"min seen {seen_min:.3f} >= max held-out {held_max:.3f}")
            r.add("no partner is both seen and held-out", not (set(allu) & set(held)))
            out = Path(a.work) / "partner_split_reference.json"
            out.write_text(json.dumps(split, indent=1))
        except Exception as e:  # noqa: BLE001
            r.add("partner split reconstruction", False, repr(e)[:300])
    else:
        r.add("zoo checks", False, "no --zoo given")

    # ---- 8. environment, GPU, disk
    import jax
    import numpy, flax, optax  # noqa: F401
    import safetensors  # noqa: F401
    r.add("imports (jax, flax, optax, safetensors, pandas)", True, f"jax {jax.__version__}")
    if not a.no_gpu:
        devs = jax.devices()
        r.add("JAX uses exactly one GPU", jax.default_backend() in ("gpu", "cuda") and len(devs) == 1, f"{jax.default_backend()} {devs}")
    free = shutil.disk_usage(a.work).free / 1e9
    r.add("free disk space", free >= a.min_free_gb, f"{free:.1f} GB free (need about {a.min_free_gb:.0f})")

    print(f"\n{len(r.rows) - len(r.failed)}/{len(r.rows)} passed, {len(r.failed)} failed")
    if a.out:
        Path(a.out).write_text(json.dumps(r.rows, indent=2))
    sys.exit(1 if r.failed else 0)


if __name__ == "__main__":
    main()
