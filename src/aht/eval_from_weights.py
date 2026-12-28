"""Evaluate saved checkpoints and keep what the original driver throws away.

A function of (weights, partner set, eval seed): it can be re-run on any run
that saved all_params.safetensors, without retraining. For every seed x scored
checkpoint x eval episode it records, for seen and held-out partners:

  * the episode return split into task / speed / force / touch preference terms
  * which partner (index and uuid) each eval episode used, and that partner's
    preference weights
  * mean end-effector speed and force, contact events, episode length

Optional --context-mode (CCAC cells only): "blank" gives the encoder an empty
history; "shuffle" gives each episode another episode's history. Comparing
against "normal" shows whether the context is actually used.

Run with the repository's virtualenv python. Needs AHT_SRC (this folder).

Known limitation: the environment resets its metrics on the terminal step, so
the preference-term sums cover every step of the episode except the last one.
return_total (from the reward) includes it, exactly like the repository's own
return computation, and the reproduction check compares against that.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")  # must precede the first jax import
import jax.numpy as jnp  # noqa: E402

METRIC_SUMS = [
    "speed_pref_reward", "force_pref_reward", "touch_penalty_reward", "total_pref_reward",
    "reward_dist", "reward_ctrl", "reward_scratching",
]


def sha256_file(path, chunk=1 << 20):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def first_episode_mask(done):
    ed = jnp.cumsum(done, axis=0, dtype=bool)
    ed = jnp.roll(ed, 1, axis=0).at[0].set(False)  # same convention as the repository
    return 1.0 - ed.astype(jnp.float32)

def summarise(info):
    mask = first_episode_mask(info.done["__all__"])
    rew = info.reward["__all__"] if "__all__" in info.reward else sum(info.reward.values())
    out = {"return_total": (rew * mask).sum(0), "episode_steps": mask.sum(0)}
    for ak, av in info.reward.items():
        if ak != "__all__":
            out[f"return_agent_{ak}"] = (av * mask).sum(0)
    m = info.env_metrics
    assert m is not None and "total_pref_reward" in m, "env metrics missing preference terms"
    for k in METRIC_SUMS:
        if k in m:
            out[k + "_sum"] = (m[k] * mask).sum(0)
    out["touch_events"] = ((m["touch_penalty_reward"] != 0) * mask).sum(0)
    n = jnp.maximum(mask.sum(0), 1.0)
    out["ee_speed_mean"] = (m["pref_raw_speed"] * mask).sum(0) / n
    out["ee_force_mean"] = (m["pref_raw_force"] * mask).sum(0) / n
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--weights-dir", required=True)
    ap.add_argument("--meta-dir", required=True, help="holds hyperparameters_used.json and partner_split.json")
    ap.add_argument("--out", required=True, help="output .npz")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--cell", required=True)
    ap.add_argument("--context-mode", default="normal", choices=["normal", "blank", "shuffle"])
    ap.add_argument("--zoo-path", default=None)
    ap.add_argument("--max-ckpts", type=int, default=0, help="keep only the last N scored checkpoints (0 = all)")
    a = ap.parse_args()

    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    sys.path.insert(0, os.environ["AHT_SRC"])
    sys.path.append(os.path.join(a.repo, "assistax", "baselines"))

    import jax
    import optax
    import pandas as pd
    from flax.training.train_state import TrainState
    from flax.traverse_util import unflatten_dict
    from safetensors.flax import load_file

    man = json.load(open(a.manifest))
    cell = man["cells"][a.cell]
    wdir, mdir = Path(a.weights_dir), Path(a.meta_dir)

    if cell["hide_preferences"]:
        from hide_prefs import hide_partner_prefs
        hide_partner_prefs()

    if cell["algorithm"] == "CCAC":
        import IPPO.ippo_ccac as M
    else:
        import IPPO.ippo_ff_nps as M
    if a.context_mode != "normal":
        assert cell["algorithm"] == "CCAC", "context modes only apply to CCAC cells"
        orig = M.build_network_input

        def patched(obs, done, avail, h_obs, h_act, h_mask):
            if a.context_mode == "blank":
                h_obs, h_act, h_mask = (jnp.zeros_like(h_obs), jnp.zeros_like(h_act), jnp.zeros_like(h_mask))
            else:  # shuffle: each episode gets the next episode's history
                h_obs, h_act, h_mask = (jnp.roll(x, 1, axis=1) for x in (h_obs, h_act, h_mask))
            return orig(obs, done, avail, h_obs, h_act, h_mask)

        M.build_network_input = patched

    cfg = json.load(open(mdir / "hyperparameters_used.json"))
    split = json.load(open(mdir / "partner_split.json"))
    E = int(man["evaluation"]["episodes"])
    cfg["NUM_EVAL_EPISODES"] = E
    if a.zoo_path:
        cfg["ZOO_PATH"] = a.zoo_path
    seed = int(man["evaluation"]["seed"])
    eval_rng = jax.random.split(jax.random.key(seed))[1]  # same derivation as the driver

    # ---- weights -> (seed x ckpt) stack
    t0 = time.time()
    flat = load_file(str(wdir / "all_params.safetensors"))
    params = unflatten_dict({tuple(k.split("/")): v for k, v in flat.items()})
    eu_path = wdir / "eval_updates.npy"
    n_upd = jax.tree.leaves(params)[0].shape[1]
    updates = np.load(eu_path) if eu_path.is_file() else np.arange(1, n_upd + 1)
    if a.max_ckpts:
        updates = updates[-a.max_ckpts:]
    sel = np.asarray(updates) - 1
    params = jax.tree.map(lambda x: x[:, sel], params)
    S, C = jax.tree.leaves(params)[0].shape[:2]
    N = S * C
    flat_params = jax.tree.map(lambda x: x.reshape((N,) + x.shape[2:]), params)
    print(f"weights: {S} seeds x {C} checkpoints (updates {updates[0]}..{updates[-1]}) in {time.time()-t0:.1f}s", flush=True)

    idx_df = pd.read_csv(os.path.join(cfg["ZOO_PATH"], "index.csv")).set_index("agent_uuid")

    log_cfg = M.EvalInfoLogConfig(
        env_state=False, done=True, action=False, value=False, reward=True,
        log_prob=False, obs=False, info=False, avail_actions=False, env_metrics=True,
    )

    results, meta_sets = {}, {}
    for set_name in ("seen", "heldout"):
        algos = [al for al in split["algorithms"] if len(split[set_name]["uuids"][al]) > 0]
        zoo_dict = {al: {"human": split[set_name]["uuids"][al]} for al in algos}
        uuids = [u for al in algos for u in split[set_name]["uuids"][al]]  # concatenation order = ag_idx order

        env, run_eval = M.make_evaluation(cfg, load_zoo=zoo_dict)
        if cell["algorithm"] == "CCAC":
            hl, cd, chd = M.get_ccac_dimensions(cfg)
            net = M.CCACActorCritic(config=cfg, history_length=hl, context_dim=cd, context_hidden_dim=chd)
        else:
            net = M.MultiActorCritic(config=cfg)

        # which partner each eval episode uses: same reset keys as run_evaluation
        rng_reset, _ = jax.random.split(eval_rng)
        _, st0 = jax.vmap(env.reset)(jax.random.split(rng_reset, E))
        pidx = np.asarray(st0.env_state.ag_idx["human"]).astype(int)
        assert pidx.min() >= 0 and pidx.max() < len(uuids), (set_name, pidx.max(), len(uuids))
        ep_uuid = [uuids[i] for i in pidx]
        for col in ("w_speed", "w_force", "w_touch"):
            if col in idx_df.columns:
                results[f"{set_name}__partner_{col}"] = np.asarray([idx_df.loc[u, col] for u in ep_uuid], dtype=np.float32)
        results[f"{set_name}__partner_idx"] = pidx
        results[f"{set_name}__partner_uuid"] = np.asarray(ep_uuid)

        first = jax.tree.map(lambda x: x[0], flat_params)
        ts0 = TrainState.create(apply_fn=net.apply, params=first, tx=optax.identity())
        ts = ts0.replace(step=jnp.zeros((N,), jnp.int32), params=flat_params)

        vf = jax.jit(jax.vmap(lambda rng, t: summarise(run_eval(rng, t, log_cfg)), in_axes=(None, 0)))
        cap = int(cfg.get("GPU_ENV_CAPACITY", 6400))
        n_chunks = max(1, math.ceil(E * N / cap))
        chunks = []
        t1 = time.time()
        for b in np.array_split(np.arange(N), n_chunks):
            sub = jax.tree.map(lambda x: x[b[0]:b[-1] + 1], ts)
            chunks.append(jax.device_get(vf(eval_rng, sub)))
            print(f"  [{set_name}] chunk {len(chunks)}/{n_chunks} done ({time.time()-t1:.0f}s)", flush=True)
        for k in chunks[0]:
            arr = np.concatenate([c[k] for c in chunks], axis=0)  # (N, E)
            results[f"{set_name}__{k}"] = arr.reshape((S, C, E))

        # reproduction check against the repository's own scoring
        ref_file = wdir / ("train_returns.npy" if set_name == "seen" else "test_returns.npy")
        chk = {"reference_file": str(ref_file), "available": ref_file.is_file()}
        if ref_file.is_file() and a.context_mode == "normal":
            ref = np.load(ref_file)
            mine = results[f"{set_name}__return_total"].mean(-1)
            if ref.shape[0] == S and ref.shape[1] >= C:
                ref = ref[:, -C:]
                chk.update(max_abs_diff=float(np.abs(mine - ref).max()),
                           mean_rel_diff=float(np.mean(np.abs(mine - ref) / np.maximum(np.abs(ref), 1e-6))))
            else:
                chk.update(shape_mismatch=[list(ref.shape), [S, C]])
        meta_sets[set_name] = {"n_partners_in_pool": len(uuids), "algorithms": algos, "repro_check": chk}

    results["updates"] = np.asarray(updates)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **results)
    meta = {
        "cell": a.cell, "context_mode": a.context_mode, "eval_seed": seed, "episodes": E,
        "seeds": int(S), "n_ckpts": int(C), "updates": [int(u) for u in updates],
        "weights_file": str(wdir / "all_params.safetensors"),
        "weights_sha256": sha256_file(wdir / "all_params.safetensors"),
        "jax": jax.__version__, "devices": [str(d) for d in jax.devices()],
        "elapsed_seconds": time.time() - t0, "sets": meta_sets,
        "note": "preference-term sums exclude the terminal step (env resets metrics on done)",
    }
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    print("saved", out, f"({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
