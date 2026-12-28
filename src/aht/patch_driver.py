"""Build the patched training driver from the repository's ppo_aht.py.

Every edit is an anchored string replacement that must match exactly once, so a
different repository version fails loudly instead of producing a silently
different driver. The repository file itself is never modified.

Edits (all additive except the two evaluation-memory replacements and the early
return, which are the same ones used in the earlier runs):
  1. import hide_prefs (from $AHT_SRC) and add concat_on_host
  2. USE_CCAC / HIDE_PREFS switches (Hydra: +USE_CCAC=..., +HIDE_PREFS=...)
  3. write hyperparameters_used.json (fully resolved config)
  4. write partner_split.json (ordered uuids per algorithm, seen and held-out)
  5. time the training scan -> train_timing.json
  6. save final_params / all_params, subsample checkpoints by SCORE_EVERY_N_UPDATES
  7. keep evaluation outputs on the host, save train_returns early
  8. stop after test_returns.npy (no rendering / wandb upload), write RUN_COMPLETE
"""
import sys
from pathlib import Path

MARK = "# ================================ MAIN AHT TRAINING"


def _once(text, anchor):
    n = text.count(anchor)
    assert n == 1, f"anchor must match exactly once (found {n}): {anchor!r}"


def _insert_before(text, anchor, block):
    _once(text, anchor)
    return text.replace(anchor, block + anchor)


def _insert_after(text, anchor, block):
    _once(text, anchor)
    return text.replace(anchor, anchor + block)


def _replace(text, old, new):
    _once(text, old)
    return text.replace(old, new)


HEADER = '''import sys as _sys
_sys.path.insert(0, os.environ["AHT_SRC"])
from hide_prefs import hide_partner_prefs


def concat_on_host(chunks):
    import numpy as np
    return jax.tree.map(lambda *x: np.concatenate(x, axis=0), *chunks)


'''

SWITCHES = '''    if config.get("HIDE_PREFS", False):
        hide_partner_prefs()
    if config.get("USE_CCAC", False):
        from IPPO.ippo_ccac import make_train, make_evaluation, EvalInfoLogConfig, batchify, unbatchify, RunnerState
        print("Using: CCAC")

'''

CONFIG_DUMP = '''    import json as _json
    with open("hyperparameters_used.json", "w") as _f:
        _json.dump(config, _f, indent=2, default=str)
'''

PARTNER_SPLIT = '''        import json as _json, hashlib as _hl
        with open(os.path.join(config["ZOO_PATH"], "index.csv"), "rb") as _f:
            _index_sha = _hl.sha256(_f.read()).hexdigest()
        _split = {
            "index_csv_sha256": _index_sha,
            "algorithms": list(partner_dict.keys()),
            "seen": {"n": int(len(train_partners)),
                     "uuids": {a: [str(u) for u in train_set[a].agent_uuid] for a in partner_dict}},
            "heldout": {"n": int(len(test_partners)),
                        "uuids": {a: [str(u) for u in test_set[a].agent_uuid] for a in partner_dict}},
        }
        with open("partner_split.json", "w") as _f:
            _json.dump(_split, _f, indent=1)
'''

TIMING_START = '        _t_train0 = time.time()\n'

TIMING_END = '''        jax.block_until_ready(out)
        import json as _json
        with open("train_timing.json", "w") as _f:
            _json.dump({"train_seconds_incl_compile": time.time() - _t_train0,
                        "num_updates": int(config["TOTAL_TIMESTEPS"] // config["NUM_STEPS"] // config["NUM_ENVS"]),
                        "num_seeds": int(config["NUM_SEEDS"]),
                        "train_state_bytes": int(sum(x.nbytes for x in jax.tree.leaves(out["metrics"]["train_state"])))}, _f)
'''

SAVE_PARAMS = '''        safetensors.flax.save_file(flatten_dict(final_train_state.params, sep="/"), "final_params.safetensors")
        safetensors.flax.save_file(flatten_dict(all_train_states.params, sep="/"), "all_params.safetensors")
        _n_updates = jax.tree.leaves(all_train_states.params)[0].shape[1]
        _score_every = int(config.get("SCORE_EVERY_N_UPDATES", 10))
        _idx = jnp.arange(_n_updates - 1, -1, -_score_every)[::-1]
        jnp.save("eval_updates.npy", _idx + 1)
        all_train_states = jax.tree.map(lambda x: x[:, _idx], all_train_states)
'''

EARLY_SAVE = '''        jnp.save("train_returns.npy", _compute_episode_returns(evals_train)["__all__"].mean(axis=-1))
'''

FINISH = '''        print(f"Seen: {float(train_mean_episode_returns.mean()):.2f} | Held-out: {float(test_mean_episode_returns.mean()):.2f}")
        with open("RUN_COMPLETE.txt", "w") as _f:
            _f.write("complete\\n")
        return
'''


def build_driver(repo_text: str) -> str:
    d = repo_text
    d = _insert_before(d, MARK, HEADER)
    d = _insert_before(d, "    # ===== WANDB INIT =====", SWITCHES)
    d = _insert_after(d, "    config = OmegaConf.to_container(config, resolve=True)\n", CONFIG_DUMP)
    d = _insert_before(
        d,
        '        print(f"Training against {sum(len(train_set[algo]) for algo in train_set)} diverse partners")',
        PARTNER_SPLIT,
    )
    d = _insert_after(d, "        # Execute AHT training\n", TIMING_START)
    d = _insert_before(d, "        # ===== SAVE TRAINING RESULTS =====\n", TIMING_END)
    d = _insert_after(
        d,
        "        upload_model_parameters_to_wandb(all_train_states, final_train_state, config, env, run)\n",
        SAVE_PARAMS,
    )
    for name in ("train", "test"):
        d = _replace(d, f"evals_{name} = _concat_tree([", f"evals_{name} = concat_on_host([")
        d = _replace(
            d,
            f"eval_{name}_vmap(eval_rng, ts, eval_log_config)",
            f"jax.device_get(eval_{name}_vmap(eval_rng, ts, eval_log_config))",
        )
    d = _insert_before(d, "        # Evaluate against test partners", EARLY_SAVE)
    d = _insert_after(d, '        jnp.save("test_returns.npy", test_mean_episode_returns)\n', FINISH)
    compile(d, "ppo_aht_patched.py", "exec")  # syntax check
    return d


if __name__ == "__main__":
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    dst.write_text(build_driver(src.read_text()))
    print("patched driver written:", dst)
