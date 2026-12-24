"""Manifest for the 2x2 (PPO / CCAC x preferences visible / hidden) under paper Table 9.

One definition, imported by the notebook, the pre-flight and the validator.
"""
import hashlib
import json
from pathlib import Path

REPO_URL = "https://github.com/assistive-autonomy/assistax.git"
REPO_COMMIT = "058d2f73a689dd84cb320c7c50f3bd5d58f4e172"
ZOO_URL = "https://huggingface.co/datasets/leohink/assistax-zoo/resolve/main/zoo.tar.gz"

TABLE9 = {  # Assistax paper Table 9, IPPO (FF), Scratching; PPO AHT reuses it
    "LR": 3.34e-4, "UPDATE_EPOCHS": 8, "NUM_MINIBATCHES": 16,
    "CLIP_EPS": 0.169, "ENT_COEF": 1.61e-3, "NUM_STEPS": 64,
}
BASE_OBS_DIM = 42          # robot observation without the 7 preference values (confirmed from saved weights)
PREF_DIMS = 7
CCAC_CONTEXT_DIM = 32


def expected_scored_updates(num_updates, every):
    """Update numbers (1-based) scored by the driver: n-1, n-1-every, ... -> ascending, +1."""
    return sorted(i + 1 for i in range(num_updates - 1, -1, -every))


def build_manifest(total_timesteps=16_711_680, num_envs=256, seeds=5, seed0=0,
                   eval_episodes=32, score_every=10, tiny_updates=6, tiny_score_every=2):
    num_steps = TABLE9["NUM_STEPS"]
    num_updates = total_timesteps // num_steps // num_envs
    cells = {}
    for algo in ("PPO", "CCAC"):
        for hidden in (False, True):
            name = f"{algo.lower()}_{'hidden' if hidden else 'visible'}"
            dim = BASE_OBS_DIM + (0 if hidden else PREF_DIMS) + (CCAC_CONTEXT_DIM if algo == "CCAC" else 0)
            cells[name] = {"algorithm": algo, "hide_preferences": hidden, "expected_actor_input_dim": dim}
    tiny_total = tiny_updates * num_steps * num_envs
    return {
        "schema": "aht_ccac_2x2_table9/v3",
        "experiment": "AHT_CCAC_2x2_Table9",
        "repository": {"url": REPO_URL, "commit": REPO_COMMIT},
        "zoo": {"url": ZOO_URL, "n_configs": 6300, "n_params": 6300},
        "table9": TABLE9,
        "budget": {
            "total_timesteps": total_timesteps, "num_envs": num_envs, "num_steps": num_steps,
            "num_updates": num_updates, "effective_timesteps": num_updates * num_steps * num_envs,
            "seeds": seeds, "seed0": seed0,
        },
        "evaluation": {
            "episodes": eval_episodes, "seed": seed0, "score_every_n_updates": score_every,
            "expected_eval_updates": expected_scored_updates(num_updates, score_every),
            "headline": {"primary": "final scored checkpoint", "robustness": "mean of last 3 scored checkpoints"},
            "gpu_env_capacity": 6400,
        },
        "split": {
            "num_extreme": 5, "role": "train", "mode": "single", "column": "w_speed", "end": "max",
            "partner_algorithms": ["IPPO", "MAPPO", "MASAC"],
            "expected_seen": 5, "expected_heldout": 625,
        },
        "ccac": {"history_length": 8, "context_dim": CCAC_CONTEXT_DIM, "context_hidden_dim": 64},
        "cells": cells,
        "tiny": {
            "total_timesteps": tiny_total, "num_updates": tiny_updates, "score_every_n_updates": tiny_score_every,
            "expected_eval_updates": expected_scored_updates(tiny_updates, tiny_score_every),
        },
        "paper_reference": {"timesteps": 40_000_000, "seeds": 16, "eval_episodes": 64, "num_envs": 1024},
        "scaled_down_statement": [
            "5 seeds (paper: 16)", "16.7M steps (paper: 40M)", "32 evaluation episodes (paper: 64)",
            "checkpoints scored every 10th update (measurement resolution, identical in all cells)",
            "Table 9 hyperparameters reused for CCAC, not retuned",
        ],
    }


def write_manifest(path, **kw):
    m = build_manifest(**kw)
    Path(path).write_text(json.dumps(m, indent=2))
    return m, hashlib.sha256(Path(path).read_bytes()).hexdigest()


if __name__ == "__main__":
    m = build_manifest()
    assert m["budget"]["num_updates"] == 1020, m["budget"]
    print(m["budget"], m["evaluation"]["expected_eval_updates"][:3], "...", m["evaluation"]["expected_eval_updates"][-3:])
    print({k: v["expected_actor_input_dim"] for k, v in m["cells"].items()})
