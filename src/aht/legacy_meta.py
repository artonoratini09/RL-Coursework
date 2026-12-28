"""Rebuild hyperparameters_used.json and partner_split.json for a run that only saved weights.

Lets eval_from_weights.py re-evaluate the earlier diagnostic runs (repo-default hyperparameters,
1024 envs) without retraining. Evaluation depends on the config only through the environment,
network shape, evaluation settings and CCAC dimensions, all of which come from the manifest and
repo defaults; training hyperparameters are irrelevant here and are not claimed to match.

Run with the repository virtualenv's python.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--zoo", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--cell", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()

    import launch
    import partner_split
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    man = json.load(open(a.manifest))
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ov = [o for o in launch.build_overrides(man, a.cell, out, a.zoo) if not o.startswith("hydra.run.dir")]
    with initialize_config_dir(config_dir=str(Path(a.repo) / "assistax/baselines/ZSC/config"), version_base=None):
        cfg = OmegaConf.to_container(compose(config_name="ppo_aht", overrides=ov), resolve=True)
    cfg["_note"] = "reconstructed for re-evaluation of a legacy run; training hyperparameters here are NOT those the run used"
    (out / "hyperparameters_used.json").write_text(json.dumps(cfg, indent=2, default=str))

    sp = man["split"]
    split = partner_split.make_split(a.zoo, {k: sp[k] for k in ("num_extreme", "role", "mode", "column", "end")}, sp["partner_algorithms"])
    (out / "partner_split.json").write_text(json.dumps(split, indent=1))
    print("seen", split["seen"]["n"], "heldout", split["heldout"]["n"], "->", out)


if __name__ == "__main__":
    main()
