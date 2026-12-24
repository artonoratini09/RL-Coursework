"""Write the reproducible run record for one finished run folder.

Stdlib only. Records versions, hashes of every output, GPU, timing. validate_run.py reads this.
"""
import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def sha(p, chunk=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--cell", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--driver", required=True)
    ap.add_argument("--ccac", default=None)
    ap.add_argument("--log", required=True)
    ap.add_argument("--versions", required=True, help="the VERSIONS line printed by the environment probe")
    ap.add_argument("--result-json", default=None, help="json from launch.run_logged (elapsed, peak memory)")
    ap.add_argument("--tiny", action="store_true")
    a = ap.parse_args()

    d = Path(a.run_dir)
    man = json.load(open(a.manifest))
    timing = json.load(open(d / "train_timing.json"))
    res = json.load(open(a.result_json)) if a.result_json else {}
    n_upd = timing["num_updates"]
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    (d / "nvidia_smi.txt").write_text(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
    (d / "training.log").write_text(Path(a.log).read_text(errors="replace"))
    (d / "ppo_aht_patched.py").write_text(Path(a.driver).read_text())

    repo = Path(a.repo)
    git = lambda *c: subprocess.check_output(["git", "-C", str(repo), *c], text=True).strip()  # noqa: E731
    cfg = json.load(open(d / "hyperparameters_used.json"))
    note = f"""# Run note: {a.cell}{' (tiny pre-flight run, NOT a result)' if a.tiny else ''}

- Cell: {a.cell} ({man['cells'][a.cell]['algorithm']}, preferences {'hidden' if man['cells'][a.cell]['hide_preferences'] else 'visible'} to the robot)
- Table 9: {man['table9']}
- Budget: {timing['num_updates']} updates x {man['budget']['num_steps']} steps x {man['budget']['num_envs']} envs, {man['budget']['seeds']} seeds
- Partner split: {man['split']['num_extreme']} highest {man['split']['column']} partners seen, remaining {man['split']['expected_heldout']} held out
- Evaluation: {man['evaluation']['episodes']} episodes per checkpoint, scored every {cfg.get('SCORE_EVERY_N_UPDATES')} updates, eval seed {man['evaluation']['seed']}
- Scaled down relative to the paper: {'; '.join(man['scaled_down_statement'])}
- Training time incl. compile: {timing['train_seconds_incl_compile'] / 60:.1f} min
"""
    (d / "run_note.md").write_text(note)

    outputs = sorted(p for p in d.iterdir() if p.is_file() and p.name != "run_record.json")
    record = {
        "run_id": f"{a.cell}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}",
        "cell": a.cell, "tiny": bool(a.tiny),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seeds": list(range(man["budget"]["seed0"], man["budget"]["seed0"] + man["budget"]["seeds"])),
        "git_commit": git("rev-parse", "HEAD"),
        "manifest_sha256": sha(a.manifest),
        "config_sha256": sha(d / "hyperparameters_used.json"),
        "repo_script_sha256": sha(repo / "assistax/baselines/ZSC/ppo_aht.py"),
        "driver_sha256": sha(a.driver),
        "ccac_sha256": sha(a.ccac) if (a.ccac and Path(a.ccac).is_file() and man["cells"][a.cell]["algorithm"] == "CCAC") else None,
        "uv_lock_sha256": sha(repo / "uv.lock") if (repo / "uv.lock").is_file() else None,
        "versions": a.versions,
        "gpu_model": gpu,
        "seconds_per_update": timing["train_seconds_incl_compile"] / n_upd,
        "train_seconds_incl_compile": timing["train_seconds_incl_compile"],
        "train_state_bytes": timing.get("train_state_bytes"),
        "peak_gpu_mem_mb": res.get("peak_mem_mb"),
        "mean_gpu_util": res.get("mean_gpu_util"),
        "wall_minutes": res.get("elapsed_min"),
        "output_sha256": {p.name: sha(p) for p in outputs},
    }
    (d / "run_record.json").write_text(json.dumps(record, indent=2))
    print("run record written:", d / "run_record.json")


if __name__ == "__main__":
    main()
