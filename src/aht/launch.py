"""Command construction and logged execution. Stdlib only, so it runs in the notebook's own Python."""
import os
import subprocess
import time
from pathlib import Path


def build_overrides(man, cell, run_dir, zoo_dir, tiny=False, total_timesteps=None):
    """Hydra overrides for one cell. Every value comes from the manifest."""
    b, t9, sp, ev = man["budget"], man["table9"], man["split"], man["evaluation"]
    cc = man["cells"][cell]
    plan = man["tiny"] if tiny else b
    total = int(total_timesteps or plan["total_timesteps"])
    score_every = man["tiny"]["score_every_n_updates"] if tiny else ev["score_every_n_updates"]
    ov = [
        f"hydra.run.dir={run_dir}",
        f"ZOO_PATH={zoo_dir}",
        f"TOTAL_TIMESTEPS={total}",
        f"NUM_ENVS={b['num_envs']}",
        f"NUM_SEEDS={b['seeds']}",
        f"SEED={b['seed0']}",
        f"NUM_EVAL_EPISODES={ev['episodes']}",
        "DEVICE=0",
        "WANDB_MODE=disabled",
        "SAVE_MUJOCO_TRAJECTORIES=False", "SAVE_HTML_RENDER=False", "RENDER_VIDEOS=False",
        "COLLECT_PARTNER_DATA=False",
        f"GPU_ENV_CAPACITY={ev['gpu_env_capacity']}",
        f"EXTREME_SPLIT.num_extreme={sp['num_extreme']}", f"EXTREME_SPLIT.role={sp['role']}",
        f"EXTREME_SPLIT.mode={sp['mode']}", f"EXTREME_SPLIT.column={sp['column']}",
        f"EXTREME_SPLIT.end={sp['end']}",
        f"+USE_CCAC={cc['algorithm'] == 'CCAC'}",
        f"+HIDE_PREFS={bool(cc['hide_preferences'])}",
        f"+SCORE_EVERY_N_UPDATES={score_every}",
    ]
    for k, v in t9.items():
        ov.append(f"{k}={v}")
    return ov


def build_env(aht_src, gpu_id="0"):
    return {
        **os.environ,
        "AHT_SRC": str(aht_src),
        "CUDA_VISIBLE_DEVICES": str(gpu_id),
        "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
        "WANDB_MODE": "disabled",
        "PYTHONUNBUFFERED": "1",
    }


def gpu_sample():
    r = subprocess.run(
        ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True, text=True)
    try:
        u, m, t = [float(x) for x in r.stdout.strip().splitlines()[0].split(",")]
        return u, m, t
    except Exception:  # noqa: BLE001
        return None


def run_logged(cmd, env, log_path, limit_min, label, cwd, poll=20, report_every=300):
    """Run a command, tee to a log, sample GPU memory, kill on the time limit. Returns a result dict."""
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    start, last = time.time(), 0.0
    peak, utils, timed_out = 0.0, [], False
    with open(log_path, "w") as log:
        p = subprocess.Popen([str(c) for c in cmd], cwd=str(cwd), env=env, stdout=log, stderr=subprocess.STDOUT)
        while p.poll() is None:
            time.sleep(poll)
            s = gpu_sample()
            if s:
                utils.append(s[0])
                peak = max(peak, s[1])
            mins = (time.time() - start) / 60
            if time.time() - last > report_every:
                print(f"[{label}] {mins:6.1f} min | GPU util {s[0] if s else '?'}% | mem {s[1] if s else '?'} MB", flush=True)
                last = time.time()
            if mins >= limit_min:
                p.kill()
                p.wait()
                timed_out = True
                break
    res = {"label": label, "returncode": p.returncode, "timed_out": timed_out,
           "elapsed_min": (time.time() - start) / 60, "peak_mem_mb": peak,
           "mean_gpu_util": (sum(utils) / len(utils)) if utils else None, "log": str(log_path)}
    if timed_out or p.returncode != 0:
        print(Path(log_path).read_text(errors="replace")[-5000:])
        raise RuntimeError(f"{label} failed (timed_out={timed_out}, rc={p.returncode}). Log: {log_path}")
    return res
