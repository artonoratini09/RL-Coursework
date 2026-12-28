"""Can the partner's preferences be read from CCAC's context vector?

Rolls out the FINAL checkpoint of each seed with held-out partners, rebuilds the
8-step history offline, encodes it, and fits ridge regression from the
episode-mean context to the partner's preference weights. All scores are on
partners not used for fitting. Run with the repository virtualenv (needs
AHT_SRC). On a *visible* cell the history contains the preferences, so that run
is only a positive control.
"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np

K, TARGETS = 8, ("w_speed", "w_force", "w_touch")
ALPHAS = (1e-2, 1e-1, 1, 10, 100, 1000)


def windows(x, t):
    """x: (T, E, D). History before each step in t (all >= K), oldest first, flattened."""
    w = np.stack([x[s - K:s] for s in t])                # (n, K, E, D)
    return w.transpose(0, 2, 1, 3).reshape(len(t), x.shape[1], -1)


def encode(p, z, act):
    h = act(z @ p[0][0] + p[0][1])
    return act(h @ p[1][0] + p[1][1])


def features(obs, action, mask, nets, act, stride):
    """Episode-mean features over steps K.. of the first episode only."""
    steps = np.arange(K, obs.shape[0], stride)
    total = {n: 0.0 for n in [*nets, "episode_average"]}
    count = np.zeros(obs.shape[1])
    for i in range(0, len(steps), 16):                   # small blocks keep memory low
        t = steps[i:i + 16]
        ones = np.ones((len(t), obs.shape[1], K), np.float32)
        z = np.concatenate([windows(obs, t), windows(action, t), ones], -1)
        m = mask[t][..., None]                           # (n, E, 1)
        count += m[..., 0].sum(0)
        total["episode_average"] += (z * m).sum(0)
        for n, p in nets.items():
            total[n] += (encode(p, z, act) * m).sum(0)
    ok = count > 0
    return {n: v[ok] / count[ok, None] for n, v in total.items()}, ok


def ridge(Xtr, ytr, Xte, a):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    w = np.linalg.solve(A.T @ A + a * np.eye(A.shape[1]), A.T @ (ytr - ytr.mean()))
    return B @ w + ytr.mean()


def grouped_folds(groups, n, rng):
    u = rng.permutation(np.unique(groups))
    return [np.isin(groups, part) for part in np.array_split(u, n)]


def probe(X, y, groups):
    """Out-of-fold predictions; partners never cross folds; alpha picked inside training folds."""
    rng = np.random.default_rng(0)
    pred = np.zeros_like(y)
    for test in grouped_folds(groups, 5, rng):
        tr = ~test
        inner = grouped_folds(groups[tr], 4, rng)
        err = [sum(((ridge(X[tr][~v], y[tr][~v], X[tr][v], a) - y[tr][v]) ** 2).sum() for v in inner)
               for a in ALPHAS]
        pred[test] = ridge(X[tr], y[tr], X[test], ALPHAS[int(np.argmin(err))])
    return pred


def main():
    ap = argparse.ArgumentParser()
    for f in ("repo", "weights-dir", "meta-dir", "manifest", "cell", "zoo-path", "out"):
        ap.add_argument("--" + f, required=True)
    ap.add_argument("--episodes", type=int, default=1024)
    ap.add_argument("--stride", type=int, default=4)
    a = ap.parse_args()

    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    sys.path.insert(0, os.environ["AHT_SRC"])
    sys.path.append(os.path.join(a.repo, "assistax", "baselines"))
    import jax, jax.numpy as jnp, optax, pandas as pd
    from scipy.stats import spearmanr
    from flax.training.train_state import TrainState
    from flax.traverse_util import unflatten_dict
    from safetensors.flax import load_file

    cell = json.load(open(a.manifest))["cells"][a.cell]
    assert cell["algorithm"] == "CCAC", "CCAC cells only"
    if cell["hide_preferences"]:
        from hide_prefs import hide_partner_prefs
        hide_partner_prefs()
    import IPPO.ippo_ccac as M
    from eval_from_weights import first_episode_mask

    wdir, mdir = Path(a.weights_dir), Path(a.meta_dir)
    cfg = json.load(open(mdir / "hyperparameters_used.json"))
    split = json.load(open(mdir / "partner_split.json"))
    cfg.update(NUM_EVAL_EPISODES=a.episodes, ZOO_PATH=a.zoo_path)

    flat = load_file(str(wdir / "all_params.safetensors"))
    params = unflatten_dict({tuple(k.split("/")): v for k, v in flat.items()})
    final = jax.tree.map(lambda x: x[:, -1], params)     # (seeds, agents, ...)
    n_seeds = jax.tree.leaves(final)[0].shape[0]

    algos = [al for al in split["algorithms"] if split["heldout"]["uuids"][al]]
    uuids = [u for al in algos for u in split["heldout"]["uuids"][al]]
    env, run_eval = M.make_evaluation(cfg, load_zoo={al: {"human": split["heldout"]["uuids"][al]} for al in algos})
    agents = list(env.agents)
    robot = agents.index("robot") if "robot" in agents else 0
    hl, cd, chd = M.get_ccac_dimensions(cfg)
    assert hl == K
    net = M.CCACActorCritic(config=cfg, history_length=hl, context_dim=cd, context_hidden_dim=chd)
    act = (lambda v: np.maximum(v, 0)) if cfg["network"]["activation"] == "relu" else np.tanh

    def layers(tree):
        t = tree["params"]
        return [(np.asarray(t[n]["kernel"][robot]), np.asarray(t[n]["bias"][robot]))
                for n in ("context_dense_1", "context_dense_2")]

    na, O, A = len(agents), cfg["OBS_DIM"], cfg["ACT_DIM"]
    dummy = (jnp.zeros((na, 1, O)), jnp.zeros((na, 1)), jnp.zeros((na, 1, A)),
             jnp.zeros((na, 1, K, O)), jnp.zeros((na, 1, K, A)), jnp.zeros((na, 1, K)))
    log_cfg = M.EvalInfoLogConfig(env_state=False, done=True, action=True, value=False, reward=False,
                                  log_prob=False, obs=True, info=False, avail_actions=False, env_metrics=False)
    run = jax.jit(lambda rng, ts: run_eval(rng, ts, log_cfg))
    idx = pd.read_csv(os.path.join(a.zoo_path, "index.csv")).set_index("agent_uuid")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    rows, t0 = [], time.time()
    for s in range(n_seeds):
        p = jax.tree.map(lambda x: x[s], final)
        ts = TrainState.create(apply_fn=net.apply, params=p, tx=optax.identity())
        rng = jax.random.key(1000 + s)                   # new partners for each seed
        info = run(rng, ts)
        _, st0 = jax.vmap(env.reset)(jax.random.split(jax.random.split(rng)[0], a.episodes))
        who = np.asarray([uuids[i] for i in np.asarray(st0.env_state.ag_idx["human"]).astype(int)])
        obs = np.asarray(info.obs[:, robot], np.float32)
        action = np.asarray(info.action[:, robot], np.float32)
        mask = np.asarray(first_episode_mask(info.done["__all__"]))
        np.savez(Path(a.out).with_name(f"traj_{a.cell}_seed{s}.npz"), obs=obs.astype(np.float16),
                 action=action.astype(np.float16), mask=mask.astype(bool), who=who,
                 prefs=np.asarray([[idx.loc[u, c] for c in TARGETS] for u in who], np.float32))
        untrained = net.init(jax.random.key(2000 + s), dummy)
        feats, ok = features(obs, action, mask, {"trained": layers(p), "untrained": layers(untrained)}, act, a.stride)
        who = who[ok]
        for col in TARGETS:
            y = np.asarray([idx.loc[u, col] for u in who], float)
            if y.std() < 1e-8:
                continue
            u, inv = np.unique(who, return_inverse=True)
            per_partner = np.asarray([idx.loc[v, col] for v in u], float)
            shuffled = np.random.default_rng(s).permutation(per_partner)[inv]
            for name, X, target in [("trained", feats["trained"], y), ("untrained", feats["untrained"], y),
                                    ("episode_average", feats["episode_average"], y), ("shuffled_labels", feats["trained"], shuffled)]:
                pred = probe(X, target, who)
                rows.append(dict(seed=s, target=col, predict_from=name, episodes=len(target), partners=len(u),
                                 r2=1 - ((pred - target) ** 2).sum() / ((target - target.mean()) ** 2).sum(),
                                 spearman=spearmanr(pred, target).statistic))
        print(f"seed {s} done ({time.time() - t0:.0f}s)", flush=True)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    print(df.groupby(["target", "predict_from"])[["r2", "spearman"]].agg(["mean", "std"]).round(3))


if __name__ == "__main__":
    main()
