# Copied from full-pipeline.ipynb. Not standalone: needs `found` (cell name -> run folder) from the assemble cell.
import tarfile, yaml
import numpy as np, pandas as pd
from scipy import stats
from huggingface_hub import hf_hub_download

path_zoo = hf_hub_download("leohink/assistax-zoo", "zoo.tar.gz", repo_type="dataset")
ranges = {}
with tarfile.open(path_zoo, "r:gz") as tf:
    for m in tf:
        parts = m.name.split("/")
        if len(parts) >= 2 and parts[-2] == "config" and parts[-1].endswith(".yaml"):
            cfg = yaml.safe_load(tf.extractfile(m).read())
            pref = (cfg.get("ENV_KWARGS") or {}).get("preference_rewards") or {}
            pr = pref.get("preference_ranges")
            if pr:
                ranges[parts[-1][:-5]] = dict(
                    speed_range_min=float(pr["speed_range"][0]), speed_range_max=float(pr["speed_range"][1]),
                    force_range_min=float(pr["force_range"][0]), force_range_max=float(pr["force_range"][1]))
idx = pd.DataFrame.from_dict(ranges, orient="index")
print(len(idx), "partners with ranges")
print(idx.describe().round(3))
idx.to_csv(WORK / "zoo_index.csv")

def ci(x):
    x = np.asarray(x, float)
    h = stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / len(x) ** .5
    return f"{x.mean():.3f} [{x.mean()-h:.3f}, {x.mean()+h:.3f}]"

rows = []
for cell, path in found.items():
    bd = np.load(path / "pref_breakdown.npz")
    p = idx.loc[bd["heldout__partner_uuid"].astype(str).ravel()]
    for q in ("speed", "force"):
        v = bd[f"heldout__ee_{q}_mean"][:, -3:].mean(1)      # seeds x episodes
        assert v.shape[1] == len(p)
        lo, hi = p[f"{q}_range_min"].to_numpy(), p[f"{q}_range_max"].to_numpy()
        mid = (lo + hi) / 2
        rows.append(dict(cell=cell, what=q,
                         slope=ci([np.polyfit(mid, x, 1)[0] for x in v]),
                         corr=ci([np.corrcoef(mid, x)[0, 1] for x in v]),
                         share_in_range=ci(((v >= lo) & (v <= hi)).mean(1))))
adapt = pd.DataFrame(rows).sort_values(["what", "cell"])
print(adapt.to_string(index=False))
adapt.to_csv(WORK / "adaptation.csv", index=False)
