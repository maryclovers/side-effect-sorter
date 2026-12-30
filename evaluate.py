"""marks all three on the same 416 notes, writes results.json and draws the picture."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from train import score

HERE = Path(__file__).parent
answers = pd.read_csv(HERE / "answers.csv").merge(pd.read_csv(HERE / "big_model_answers.csv"), on="note")
methods = {"word pieces": "word pieces", "fine-tuned": "fine-tuned", "Claude Opus 5.6": "big model"}
result, rng = {}, np.random.default_rng(0)
for name, column in methods.items():
    right = (answers["system"] == answers[column]).to_numpy()
    again = [right[rng.integers(0, len(right), len(right))].mean() for _ in range(5000)]
    result[name] = score(answers["system"], answers[column]) | {"right": int(right.sum()), "of": len(right), "low": float(np.quantile(again, 0.025)), "high": float(np.quantile(again, 0.975))}
small, big = answers["system"] == answers["fine-tuned"], answers["system"] == answers["big model"]
result["only the big one was right"], result["only the small one was right"] = int((big & ~small).sum()), int((small & ~big).sum())
(HERE / "results.json").write_text(json.dumps(result, indent=1))
print(json.dumps(result, indent=1))

by = pd.DataFrame({n: (answers["system"] == answers[c]).groupby(answers["system"]).mean() * 100 for n, c in methods.items()})
by["notes"] = answers["system"].value_counts()
by = by.sort_values("fine-tuned")
print(by.round(0).to_string())
ink, soft, yellow = "#10302a", "#7d9a8f", "#e0a800"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "text.color": ink, "axes.labelcolor": ink, "xtick.color": ink, "ytick.color": ink})
fig, ax = plt.subplots(figsize=(8.5, 5.5))
rows = np.arange(len(by))
ax.hlines(rows, by[list(methods)].min(axis=1), by[list(methods)].max(axis=1), color="#cfdad3", linewidth=2, zorder=1)
# a little up or down, so two that got the same score do not hide each other
for (name, _), colour, marker, nudge in zip(methods.items(), [yellow, ink, soft], ["s", "o", "D"], [0, 0.17, -0.17]):
    ax.scatter(by[name], rows + nudge, color=colour, marker=marker, s=64, label=name, zorder=3)
ax.set_yticks(rows, [f"{s} ({n})" for s, n in zip(by.index, by["notes"])])
ax.set(xlabel="notes it sorted correctly, in every 100", xlim=(0, 102))
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.4, 1.1), ncol=3)
fig.tight_layout(); fig.savefig(HERE / "figures/by_system.png", dpi=160)
if __name__ == "__main__":
    wrong = answers[answers["system"] != answers["fine-tuned"]]
    wrong[["note", "system", "fine-tuned", "big model"]].to_csv(HERE / "mistakes.csv", index=False)
