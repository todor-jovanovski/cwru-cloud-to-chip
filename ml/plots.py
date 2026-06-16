"""Render the accuracy-vs-compression story from the experiment artifacts + metrics.csv.

Produces two figures in ml/results/plots/:

* ``accuracy_vs_sparsity.png``: the pruning knee: macro-F1 vs magnitude-pruning sparsity, with a
  second axis showing **gzipped** model size. This is where pruning's real payoff shows up: a
  dense int8 .tflite is the same 40.9 KB at every sparsity, but it gets far more compressible as
  sparsity rises (relevant for over-the-air model transfer to the phone).
* ``size_vs_accuracy.png``: the headline trade-off: every model as a point of (size KB, macro-F1),
  colored by tier, so the three deployment tiers are visible at a glance.

    python -m ml.plots
"""

from __future__ import annotations

import gzip
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ART = Path("ml/results/artifacts")
PLOTS = Path("ml/results/plots")
METRICS = Path("ml/results/metrics.csv")


def gzip_kb(path: Path) -> float:
    return len(gzip.compress(path.read_bytes(), 9)) / 1024.0


def plot_pruning_knee(df: pd.DataFrame) -> None:
    rows = []
    for _, r in df.iterrows():
        m = re.search(r"pruned(\d+)%", str(r["model"]))
        if m:
            rows.append((int(m.group(1)), float(r["macro_f1"])))
    # include the unpruned baseline int8 as the 0% point
    base = df[df["model"] == "baseline int8"]
    if not base.empty:
        rows.append((0, float(base.iloc[0]["macro_f1"])))
    if not rows:
        print("no pruning rows in metrics.csv; skipping knee plot")
        return
    rows.sort()
    spars = [s for s, _ in rows]
    f1 = [f for _, f in rows]

    # gzipped size for each sparsity (from the int8 artifacts)
    gz = []
    for s in spars:
        name = "cnn1d_baseline_int8.tflite" if s == 0 else f"cnn1d_baseline_pruned{s}_int8.tflite"
        p = ART / name
        gz.append(gzip_kb(p) if p.exists() else None)

    fig, ax1 = plt.subplots(figsize=(7, 4.5))
    ax1.plot(spars, f1, "o-", color="tab:blue", label="macro-F1 (test)")
    ax1.set_xlabel("magnitude-pruning sparsity (%)")
    ax1.set_ylabel("macro-F1 (held-out test)", color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")
    ax1.set_ylim(0.5, 1.02)
    ax1.grid(True, alpha=0.3)

    if all(g is not None for g in gz):
        ax2 = ax1.twinx()
        ax2.plot(spars, gz, "s--", color="tab:red", label="gzipped int8 size (KB)")
        ax2.set_ylabel("gzipped int8 model size (KB)", color="tab:red")
        ax2.tick_params(axis="y", labelcolor="tab:red")

    plt.title("Pruning knee: accuracy vs sparsity (and compressibility)")
    fig.tight_layout()
    out = PLOTS / "accuracy_vs_sparsity.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"wrote {out}")


def plot_size_vs_accuracy(df: pd.DataFrame) -> None:
    colors = {1: "tab:green", 2: "tab:blue", 3: "tab:red"}
    labels = {1: "Tier 1 (cloud)", 2: "Tier 2 (phone)", 3: "Tier 3 (ESP32)"}

    fig, ax = plt.subplots(figsize=(7.5, 5))
    seen = set()
    for _, r in df.iterrows():
        tier = int(r["tier"])
        ax.scatter(r["size_kb"], r["macro_f1"], color=colors.get(tier, "gray"), s=70,
                   label=labels.get(tier) if tier not in seen else None, zorder=3)
        seen.add(tier)
        ax.annotate(str(r["model"]), (r["size_kb"], r["macro_f1"]),
                    textcoords="offset points", xytext=(6, 4), fontsize=7)
    ax.set_xscale("log")
    ax.set_xlabel("model size (KB, log scale)")
    ax.set_ylabel("macro-F1 (held-out test)")
    ax.set_title("The trade-off: accuracy vs model size, by tier")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    out = PLOTS / "size_vs_accuracy.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"wrote {out}")


def main() -> int:
    PLOTS.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(METRICS)
    plot_pruning_knee(df)
    plot_size_vs_accuracy(df)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
