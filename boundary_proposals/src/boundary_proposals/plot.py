"""Label-free plot of the dense RBF-MMD field with retained NMS candidates. Optional:
needs matplotlib, imported only when called."""
import numpy as np

TOP_LABELLED = 10


def plot_scores(path, case, bt, s, peaks, duration):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(16, 4.5), constrained_layout=True)
    ax.plot(bt, s, color="#3b6ea5", lw=1.1, label="RBF-MMD (16 s | 16 s)")
    pk = np.asarray(peaks, int)
    ax.scatter(bt[pk], s[pk], s=22, color="#d1495b", zorder=3,
               label=f"NMS candidates (all {len(pk)}, 8 s)")
    for rank, i in enumerate(pk[:TOP_LABELLED], 1):
        ax.axvline(bt[i], color="#d1495b", lw=0.6, alpha=0.5, zorder=1)
        ax.annotate(str(rank), (bt[i], s[i]), xytext=(0, 5), textcoords="offset points",
                    ha="center", fontsize=8, color="#7a1f2b")
    ax.set_xlim(0, duration)
    ax.set_xlabel("processed-video time (s)")
    ax.set_ylabel("RBF-MMD")
    ax.set_title(f"{case}: candidate boundaries (top {TOP_LABELLED} ranks labelled; no ground truth)")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=8)
    fig.savefig(path, dpi=130)
    plt.close(fig)
