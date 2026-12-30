"""Draw from the same in-memory forecasts as the score tables."""
from study import evaluate, TEST, OUT, np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

INK, SEA, RED, BG = "#172f47", "#00766c", "#bd4728", "#faf8f2"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#adbbc2", "font.size": 10})


def pair(d):
    x, t, p = d[0, TEST[1]]
    five = np.where(x[:, 0] == 5)[0]
    for i in (five[x[five, 6].argmax()], five[x[five, 3].argmax()]):
        yield x[i], t[i], p[i]


def draw(d, scores, bins):
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.6))
    fig.subplots_adjust(left=.075, right=.97, top=.73, bottom=.21, wspace=.23)
    fig.text(.05, .9, "How often did the forecast come true?", size=19, weight="bold")
    fig.text(.05, .83, "Logistic regression   /   Each circle shows one probability bin. Labels count teams.")
    for ax, name, score in zip(axes, TEST, scores):
        ax.plot([0, 1], [0, 1], "--", color="#92a3ad", lw=1)
        for r in bins:
            if r["contest"] != name or r["gap"] or r["model"] != "logistic" or not r["n"]:
                continue
            x, y = r["predicted"], r["observed"]
            color = SEA if y >= x else RED
            ax.plot([x, x], [x, y], color=color, lw=2)
            ax.scatter(x, y, s=34+r["n"]*.55, color=color, zorder=3)
            ax.annotate(str(r["n"]), (x, y), xytext=(-9, 5), textcoords="offset points",
                        ha="right", color=color, weight="bold")
        ax.set(xlim=(0, 1), ylim=(-.04, 1), xticks=np.arange(6)/5, yticks=np.arange(6)/5)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.tick_params(length=0, pad=5, labelsize=8)
        ax.set_title(name.split("-")[1].title()+"   /   "+str(score["n"]), loc="left", weight="bold")
    axes[0].set_ylabel("Share adding a solve")
    fig.text(.52, .09, "Mean forecast in bin", ha="center", weight="bold")
    fig.text(.52, .025, "Below the diagonal, fewer teams solved than forecast. Empty bins are omitted.", ha="center")
    fig.savefig(OUT/"calibration.png", dpi=175)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 3.4))
    fig.subplots_adjust(left=.04, right=.97, top=.70, bottom=.17)
    fig.text(.04, .87, "Five solves each, two very different forecasts", weight="bold", size=18)
    fig.text(.04, .78, "Shanghai   /   Both teams received 46.2% from solved count alone. Neither added a solve.")
    ax.axis("off")
    ax.set(xlim=(0, 1), ylim=(-.55, 1.5))
    for y, (row, t, p), tag in zip([1, 0], pair(d), ["A", "B"]):
        assert t == 4
        ax.text(0, y, tag, size=20, va="center", weight="bold")
        ax.text(.055, y, f"{int(row[6])} recent attempts on open problems\n{row[3]:.1f} min since last submission",
                va="center", linespacing=1.5)
        for end, color in [(1, "#dce3e1"), (p[2], SEA)]:
            ax.plot([.43, .43+.48*end], [y, y], lw=15, solid_capstyle="butt", color=color)
        ax.plot([.43+.48*p[1]]*2, [y-.23, y+.23], color=INK, lw=2)
        ax.text(.93, y, f"{p[2]:.1%}", va="center", weight="bold", size=13)
    fig.text(.04, .065, "Recent = last 30 minutes before freeze. Bars show logistic forecasts. Dark ticks mark the solved-only baseline.")
    fig.savefig(OUT/"pair.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    draw(*evaluate())
