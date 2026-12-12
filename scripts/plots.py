"""plots.py -- the figures and tables of the report, from times.csv.
    python3 scripts/plots.py times.csv
Writes figures/*.pdf and figures/*.png and prints the tables.
"""
import sys
import os
import pandas as pd
import matplotlib.pyplot as plt

PART_COLOR = {1: "#257de0", 2: "#f47230", 3: "#00b894"}   # parts 1, 2, 3
GRAY = "#8a8a8a"
TEXT = "#191919"
FAISS = {"mnist": 1.9, "sift1m": 171, "gist1m": 381}      # 128 processes, float

plt.rcParams.update({
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": GRAY,
    "axes.labelcolor": TEXT,
    "xtick.color": GRAY,
    "ytick.color": GRAY,
    "axes.grid": True,
    "grid.color": "#e6e6e6",
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "legend.frameon": False,
})

csv = sys.argv[1] if len(sys.argv) > 1 else "times.csv"
t = pd.read_csv(csv)
os.makedirs("figures", exist_ok=True)

# the first run of each configuration (part 3 on personal was run 6 times)
main = t[t["mode"] == "both"].drop_duplicates(["data", "part", "p", "thread"])


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"figures/{name}.pdf")
    fig.savefig(f"figures/{name}.png", dpi=200)
    plt.close(fig)
    print(f"wrote figures/{name}.pdf")


# ---- 1. scaling on the personal set, p = 8 .. 64
s = main[(main["data"] == "personal") & (main["thread"] == 1)]
fig, ax = plt.subplots(figsize=(3.4, 2.6))
for part in (1, 2, 3):
    r = s[s["part"] == part].sort_values("p")
    ax.plot(r["p"], r["total"], marker="o", markersize=5, linewidth=2,
            color=PART_COLOR[part], label=f"Part {part}")
r1 = s[s["part"] == 1].sort_values("p")
ideal = r1["total"].iloc[0] * r1["p"].iloc[0] / r1["p"]
ax.plot(r1["p"], ideal, linestyle="--", linewidth=1, color=GRAY, label="ideal (Part 1)")
ax.set_xscale("log", base=2)
ax.set_yscale("log")
ax.set_yticks([20, 40, 80, 160])
ax.set_yticklabels(["20", "40", "80", "160"])
ax.minorticks_off()
ax.set_xticks([8, 16, 32, 64])
ax.set_xticklabels(["8", "16", "32", "64"])
ax.set_xlabel("MPI processes p (2 cores each)")
ax.set_ylabel("time (s)")
ax.legend(loc="upper right")
save(fig, "scaling")

print("\nscaling, personal (s):")
print(s.pivot(index="p", columns="part", values="total").to_string())
print("Part 1 / Part 2:")
tab = s.pivot(index="p", columns="part", values="total")
print((tab[1] / tab[2]).round(2).to_string())

# ---- 2. the data sets at 64 x 2, against FAISS: one panel per set
sets = ["mnist", "personal", "sift1m", "gist1m"]
fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.3))
for ax, data in zip(axes, sets):
    r = main[(main["data"] == data) & (main["p"] == 64) & (main["thread"] == 1)]
    for part in (1, 2, 3):
        v = r[r["part"] == part]["total"]
        if len(v):
            ax.bar(part, v.iloc[0], width=0.7, color=PART_COLOR[part])
            ax.text(part, v.iloc[0], f"{v.iloc[0]:.3g}", ha="center",
                    va="bottom", fontsize=7, color=TEXT)
    title = data
    if data in FAISS:
        ax.axhline(FAISS[data], color=GRAY, linestyle="--", linewidth=1)
        title = f"{data}  (- - FAISS {FAISS[data]:g} s)"
    ax.set_title(title, fontsize=8, color=TEXT)
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(["P1", "P2", "P3"])
    ax.set_xlim(0.4, 3.6)
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("time (s), 64 x 2 cores")
save(fig, "datasets")

# ---- 3. part 1 on personal: what is hidden, thread on/off, 128 x 1
p1 = t[(t["data"] == "personal") & (t["part"] == 1) & (t["p"] >= 64)]
rows = [
    ("computation only, 64 x 2", (p1["mode"] == "compute")),
    ("communication only, 64 x 2", (p1["mode"] == "comm")),
    ("both, 64 x 2, thread on", (p1["mode"] == "both") & (p1["p"] == 64) & (p1["thread"] == 1)),
    ("both, 64 x 2, thread off", (p1["mode"] == "both") & (p1["p"] == 64) & (p1["thread"] == 0)),
    ("both, 128 x 1, thread off", (p1["mode"] == "both") & (p1["p"] == 128)),
]
names = [n for n, _ in rows]
vals = [p1[m]["total"].iloc[0] for _, m in rows]
fig, ax = plt.subplots(figsize=(3.6, 2.0))
y = range(len(names))[::-1]
ax.barh(list(y), vals, height=0.6, color=PART_COLOR[1])
for yi, v in zip(y, vals):
    ax.text(v + 0.4, yi, f"{v:.2f}", va="center", fontsize=7, color=TEXT)
ax.set_yticks(list(y))
ax.set_yticklabels(names)
ax.set_xlabel("time (s), Part 1, personal")
ax.set_xlim(0, max(vals) * 1.15)
ax.set_xticks([0, 10, 20, 30])
ax.grid(axis="y", visible=False)
save(fig, "part1-hiding")

print("\nPart 1, personal, 128 cores (s):")
for n, v in zip(names, vals):
    print(f"  {n:30s} {v:8.3f}")

# ---- 4. variance of part 3 on personal (all runs)
v = t[(t["data"] == "personal") & (t["part"] == 3) & (t["p"] == 64)]["total"]
print(f"\nPart 3, personal, 64 x 2, {len(v)} runs: min {v.min():.3f}  "
      f"median {v.median():.3f}  max {v.max():.3f}  "
      f"spread {(v.max() - v.min()) / v.median() * 100:.1f}%")