"""plots.py -- the figures and tables of the report, from times.csv.
    python3 scripts/plots.py times.csv
Writes figures/*.pdf and figures/*.png and prints the tables.
The main results are those of job MAIN (one rome node, tiles 256x1024).
"""
import sys
import os
import pandas as pd
import matplotlib.pyplot as plt

MAIN = 2823915      # all measurements, one node, tiles 256x1024
TILES = 2823510     # the tile experiment, one node
EXTRA = 2825014     # compute alone without the thread; tiles on large d

PART_COLOR = {1: "#257de0", 2: "#f47230", 3: "#00b894"}   # parts 1, 2, 3
ONE_CORE = "#6a4ce2"                                      # 128 x 1 runs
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
main = t[t["job"] == MAIN]
both = main[main["mode"] == "both"].drop_duplicates(["data", "part", "p", "thread"])


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"figures/{name}.pdf")
    fig.savefig(f"figures/{name}.png", dpi=200)
    plt.close(fig)
    print(f"wrote figures/{name}.pdf")


def one(rows):
    """the time of the single run that rows selects"""
    return rows["total"].iloc[0]


# ---- 1. scaling on the personal set, p = 8 .. 64, 2 cores each
s = both[(both["data"] == "personal") & (both["thread"] == 1)]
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

tab = s.pivot(index="p", columns="part", values="total")
print("\nscaling, personal (s):")
print(tab.to_string())
print("Part 1 / Part 2:")
print((tab[1] / tab[2]).round(2).to_string())

# ---- 2. the data sets: parts 1-3 at 64 x 2, part 3 at 128 x 1, and FAISS
sets = ["mnist", "personal", "sift1m", "gist1m"]
fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.4))
for ax, data in zip(axes, sets):
    r = both[both["data"] == data]
    bars = []
    for part in (1, 2, 3):
        v = r[(r["part"] == part) & (r["p"] == 64)]["total"]
        if len(v):
            bars.append((f"P{part}", v.iloc[0], PART_COLOR[part]))
    v = r[(r["part"] == 3) & (r["p"] == 128)]["total"]
    if len(v):
        bars.append(("P3\n128x1", v.iloc[0], ONE_CORE))
    for x, (name, value, color) in enumerate(bars):
        ax.bar(x, value, width=0.7, color=color)
        ax.text(x, value, f"{value:.3g}", ha="center", va="bottom", fontsize=7, color=TEXT)
    title = data
    if data in FAISS:
        ax.axhline(FAISS[data], color=GRAY, linestyle="--", linewidth=1)
        title = f"{data}  (- - FAISS {FAISS[data]:g} s)"
    ax.set_title(title, fontsize=8, color=TEXT)
    ax.set_xticks(range(len(bars)))
    ax.set_xticklabels([b[0] for b in bars], fontsize=7)
    ax.set_xlim(-0.6, len(bars) - 0.4)
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("time (s)")
save(fig, "datasets")

# ---- 3. part 1 on personal, 128 cores: hidden communication, the thread, 128 x 1
p1 = t[(t["data"] == "personal") & (t["part"] == 1) & (t["p"] >= 64)]
m1 = p1[p1["job"] == MAIN]
rows = [
    ("computation only, thread on", m1[m1["mode"] == "compute"]),
    ("computation only, thread off", p1[(p1["job"] == EXTRA) & (p1["mode"] == "compute")]),
    ("communication only", m1[m1["mode"] == "comm"]),
    ("both, 64 x 2, thread on", m1[(m1["mode"] == "both") & (m1["p"] == 64) & (m1["thread"] == 1)]),
    ("both, 64 x 2, thread off", m1[(m1["mode"] == "both") & (m1["p"] == 64) & (m1["thread"] == 0)]),
    ("both, 128 x 1, thread off", m1[(m1["mode"] == "both") & (m1["p"] == 128)]),
]
rows = [(n, one(r)) for n, r in rows if len(r)]       # the extra run may not exist yet
fig, ax = plt.subplots(figsize=(3.6, 2.2))
y = list(range(len(rows)))[::-1]
colors = [ONE_CORE if "128" in n else PART_COLOR[1] for n, _ in rows]
ax.barh(y, [v for _, v in rows], height=0.6, color=colors)
for yi, (_, v) in zip(y, rows):
    ax.text(v + 0.4, yi, f"{v:.2f}", va="center", fontsize=7, color=TEXT)
ax.set_yticks(y)
ax.set_yticklabels([n for n, _ in rows])
ax.set_xlabel("time (s), Part 1, personal")
ax.set_xlim(0, max(v for _, v in rows) * 1.15)
ax.set_xticks([0, 10, 20, 30])
ax.grid(axis="y", visible=False)
save(fig, "part1-hiding")

print("\nPart 1, personal, 128 cores (s):")
for n, v in rows:
    print(f"  {n:30s} {v:8.3f}")

# ---- 4. the tile experiment: part 1 on personal, one node
tl = t[t["job"] == TILES]
sizes = ["512x2048", "256x1024", "128x512"]
mbytes = {"512x2048": 8, "256x1024": 2, "128x512": 0.5}
fig, ax = plt.subplots(figsize=(3.4, 2.4))
w = 0.38
for i, size in enumerate(sizes):
    r = tl[(tl["tiles"] == size) & (tl["part"] == 1)]
    a = one(r[r["p"] == 64])
    b = one(r[r["p"] == 128])
    ax.bar(i - w / 2 - 0.01, a, width=w, color=PART_COLOR[1], label="64 x 2, thread on" if i == 0 else None)
    ax.bar(i + w / 2 + 0.01, b, width=w, color=ONE_CORE, label="128 x 1, thread off" if i == 0 else None)
    ax.text(i - w / 2 - 0.01, a, f"{a:.1f}", ha="center", va="bottom", fontsize=7, color=TEXT)
    ax.text(i + w / 2 + 0.01, b, f"{b:.1f}", ha="center", va="bottom", fontsize=7, color=TEXT)
ax.set_xticks(range(len(sizes)))
ax.set_xticklabels([f"{s}\n({mbytes[s]:g} MB)" for s in sizes])
ax.set_xlabel("tile TQ x TC (work array G)")
ax.set_ylabel("time (s), Part 1, personal")
ax.grid(axis="x", visible=False)
ax.legend(loc="upper right")
save(fig, "tiles")

# ---- 5. variance of part 3 on personal, 64 x 2, in the main job
v = main[(main["data"] == "personal") & (main["part"] == 3) & (main["p"] == 64)]["total"]
print(f"\nPart 3, personal, 64 x 2, {len(v)} runs: min {v.min():.3f}  "
      f"median {v.median():.3f}  max {v.max():.3f}  "
      f"spread {(v.max() - v.min()) / v.median() * 100:.1f}%")

# ---- 6. the extra job: large d, 8 MB against 2 MB tiles
ex = t[(t["job"] == EXTRA) & (t["part"] == 3)]
if len(ex):
    print("\nPart 3, 64 x 2, thread on, one node (s):")
    print(ex.pivot(index="data", columns="tiles", values="total").to_string())