"""
Grafica el frente de Pareto EXACTO y el del SSA por separado (mismos ejes) y
calcula RNI, HV y GD del SSA respecto del frente exacto.

Uso:  python comparar_frentes.py <carpeta con frente_exacto.csv y frente_ssa.csv>
Salida: <carpeta>/fig_frentes.pdf, <carpeta>/fig_frentes.png, <carpeta>/metricas.csv

Los CSV los generan epsilon_constraint_gurobi.py (frente_exacto.csv y
frente_ssa.csv) y ssa_tfp.py (frente_ssa.csv). Columnas: obj1, f2, solucion.
"""
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import ssa_tfp as S

DIR = sys.argv[1] if len(sys.argv) > 1 else "."

# Paleta categorica validada (azul = exacto, naranja = SSA) y tintas de texto
C_EXACT, C_SSA = "#2a78d6", "#eb6834"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def read(path):
    with open(path) as fh:
        rows = [(float(r["obj1"]), float(r["f2"])) for r in csv.DictReader(fh)]
    return sorted(rows)


exact = read(os.path.join(DIR, "frente_exacto.csv"))
ssa = read(os.path.join(DIR, "frente_ssa.csv"))


def same(a, b, tol=1e-4):
    return abs(a[0] - b[0]) < tol and abs(a[1] - b[1]) < tol


found = [any(same(e, s) for s in ssa) for e in exact]
extra = [s for s in ssa if not any(same(s, e) for e in exact)]

# ---- metricas (a minimizacion: f1 = -obj1)
ref = [(-o, f) for o, f in exact]
A = [(-o, f) for o, f in ssa]
rni, hv, gd = S.metrics(A, ref)
with open(os.path.join(DIR, "metricas.csv"), "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["n_exacto", "n_ssa", "n_ssa_en_frente_exacto", "RNI", "HV", "GD"])
    w.writerow([len(exact), len(ssa), sum(found), f"{rni:.4f}", f"{hv:.4f}", f"{gd:.5f}"])
print(f"|exacto|={len(exact)}  |SSA|={len(ssa)}  encontrados={sum(found)}  "
      f"RNI={rni:.3f}  HV={hv:.4f}  GD={gd:.5f}")

# ---- metricas por corrida (si ssa_tfp.py guardo cada corrida)
per_run = []
k = 0
while os.path.exists(os.path.join(DIR, f"frente_ssa_corrida{k}.csv")):
    pts = read(os.path.join(DIR, f"frente_ssa_corrida{k}.csv"))
    r_, h_, g_ = S.metrics([(-o, f) for o, f in pts], ref)
    n_found = sum(any(same(e, p) for p in pts) for e in exact)
    per_run.append((k, len(pts), n_found, r_, h_, g_))
    k += 1
if per_run:
    with open(os.path.join(DIR, "metricas_corridas.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["corrida", "n_puntos", "n_exactos_encontrados", "RNI", "HV", "GD"])
        for row in per_run:
            w.writerow([row[0], row[1], row[2]] + [f"{v:.5f}" for v in row[3:]])
    print("Por corrida: " + "  ".join(f"#{r[0]}: RNI={r[3]:.2f}" for r in per_run))

# ---- figura
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "figure.facecolor": SURFACE, "axes.facecolor": SURFACE})
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3), sharex=True, sharey=True)
xs = [p[0] for p in exact + ssa]
ys = [p[1] for p in exact + ssa]
pad_x, pad_y = 0.04 * (max(xs) - min(xs)), 0.06 * (max(ys) - min(ys))
for ax in axes:
    ax.set_xlim(min(xs) - pad_x, max(xs) + pad_x)
    ax.set_ylim(-0.02 * max(ys), max(ys) + pad_y)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_xlabel("$F_1$: student satisfaction (higher is better)")
axes[0].set_ylabel("$F_2$: tutor-load inequity (lower is better)")


# (a) exacto
axes[0].scatter(*zip(*exact), s=34, color=C_EXACT, edgecolor=SURFACE, linewidth=1.2, zorder=3)
axes[0].set_title(f"(a) Exact front ($\\varepsilon$-constraint), {len(exact)} points",
                  fontsize=9, loc="left", color=INK)

# (b) SSA, con el frente exacto como referencia hueca
axes[1].scatter(*zip(*exact), s=70, facecolor="none", edgecolor=INK2, linewidth=0.9,
                zorder=2, label="Exact front (reference)")
axes[1].scatter(*zip(*ssa), s=34, color=C_SSA, edgecolor=SURFACE, linewidth=1.2,
                zorder=3, label=f"SSA ({sum(found)}/{len(exact)} exact points found)")
axes[1].set_title(f"(b) SSA merged archive, {len(ssa)} points", fontsize=9, loc="left", color=INK)
axes[1].legend(frameon=False, fontsize=8, loc="lower right", labelcolor=INK2)

fig.tight_layout()
fig.savefig(os.path.join(DIR, "fig_frentes.pdf"))
fig.savefig(os.path.join(DIR, "fig_frentes.png"), dpi=200)
print("Figura guardada en", os.path.join(DIR, "fig_frentes.pdf"))
