"""
Genera tab_algoritmos.tex y algos_macros.tex (SSA vs NSGA-II) desde metricas_algoritmos.csv
y las corridas por algoritmo. Uso: python build_algos_tex.py <carpeta_resultados> [carpeta_salida]
Incluye prueba Mann-Whitney (una cola, SSA mejor) sobre las metricas por corrida.
"""
import csv, os, sys, statistics as st
from scipy.stats import mannwhitneyu
import ssa_tfp as S

D = sys.argv[1]; OUT = sys.argv[2] if len(sys.argv) > 2 else D
rd = lambda p: sorted((float(r["obj1"]), float(r["f2"])) for r in csv.DictReader(open(os.path.join(D, p))))
ref = [(-o, f) for o, f in rd("frente_exacto.csv")]
same = lambda a, b: abs(a[0] - b[0]) < 1e-4 and abs(a[1] - b[1]) < 1e-4
exact = rd("frente_exacto.csv")

def per_run(pre):
    out, k = [], 0
    while os.path.exists(os.path.join(D, f"{pre}{k}.csv")):
        pts = rd(f"{pre}{k}.csv")
        r, h, g = S.metrics([(-o, f) for o, f in pts], ref)
        out.append((r, h, g, sum(any(same(e, p) for p in pts) for e in exact))); k += 1
    return out

def times(f): return [float(r["tiempo_s"]) for r in csv.DictReader(open(os.path.join(D, f)))]

A = {"SSA": per_run("frente_ssa_corrida"), "NSGA-II": per_run("frente_nsga2_corrida")}
T = {"SSA": times("corridas_ssa.csv"), "NSGA-II": times("corridas_nsga2.csv")}
M = {"SSA": rd("frente_ssa.csv"), "NSGA-II": rd("frente_nsga2.csv")}
n = len(A["SSA"])
pv = [mannwhitneyu([x[i] for x in A["SSA"]], [x[i] for x in A["NSGA-II"]],
                   alternative="greater" if i < 2 else "less").pvalue for i in range(3)]
with open(os.path.join(OUT, "tab_algoritmos.tex"), "w") as fh:
    fh.write("\\begin{tabular}{lcccc}\n\\toprule\nAlgorithm & RNI & HV & GD & Time (s) \\\\\n\\midrule\n")
    for nm in ("SSA", "NSGA-II"):
        a = A[nm]; f = lambda i, d: f"{st.mean(x[i] for x in a):.{d}f} $\\pm$ {st.pstdev(x[i] for x in a):.{d}f}"
        fh.write(f"{nm} (single run, {len(a)} runs) & {f(0,3)} & {f(1,4)} & {f(2,4)} & {st.mean(T[nm]):.1f} \\\\\n")
    for nm in ("SSA", "NSGA-II"):
        r, h, g = S.metrics([(-o, f) for o, f in M[nm]], ref)
        fh.write(f"{nm} (merged archive) & {r:.3f} & {h:.4f} & {g:.4f} & -- \\\\\n")
    fh.write(f"\\midrule\nMann--Whitney $p$ (SSA better) & {pv[0]:.3f} & {pv[1]:.3f} & {pv[2]:.3f} & -- \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")
mac = {"nRunsAlg": n, "pRNI": f"{pv[0]:.3f}", "pHV": f"{pv[1]:.3f}", "pGD": f"{pv[2]:.3f}"}
for nm, k in (("SSA", "SSA"), ("NSGA-II", "NSGA")):
    a = A[nm]
    mac[f"{k}RNIrun"] = f"{st.mean(x[0] for x in a):.3f}"; mac[f"{k}HVrun"] = f"{st.mean(x[1] for x in a):.4f}"
    mac[f"{k}GDrun"] = f"{st.mean(x[2] for x in a):.4f}"; mac[f"{k}Time"] = f"{st.mean(T[nm]):.1f}"
    mac[f"{k}FoundRun"] = f"{st.mean(x[3] for x in a):.1f}"
    mac[f"{k}RNImerged"] = f"{S.metrics([(-o, f) for o, f in M[nm]], ref)[0]:.3f}"
with open(os.path.join(OUT, "algos_macros.tex"), "w") as fh:
    fh.write("% Generado por build_algos_tex.py\n")
    for k, v in mac.items(): fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(mac)
