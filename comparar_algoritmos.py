"""
Compara SSA y NSGA-II contra el frente exacto (RNI, HV, GD), fusionado y por corrida.
Uso: python comparar_algoritmos.py <carpeta con frente_exacto.csv, frente_ssa*.csv, frente_nsga2*.csv>
Salida: <carpeta>/metricas_algoritmos.csv
"""
import csv, os, statistics as st, sys
import ssa_tfp as S

D = sys.argv[1] if len(sys.argv) > 1 else "."
rd = lambda p: sorted((float(r["obj1"]), float(r["f2"])) for r in csv.DictReader(open(os.path.join(D, p))))
exact = rd("frente_exacto.csv")
ref = [(-o, f) for o, f in exact]
same = lambda a, b: abs(a[0] - b[0]) < 1e-4 and abs(a[1] - b[1]) < 1e-4

def stats(pts):
    r, h, g = S.metrics([(-o, f) for o, f in pts], ref)
    return r, h, g, sum(any(same(e, p) for p in pts) for e in exact)

rows = []
for name, merged, pre, tfile in (("SSA", "frente_ssa.csv", "frente_ssa_corrida", "corridas_ssa.csv"),
                                 ("NSGA-II", "frente_nsga2.csv", "frente_nsga2_corrida", "corridas_nsga2.csv")):
    runs, k = [], 0
    while os.path.exists(os.path.join(D, f"{pre}{k}.csv")):
        runs.append(stats(rd(f"{pre}{k}.csv"))); k += 1
    t = [float(r["tiempo_s"]) for r in csv.DictReader(open(os.path.join(D, tfile)))]
    m = stats(rd(merged))
    f = lambda i: (st.mean(x[i] for x in runs), st.pstdev(x[i] for x in runs))
    rows.append([name, len(exact), m[3], f"{m[0]:.3f}", f"{m[1]:.4f}", f"{m[2]:.5f}",
                 "%.3f±%.3f" % f(0), "%.4f±%.4f" % f(1), "%.5f±%.5f" % f(2),
                 "%.1f" % st.mean(x[3] for x in runs), "%.1f" % st.mean(t)])
hdr = ["algoritmo", "n_exacto", "encontrados_fusion", "RNI_fus", "HV_fus", "GD_fus",
       "RNI_corrida", "HV_corrida", "GD_corrida", "exactos_por_corrida", "tiempo_s"]
with open(os.path.join(D, "metricas_algoritmos.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(hdr); w.writerows(rows)
for r in rows: print(dict(zip(hdr, r)))
