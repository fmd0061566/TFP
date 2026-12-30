"""
Genera los fragmentos LaTeX de resultados del articulo a partir de los CSV.

Uso:  python build_results_tex.py <carpeta con los CSV> [carpeta_salida]
Entradas (en <carpeta>): frente_exacto.csv, frente_ssa.csv, metricas.csv y,
opcionalmente, metricas_corridas.csv y corridas_ssa.csv
(los producen epsilon_constraint_gurobi.py, ssa_tfp.py y comparar_frentes.py).
Salidas: results_macros.tex, tab_front.tex, tab_selected.tex, tab_metrics.tex, tab_students.tex
Cada vez que cambies los CSV (por ejemplo, al correr Gurobi) vuelve a ejecutarlo
y recompila el articulo: todos los numeros de la seccion de resultados se actualizan.
"""
import csv
import os
import re
import statistics as st
import sys

import ssa_tfp as S

DIR = sys.argv[1] if len(sys.argv) > 1 else "."
OUT = sys.argv[2] if len(sys.argv) > 2 else DIR
os.makedirs(OUT, exist_ok=True)


def read_rows(path):
    with open(path) as fh:
        return [(float(r["obj1"]), float(r["f2"]), r["solucion"]) for r in csv.DictReader(fh)]


def parse(sol):
    teams, plan = {}, {}
    for pj, studs, tt in re.findall(r"P(\d+):((?:S\d+-?)+)@T(\d+)", sol):
        j = int(pj) - 1
        teams[j] = [int(x) - 1 for x in studs.strip("-").replace("S", "").split("-")]
        plan[j] = int(tt) - 1
    return teams, plan


def describe(sol):
    teams, plan = parse(sol)
    cnt = {3: 0, 2: 0, 1: 0, 0: 0}
    for j, mem in teams.items():
        for i in mem:
            cnt[S.r[i][j]] += 1
    loads = [0.0] * S.NT
    for j, mem in teams.items():
        loads[plan[j]] += sum(S.EFFORT[i] for i in mem)
    return cnt, min(loads), max(loads)


def same(a, b, tol=1e-4):
    return abs(a[0] - b[0]) < tol and abs(a[1] - b[1]) < tol


exact = sorted(read_rows(os.path.join(DIR, "frente_exacto.csv")), key=lambda r: -r[0])
ssa = read_rows(os.path.join(DIR, "frente_ssa.csv"))
met = next(csv.DictReader(open(os.path.join(DIR, "metricas.csv"))))
found = [any(same(e, s) for s in ssa) for e in exact]
n_extra = sum(not any(same(s, e) for e in exact) for s in ssa)

# ---- solucion "rodilla": mayor distancia a la recta que une los extremos (espacio normalizado)
f1s = [r[0] for r in exact]
f2s = [r[1] for r in exact]
n1 = lambda v: (v - min(f1s)) / ((max(f1s) - min(f1s)) or 1)
n2 = lambda v: (v - min(f2s)) / ((max(f2s) - min(f2s)) or 1)
# extremos: (n1=1, n2=max) y (n1=0, n2=0); distancia a la recta n2 = n1 (ambos normalizados)
knee = max(range(len(exact)), key=lambda k: n1(f1s[k]) - n2(f2s[k]))
sel = [("Max.\\ $F_1$", 0), ("Knee", knee), ("Min.\\ $F_2$", len(exact) - 1)]

# ---- macros
f = lambda v, d=3: f"{v:.{d}f}"
pct = lambda a, b: 100.0 * a / b
mac = {
    "nExact": len(exact), "nSSA": len(ssa), "nFound": sum(found),
    "nMissed": len(exact) - sum(found), "nExtra": n_extra,
    "RNImerged": f(float(met["RNI"])), "HVmerged": f(float(met["HV"]), 4),
    "GDmerged": f(float(met["GD"]), 4),
    "FoneMax": f(exact[0][0]), "FtwoAtFoneMax": f(exact[0][1], 2),
    "FoneAtFtwoMin": f(exact[-1][0]), "FtwoMin": f(exact[-1][1], 2),
    "FoneKnee": f(exact[knee][0]), "FtwoKnee": f(exact[knee][1], 2),
    "LossFone": f(pct(exact[0][0] - exact[-1][0], exact[0][0]), 1),
    "GainFtwo": f(pct(exact[0][1] - exact[-1][1], exact[0][1]), 1),
    "LossFoneKnee": f(pct(exact[0][0] - exact[knee][0], exact[0][0]), 1),
    "GainFtwoKnee": f(pct(exact[0][1] - exact[knee][1], exact[0][1]), 1),
}
for tag, k in (("MaxFone", 0), ("Knee", knee), ("MinFtwo", len(exact) - 1)):
    cnt, lo, hi = describe(exact[k][2])
    mac["First" + tag] = cnt[3]
    mac["None" + tag] = cnt[0]
    mac["LoadMin" + tag] = f(lo, 2)
    mac["LoadMax" + tag] = f(hi, 2)
THR = 0.20      # umbral de inequidad aceptable usado como ejemplo en la discusion
ok_thr = [k for k in range(len(exact)) if exact[k][1] <= THR + 1e-9]
k_thr = min(ok_thr) if ok_thr else len(exact) - 1     # mayor F1 con F2 <= umbral
mac["ThrFtwo"] = f(THR, 2)
mac["RowThr"] = k_thr + 1
mac["FoneThr"] = f(exact[k_thr][0])
mac["FtwoThr"] = f(exact[k_thr][1], 2)
mac["LossThr"] = f(pct(exact[0][0] - exact[k_thr][0], exact[0][0]), 1)
runs_path = os.path.join(DIR, "metricas_corridas.csv")
time_path = os.path.join(DIR, "corridas_ssa.csv")
per_run = list(csv.DictReader(open(runs_path))) if os.path.exists(runs_path) else []
times = list(csv.DictReader(open(time_path))) if os.path.exists(time_path) else []
if per_run:
    for key, name, d in (("RNI", "RNI", 3), ("HV", "HV", 4), ("GD", "GD", 4)):
        vals = [float(r[key]) for r in per_run]
        mac[name + "mean"] = f(st.mean(vals), d)
        mac[name + "sd"] = f(st.pstdev(vals), d)
        mac[name + "min"] = f(min(vals), d)
        mac[name + "max"] = f(max(vals), d)
    mac["nRuns"] = len(per_run)
    mac["nPtsMean"] = f(st.mean(int(r["n_puntos"]) for r in per_run), 1)
    mac["nFoundMean"] = f(st.mean(int(r["n_exactos_encontrados"]) for r in per_run), 1)
if times:
    mac["TimeMean"] = f(st.mean(float(r["tiempo_s"]) for r in times), 1)
with open(os.path.join(OUT, "results_macros.tex"), "w") as fh:
    fh.write("% Generado por build_results_tex.py - no editar a mano\n")
    for k, v in mac.items():
        fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")

# ---- tabla del frente exacto
with open(os.path.join(OUT, "tab_front.tex"), "w") as fh:
    fh.write("\\begin{tabular}{rccc}\n\\toprule\n"
             "\\# & $F_1$ & $F_2$ & Found by SSA \\\\\n\\midrule\n")
    for k, ((o, f2, _), ok) in enumerate(zip(exact, found), 1):
        fh.write(f"{k} & {o:.3f} & {f2:.3f} & {'\\checkmark' if ok else '--'} \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")

# ---- tabla de soluciones seleccionadas
with open(os.path.join(OUT, "tab_selected.tex"), "w") as fh:
    fh.write("\\begin{tabular}{lcccccccc}\n\\toprule\n"
             "Solution & $F_1$ & $F_2$ & 1st & 2nd & 3rd & None & Min.\\ load & Max.\\ load \\\\\n"
             "\\midrule\n")
    for name, k in sel:
        cnt, lo, hi = describe(exact[k][2])
        fh.write(f"{name} & {exact[k][0]:.3f} & {exact[k][1]:.3f} & {cnt[3]} & {cnt[2]} & "
                 f"{cnt[1]} & {cnt[0]} & {lo:.2f} & {hi:.2f} \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")

# ---- tabla de metricas
with open(os.path.join(OUT, "tab_metrics.tex"), "w") as fh:
    fh.write("\\begin{tabular}{lccc}\n\\toprule\n& RNI & HV & GD \\\\\n\\midrule\n")
    if per_run:
        fh.write(f"Single run, mean $\\pm$ s.d. ({len(per_run)} runs) & "
                 f"{mac['RNImean']} $\\pm$ {mac['RNIsd']} & {mac['HVmean']} $\\pm$ {mac['HVsd']} & "
                 f"{mac['GDmean']} $\\pm$ {mac['GDsd']} \\\\\n")
        fh.write(f"Single run, best--worst & {mac['RNImax']}--{mac['RNImin']} & "
                 f"{mac['HVmax']}--{mac['HVmin']} & {mac['GDmin']}--{mac['GDmax']} \\\\\n")
    fh.write(f"Merged archive & {mac['RNImerged']} & {mac['HVmerged']} & {mac['GDmerged']} \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")
# ---- tabla de estudiantes (datos de la instancia, tomados de ssa_tfp.py)
prog = {"Industrial": "I", "Computer": "C", "IT": "IT"}
with open(os.path.join(OUT, "tab_students.tex"), "w") as fh:
    fh.write("\\begin{tabular}{llcccll}\n\\toprule\n"
             "Student & Prog. & GPA & Pract. & SES & Preferences & Compatible projects \\\\\n\\midrule\n")
    for i in range(S.NI):
        prefs = ", ".join(f"P{j + 1}" for j in S.preferences[i])
        comp = ", ".join(f"P{j + 1}" for j in range(S.NJ) if S.s[i][j])
        fh.write(f"S{i + 1} & {prog[S.career[i]]} & {S.p[i]:.2f} & {S.e[i]} & {S.q[i]:.2f} & "
                 f"{prefs} & {comp} \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")

print("Generados:", ", ".join(["results_macros.tex", "tab_front.tex", "tab_selected.tex", "tab_metrics.tex", "tab_students.tex"]),
      "en", OUT)
