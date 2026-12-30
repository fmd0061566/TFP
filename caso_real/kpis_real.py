"""
KPIs de soluciones del caso real: asignacion implementada vs. puntos del frente SSA.
Uso: python kpis_real.py <instancia.json> <frente.csv> <proyectos.csv> <salida_dir>
Escribe kpis_real.csv, tab_kpis.tex y kpis_macros.tex
"""
import csv, json, re, statistics as st, sys, collections as C, os
I = json.load(open(sys.argv[1])); front = list(csv.DictReader(open(sys.argv[2])))
PR = {int(r["proyecto_id"]): r for r in csv.DictReader(open(sys.argv[3]))}; out = sys.argv[4]
S = {s["id"]: s for s in I["estudiantes"]}; T = {t["id"]: t for t in I["tutores"]}
apl = [s for s in S.values() if s["prefs"]]

def kpis(teams, G, Co):
    """teams: {p:[ids]}, G/Co: {p:tutor}"""
    k = {}; pts = C.Counter()
    for s in apl:
        p = next(q for q, m in teams.items() if s["id"] in m)
        pts[(s["prefs"].index(p) + 1) if p in s["prefs"] else 0] += 1
    k["score"] = 3 * pts[1] + 2 * pts[2] + pts[3]
    k["first"], k["second"], k["third"], k["none"] = pts[1], pts[2], pts[3], pts[0]
    k["pct_in_list"] = 100 * (len(apl) - pts[0]) / len(apl)
    E = {p: sum(S[x]["theta"] for x in m) for p, m in teams.items()}
    lam = {t: 0.0 for t in T}
    for p in teams: lam[G[p]] += I["w_guia"] * E[p]; lam[Co[p]] += I["w_corr"] * E[p]
    v = list(lam.values()); mean = sum(v) / len(v)
    k["F2"] = sum(abs(x - mean) for x in v); k["load_min"] = min(v); k["load_max"] = max(v)
    k["load_range"] = max(v) - min(v); k["load_cv"] = st.pstdev(v) / mean
    k["n_guias"] = len(set(G.values())); k["tutors_guia_max"] = max(C.Counter(G.values()).values())
    k["loads"] = sorted(v)
    for c in ("ICI", "ICCI", "ITI"):
        a = [s for s in apl if s["carrera"] == c]
        k["in_list_" + c] = 100 * sum(1 for s in a if any(s["id"] in teams.get(p, []) for p in s["prefs"])) / len(a)
        k["n_" + c] = len(a)
    k["teams2"] = sum(1 for m in teams.values() if len(m) == 2)
    mono = sum(1 for m in teams.values() if len({S[x]["carrera"] for x in m}) == 1)
    k["pct_mono_program"] = 100 * mono / len(teams)
    sd = [st.pstdev([S[x]["ppa"] for x in m]) for m in teams.values()]
    k["ppa_sd_team"] = st.mean(sd)
    mp = [st.mean([S[x]["ppa"] for x in m]) for m in teams.values()]
    k["ppa_team_min"], k["ppa_team_max"] = min(mp), max(mp)
    k["effort_max_team"] = max(E.values()); k["effort_min_team"] = min(E.values())
    k["moved"] = sum(1 for s in S.values() if s["id"] in {x for m in teams.values() for x in m}
                     and next(q for q, m in teams.items() if s["id"] in m) != s["actual"])
    return k

rows = []
teams = C.defaultdict(list)
for s in S.values(): teams[s["actual"]].append(s["id"])
rows.append(("Implemented", kpis(dict(teams), {p: PR[p]["guia_actual"] for p in teams}, {p: PR[p]["corrector_actual"] for p in teams})))
sols = []
for r in front:
    teams, G, Co = {}, {}, {}
    for blk in r["solucion"].split(" | "):
        m = re.match(r"P(\d+):([^@]*)@G(T\d+)/C(T\d+)", blk); p = int(m.group(1))
        teams[p] = [x for x in m.group(2).split("-") if x]; G[p], Co[p] = m.group(3), m.group(4)
    sols.append(kpis(teams, G, Co))
# soluciones seleccionadas: max puntaje, rodilla (max distancia a la recta entre extremos normalizados), min F2
f1 = [s["score"] for s in sols]; f2 = [s["F2"] for s in sols]
imax = f1.index(max(f1)); imin = f2.index(min(f2))
x = [(a - min(f1)) / (max(f1) - min(f1)) for a in f1]; y = [(b - min(f2)) / (max(f2) - min(f2)) for b in f2]
x0, y0, x1, y1 = x[imax], y[imax], x[imin], y[imin]
dist = [abs((y1 - y0) * a - (x1 - x0) * b + x1 * y0 - y1 * x0) / ((y1 - y0) ** 2 + (x1 - x0) ** 2) ** .5 for a, b in zip(x, y)]
iknee = max(range(len(sols)), key=lambda i: dist[i] if i not in (imax, imin) else -1)
# solucion de equidad moderada: mayor puntaje con F2 <= 0.05
ibal = max((i for i in range(len(sols)) if f2[i] <= 0.05), key=lambda i: f1[i])
sel = [("Max. score", imax), ("Balanced", ibal), ("Min. inequity", imin)]
if iknee not in (imax, ibal, imin): sel.insert(1, ("Knee", iknee))
rows += [(n, sols[i]) for n, i in sel]
print("seleccion:", [(n, sols[i]["score"], round(sols[i]["F2"], 4)) for n, i in sel])
os.makedirs(out, exist_ok=True)
keys = [c for c in rows[0][1].keys() if c not in ("loads",) and not c.startswith("n_ICI") and not c.startswith("n_ICCI") and not c.startswith("n_ITI")]
with open(os.path.join(out, "kpis_real.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["solucion"] + keys)
    for n, k in rows: w.writerow([n] + [round(k[c], 4) for c in keys])
# todos los puntos del frente (para la tabla del frente)
with open(os.path.join(out, "kpis_frente.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(keys)
    for k in sols: w.writerow([round(k[c], 4) for c in keys])
# tabla LaTeX
spec = [("Preference score $F_1$", "score", "{:.0f}"), ("Applicants in 1st choice", "first", "{:.0f}"), ("Applicants in 2nd choice", "second", "{:.0f}"),
        ("Applicants in 3rd choice", "third", "{:.0f}"), ("Applicants outside their list", "none", "{:.0f}"),
        ("Inequity $F_2$", "F2", "{:.3f}"), ("Min.\\ tutor load", "load_min", "{:.2f}"), ("Max.\\ tutor load", "load_max", "{:.2f}"),
        ("Load range (max$-$min)", "load_range", "{:.2f}"), ("Max.\\ projects guided by a tutor", "tutors_guia_max", "{:.0f}"),
        ("ICI applicants placed in their list (\\%)", "in_list_ICI", "{:.0f}"), ("ICCI applicants placed in their list (\\%)", "in_list_ICCI", "{:.0f}"), ("ITI applicants placed in their list (\\%)", "in_list_ITI", "{:.0f}"),
        ("Single-program teams (\\%)", "pct_mono_program", "{:.0f}"), ("Mean within-team PPA s.d.", "ppa_sd_team", "{:.2f}"),
        ("Students moved from implemented team", "moved", "{:.0f}")]
cols = "l" + "r" * len(rows)
L = [r"\begin{table}[htbp]\centering\small\setlength{\tabcolsep}{4pt}", r"\caption{Indicators of the implemented assignment and of selected solutions of the front (scenario D1). Applicants: 93 students with a preference list.}\label{tab:kpis}",
     r"\begin{tabular}{" + cols + r"}\toprule", "Indicator & " + " & ".join(n for n, _ in rows) + r"\\\midrule"]
for lab, key, fmt in spec: L.append(lab + " & " + " & ".join(fmt.format(k[key]) for _, k in rows) + r"\\")
L.append(r"\bottomrule\end{tabular}\end{table}")
open(os.path.join(out, "tab_kpis.tex"), "w").write("\n".join(L) + "\n")
json.dump({"loads":{n:k["loads"] for n,k in rows},"sel": [(n, i) for n, i in sel], "scores": f1, "f2": f2, "rows": [(n, k) for n, k in rows]}, open(os.path.join(out, "kpis_sel.json"), "w"))
