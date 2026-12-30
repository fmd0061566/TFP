"""
Frente (casi) exacto del caso real con GUROBI, por epsilon-constraint:  max puntaje  s.t.  F2 <= eps,  para una grilla de eps.
Version con ARRANQUE: para cada eps se entrega a Gurobi la mejor solucion del SSA (frente_ssa_semilla.csv) con F2 <= eps, y Gurobi intenta mejorarla.
Uso: python frente_exacto_real.py instancia.json [limite_s_por_punto] [salida.csv] [n_eps] [eps_min] [eps_max] [frente_semilla.csv]
Ejemplo: python frente_exacto_real.py instancia_D1.json 120 frente_gurobi_real.csv 14 0.031 0.075 frente_ssa_semilla.csv
Cada fila del CSV: eps, puntaje, F2 real, cota superior del puntaje, gap, estado, tiempo. Se escribe a medida que avanza.
"""
import json, sys, time, os
import gurobipy as gp
from gurobipy import GRB
import ssa_real as R
import warmstart_util as W

I = json.load(open(sys.argv[1])); TL = float(sys.argv[2]) if len(sys.argv) > 2 else 600
OUT = sys.argv[3] if len(sys.argv) > 3 else "frente_gurobi_real.csv"
assert I.get("apoyo_en_f2", True), "este MILP mide F2 sobre todos los tutores"
P = R.Problem(I); NS, NJ, NT = P.NS, P.NJ, P.NT
EMAX = sum(sorted(P.theta, reverse=True)[:3])

def build():
    m = gp.Model("TFP_real"); m.Params.OutputFlag = 0; m.Params.MIPGap = 1e-6; m.Params.TimeLimit = TL
    x = m.addVars(NS, NJ, vtype=GRB.BINARY)
    g = m.addVars(NJ, NT, vtype=GRB.BINARY); c = m.addVars(NJ, NT, vtype=GRB.BINARY)
    E = m.addVars(NJ, lb=0, ub=EMAX); zg = m.addVars(NJ, NT, lb=0, ub=EMAX); zc = m.addVars(NJ, NT, lb=0, ub=EMAX)
    d = m.addVars(NT, lb=0, ub=100)
    for i in range(NS): m.addConstr(x.sum(i, "*") == 1)
    for j in range(NJ):
        m.addConstr(x.sum("*", j) >= 2); m.addConstr(x.sum("*", j) <= 3)
        m.addConstr(gp.quicksum(P.prac[i] * x[i, j] for i in range(NS)) >= 2)
        m.addConstr(E[j] == gp.quicksum(P.theta[i] * x[i, j] for i in range(NS)))
        m.addConstr(g.sum(j, "*") == 1); m.addConstr(c.sum(j, "*") == 1)
        for t in range(NT):
            m.addConstr(g[j, t] + c[j, t] <= 1)
            if t not in P.guia_set[j]: m.addConstr(g[j, t] == 0)
            if t not in P.corr_set[j]: m.addConstr(c[j, t] == 0)
            for y, z in ((g[j, t], zg[j, t]), (c[j, t], zc[j, t])):      # McCormick exacto (y binaria)
                m.addConstr(z <= EMAX * y); m.addConstr(z <= E[j]); m.addConstr(z >= E[j] - EMAX * (1 - y))
    load = {}
    for t in range(NT):
        m.addConstr(g.sum("*", t) <= P.capG); m.addConstr(c.sum("*", t) <= P.capC_t[t])
        load[t] = gp.quicksum(P.wG * zg[j, t] + P.wC * zc[j, t] for j in range(NJ))
        m.addConstr(d[t] >= load[t] - P.mean_load); m.addConstr(d[t] >= P.mean_load - load[t])
    for i, s in enumerate(I["estudiantes"]):
        if s["fijado"]: m.addConstr(x[i, P.pids.index(s["actual"])] == 1)
    score = gp.quicksum(P.R[i][j] * x[i, j] for i in range(NS) for j in range(NJ))
    return m, score, gp.quicksum(d[t] for t in range(NT)), (x, g, c, E, zg, zc, d)


import csv
NE = int(sys.argv[4]) if len(sys.argv) > 4 else 14
E0 = float(sys.argv[5]) if len(sys.argv) > 5 else 0.031
E1 = float(sys.argv[6]) if len(sys.argv) > 6 else 0.075
SSA = sys.argv[7] if len(sys.argv) > 7 else "frente_ssa_semilla.csv"
grid = [E1 * (E0 / E1) ** (k / (NE - 1)) for k in range(NE)] if NE > 1 else [E1]
pool = [(float(r["obj1"]), float(r["f2"]), W.to_start(P, I, r["solucion"])) for r in csv.DictReader(open(SSA))]
rows = []
with open(OUT, "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["eps", "puntaje_inicial", "puntaje", "F2", "cota_puntaje", "gap", "estado", "t_s"])
    for eps in grid:
        m, score, f2, V = build(); m.addConstr(f2 <= eps); m.setObjective(score, GRB.MAXIMIZE)
        m.Params.MIPFocus = 1
        cand = [p for p in pool if p[1] <= eps]
        ini = ""
        if cand:
            b = max(cand, key=lambda p: p[0]); st = b[2]; ini = int(b[0]); x, g, c, E, zg, zc, d = V
            for i in range(NS):
                for j in range(NJ): x[i, j].Start = st["x"].get((i, j), 0)
            for j in range(NJ):
                for t in range(NT):
                    gv, cv = st["g"].get((j, t), 0), st["c"].get((j, t), 0)
                    g[j, t].Start = gv; c[j, t].Start = cv; zg[j, t].Start = st["E"][j] * gv; zc[j, t].Start = st["E"][j] * cv
                E[j].Start = st["E"][j]
            for t in range(NT): d[t].Start = st["d"][t]
        t0 = time.time(); m.optimize(); dt = time.time() - t0
        if m.SolCount:
            r = [round(eps, 5), ini, round(score.getValue()), round(f2.getValue(), 5), round(m.ObjBound, 2), round(m.MIPGap, 4), m.Status, round(dt, 1)]
        else:
            r = [round(eps, 5), ini, "", "", round(m.ObjBound, 2) if m.Status != 3 else "", "", m.Status, round(dt, 1)]
        w.writerow(r); fh.flush(); rows.append(r)
        print("eps=%s inicial=%s -> puntaje=%s F2=%s cota=%s gap=%s estado=%s t=%ss" % tuple(r), flush=True)
pts = [(r[2], r[3]) for r in rows if r[2] != ""]
nd = sorted({p for p in pts if not any(q[0] >= p[0] and q[1] <= p[1] and (q[0] > p[0] or q[1] < p[1]) for q in pts)}, reverse=True)
print("\nPuntos no dominados tras Gurobi:", len(nd))
for p in nd: print("  puntaje=%4d  F2=%.4f" % p)
mej = [r for r in rows if r[2] != "" and r[1] != "" and r[2] > r[1]]
print("\nEpsilons donde Gurobi MEJORO la solucion del SSA:", len(mej), "de", len(rows))
for r in mej: print("  eps=%s: %s -> %s" % (r[0], r[1], r[2]))
