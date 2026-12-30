"""
Cotas exactas del caso real con GUROBI (mismo modelo que cotas_exactas_real.py, que usa HiGHS):
  (a) maximo puntaje de preferencias; (b) minimo F2 con limite de tiempo (se informa la cota inferior).
Uso: python cotas_gurobi_real.py instancia.json [tiempo_s] [salida.json]
"""
import json, sys, time
import gurobipy as gp
from gurobipy import GRB
import ssa_real as R

I = json.load(open(sys.argv[1])); TL = float(sys.argv[2]) if len(sys.argv) > 2 else 600
OUT = sys.argv[3] if len(sys.argv) > 3 else None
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
    return m, score, gp.quicksum(d[t] for t in range(NT))

res = {"instancia": sys.argv[1], "gurobi": ".".join(map(str, gp.gurobi.version())), "limite_s": TL}
m, score, f2 = build(); m.setObjective(score, GRB.MAXIMIZE); t = time.time(); m.optimize()
res["max_puntaje"] = {"valor": m.ObjVal if m.SolCount else None, "cota": m.ObjBound, "estado": m.Status, "t_s": round(time.time() - t, 1)}
print("(a) max puntaje:", res["max_puntaje"], flush=True)
m, score, f2 = build(); m.setObjective(f2, GRB.MINIMIZE); t = time.time(); m.optimize()
res["min_F2"] = {"valor": m.ObjVal if m.SolCount else None, "cota_inferior": m.ObjBound, "gap": m.MIPGap if m.SolCount else None, "estado": m.Status, "t_s": round(time.time() - t, 1)}
print("(b) min F2:", res["min_F2"], flush=True)
if OUT: json.dump(res, open(OUT, "w"), indent=1)
