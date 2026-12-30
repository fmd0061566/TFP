"""
Cotas exactas de los extremos del frente del caso real con MILP (HiGHS):
  (a) maximo puntaje de preferencias (F1) con todas las restricciones (equipos 2-3, fijados, practica, capacidades, compatibilidad)
  (b) minimo F2 (inequidad de carga), con limite de tiempo; se informa la mejor cota inferior (gap).
Uso: python cotas_exactas_real.py instancia_real.json [tiempo_s]
"""
import json, sys, numpy as np, time
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix
sys.argv, argv = sys.argv[:1], sys.argv
import ssa_real as R
I = json.load(open(argv[1])); assert I.get('apoyo_en_f2', True), 'este MILP mide F2 sobre todos los tutores'; TL = float(argv[2]) if len(argv) > 2 else 300
P = R.Problem(I); NS, NJ, NT = P.NS, P.NJ, P.NT
ix_x = lambda i, j: i * NJ + j
oy = NS * NJ; ix_g = lambda j, t: oy + j * NT + t
oc = oy + NJ * NT; ix_c = lambda j, t: oc + j * NT + t
oz = oc + NJ * NT; ix_zg = lambda j, t: oz + j * NT + t
ozc = oz + NJ * NT; ix_zc = lambda j, t: ozc + j * NT + t
od = ozc + NJ * NT; ix_d = lambda t: od + t
oE = od + NT; ix_E = lambda j: oE + j
nv = oE + NJ
rows, lo, hi = [], [], []
def row(c, l, h): rows.append(c); lo.append(l); hi.append(h)
lb, ub = np.zeros(nv), np.ones(nv)
EMAX = max(sorted(P.theta, reverse=True)[:3]) * 0 + sum(sorted(P.theta, reverse=True)[:3])
for k in range(oE, nv): ub[k] = EMAX
for k in range(oz, od): ub[k] = EMAX
for t in range(NT): ub[ix_d(t)] = 100
for i in range(NS): row({ix_x(i, j): 1 for j in range(NJ)}, 1, 1)
for j in range(NJ):
    row({ix_x(i, j): 1 for i in range(NS)}, 2, 3)
    row({**{ix_x(i, j): P.prac[i] for i in range(NS)}}, 2, 99)
    row({**{ix_x(i, j): P.theta[i] for i in range(NS)}, ix_E(j): -1}, 0, 0)
    row({ix_g(j, t): 1 for t in range(NT)}, 1, 1); row({ix_c(j, t): 1 for t in range(NT)}, 1, 1)
    for t in range(NT):
        row({ix_g(j, t): 1, ix_c(j, t): 1}, 0, 1)
        if t not in P.guia_set[j]: ub[ix_g(j, t)] = 0
        if t not in P.corr_set[j]: ub[ix_c(j, t)] = 0      # compatibilidad del corrector (escenarios con corr_estricto)
        for (y, z, w) in ((ix_g(j, t), ix_zg(j, t), P.wG), (ix_c(j, t), ix_zc(j, t), P.wC)):
            row({z: 1, y: -EMAX}, -1e9, 0); row({z: 1, ix_E(j): -1}, -1e9, 0); row({z: 1, ix_E(j): -1, y: -EMAX}, -EMAX, 1e9)
for t in range(NT):
    row({ix_g(j, t): 1 for j in range(NJ)}, 0, P.capG); row({ix_c(j, t): 1 for j in range(NJ)}, 0, P.capC_t[t])
    lam = {**{ix_zg(j, t): P.wG for j in range(NJ)}, **{ix_zc(j, t): P.wC for j in range(NJ)}}
    row({**lam, ix_d(t): -1}, -1e9, P.mean_load); row({**{k: -v for k, v in lam.items()}, ix_d(t): -1}, -1e9, -P.mean_load)
for i, s in enumerate(I["estudiantes"]):
    if s["fijado"]:
        j = P.pids.index(s["actual"]); lb[ix_x(i, j)] = 1
A = lil_matrix((len(rows), nv))
for r, c in enumerate(rows):
    for k, v in c.items(): A[r, k] = v
cons = LinearConstraint(A.tocsr(), lo, hi); integ = np.zeros(nv); integ[:oE] = 0
integ[:oz] = 1                           # x, y_g, y_c binarias
Rv = np.array(P.R)
def solve(c, tl):
    t = time.time(); r = milp(c, constraints=cons, integrality=integ, bounds=Bounds(lb, ub), options={"time_limit": tl, "mip_rel_gap": 1e-6})
    return r, time.time() - t
c1 = np.zeros(nv)
for i in range(NS):
    for j in range(NJ): c1[ix_x(i, j)] = -Rv[i][j]
r1, t1 = solve(c1, TL)
print(f"(a) max puntaje: {-r1.fun if r1.x is not None else None}  status={r1.status} t={t1:.0f}s  cota={-getattr(r1,'mip_dual_bound',float('nan')):.2f}", flush=True)
c2 = np.zeros(nv)
for t in range(NT): c2[ix_d(t)] = 1
r2, t2 = solve(c2, TL)
print(f"(b) min F2: {r2.fun if r2.x is not None else None}  status={r2.status} t={t2:.0f}s  cota inferior={getattr(r2,'mip_dual_bound',float('nan')):.4f}", flush=True)
