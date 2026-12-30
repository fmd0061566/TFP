"""
Frente de Pareto EXACTO (epsilon-constraint en Gurobi) para el TFP bi-objetivo
y comparacion con el SSA mediante RNI, HV y GD.

Uso:
    python epsilon_constraint_gurobi.py                 # carpeta actual, 8 corridas SSA
    python epsilon_constraint_gurobi.py salida 8        # carpeta de salida y n.o de corridas

Salida:  <carpeta>/frente_exacto.csv   y   <carpeta>/frente_ssa.csv
         (luego:  python comparar_frentes.py <carpeta>  para los graficos)

Requiere ssa_tfp.py en la misma carpeta (comparte datos, evaluacion y metricas,
asi el modelo MIP y el SSA no pueden quedar desincronizados).

Objetivos
    obj1 (MAX) : funcion objetivo de tu modelo (satisfaccion de los estudiantes)
    f2   (MIN) : sum_t d_t,  d_t >= |l_t - carga_media|
                 E_j = sum_i (1-GPA_i) x_ij      esfuerzo de supervision del proyecto j
                 l_t = sum_j E_j y_tj            carga del tutor t (bilineal -> McCormick exacto)

Algoritmo (version lexicografica del epsilon-constraint, exacta y sin rejilla)
    1. F1   = max obj1                       ;  f2min = min f2
    2. Punto extremo 1: min f2  s.t. obj1 >= F1
    3. Mientras f2 del ultimo punto > f2min + delta:
         a) max obj1  s.t. f2 <= f2_ultimo - delta
         b) min f2    s.t. obj1 >= (valor de a)     <- garantiza no dominada
    Termina al alcanzar f2min, sin tener que probar infactibilidad
    (que en MIP con simetrias es lo mas lento).
"""
import os
import sys
import time

from gurobipy import Model, GRB, quicksum

import ssa_tfp as S

OUT_DIR = sys.argv[1] if len(sys.argv) > 1 else "."
N_RUNS = int(sys.argv[2]) if len(sys.argv) > 2 else 8
os.makedirs(OUT_DIR, exist_ok=True)

DELTA = 1e-5        # paso del epsilon (f2 es continua); menor que cualquier
                    # diferencia real esperable entre puntos del frente
TOL_F1 = 1e-6       # tolerancia para fijar obj1 en la etapa lexicografica


# =========================================================
# MODELO (tu modelo + tutores + linealizacion de f2)
# =========================================================
def build_model():
    I, J, T = range(S.NI), range(S.NJ), range(S.NT)
    m = Model("TFP_biobjective")
    m.Params.OutputFlag = 0
    m.Params.MIPGap = 0.0                 # exactitud: el gap por defecto es 1e-4
    m.Params.FeasibilityTol = 1e-9
    m.Params.IntFeasTol = 1e-9
    m.Params.OptimalityTol = 1e-9

    x = m.addVars(I, J, vtype=GRB.BINARY, name="x")
    y = m.addVars(T, J, vtype=GRB.BINARY, name="y")
    d = m.addVars(T, lb=0.0, name="d")
    z = m.addVars(T, J, lb=0.0, name="z")        # z_tj = E_j * y_tj

    # --- objetivos
    obj1 = quicksum(S.W[i][j] * x[i, j] for i in I for j in J)
    f2 = quicksum(d[t] for t in T)

    # --- restricciones de tu modelo
    for i in I:
        m.addConstr(quicksum(x[i, j] for j in J) == 1)                         # asignacion
    for j in J:
        m.addConstr(quicksum(x[i, j] for i in I) == S.TEAM_SIZE)               # tamano de equipo
        m.addConstr(quicksum(S.e[i] * x[i, j] for i in I) >= S.MIN_PRACTICE)   # practica
        for k in range(len(S.CAREERS)):                                        # diversidad
            m.addConstr(quicksum(x[i, j] for i in I if S.career_idx[i] == k) <= S.b_idx[k])
        m.addConstr(quicksum(y[t, j] for t in T) == 1)                         # un tutor por proyecto
    for t in T:
        m.addConstr(quicksum(y[t, j] for j in J) <= S.L[t])                    # carga maxima
        for j in J:
            m.addConstr(y[t, j] <= S.A[t][j])                                  # compatibilidad

    # --- carga de supervision. E_j depende de los equipos (x) y el tutor de y,
    #     por lo que l_t = sum_j E_j*y_tj es bilineal. Como y es binaria, la
    #     envolvente de McCormick es EXACTA: z_tj = E_j si y_tj=1, z_tj = 0 si y_tj=0.
    E = {j: quicksum(S.EFFORT[i] * x[i, j] for i in I) for j in J}
    E_MAX = sum(sorted(S.EFFORT, reverse=True)[:S.TEAM_SIZE])   # cota de E_j
    load = {}
    for t in T:
        for j in J:
            m.addConstr(z[t, j] <= E_MAX * y[t, j])
            m.addConstr(z[t, j] <= E[j])
            m.addConstr(z[t, j] >= E[j] - E_MAX * (1 - y[t, j]))
        load[t] = quicksum(z[t, j] for j in J)
        m.addConstr(d[t] >= load[t] - S.MEAN_LOAD)
        m.addConstr(d[t] >= S.MEAN_LOAD - load[t])

    # --- ruptura de simetria: tutores identicos (mismos proyectos compatibles y
    #     misma carga maxima) son intercambiables, asi que se ordenan por carga.
    #     No elimina ninguna solucion distinta; solo evita explorarla varias veces.
    same = {}
    for t in T:
        same.setdefault((tuple(S.A[t]), S.L[t]), []).append(t)
    for grp in same.values():
        for t1, t2 in zip(grp, grp[1:]):
            m.addConstr(load[t1] >= load[t2])

    return m, obj1, f2, (x, y)


def solution_of(xy):
    """(equipos, plan de tutores) de la solucion actual de Gurobi."""
    x, y = xy
    teams = [sorted(i for i in range(S.NI) if x[i, j].X > 0.5) for j in range(S.NJ)]
    plan = {j: next(t for t in range(S.NT) if y[t, j].X > 0.5) for j in range(S.NJ)}
    return teams, plan


def _optimize(m, sense, expr, what):
    m.setObjective(expr, sense)
    m.optimize()
    if m.Status != GRB.OPTIMAL:
        raise RuntimeError(f"{what}: estado Gurobi {m.Status} (no optimo)")
    return m.ObjVal


# =========================================================
# FRENTE EXACTO
# =========================================================
def exact_front():
    m, obj1, f2, xy = build_model()
    t0 = time.time()

    F1 = _optimize(m, GRB.MAXIMIZE, obj1, "max obj1")
    f2min = _optimize(m, GRB.MINIMIZE, f2, "min f2")
    print(f"  obj1 max = {F1:.4f}   f2 min = {f2min:.4f}   ({time.time() - t0:.1f}s)")

    def lexi_min_f2(f1_value):
        """Fija obj1 >= f1_value y minimiza f2 (punto no dominado)."""
        c = m.addConstr(obj1 >= f1_value - TOL_F1)
        f2v = _optimize(m, GRB.MINIMIZE, f2, "lexico min f2")
        pt = (obj1.getValue(), f2v, solution_of(xy))
        m.remove(c)
        return pt

    front = [lexi_min_f2(F1)]
    c_eps = m.addConstr(f2 <= front[-1][1] - DELTA)
    while front[-1][1] > f2min + DELTA:     # si no, f2 <= f2_ultimo - DELTA seria infactible
        c_eps.RHS = front[-1][1] - DELTA
        f1v = _optimize(m, GRB.MAXIMIZE, obj1, "max obj1 | f2<=eps")
        front.append(lexi_min_f2(f1v))
        print(f"  punto {len(front):>2}: obj1={front[-1][0]:.4f}  "
              f"f2={front[-1][1]:.4f}  ({time.time() - t0:.1f}s)")
    print(f"Frente exacto: {len(front)} puntos en {time.time() - t0:.1f}s")
    return front


def save_exact_csv(front, path):
    import csv
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["obj1", "f2", "solucion"])
        for o, f, (teams, plan) in front:
            w.writerow([f"{o:.6f}", f"{f:.6f}", S.encode(teams, plan)])


# =========================================================
# COMPARACION CON EL SSA
# =========================================================
if __name__ == "__main__":
    print("== Epsilon-constraint exacto (Gurobi) ==")
    exact = exact_front()
    save_exact_csv(exact, os.path.join(OUT_DIR, "frente_exacto.csv"))
    ref = [(-o, f) for o, f, _ in exact]          # a minimizacion: f1 = -obj1

    print("\nFRENTE EXACTO")
    print(f"{'obj1 (max)':>12} {'f2 (min)':>10}")
    for o, f, _ in exact:
        print(f"{o:>12.4f} {f:>10.4f}")

    print(f"\n== SSA ({N_RUNS} corridas) ==")
    runs = [S.ssa(seed=sd) for sd in range(N_RUNS)]
    merged = S.Archive()
    for a in runs:
        for f1, f2, perm in a.items:
            merged.add(f1, f2, perm)
    S.save_front_csv(merged.items, os.path.join(OUT_DIR, "frente_ssa.csv"))

    print("\nMETRICAS vs FRENTE EXACTO (RNI mas alto, HV -> 1, GD -> 0):")
    for k, a in enumerate(runs):
        rni, hv, gd = S.metrics([(f1, f2) for f1, f2, _ in a.items], ref)
        print(f"  corrida {k}: RNI={rni:.3f}  HV={hv:.4f}  GD={gd:.5f}")
    rni, hv, gd = S.metrics([(f1, f2) for f1, f2, _ in merged.items], ref)
    print(f"  FUSIONADO : RNI={rni:.3f}  HV={hv:.4f}  GD={gd:.5f}")
    print(f"\nCSV guardados en {OUT_DIR}/. Para graficar: python comparar_frentes.py {OUT_DIR}")
