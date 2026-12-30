"""
Scatter Simulated Annealing (SSA) para el Team Formation Problem (TFP)
======================================================================
Adaptado de: Pang, Zhou, Tsai & Chou (2018), Computers & Industrial
Engineering 123, 54-66.

Instancia: 21 estudiantes, 7 proyectos, 3 carreras (modelo "Student_Project_
Assignment") + 6 tutores heredados del modelo anterior (2 por carrera,
maximo 2 proyectos cada uno, compatibles con los mismos proyectos).

Objetivos (ambos se MINIMIZAN internamente)
  f1 = -(funcion objetivo del modelo)          [satisfaccion de los estudiantes]
  f2 = inequidad de la carga de supervision de los tutores:
         E_j  = sum_{i en equipo j} (1 - GPA_i)       esfuerzo de supervision del proyecto j
         l_t  = sum_{j supervisado por t} E_j          carga del tutor t
         f2   = sum_t | l_t - carga_media |            (carga_media = sum_i (1-GPA_i) / n_tutores)
  La carga TOTAL es constante (todos los estudiantes se asignan), por lo que
  "disminuir la carga" solo es posible repartiendola mejor: f2 mide esa brecha.

Representacion (analoga a la "secuencia de trabajos" del paper)
  Una permutacion de los 21 estudiantes. Las posiciones 3j, 3j+1, 3j+2
  forman el equipo del proyecto j (21 = 3 x 7: todos los equipos tienen 3).
  Decodificacion de tutores (analoga a la DP del paper): ver tutor_plan().

Restricciones duras (practica >= 2 por equipo, maximo 2 por carrera) se
manejan con penalizacion; solo las soluciones factibles entran al archivo.

Uso:  python ssa_tfp.py [carpeta_salida] [n_corridas]
      -> imprime el frente fusionado y escribe frente_ssa.csv
"""
import csv
import math
import os
import random
import sys
import time

# =========================================================
# INSTANCIA
# =========================================================
NI, NJ, NT = 21, 7, 6
TEAM_SIZE = 3
assert NI == TEAM_SIZE * NJ, "La codificacion por permutacion asume NI = 3*NJ"

CAREERS = ["Industrial", "Computer", "IT"]
B = {"Industrial": 2, "Computer": 2, "IT": 2}       # max. estudiantes por carrera y equipo
MIN_PRACTICE = 2                                    # min. estudiantes con practica por equipo

career = [CAREERS[i // 7] for i in range(NI)]
career_idx = [i // 7 for i in range(NI)]
b_idx = [B[k] for k in CAREERS]

PROJECT_NAMES = ["Smart Manufacturing", "Data Analytics", "IoT Monitoring",
                 "Supply Chain Optimization", "Cybersecurity",
                 "Business Intelligence", "Digital Transformation"]

p = [0.91, 0.84, 0.76, 0.88, 0.80, 0.72, 0.95,
     0.83, 0.79, 0.92, 0.87, 0.74, 0.85, 0.77,
     0.89, 0.81, 0.93, 0.75, 0.86, 0.78, 0.90]
e = [1, 1, 0, 1, 1, 0, 1,
     1, 0, 1, 1, 0, 1, 1,
     1, 0, 1, 1, 1, 0, 1]
q = [0.42, 0.65, 0.58, 0.31, 0.74, 0.66, 0.28,
     0.39, 0.71, 0.44, 0.36, 0.81, 0.52, 0.60,
     0.47, 0.68, 0.29, 0.73, 0.41, 0.79, 0.33]

alpha1, alpha2, alpha3, alpha4, alpha5 = 0.35, 0.25, 0.20, 0.10, 0.10

# Compatibilidad estudiante-proyecto (matriz s de tu modelo)
s = [[1, 1, 0, 1, 0, 1, 1], [1, 1, 0, 1, 0, 1, 1], [1, 0, 1, 1, 0, 1, 0],
     [1, 1, 0, 1, 0, 1, 1], [1, 0, 1, 1, 0, 1, 1], [1, 1, 0, 1, 0, 1, 0],
     [1, 1, 1, 1, 0, 1, 1],
     [0, 1, 1, 0, 1, 1, 1], [0, 1, 1, 0, 1, 1, 1], [0, 1, 1, 1, 1, 1, 1],
     [0, 1, 1, 0, 1, 1, 1], [0, 1, 1, 0, 1, 0, 1], [0, 1, 1, 1, 1, 1, 1],
     [0, 1, 1, 0, 1, 1, 1],
     [0, 1, 1, 0, 1, 1, 1], [0, 1, 1, 0, 1, 1, 1], [0, 1, 1, 1, 1, 1, 1],
     [0, 0, 1, 0, 1, 1, 1], [0, 1, 1, 0, 1, 1, 1], [0, 1, 1, 0, 1, 0, 1],
     [0, 1, 1, 1, 1, 1, 1]]

# Preferencias: 1.a, 2.a y 3.a opcion de cada estudiante -> puntaje 3, 2, 1
preferences = {0: [0, 1, 5], 1: [3, 0, 6], 2: [2, 3, 5], 3: [0, 5, 1], 4: [3, 6, 0],
               5: [1, 5, 3], 6: [0, 2, 6],
               7: [4, 2, 1], 8: [1, 4, 6], 9: [2, 5, 4], 10: [1, 4, 5], 11: [6, 2, 1],
               12: [5, 4, 1], 13: [2, 6, 4],
               14: [4, 6, 1], 15: [2, 1, 6], 16: [4, 5, 2], 17: [6, 4, 2], 18: [5, 1, 4],
               19: [2, 6, 1], 20: [4, 6, 5]}
r = [[0] * NJ for _ in range(NI)]
for i in range(NI):
    for score, j in zip((3, 2, 1), preferences[i]):
        r[i][j] = score

# Aporte de asignar el estudiante i al proyecto j en el objetivo del modelo
W = [[alpha1 * r[i][j] + alpha2 * s[i][j] + alpha3 * p[i]
      + alpha4 * e[i] + alpha5 * q[i] for j in range(NJ)] for i in range(NI)]

# ---------------------------------------------------------
# Tutores (heredados del modelo anterior; el modelo nuevo no los trae)
# ---------------------------------------------------------
L = {t: 2 for t in range(NT)}                       # max. proyectos por tutor
U = {0: "Industrial", 1: "Industrial", 2: "Computer",
     3: "Computer", 4: "IT", 5: "IT"}
A = [[0] * NJ for _ in range(NT)]                   # compatibilidad tutor-proyecto
for t in range(NT):
    for j in range(NJ):
        if U[t] == "Industrial" and j in (0, 3):
            A[t][j] = 1
        elif U[t] == "Computer" and j in (1, 4, 5):
            A[t][j] = 1
        elif U[t] == "IT" and j in (2, 6):
            A[t][j] = 1

# =========================================================
# CARGA DE SUPERVISION Y DECODIFICACION DE TUTORES
# =========================================================
EFFORT = [1.0 - p[i] for i in range(NI)]      # esfuerzo aportado por cada estudiante
MEAN_LOAD = sum(EFFORT) / NT                  # constante: la carga total no cambia


def _build_groups():
    """Agrupa tutores con el mismo conjunto de proyectos compatibles y
    enumera sus asignaciones factibles (respetando la carga maxima L[t]).
    Los grupos son independientes entre si, por lo que el mejor reparto de
    tutores se halla exactamente grupo por grupo."""
    groups = {}
    for t in range(NT):
        key = tuple(j for j in range(NJ) if A[t][j])
        groups.setdefault(key, []).append(t)
    covered = set()
    for key in groups:
        assert not (covered & set(key)), "Un proyecto es compatible con tutores de grupos distintos"
        covered |= set(key)
    assert covered == set(range(NJ)), "Hay proyectos sin tutor compatible"

    out = []
    for projects, tutors in groups.items():
        options = []

        def rec(k, assign, load):
            if k == len(projects):
                options.append(tuple(assign))
                return
            for t in tutors:
                if load[t] < L[t]:
                    load[t] += 1
                    assign.append(t)
                    rec(k + 1, assign, load)
                    assign.pop()
                    load[t] -= 1

        rec(0, [], {t: 0 for t in tutors})
        assert options, "No existe asignacion de tutores factible"
        out.append((projects, tutors, options))
    return out


GROUPS = _build_groups()


def tutor_plan(E):
    """Dado el esfuerzo E[j] de cada proyecto, elige exactamente la asignacion
    de tutores que minimiza f2. Devuelve (f2, {proyecto: tutor}).
    Es el analogo de la DP del paper: la secuencia/permutacion fija los equipos
    y este paso decodifica la parte restante de la solucion."""
    f2, plan = 0.0, {}
    for projects, tutors, options in GROUPS:
        best_val, best_opt = None, None
        for opt in options:
            loads = dict.fromkeys(tutors, 0.0)
            for j, t in zip(projects, opt):
                loads[t] += E[j]
            val = sum(abs(l - MEAN_LOAD) for l in loads.values())
            if best_val is None or val < best_val - 1e-12:
                best_val, best_opt = val, opt
        f2 += best_val
        for j, t in zip(projects, best_opt):
            plan[j] = t
    return f2, plan


# =========================================================
# EVALUACION
# =========================================================
def evaluate(perm):
    """Devuelve (f1, f2, violacion). violacion == 0  <=>  factible."""
    obj1 = 0.0
    viol = 0.0
    E = [0.0] * NJ
    for j in range(NJ):
        team = perm[TEAM_SIZE * j: TEAM_SIZE * (j + 1)]
        npract = 0
        cnt = [0] * len(CAREERS)
        for i in team:
            obj1 += W[i][j]
            npract += e[i]
            cnt[career_idx[i]] += 1
            E[j] += EFFORT[i]
        if npract < MIN_PRACTICE:
            viol += MIN_PRACTICE - npract                  # practica profesional
        for k in range(len(CAREERS)):
            if cnt[k] > b_idx[k]:
                viol += cnt[k] - b_idx[k]                  # diversidad
    f2, _ = tutor_plan(E)
    return -obj1, f2, viol


def neighbor(perm, rng):
    """Swap de dos estudiantes de equipos distintos."""
    a = rng.randrange(NI)
    c = rng.randrange(NI)
    while a // TEAM_SIZE == c // TEAM_SIZE:
        c = rng.randrange(NI)
    new = perm[:]
    new[a], new[c] = new[c], new[a]
    return new


# =========================================================
# ARCHIVO DE PARETO
# =========================================================
class Archive:
    TOL = 1e-9   # tolerancia: evita que el ruido de punto flotante cree falsas no-dominadas

    def __init__(self):
        self.items = []          # (f1, f2, perm)

    @classmethod
    def dominates(cls, a, b):
        t = cls.TOL
        return (a[0] <= b[0] + t and a[1] <= b[1] + t
                and (a[0] < b[0] - t or a[1] < b[1] - t))

    def add(self, f1, f2, perm):
        new = (f1, f2)
        for it in self.items:
            if (abs(it[0] - f1) < self.TOL and abs(it[1] - f2) < self.TOL) \
                    or self.dominates(it, new):
                return False
        self.items = [it for it in self.items if not self.dominates(new, it)]
        self.items.append((f1, f2, perm[:]))
        return True

    def front(self):
        return sorted(self.items, key=lambda t: t[0])


# =========================================================
# SSA
# =========================================================
def calibrate(rng, n=3000):
    """Escalas de normalizacion (el paper no normaliza TWT y TCT; aqui si,
    para que alpha y beta controlen de verdad la direccion de busqueda)."""
    v1, v2 = [], []
    base = list(range(NI))
    for _ in range(n):
        rng.shuffle(base)
        f1, f2, _ = evaluate(base)
        v1.append(f1)
        v2.append(f2)
    return min(v1), max(v1) - min(v1), min(v2), max(v2) - min(v2)


def ssa(max_iter=30000, n_dir=11, cooling=0.98, iters_per_temp=100,
        penalty=0.25, seed=0, time_limit=None, verbose=True):
    """
    max_iter       : iteraciones por direccion (cada una evalua 1 vecino)
    n_dir          : numero de direcciones (alpha = 0, 0.1, ..., 1)
    cooling        : razon de enfriamiento (paper: 0.98)
    iters_per_temp : iteraciones a la misma temperatura (paper: 100)
    penalty        : peso de la violacion de restricciones
    """
    rng = random.Random(seed)
    lo1, sc1, lo2, sc2 = calibrate(rng)
    alphas = [k / (n_dir - 1) for k in range(n_dir)]

    def zobj(a, f1, f2):
        return a * (f1 - lo1) / sc1 + (1 - a) * (f2 - lo2) / sc2

    # Paso 0-1: secuencia inicial aleatoria (la misma para todas las direcciones)
    pi0 = list(range(NI))
    rng.shuffle(pi0)
    ev0 = evaluate(pi0)

    archive = Archive()
    if ev0[2] == 0:
        archive.add(ev0[0], ev0[1], pi0)

    # Paso 2: una solucion actual y una temperatura por direccion
    cur = [pi0[:] for _ in alphas]
    cur_z = [zobj(a, ev0[0], ev0[1]) + penalty * ev0[2] for a in alphas]
    T = [1.618 * max(zobj(a, ev0[0], ev0[1]), 0.1) for a in alphas]  # razon aurea

    t0 = time.time()
    n_eval = 0
    for it in range(1, max_iter + 1):
        for d, a in enumerate(alphas):
            nb = neighbor(cur[d], rng)
            f1, f2, v = evaluate(nb)
            n_eval += 1
            if v == 0:
                archive.add(f1, f2, nb)
            zn = zobj(a, f1, f2) + penalty * v
            dz = zn - cur_z[d]
            if dz < 0 or rng.random() <= math.exp(-dz / T[d]):
                cur[d], cur_z[d] = nb, zn
        if it % iters_per_temp == 0:
            T = [t * cooling for t in T]
        if time_limit and time.time() - t0 > time_limit:
            break

    archive.elapsed = time.time() - t0
    if verbose:
        print(f"[seed {seed}] evaluaciones={n_eval}  tiempo={archive.elapsed:.1f}s  "
              f"|archivo|={len(archive.items)}")
    return archive


# =========================================================
# METRICAS (RNI, HV, GD) - igual que en el paper
# =========================================================
def nondominated(points):
    pts = sorted(set(points))
    out, best_f2 = [], float("inf")
    for f1, f2 in pts:
        if f2 < best_f2 - 1e-9:
            out.append((f1, f2))
            best_f2 = f2
    return out


def hypervolume(front, ref):
    front = sorted(pt for pt in front if pt[0] < ref[0] and pt[1] < ref[1])
    hv, prev_f2 = 0.0, ref[1]
    for f1, f2 in front:
        hv += (ref[0] - f1) * (prev_f2 - f2)
        prev_f2 = f2
    return hv


def metrics(front_a, front_ref):
    """front_*: listas de (f1, f2) a MINIMIZAR. Devuelve (RNI, HV, GD).
    Ambos frentes se escalan min-max con el frente de referencia y el punto de
    referencia del HV es (1.25, 1.25). GD = sqrt(sum d_i^2)/n (Van Veldhuizen)."""
    ref_nd = nondominated(front_ref)
    lo = [min(x[k] for x in ref_nd) for k in (0, 1)]
    sc = [(max(x[k] for x in ref_nd) - lo[k]) or 1.0 for k in (0, 1)]
    nrm = lambda P: [((x[0] - lo[0]) / sc[0], (x[1] - lo[1]) / sc[1]) for x in P]
    A_n, R_n = nrm(front_a), nrm(ref_nd)
    ref_pt = (1.25, 1.25)

    rni = sum(any(abs(a[0] - c[0]) < 1e-6 and abs(a[1] - c[1]) < 1e-6
                  for c in R_n) for a in A_n) / len(R_n)
    hv = hypervolume(nondominated(A_n), ref_pt) / hypervolume(R_n, ref_pt)
    gd = math.sqrt(sum(min((a[0] - c[0]) ** 2 + (a[1] - c[1]) ** 2 for c in R_n)
                       for a in A_n)) / len(A_n)
    return rni, hv, gd


# =========================================================
# REPORTE Y EXPORTACION
# =========================================================
def teams_of_perm(perm):
    return [sorted(perm[TEAM_SIZE * j: TEAM_SIZE * (j + 1)]) for j in range(NJ)]


def encode(teams, plan):
    """Texto compacto: 'P1:S1-S2-S3@T1 | P2:...' (estudiantes y tutores en base 1)."""
    return " | ".join(f"P{j + 1}:" + "-".join(f"S{i + 1}" for i in teams[j])
                      + f"@T{plan[j] + 1}" for j in range(NJ))


def save_front_csv(items, path):
    """items: lista de (f1, f2, perm). Escribe obj1 (a maximizar), f2 y la solucion."""
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["obj1", "f2", "solucion"])
        for f1, f2, perm in sorted(items, key=lambda t: t[0]):
            teams = teams_of_perm(perm)
            _, plan = tutor_plan([sum(EFFORT[i] for i in tm) for tm in teams])
            w.writerow([f"{-f1:.6f}", f"{f2:.6f}", encode(teams, plan)])


def print_solution(f1, f2, perm, title):
    teams = teams_of_perm(perm)
    E = [sum(EFFORT[i] for i in tm) for tm in teams]
    _, plan = tutor_plan(E)
    print(f"\n{title}")
    print(f"  Objetivo del modelo (max) = {-f1:.4f}   Inequidad de carga docente (f2) = {f2:.4f}")
    for j in range(NJ):
        t = plan[j]
        print(f"  P{j + 1} {PROJECT_NAMES[j]:<26}| Tutor T{t + 1} ({U[t]}) | esfuerzo={E[j]:.2f} | "
              + ", ".join(f"S{i + 1}({career[i][:3]},pref={r[i][j]},pr={e[i]})" for i in teams[j]))
    loads = {t: 0.0 for t in range(NT)}
    for j, t in plan.items():
        loads[t] += E[j]
    print("  Carga por tutor: " + ", ".join(f"T{t + 1}={l:.2f}" for t, l in loads.items())
          + f"   (media={MEAN_LOAD:.2f})")


if __name__ == "__main__":
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "."
    N_RUNS = int(sys.argv[2]) if len(sys.argv) > 2 else 8     # multi-arranque: se fusionan los archivos
    runs = [ssa(seed=sd) for sd in range(N_RUNS)]

    merged = Archive()
    for a in runs:
        for f1, f2, perm in a.items:
            merged.add(f1, f2, perm)
    front = merged.front()

    print(f"\nFRENTE DE PARETO FUSIONADO ({N_RUNS} corridas): {len(front)} puntos")
    print(f"{'Obj. modelo (max)':>20} {'Inequidad carga docente':>25}")
    for f1, f2, _ in front:
        print(f"{-f1:>20.4f} {f2:>25.4f}")

    print_solution(*front[0], "EXTREMO 1 - mejor objetivo del modelo (compara con Gurobi.objVal)")
    print_solution(*front[-1], "EXTREMO 2 - mejor equidad de carga docente")

    path = os.path.join(out_dir, "frente_ssa.csv")
    save_front_csv(front, path)
    # cada corrida por separado (para reportar variabilidad) y sus tiempos
    with open(os.path.join(out_dir, "corridas_ssa.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["corrida", "n_puntos", "tiempo_s"])
        for k, a in enumerate(runs):
            save_front_csv(a.items, os.path.join(out_dir, f"frente_ssa_corrida{k}.csv"))
            w.writerow([k, len(a.items), f"{a.elapsed:.2f}"])
    print(f"\nFrente guardado en {path} (y una corrida por archivo)")
