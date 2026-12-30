"""
NSGA-II como linea base del SSA (como en Pang et al. 2018, que compara SSA con NSGA-II y SMOSA).

Usa EXACTAMENTE la misma representacion (permutacion de estudiantes), la misma decodificacion
exacta de tutores (ssa_tfp.evaluate) y el mismo archivo externo de no dominadas que el SSA,
y el mismo presupuesto de evaluaciones (330,000 por corrida), para que la comparacion sea justa.

  - Seleccion por torneo binario (rango, crowding distance).
  - Restricciones: dominancia restringida de Deb (factible domina a infactible; entre
    infactibles gana el de menor violacion).
  - Cruce OX (order crossover) sobre la permutacion, probabilidad pc.
  - Mutacion: swap de dos estudiantes de equipos distintos (la vecindad del SSA), prob. pm.

Uso:  python nsga2_tfp.py [carpeta_salida] [n_corridas]
Salida: frente_nsga2.csv (archivo fusionado), corridas_nsga2.csv, frente_nsga2_corrida{k}.csv
"""
import csv
import os
import random
import sys
import time

import numpy as np

import ssa_tfp as S

POP = 100
PC, PM = 0.9, 0.3


def order_crossover(p1, p2, rng):
    n = len(p1)
    a, b = sorted(rng.sample(range(n), 2))
    child = [None] * n
    child[a:b + 1] = p1[a:b + 1]
    used = set(child[a:b + 1])
    fill = [g for g in p2 if g not in used]
    it = iter(fill)
    for i in range(n):
        if child[i] is None:
            child[i] = next(it)
    return child


def dominance_matrix(F1, F2, V):
    """dom[i, j] = True si i domina a j (dominancia restringida de Deb)."""
    v_i, v_j = V[:, None], V[None, :]
    a1, a2 = F1[:, None], F2[:, None]
    b1, b2 = F1[None, :], F2[None, :]
    both_feas = (v_i == 0) & (v_j == 0)
    pareto = both_feas & (a1 <= b1) & (a2 <= b2) & ((a1 < b1) | (a2 < b2))
    return (v_i < v_j) | pareto


def rank_and_crowding(F1, F2, V):
    n = len(F1)
    dom = dominance_matrix(F1, F2, V)
    dominated_by = dom.sum(axis=0)           # cuantos dominan a j
    rank = np.full(n, -1)
    crowd = np.zeros(n)
    remaining = np.ones(n, bool)
    cnt = dominated_by.copy()
    r = 0
    while remaining.any():
        front = np.where(remaining & (cnt == 0))[0]
        rank[front] = r
        for obj in (F1, F2):
            idx = front[np.argsort(obj[front])]
            if len(idx) > 2:
                span = obj[idx[-1]] - obj[idx[0]] or 1.0
                crowd[idx[1:-1]] += (obj[idx[2:]] - obj[idx[:-2]]) / span
            crowd[idx[0]] = crowd[idx[-1]] = np.inf
        remaining[front] = False
        cnt = cnt - dom[front].sum(axis=0)
        cnt[~remaining] = -1
        r += 1
    return rank, crowd


def nsga2(max_evals=330_000, pop=POP, pc=PC, pm=PM, seed=0, verbose=True):
    rng = random.Random(seed)
    archive = S.Archive()
    n_eval = 0

    def ev(perm):
        nonlocal n_eval
        f1, f2, v = S.evaluate(perm)
        n_eval += 1
        if v == 0:
            archive.add(f1, f2, perm)
        return f1, f2, v

    P = []
    for _ in range(pop):
        p = list(range(S.NI))
        rng.shuffle(p)
        P.append((p,) + ev(p))
    t0 = time.time()
    while n_eval < max_evals:
        F1 = np.array([x[1] for x in P]); F2 = np.array([x[2] for x in P]); V = np.array([x[3] for x in P])
        rank, crowd = rank_and_crowding(F1, F2, V)

        def tour():
            i, j = rng.randrange(len(P)), rng.randrange(len(P))
            if rank[i] != rank[j]:
                return P[i] if rank[i] < rank[j] else P[j]
            return P[i] if crowd[i] >= crowd[j] else P[j]

        Q = []
        while len(Q) < pop:
            p1, p2 = tour()[0], tour()[0]
            c = order_crossover(p1, p2, rng) if rng.random() < pc else p1[:]
            if rng.random() < pm:
                c = S.neighbor(c, rng)
            Q.append((c,) + ev(c))
        R = P + Q
        F1 = np.array([x[1] for x in R]); F2 = np.array([x[2] for x in R]); V = np.array([x[3] for x in R])
        rank, crowd = rank_and_crowding(F1, F2, V)
        order = sorted(range(len(R)), key=lambda i: (rank[i], -crowd[i]))
        P = [R[i] for i in order[:pop]]
    archive.elapsed = time.time() - t0
    if verbose:
        print(f"[NSGA-II seed {seed}] evaluaciones={n_eval}  tiempo={archive.elapsed:.1f}s  "
              f"|archivo|={len(archive.items)}")
    return archive


if __name__ == "__main__":
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "."
    n_runs = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    runs = [nsga2(seed=sd) for sd in range(n_runs)]
    merged = S.Archive()
    for a in runs:
        for f1, f2, perm in a.items:
            merged.add(f1, f2, perm)
    S.save_front_csv(merged.front(), os.path.join(out_dir, "frente_nsga2.csv"))
    with open(os.path.join(out_dir, "corridas_nsga2.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["corrida", "n_puntos", "tiempo_s"])
        for k, a in enumerate(runs):
            S.save_front_csv(a.items, os.path.join(out_dir, f"frente_nsga2_corrida{k}.csv"))
            w.writerow([k, len(a.items), f"{a.elapsed:.2f}"])
    print(f"Frente fusionado NSGA-II: {len(merged.items)} puntos -> {out_dir}")
