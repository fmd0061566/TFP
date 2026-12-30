"""
SSA (Pang et al. 2018) adaptado al caso real (UCN, Capstone 2026-2): 101 estudiantes, 36 proyectos, 13 tutores.
Diferencias respecto del caso ilustrativo (ssa_tfp.py):
  * Equipos de 2 a 3: se agregan estudiantes ficticios (dummies) hasta completar 36x3 plazas; un equipo con
    2 dummies (o con <2 estudiantes) se penaliza.
  * Estudiantes 'fijados' permanecen en su proyecto: la permutacion cubre solo las plazas libres.
  * Cada proyecto tiene Guia y Corrector; carga del tutor = W_GUIA*esfuerzo (Guia) + W_CORR*esfuerzo (Corrector).
  * La asignacion de tutores ya no se decodifica por enumeracion (no es tratable con 13 tutores y 36 proyectos): es
    parte de la solucion y se modifica con movimientos que conservan capacidad y compatibilidad.
Objetivos (a minimizar): f1 = -(puntaje de preferencias 3/2/1), f2 = sum_t |carga_t - carga media|.
Uso: python ssa_real.py <instancia_real.json> <carpeta_salida> [n_corridas] [iter_por_direccion] [n_direcciones]
"""
import csv, json, math, os, random, sys, time, collections as C
import numpy as np
try:
    from scipy.optimize import milp, LinearConstraint, Bounds
except ImportError:          # scipy < 1.9: se usa una asignacion por emparejamiento (sin MILP)
    milp = None

INST = json.load(open(sys.argv[1])) if len(sys.argv) > 1 and __name__ == "__main__" else None


class Problem:
    def __init__(self, inst):
        self.inst = inst
        st = inst["estudiantes"]; self.NS = len(st)
        self.pids = inst["proyectos"]; self.NJ = len(self.pids); pidx = {p: k for k, p in enumerate(self.pids)}
        self.tut = [t["id"] for t in inst["tutores"]]; self.NT = len(self.tut); tix = {t: k for k, t in enumerate(self.tut)}
        self.apoyo = [t["tipo"] == "APOYO" for t in inst["tutores"]]
        self.wG, self.wC = inst["w_guia"], inst["w_corr"]
        self.capG, self.capC = inst["cap_guia"], inst["cap_corr"]
        self.capC_t = [inst.get("cap_corr_apoyo", self.capC) if t["tipo"] == "APOYO" else self.capC for t in inst["tutores"]]
        self.f2_set = [k for k, t in enumerate(inst["tutores"]) if inst.get("apoyo_en_f2", True) or t["tipo"] != "APOYO"]
        self.dyn_mean = not inst.get("apoyo_en_f2", True)        # sin APOYO la carga media depende de las decisiones
        self.R = [[0] * self.NJ for _ in range(self.NS)]
        for i, s in enumerate(st):
            for k, p in enumerate(s["prefs"]):
                self.R[i][pidx[p]] = 3 - k
        self.theta = [s["theta"] for s in st]; self.prac = [s["practica"] for s in st]
        self.guia_ok = [[tix[t] for t in inst["guia_ok"][str(p)]] for p in self.pids]
        self.guia_set = [set(g) for g in self.guia_ok]
        # compatibilidad del corrector: libre (cualquier tutor) o igual a la del guia (APOYO siempre permitido)
        self.corr_set = [set(g) | {k for k in range(len(self.tut)) if self.apoyo[k]} if inst.get("corr_estricto") else set(range(len(self.tut)))
                         for g in self.guia_ok]
        self.career = [s["carrera"] for s in st]
        # fijados
        self.pin = [[] for _ in range(self.NJ)]
        for i, s in enumerate(st):
            if s["fijado"]:
                self.pin[pidx[s["actual"]]].append(i)
        self.free_students = [i for i, s in enumerate(st) if not s["fijado"]]
        free_slots = [3 - len(self.pin[j]) for j in range(self.NJ)]
        self.slot_proj = [j for j in range(self.NJ) for _ in range(free_slots[j])]
        self.NF = len(self.slot_proj)
        self.n_dummy = self.NF - len(self.free_students)
        assert self.n_dummy >= 0
        self.items0 = self.free_students + [self.NS + d for d in range(self.n_dummy)]
        # agregados de los fijados
        self.p_n = [len(self.pin[j]) for j in range(self.NJ)]
        self.p_sc = [sum(self.R[i][j] for i in self.pin[j]) for j in range(self.NJ)]
        self.p_ef = [sum(self.theta[i] for i in self.pin[j]) for j in range(self.NJ)]
        self.p_pr = [sum(self.prac[i] for i in self.pin[j]) for j in range(self.NJ)]
        self.mean_load = (self.wG + self.wC) * sum(self.theta) / self.NT
        self.tut0 = self._feasible_tutors()

    def _match(self, allowed, caps, rng):
        """Asigna cada proyecto a un tutor permitido respetando capacidades (caminos aumentantes)."""
        NJ, NT = self.NJ, self.NT; owner = [[] for _ in range(NT)]; res = [None] * NJ
        def try_j(j, seen):
            opts = list(allowed[j]); rng.shuffle(opts)
            for t in opts:
                if t in seen: continue
                seen.add(t)
                if len(owner[t]) < caps[t]: owner[t].append(j); res[j] = t; return True
                for j2 in list(owner[t]):
                    if try_j(j2, seen): owner[t].remove(j2); owner[t].append(j); res[j] = t; return True
            return False
        order = list(range(NJ)); rng.shuffle(order)
        for j in order:
            if not try_j(j, set()): return None
        return res

    def _feasible_tutors_nomilp(self, seed=0):
        import random
        rng = random.Random(seed); NJ, NT = self.NJ, self.NT
        for _ in range(2000):
            G = self._match([self.guia_set[j] for j in range(NJ)], [self.capG] * NT, rng)
            if G is None: continue
            Cc = self._match([[t for t in self.corr_set[j] if t != G[j]] for j in range(NJ)], self.capC_t, rng)
            if Cc is not None: return G, Cc
        raise AssertionError("tutores infactibles con esta capacidad/compatibilidad")

    def _feasible_tutors(self, seed=0):
        if milp is None: return self._feasible_tutors_nomilp(seed)
        NJ, NT = self.NJ, self.NT; nv = 2 * NJ * NT; ix = lambda r, j, t: (r * NJ + j) * NT + t
        rows, lo, hi = [], [], []
        def row(c, l, h):
            r = np.zeros(nv)
            for k, v in c: r[k] = v
            rows.append(r); lo.append(l); hi.append(h)
        ub = np.ones(nv)
        for j in range(NJ):
            for t in range(NT):
                if t not in self.guia_set[j]: ub[ix(0, j, t)] = 0
                if t not in self.corr_set[j]: ub[ix(1, j, t)] = 0
            row([(ix(0, j, t), 1) for t in range(NT)], 1, 1); row([(ix(1, j, t), 1) for t in range(NT)], 1, 1)
            for t in range(NT): row([(ix(0, j, t), 1), (ix(1, j, t), 1)], 0, 1)
        for t in range(NT):
            row([(ix(0, j, t), 1) for j in range(NJ)], 0, self.capG); row([(ix(1, j, t), 1) for j in range(NJ)], 0, self.capC_t[t])
        rng = np.random.default_rng(seed)
        res = milp(rng.random(nv), constraints=LinearConstraint(np.array(rows), lo, hi),
                   integrality=np.ones(nv), bounds=Bounds(np.zeros(nv), ub))
        assert res.status == 0, "tutores infactibles con esta capacidad/compatibilidad"
        x = np.round(res.x).astype(int)
        G = [next(t for t in range(NT) if x[ix(0, j, t)]) for j in range(NJ)]
        Cc = [next(t for t in range(NT) if x[ix(1, j, t)]) for j in range(NJ)]
        return G, Cc

    # ------------------------------------------------------------------ evaluacion
    def evaluate(self, items, G, Cc):
        NJ, NS, R = self.NJ, self.NS, self.R
        n, sc, ef, pr = self.p_n[:], self.p_sc[:], self.p_ef[:], self.p_pr[:]
        for k, it in enumerate(items):
            if it < NS:
                j = self.slot_proj[k]
                n[j] += 1; sc[j] += R[it][j]; ef[j] += self.theta[it]; pr[j] += self.prac[it]
        v = 0
        for j in range(NJ):
            if n[j] < 2: v += 2 - n[j]
            need = 2 if n[j] >= 2 else n[j]
            if pr[j] < need: v += need - pr[j]
        lam = [0.0] * self.NT
        for j in range(NJ):
            lam[G[j]] += self.wG * ef[j]; lam[Cc[j]] += self.wC * ef[j]
        if self.dyn_mean:
            m = sum(lam[t] for t in self.f2_set) / len(self.f2_set)
        else:
            m = self.mean_load
        return -sum(sc), sum(abs(lam[t] - m) for t in self.f2_set), v

    # ------------------------------------------------------------------ vecindad
    def neighbor(self, state, rng):
        items, G, Cc = state
        if rng.random() < 0.7:
            return self._swap_students(items, G, Cc, rng)
        for _ in range(8):
            j = rng.randrange(self.NJ); role = rng.random() < 0.5     # True = Guia
            if rng.random() < 0.5:                                    # intercambio de tutor entre proyectos
                m = rng.randrange(self.NJ)
                if m == j: continue
                if role:
                    a, b = G[j], G[m]
                    if a == b or b not in self.guia_set[j] or a not in self.guia_set[m] or b == Cc[j] or a == Cc[m]: continue
                    G2 = G[:]; G2[j], G2[m] = b, a; return items, G2, Cc
                a, b = Cc[j], Cc[m]
                if a == b or b == G[j] or a == G[m] or b not in self.corr_set[j] or a not in self.corr_set[m]: continue
                C2 = Cc[:]; C2[j], C2[m] = b, a; return items, G, C2
            else:                                                     # reasignar a un tutor con capacidad
                t = rng.randrange(self.NT)
                if role:
                    if t not in self.guia_set[j] or t == G[j] or t == Cc[j]: continue
                    if sum(1 for x in G if x == t) >= self.capG: continue
                    G2 = G[:]; G2[j] = t; return items, G2, Cc
                if t == Cc[j] or t == G[j] or t not in self.corr_set[j]: continue
                if sum(1 for x in Cc if x == t) >= self.capC_t[t]: continue
                C2 = Cc[:]; C2[j] = t; return items, G, C2
        return self._swap_students(items, G, Cc, rng)

    def _swap_students(self, items, G, Cc, rng):
        a = rng.randrange(self.NF)
        b = rng.randrange(self.NF)
        while self.slot_proj[a] == self.slot_proj[b]:
            b = rng.randrange(self.NF)
        new = items[:]; new[a], new[b] = new[b], new[a]
        return new, G, Cc

    def random_state(self, rng, tutor_moves=150):
        items = self.items0[:]; rng.shuffle(items)
        st = (items, self.tut0[0][:], self.tut0[1][:])
        for _ in range(tutor_moves):
            nb = self.neighbor(st, rng)
            if nb[0] is items or nb[0] == st[0]: st = nb          # solo movimientos de tutor
        return (items, st[1], st[2])


class Archive:
    TOL = 1e-9
    def __init__(self): self.items = []
    @classmethod
    def dominates(cls, a, b):
        t = cls.TOL
        return a[0] <= b[0] + t and a[1] <= b[1] + t and (a[0] < b[0] - t or a[1] < b[1] - t)
    def add(self, f1, f2, state):
        new = (f1, f2)
        for it in self.items:
            if (abs(it[0] - f1) < self.TOL and abs(it[1] - f2) < self.TOL) or self.dominates(it, new): return False
        self.items = [it for it in self.items if not self.dominates(new, it)]
        self.items.append((f1, f2, (state[0][:], state[1][:], state[2][:]))); return True
    def front(self): return sorted(self.items, key=lambda t: t[0])


def ssa(P, max_iter=60000, n_dir=11, cooling=0.98, n_cool=300, penalty=0.25, seed=0, verbose=True):
    rng = random.Random(seed)
    ips = max(1, max_iter // n_cool)                   # iteraciones por temperatura (300 enfriamientos en total)
    sample = [P.evaluate(*P.random_state(rng)) for _ in range(3000)]
    f1s = [x[0] for x in sample]; f2s = [x[1] for x in sample]
    lo1, sc1 = min(f1s), (max(f1s) - min(f1s)) or 1.0; lo2, sc2 = min(f2s), (max(f2s) - min(f2s)) or 1.0
    alphas = [k / (n_dir - 1) for k in range(n_dir)]
    z = lambda a, f1, f2: a * (f1 - lo1) / sc1 + (1 - a) * (f2 - lo2) / sc2
    s0 = P.random_state(rng); e0 = P.evaluate(*s0)
    arch = Archive()
    if e0[2] == 0: arch.add(e0[0], e0[1], s0)
    cur = [s0] * n_dir; cz = [z(a, e0[0], e0[1]) + penalty * e0[2] for a in alphas]
    T = [1.618 * max(z(a, e0[0], e0[1]), 0.1) for a in alphas]
    t0 = time.time(); ne = 0
    for it in range(1, max_iter + 1):
        for d, a in enumerate(alphas):
            nb = P.neighbor(cur[d], rng); f1, f2, v = P.evaluate(*nb); ne += 1
            if v == 0: arch.add(f1, f2, nb)
            zn = z(a, f1, f2) + penalty * v; dz = zn - cz[d]
            if dz < 0 or rng.random() <= math.exp(-dz / T[d]):
                cur[d], cz[d] = nb, zn
        if it % ips == 0: T = [t * cooling for t in T]
    arch.elapsed = time.time() - t0
    if verbose: print(f"[seed {seed}] evaluaciones={ne} tiempo={arch.elapsed:.1f}s |archivo|={len(arch.items)}", flush=True)
    return arch


def decode(P, state):
    """Devuelve filas legibles: proyecto, estudiantes, guia, corrector (identificadores anonimos)."""
    items, G, Cc = state
    teams = [list(P.pin[j]) for j in range(P.NJ)]
    for k, it in enumerate(items):
        if it < P.NS: teams[P.slot_proj[k]].append(it)
    return teams, G, Cc


def save_front(P, front, path):
    sid = [s["id"] for s in P.inst["estudiantes"]]
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["obj1", "f2", "solucion"])
        for f1, f2, stt in front:
            teams, G, Cc = decode(P, stt)
            enc = " | ".join(f"P{P.pids[j]}:{'-'.join(sid[i] for i in teams[j])}@G{P.tut[G[j]]}/C{P.tut[Cc[j]]}"
                             for j in range(P.NJ))
            w.writerow([f"{-f1:.6f}", f"{f2:.6f}", enc])


if __name__ == "__main__":
    out = sys.argv[2]; n_runs = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    n_it = int(sys.argv[4]) if len(sys.argv) > 4 else 60000
    n_dir = int(sys.argv[5]) if len(sys.argv) > 5 else 11
    os.makedirs(out, exist_ok=True)
    P = Problem(INST)
    print(f"plazas libres={P.NF}, estudiantes libres={len(P.free_students)}, dummies={P.n_dummy}, carga media={P.mean_load:.3f}")
    runs = [ssa(P, max_iter=n_it, n_dir=n_dir, seed=s) for s in range(n_runs)]
    merged = Archive()
    for a in runs:
        for f1, f2, stt in a.items: merged.add(f1, f2, stt)
    save_front(P, merged.front(), os.path.join(out, "frente_ssa_real.csv"))
    with open(os.path.join(out, "corridas_ssa_real.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["corrida", "n_puntos", "tiempo_s"])
        for k, a in enumerate(runs):
            save_front(P, a.items, os.path.join(out, f"frente_ssa_real_corrida{k}.csv")); w.writerow([k, len(a.items), f"{a.elapsed:.1f}"])
    print("frente fusionado:", len(merged.items), "puntos")
    for f1, f2, _ in merged.front(): print(f"  puntaje={-f1:6.0f}  F2={f2:.3f}")
