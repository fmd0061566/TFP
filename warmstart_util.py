"""Convierte una solucion decodificada del SSA (cadena 'P12:A1-A2@GT01/CT05 | ...') en valores iniciales (x,g,c,E,zg,zc,d)."""
import re

def to_start(P, I, sol):
    idx = {s["id"]: i for i, s in enumerate(I["estudiantes"])}; tix = {t: k for k, t in enumerate(P.tut)}
    x = {}; g = {}; c = {}; E = {}
    for blk in sol.split(" | "):
        m = re.match(r"P(\d+):([^@]*)@G(T\d+)/C(T\d+)", blk); j = P.pids.index(int(m.group(1)))
        mem = [idx[a] for a in m.group(2).split("-") if a]
        for i in mem: x[(i, j)] = 1
        g[(j, tix[m.group(3)])] = 1; c[(j, tix[m.group(4)])] = 1
        E[j] = sum(P.theta[i] for i in mem)
    load = [0.0] * P.NT
    for (j, t) in g: load[t] += P.wG * E[j]
    for (j, t) in c: load[t] += P.wC * E[j]
    d = [abs(l - P.mean_load) for l in load]
    score = sum(P.R[i][j] for (i, j) in x)
    return dict(x=x, g=g, c=c, E=E, d=d, score=score, f2=sum(d))
