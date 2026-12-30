"""
Auditoria independiente de un frente del caso real: recalcula F1 y F2 desde la solucion decodificada (CSV) y
verifica equipos de 2-3, fijados, practica, compatibilidad Guia/Corrector, capacidades y Guia != Corrector.
Uso: python auditar_frente.py <instancia.json> <frente_ssa_real.csv>
"""
import csv, json, re, sys, collections as C
I = json.load(open(sys.argv[1])); rows = list(csv.DictReader(open(sys.argv[2])))
st = {s["id"]: s for s in I["estudiantes"]}; T = {t["id"]: t for t in I["tutores"]}
ok_all = True
for r in rows:
    size, E, prac, score, G, Co = {}, {}, {}, 0, {}, {}
    seen = []
    for blk in r["solucion"].split(" | "):
        m = re.match(r"P(\d+):([^@]*)@G(T\d+)/C(T\d+)", blk); p = int(m.group(1)); mem = [x for x in m.group(2).split("-") if x]
        size[p] = len(mem); E[p] = sum(st[x]["theta"] for x in mem); prac[p] = sum(st[x]["practica"] for x in mem)
        score += sum((3 - st[x]["prefs"].index(p)) for x in mem if p in st[x]["prefs"]); G[p], Co[p] = m.group(3), m.group(4); seen += mem
        for x in mem:
            if st[x]["fijado"] and st[x]["actual"] != p: ok_all = False; print("fijado violado", x)
    ok = sorted(seen) == sorted(st) and all(2 <= v <= 3 for v in size.values()) and all(prac[p] >= min(2, size[p]) for p in size)
    cg, cc = C.Counter(G.values()), C.Counter(Co.values())
    for t, n in cg.items(): ok &= n <= I["cap_guia"] and T[t]["tipo"] != "APOYO"
    for t, n in cc.items(): ok &= n <= (I.get("cap_corr_apoyo", I["cap_corr"]) if T[t]["tipo"] == "APOYO" else I["cap_corr"])
    for p in size:
        ok &= G[p] != Co[p] and G[p] in I["guia_ok"][str(p)]
        if I.get("corr_estricto"): ok &= Co[p] in I["guia_ok"][str(p)] or T[Co[p]]["tipo"] == "APOYO"
    lam = {t: 0.0 for t in T}
    for p in size: lam[G[p]] += I["w_guia"] * E[p]; lam[Co[p]] += I["w_corr"] * E[p]
    f_set = [t for t in T if I.get("apoyo_en_f2", True) or T[t]["tipo"] != "APOYO"]
    mean = sum(lam[t] for t in f_set) / len(f_set); f2 = sum(abs(lam[t] - mean) for t in f_set)
    good = ok and abs(score - float(r["obj1"])) < 1e-6 and abs(f2 - float(r["f2"])) < 1e-4
    ok_all &= good
    print(f"score {score:4d} (csv {float(r['obj1']):.0f})  F2 {f2:.4f} (csv {float(r['f2']):.4f})  factible={ok}  coincide={good}")
print("AUDITORIA:", "TODO OK" if ok_all else "HAY DIFERENCIAS")
