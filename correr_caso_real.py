"""
Corre SOLO lo que falta del caso real, en paralelo (un proceso por nucleo) y con avance en pantalla.
Uso (desde Anaconda Prompt, en la carpeta del paquete):
    python correr_caso_real.py                    # 30 corridas, 100000 iter., 21 direcciones, cotas Gurobi 600 s
    python correr_caso_real.py 8 100000 21 300    # n_corridas iteraciones direcciones limite_Gurobi_s
Salida: resultados_usuario/caso_real_D1/ y resultados_usuario.zip
"""
import os, sys, time, csv, json, subprocess, shutil, multiprocessing as mp
HERE = os.path.dirname(os.path.abspath(__file__))
if os.path.exists(os.path.join(HERE, "instancia_D1.json")):      # el script esta dentro de caso_real/
    RC = HERE; HERE = os.path.dirname(HERE)
else:
    RC = os.path.join(HERE, "caso_real")
sys.path.insert(0, RC)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 30
ITER = int(sys.argv[2]) if len(sys.argv) > 2 else 100000
NDIR = int(sys.argv[3]) if len(sys.argv) > 3 else 21
TL = sys.argv[4] if len(sys.argv) > 4 else "600"
INST = os.path.join(RC, "instancia_D1.json")
OUT = os.path.join(HERE, "resultados_usuario"); DR = os.path.join(OUT, "caso_real_D1"); os.makedirs(DR, exist_ok=True)


def una_corrida(seed):
    import ssa_real as R
    P = R.Problem(json.load(open(INST)))
    t = time.time(); a = R.ssa(P, max_iter=ITER, n_dir=NDIR, seed=seed)
    return seed, a.items, time.time() - t


if __name__ == "__main__":
    import ssa_real as R
    P = R.Problem(json.load(open(INST)))
    print(f"{N} corridas en {min(N, os.cpu_count())} procesos ...", flush=True)
    t0 = time.time(); res = []
    with mp.get_context("spawn").Pool(min(N, os.cpu_count())) as pool:
        for seed, items, el in pool.imap_unordered(una_corrida, range(N)):
            res.append((seed, items, el)); print(f"  corrida {seed} lista ({len(res)}/{N}), {el:.0f} s, {len(items)} puntos", flush=True)
    res.sort(key=lambda r: r[0]); tot = time.time() - t0
    merged = R.Archive()
    for _, items, _ in res:
        for f1, f2, stt in items: merged.add(f1, f2, stt)
    R.save_front(P, merged.front(), os.path.join(DR, "frente_ssa_real.csv"))
    with open(os.path.join(DR, "corridas_ssa_real.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["corrida", "n_puntos", "tiempo_s"])
        for k, items, el in res:
            R.save_front(P, items, os.path.join(DR, f"frente_ssa_real_corrida{k}.csv")); w.writerow([k, len(items), f"{el:.1f}"])
    print(f"SSA listo en {tot:.0f} s (tiempo de pared). Frente fusionado: {len(merged.items)} puntos", flush=True)
    for f1, f2, _ in merged.front(): print(f"  puntaje={-f1:6.0f}  F2={f2:.3f}")
    aud = subprocess.run([sys.executable, "auditar_frente.py", INST, os.path.join(DR, "frente_ssa_real.csv")], cwd=RC, capture_output=True, text=True)
    open(os.path.join(OUT, "auditoria_real.txt"), "w").write(aud.stdout + aud.stderr)
    print(aud.stdout.strip().splitlines()[-1] if aud.stdout.strip() else aud.stderr[-500:], flush=True)
    print(f"\nCotas exactas con Gurobi (limite {TL} s por problema; hasta ~{2 * int(TL) // 60} min) ...", flush=True)
    g = subprocess.run([sys.executable, "cotas_gurobi_real.py", INST, TL, os.path.join(OUT, "cotas_gurobi_real.json")], cwd=RC, capture_output=True, text=True)
    open(os.path.join(OUT, "cotas_gurobi_real_log.txt"), "w").write(g.stdout + g.stderr); print(g.stdout[-800:] or g.stderr[-800:])
    c = list(csv.DictReader(open(os.path.join(DR, "corridas_ssa_real.csv"))))
    json.dump({"n_corridas": N, "iter": ITER, "direcciones": NDIR, "tiempo_pared_s": round(tot, 1),
               "tiempo_medio_corrida_s": round(sum(float(r["tiempo_s"]) for r in c) / len(c), 1), "nucleos": os.cpu_count(),
               "frente": [(-a, round(b, 4)) for a, b, _ in merged.front()]}, open(os.path.join(OUT, "resumen_caso_real.json"), "w"), indent=1)
    shutil.make_archive(os.path.join(HERE, "resultados_usuario"), "zip", OUT)
    print("\nListo. Envie resultados_usuario.zip")
