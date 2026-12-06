"""
EXPERIMENTOS DEL AG - AquaNorte S.A.C.
Cada configuración se ejecuta REPETICIONES veces con semillas distintas, porque
el AG es estocástico: se reporta promedio, desviación, mejor y % de corridas
que alcanzan el óptimo global (calculado con A*).
Salidas: carpeta resultados/ (CSV) y graficos/ (PNG).
"""
import csv
import math
import os
import statistics as st
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ag_rutas_chiclayo import (PARAMS, a_estrella, algoritmo_genetico, construir_problema,
                               fuerza_bruta, graficar_convergencia, graficar_rutas,
                               texto_ruta, vecino_mas_cercano, distancia_ruta)

REPETICIONES = 30

# Etapa 1 (tamizaje): cada parámetro se varía uno a la vez partiendo de esta
# configuración inicial. Etapa 2: se combinan los mejores valores -> PARAMS.
CONFIG_INICIAL = {
    "tam_poblacion": 100, "prob_cruce": 0.9, "prob_mutacion": 0.6,
    "tipo_mutacion": "inversion", "tam_torneo": 5, "elitismo": 2,
    "max_generaciones": 500, "limite_estancamiento": 50,
}
os.makedirs("resultados", exist_ok=True)
os.makedirs("graficos", exist_ok=True)


def guardar_csv(nombre, filas):
    with open(f"resultados/{nombre}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0].keys()))
        w.writeheader()
        w.writerows(filas)


def evaluar_config(matriz, optimo, etiqueta, valor, **kw):
    rs = [algoritmo_genetico(matriz, semilla=s, **kw) for s in range(REPETICIONES)]
    d = [r["distancia"] for r in rs]
    return {
        etiqueta: valor,
        "fitness_prom": round(st.mean(1 / x for x in d), 6),
        "dist_prom_km": round(st.mean(d), 2),
        "desv_km": round(st.stdev(d), 2),
        "mejor_km": round(min(d), 2),
        "peor_km": round(max(d), 2),
        "brecha_prom_%": round(100 * (st.mean(d) - optimo) / optimo, 2),
        "exito_%": round(100 * sum(abs(x - optimo) < 0.01 for x in d) / len(d), 1),
        "generaciones_prom": round(st.mean(r["generaciones"] for r in rs), 1),
        "tiempo_prom_s": round(st.mean(r["tiempo"] for r in rs), 4),
    }


def experimento(nombre, etiqueta, valores, matriz, optimo, param=None, **fijos):
    filas = []
    for v in valores:
        kw = {**CONFIG_INICIAL, **fijos}
        if param is not None:
            kw[param] = v
        filas.append(evaluar_config(matriz, optimo, etiqueta, v, **kw))
        print(f"  {nombre} {etiqueta}={v}: {filas[-1]['dist_prom_km']} km, "
              f"éxito {filas[-1]['exito_%']}%")
    guardar_csv(nombre, filas)
    return filas


def graficar_experimento(filas, etiqueta, titulo, archivo, optimo):
    xs = [str(f[etiqueta]) for f in filas]
    ys = [f["dist_prom_km"] for f in filas]
    es = [f["desv_km"] for f in filas]
    ex = [f["exito_%"] for f in filas]
    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    ax1.errorbar(xs, ys, yerr=es, marker="o", capsize=4, color="royalblue",
                 label="Distancia promedio ± desv.")
    ax1.axhline(optimo, color="red", linestyle=":", label=f"Óptimo ({optimo:.2f} km)")
    ax1.set_xlabel(etiqueta)
    ax1.set_ylabel("Distancia (km)")
    ax2 = ax1.twinx()
    ax2.bar(xs, ex, alpha=0.18, color="green", label="% corridas que hallan el óptimo")
    ax2.set_ylabel("Éxito (%)")
    ax2.set_ylim(0, 105)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right")
    ax1.set_title(titulo)
    ax1.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"graficos/{archivo}", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    t_total = time.perf_counter()

    # ---------------- Escenario principal: 10 puntos ----------------
    nodos10, m10 = construir_problema(10)
    fb10 = fuerza_bruta(m10)
    ae10 = a_estrella(m10)
    nn10 = vecino_mas_cercano(m10)
    with open("resultados/proceso_evolutivo_10.txt", "w", encoding="utf-8") as log:
        log.write("LOG DEL PROCESO EVOLUTIVO - escenario 10 puntos (top 5 por generación)\n")
        log.write(f"Parámetros: {PARAMS}\n\n")
        ag10 = algoritmo_genetico(m10, semilla=7, log=log)
    print("10 puntos -> AG", round(ag10["distancia"], 2), "óptimo", round(fb10["distancia"], 2))

    # matriz de distancias y tabla de nodos
    with open("resultados/matriz_distancias_10.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([""] + [n["nombre"] for n in nodos10])
        for i, fila in enumerate(m10):
            w.writerow([nodos10[i]["nombre"]] + [f"{x:.2f}" for x in fila])
    guardar_csv("nodos_25", [{"nodo": i, "nombre": n["nombre"], "lat": n["lat"], "lon": n["lon"]}
                             for i, n in enumerate(construir_problema(25)[0])])

    # población inicial y final (para el informe)
    guardar_csv("poblacion_inicial_10", [
        {"individuo": i + 1, "cromosoma": str(ind),
         "distancia_km": round(distancia_ruta(ind, m10), 2),
         "fitness": round(1 / distancia_ruta(ind, m10), 6)}
        for i, ind in enumerate(ag10["poblacion_inicial"][:10])])
    guardar_csv("poblacion_final_10", [
        {"puesto": i + 1, "cromosoma": str(ind), "distancia_km": round(d, 2),
         "fitness": round(1 / d, 6)}
        for i, (ind, d) in enumerate(ag10["poblacion_final"][:10])])

    graficar_convergencia(ag10, "graficos/convergencia_10.png", optimo=fb10["distancia"])
    graficar_rutas(nodos10, [
        ("Ruta AG (= óptimo)", ag10["ruta"], {"color": "royalblue", "linewidth": 2.5}),
        ("Vecino más cercano", nn10["ruta"], {"color": "orange", "linestyle": "--", "linewidth": 1.8}),
    ], f"10 puntos: AG {ag10['distancia']:.2f} km vs Vecino más cercano "
       f"{nn10['distancia']:.2f} km", "graficos/mapa_10.png")

    # ---------------- Escenario de calibración: 25 puntos ----------------
    nodos25, m25 = construir_problema(25)
    ae25 = a_estrella(m25, limite_seg=900)
    opt25 = ae25["distancia"]
    print("25 puntos -> óptimo A*", round(opt25, 2), f"({ae25['tiempo']:.1f} s)")

    print("Experimentos de parámetros (25 puntos):")
    e1 = experimento("exp1_poblacion", "Población", [10, 30, 50, 100, 150, 200], m25, opt25,
                     param="tam_poblacion")
    e2 = experimento("exp2_cruce", "Pc", [0.6, 0.7, 0.8, 0.9, 1.0], m25, opt25,
                     param="prob_cruce")
    e3 = experimento("exp3_mutacion", "Pm", [0.0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0], m25, opt25,
                     param="prob_mutacion")
    e4 = experimento("exp4_tipo_mutacion", "Tipo de mutación", ["swap", "inversion"], m25, opt25,
                     param="tipo_mutacion")
    e5 = experimento("exp5_torneo", "Torneo (k)", [2, 3, 5, 8, 10, 15], m25, opt25,
                     param="tam_torneo")
    e6 = experimento("exp6_elitismo", "Elitismo", [0, 1, 2, 5, 10], m25, opt25,
                     param="elitismo")
    e7 = experimento("exp7_early_stopping", "Límite sin mejora", [10, 25, 50, 100, 200], m25,
                     opt25, param="limite_estancamiento")
    e7.append(evaluar_config(m25, opt25, "Límite sin mejora", "sin early stopping (500 gen)",
                             early_stopping=False, **CONFIG_INICIAL))
    guardar_csv("exp7_early_stopping", e7)

    for filas, et, tit, arch in [
        (e1, "Población", "Exp. 1 - Tamaño de la población", "exp1_poblacion.png"),
        (e2, "Pc", "Exp. 2 - Probabilidad de cruce", "exp2_cruce.png"),
        (e3, "Pm", "Exp. 3 - Probabilidad de mutación", "exp3_mutacion.png"),
        (e5, "Torneo (k)", "Exp. 5 - Tamaño del torneo", "exp5_torneo.png"),
        (e6, "Elitismo", "Exp. 6 - Número de élites", "exp6_elitismo.png"),
    ]:
        graficar_experimento(filas, et, tit, arch, opt25)

    # Etapa 2: configuración inicial vs configuración final calibrada (PARAMS)
    etapa2 = [evaluar_config(m25, opt25, "Configuración", "inicial", **CONFIG_INICIAL),
              evaluar_config(m25, opt25, "Configuración", "final (calibrada)")]
    guardar_csv("etapa2_configuracion_final", etapa2)
    print("Etapa 2:", etapa2)

    rs25 = [algoritmo_genetico(m25, semilla=s) for s in range(REPETICIONES)]
    mejor25 = min(rs25, key=lambda r: r["distancia"])
    nn25 = vecino_mas_cercano(m25)
    graficar_convergencia(mejor25, "graficos/convergencia_25.png", optimo=opt25)
    graficar_rutas(nodos25, [
        ("Ruta AG", mejor25["ruta"], {"color": "royalblue", "linewidth": 2.5}),
        ("Vecino más cercano", nn25["ruta"], {"color": "orange", "linestyle": "--", "linewidth": 1.8}),
    ], f"25 puntos: AG {mejor25['distancia']:.2f} km vs Vecino más cercano "
       f"{nn25['distancia']:.2f} km", "graficos/mapa_25.png")

    # ---------------- Comparación con otros algoritmos y escalabilidad ----------------
    print("Comparación de algoritmos:")
    comp = []
    escenarios = [("10 distritos", 10, False), ("15 distritos", 15, False),
                  ("25 distritos", 25, False), ("50 bodegas urbanas", 50, True)]
    # tiempo por ruta evaluada en fuerza bruta (para estimar escenarios grandes)
    seg_por_ruta = fb10["tiempo"] / fb10["evaluadas"]
    for nombre, n, urb in escenarios:
        nodos, m = construir_problema(n, urbano=urb)
        ae = ae10 if n == 10 else (ae25 if n == 25 and not urb else a_estrella(m, limite_seg=300))
        opt = ae["distancia"]
        nn = vecino_mas_cercano(m)
        rs = [algoritmo_genetico(m, semilla=s) for s in range(REPETICIONES)]
        d = [r["distancia"] for r in rs]
        rutas_totales = math.factorial(n) / 2
        fila = {
            "escenario": nombre, "n_puntos": n,
            "optimo_km": round(opt, 2) if opt else "no hallado",
            "AG_mejor_km": round(min(d), 2), "AG_prom_km": round(st.mean(d), 2),
            "AG_exito_%": round(100 * sum(abs(x - opt) < 0.01 for x in d) / len(d), 1) if opt else "—",
            "AG_tiempo_prom_s": round(st.mean(r["tiempo"] for r in rs), 4),
            "VMC_km": round(nn["distancia"], 2), "VMC_tiempo_s": round(nn["tiempo"], 5),
            "Astar_km": round(opt, 2) if opt else "no terminó",
            "Astar_tiempo_s": round(ae["tiempo"], 3), "Astar_estados": ae["expandidos"],
            "FB_rutas": f"{rutas_totales:.3g}",
            "FB_tiempo_s": round(fb10["tiempo"], 2) if n == 10 else
            f"estimado {rutas_totales * seg_por_ruta:.3g}",
        }
        comp.append(fila)
        print("  ", fila)
        if urb:
            mejor = min(rs, key=lambda r: r["distancia"])
            graficar_rutas(nodos, [
                ("Ruta AG", mejor["ruta"], {"color": "royalblue", "linewidth": 2}),
                ("Vecino más cercano", nn["ruta"], {"color": "orange", "linestyle": "--",
                                                    "linewidth": 1.4}),
            ], f"50 bodegas urbanas: AG {mejor['distancia']:.2f} km vs VMC {nn['distancia']:.2f} km",
                "graficos/mapa_50.png", etiquetas_cortas=True)
    guardar_csv("comparacion_algoritmos", comp)

    # gráfica de tiempos (escala log)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    xs = [c["n_puntos"] for c in comp]
    ax.plot(xs, [c["AG_tiempo_prom_s"] for c in comp], "o-", label="AG (promedio)")
    ax.plot(xs, [c["Astar_tiempo_s"] for c in comp], "s-", label="A* (heurística MST)")
    for c in comp:
        if c["Astar_km"] == "no terminó":
            ax.annotate("A* no terminó\n(detenido a los 300 s)", (c["n_puntos"], c["Astar_tiempo_s"]),
                        textcoords="offset points", xytext=(-110, -30), fontsize=8)
    ax.plot(xs, [max(c["VMC_tiempo_s"], 1e-5) for c in comp], "^-", label="Vecino más cercano")
    ax.set_yscale("log")
    ax.set_xlabel("Número de puntos de entrega")
    ax.set_ylabel("Tiempo (s, escala log)")
    ax.set_title("Escalabilidad: tiempo de cómputo por algoritmo")
    ax.grid(True, alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig("graficos/escalabilidad_tiempo.png", dpi=150)
    plt.close(fig)

    with open("resultados/rutas.txt", "w", encoding="utf-8") as f:
        f.write(f"Óptimo 10 puntos (fuerza bruta): {fb10['distancia']:.2f} km\n")
        f.write(texto_ruta(fb10["ruta"], nodos10) + "\n\n")
        f.write(f"AG 10 puntos: {ag10['distancia']:.2f} km, {ag10['generaciones']} generaciones, "
                f"{ag10['tiempo']:.4f} s\n{texto_ruta(ag10['ruta'], nodos10)}\n")
        f.write(f"Cromosoma: {ag10['ruta']}\n\n")
        f.write(f"Vecino más cercano 10 puntos: {nn10['distancia']:.2f} km\n"
                f"{texto_ruta(nn10['ruta'], nodos10)}\n\n")
        f.write(f"A* 10 puntos: {ae10['distancia']:.2f} km, {ae10['expandidos']} estados, "
                f"{ae10['tiempo']:.4f} s\n\n")
        f.write(f"Óptimo 25 puntos (A*): {opt25:.2f} km\n{texto_ruta(ae25['ruta'], nodos25)}\n\n")
        f.write(f"Mejor AG 25 puntos: {mejor25['distancia']:.2f} km\n"
                f"{texto_ruta(mejor25['ruta'], nodos25)}\n")
    print(f"Listo en {time.perf_counter() - t_total:.0f} s")
