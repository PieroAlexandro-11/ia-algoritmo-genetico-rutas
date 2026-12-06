"""
ETAPA 2 DE LA CALIBRACIÓN: se combinan los mejores valores de la etapa 1
(experimentos.py) y se elige la combinación final (escenario de 25 puntos,
30 repeticiones, óptimo 337.76 km hallado con A*).
"""
import csv
import statistics as st

from ag_rutas_chiclayo import algoritmo_genetico, construir_problema

OPTIMO_25 = 337.759
CANDIDATAS = {
    "A": dict(tam_poblacion=150, prob_cruce=0.9, prob_mutacion=0.8, tam_torneo=3,
              limite_estancamiento=200, max_generaciones=500),
    "B": dict(tam_poblacion=150, prob_cruce=0.9, prob_mutacion=0.8, tam_torneo=5,
              limite_estancamiento=200, max_generaciones=1000),
    "C": dict(tam_poblacion=150, prob_cruce=0.9, prob_mutacion=0.6, tam_torneo=5,
              limite_estancamiento=200, max_generaciones=1000),
    "D": dict(tam_poblacion=150, prob_cruce=0.7, prob_mutacion=0.8, tam_torneo=5,
              limite_estancamiento=200, max_generaciones=1000),
    "E (final)": dict(tam_poblacion=100, prob_cruce=0.9, prob_mutacion=0.8, tam_torneo=5,
                      limite_estancamiento=200, max_generaciones=1000),
}

if __name__ == "__main__":
    _, m = construir_problema(25)
    filas = []
    for nombre, cfg in CANDIDATAS.items():
        rs = [algoritmo_genetico(m, semilla=s, tipo_mutacion="inversion", elitismo=2, **cfg)
              for s in range(30)]
        d = [r["distancia"] for r in rs]
        fila = {"combinacion": nombre, **cfg,
                "dist_prom_km": round(st.mean(d), 2), "desv_km": round(st.stdev(d), 2),
                "exito_%": round(100 * sum(abs(x - OPTIMO_25) < 0.01 for x in d) / 30, 1),
                "generaciones_prom": round(st.mean(r["generaciones"] for r in rs), 1),
                "tiempo_prom_s": round(st.mean(r["tiempo"] for r in rs), 3)}
        filas.append(fila)
        print(fila)
    with open("resultados/etapa2_combinaciones.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0].keys()))
        w.writeheader()
        w.writerows(filas)
