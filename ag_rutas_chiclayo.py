"""
===============================================================================
 OPTIMIZACIÓN DE RUTAS DE DISTRIBUCIÓN CON ALGORITMOS GENÉTICOS
 Caso: AquaNorte S.A.C. - reparto de bidones de agua de mesa (Chiclayo)
 Curso: Inteligencia Artificial - USAT
===============================================================================
Problema: un camión sale del almacén central, debe visitar una sola vez cada
punto de entrega (bodegas/minimarkets de distintos distritos) y volver al
almacén recorriendo la menor distancia posible (Problema del Viajante, TSP).

Este archivo contiene:
  0. Datos del problema (coordenadas y matriz de distancias)
  1. Parámetros del AG
  2-7. Algoritmo genético (cromosoma, población, fitness, torneo, cruce OX,
       mutación swap/inversión, elitismo, early stopping)
  8. Algoritmos de comparación: vecino más cercano, fuerza bruta y A*
  9. Ejecución principal: log por generación, resultados y gráficas
===============================================================================
"""
import heapq
import itertools
import math
import random
import time

import matplotlib
matplotlib.use("Agg")  # guarda gráficas en archivo, sin ventana
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# 0. DATOS DEL PROBLEMA
# ---------------------------------------------------------------------------
# Coordenadas referenciales (latitud, longitud) de la plaza o zona comercial
# de cada distrito de la provincia de Chiclayo/Lambayeque.
ALMACEN = {"nombre": "Almacén AquaNorte (Chiclayo)", "lat": -6.7714, "lon": -79.8409}

PUNTOS_BASE = [  # escenario principal: 10 puntos de entrega
    {"id": 1,  "nombre": "José Leonardo Ortiz", "lat": -6.7537, "lon": -79.8336},
    {"id": 2,  "nombre": "La Victoria",         "lat": -6.7900, "lon": -79.8380},
    {"id": 3,  "nombre": "Pimentel",            "lat": -6.8370, "lon": -79.9340},
    {"id": 4,  "nombre": "Lambayeque",          "lat": -6.7017, "lon": -79.9061},
    {"id": 5,  "nombre": "Pomalca",             "lat": -6.7690, "lon": -79.7800},
    {"id": 6,  "nombre": "Monsefú",             "lat": -6.8770, "lon": -79.8720},
    {"id": 7,  "nombre": "Reque",               "lat": -6.8650, "lon": -79.8170},
    {"id": 8,  "nombre": "Santa Rosa",          "lat": -6.8790, "lon": -79.9220},
    {"id": 9,  "nombre": "Picsi",               "lat": -6.7180, "lon": -79.7700},
    {"id": 10, "nombre": "San José",            "lat": -6.7700, "lon": -79.9680},
]

PUNTOS_EXTRA = [  # se agregan para los escenarios de 15 y 25 puntos
    {"id": 11, "nombre": "Ferreñafe",      "lat": -6.6390, "lon": -79.7890},
    {"id": 12, "nombre": "Tumán",          "lat": -6.7480, "lon": -79.7010},
    {"id": 13, "nombre": "Ciudad Eten",    "lat": -6.9070, "lon": -79.8640},
    {"id": 14, "nombre": "Mochumí",        "lat": -6.5450, "lon": -79.8640},
    {"id": 15, "nombre": "Pucalá",         "lat": -6.7790, "lon": -79.6100},
    {"id": 16, "nombre": "Túcume",         "lat": -6.5100, "lon": -79.8580},
    {"id": 17, "nombre": "Pátapo",         "lat": -6.7380, "lon": -79.6380},
    {"id": 18, "nombre": "Puerto Eten",    "lat": -6.9270, "lon": -79.8650},
    {"id": 19, "nombre": "Mórrope",        "lat": -6.5400, "lon": -80.0100},
    {"id": 20, "nombre": "Zaña",           "lat": -6.9220, "lon": -79.5850},
    {"id": 21, "nombre": "Cayaltí",        "lat": -6.8920, "lon": -79.5620},
    {"id": 22, "nombre": "Pueblo Nuevo",   "lat": -6.6300, "lon": -79.7300},
    {"id": 23, "nombre": "Mesones Muro",   "lat": -6.6600, "lon": -79.7400},
    {"id": 24, "nombre": "Lagunas (Mocupe)", "lat": -7.0020, "lon": -79.6290},
    {"id": 25, "nombre": "Chongoyape",     "lat": -6.6410, "lon": -79.3890},
]

def bodegas_urbanas(n, semilla=2026):
    """Escenario de gran escala: n bodegas clientes dentro del área urbana de
    Chiclayo - JLO - La Victoria (ubicaciones simuladas, semilla fija)."""
    rng = random.Random(semilla)
    return [{"id": i + 1, "nombre": f"Bodega {i + 1}",
             "lat": round(rng.uniform(-6.800, -6.735), 4),
             "lon": round(rng.uniform(-79.870, -79.815), 4)} for i in range(n)]


FACTOR_CIRCUITO = 1.30  # distancia por calles ≈ 1.3 × distancia en línea recta


def haversine_km(a, b):
    """Distancia en línea recta (km) entre dos puntos (lat, lon)."""
    r = 6371.0
    la1, lo1, la2, lo2 = map(math.radians, (a["lat"], a["lon"], b["lat"], b["lon"]))
    h = (math.sin((la2 - la1) / 2) ** 2
         + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2)
    return 2 * r * math.asin(math.sqrt(h))


def construir_problema(n_puntos=10, urbano=False):
    """Devuelve (nodos, matriz): nodo 0 = almacén, 1..n = puntos de entrega.
    urbano=True usa bodegas simuladas en el área urbana (escenario de gran escala)."""
    puntos = bodegas_urbanas(n_puntos) if urbano else (PUNTOS_BASE + PUNTOS_EXTRA)[:n_puntos]
    nodos = [ALMACEN] + puntos
    matriz = [[round(haversine_km(a, b) * FACTOR_CIRCUITO, 3) for b in nodos] for a in nodos]
    return nodos, matriz


# ---------------------------------------------------------------------------
# 1. PARÁMETROS DEL ALGORITMO GENÉTICO (valores elegidos tras experimentos)
# ---------------------------------------------------------------------------
PARAMS = {
    "tam_poblacion": 100,
    "prob_cruce": 0.9,
    "prob_mutacion": 0.8,        # probabilidad de mutar cada hijo
    "tipo_mutacion": "inversion",
    "tam_torneo": 5,
    "elitismo": 2,
    "max_generaciones": 1000,
    "limite_estancamiento": 200,  # early stopping: generaciones sin mejora
}


# ---------------------------------------------------------------------------
# 2. REPRESENTACIÓN Y POBLACIÓN INICIAL
# ---------------------------------------------------------------------------
def crear_individuo(n, rng):
    """Cromosoma = permutación de los puntos 1..n (orden de visita).
    El almacén (0) no forma parte del cromosoma: siempre es inicio y fin."""
    ind = list(range(1, n + 1))
    rng.shuffle(ind)
    return ind


def crear_poblacion(tam, n, rng):
    return [crear_individuo(n, rng) for _ in range(tam)]


# ---------------------------------------------------------------------------
# 3. FUNCIÓN DE APTITUD
# ---------------------------------------------------------------------------
def distancia_ruta(ruta, matriz):
    """Distancia total: almacén -> ruta -> almacén (km)."""
    d = matriz[0][ruta[0]] + matriz[ruta[-1]][0]
    for i in range(len(ruta) - 1):
        d += matriz[ruta[i]][ruta[i + 1]]
    return d


def fitness(ruta, matriz):
    """Se maximiza: a menor distancia, mayor aptitud."""
    return 1.0 / distancia_ruta(ruta, matriz)


# ---------------------------------------------------------------------------
# 4. SELECCIÓN POR TORNEO
# ---------------------------------------------------------------------------
def seleccion_torneo(poblacion, aptitudes, k, rng):
    idx = rng.sample(range(len(poblacion)), k)
    ganador = max(idx, key=lambda i: aptitudes[i])
    return poblacion[ganador]


# ---------------------------------------------------------------------------
# 5. CRUCE ORDENADO (OX)
# ---------------------------------------------------------------------------
def cruce_ox(p1, p2, rng):
    """Copia un tramo de p1 y completa con los genes de p2 en su orden,
    sin repetir. Garantiza que el hijo siga siendo una permutación válida."""
    n = len(p1)
    a, b = sorted(rng.sample(range(n), 2))
    hijo = [None] * n
    hijo[a:b + 1] = p1[a:b + 1]
    usados = set(hijo[a:b + 1])
    relleno = [g for g in p2 if g not in usados]
    pos = 0
    for i in range(n):
        if hijo[i] is None:
            hijo[i] = relleno[pos]
            pos += 1
    return hijo


# ---------------------------------------------------------------------------
# 6. MUTACIÓN: INTERCAMBIO (SWAP) E INVERSIÓN
# ---------------------------------------------------------------------------
def mutacion_swap(ind, prob, rng):
    ind = ind[:]
    if rng.random() < prob:
        i, j = rng.sample(range(len(ind)), 2)
        ind[i], ind[j] = ind[j], ind[i]
    return ind


def mutacion_inversion(ind, prob, rng):
    """Invierte el orden de un tramo de genes consecutivos (deshace cruces de ruta)."""
    ind = ind[:]
    if rng.random() < prob:
        i, j = sorted(rng.sample(range(len(ind)), 2))
        ind[i:j + 1] = ind[i:j + 1][::-1]
    return ind


MUTACIONES = {"swap": mutacion_swap, "inversion": mutacion_inversion}


# ---------------------------------------------------------------------------
# 7. CICLO EVOLUTIVO
# ---------------------------------------------------------------------------
def algoritmo_genetico(matriz, semilla=None, log=None, early_stopping=True, **kw):
    """Ejecuta el AG. Devuelve un diccionario con la mejor ruta y el historial.
    log: archivo abierto donde se escribe el detalle por generación (opcional)."""
    p = {**PARAMS, **kw}
    rng = random.Random(semilla)
    mutar = MUTACIONES[p["tipo_mutacion"]]
    n = len(matriz) - 1
    t0 = time.perf_counter()

    poblacion = crear_poblacion(p["tam_poblacion"], n, rng)
    mejor, mejor_dist = None, float("inf")
    hist_mejor, hist_prom, sin_mejora = [], [], 0
    poblacion_inicial = [ind[:] for ind in poblacion]

    for gen in range(p["max_generaciones"]):
        dists = [distancia_ruta(ind, matriz) for ind in poblacion]
        aptitudes = [1.0 / d for d in dists]

        i_best = min(range(len(dists)), key=dists.__getitem__)
        if dists[i_best] < mejor_dist - 1e-9:
            mejor_dist, mejor, sin_mejora = dists[i_best], poblacion[i_best][:], 0
        else:
            sin_mejora += 1
        hist_mejor.append(mejor_dist)
        hist_prom.append(sum(dists) / len(dists))

        if log is not None:
            log.write(f"--- GENERACIÓN {gen} ---\n")
            orden = sorted(range(len(poblacion)), key=dists.__getitem__)
            for r, i in enumerate(orden[:5], 1):  # top 5 de la generación
                log.write(f"  #{r} {[0] + poblacion[i] + [0]}  dist={dists[i]:.2f} km"
                          f"  fitness={aptitudes[i]:.5f}\n")
            log.write(f"  Mejor histórico: {mejor_dist:.2f} km | Promedio: {hist_prom[-1]:.2f} km"
                      f" | Sin mejora: {sin_mejora}/{p['limite_estancamiento']}\n\n")

        if early_stopping and sin_mejora >= p["limite_estancamiento"]:
            break

        # Sustitución: elitismo + hijos
        orden = sorted(range(len(poblacion)), key=dists.__getitem__)
        nueva = [poblacion[i][:] for i in orden[:p["elitismo"]]]
        while len(nueva) < p["tam_poblacion"]:
            p1 = seleccion_torneo(poblacion, aptitudes, p["tam_torneo"], rng)
            p2 = seleccion_torneo(poblacion, aptitudes, p["tam_torneo"], rng)
            if rng.random() < p["prob_cruce"]:
                h1, h2 = cruce_ox(p1, p2, rng), cruce_ox(p2, p1, rng)
            else:
                h1, h2 = p1[:], p2[:]
            nueva.append(mutar(h1, p["prob_mutacion"], rng))
            if len(nueva) < p["tam_poblacion"]:
                nueva.append(mutar(h2, p["prob_mutacion"], rng))
        poblacion = nueva

    dists = [distancia_ruta(ind, matriz) for ind in poblacion]
    return {
        "ruta": mejor, "distancia": mejor_dist, "fitness": 1.0 / mejor_dist,
        "generaciones": len(hist_mejor), "tiempo": time.perf_counter() - t0,
        "hist_mejor": hist_mejor, "hist_prom": hist_prom,
        "poblacion_inicial": poblacion_inicial,
        "poblacion_final": sorted(zip(poblacion, dists), key=lambda x: x[1]),
    }


# ---------------------------------------------------------------------------
# 8. ALGORITMOS DE COMPARACIÓN
# ---------------------------------------------------------------------------
def vecino_mas_cercano(matriz):
    """Heurística voraz: desde el almacén, ir siempre al punto no visitado más cercano."""
    t0 = time.perf_counter()
    n = len(matriz) - 1
    actual, ruta, pendientes = 0, [], set(range(1, n + 1))
    while pendientes:
        sig = min(pendientes, key=lambda j: matriz[actual][j])
        ruta.append(sig)
        pendientes.remove(sig)
        actual = sig
    return {"ruta": ruta, "distancia": distancia_ruta(ruta, matriz),
            "tiempo": time.perf_counter() - t0}


def fuerza_bruta(matriz):
    """Evalúa todas las permutaciones (n!). Solo viable para n pequeño."""
    t0 = time.perf_counter()
    n = len(matriz) - 1
    mejor, mejor_d, evaluadas = None, float("inf"), 0
    for perm in itertools.permutations(range(1, n + 1)):
        if perm[0] > perm[-1]:  # la ruta inversa tiene la misma distancia
            continue
        evaluadas += 1
        d = distancia_ruta(perm, matriz)
        if d < mejor_d:
            mejor, mejor_d = list(perm), d
    return {"ruta": mejor, "distancia": mejor_d, "tiempo": time.perf_counter() - t0,
            "evaluadas": evaluadas}


def _mst(nodos, matriz):
    """Costo del árbol de expansión mínima (Prim) sobre una lista de nodos."""
    if len(nodos) <= 1:
        return 0.0
    en_arbol = {nodos[0]}
    costo_min = {v: matriz[nodos[0]][v] for v in nodos[1:]}
    total = 0.0
    while costo_min:
        v = min(costo_min, key=costo_min.get)
        total += costo_min.pop(v)
        en_arbol.add(v)
        for u in costo_min:
            if matriz[v][u] < costo_min[u]:
                costo_min[u] = matriz[v][u]
    return total


def a_estrella(matriz, limite_estados=3_000_000, limite_seg=600):
    """A* sobre el espacio de estados (nodo actual, conjunto visitado).
    Heurística admisible: MST de los no visitados + conexión más barata del
    nodo actual y del almacén a ese conjunto. Encuentra la ruta óptima."""
    t0 = time.perf_counter()
    n = len(matriz) - 1
    completo = (1 << (n + 1)) - 1
    cache_mst = {}

    def h(actual, mask):
        pend = [v for v in range(1, n + 1) if not mask & (1 << v)]
        if not pend:
            return matriz[actual][0]
        if mask not in cache_mst:
            cache_mst[mask] = _mst(pend, matriz)
        return (cache_mst[mask] + min(matriz[actual][v] for v in pend)
                + min(matriz[v][0] for v in pend))

    inicio = (0, 1)  # (nodo actual, máscara de visitados) – el almacén es bit 0
    abiertos = [(h(0, 1), 0.0, 0, 1, (0,))]
    mejor_g = {inicio: 0.0}
    expandidos = 0
    while abiertos:
        f, g, actual, mask, camino = heapq.heappop(abiertos)
        if mask == completo and actual == 0 and len(camino) > 1:
            return {"ruta": list(camino[1:-1]), "distancia": g,
                    "tiempo": time.perf_counter() - t0, "expandidos": expandidos,
                    "completado": True}
        if g > mejor_g.get((actual, mask), float("inf")) + 1e-9:
            continue
        expandidos += 1
        if expandidos > limite_estados or time.perf_counter() - t0 > limite_seg:
            return {"ruta": None, "distancia": None, "tiempo": time.perf_counter() - t0,
                    "expandidos": expandidos, "completado": False}
        if mask == completo:  # todos visitados: volver al almacén
            ng = g + matriz[actual][0]
            heapq.heappush(abiertos, (ng, ng, 0, mask, camino + (0,)))
            continue
        for v in range(1, n + 1):
            if mask & (1 << v):
                continue
            nmask, ng = mask | (1 << v), g + matriz[actual][v]
            if ng < mejor_g.get((v, nmask), float("inf")) - 1e-9:
                mejor_g[(v, nmask)] = ng
                heapq.heappush(abiertos, (ng + h(v, nmask), ng, v, nmask, camino + (v,)))
    return {"ruta": None, "distancia": None, "tiempo": time.perf_counter() - t0,
            "expandidos": expandidos, "completado": False}


# ---------------------------------------------------------------------------
# 9. EJECUCIÓN PRINCIPAL
# ---------------------------------------------------------------------------
def texto_ruta(ruta, nodos):
    return " → ".join(["Almacén"] + [nodos[i]["nombre"] for i in ruta] + ["Almacén"])


def graficar_rutas(nodos, rutas, titulo, archivo, etiquetas_cortas=False):
    """rutas: lista de (etiqueta, ruta, estilo). etiquetas_cortas: solo el número del nodo."""
    plt.figure(figsize=(8, 8))
    for etiqueta, ruta, estilo in rutas:
        seq = [0] + ruta + [0]
        xs = [nodos[i]["lon"] for i in seq]
        ys = [nodos[i]["lat"] for i in seq]
        plt.plot(xs, ys, **estilo, label=etiqueta)
    for i, nd in enumerate(nodos):
        if i == 0:
            plt.scatter(nd["lon"], nd["lat"], s=220, marker="s", color="green", zorder=5,
                        label="Almacén")
        else:
            plt.scatter(nd["lon"], nd["lat"], s=60, color="black", zorder=5)
        texto = str(i) if etiquetas_cortas else f"{i}. {nd['nombre'].split(' (')[0]}"
        plt.annotate(texto if i else "Almacén",
                     (nd["lon"], nd["lat"]), textcoords="offset points", xytext=(6, 6),
                     fontsize=8)
    plt.xlabel("Longitud")
    plt.ylabel("Latitud")
    plt.title(titulo)
    plt.legend(loc="best", fontsize=9)
    plt.grid(True, alpha=0.3)
    plt.gca().set_aspect("equal", adjustable="datalim")
    plt.tight_layout()
    plt.savefig(archivo, dpi=150)
    plt.close()


def graficar_convergencia(res, archivo, optimo=None):
    plt.figure(figsize=(9, 5))
    plt.plot(res["hist_mejor"], label="Mejor distancia histórica", color="green", linewidth=2)
    plt.plot(res["hist_prom"], label="Distancia promedio de la población",
             linestyle="--", color="orange")
    if optimo is not None:
        plt.axhline(optimo, color="red", linestyle=":", label=f"Óptimo global ({optimo:.2f} km)")
    plt.xlabel(f"Generación (total ejecutadas: {res['generaciones']})")
    plt.ylabel("Distancia (km)")
    plt.title("Convergencia del Algoritmo Genético")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(archivo, dpi=150)
    plt.close()


if __name__ == "__main__":
    nodos, matriz = construir_problema(10)
    print("=" * 70)
    print(" AquaNorte S.A.C. - Optimización de ruta de reparto con AG")
    print("=" * 70)

    with open("proceso_evolutivo.txt", "w", encoding="utf-8") as log:
        log.write("LOG DEL PROCESO EVOLUTIVO (top 5 por generación)\n")
        log.write(f"Parámetros: {PARAMS}\n\n")
        ag = algoritmo_genetico(matriz, semilla=7, log=log)

    nn = vecino_mas_cercano(matriz)
    fb = fuerza_bruta(matriz)
    ae = a_estrella(matriz)

    print(f"\nAG               : {ag['distancia']:.2f} km  ({ag['tiempo']:.3f} s, "
          f"{ag['generaciones']} generaciones)")
    print(f"Vecino + cercano : {nn['distancia']:.2f} km  ({nn['tiempo']:.4f} s)")
    print(f"Fuerza bruta     : {fb['distancia']:.2f} km  ({fb['tiempo']:.2f} s, "
          f"{fb['evaluadas']:,} rutas evaluadas)")
    print(f"A* (MST)         : {ae['distancia']:.2f} km  ({ae['tiempo']:.3f} s, "
          f"{ae['expandidos']:,} estados expandidos)")
    print("\nMejor ruta AG:", texto_ruta(ag["ruta"], nodos))

    graficar_rutas(nodos, [
        ("Ruta AG", ag["ruta"], {"color": "royalblue", "linewidth": 2.5, "marker": "o"}),
        ("Vecino más cercano", nn["ruta"], {"color": "orange", "linestyle": "--", "linewidth": 1.8}),
    ], "Ruta de reparto AquaNorte: AG vs Vecino más cercano", "mapa_rutas.png")
    graficar_convergencia(ag, "convergencia_ag.png", optimo=fb["distancia"])
    print("\nGráficas guardadas: mapa_rutas.png, convergencia_ag.png")
    print("Detalle generacional: proceso_evolutivo.txt")
