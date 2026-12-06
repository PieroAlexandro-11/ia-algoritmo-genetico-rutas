# Optimización de rutas con Algoritmos Genéticos — Chiclayo

Trabajo del curso **Inteligencia Artificial (2026-II)** — USAT.

Caso: reparto de bidones de agua en Chiclayo modelado como **Problema del Viajante (TSP)**. Un algoritmo genético (selección por torneo, cruce OX, mutación swap/inversión, elitismo y *early stopping*) se compara con vecino más cercano, fuerza bruta y A*.

## Archivos
- `ag_rutas_chiclayo.py` — algoritmo genético y comparación.
- `experimentos.py` — experimentos de población, cruce, mutación, torneo, elitismo y escalabilidad.
- `etapa2_combinaciones.py` — búsqueda de la mejor combinación de parámetros.
- `interfaz_rutas.py` — interfaz gráfica.
- `graficos/`, `resultados/` — gráficas y CSV generados. `Informe/` y `Diapositivas/` — entrega.

## Ejecutar
```bash
pip install -r requirements.txt
python ag_rutas_chiclayo.py
python interfaz_rutas.py
```
