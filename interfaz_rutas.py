"""
Interfaz gráfica moderna (estilo Dashboard SaaS) para el optimizador de rutas
de AquaNorte S.A.C. usando ag_rutas_chiclayo.py.
"""
import tkinter as tk
from tkinter import messagebox, ttk

import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from ag_rutas_chiclayo import (
    PARAMS,
    a_estrella,
    algoritmo_genetico,
    construir_problema,
    fuerza_bruta,
    texto_ruta,
    vecino_mas_cercano,
)

# Paleta de colores inspirada en el diseño moderno proporcionado
COLOR_TOPBAR = "#00A88F"       # Verde esmeralda superior
COLOR_SIDEBAR_NAV = "#2B1E66"  # Índigo oscuro vertical izquierdo
COLOR_SIDEBAR_SUB = "#F4F5F7"  # Gris claro para submenú / parámetros
COLOR_BG_MAIN = "#F8F9FA"      # Fondo principal
COLOR_CARD = "#FFFFFF"         # Tarjetas blancas
COLOR_ACCENT = "#00A88F"       # Acento esmeralda para bordes/botones activos
COLOR_TEXT_DARK = "#1E293B"
COLOR_TEXT_MUTED = "#64748B"
COLOR_BORDER = "#E2E8F0"
COLOR_PILL_BG = "#E0F2FE"
COLOR_PILL_FG = "#0369A1"


class AppRutasChiclayo:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("AquaNorte S.A.C. — Optimizador de Rutas con Algoritmos Genéticos")
        self.root.geometry("1340x820")
        self.root.minsize(1120, 700)
        self.root.configure(bg=COLOR_BG_MAIN)

        self.vars: dict[str, tk.StringVar] = {}
        self.vista_activa = tk.StringVar(value="mapa")
        self.ultimo_resultado: dict = {}

        self._configurar_estilos()
        self._construir_layout()
        self.ejecutar()

    def _configurar_estilos(self) -> None:
        style = ttk.Style()
        style.theme_use("clam")

        style.configure("TFrame", background=COLOR_BG_MAIN)
        style.configure("Card.TFrame", background=COLOR_CARD, relief="flat")
        style.configure("Sub.TFrame", background=COLOR_SIDEBAR_SUB)

        style.configure(
            "SubTitle.TLabel",
            background=COLOR_SIDEBAR_SUB,
            foreground=COLOR_TEXT_DARK,
            font=("Segoe UI", 12, "bold"),
        )
        style.configure(
            "SubSec.TLabel",
            background=COLOR_SIDEBAR_SUB,
            foreground=COLOR_TEXT_MUTED,
            font=("Segoe UI", 8, "bold"),
        )
        style.configure(
            "Param.TLabel",
            background=COLOR_SIDEBAR_SUB,
            foreground=COLOR_TEXT_DARK,
            font=("Segoe UI", 9),
        )
        style.configure(
            "CardTitle.TLabel",
            background=COLOR_CARD,
            foreground=COLOR_TEXT_DARK,
            font=("Segoe UI", 11, "bold"),
        )
        style.configure(
            "CardSub.TLabel",
            background=COLOR_CARD,
            foreground=COLOR_TEXT_MUTED,
            font=("Segoe UI", 9),
        )

        style.configure(
            "Accent.TButton",
            background=COLOR_ACCENT,
            foreground="white",
            font=("Segoe UI", 9, "bold"),
            borderwidth=0,
            padding=(12, 7),
        )
        style.map(
            "Accent.TButton",
            background=[("active", "#008F7A"), ("pressed", "#007A68")],
        )

        style.configure(
            "Secondary.TButton",
            background="#E2E8F0",
            foreground=COLOR_TEXT_DARK,
            font=("Segoe UI", 9),
            borderwidth=0,
            padding=(10, 6),
        )
        style.map(
            "Secondary.TButton",
            background=[("active", "#CBD5E1")],
        )

        # Estilo moderno para Treeview (tabla de secuencia de entrega)
        style.configure(
            "Modern.Treeview",
            background=COLOR_CARD,
            foreground=COLOR_TEXT_DARK,
            fieldbackground=COLOR_CARD,
            rowheight=28,
            font=("Segoe UI", 9),
            borderwidth=0,
        )
        style.configure(
            "Modern.Treeview.Heading",
            background="#F1F5F9",
            foreground=COLOR_TEXT_DARK,
            font=("Segoe UI", 9, "bold"),
            relief="flat",
        )
        style.map("Modern.Treeview", background=[("selected", "#E0F2FE")], foreground=[("selected", "#0F172A")])

    def _construir_layout(self) -> None:
        # 1. BARRA SUPERIOR (Topbar esmeralda)
        topbar = tk.Frame(self.root, bg=COLOR_TOPBAR, height=48)
        topbar.pack(side=tk.TOP, fill=tk.X)
        topbar.pack_propagate(False)

        tk.Label(
            topbar,
            text="  ◈  AquaNorte S.A.C.  |  Logística Inteligente Chiclayo",
            bg=COLOR_TOPBAR,
            fg="white",
            font=("Segoe UI", 11, "bold"),
        ).pack(side=tk.LEFT, padx=14)

        tk.Label(
            topbar,
            text="Algoritmo Genético (TSP)  •  IA USAT",
            bg=COLOR_TOPBAR,
            fg="#E6FFFA",
            font=("Segoe UI", 9),
        ).pack(side=tk.RIGHT, padx=18)

        # Contenedor inferior bajo el topbar
        body = tk.Frame(self.root, bg=COLOR_BG_MAIN)
        body.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        # 2. RAIL LATERAL IZQUIERDO (Índigo oscuro con íconos de navegación)
        rail = tk.Frame(body, bg=COLOR_SIDEBAR_NAV, width=54)
        rail.pack(side=tk.LEFT, fill=tk.Y)
        rail.pack_propagate(False)

        self.botones_rail: dict[str, tk.Button] = {}
        nav_items = [
            ("mapa", "🗺", "Mapa de Ruta"),
            ("conv", "📈", "Convergencia AG"),
            ("tabla", "📋", "Tabla de Paradas"),
        ]
        for clave, icono, tooltip in nav_items:
            btn = tk.Button(
                rail,
                text=icono,
                font=("Segoe UI Emoji", 14),
                bg=COLOR_SIDEBAR_NAV,
                fg="white",
                activebackground="#3E2C8F",
                activeforeground="white",
                bd=0,
                relief="flat",
                cursor="hand2",
                command=lambda c=clave: self._cambiar_vista(c),
            )
            btn.pack(fill=tk.X, pady=6, ipady=6)
            self.botones_rail[clave] = btn

        # 3. PANEL DE PARÁMETROS (Sub-sidebar gris claro)
        sub_sidebar = tk.Frame(body, bg=COLOR_SIDEBAR_SUB, width=265, highlightbackground=COLOR_BORDER, highlightthickness=1)
        sub_sidebar.pack(side=tk.LEFT, fill=tk.Y)
        sub_sidebar.pack_propagate(False)

        pad_sub = tk.Frame(sub_sidebar, bg=COLOR_SIDEBAR_SUB)
        pad_sub.pack(fill=tk.BOTH, expand=True, padx=14, pady=14)

        ttk.Label(pad_sub, text="Configuración AG", style="SubTitle.TLabel").pack(anchor=tk.W, pady=(0, 10))

        ttk.Label(pad_sub, text="ESCENARIO DE REPARTO", style="SubSec.TLabel").pack(anchor=tk.W, pady=(4, 4))
        self.combo_escenario = ttk.Combobox(
            pad_sub,
            state="readonly",
            font=("Segoe UI", 9),
            values=[
                "10 puntos (Distritos base)",
                "15 puntos (Distritos ampl.)",
                "25 puntos (Provincia ampl.)",
                "50 puntos (Bodegas urbanas)",
            ],
        )
        self.combo_escenario.current(0)
        self.combo_escenario.pack(fill=tk.X, pady=(0, 12))

        ttk.Label(pad_sub, text="PARÁMETROS EVOLUTIVOS", style="SubSec.TLabel").pack(anchor=tk.W, pady=(2, 6))

        campos = [
            ("Población", "tam_poblacion", str(PARAMS["tam_poblacion"])),
            ("Prob. Cruce (Pc)", "prob_cruce", str(PARAMS["prob_cruce"])),
            ("Prob. Mutación (Pm)", "prob_mutacion", str(PARAMS["prob_mutacion"])),
            ("Tamaño Torneo (k)", "tam_torneo", str(PARAMS["tam_torneo"])),
            ("Elitismo", "elitismo", str(PARAMS["elitismo"])),
            ("Máx. Generaciones", "max_generaciones", str(PARAMS["max_generaciones"])),
            ("Límite Estancamiento", "limite_estancamiento", str(PARAMS["limite_estancamiento"])),
            ("Semilla Aleatoria", "semilla", "7"),
        ]

        grid_params = tk.Frame(pad_sub, bg=COLOR_SIDEBAR_SUB)
        grid_params.pack(fill=tk.X)
        grid_params.columnconfigure(0, weight=1)

        for idx, (etiqueta, clave, defecto) in enumerate(campos):
            ttk.Label(grid_params, text=etiqueta, style="Param.TLabel").grid(row=idx, column=0, sticky=tk.W, pady=4)
            var = tk.StringVar(value=defecto)
            self.vars[clave] = var
            entry = tk.Entry(
                grid_params,
                textvariable=var,
                width=9,
                font=("Segoe UI", 9),
                bg="white",
                fg=COLOR_TEXT_DARK,
                relief="solid",
                bd=1,
                justify="right",
            )
            entry.grid(row=idx, column=1, sticky=tk.E, pady=4)

        ttk.Label(grid_params, text="Operador Mutación", style="Param.TLabel").grid(row=8, column=0, sticky=tk.W, pady=4)
        self.var_mutacion = tk.StringVar(value=PARAMS["tipo_mutacion"])
        combo_mut = ttk.Combobox(
            grid_params,
            state="readonly",
            width=8,
            font=("Segoe UI", 9),
            textvariable=self.var_mutacion,
            values=["inversion", "swap"],
        )
        combo_mut.grid(row=8, column=1, sticky=tk.E, pady=4)

        self.var_early = tk.BooleanVar(value=True)
        chk = tk.Checkbutton(
            pad_sub,
            text="Activar parada temprana (Early Stop)",
            variable=self.var_early,
            bg=COLOR_SIDEBAR_SUB,
            fg=COLOR_TEXT_DARK,
            activebackground=COLOR_SIDEBAR_SUB,
            font=("Segoe UI", 8),
            selectcolor="white",
        )
        chk.pack(anchor=tk.W, pady=(10, 12))

        ttk.Button(pad_sub, text="▶  Ejecutar Optimización", style="Accent.TButton", command=self.ejecutar).pack(
            fill=tk.X, pady=(0, 6)
        )
        ttk.Button(pad_sub, text="↺  Valores Calibrados", style="Secondary.TButton", command=self.restaurar).pack(
            fill=tk.X
        )

        # 4. ZONA CENTRAL + PANEL DERECHO DE TARJETAS
        workspace = tk.Frame(body, bg=COLOR_BG_MAIN)
        workspace.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Barra secundaria tipo breadcrumb / accesos rápidos
        breadcrumb = tk.Frame(workspace, bg="white", height=36, highlightbackground=COLOR_BORDER, highlightthickness=1)
        breadcrumb.pack(side=tk.TOP, fill=tk.X)
        breadcrumb.pack_propagate(False)

        self.lbl_breadcrumb = tk.Label(
            breadcrumb,
            text="Vistas rápidas:   🗺 Mapa de Ruta   ›   📈 Convergencia   ›   📋 Secuencia de Visita",
            bg="white",
            fg=COLOR_TEXT_MUTED,
            font=("Segoe UI", 8),
        )
        self.lbl_breadcrumb.pack(side=tk.LEFT, padx=14)

        # Contenedor dividido: Centro (visualización principal) y Derecha (tarjetas KPI)
        split_content = tk.Frame(workspace, bg=COLOR_BG_MAIN)
        split_content.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=14, pady=12)

        # Columna central
        col_centro = tk.Frame(split_content, bg=COLOR_BG_MAIN)
        col_centro.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 12))

        # Encabezado de la sección central + píldoras de cambio de vista
        header_centro = tk.Frame(col_centro, bg=COLOR_BG_MAIN)
        header_centro.pack(fill=tk.X, pady=(0, 8))

        self.lbl_titulo_vista = tk.Label(
            header_centro,
            text="Mapa de Distribución Óptima",
            bg=COLOR_BG_MAIN,
            fg=COLOR_TEXT_DARK,
            font=("Segoe UI", 14, "bold"),
        )
        self.lbl_titulo_vista.pack(side=tk.LEFT)

        pill_bar = tk.Frame(header_centro, bg=COLOR_BG_MAIN)
        pill_bar.pack(side=tk.RIGHT)

        self.botones_pill: dict[str, tk.Button] = {}
        for clave, texto in [("mapa", "Mapa"), ("conv", "Convergencia"), ("tabla", "Paradas")]:
            b = tk.Button(
                pill_bar,
                text=texto,
                font=("Segoe UI", 8, "bold"),
                bd=0,
                padx=12,
                pady=4,
                cursor="hand2",
                command=lambda c=clave: self._cambiar_vista(c),
            )
            b.pack(side=tk.LEFT, padx=3)
            self.botones_pill[clave] = b

        # Contenedor blanco principal con borde sutil
        self.card_principal = tk.Frame(
            col_centro, bg=COLOR_CARD, highlightbackground=COLOR_BORDER, highlightthickness=1
        )
        self.card_principal.pack(fill=tk.BOTH, expand=True)

        # Vistas intercambiables dentro de card_principal
        self.frame_mapa = tk.Frame(self.card_principal, bg=COLOR_CARD)
        self.fig_mapa, self.ax_mapa = plt.subplots(figsize=(6.4, 4.8), dpi=100)
        self.fig_mapa.patch.set_facecolor(COLOR_CARD)
        self.canvas_mapa = FigureCanvasTkAgg(self.fig_mapa, master=self.frame_mapa)
        self.canvas_mapa.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        self.frame_conv = tk.Frame(self.card_principal, bg=COLOR_CARD)
        self.fig_conv, self.ax_conv = plt.subplots(figsize=(6.4, 4.8), dpi=100)
        self.fig_conv.patch.set_facecolor(COLOR_CARD)
        self.canvas_conv = FigureCanvasTkAgg(self.fig_conv, master=self.frame_conv)
        self.canvas_conv.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        self.frame_tabla = tk.Frame(self.card_principal, bg=COLOR_CARD)
        cols = ("orden", "nodo", "distrito", "tramo_km", "acum_km")
        self.tree = ttk.Treeview(self.frame_tabla, columns=cols, show="headings", style="Modern.Treeview")
        self.tree.heading("orden", text="Orden")
        self.tree.heading("nodo", text="ID")
        self.tree.heading("distrito", text="Punto de Entrega")
        self.tree.heading("tramo_km", text="Tramo (km)")
        self.tree.heading("acum_km", text="Acumulado (km)")
        self.tree.column("orden", width=65, anchor="center")
        self.tree.column("nodo", width=55, anchor="center")
        self.tree.column("distrito", width=230, anchor="w")
        self.tree.column("tramo_km", width=110, anchor="e")
        self.tree.column("acum_km", width=120, anchor="e")
        self.tree.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Columna derecha: Tarjetas con borde izquierdo verde esmeralda (como la imagen)
        col_derecha = tk.Frame(split_content, bg=COLOR_BG_MAIN, width=320)
        col_derecha.pack(side=tk.RIGHT, fill=tk.Y)
        col_derecha.pack_propagate(False)

        # Tarjeta 1: Resumen de Ruta AG
        card1 = self._crear_tarjeta_esmeralda(col_derecha, "Resultado Algoritmo Genético")
        self.lbl_dist_ag = tk.Label(
            card1, text="-- km", bg=COLOR_CARD, fg=COLOR_TEXT_DARK, font=("Segoe UI", 18, "bold")
        )
        self.lbl_dist_ag.pack(anchor=tk.W)
        self.lbl_sub_ag = tk.Label(
            card1, text="Fitness: -- | Gen: --", bg=COLOR_CARD, fg=COLOR_TEXT_MUTED, font=("Segoe UI", 9)
        )
        self.lbl_sub_ag.pack(anchor=tk.W, pady=(2, 8))

        self.badge_ahorro = tk.Label(
            card1,
            text="Ahorro vs Tradicional: --",
            bg="#DCFCE7",
            fg="#166534",
            font=("Segoe UI", 8, "bold"),
            padx=8,
            pady=3,
        )
        self.badge_ahorro.pack(anchor=tk.W)

        # Tarjeta 2: Comparativa de Algoritmos (3 cajas KPI estilo la imagen)
        card2 = self._crear_tarjeta_esmeralda(col_derecha, "Comparativa de Métodos")
        kpi_row = tk.Frame(card2, bg=COLOR_CARD)
        kpi_row.pack(fill=tk.X, pady=(4, 6))
        for i in range(3):
            kpi_row.columnconfigure(i, weight=1)

        self.kpi_ag = self._crear_caja_kpi(kpi_row, 0, "AG (km)")
        self.kpi_nn = self._crear_caja_kpi(kpi_row, 1, "Vecino (km)")
        self.kpi_exacto = self._crear_caja_kpi(kpi_row, 2, "Óptimo (km)")

        self.lbl_tiempos = tk.Label(
            card2,
            text="Tiempos: --",
            bg=COLOR_CARD,
            fg=COLOR_TEXT_MUTED,
            font=("Segoe UI", 8),
            justify=tk.LEFT,
            wraplength=280,
        )
        self.lbl_tiempos.pack(anchor=tk.W, pady=(4, 0))

        # Tarjeta 3: Secuencia de Visita (Orden del cromosoma)
        card3 = self._crear_tarjeta_esmeralda(col_derecha, "Secuencia de Visita (Cromosoma)")
        self.lbl_cromosoma = tk.Label(
            card3,
            text="[--]",
            bg="#F1F5F9",
            fg="#0F172A",
            font=("Consolas", 8, "bold"),
            padx=6,
            pady=4,
            wraplength=275,
            justify=tk.LEFT,
        )
        self.lbl_cromosoma.pack(fill=tk.X, pady=(2, 6))

        self.lbl_ruta_texto = tk.Label(
            card3,
            text="Almacén → ...",
            bg=COLOR_CARD,
            fg=COLOR_TEXT_DARK,
            font=("Segoe UI", 8),
            wraplength=280,
            justify=tk.LEFT,
        )
        self.lbl_ruta_texto.pack(anchor=tk.W)

        self._cambiar_vista("mapa")

    def _crear_tarjeta_esmeralda(self, parent: tk.Widget, titulo: str) -> tk.Frame:
        outer = tk.Frame(parent, bg=COLOR_CARD, highlightbackground=COLOR_BORDER, highlightthickness=1)
        outer.pack(fill=tk.X, pady=(0, 10))

        borde_izq = tk.Frame(outer, bg=COLOR_ACCENT, width=5)
        borde_izq.pack(side=tk.LEFT, fill=tk.Y)

        inner = tk.Frame(outer, bg=COLOR_CARD, padx=12, pady=10)
        inner.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        tk.Label(
            inner, text=titulo, bg=COLOR_CARD, fg=COLOR_TEXT_DARK, font=("Segoe UI", 10, "bold")
        ).pack(anchor=tk.W, pady=(0, 6))
        return inner

    def _crear_caja_kpi(self, parent: tk.Widget, col: int, etiqueta: str) -> tk.Label:
        box = tk.Frame(parent, bg="#F1F5F9", padx=6, pady=6)
        box.grid(row=0, column=col, sticky=tk.EW, padx=2)
        val_lbl = tk.Label(box, text="--", bg="#F1F5F9", fg=COLOR_TEXT_DARK, font=("Segoe UI", 10, "bold"))
        val_lbl.pack()
        tk.Label(box, text=etiqueta, bg="#F1F5F9", fg=COLOR_TEXT_MUTED, font=("Segoe UI", 7)).pack()
        return val_lbl

    def _cambiar_vista(self, vista: str) -> None:
        self.vista_activa.set(vista)
        self.frame_mapa.pack_forget()
        self.frame_conv.pack_forget()
        self.frame_tabla.pack_forget()

        titulos = {
            "mapa": "Mapa de Distribución Óptima (Chiclayo)",
            "conv": "Curva de Convergencia por Generación",
            "tabla": "Detalle de Paradas y Kilometraje por Tramo",
        }
        self.lbl_titulo_vista.config(text=titulos[vista])

        for k, btn in self.botones_rail.items():
            btn.config(bg="#3E2C8F" if k == vista else COLOR_SIDEBAR_NAV)
        for k, btn in self.botones_pill.items():
            if k == vista:
                btn.config(bg=COLOR_ACCENT, fg="white")
            else:
                btn.config(bg="#E2E8F0", fg=COLOR_TEXT_DARK)

        if vista == "mapa":
            self.frame_mapa.pack(fill=tk.BOTH, expand=True)
        elif vista == "conv":
            self.frame_conv.pack(fill=tk.BOTH, expand=True)
        else:
            self.frame_tabla.pack(fill=tk.BOTH, expand=True)

    def _leer_escenario(self) -> tuple[int, bool]:
        seleccion = self.combo_escenario.get()
        if seleccion.startswith("10"):
            return 10, False
        if seleccion.startswith("15"):
            return 15, False
        if seleccion.startswith("25"):
            return 25, False
        return 50, True

    def restaurar(self) -> None:
        valores = {
            "tam_poblacion": str(PARAMS["tam_poblacion"]),
            "prob_cruce": str(PARAMS["prob_cruce"]),
            "prob_mutacion": str(PARAMS["prob_mutacion"]),
            "tam_torneo": str(PARAMS["tam_torneo"]),
            "elitismo": str(PARAMS["elitismo"]),
            "max_generaciones": str(PARAMS["max_generaciones"]),
            "limite_estancamiento": str(PARAMS["limite_estancamiento"]),
            "semilla": "7",
        }
        for k, v in valores.items():
            self.vars[k].set(v)
        self.var_mutacion.set(PARAMS["tipo_mutacion"])
        self.var_early.set(True)
        self.ejecutar()

    def ejecutar(self) -> None:
        try:
            tam_pob = int(self.vars["tam_poblacion"].get())
            prob_cruce = float(self.vars["prob_cruce"].get())
            prob_mut = float(self.vars["prob_mutacion"].get())
            tam_torneo = int(self.vars["tam_torneo"].get())
            elitismo = int(self.vars["elitismo"].get())
            max_gen = int(self.vars["max_generaciones"].get())
            lim_est = int(self.vars["limite_estancamiento"].get())
            semilla_txt = self.vars["semilla"].get().strip()
            semilla = None if semilla_txt == "" else int(semilla_txt)

            if tam_pob < 5 or tam_torneo < 1 or tam_torneo > tam_pob or elitismo < 0 or elitismo >= tam_pob:
                raise ValueError("Revisa los rangos de población, torneo (1..población) y elitismo (< población).")
            if not (0.0 <= prob_cruce <= 1.0 and 0.0 <= prob_mut <= 1.0):
                raise ValueError("Las probabilidades deben estar entre 0.0 y 1.0.")
            if max_gen < 1 or lim_est < 1:
                raise ValueError("Las generaciones y el estancamiento deben ser >= 1.")
        except ValueError as exc:
            messagebox.showerror("Parámetros inválidos", str(exc))
            return

        n_puntos, urbano = self._leer_escenario()
        nodos, matriz = construir_problema(n_puntos, urbano=urbano)

        ag = algoritmo_genetico(
            matriz,
            semilla=semilla,
            early_stopping=self.var_early.get(),
            tam_poblacion=tam_pob,
            prob_cruce=prob_cruce,
            prob_mutacion=prob_mut,
            tipo_mutacion=self.var_mutacion.get(),
            tam_torneo=tam_torneo,
            elitismo=elitismo,
            max_generaciones=max_gen,
            limite_estancamiento=lim_est,
        )
        nn = vecino_mas_cercano(matriz)
        fb = fuerza_bruta(matriz) if n_puntos <= 10 else None
        ae = a_estrella(matriz, limite_estados=500_000, limite_seg=5) if n_puntos <= 25 else None

        optimo = None
        if fb is not None:
            optimo = fb["distancia"]
        elif ae is not None and ae["completado"]:
            optimo = ae["distancia"]

        self._dibujar_mapa(nodos, ag["ruta"], nn["ruta"], n_puntos)
        self._dibujar_convergencia(ag, optimo)
        self._llenar_tabla(nodos, matriz, ag["ruta"])
        self._actualizar_tarjetas(nodos, ag, nn, fb, ae, optimo)

    def _dibujar_mapa(self, nodos: list[dict], ruta_ag: list[int], ruta_nn: list[int], n_puntos: int) -> None:
        self.ax_mapa.clear()
        etiquetas_cortas = n_puntos > 25

        for etiqueta, ruta, estilo in [
            ("Ruta AG", ruta_ag, {"color": "#00A88F", "linewidth": 2.4, "linestyle": "-"}),
            ("Vecino más cercano", ruta_nn, {"color": "#F59E0B", "linewidth": 1.6, "linestyle": "--"}),
        ]:
            seq = [0] + ruta + [0]
            xs = [nodos[i]["lon"] for i in seq]
            ys = [nodos[i]["lat"] for i in seq]
            self.ax_mapa.plot(xs, ys, **estilo, label=etiqueta)

        for i, nd in enumerate(nodos):
            if i == 0:
                self.ax_mapa.scatter(nd["lon"], nd["lat"], s=170, marker="s", color="#2B1E66", zorder=5, label="Almacén")
                etq = "Almacén"
            else:
                self.ax_mapa.scatter(nd["lon"], nd["lat"], s=45, color="#1E293B", zorder=5)
                etq = str(i) if etiquetas_cortas else f"{i}. {nd['nombre'].split(' (')[0]}"
            self.ax_mapa.annotate(
                etq, (nd["lon"], nd["lat"]), textcoords="offset points", xytext=(5, 5), fontsize=8, color="#334155"
            )

        self.ax_mapa.set_xlabel("Longitud", fontsize=9, color=COLOR_TEXT_MUTED)
        self.ax_mapa.set_ylabel("Latitud", fontsize=9, color=COLOR_TEXT_MUTED)
        self.ax_mapa.legend(loc="best", fontsize=8, frameon=True, facecolor="white")
        self.ax_mapa.grid(True, alpha=0.25, color="#94A3B8")
        self.ax_mapa.spines["top"].set_visible(False)
        self.ax_mapa.spines["right"].set_visible(False)
        self.ax_mapa.set_aspect("equal", adjustable="datalim")
        self.fig_mapa.tight_layout()
        self.canvas_mapa.draw()

    def _dibujar_convergencia(self, ag: dict, optimo: float | None) -> None:
        self.ax_conv.clear()
        self.ax_conv.plot(ag["hist_mejor"], label="Mejor distancia histórica", color="#00A88F", linewidth=2.2)
        self.ax_conv.plot(ag["hist_prom"], label="Promedio población", color="#F59E0B", linestyle="--", linewidth=1.4)
        if optimo is not None:
            self.ax_conv.axhline(optimo, color="#EF4444", linestyle=":", linewidth=1.5, label=f"Óptimo ({optimo:.2f} km)")
        self.ax_conv.set_xlabel(f"Generaciones ejecutadas: {ag['generaciones']}", fontsize=9, color=COLOR_TEXT_MUTED)
        self.ax_conv.set_ylabel("Distancia (km)", fontsize=9, color=COLOR_TEXT_MUTED)
        self.ax_conv.legend(loc="best", fontsize=8, frameon=True, facecolor="white")
        self.ax_conv.grid(True, alpha=0.25, color="#94A3B8")
        self.ax_conv.spines["top"].set_visible(False)
        self.ax_conv.spines["right"].set_visible(False)
        self.fig_conv.tight_layout()
        self.canvas_conv.draw()

    def _llenar_tabla(self, nodos: list[dict], matriz: list[list[float]], ruta: list[int]) -> None:
        for item in self.tree.get_children():
            self.tree.delete(item)

        seq = [0] + ruta + [0]
        acum = 0.0
        for paso, nodo_id in enumerate(seq):
            if paso == 0:
                tramo = 0.0
                etq_orden = "Inicio"
            else:
                tramo = matriz[seq[paso - 1]][nodo_id]
                acum += tramo
                etq_orden = "Fin" if paso == len(seq) - 1 else f"#{paso}"
            self.tree.insert(
                "",
                tk.END,
                values=(etq_orden, nodo_id, nodos[nodo_id]["nombre"], f"{tramo:.2f}", f"{acum:.2f}"),
            )

    def _actualizar_tarjetas(
        self, nodos: list[dict], ag: dict, nn: dict, fb: dict | None, ae: dict | None, optimo: float | None
    ) -> None:
        ahorro_km = nn["distancia"] - ag["distancia"]
        ahorro_pct = (ahorro_km / nn["distancia"] * 100) if nn["distancia"] > 0 else 0.0

        self.lbl_dist_ag.config(text=f"{ag['distancia']:.2f} km")
        self.lbl_sub_ag.config(
            text=f"Fitness: {ag['fitness']:.5f}  |  Generaciones: {ag['generaciones']}  |  {ag['tiempo']:.3f} s"
        )
        self.badge_ahorro.config(text=f"Ahorro vs Vecino Cercano: {ahorro_km:+.2f} km ({ahorro_pct:+.1f}%)")

        self.kpi_ag.config(text=f"{ag['distancia']:.2f}")
        self.kpi_nn.config(text=f"{nn['distancia']:.2f}")
        self.kpi_exacto.config(text=f"{optimo:.2f}" if optimo is not None else "N/A")

        detalle_tiempos = [f"AG: {ag['tiempo']:.4f}s", f"Vecino: {nn['tiempo']:.5f}s"]
        if fb is not None:
            detalle_tiempos.append(f"Fuerza Bruta: {fb['tiempo']:.3f}s")
        if ae is not None:
            if ae["completado"]:
                detalle_tiempos.append(f"A*: {ae['tiempo']:.4f}s")
            else:
                detalle_tiempos.append("A*: límite excedido")
        self.lbl_tiempos.config(text="  •  ".join(detalle_tiempos))

        self.lbl_cromosoma.config(text=str(ag["ruta"]))
        self.lbl_ruta_texto.config(text=texto_ruta(ag["ruta"], nodos))


if __name__ == "__main__":
    ventana = tk.Tk()
    AppRutasChiclayo(ventana)
    ventana.mainloop()
