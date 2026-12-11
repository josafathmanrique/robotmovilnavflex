import sys
import time
import heapq
import torch
import numpy as np
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Dispositivo activo: {device} | {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}")

# ==============================================================================
# PARAMETROS COMPARTIDOS (los usan entrenamiento, evaluador y visor: UNA sola fuente de verdad)
# ==============================================================================
DT_SIM = 0.12                 # paso de simulacion [s]
MAX_PASOS = 420
RANGO_MAX = 2.5               # alcance de los sensores [m]
RADIO_ROBOT = 0.25            # radio real del robot / limite de colision en EVALUACION y visor [m]
RADIO_ENTRENAMIENTO = 0.32    # radio de colision usado SOLO al entrenar: margen de seguridad de 7 cm
UMBRAL_META = 0.55            # distancia a la que se considera meta alcanzada [m]
CONO_ENTRENAMIENTO = 0.24     # semiancho del haz de cada sensor [rad] (+-14 grados): lectura = minimo de 3 rayos
RUIDO_ENTRENAMIENTO = 0.03    # ruido sensorial nominal [m] (al entrenar se sortea entre RUIDO_MIN y RUIDO_MAX)
RUIDO_MIN, RUIDO_MAX = 0.01, 0.05
PENALIZACION_CHOQUE = 1500.0  # (v2: 950)
N_IN, N_HID, N_OUT = 8, 12, 2
NUM_GENES = (N_IN * N_HID + N_HID) + (N_HID * N_OUT + N_OUT)
RUTA_MODELO = "modelo_hibrido_gpu_v4.pt"        # los modelos anteriores NO se sobrescriben
RUTA_ESTADO = "estado_entrenamiento_v4.pt"      # para --reanudar

# ==============================================================================
# 1. MAPAS
# ==============================================================================
def crear_mapas(dev):
    m1 = torch.tensor([
        [0, 0, 10, 0], [10, 0, 10, 10], [10, 10, 0, 10], [0, 10, 0, 0],
        [2.5, 0, 2.5, 6.5], [5.5, 10, 5.5, 3.5], [7.5, 0, 7.5, 5.0]
    ], dtype=torch.float32, device=dev)

    m2 = torch.tensor([
        [0, 0, 10, 0], [10, 0, 10, 10], [10, 10, 0, 10], [0, 10, 0, 0],
        [0, 3.2, 6.8, 3.2], [10, 6.8, 3.2, 6.8]
    ], dtype=torch.float32, device=dev)

    m3 = torch.tensor([
        [0, 0, 10, 0], [10, 0, 10, 10], [10, 10, 0, 10], [0, 10, 0, 0],
        [2.4, 2.4, 4.4, 2.4], [4.4, 2.4, 4.4, 4.4], [4.4, 4.4, 2.4, 4.4], [2.4, 4.4, 2.4, 2.4],
        [5.6, 5.6, 7.6, 5.6], [7.6, 5.6, 7.6, 7.6], [7.6, 7.6, 5.6, 7.6], [5.6, 7.6, 5.6, 5.6]
    ], dtype=torch.float32, device=dev)

    return [
        # Los 3 escenarios principales para el visor
        {"nombre": "Mapa 1 (Laberinto 3 Pasillos)", "paredes": m1, "inicio": [1.2, 1.2, np.pi / 2], "meta": [8.8, 8.5]},
        {"nombre": "Mapa 2 (Zig-Zag Horizontal)",   "paredes": m2, "inicio": [1.2, 1.2, 0.0],       "meta": [8.8, 8.8]},
        {"nombre": "Mapa 3 (Islas Centrales)",      "paredes": m3, "inicio": [1.2, 1.2, np.pi / 4], "meta": [8.8, 8.8]},
        # 3 escenarios adicionales con metas en esquina inferior / invertidas
        {"nombre": "Mapa 1b (Meta Esquina Inf)",    "paredes": m1, "inicio": [1.2, 1.2, np.pi / 2], "meta": [8.8, 1.2]},
        {"nombre": "Mapa 2b (Retorno Invertido)",   "paredes": m2, "inicio": [8.8, 8.8, np.pi],     "meta": [1.2, 1.2]},
        {"nombre": "Mapa 3b (Meta Cruzada)",        "paredes": m3, "inicio": [8.8, 1.2, np.pi / 2], "meta": [1.2, 8.8]},
    ]


def crear_mapas_prueba(dev):
    """Mapas con paredes DISTINTAS a las del entrenamiento (para medir generalizacion a nuevos entornos)."""
    borde = [[0, 0, 10, 0], [10, 0, 10, 10], [10, 10, 0, 10], [0, 10, 0, 0]]

    # A: dos habitaciones unidas por una puerta central + dos obstaculos sueltos
    pA = torch.tensor(borde + [
        [5.0, 0.0, 5.0, 4.2], [5.0, 5.8, 5.0, 10.0],
        [2.0, 6.5, 3.5, 6.5], [6.5, 3.5, 8.0, 3.5]
    ], dtype=torch.float32, device=dev)

    # B: "bolsillo en C"; la meta esta fuera del bolsillo (hay que rodearlo)
    pB = torch.tensor(borde + [
        [4.0, 3.0, 4.0, 7.0], [4.0, 7.0, 7.0, 7.0], [4.0, 3.0, 7.0, 3.0]
    ], dtype=torch.float32, device=dev)

    return [
        {"nombre": "Prueba A (Puerta Central)", "paredes": pA, "inicio": [1.2, 8.8, -np.pi / 2], "meta": [8.8, 1.5]},
        {"nombre": "Prueba B (Bolsillo en C)",  "paredes": pB, "inicio": [1.2, 5.0, 0.0],        "meta": [8.8, 5.0]},
    ]

# ==============================================================================
# 2. GENERADOR DE PARES INICIO-META ALEATORIOS EN ZONAS LIBRES Y CONECTADAS
# ==============================================================================
class GeneradorPares:
    """
    Para cada mapa construye (una sola vez) un conjunto de pares (inicio, meta) aleatorios tales que:
      - ambos puntos estan a >= holgura_punto de cualquier pared,
      - existe camino libre entre ellos (cuadricula con paredes infladas + Dijkstra),
      - el camino mide entre geo_min y geo_max metros (alcanzable en MAX_PASOS) y inicio-meta estan separados >= dist_min.
    El rumbo inicial es aleatorio en [-pi, pi].
    """
    RES = 0.2

    def __init__(self, mapas_base, semilla, inicios_por_mapa=100, metas_por_inicio=3,
                 holgura_punto=0.55, holgura_nodo=0.40, dist_min=3.5, geo_min=5.0, geo_max=30.0):
        self.rng = np.random.RandomState(semilla)
        self.mapas = mapas_base
        self.n = int(round(10.0 / self.RES)) + 1
        coords = np.arange(self.n) * self.RES
        self.gx, self.gy = np.meshgrid(coords, coords, indexing="ij")
        self.cfg = dict(holgura_punto=holgura_punto, holgura_nodo=holgura_nodo, dist_min=dist_min,
                        geo_min=geo_min, geo_max=geo_max, inicios=inicios_por_mapa, metas=metas_por_inicio)
        self.pool = [self._construir_pool(m) for m in mapas_base]

    @staticmethod
    def _dist_paredes(px, py, paredes):
        x1, y1, x2, y2 = paredes[:, 0], paredes[:, 1], paredes[:, 2], paredes[:, 3]
        dx, dy = x2 - x1, y2 - y1
        l2 = dx * dx + dy * dy + 1e-12
        px, py = np.asarray(px, dtype=float)[..., None], np.asarray(py, dtype=float)[..., None]
        t = np.clip(((px - x1) * dx + (py - y1) * dy) / l2, 0.0, 1.0)
        return np.hypot(px - (x1 + t * dx), py - (y1 + t * dy)).min(axis=-1)

    def _dijkstra(self, libre_l, i0, j0):
        n, res = self.n, self.RES
        dist = [[float("inf")] * n for _ in range(n)]
        dist[i0][j0] = 0.0
        h = [(0.0, i0, j0)]
        vec = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
               (1, 1, 1.4142), (1, -1, 1.4142), (-1, 1, 1.4142), (-1, -1, 1.4142)]
        while h:
            d, i, j = heapq.heappop(h)
            if d > dist[i][j]:
                continue
            for di, dj, c in vec:
                a, b = i + di, j + dj
                if 0 <= a < n and 0 <= b < n and libre_l[a][b]:
                    nd = d + c * res
                    if nd < dist[a][b]:
                        dist[a][b] = nd
                        heapq.heappush(h, (nd, a, b))
        return np.array(dist)

    def _construir_pool(self, m):
        c = self.cfg
        paredes = m["paredes"].cpu().numpy()
        wd = self._dist_paredes(self.gx, self.gy, paredes)
        libre = wd >= c["holgura_nodo"]
        libre_l = libre.tolist()
        pares, intentos = [], 0
        objetivo = c["inicios"] * c["metas"]
        while len(pares) < objetivo and intentos < c["inicios"] * 40:
            intentos += 1
            sx, sy = self.rng.uniform(0.6, 9.4, 2)
            if self._dist_paredes(sx, sy, paredes) < c["holgura_punto"]:
                continue
            i0, j0 = int(round(sx / self.RES)), int(round(sy / self.RES))
            if not libre[i0, j0]:
                continue
            geo = self._dijkstra(libre_l, i0, j0)
            ok = (np.isfinite(geo) & (geo >= c["geo_min"]) & (geo <= c["geo_max"]) &
                  (wd >= c["holgura_punto"]) & (np.hypot(self.gx - sx, self.gy - sy) >= c["dist_min"]))
            idx = np.argwhere(ok)
            if len(idx) == 0:
                continue
            for k in self.rng.choice(len(idx), size=min(c["metas"], len(idx)), replace=False):
                i, j = idx[k]
                mx = float(np.clip(self.gx[i, j] + self.rng.uniform(-0.08, 0.08), 0.6, 9.4))
                my = float(np.clip(self.gy[i, j] + self.rng.uniform(-0.08, 0.08), 0.6, 9.4))
                if self._dist_paredes(mx, my, paredes) < 0.5:
                    continue
                pares.append({
                    "nombre": f"{m['nombre']} | par aleatorio",
                    "paredes": m["paredes"],
                    "inicio": [float(sx), float(sy), float(self.rng.uniform(-np.pi, np.pi))],
                    "meta": [mx, my],
                    "geo": float(geo[i, j]),
                })
        return pares

    def muestrear_por_mapa(self, k):
        """k pares por mapa (sin repetir). Devuelve una lista de listas."""
        salida = []
        for pool in self.pool:
            idx = self.rng.choice(len(pool), size=min(k, len(pool)), replace=False)
            salida.append([pool[i] for i in idx])
        return salida

    def muestrear(self, k):
        return [p for lista in self.muestrear_por_mapa(k) for p in lista]

    def uno(self, idx_mapa):
        pool = self.pool[idx_mapa]
        return pool[self.rng.randint(len(pool))]

# ==============================================================================
# 2b. GENERADOR DE MAPAS ALEATORIOS (paredes nuevas en cada llamada)
# ==============================================================================
class GeneradorMapas:
    """
    Genera mapas de 10x10 m con paredes aleatorias: borde + 3-8 elementos de estas familias:
      segmento libre (con puntas; 25% en diagonal), pared que sale del borde ("baffle", max 2),
      caja (isla cerrada), "L" y bolsillo en "C" (3 paredes).
    NO genera tabiques de lado a lado con puertas ni serpentinas de 3+ paredes, para que las Pruebas A, D y E sigan
    siendo estructuralmente distintas a lo entrenado.
    Reglas de transitabilidad (se reintenta hasta cumplirlas):
      - elementos distintos no se cruzan y quedan a >= GAP (1.3 m) entre si y respecto al borde, salvo que se toquen
        (colocacion incremental: se agregan uno a uno y solo se descarta el que no cabe);
      - con las paredes infladas 0.65 m, >= 90% del espacio libre es un solo bloque conectado y hay >= 35% de espacio libre.
    """
    BORDE = [[0, 0, 10, 0], [10, 0, 10, 10], [10, 10, 0, 10], [0, 10, 0, 0]]
    GAP = 1.3
    INFLADO = 0.65
    RES = 0.2

    PESOS_ESTANDAR = {"seg": 0.40, "caja": 0.15, "ele": 0.15, "u": 0.10, "baffle": 0.20}

    def __init__(self, semilla, dev, n_elementos=(4, 9), pesos=None):
        """n_elementos: rango [min, max) de elementos por mapa. pesos: probabilidad relativa de cada familia."""
        self.rng = np.random.RandomState(semilla)
        self.dev = dev
        self.n_elementos = n_elementos
        w = dict(self.PESOS_ESTANDAR if pesos is None else pesos)
        tot = sum(w.values())
        self.familias = list(w.keys())
        self.cum = np.cumsum([w[k] / tot for k in self.familias])
        n = int(round(10.0 / self.RES)) + 1
        c = np.arange(n) * self.RES
        self.gx, self.gy = np.meshgrid(c, c, indexing="ij")
        self.n = n
        self.contador = 0

    # ---------- familias de elementos (cada una devuelve una lista de segmentos [x1,y1,x2,y2]) ----------
    def _segmento(self):
        r = self.rng
        L = r.uniform(1.2, 3.2)
        ang = r.choice([0.0, np.pi / 2]) if r.rand() < 0.75 else r.uniform(0.0, np.pi)
        cx, cy = r.uniform(1.5, 8.5, 2)
        dx, dy = 0.5 * L * np.cos(ang), 0.5 * L * np.sin(ang)
        return [[cx - dx, cy - dy, cx + dx, cy + dy]]

    def _baffle(self):
        r = self.rng
        lado, pos, L = r.randint(4), r.uniform(2.0, 8.0), r.uniform(3.0, 6.5)
        return [[[pos, 0, pos, L]], [[10, pos, 10 - L, pos]], [[pos, 10, pos, 10 - L]], [[0, pos, L, pos]]][lado]

    def _caja(self):
        r = self.rng
        w, h = r.uniform(1.0, 2.4, 2)
        x0, y0 = r.uniform(1.4, 8.6 - w), r.uniform(1.4, 8.6 - h)
        return [[x0, y0, x0 + w, y0], [x0 + w, y0, x0 + w, y0 + h], [x0 + w, y0 + h, x0, y0 + h], [x0, y0 + h, x0, y0]]

    def _ele(self):
        r = self.rng
        cx, cy = r.uniform(2.0, 8.0, 2)
        a, b = r.uniform(1.3, 3.0, 2)
        sx, sy = r.choice([-1, 1], 2)
        return [[cx, cy, cx + sx * a, cy], [cx, cy, cx, cy + sy * b]]

    def _u(self):
        r = self.rng
        w, d = r.uniform(1.8, 3.0), r.uniform(1.5, 3.0)
        cx, cy = r.uniform(2.5, 7.5, 2)
        segs = [[-w / 2, 0, w / 2, 0], [-w / 2, 0, -w / 2, d], [w / 2, 0, w / 2, d]]
        k = r.randint(4)
        out = []
        for x1, y1, x2, y2 in segs:                       # gira k*90 grados alrededor de (cx, cy)
            for _ in range(k):
                x1, y1, x2, y2 = -y1, x1, -y2, x2
            out.append([cx + x1, cy + y1, cx + x2, cy + y2])
        return out

    # ---------- geometria ----------
    @staticmethod
    def _pt_seg(px, py, s):
        x1, y1, x2, y2 = s
        dx, dy = x2 - x1, y2 - y1
        t = np.clip(((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy + 1e-12), 0.0, 1.0)
        return np.hypot(px - (x1 + t * dx), py - (y1 + t * dy))

    @staticmethod
    def _cruzan(a, b):
        x1, y1, x2, y2 = a
        x3, y3, x4, y4 = b
        d = (x2 - x1) * (y4 - y3) - (y2 - y1) * (x4 - x3)
        if abs(d) < 1e-9:
            return False
        t = ((x3 - x1) * (y4 - y3) - (y3 - y1) * (x4 - x3)) / d
        u = ((x3 - x1) * (y2 - y1) - (y3 - y1) * (x2 - x1)) / d
        e = 1e-3
        return e < t < 1 - e and e < u < 1 - e

    def _par_valido(self, A, B):
        """Dos elementos distintos: no se cruzan y quedan a >= GAP salvo que se toquen."""
        for a in A:
            for b in B:
                if self._cruzan(a, b):
                    return False
                d = min(self._pt_seg(a[0], a[1], b), self._pt_seg(a[2], a[3], b),
                        self._pt_seg(b[0], b[1], a), self._pt_seg(b[2], b[3], a))
                if 0.05 < d < self.GAP:
                    return False
        return True

    def _espacio_conectado(self, paredes):
        wd = GeneradorPares._dist_paredes(self.gx, self.gy, paredes)
        libre = wd >= self.INFLADO
        total = int(libre.sum())
        if total < 0.35 * self.n * self.n:
            return False
        lib = libre.tolist()
        visto = [[False] * self.n for _ in range(self.n)]
        mayor = 0
        for i0 in range(self.n):
            for j0 in range(self.n):
                if lib[i0][j0] and not visto[i0][j0]:
                    pila, cuenta = [(i0, j0)], 0
                    visto[i0][j0] = True
                    while pila:
                        i, j = pila.pop()
                        cuenta += 1
                        for a, b in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                            if 0 <= a < self.n and 0 <= b < self.n and lib[a][b] and not visto[a][b]:
                                visto[a][b] = True
                                pila.append((a, b))
                    mayor = max(mayor, cuenta)
        return mayor >= 0.9 * total

    def _crear(self, fam):
        return {"seg": self._segmento, "caja": self._caja, "ele": self._ele, "u": self._u, "baffle": self._baffle}[fam]()

    def generar(self, intentos=30):
        """Colocacion incremental: se agregan elementos uno a uno y solo se descarta el que no cabe.
        Devuelve un dict de mapa (nombre, paredes) o None si no logro uno valido."""
        r = self.rng
        for _ in range(intentos):
            n_obj = r.randint(*self.n_elementos)
            elementos, baffles = [self.BORDE], 0
            for _ in range(n_obj):
                for _ in range(25):
                    fam = self.familias[int(np.searchsorted(self.cum, r.rand()))]
                    if fam == "baffle" and baffles >= 2:
                        continue
                    el = self._crear(fam)
                    if all(self._par_valido(el, otro) for otro in elementos):
                        elementos.append(el)
                        baffles += fam == "baffle"
                        break
            if len(elementos) - 1 < self.n_elementos[0]:
                continue
            paredes = np.array([sg for el in elementos for sg in el], dtype=np.float32)
            if not self._espacio_conectado(paredes.astype(float)):
                continue
            self.contador += 1
            return {"nombre": f"Aleatorio #{self.contador}", "paredes": torch.tensor(paredes, dtype=torch.float32, device=self.dev),
                    "inicio": [1.0, 1.0, 0.0], "meta": [9.0, 9.0]}
        return None


def construir_pool_mapas(n_mapas, semilla, dev, pares_min=4, verbose=False, **kw_gen):
    """Lista de {'mapa': dict, 'pares': [...]} con n_mapas mapas aleatorios y varios pares inicio-meta validos en cada uno."""
    gm = GeneradorMapas(semilla, dev, **kw_gen)
    pool = []
    while len(pool) < n_mapas:
        m = gm.generar()
        if m is None:
            continue
        gp = GeneradorPares([m], semilla=int(gm.rng.randint(1 << 30)), inicios_por_mapa=6, metas_por_inicio=2, holgura_nodo=0.65)
        if len(gp.pool[0]) < pares_min:
            continue
        pool.append({"mapa": m, "pares": gp.pool[0]})
        if verbose and len(pool) % 100 == 0:
            print(f"  ... {len(pool)}/{n_mapas} mapas")
    return pool


def escenarios_de_pool(pool, k, rng):
    """k escenarios (un par aleatorio en cada uno de k mapas distintos del pool)."""
    idx = rng.choice(len(pool), size=min(k, len(pool)), replace=False)
    out = []
    for i in idx:
        p = pool[i]["pares"][rng.randint(len(pool[i]["pares"]))]
        out.append({"nombre": pool[i]["mapa"]["nombre"], "paredes": pool[i]["mapa"]["paredes"],
                    "inicio": p["inicio"], "meta": p["meta"]})
    return out

# ==============================================================================
# 3. MOTOR DIFUSO MAMDANI VECTORIZADO EN GPU (3 SENSORES, 27 REGLAS)
# ==============================================================================
class FISVectorizado:
    def __init__(self, dev):
        self.device = dev
        self.u_v = torch.linspace(0.0, 1.0, 41, device=dev)
        self.u_w = torch.linspace(-2.2, 2.2, 51, device=dev)

        self.mf_v = torch.stack([
            self.trimf(self.u_v, 0.0, 0.2, 0.45),
            self.trimf(self.u_v, 0.35, 0.6, 0.85),
            self.trimf(self.u_v, 0.7, 0.92, 1.0)
        ])

        self.mf_w = torch.stack([
            self.trimf(self.u_w, -2.2, -1.8, -1.0),
            self.trimf(self.u_w, -1.3, -0.7, -0.1),
            self.trimf(self.u_w, -0.25, 0.0, 0.25),
            self.trimf(self.u_w, 0.1, 0.7, 1.3),
            self.trimf(self.u_w, 1.0, 1.8, 2.2)
        ])

        reglas = torch.tensor([
            [0,0,0, 0,0], [0,0,1, 0,0], [0,0,2, 0,0],
            [0,1,0, 0,4], [0,1,1, 0,0], [0,1,2, 0,0],
            [0,2,0, 0,4], [0,2,1, 0,4], [0,2,2, 0,0],
            [1,0,0, 1,2], [1,0,1, 1,1], [1,0,2, 1,0],
            [1,1,0, 1,3], [1,1,1, 1,1], [1,1,2, 1,1],
            [1,2,0, 1,4], [1,2,1, 1,3], [1,2,2, 1,1],
            [2,0,0, 1,2], [2,0,1, 1,1], [2,0,2, 1,1],
            [2,1,0, 1,3], [2,1,1, 2,2], [2,1,2, 2,1],
            [2,2,0, 1,3], [2,2,1, 2,3], [2,2,2, 2,2]
        ], dtype=torch.long, device=dev)

        self.r_F, self.r_I, self.r_D = reglas[:, 0], reglas[:, 1], reglas[:, 2]
        self.cons_v = self.mf_v[reglas[:, 3]]
        self.cons_w = self.mf_w[reglas[:, 4]]

    @staticmethod
    def trimf(x, a, b, c):
        return torch.clamp(torch.min((x - a) / (b - a + 1e-8), (c - x) / (c - b + 1e-8)), min=0.0)

    @staticmethod
    def trapmf(x, a, b, c, d):
        t1 = (x - a) / (b - a + 1e-8)
        t2 = (d - x) / (d - c + 1e-8)
        return torch.clamp(torch.min(torch.min(t1, torch.ones_like(x)), t2), min=0.0)

    def fuzzificar(self, d):
        c = self.trapmf(d, 0.0, 0.0, 0.55, 1.10)
        m = self.trimf(d, 0.65, 1.25, 1.85)
        l = self.trapmf(d, 1.45, 1.95, 2.60, 2.60)
        return torch.stack([c, m, l], dim=1)

    def forward(self, d_sensores, retornar_agg=False):
        muF = self.fuzzificar(d_sensores[:, 0])[:, self.r_F]
        muI = self.fuzzificar(d_sensores[:, 1])[:, self.r_I]
        muD = self.fuzzificar(d_sensores[:, 2])[:, self.r_D]

        act = torch.min(torch.min(muF, muI), muD)
        agg_v = torch.max(torch.min(act.unsqueeze(2), self.cons_v.unsqueeze(0)), dim=1).values
        agg_w = torch.max(torch.min(act.unsqueeze(2), self.cons_w.unsqueeze(0)), dim=1).values

        v_out = torch.sum(agg_v * self.u_v, dim=1) / (torch.sum(agg_v, dim=1) + 1e-8)
        w_out = torch.sum(agg_w * self.u_w, dim=1) / (torch.sum(agg_w, dim=1) + 1e-8)
        if retornar_agg:
            return v_out, w_out, agg_w
        return v_out, w_out

# ==============================================================================
# 4. RAYCASTING Y COLISION DE CUERPO COMPLETO EN GPU
# ==============================================================================
def leer_sensores_gpu(x, y, theta, paredes, ang_sensores, rango_max=2.5):
    N, P = x.shape[0], paredes.shape[0]
    ang = theta.unsqueeze(1) + ang_sensores.unsqueeze(0)
    dx = torch.cos(ang).unsqueeze(2)
    dy = torch.sin(ang).unsqueeze(2)

    x1, y1, x2, y2 = paredes[:, 0], paredes[:, 1], paredes[:, 2], paredes[:, 3]
    v2x, v2y = (x2 - x1).view(1, 1, P), (y2 - y1).view(1, 1, P)
    v1x, v1y = x.view(N, 1, 1) - x1.view(1, 1, P), y.view(N, 1, 1) - y1.view(1, 1, P)

    v3x, v3y = -dy, dx
    denom = v2x * v3x + v2y * v3y
    valido = torch.abs(denom) > 1e-6
    denom_safe = torch.where(valido, denom, torch.ones_like(denom))

    t1 = (v2x * v1y - v2y * v1x) / denom_safe
    t2 = (v1x * v3x + v1y * v3y) / denom_safe

    hit = valido & (t1 >= 0.0) & (t2 >= 0.0) & (t2 <= 1.0)
    dists = torch.where(hit, t1, torch.full_like(t1, rango_max))
    return torch.clamp(torch.min(dists, dim=2).values, max=rango_max)

def leer_sensores_cono(x, y, theta, paredes, cono=CONO_ENTRENAMIENTO, rango_max=RANGO_MAX):
    """3 sensores (frontal, izquierdo +45, derecho -45). Con cono > 0 cada sensor tiene un haz de ancho 2*cono
    (3 rayos: -cono, 0, +cono) y entrega la distancia MINIMA; asi detecta las puntas de pared que un solo rayo
    (sin ancho) deja pasar mientras el cuerpo del robot si las roza. cono = 0 reproduce los modelos v1/v2 (1 rayo)."""
    base = torch.tensor([0.0, np.pi / 4, -np.pi / 4], device=x.device)
    if cono <= 0:
        return leer_sensores_gpu(x, y, theta, paredes, base, rango_max)
    off = torch.tensor([-cono, 0.0, cono], device=x.device)
    angs = (base.unsqueeze(1) + off.unsqueeze(0)).reshape(-1)          # [F-,F0,F+, I-,I0,I+, D-,D0,D+]
    d = leer_sensores_gpu(x, y, theta, paredes, angs, rango_max)
    return d.reshape(x.shape[0], 3, 3).min(dim=2).values


def verificar_colision_cuerpo(x, y, paredes, radio=0.25):
    px, py = x.unsqueeze(1), y.unsqueeze(1)
    x1, y1 = paredes[:, 0].unsqueeze(0), paredes[:, 1].unsqueeze(0)
    x2, y2 = paredes[:, 2].unsqueeze(0), paredes[:, 3].unsqueeze(0)

    dx, dy = x2 - x1, y2 - y1
    len_sq = dx * dx + dy * dy + 1e-8
    t = torch.clamp(((px - x1) * dx + (py - y1) * dy) / len_sq, 0.0, 1.0)
    dist = torch.sqrt((px - (x1 + t * dx)) ** 2 + (py - (y1 + t * dy)) ** 2)
    return torch.min(dist, dim=1).values <= radio

# ==============================================================================
# 5. ANN + LEY DE CONTROL HIBRIDA (compartida por entrenamiento, evaluador y visor)
# ==============================================================================
def decodificar_ann(cromosomas):
    """cromosomas: (N, NUM_GENES) -> (W1, b1, W2, b2) para N redes en paralelo."""
    N = cromosomas.shape[0]
    idx1 = N_IN * N_HID
    W1 = cromosomas[:, :idx1].reshape(N, N_HID, N_IN)
    b1 = cromosomas[:, idx1:idx1 + N_HID].unsqueeze(2)
    idx2 = idx1 + N_HID
    W2 = cromosomas[:, idx2:idx2 + N_HID * N_OUT].reshape(N, N_OUT, N_HID)
    b2 = cromosomas[:, idx2 + N_HID * N_OUT:].unsqueeze(2)
    return W1, b1, W2, b2


def control_hibrido(v_fis, w_fis, d, x, y, theta, meta_x, meta_y, v_prev, w_prev, ann):
    """FIS (reactivo) + correccion de la ANN + frenado suave cerca de la meta. Devuelve (v, w)."""
    W1, b1, W2, b2 = ann
    dist_meta = torch.sqrt((meta_x - x) ** 2 + (meta_y - y) ** 2)
    ang_meta = torch.atan2(meta_y - y, meta_x - x)
    err_ang = torch.atan2(torch.sin(ang_meta - theta), torch.cos(ang_meta - theta))

    x_in = torch.stack([
        d[:, 0] / RANGO_MAX, d[:, 1] / RANGO_MAX, d[:, 2] / RANGO_MAX,
        torch.clamp(dist_meta / 12.0, max=1.0),
        torch.sin(err_ang), torch.cos(err_ang),
        v_prev, w_prev / 2.2
    ], dim=1).unsqueeze(2)

    h = torch.tanh(torch.bmm(W1, x_in) + b1)
    y_corr = torch.tanh(torch.bmm(W2, h) + b2).squeeze(2)

    # Desaceleracion suave cerca de la meta para evitar orbitas
    factor_freno = torch.clamp(dist_meta / 1.4, min=0.25, max=1.0)
    v = torch.clamp((v_fis + 0.45 * y_corr[:, 0]) * factor_freno, 0.05, 1.0)
    w = torch.clamp(w_fis + 2.10 * y_corr[:, 1], -2.4, 2.4)
    return v, w

# ==============================================================================
# 6. EVALUACION EN LOTE (FIS + ANN)
# ==============================================================================
@torch.no_grad()
def evaluar_poblacion(cromosomas, fis, mapas, usar_ann=True, ruido_std=RUIDO_ENTRENAMIENTO,
                      max_pasos=MAX_PASOS, retornar_stats=False, radio=RADIO_ROBOT,
                      cono=CONO_ENTRENAMIENTO, penaliza_choque=PENALIZACION_CHOQUE):
    """Fitness promedio de cada cromosoma sobre la lista de escenarios 'mapas'
    (cada escenario = dict con paredes, inicio, meta). Con retornar_stats=True devuelve
    ademas la fraccion de escenarios en que llego a la meta y en que choco."""
    N = cromosomas.shape[0]
    dt, rango_max = DT_SIM, RANGO_MAX
    ann = decodificar_ann(cromosomas)

    fitness_total = torch.zeros(N, device=device)
    exito_total = torch.zeros(N, device=device)
    choque_total = torch.zeros(N, device=device)

    for m in mapas:
        paredes = m["paredes"]
        x = torch.full((N,), m["inicio"][0], device=device)
        y = torch.full((N,), m["inicio"][1], device=device)
        theta = torch.full((N,), m["inicio"][2], device=device)
        meta_x, meta_y = m["meta"][0], m["meta"][1]

        v_prev = torch.zeros(N, device=device)
        w_prev = torch.zeros(N, device=device)
        activo = torch.ones(N, dtype=torch.bool, device=device)
        choco = torch.zeros(N, dtype=torch.bool, device=device)
        llego = torch.zeros(N, dtype=torch.bool, device=device)
        pasos_usados = torch.full((N,), float(max_pasos), device=device)
        min_dist_meta = torch.sqrt((meta_x - x) ** 2 + (meta_y - y) ** 2)
        suma_margen = torch.zeros(N, device=device)
        giro_acum = torch.zeros(N, device=device)

        for paso in range(max_pasos):
            if not activo.any():
                break

            d = leer_sensores_cono(x, y, theta, paredes, cono, rango_max)
            if ruido_std > 0:
                d = torch.clamp(d + torch.randn_like(d) * ruido_std, 0.0, rango_max)

            col = verificar_colision_cuerpo(x, y, paredes, radio=radio) & activo
            choco |= col
            activo &= ~col

            dist_meta = torch.sqrt((meta_x - x) ** 2 + (meta_y - y) ** 2)
            min_dist_meta = torch.minimum(min_dist_meta, dist_meta)

            hit_meta = (dist_meta < UMBRAL_META) & activo
            llego |= hit_meta
            pasos_usados = torch.where(hit_meta, torch.tensor(float(paso), device=device), pasos_usados)
            activo &= ~hit_meta

            v_fis, w_fis = fis.forward(d)

            if usar_ann:
                v, w = control_hibrido(v_fis, w_fis, d, x, y, theta, meta_x, meta_y, v_prev, w_prev, ann)
            else:
                v, w = v_fis, w_fis

            v = torch.where(activo, v, torch.zeros_like(v))
            w = torch.where(activo, w, torch.zeros_like(w))

            x = x + v * torch.cos(theta) * dt
            y = y + v * torch.sin(theta) * dt
            theta = torch.atan2(torch.sin(theta + w * dt), torch.cos(theta + w * dt))
            v_prev, w_prev = v, w
            suma_margen += torch.where(activo, torch.min(d, dim=1).values, torch.zeros_like(v))
            giro_acum += torch.where(activo, torch.abs(w) * dt, torch.zeros_like(w))

        dist_final = torch.sqrt((meta_x - x) ** 2 + (meta_y - y) ** 2)
        fit_mapa = 1200.0 - 95.0 * dist_final - 45.0 * min_dist_meta + 0.25 * suma_margen - 8.0 * giro_acum
        fit_mapa += torch.where(llego, 2600.0 + 3.5 * (max_pasos - pasos_usados), torch.zeros_like(fit_mapa))
        fit_mapa -= torch.where(choco, penaliza_choque, torch.zeros_like(fit_mapa))
        fitness_total += fit_mapa
        exito_total += llego.float()
        choque_total += choco.float()

    n_m = len(mapas)
    if retornar_stats:
        return fitness_total / n_m, exito_total / n_m, choque_total / n_m
    return fitness_total / n_m

# ==============================================================================
# 7. ENTRENAMIENTO EVOLUTIVO v4
#    Igual que v3 (sensores en cono, radio de entrenamiento 0.32, ruido sorteado, validacion robusta, salon de la fama,
#    confirmacion, parada temprana, --reanudar) y ademas:
#    - cada generacion incluye pares inicio-meta en MAPAS DE PAREDES ALEATORIAS distintos (GeneradorMapas)
#    - la validacion y la confirmacion usan mapas aleatorios que el GA nunca ve (pools con semillas distintas)
#    - --desde=modelo.pt arranca con copias del modelo (con ligeras mutaciones) en parte de la poblacion
# ==============================================================================
def _arg(nombre, defecto):
    for a in sys.argv:
        if a.startswith(f"--{nombre}="):
            return type(defecto)(a.split("=", 1)[1])
    return defecto


def puntaje_validacion(exito, choque, fitness):
    """Prioriza llegar y, sobre todo, NO chocar: 100*(exito - 2*choque) y el fitness solo desempata."""
    return 100.0 * (exito - 2.0 * choque) + 0.001 * fitness


if __name__ == "__main__":
    RAPIDO = "--rapido" in sys.argv
    REANUDAR = "--reanudar" in sys.argv
    DESDE = _arg("desde", "")

    POP_SIZE = _arg("pop", 32 if RAPIDO else 512)
    MAX_GENS = _arg("gens", 6 if RAPIDO else 200)
    BASE_POR_MAPA = 1                                         # pares nuevos por mapa base y por generacion
    MAPAS_ALEA_POR_GEN = _arg("mapas", 3 if RAPIDO else 12)   # pares en mapas aleatorios DISTINTOS por generacion
    N_POOL_TRAIN = 40 if RAPIDO else 600
    VALIDAR_CADA = 2 if RAPIDO else 8
    VAL_BASE_POR_MAPA = 2 if RAPIDO else 5
    VAL_MAPAS = _arg("valmapas", 6 if RAPIDO else 24)
    N_POOL_VAL = max(8 if RAPIDO else 40, VAL_MAPAS)
    CONF_BASE_POR_MAPA = 2 if RAPIDO else 10
    CONF_MAPAS = _arg("confmapas", 6 if RAPIDO else 40)
    N_POOL_CONF = max(8 if RAPIDO else 40, CONF_MAPAS)
    CAND_VAL = 4 if RAPIDO else 12
    REP_VAL = 2 if RAPIDO else 3
    PACIENCIA = _arg("paciencia", 3 if RAPIDO else 10)
    MEJORA_MIN = 0.25            # una validacion cuenta como mejora solo si sube el puntaje al menos esto
    HOF = 3 if RAPIDO else 5
    CONF_REP = 2 if RAPIDO else 5
    RUIDO_VAL = 0.03
    ELITE = 8

    mapas = crear_mapas(device)
    fis = FISVectorizado(device)
    base = mapas[:3]
    fijos = [m for i, m in enumerate(mapas) if i != 4]        # sin "Mapa 2b" (es el Mapa 2 rotado 180 grados)

    t_pool = time.time()
    print("Construyendo mapas aleatorios (entrenamiento / validacion / confirmacion, con semillas distintas)...")
    gen_train = GeneradorPares(base, semilla=11, inicios_por_mapa=20 if RAPIDO else 100)
    gen_val = GeneradorPares(base, semilla=99, inicios_por_mapa=6 if RAPIDO else 30)
    gen_conf = GeneradorPares(base, semilla=777, inicios_por_mapa=6 if RAPIDO else 40)
    DENSIDAD = _arg("densidad", "estandar")   # "estandar": 4-8 elementos (recomendado) | "denso": 6-10 elementos con mas segmentos libres
    kw_train = ({"n_elementos": (6, 11), "pesos": {"seg": 0.50, "caja": 0.12, "ele": 0.13, "u": 0.10, "baffle": 0.15}}
                if DENSIDAD == "denso" else {})
    pool_train = construir_pool_mapas(N_POOL_TRAIN, 1000, device, verbose=not RAPIDO, **kw_train)
    pool_val = construir_pool_mapas(N_POOL_VAL, 5000, device)
    pool_conf = construir_pool_mapas(N_POOL_CONF, 7000, device)
    grupos_val = {
        "base": fijos + gen_val.muestrear(VAL_BASE_POR_MAPA),
        "mapas": escenarios_de_pool(pool_val, VAL_MAPAS, np.random.RandomState(31)),
    }
    grupos_conf = {
        "base": fijos + gen_conf.muestrear(CONF_BASE_POR_MAPA),
        "mapas": escenarios_de_pool(pool_conf, CONF_MAPAS, np.random.RandomState(32)),
    }
    print(f"  {len(pool_train)} mapas de entrenamiento, {len(pool_val)} de validacion y {len(pool_conf)} de confirmacion "
          f"({time.time() - t_pool:.0f} s) | validacion: {len(grupos_val['base'])} base + {len(grupos_val['mapas'])} en mapas aleatorios "
          f"| confirmacion: {len(grupos_conf['base'])} base + {len(grupos_conf['mapas'])} en mapas aleatorios")

    def validar(cands, grupos, rep, ruido):
        K = cands.shape[0]
        tot_f = tot_ex = tot_ch = 0.0
        n = 0
        por_grupo = {}
        for nombre, esc in grupos.items():
            f, ex, ch = evaluar_poblacion(cands.repeat(rep, 1), fis, esc, True, ruido, retornar_stats=True, radio=RADIO_ROBOT)
            f, ex, ch = (t.view(rep, K).mean(0) for t in (f, ex, ch))
            por_grupo[nombre] = (ex, ch)
            tot_f, tot_ex, tot_ch, n = tot_f + f * len(esc), tot_ex + ex * len(esc), tot_ch + ch * len(esc), n + len(esc)
        f, ex, ch = tot_f / n, tot_ex / n, tot_ch / n
        return puntaje_validacion(ex, ch, f), f, ex, ch, por_grupo

    # ---------------- estado inicial / reanudacion ----------------
    ruta_estado = "modelo_estado_rapido.pt" if RAPIDO else RUTA_ESTADO
    gen_ini = 1
    hist_mejor, hist_prom = [], []
    val_gen, val_fit, val_exito, val_choque = [], [], [], []
    val_exito_base, val_choque_base, val_exito_mapas, val_choque_mapas = [], [], [], []
    hof_scores, hof_croms = [], []
    mejor_score, sin_mejora = -1e9, 0
    torch.manual_seed(42)
    poblacion = torch.randn((POP_SIZE, NUM_GENES), device=device) * 0.7

    reanudado = False
    if REANUDAR:
        try:
            st = torch.load(ruta_estado, map_location=device, weights_only=True)
            poblacion = st["poblacion"].to(device)
            POP_SIZE = poblacion.shape[0]
            gen_ini = st["gen"] + 1
            hist_mejor, hist_prom = st["hist_mejor"], st["hist_prom"]
            val_gen, val_fit, val_exito, val_choque = st["val_gen"], st["val_fit"], st["val_exito"], st["val_choque"]
            val_exito_base, val_choque_base = st["val_exito_base"], st["val_choque_base"]
            val_exito_mapas, val_choque_mapas = st["val_exito_mapas"], st["val_choque_mapas"]
            hof_scores, hof_croms = st["hof_scores"], [c.to(device) for c in st["hof_croms"]]
            mejor_score, sin_mejora = st["mejor_score"], st["sin_mejora"]
            reanudado = True
            print(f"Reanudando desde la generacion {gen_ini} ({ruta_estado})")
        except FileNotFoundError:
            print(f"No existe {ruta_estado}: se empieza desde cero")

    if DESDE and not reanudado:
        ck = torch.load(DESDE, map_location=device, weights_only=True)
        if float(ck.get("cono_rad", 0.0)) != CONO_ENTRENAMIENTO:
            print(f"AVISO: {DESDE} se entreno con otro tipo de sensor (cono {ck.get('cono_rad', 0.0)}); el arranque puede servir poco.")
        c0 = ck["cromosoma"].to(device)
        n_sem = max(1, POP_SIZE // 4)
        sig = torch.linspace(0.0, 0.25, n_sem, device=device).unsqueeze(1)     # la primera es copia exacta
        poblacion[:n_sem] = c0.unsqueeze(0) + torch.randn(n_sem, NUM_GENES, device=device) * sig
        print(f"Arranque desde {DESDE}: {n_sem} de {POP_SIZE} individuos son copias (mutadas) de ese modelo; el resto es aleatorio.")

    def guardar_estado(gen):
        torch.save({
            "poblacion": poblacion.cpu(), "gen": gen, "hist_mejor": hist_mejor, "hist_prom": hist_prom,
            "val_gen": val_gen, "val_fit": val_fit, "val_exito": val_exito, "val_choque": val_choque,
            "val_exito_base": val_exito_base, "val_choque_base": val_choque_base,
            "val_exito_mapas": val_exito_mapas, "val_choque_mapas": val_choque_mapas,
            "hof_scores": hof_scores, "hof_croms": [c.cpu() for c in hof_croms],
            "mejor_score": mejor_score, "sin_mejora": sin_mejora,
        }, ruta_estado)

    n_esc = len(fijos) + 3 * BASE_POR_MAPA + MAPAS_ALEA_POR_GEN
    print(f"\nEntrenando {POP_SIZE} robots, hasta {MAX_GENS} generaciones | {n_esc} escenarios por generacion "
          f"({len(fijos)} fijos + {3 * BASE_POR_MAPA} pares en los mapas base + {MAPAS_ALEA_POR_GEN} pares en mapas aleatorios distintos) "
          f"| sensores en cono +-{np.degrees(CONO_ENTRENAMIENTO):.0f} gr | radio de entrenamiento {RADIO_ENTRENAMIENTO} m "
          f"| ruido sorteado en [{RUIDO_MIN}, {RUIDO_MAX}]")
    t0 = time.time()
    gens_hechas = 0
    parada = False

    for gen in range(gen_ini, MAX_GENS + 1):
        torch.manual_seed(42 + gen)                                   # reproducible tambien al reanudar
        gen_train.rng = np.random.RandomState(1000 + gen)
        ruido_gen = float(np.random.RandomState(2000 + gen).uniform(RUIDO_MIN, RUIDO_MAX))
        mapas_gen = (fijos + gen_train.muestrear(BASE_POR_MAPA)
                     + escenarios_de_pool(pool_train, MAPAS_ALEA_POR_GEN, np.random.RandomState(3000 + gen)))

        fit = evaluar_poblacion(poblacion, fis, mapas_gen, True, ruido_gen, radio=RADIO_ENTRENAMIENTO)
        hist_mejor.append(fit.max().item())
        hist_prom.append(fit.mean().item())
        orden = torch.topk(fit, k=max(ELITE, CAND_VAL)).indices
        elite_idx = orden[:ELITE]
        gens_hechas += 1

        if gen == 1 or gen % VALIDAR_CADA == 0 or gen == MAX_GENS:
            cands = poblacion[orden[:CAND_VAL]]
            sc, f_v, ex_v, ch_v, pg = validar(cands, grupos_val, REP_VAL, RUIDO_VAL)
            k = int(torch.argmax(sc))
            val_gen.append(gen); val_fit.append(f_v[k].item())
            val_exito.append(100 * ex_v[k].item()); val_choque.append(100 * ch_v[k].item())
            val_exito_base.append(100 * pg["base"][0][k].item()); val_choque_base.append(100 * pg["base"][1][k].item())
            val_exito_mapas.append(100 * pg["mapas"][0][k].item()); val_choque_mapas.append(100 * pg["mapas"][1][k].item())
            hof_scores.append(sc[k].item()); hof_croms.append(cands[k].clone())
            top = sorted(range(len(hof_scores)), key=lambda i: -hof_scores[i])[:HOF]
            hof_scores, hof_croms = [hof_scores[i] for i in top], [hof_croms[i] for i in top]
            if sc[k].item() > mejor_score + MEJORA_MIN:
                mejor_score, sin_mejora = sc[k].item(), 0
            else:
                sin_mejora += 1
            seg = time.time() - t0
            eta = seg / gens_hechas * (MAX_GENS - gen)
            print(f"Gen {gen:3d}/{MAX_GENS} | gen: mejor {hist_mejor[-1]:7.1f} prom {hist_prom[-1]:7.1f} (ruido {ruido_gen:.3f}) "
                  f"| VAL base: {val_exito_base[-1]:5.1f}%/{val_choque_base[-1]:4.1f}% | VAL mapas nuevos: {val_exito_mapas[-1]:5.1f}%/{val_choque_mapas[-1]:4.1f}% (exito/choque) "
                  f"| puntaje {sc[k].item():6.1f} | sin mejora: {sin_mejora}/{PACIENCIA} | {seg / 60:5.1f} min (restante <= {eta / 60:5.1f} min)")
            guardar_estado(gen)
            if sin_mejora >= PACIENCIA:
                print(f"Parada temprana: {PACIENCIA} validaciones seguidas sin mejora (> {MEJORA_MIN} puntos).")
                parada = True
                break
        elif gen % 5 == 0:
            guardar_estado(gen)

        # ---------------- reproduccion (la mutacion se enfria con las generaciones) ----------------
        progreso = min(1.0, gen / MAX_GENS)
        sigma = 0.35 * (1.0 - 0.75 * progreso)          # 0.35 -> 0.0875
        p_mut = 0.16 - 0.06 * progreso                  # 0.16 -> 0.10
        nueva_pob = poblacion[elite_idx].clone()
        n_hijos = POP_SIZE - ELITE
        torneo_idx = torch.randint(0, POP_SIZE, (n_hijos, 4), device=device)
        ganadores = torneo_idx[torch.arange(n_hijos, device=device), torch.argmax(fit[torneo_idx], dim=1)]
        p1 = poblacion[ganadores]
        p2 = poblacion[ganadores[torch.randperm(n_hijos, device=device)]]
        alpha = torch.rand((n_hijos, 1), device=device)
        hijos = alpha * p1 + (1.0 - alpha) * p2
        mask = torch.rand_like(hijos) < p_mut
        hijos = torch.clamp(hijos + mask * torch.randn_like(hijos) * sigma, -4.5, 4.5)
        poblacion = torch.cat([nueva_pob, hijos], dim=0)

    # ---------------- confirmacion final en conjuntos NUEVOS (incluye mapas aleatorios nunca vistos) ----------------
    print(f"\nConfirmacion final: {len(hof_croms)} candidatos del salon de la fama en {sum(len(v) for v in grupos_conf.values())} escenarios nuevos x {CONF_REP} repeticiones con ruido...")
    cands = torch.stack(hof_croms)
    sc, f_c, ex_c, ch_c, pg_c = validar(cands, grupos_conf, CONF_REP, RUIDO_VAL)
    for i in range(len(cands)):
        print(f"  candidato {i + 1}: exito {100 * ex_c[i].item():5.1f}% | choque {100 * ch_c[i].item():4.1f}% | "
              f"base {100 * pg_c['base'][0][i].item():5.1f}%/{100 * pg_c['base'][1][i].item():4.1f}% | mapas nuevos {100 * pg_c['mapas'][0][i].item():5.1f}%/{100 * pg_c['mapas'][1][i].item():4.1f}% "
              f"| puntaje {sc[i].item():6.1f} (en validacion: {hof_scores[i]:6.1f})")
    kbest = int(torch.argmax(sc))
    mejor_crom = cands[kbest].clone()
    print(f"-> elegido: candidato {kbest + 1} (exito {100 * ex_c[kbest].item():.1f}%, choque {100 * ch_c[kbest].item():.1f}% en el conjunto de confirmacion)")

    dt_total = time.time() - t0
    print(f"\nEntrenamiento finalizado en {dt_total / 60:.1f} min ({gens_hechas} generaciones{', parada temprana' if parada else ''}).")

    ruta_salida = "modelo_hibrido_rapido.pt" if RAPIDO else RUTA_MODELO
    torch.save({
        "cromosoma": mejor_crom.cpu(),
        "cono_rad": CONO_ENTRENAMIENTO,          # el evaluador y el visor leen esto: v1/v2 no lo tienen -> 0.0 (1 rayo)
        "hist_mejor": hist_mejor, "hist_prom": hist_prom,
        "val_gen": val_gen, "val_fit": val_fit, "val_exito": val_exito, "val_choque": val_choque,
        "val_exito_base": val_exito_base, "val_choque_base": val_choque_base,
        "val_exito_mapas": val_exito_mapas, "val_choque_mapas": val_choque_mapas,
        "conf_exito": [100 * e.item() for e in ex_c], "conf_choque": [100 * c.item() for c in ch_c], "conf_elegido": kbest,
    }, ruta_salida)
    print(f"Modelo guardado en '{ruta_salida}'")

    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=150)
    gens = range(1, len(hist_mejor) + 1)
    axs[0].plot(gens, hist_mejor, "b-", linewidth=1.6, label="Mejor de la generación (tareas sorteadas)")
    axs[0].plot(gens, hist_prom, "g--", linewidth=1.3, label=f"Promedio población ({POP_SIZE})")
    axs[0].set_title("Fitness de entrenamiento"); axs[0].set_xlabel("Generación"); axs[0].set_ylabel("Fitness promedio")
    axs[0].grid(True, alpha=0.3); axs[0].legend(fontsize=8)
    axs[1].plot(val_gen, val_exito_base, "go-", markersize=3, label="Éxito, mapas base [%]")
    axs[1].plot(val_gen, val_exito_mapas, "gs--", markersize=3, label="Éxito, mapas aleatorios nuevos [%]")
    axs[1].plot(val_gen, val_choque_base, "ro-", markersize=3, label="Choques, mapas base [%]")
    axs[1].plot(val_gen, val_choque_mapas, "rs--", markersize=3, label="Choques, mapas aleatorios nuevos [%]")
    axs[1].set_title(f"Validación robusta (ruido {RUIDO_VAL}, {REP_VAL} repeticiones)")
    axs[1].set_xlabel("Generación"); axs[1].set_ylabel("%"); axs[1].set_ylim(-3, 103)
    axs[1].grid(True, alpha=0.3); axs[1].legend(fontsize=7)
    plt.tight_layout()
    nombre_fig = "evolucion_fitness_rapido.png" if RAPIDO else "evolucion_fitness_gpu_v4.png"
    plt.savefig(nombre_fig)
    print(f"Grafica guardada en '{nombre_fig}'")
