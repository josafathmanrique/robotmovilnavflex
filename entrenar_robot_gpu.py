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
RADIO_ROBOT = 0.25            # radio del robot / limite de colision [m]
UMBRAL_META = 0.55            # distancia a la que se considera meta alcanzada [m]
RUIDO_ENTRENAMIENTO = 0.02    # desviacion estandar del ruido sensorial usado al entrenar [m]
N_IN, N_HID, N_OUT = 8, 12, 2
NUM_GENES = (N_IN * N_HID + N_HID) + (N_HID * N_OUT + N_OUT)
RUTA_MODELO = "modelo_hibrido_gpu_v2.pt"   # el modelo anterior (modelo_hibrido_gpu.pt) NO se sobrescribe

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
                      max_pasos=MAX_PASOS, retornar_stats=False):
    """Fitness promedio de cada cromosoma sobre la lista de escenarios 'mapas'
    (cada escenario = dict con paredes, inicio, meta). Con retornar_stats=True devuelve
    ademas la fraccion de escenarios en que llego a la meta y en que choco."""
    N = cromosomas.shape[0]
    ang_sensores = torch.tensor([0.0, np.pi / 4, -np.pi / 4], device=device)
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

            d = leer_sensores_gpu(x, y, theta, paredes, ang_sensores, rango_max)
            if ruido_std > 0:
                d = torch.clamp(d + torch.randn_like(d) * ruido_std, 0.0, rango_max)

            col = verificar_colision_cuerpo(x, y, paredes, radio=RADIO_ROBOT) & activo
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
        fit_mapa -= torch.where(choco, 950.0, torch.zeros_like(fit_mapa))
        fitness_total += fit_mapa
        exito_total += llego.float()
        choque_total += choco.float()

    n_m = len(mapas)
    if retornar_stats:
        return fitness_total / n_m, exito_total / n_m, choque_total / n_m
    return fitness_total / n_m

# ==============================================================================
# 7. ENTRENAMIENTO EVOLUTIVO CON PARES INICIO-META ALEATORIOS
# ==============================================================================
if __name__ == "__main__":
    RAPIDO = "--rapido" in sys.argv       # prueba de humo: pocos individuos y generaciones

    POP_SIZE = 32 if RAPIDO else 512
    NUM_GENS = 4 if RAPIDO else 150
    ALEATORIOS_POR_MAPA = 1 if RAPIDO else 2     # pares aleatorios por mapa base y por generacion (3 mapas -> 6 o 12 escenarios extra)
    VALIDAR_CADA = 2 if RAPIDO else 10
    VAL_POR_MAPA = 2 if RAPIDO else 8            # pares de validacion no vistos por mapa base

    torch.manual_seed(42)
    mapas = crear_mapas(device)
    fis = FISVectorizado(device)
    base = mapas[:3]   # 3 geometrias distintas (los otros 3 escenarios reutilizan las mismas paredes)

    t_pool = time.time()
    gen_train = GeneradorPares(base, semilla=11, inicios_por_mapa=20 if RAPIDO else 100)
    gen_val = GeneradorPares(base, semilla=99, inicios_por_mapa=6 if RAPIDO else 20)
    mapas_val = mapas + gen_val.muestrear(VAL_POR_MAPA)
    print(f"Pares aleatorios disponibles (entrenamiento) por mapa: {[len(p) for p in gen_train.pool]} "
          f"| validacion fija: {len(mapas_val) - len(mapas)} pares no vistos ({time.time() - t_pool:.1f} s)")

    poblacion = torch.randn((POP_SIZE, NUM_GENES), device=device) * 0.7
    hist_mejor, hist_prom = [], []
    val_gen, val_fit, val_exito = [], [], []
    mejor_val = -1e9
    mejor_crom = None

    print(f"\nEntrenando {POP_SIZE} robots x {NUM_GENS} generaciones | cada generacion: {len(mapas)} escenarios fijos "
          f"+ {3 * ALEATORIOS_POR_MAPA} pares aleatorios nuevos...")
    t0 = time.time()

    for gen in range(1, NUM_GENS + 1):
        mapas_gen = mapas + gen_train.muestrear(ALEATORIOS_POR_MAPA)
        fit = evaluar_poblacion(poblacion, fis, mapas_gen, usar_ann=True, ruido_std=RUIDO_ENTRENAMIENTO)

        elite_idx = torch.topk(fit, k=8).indices
        hist_mejor.append(fit.max().item())
        hist_prom.append(fit.mean().item())

        # Seleccion del mejor modelo por VALIDACION (escenarios fijos + pares no vistos, sin ruido):
        # el fitness de entrenamiento cambia cada generacion (tareas sorteadas), asi que no es comparable entre generaciones.
        if gen == 1 or gen % VALIDAR_CADA == 0 or gen == NUM_GENS:
            cands = poblacion[elite_idx]
            f_v, ex_v, ch_v = evaluar_poblacion(cands, fis, mapas_val, usar_ann=True, ruido_std=0.0, retornar_stats=True)
            k = torch.argmax(f_v)
            val_gen.append(gen)
            val_fit.append(f_v[k].item())
            val_exito.append(100.0 * ex_v[k].item())
            if f_v[k].item() > mejor_val:
                mejor_val = f_v[k].item()
                mejor_crom = cands[k].clone()
            print(f"Gen {gen:3d}/{NUM_GENS} | Fit. gen (mejor/prom): {hist_mejor[-1]:7.1f} / {hist_prom[-1]:7.1f} "
                  f"| VALIDACION: fit {f_v[k].item():7.1f}, exito {100 * ex_v[k].item():5.1f}%, choque {100 * ch_v[k].item():4.1f}% "
                  f"| mejor val. hasta ahora: {mejor_val:7.1f}")

        nueva_pob = poblacion[elite_idx].clone()
        n_hijos = POP_SIZE - 8
        torneo_idx = torch.randint(0, POP_SIZE, (n_hijos, 4), device=device)
        ganadores = torneo_idx[torch.arange(n_hijos, device=device), torch.argmax(fit[torneo_idx], dim=1)]
        p1 = poblacion[ganadores]
        p2 = poblacion[ganadores[torch.randperm(n_hijos, device=device)]]

        alpha = torch.rand((n_hijos, 1), device=device)
        hijos = alpha * p1 + (1.0 - alpha) * p2
        mask = torch.rand_like(hijos) < 0.16
        hijos = torch.clamp(hijos + mask * torch.randn_like(hijos) * 0.35, -4.5, 4.5)
        poblacion = torch.cat([nueva_pob, hijos], dim=0)

    dt_total = time.time() - t0
    n_esc = len(mapas) + 3 * ALEATORIOS_POR_MAPA
    print(f"\nEntrenamiento finalizado en {dt_total:.1f} s ({POP_SIZE * NUM_GENS * n_esc:,} trayectorias).")

    ruta_salida = "modelo_hibrido_rapido.pt" if RAPIDO else RUTA_MODELO
    torch.save({
        "cromosoma": mejor_crom.cpu(),
        "hist_mejor": hist_mejor,
        "hist_prom": hist_prom,
        "val_gen": val_gen,
        "val_fit": val_fit,
        "val_exito": val_exito,
    }, ruta_salida)
    print(f"Modelo guardado en '{ruta_salida}' (mejor fitness de validacion: {mejor_val:.1f})")

    plt.figure(figsize=(8.5, 4.8), dpi=150)
    gens = range(1, NUM_GENS + 1)
    plt.plot(gens, hist_mejor, "b-", linewidth=1.8, label="Mejor de la generación (tareas sorteadas)")
    plt.plot(gens, hist_prom, "g--", linewidth=1.3, label=f"Promedio población ({POP_SIZE})")
    plt.plot(val_gen, val_fit, "ro-", linewidth=1.5, markersize=4, label="Validación (pares no vistos, sin ruido)")
    plt.title("Evolución del Fitness con pares inicio-meta aleatorios")
    plt.xlabel("Generación")
    plt.ylabel("Fitness promedio")
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    nombre_fig = "evolucion_fitness_rapido.png" if RAPIDO else "evolucion_fitness_gpu_v2.png"
    plt.savefig(nombre_fig)
    print(f"Grafica guardada en '{nombre_fig}'")
