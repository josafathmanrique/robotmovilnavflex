import time
import torch
import numpy as np
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Dispositivo activo: {device} | {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}")

# ==============================================================================
# 1. MULTI-MAPAS CON METAS EN TODAS LAS DIRECCIONES (360 GRADOS)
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
        # 3 escenarios adicionales con metas en esquina inferior / invertidas para generalización 360°
        {"nombre": "Mapa 1b (Meta Esquina Inf)",    "paredes": m1, "inicio": [1.2, 1.2, np.pi / 2], "meta": [8.8, 1.2]},
        {"nombre": "Mapa 2b (Retorno Invertido)",   "paredes": m2, "inicio": [8.8, 8.8, np.pi],     "meta": [1.2, 1.2]},
        {"nombre": "Mapa 3b (Meta Cruzada)",        "paredes": m3, "inicio": [8.8, 1.2, np.pi / 2], "meta": [1.2, 8.8]},
    ]

# ==============================================================================
# 2. MOTOR DIFUSO MAMDANI VECTORIZADO EN GPU (3 SENSORES, 27 REGLAS)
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
# 3. RAYCASTING Y COLISIÓN DE CUERPO COMPLETO EN GPU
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
# 4. EVALUACIÓN EN LOTE (FIS + ANN + FRENADO ANTI-ÓRBITA)
# ==============================================================================
@torch.no_grad()
def evaluar_poblacion(cromosomas, fis, mapas, usar_ann=True, ruido_std=0.02, max_pasos=420):
    N = cromosomas.shape[0]
    ang_sensores = torch.tensor([0.0, np.pi / 4, -np.pi / 4], device=device)
    dt, rango_max = 0.12, 2.5

    n_in, n_hid, n_out = 8, 12, 2
    idx1 = n_in * n_hid
    W1 = cromosomas[:, :idx1].view(N, n_hid, n_in)
    b1 = cromosomas[:, idx1:idx1 + n_hid].unsqueeze(2)
    idx2 = idx1 + n_hid
    W2 = cromosomas[:, idx2:idx2 + n_hid * n_out].view(N, n_out, n_hid)
    b2 = cromosomas[:, idx2 + n_hid * n_out:].unsqueeze(2)

    fitness_total = torch.zeros(N, device=device)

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

            col = verificar_colision_cuerpo(x, y, paredes, radio=0.25) & activo
            choco |= col
            activo &= ~col

            dist_meta = torch.sqrt((meta_x - x) ** 2 + (meta_y - y) ** 2)
            min_dist_meta = torch.minimum(min_dist_meta, dist_meta)

            hit_meta = (dist_meta < 0.55) & activo
            llego |= hit_meta
            pasos_usados = torch.where(hit_meta, torch.tensor(float(paso), device=device), pasos_usados)
            activo &= ~hit_meta

            v_fis, w_fis = fis.forward(d)

            if usar_ann:
                ang_meta = torch.atan2(meta_y - y, meta_x - x)
                err_ang = torch.atan2(torch.sin(ang_meta - theta), torch.cos(ang_meta - theta))

                x_in = torch.stack([
                    d[:, 0] / rango_max, d[:, 1] / rango_max, d[:, 2] / rango_max,
                    torch.clamp(dist_meta / 12.0, max=1.0),
                    torch.sin(err_ang), torch.cos(err_ang),
                    v_prev, w_prev / 2.2
                ], dim=1).unsqueeze(2)

                h = torch.tanh(torch.bmm(W1, x_in) + b1)
                y_corr = torch.tanh(torch.bmm(W2, h) + b2).squeeze(2)

                # Desaceleración suave cerca de la meta para evitar órbitas
                factor_freno = torch.clamp(dist_meta / 1.4, min=0.25, max=1.0)
                v = torch.clamp((v_fis + 0.45 * y_corr[:, 0]) * factor_freno, 0.05, 1.0)
                w = torch.clamp(w_fis + 2.10 * y_corr[:, 1], -2.4, 2.4)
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

    return fitness_total / len(mapas)

# ==============================================================================
# 5. ENTRENAMIENTO EVOLUTIVO MULTI-ESCENARIO EN GPU
# ==============================================================================
if __name__ == "__main__":
    torch.manual_seed(42)
    mapas = crear_mapas(device)
    fis = FISVectorizado(device)

    pop_size = 512
    num_gens = 120
    num_genes = (8 * 12 + 12) + (12 * 2 + 2)

    poblacion = torch.randn((pop_size, num_genes), device=device) * 0.7
    hist_mejor, hist_prom = [], []
    mejor_fit = -1e9
    mejor_crom = None

    print(f"\nEntrenando {pop_size} robots x {num_gens} generaciones en {len(mapas)} escenarios 360°...")
    t0 = time.time()

    for gen in range(1, num_gens + 1):
        fit = evaluar_poblacion(poblacion, fis, mapas, usar_ann=True, ruido_std=0.02)
        max_val, max_idx = torch.max(fit, dim=0)
        if max_val.item() > mejor_fit:
            mejor_fit = max_val.item()
            mejor_crom = poblacion[max_idx].clone()

        hist_mejor.append(mejor_fit)
        hist_prom.append(fit.mean().item())

        elite_idx = torch.topk(fit, k=8).indices
        nueva_pob = poblacion[elite_idx].clone()

        n_hijos = pop_size - 8
        torneo_idx = torch.randint(0, pop_size, (n_hijos, 4), device=device)
        ganadores = torneo_idx[torch.arange(n_hijos, device=device), torch.argmax(fit[torneo_idx], dim=1)]
        p1 = poblacion[ganadores]
        p2 = poblacion[ganadores[torch.randperm(n_hijos, device=device)]]

        alpha = torch.rand((n_hijos, 1), device=device)
        hijos = alpha * p1 + (1.0 - alpha) * p2
        mask = torch.rand_like(hijos) < 0.16
        hijos = torch.clamp(hijos + mask * torch.randn_like(hijos) * 0.35, -4.5, 4.5)
        poblacion = torch.cat([nueva_pob, hijos], dim=0)

        if gen % 15 == 0 or gen == 1:
            print(f"Gen {gen:3d}/{num_gens} | Mejor Fitness (6 Escenarios): {mejor_fit:7.1f} | Promedio: {fit.mean().item():7.1f}")

    dt_total = time.time() - t0
    print(f"\nEntrenamiento finalizado en {dt_total:.2f} s ({pop_size * num_gens * len(mapas):,} trayectorias).")

    torch.save({
        "cromosoma": mejor_crom.cpu(),
        "hist_mejor": hist_mejor,
        "hist_prom": hist_prom
    }, "modelo_hibrido_gpu.pt")
    print("Modelo actualizado en 'modelo_hibrido_gpu.pt'")

    plt.figure(figsize=(8, 4.5), dpi=150)
    plt.plot(range(1, num_gens + 1), hist_mejor, "b-", linewidth=2, label="Mejor Individuo (6 Escenarios 360°)")
    plt.plot(range(1, num_gens + 1), hist_prom, "g--", linewidth=1.3, label="Promedio Población (512)")
    plt.title("Evolución del Fitness Multi-Escenario 360° en GPU (RTX 5060)")
    plt.xlabel("Generación")
    plt.ylabel("Fitness Promedio (6 Escenarios)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("evolucion_fitness_gpu.png")
    print("Gráfica actualizada en 'evolucion_fitness_gpu.png'")