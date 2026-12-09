"""
evaluar_modelo.py  -  Evaluacion del Proyecto 8 (FIS + ANN + GA)

Compara el FIS Base (27 reglas, sin ANN) contra el Hibrido (FIS + ANN + GA)
usando EXACTAMENTE la misma configuracion con la que se entreno
(1 rayo por sensor, dt = 0.12, 420 pasos max, colision de cuerpo completo, mismo freno cerca de la meta).

Mapas:
  - 6 de ENTRENAMIENTO (los de crear_mapas)
  - 2 de PRUEBA que el GA nunca vio (para hablar de generalizacion)

Salidas:
  metricas_deterministas.csv   (sin ruido: llego, choque, pasos, recorrido, distancia minima, fitness)
  metricas_ruido.csv           (tasa de exito / choque con ruido 0.02 y 0.04, 200 corridas por mapa)
  fig_trayectorias.png         (trayectorias FIS Base vs Hibrido en los 8 mapas)
  fig_distancia_obstaculos.png (distancia minima a las paredes vs tiempo)

Uso:
  python evaluar_modelo.py                 # usa modelo_hibrido_gpu.pt
  python evaluar_modelo.py mi_modelo.pt    # otro archivo
  python evaluar_modelo.py --no-show       # guarda las figuras sin abrir ventanas
"""
import sys
import csv
import numpy as np
import torch
import matplotlib.pyplot as plt

from entrenar_robot_gpu import FISVectorizado, leer_sensores_gpu, crear_mapas

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Parametros IDENTICOS a evaluar_poblacion() del entrenamiento
DT = 0.12
MAX_PASOS = 420
RANGO_MAX = 2.5
RADIO = 0.25
UMBRAL_META = 0.55
N_IN, N_HID, N_OUT = 8, 12, 2
ANG_SENSORES = torch.tensor([0.0, np.pi / 4, -np.pi / 4], device=device)


# ==============================================================================
# MAPAS DE PRUEBA (el GA nunca entreno en ellos)
# ==============================================================================
def crear_mapas_prueba(dev):
    borde = [[0, 0, 10, 0], [10, 0, 10, 10], [10, 10, 0, 10], [0, 10, 0, 0]]

    # A: dos habitaciones unidas por una puerta central + dos obstaculos sueltos
    pA = torch.tensor(borde + [
        [5.0, 0.0, 5.0, 4.2], [5.0, 5.8, 5.0, 10.0],
        [2.0, 6.5, 3.5, 6.5], [6.5, 3.5, 8.0, 3.5]
    ], dtype=torch.float32, device=dev)

    # B: "bolsillo en C" abierto hacia la meta: probar trampas de minimo local
    pB = torch.tensor(borde + [
        [4.0, 3.0, 4.0, 7.0], [4.0, 7.0, 7.0, 7.0], [4.0, 3.0, 7.0, 3.0]
    ], dtype=torch.float32, device=dev)

    return [
        {"nombre": "Prueba A (Puerta Central)", "paredes": pA, "inicio": [1.2, 8.8, -np.pi / 2], "meta": [8.8, 1.5]},
        {"nombre": "Prueba B (Bolsillo en C)",  "paredes": pB, "inicio": [1.2, 5.0, 0.0],        "meta": [8.8, 5.0]},
    ]


# ==============================================================================
# GEOMETRIA
# ==============================================================================
def dist_a_paredes(x, y, paredes):
    """Distancia del centro del robot a la pared mas cercana (N,)."""
    px, py = x.unsqueeze(1), y.unsqueeze(1)
    x1, y1 = paredes[:, 0].unsqueeze(0), paredes[:, 1].unsqueeze(0)
    x2, y2 = paredes[:, 2].unsqueeze(0), paredes[:, 3].unsqueeze(0)
    dx, dy = x2 - x1, y2 - y1
    t = torch.clamp(((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy + 1e-8), 0.0, 1.0)
    d = torch.sqrt((px - (x1 + t * dx)) ** 2 + (py - (y1 + t * dy)) ** 2)
    return torch.min(d, dim=1).values


# ==============================================================================
# SIMULACION (misma dinamica que evaluar_poblacion, pero registrando metricas)
# ==============================================================================
@torch.no_grad()
def simular(mapa, fis, crom=None, N=1, ruido=0.0):
    """crom=None -> FIS Base.  crom=tensor(134,) -> Hibrido.  N robots en paralelo (mismo cromosoma)."""
    paredes = mapa["paredes"]
    meta_x, meta_y = mapa["meta"]

    if crom is not None:
        C = crom.to(device).unsqueeze(0).expand(N, -1)
        idx1 = N_IN * N_HID
        W1 = C[:, :idx1].reshape(N, N_HID, N_IN)
        b1 = C[:, idx1:idx1 + N_HID].unsqueeze(2)
        idx2 = idx1 + N_HID
        W2 = C[:, idx2:idx2 + N_HID * N_OUT].reshape(N, N_OUT, N_HID)
        b2 = C[:, idx2 + N_HID * N_OUT:].unsqueeze(2)

    x = torch.full((N,), float(mapa["inicio"][0]), device=device)
    y = torch.full((N,), float(mapa["inicio"][1]), device=device)
    theta = torch.full((N,), float(mapa["inicio"][2]), device=device)
    v_prev = torch.zeros(N, device=device)
    w_prev = torch.zeros(N, device=device)

    activo = torch.ones(N, dtype=torch.bool, device=device)
    choco = torch.zeros(N, dtype=torch.bool, device=device)
    llego = torch.zeros(N, dtype=torch.bool, device=device)
    pasos_fin = torch.full((N,), float(MAX_PASOS), device=device)
    min_dist_pared = torch.full((N,), float("inf"), device=device)
    recorrido = torch.zeros(N, device=device)
    min_dist_meta = torch.sqrt((meta_x - x) ** 2 + (meta_y - y) ** 2)
    suma_margen = torch.zeros(N, device=device)
    giro_acum = torch.zeros(N, device=device)

    tray = [torch.stack([x, y], dim=1)]
    dist_hist = []

    for paso in range(MAX_PASOS):
        if not activo.any():
            break

        d = leer_sensores_gpu(x, y, theta, paredes, ANG_SENSORES, RANGO_MAX)
        if ruido > 0:
            d = torch.clamp(d + torch.randn_like(d) * ruido, 0.0, RANGO_MAX)

        dp = dist_a_paredes(x, y, paredes)
        min_dist_pared = torch.where(activo, torch.minimum(min_dist_pared, dp), min_dist_pared)
        dist_hist.append(torch.where(activo, dp, torch.full_like(dp, float("nan"))))

        col = (dp <= RADIO) & activo
        choco |= col
        pasos_fin = torch.where(col, torch.full_like(pasos_fin, float(paso)), pasos_fin)
        activo &= ~col

        dist_meta = torch.sqrt((meta_x - x) ** 2 + (meta_y - y) ** 2)
        min_dist_meta = torch.minimum(min_dist_meta, dist_meta)

        hit = (dist_meta < UMBRAL_META) & activo
        llego |= hit
        pasos_fin = torch.where(hit, torch.full_like(pasos_fin, float(paso)), pasos_fin)
        activo &= ~hit

        v_fis, w_fis = fis.forward(d)

        if crom is not None:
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
            factor_freno = torch.clamp(dist_meta / 1.4, min=0.25, max=1.0)
            v = torch.clamp((v_fis + 0.45 * y_corr[:, 0]) * factor_freno, 0.05, 1.0)
            w = torch.clamp(w_fis + 2.10 * y_corr[:, 1], -2.4, 2.4)
        else:
            v, w = v_fis, w_fis

        v = torch.where(activo, v, torch.zeros_like(v))
        w = torch.where(activo, w, torch.zeros_like(w))

        x = x + v * torch.cos(theta) * DT
        y = y + v * torch.sin(theta) * DT
        theta = torch.atan2(torch.sin(theta + w * DT), torch.cos(theta + w * DT))
        v_prev, w_prev = v, w
        recorrido += v * DT
        suma_margen += torch.where(activo, torch.min(d, dim=1).values, torch.zeros_like(v))
        giro_acum += torch.where(activo, torch.abs(w) * DT, torch.zeros_like(w))
        tray.append(torch.stack([x, y], dim=1))

    dist_final = torch.sqrt((meta_x - x) ** 2 + (meta_y - y) ** 2)

    # Misma formula de fitness que el entrenamiento (para poder comparar con la curva del GA)
    fit = 1200.0 - 95.0 * dist_final - 45.0 * min_dist_meta + 0.25 * suma_margen - 8.0 * giro_acum
    fit = fit + torch.where(llego, 2600.0 + 3.5 * (MAX_PASOS - pasos_fin), torch.zeros_like(fit))
    fit = fit - torch.where(choco, torch.full_like(fit, 950.0), torch.zeros_like(fit))

    return {
        "llego": llego, "choco": choco, "pasos": pasos_fin,
        "min_dist": min_dist_pared, "recorrido": recorrido, "fitness": fit,
        "tray": torch.stack(tray, dim=0).cpu().numpy(),             # (T+1, N, 2)
        "dist_hist": torch.stack(dist_hist, dim=0).cpu().numpy(),   # (T, N)
    }


# ==============================================================================
# UTILIDADES DE REPORTE
# ==============================================================================
def dibujar_paredes(ax, paredes):
    for p in paredes.cpu().numpy():
        ax.plot([p[0], p[2]], [p[1], p[3]], "k-", linewidth=2.2)


def imprimir_tabla(titulo, encabezados, filas):
    print("\n" + titulo)
    anchos = [max(len(str(encabezados[i])), *(len(str(f[i])) for f in filas)) for i in range(len(encabezados))]
    linea = " | ".join(str(h).ljust(anchos[i]) for i, h in enumerate(encabezados))
    print(linea)
    print("-" * len(linea))
    for f in filas:
        print(" | ".join(str(f[i]).ljust(anchos[i]) for i in range(len(encabezados))))


def guardar_csv(nombre, encabezados, filas):
    with open(nombre, "w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.writer(fh)
        wr.writerow(encabezados)
        wr.writerows(filas)
    print(f"  -> guardado: {nombre}")


# ==============================================================================
# PRINCIPAL
# ==============================================================================
if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    ruta_modelo = args[0] if args else "modelo_hibrido_gpu.pt"
    mostrar = "--no-show" not in sys.argv

    torch.manual_seed(0)  # ruido reproducible

    ckpt = torch.load(ruta_modelo, map_location=device, weights_only=True)
    crom = ckpt["cromosoma"].to(device)
    esperados = (N_IN * N_HID + N_HID) + (N_HID * N_OUT + N_OUT)
    assert crom.numel() == esperados, f"El cromosoma tiene {crom.numel()} genes y se esperaban {esperados}"
    print(f"Modelo cargado: {ruta_modelo} | genes: {crom.numel()} | dispositivo: {device}")

    fis = FISVectorizado(device)
    mapas_train = crear_mapas(device)
    mapas_test = crear_mapas_prueba(device)
    todos = [(m, "Entrenamiento") for m in mapas_train] + [(m, "PRUEBA (no vista)") for m in mapas_test]

    controles = [("FIS Base", None), ("Hibrido", crom)]

    # ---------------------------------------------------------------- 1) Deterministas (sin ruido)
    filas_det, resultados = [], {}
    for m, tipo in todos:
        for nombre_ctrl, c in controles:
            r = simular(m, fis, c, N=1, ruido=0.0)
            resultados[(m["nombre"], nombre_ctrl)] = r
            pasos = int(r["pasos"][0].item())
            filas_det.append([
                m["nombre"], tipo, nombre_ctrl,
                "SI" if r["llego"][0] else "no",
                "SI" if r["choco"][0] else "no",
                pasos, f"{pasos * DT:.1f}",
                f"{r['recorrido'][0].item():.2f}",
                f"{r['min_dist'][0].item():.2f}",
                f"{r['fitness'][0].item():.1f}",
            ])
    enc_det = ["Mapa", "Tipo", "Control", "Llego", "Choque", "Pasos", "Tiempo[s]", "Recorrido[m]", "DistMinPared[m]", "Fitness"]
    imprimir_tabla("=== RESULTADOS SIN RUIDO (1 corrida por mapa) ===", enc_det, filas_det)
    guardar_csv("metricas_deterministas.csv", enc_det, filas_det)

    fit_train = np.mean([resultados[(m["nombre"], "Hibrido")]["fitness"][0].item() for m in mapas_train])
    fit_train_fis = np.mean([resultados[(m["nombre"], "FIS Base")]["fitness"][0].item() for m in mapas_train])
    print(f"\nFitness promedio en los 6 mapas de entrenamiento (sin ruido):  Hibrido = {fit_train:.1f} | FIS Base = {fit_train_fis:.1f}")
    print("(El log de entrenamiento uso ruido 0.02, asi que debe quedar cercano pero no identico al valor del Hibrido.)")

    # ---------------------------------------------------------------- 2) Robustez con ruido
    N_RUIDO = 200
    niveles = [0.02, 0.04]
    filas_ruido = []
    for m, tipo in todos:
        for nombre_ctrl, c in controles:
            fila = [m["nombre"], tipo, nombre_ctrl]
            for s in niveles:
                r = simular(m, fis, c, N=N_RUIDO, ruido=s)
                fila += [f"{100 * r['llego'].float().mean().item():.1f}", f"{100 * r['choco'].float().mean().item():.1f}"]
            filas_ruido.append(fila)
    enc_ruido = ["Mapa", "Tipo", "Control"]
    for s in niveles:
        enc_ruido += [f"Exito%@{s}", f"Choque%@{s}"]
    imprimir_tabla(f"=== ROBUSTEZ CON RUIDO SENSORIAL ({N_RUIDO} corridas por mapa y control) ===", enc_ruido, filas_ruido)
    guardar_csv("metricas_ruido.csv", enc_ruido, filas_ruido)

    # Resumen entrenamiento vs prueba (ruido 0.02)
    print("\n=== RESUMEN: tasa de exito promedio con ruido 0.02 ===")
    for nombre_ctrl, _ in controles:
        for etiqueta in ("Entrenamiento", "PRUEBA (no vista)"):
            vals = [float(f[3]) for f in filas_ruido if f[2] == nombre_ctrl and f[1] == etiqueta]
            print(f"  {nombre_ctrl:9s} | {etiqueta:18s} | exito medio = {np.mean(vals):5.1f}%")

    # ---------------------------------------------------------------- 3) Figuras
    fig1, axs1 = plt.subplots(2, 4, figsize=(20, 10.5))
    fig2, axs2 = plt.subplots(2, 4, figsize=(20, 8.5))
    for k, (m, tipo) in enumerate(todos):
        a1, a2 = axs1.flat[k], axs2.flat[k]

        # Trayectorias
        dibujar_paredes(a1, m["paredes"])
        r_f = resultados[(m["nombre"], "FIS Base")]
        r_h = resultados[(m["nombre"], "Hibrido")]
        tf = r_f["tray"][:int(r_f["pasos"][0].item()) + 1, 0, :]
        th = r_h["tray"][:int(r_h["pasos"][0].item()) + 1, 0, :]
        l_f, = a1.plot(tf[:, 0], tf[:, 1], "r--", linewidth=1.6)
        l_h, = a1.plot(th[:, 0], th[:, 1], "b-", linewidth=2.2)
        a1.plot(m["inicio"][0], m["inicio"][1], "ko", markerfacecolor="y", markersize=9)
        a1.plot(m["meta"][0], m["meta"][1], "gp", markerfacecolor="g", markersize=15)
        a1.set_xlim(-0.5, 10.5); a1.set_ylim(-0.5, 10.5); a1.set_aspect("equal"); a1.grid(alpha=0.3)
        marca = "" if tipo == "Entrenamiento" else "  [PRUEBA]"
        a1.set_title(f"{m['nombre']}{marca}", fontsize=10, color="crimson" if marca else "black")
        a1.set_xlabel("X [m]"); a1.set_ylabel("Y [m]")
        if k == 0:
            a1.legend([l_f, l_h], ["FIS Base (27 reglas)", "Hibrido (FIS+ANN+GA)"], loc="upper right", fontsize=8)

        # Distancia minima a paredes
        for r, est, lab in ((r_f, "r--", "FIS Base"), (r_h, "b-", "Hibrido")):
            serie = r["dist_hist"][:, 0]
            serie = serie[~np.isnan(serie)]
            a2.plot(np.arange(len(serie)) * DT, serie, est, linewidth=1.6, label=lab)
        a2.axhline(RADIO, color="k", linestyle=":", label="Limite de colision")
        a2.set_title(f"{m['nombre']}{marca}", fontsize=10, color="crimson" if marca else "black")
        a2.set_xlabel("Tiempo [s]"); a2.set_ylabel("Distancia a pared [m]"); a2.grid(alpha=0.3)
        if k == 0:
            a2.legend(fontsize=8)

    fig1.suptitle("Trayectorias: FIS Base vs Hibrido (sin ruido)", fontsize=14)
    fig2.suptitle("Distancia minima a las paredes a lo largo del tiempo (sin ruido)", fontsize=14)
    fig1.tight_layout(h_pad=3.0, rect=[0, 0, 1, 0.96]); fig2.tight_layout(h_pad=3.0, rect=[0, 0, 1, 0.96])
    fig1.savefig("fig_trayectorias.png", dpi=150)
    fig2.savefig("fig_distancia_obstaculos.png", dpi=150)
    print("\n  -> guardado: fig_trayectorias.png")
    print("  -> guardado: fig_distancia_obstaculos.png")

    if mostrar:
        plt.show()
