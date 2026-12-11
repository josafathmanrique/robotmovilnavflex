"""
evaluar_modelo.py  -  Evaluacion del Proyecto 8 (FIS + ANN + GA)

Compara el FIS Base (27 reglas, sin ANN) contra el Hibrido (FIS + ANN + GA) usando la MISMA ley de control,
dinamica y parametros del entrenamiento (todo se importa de entrenar_robot_gpu.py).

Que mide:
  1) Escenarios fijos sin ruido: 6 de entrenamiento + 2 mapas de PRUEBA con paredes nunca vistas.
  2) Robustez con ruido sensorial (0.02 y 0.04), 200 corridas por escenario.
  3) GENERALIZACION a pares inicio-meta aleatorios NUNCA vistos, en los 3 mapas base (100 pares por mapa).
  4) GENERALIZACION A ENTORNOS NUEVOS: pares aleatorios en 5 geometrias de paredes que el GA nunca vio
     (Prueba A, Prueba B y los mapas Nuevo C, D y E), 100 pares por mapa.
  5) GENERALIZACION A MAPAS ALEATORIOS NUNCA VISTOS: 40 mapas de paredes generadas al azar (semilla de evaluacion
     distinta a las de entrenamiento/validacion/confirmacion), 4 pares por mapa.

Salidas (el sufijo es el nombre del modelo, para poder comparar modelos sin sobrescribir):
  metricas_deterministas_<modelo>.csv, metricas_ruido_<modelo>.csv, metricas_pares_aleatorios_<modelo>.csv
  metricas_mapas_nuevos_<modelo>.csv, fig_mapas_nuevos_<modelo>.png   (seccion 4)
  metricas_mapas_aleatorios_<modelo>.csv, resumen_mapas_aleatorios_<modelo>.csv, fig_mapas_aleatorios_<modelo>.png   (seccion 5)
  fig_trayectorias_<modelo>.png, fig_distancia_obstaculos_<modelo>.png

Uso:
  python evaluar_modelo.py                          # modelo_hibrido_gpu_v4.pt
  python evaluar_modelo.py modelo_hibrido_gpu_v3.pt # otro modelo (v1/v2 se evaluan con 1 rayo por sensor, como se entrenaron)
  python evaluar_modelo.py --no-show                # guarda las figuras sin abrir ventanas
  python evaluar_modelo.py --solo-nuevos            # SOLO las secciones 4 y 5 (paredes nuevas), rapido
"""
import sys
import csv
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt

from entrenar_robot_gpu import (
    device, FISVectorizado, leer_sensores_cono, crear_mapas, crear_mapas_prueba, GeneradorPares, GeneradorMapas,
    decodificar_ann, control_hibrido, NUM_GENES, RUTA_MODELO,
    DT_SIM as DT, MAX_PASOS, RANGO_MAX, RADIO_ROBOT as RADIO, UMBRAL_META, PENALIZACION_CHOQUE,
)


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
def simular(mapa, fis, crom=None, N=1, ruido=0.0, inicios=None, metas=None, cono=0.0):
    """crom=None -> FIS Base.  crom=tensor(NUM_GENES,) -> Hibrido.
    N robots en paralelo. Por defecto todos salen del inicio/meta del mapa; con 'inicios' (N,3) y 'metas' (N,2)
    cada robot puede tener su propio par inicio-meta (misma geometria de paredes).
    cono: semiancho del haz de los sensores [rad] (0 = un rayo, como en los modelos v1/v2)."""
    paredes = mapa["paredes"]

    ann = None
    if crom is not None:
        ann = decodificar_ann(crom.to(device).unsqueeze(0).expand(N, -1))

    if inicios is None:
        x = torch.full((N,), float(mapa["inicio"][0]), device=device)
        y = torch.full((N,), float(mapa["inicio"][1]), device=device)
        theta = torch.full((N,), float(mapa["inicio"][2]), device=device)
        meta_x, meta_y = mapa["meta"]
    else:
        x, y, theta = inicios[:, 0].clone(), inicios[:, 1].clone(), inicios[:, 2].clone()
        meta_x, meta_y = metas[:, 0], metas[:, 1]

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

        d = leer_sensores_cono(x, y, theta, paredes, cono, RANGO_MAX)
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

        if ann is not None:
            v, w = control_hibrido(v_fis, w_fis, d, x, y, theta, meta_x, meta_y, v_prev, w_prev, ann)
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
    fit = fit - torch.where(choco, torch.full_like(fit, PENALIZACION_CHOQUE), torch.zeros_like(fit))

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
# SECCION 4: ENTORNOS NUEVOS (paredes que el GA nunca vio) CON PARES ALEATORIOS
# ==============================================================================
def crear_mapas_nuevos(dev):
    """Tres geometrias de paredes distintas a las de entrenamiento y a las Pruebas A/B."""
    borde = [[0, 0, 10, 0], [10, 0, 10, 10], [10, 10, 0, 10], [0, 10, 0, 0]]
    T = lambda extra: torch.tensor(borde + extra, dtype=torch.float32, device=dev)
    pC = T([  # columnas dispersas (separacion >= 1.5 m)
        [2.0, 1.8, 2.0, 3.4], [3.8, 3.2, 5.4, 3.2], [7.0, 1.5, 7.0, 3.0], [1.5, 5.6, 3.0, 5.6],
        [4.6, 6.4, 4.6, 8.0], [6.4, 5.0, 8.0, 5.0], [7.6, 7.0, 7.6, 8.4], [1.8, 7.8, 3.0, 7.8]])
    pD = T([  # serpentina vertical: pasillos de 2 m y 4 giros en U
        [2.0, 0.0, 2.0, 7.2], [4.0, 10.0, 4.0, 2.8], [6.0, 0.0, 6.0, 7.2], [8.0, 10.0, 8.0, 2.8]])
    pE = T([  # cuatro cuartos con 4 puertas de 1.8 m
        [5.0, 0.0, 5.0, 2.5], [5.0, 4.3, 5.0, 6.7], [5.0, 8.5, 5.0, 10.0],
        [0.0, 5.0, 1.7, 5.0], [3.5, 5.0, 5.0, 5.0], [5.0, 5.0, 6.7, 5.0], [8.5, 5.0, 10.0, 5.0]])
    return [
        {"nombre": "Nuevo C (Columnas Dispersas)", "paredes": pC, "inicio": [1.0, 1.0, 0.0], "meta": [9.0, 9.0]},
        {"nombre": "Nuevo D (Serpentina Vertical)", "paredes": pD, "inicio": [1.0, 1.0, 1.5], "meta": [9.0, 9.0]},
        {"nombre": "Nuevo E (Cuatro Cuartos)", "paredes": pE, "inicio": [1.0, 1.0, 0.0], "meta": [9.0, 9.0]},
    ]


def evaluar_mapas_nuevos(fis, crom, cono, suf, mostrar):
    N_PARES, N_FIG = 100, 15
    NIVELES = (0.0, 0.02, 0.04)
    controles = [("FIS Base", None), ("Hibrido", crom)]
    mapas_n = crear_mapas_prueba(device) + crear_mapas_nuevos(device)
    gen = GeneradorPares(mapas_n, semilla=3030, inicios_por_mapa=80, metas_por_inicio=2)
    por_mapa = gen.muestrear_por_mapa(N_PARES)

    filas = []
    for m, pares in zip(mapas_n, por_mapa):
        ini = torch.tensor([p["inicio"] for p in pares], dtype=torch.float32, device=device)
        met = torch.tensor([p["meta"] for p in pares], dtype=torch.float32, device=device)
        for nombre_ctrl, c in controles:
            for s in NIVELES:
                r = simular(m, fis, c, N=len(pares), ruido=s, inicios=ini, metas=met, cono=cono)
                ok = r["llego"]
                ex, ch = 100 * ok.float().mean().item(), 100 * r["choco"].float().mean().item()
                pasos_ok = r["pasos"][ok].mean().item() if ok.any() else float("nan")
                rec_ok = r["recorrido"][ok].mean().item() if ok.any() else float("nan")
                p5 = torch.quantile(r["min_dist"][ok], 0.05).item() if ok.sum() > 1 else float("nan")
                filas.append([m["nombre"], len(pares), nombre_ctrl, s, f"{ex:.1f}", f"{ch:.1f}", f"{100 - ex - ch:.1f}",
                              f"{pasos_ok:.0f}", f"{rec_ok:.1f}", f"{p5:.2f}"])
    enc = ["Mapa", "Pares", "Control", "Ruido", "Exito%", "Choque%", "TiempoAgotado%", "PasosMed(exitos)", "Recorrido[m](exitos)", "MargenP5[m](exitos)"]
    imprimir_tabla("=== ENTORNOS NUEVOS: PARES ALEATORIOS EN PAREDES QUE EL GA NUNCA VIO ===", enc, filas)
    guardar_csv(f"metricas_mapas_nuevos_{suf}.csv", enc, filas)

    print("\n=== RESUMEN ENTORNOS NUEVOS (promedio de los 5 mapas) ===")
    for nombre_ctrl, _ in controles:
        for s in NIVELES:
            sel = [f for f in filas if f[2] == nombre_ctrl and f[3] == s]
            print(f"  {nombre_ctrl:9s} | ruido {s:4.2f} | exito = {np.mean([float(f[4]) for f in sel]):5.1f}% "
                  f"| choque = {np.mean([float(f[5]) for f in sel]):5.1f}% | tiempo agotado = {np.mean([float(f[6]) for f in sel]):5.1f}%")

    # Figura: 15 trayectorias del hibrido por mapa (ruido 0.02) + barras de exito
    fig, axs = plt.subplots(2, 3, figsize=(18, 11.5))
    for k, (m, pares) in enumerate(zip(mapas_n, por_mapa)):
        ax = axs.flat[k]
        n = min(N_FIG, len(pares))
        ini = torch.tensor([p["inicio"] for p in pares[:n]], dtype=torch.float32, device=device)
        met = torch.tensor([p["meta"] for p in pares[:n]], dtype=torch.float32, device=device)
        r = simular(m, fis, crom, N=n, ruido=0.02, inicios=ini, metas=met, cono=cono)
        dibujar_paredes(ax, m["paredes"])
        for i in range(n):
            tr = r["tray"][:int(r["pasos"][i].item()) + 1, i, :]
            color = "tab:green" if r["llego"][i] else ("tab:red" if r["choco"][i] else "darkorange")
            ax.plot(tr[:, 0], tr[:, 1], "-", color=color, linewidth=1.3, alpha=0.85)
            ax.plot(pares[i]["inicio"][0], pares[i]["inicio"][1], "o", color="goldenrod", markersize=5, markeredgecolor="k")
            ax.plot(pares[i]["meta"][0], pares[i]["meta"][1], "*", color=color, markersize=11, markeredgecolor="k")
        ex_h = [float(f[4]) for f in filas if f[0] == m["nombre"] and f[2] == "Hibrido" and f[3] == 0.02][0]
        ax.set_title(f"{m['nombre']}\nHibrido, ruido 0.02: exito {ex_h:.0f}% (100 pares); se dibujan {n}", fontsize=10)
        ax.set_xlim(-0.5, 10.5); ax.set_ylim(-0.5, 10.5); ax.set_aspect("equal"); ax.grid(alpha=0.3)
    ax = axs.flat[5]
    x = np.arange(len(mapas_n)); w = 0.38
    for j, (nombre_ctrl, col) in enumerate((("FIS Base", "tab:red"), ("Hibrido", "tab:blue"))):
        vals = [float([f for f in filas if f[0] == m["nombre"] and f[2] == nombre_ctrl and f[3] == 0.02][0][4]) for m in mapas_n]
        ax.bar(x + (j - 0.5) * w, vals, w, label=nombre_ctrl, color=col)
    ax.set_xticks(x); ax.set_xticklabels([m["nombre"].split(" (")[0] for m in mapas_n], fontsize=9)
    ax.set_ylabel("Exito [%] (ruido 0.02)"); ax.set_ylim(0, 105); ax.grid(axis="y", alpha=0.3); ax.legend()
    ax.set_title("Exito por entorno nuevo", fontsize=10)
    fig.suptitle("Entornos con paredes nuevas: trayectorias del Hibrido (verde = llego, rojo = choque, naranja = tiempo agotado)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(f"fig_mapas_nuevos_{suf}.png", dpi=150)
    print(f"\n  -> guardado: fig_mapas_nuevos_{suf}.png")
    if mostrar:
        plt.show()


# ==============================================================================
# SECCION 5: MAPAS DE PAREDES ALEATORIAS NUNCA VISTOS
# ==============================================================================
def evaluar_mapas_aleatorios(fis, crom, cono, suf, mostrar):
    N_MAPAS, PARES_POR_MAPA, REP, RUIDO_N = 40, 4, 5, 0.03
    gm = GeneradorMapas(semilla=90001, dev=device)      # semilla propia de evaluacion
    mapas_r, pares_r = [], []
    while len(mapas_r) < N_MAPAS:
        m = gm.generar()
        if m is None:
            continue
        gp = GeneradorPares([m], semilla=int(gm.rng.randint(1 << 30)), inicios_por_mapa=8, metas_por_inicio=1, holgura_nodo=0.65)
        if len(gp.pool[0]) >= PARES_POR_MAPA:
            mapas_r.append(m)
            pares_r.append(gp.pool[0][:PARES_POR_MAPA])

    controles = [("FIS Base", None), ("Hibrido", crom)]
    acum = {(c, s): {"llego": [], "choco": [], "pasos": [], "rec": [], "min": []} for c, _ in controles for s in (0.0, RUIDO_N)}
    filas = []
    for k, (m, pares) in enumerate(zip(mapas_r, pares_r)):
        ini = torch.tensor([p["inicio"] for p in pares], dtype=torch.float32, device=device)
        met = torch.tensor([p["meta"] for p in pares], dtype=torch.float32, device=device)
        for nombre_ctrl, c in controles:
            for s in (0.0, RUIDO_N):
                rep_n = 1 if s == 0.0 else REP
                r = simular(m, fis, c, N=len(pares) * rep_n, ruido=s, inicios=ini.repeat_interleave(rep_n, 0),
                            metas=met.repeat_interleave(rep_n, 0), cono=cono)
                a = acum[(nombre_ctrl, s)]
                a["llego"].append(r["llego"]); a["choco"].append(r["choco"]); a["pasos"].append(r["pasos"])
                a["rec"].append(r["recorrido"]); a["min"].append(r["min_dist"])
                ex, ch = 100 * r["llego"].float().mean().item(), 100 * r["choco"].float().mean().item()
                filas.append([k + 1, m["paredes"].shape[0], nombre_ctrl, s, f"{ex:.1f}", f"{ch:.1f}", f"{100 - ex - ch:.1f}"])
    guardar_csv(f"metricas_mapas_aleatorios_{suf}.csv", ["Mapa", "NParedes", "Control", "Ruido", "Exito%", "Choque%", "TiempoAgotado%"], filas)

    resumen = []
    for nombre_ctrl, _ in controles:
        for s in (0.0, RUIDO_N):
            a = acum[(nombre_ctrl, s)]
            ll, ch, pa, rc, md = (torch.cat(a[k]) for k in ("llego", "choco", "pasos", "rec", "min"))
            ex, cc = 100 * ll.float().mean().item(), 100 * ch.float().mean().item()
            p5 = torch.quantile(md[ll], 0.05).item() if ll.sum() > 1 else float("nan")
            resumen.append([nombre_ctrl, s, len(ll), f"{ex:.1f}", f"{cc:.1f}", f"{100 - ex - cc:.1f}",
                            f"{pa[ll].mean().item():.0f}", f"{rc[ll].mean().item():.1f}", f"{p5:.2f}"])
    enc = ["Control", "Ruido", "Corridas", "Exito%", "Choque%", "TiempoAgotado%", "PasosMed(exitos)", "Recorrido[m](exitos)", "MargenP5[m](exitos)"]
    imprimir_tabla(f"=== MAPAS ALEATORIOS NUNCA VISTOS ({N_MAPAS} mapas x {PARES_POR_MAPA} pares; ruido > 0: {REP} repeticiones por par) ===", enc, resumen)
    guardar_csv(f"resumen_mapas_aleatorios_{suf}.csv", enc, resumen)

    # por mapa: en cuantos mapas el hibrido (ruido 0) llega en los 4 pares
    h0 = [float(f[4]) for f in filas if f[2] == "Hibrido" and f[3] == 0.0]
    print(f"\nHibrido sin ruido: llega en los 4 pares en {sum(v == 100 for v in h0)} de {len(h0)} mapas; "
          f"en {sum(v <= 50 for v in h0)} mapas llega en la mitad o menos.")

    # Figura: 12 primeros mapas con las 4 trayectorias del hibrido (ruido 0)
    fig, axs = plt.subplots(3, 4, figsize=(17, 13))
    for k in range(12):
        ax, m, pares = axs.flat[k], mapas_r[k], pares_r[k]
        ini = torch.tensor([p["inicio"] for p in pares], dtype=torch.float32, device=device)
        met = torch.tensor([p["meta"] for p in pares], dtype=torch.float32, device=device)
        r = simular(m, fis, crom, N=len(pares), ruido=0.0, inicios=ini, metas=met, cono=cono)
        dibujar_paredes(ax, m["paredes"])
        for i in range(len(pares)):
            tr = r["tray"][:int(r["pasos"][i].item()) + 1, i, :]
            color = "tab:green" if r["llego"][i] else ("tab:red" if r["choco"][i] else "darkorange")
            ax.plot(tr[:, 0], tr[:, 1], "-", color=color, linewidth=1.5)
            ax.plot(pares[i]["inicio"][0], pares[i]["inicio"][1], "o", color="goldenrod", markersize=5, markeredgecolor="k")
            ax.plot(pares[i]["meta"][0], pares[i]["meta"][1], "*", color=color, markersize=11, markeredgecolor="k")
        ax.set_title(f"Mapa aleatorio {k + 1}: llegan {int(r['llego'].sum())}/{len(pares)}", fontsize=10)
        ax.set_xlim(-0.5, 10.5); ax.set_ylim(-0.5, 10.5); ax.set_aspect("equal"); ax.grid(alpha=0.3)
    fig.suptitle("Mapas de paredes aleatorias nunca vistos: Hibrido sin ruido (verde = llego, rojo = choque, naranja = tiempo agotado)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(f"fig_mapas_aleatorios_{suf}.png", dpi=130)
    print(f"\n  -> guardado: fig_mapas_aleatorios_{suf}.png")
    if mostrar:
        plt.show()


# ==============================================================================
# PRINCIPAL
# ==============================================================================
if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    ruta_modelo = args[0] if args else RUTA_MODELO
    mostrar = "--no-show" not in sys.argv
    suf = Path(ruta_modelo).stem

    torch.manual_seed(0)  # ruido reproducible

    ckpt = torch.load(ruta_modelo, map_location=device, weights_only=True)
    crom = ckpt["cromosoma"].to(device)
    assert crom.numel() == NUM_GENES, f"El cromosoma tiene {crom.numel()} genes y se esperaban {NUM_GENES}"
    cono = float(ckpt.get("cono_rad", 0.0))     # modelos v1/v2 no lo guardan: se evaluan con 1 rayo por sensor, como se entrenaron
    print(f"Modelo cargado: {ruta_modelo} | genes: {crom.numel()} | sensores: "
          f"{'cono +-%.0f gr' % np.degrees(cono) if cono > 0 else '1 rayo'} | dispositivo: {device}")

    fis = FISVectorizado(device)
    mapas_train = crear_mapas(device)
    mapas_test = crear_mapas_prueba(device)
    todos = [(m, "Entrenamiento") for m in mapas_train] + [(m, "PRUEBA (no vista)") for m in mapas_test]

    controles = [("FIS Base", None), ("Hibrido", crom)]

    if "--solo-nuevos" in sys.argv:          # atajo: solo las secciones 4 y 5
        evaluar_mapas_nuevos(fis, crom, cono, suf, False)
        evaluar_mapas_aleatorios(fis, crom, cono, suf, mostrar)
        sys.exit(0)

    # ---------------------------------------------------------------- 1) Deterministas (sin ruido)
    filas_det, resultados = [], {}
    for m, tipo in todos:
        for nombre_ctrl, c in controles:
            r = simular(m, fis, c, N=1, ruido=0.0, cono=cono)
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
    imprimir_tabla("=== ESCENARIOS FIJOS SIN RUIDO (1 corrida por escenario) ===", enc_det, filas_det)
    guardar_csv(f"metricas_deterministas_{suf}.csv", enc_det, filas_det)

    fit_train = np.mean([resultados[(m["nombre"], "Hibrido")]["fitness"][0].item() for m in mapas_train])
    fit_train_fis = np.mean([resultados[(m["nombre"], "FIS Base")]["fitness"][0].item() for m in mapas_train])
    print(f"\nFitness promedio en los 6 escenarios fijos (sin ruido):  Hibrido = {fit_train:.1f} | FIS Base = {fit_train_fis:.1f}")

    # ---------------------------------------------------------------- 2) Robustez con ruido
    N_RUIDO = 200
    niveles = [0.02, 0.04]
    filas_ruido = []
    for m, tipo in todos:
        for nombre_ctrl, c in controles:
            fila = [m["nombre"], tipo, nombre_ctrl]
            for s in niveles:
                r = simular(m, fis, c, N=N_RUIDO, ruido=s, cono=cono)
                fila += [f"{100 * r['llego'].float().mean().item():.1f}", f"{100 * r['choco'].float().mean().item():.1f}"]
            filas_ruido.append(fila)
    enc_ruido = ["Mapa", "Tipo", "Control"]
    for s in niveles:
        enc_ruido += [f"Exito%@{s}", f"Choque%@{s}"]
    imprimir_tabla(f"=== ROBUSTEZ CON RUIDO SENSORIAL ({N_RUIDO} corridas por escenario y control) ===", enc_ruido, filas_ruido)
    guardar_csv(f"metricas_ruido_{suf}.csv", enc_ruido, filas_ruido)

    # ---------------------------------------------------------------- 3) Pares inicio-meta aleatorios NO vistos
    N_PARES = 100
    NIVELES_PAR = (0.0, 0.02, 0.04)
    gen_eval = GeneradorPares(mapas_train[:3], semilla=2024, inicios_por_mapa=80, metas_por_inicio=2)
    por_mapa = gen_eval.muestrear_por_mapa(N_PARES)
    filas_par = []
    for m, pares in zip(mapas_train[:3], por_mapa):
        ini = torch.tensor([p["inicio"] for p in pares], dtype=torch.float32, device=device)
        met = torch.tensor([p["meta"] for p in pares], dtype=torch.float32, device=device)
        for nombre_ctrl, c in controles:
            for s in NIVELES_PAR:
                r = simular(m, fis, c, N=len(pares), ruido=s, inicios=ini, metas=met, cono=cono)
                ok = r["llego"]
                pasos_ok = r["pasos"][ok].mean().item() if ok.any() else float("nan")
                rec_ok = r["recorrido"][ok].mean().item() if ok.any() else float("nan")
                p5 = torch.quantile(r["min_dist"][ok], 0.05).item() if ok.sum() > 1 else float("nan")
                filas_par.append([
                    m["nombre"], len(pares), nombre_ctrl, s,
                    f"{100 * ok.float().mean().item():.1f}", f"{100 * r['choco'].float().mean().item():.1f}",
                    f"{pasos_ok:.0f}", f"{rec_ok:.1f}", f"{p5:.2f}",
                ])
    enc_par = ["Mapa", "Pares", "Control", "Ruido", "Exito%", "Choque%", "PasosMed(exitos)", "Recorrido[m](exitos)", "MargenP5[m](exitos)"]
    imprimir_tabla("=== GENERALIZACION: PARES INICIO-META ALEATORIOS NO VISTOS (misma geometria de paredes) ===", enc_par, filas_par)
    guardar_csv(f"metricas_pares_aleatorios_{suf}.csv", enc_par, filas_par)

    print("\n=== RESUMEN: exito / choque medio en pares aleatorios no vistos (promedio de los 3 mapas) ===")
    for nombre_ctrl, _ in controles:
        for s in NIVELES_PAR:
            sel = [f for f in filas_par if f[2] == nombre_ctrl and f[3] == s]
            print(f"  {nombre_ctrl:9s} | ruido {s:4.2f} | exito = {np.mean([float(f[4]) for f in sel]):5.1f}% | choque = {np.mean([float(f[5]) for f in sel]):5.1f}%")

    # ---------------------------------------------------------------- 3b) Entornos nuevos (paredes nunca vistas) con pares aleatorios
    evaluar_mapas_nuevos(fis, crom, cono, suf, False)
    evaluar_mapas_aleatorios(fis, crom, cono, suf, False)

    # ---------------------------------------------------------------- 4) Figuras (escenarios fijos, sin ruido)
    fig1, axs1 = plt.subplots(2, 4, figsize=(20, 10.5))
    fig2, axs2 = plt.subplots(2, 4, figsize=(20, 8.5))
    for k, (m, tipo) in enumerate(todos):
        a1, a2 = axs1.flat[k], axs2.flat[k]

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
    fig1.savefig(f"fig_trayectorias_{suf}.png", dpi=150)
    fig2.savefig(f"fig_distancia_obstaculos_{suf}.png", dpi=150)
    print(f"\n  -> guardado: fig_trayectorias_{suf}.png")
    print(f"  -> guardado: fig_distancia_obstaculos_{suf}.png")

    if mostrar:
        plt.show()
