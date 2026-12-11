import sys
import math
import time
import pygame
import torch
import numpy as np
from entrenar_robot_gpu import (
    device, FISVectorizado, leer_sensores_cono, verificar_colision_cuerpo,
    crear_mapas, crear_mapas_prueba, GeneradorPares, GeneradorMapas, decodificar_ann, control_hibrido,
    DT_SIM, RANGO_MAX, RADIO_ROBOT, UMBRAL_META, RUIDO_ENTRENAMIENTO, RUTA_MODELO,
)

# ==============================================================================
# Este visor ejecuta EXACTAMENTE la misma ley de control, dt, sensores y ruido que el entrenamiento
# (todo se importa de entrenar_robot_gpu.py). Solo cambia la velocidad de reproduccion en pantalla.
# Uso:  python visor_interactivo.py [modelo.pt]
# ==============================================================================
ruta_modelo = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else RUTA_MODELO
checkpoint = torch.load(ruta_modelo, map_location=device, weights_only=True)
ann = decodificar_ann(checkpoint["cromosoma"].unsqueeze(0).to(device))
cono = float(checkpoint.get("cono_rad", 0.0))   # semiancho del haz de los sensores (v1/v2: 0 = un rayo)

fis = FISVectorizado(device)
mapas = crear_mapas(device)[:3] + crear_mapas_prueba(device)   # teclas 1-3: entrenamiento | 4-5: paredes nunca vistas
generador = GeneradorPares(mapas, semilla=5, inicios_por_mapa=25, metas_por_inicio=2)
gen_mapas = GeneradorMapas(semilla=int(time.time()) % 100000, dev=device)   # [M]: mapa de paredes aleatorias NUEVO
pares_dinamicos = []                                                       # pares validos del mapa aleatorio actual
ANG_SENS = [0.0, np.pi / 4, -np.pi / 4]

# Configuración visual PyGame
pygame.init()
ANCHO, ALTO = 1180, 740
pantalla = pygame.display.set_mode((ANCHO, ALTO))
pygame.display.set_caption(f"Laboratorio Robot Móvil Autónomo (FIS + ANN + GA) - {ruta_modelo}")
reloj = pygame.time.Clock()
fuente_titulo = pygame.font.SysFont("Consolas", 18, bold=True)
fuente_texto  = pygame.font.SysFont("Consolas", 14)

ESCALA = 66  # 10 m -> 660 px
OFFSET_X, OFFSET_Y = 40, 40

def mundo_a_px(xm, ym):
    return int(OFFSET_X + xm * ESCALA), int(OFFSET_Y + (10.0 - ym) * ESCALA)

def px_a_mundo(xp, yp):
    return (xp - OFFSET_X) / ESCALA, 10.0 - (yp - OFFSET_Y) / ESCALA

# Estado de la simulación interactiva
mapa_idx = 0
usar_ann = True
ruido_activo = False
paredes_extra = []
inicio_dibujo = None
velocidad = 2.0          # factor de tiempo de reproduccion (1.0 = tiempo real de la simulacion)
acum = 0.0               # tiempo de simulacion pendiente de avanzar

def reiniciar_robot(par=None):
    """par: dict con 'inicio' y 'meta' (de GeneradorPares). Si es None usa el escenario base del mapa."""
    m = mapas[mapa_idx]
    ini = (par or m)["inicio"]
    meta = (par or m)["meta"]
    paredes = m["paredes"]
    if paredes_extra:
        paredes = torch.cat([paredes, torch.tensor(paredes_extra, dtype=torch.float32, device=device)], dim=0)
    s = {
        "x": torch.tensor([ini[0]], device=device),
        "y": torch.tensor([ini[1]], device=device),
        "theta": torch.tensor([ini[2]], device=device),
        "meta": list(meta),
        "paredes": paredes,
        "v_prev": torch.zeros(1, device=device),
        "w_prev": torch.zeros(1, device=device),
        "v": 0.0, "w": 0.0,
        "tray": [(ini[0], ini[1])],
        "pasos": 0,
        "estado_msg": "NAVEGANDO",
        "pose_prev": (ini[0], ini[1], ini[2]),
        "pose": (ini[0], ini[1], ini[2]),
    }
    sensar(s)
    return s

@torch.no_grad()
def sensar(s):
    """Lee sensores, evalua el FIS y guarda lo necesario para la telemetria (no mueve el robot)."""
    d = leer_sensores_cono(s["x"], s["y"], s["theta"], s["paredes"], cono, RANGO_MAX)
    if ruido_activo:
        d = torch.clamp(d + torch.randn_like(d) * RUIDO_ENTRENAMIENTO, 0.0, RANGO_MAX)
    v_fis, w_fis, agg_w = fis.forward(d, retornar_agg=True)
    s["d"], s["v_fis"], s["w_fis"], s["agg_w"] = d, v_fis, w_fis, agg_w
    s["dist_meta"] = torch.sqrt((s["meta"][0] - s["x"]) ** 2 + (s["meta"][1] - s["y"]) ** 2)

@torch.no_grad()
def avanzar(s):
    """Un paso de simulacion, con el mismo orden de operaciones que evaluar_poblacion()."""
    sensar(s)
    if s["estado_msg"] != "NAVEGANDO":
        return
    if verificar_colision_cuerpo(s["x"], s["y"], s["paredes"], RADIO_ROBOT).item():
        s["estado_msg"] = "COLISION DETECTADA"
        return
    if s["dist_meta"].item() < UMBRAL_META:
        s["estado_msg"] = "META ALCANZADA!"
        return

    if usar_ann:
        v, w = control_hibrido(s["v_fis"], s["w_fis"], s["d"], s["x"], s["y"], s["theta"],
                               s["meta"][0], s["meta"][1], s["v_prev"], s["w_prev"], ann)
    else:
        v, w = s["v_fis"], s["w_fis"]

    s["pose_prev"] = s["pose"]
    s["x"] = s["x"] + v * torch.cos(s["theta"]) * DT_SIM
    s["y"] = s["y"] + v * torch.sin(s["theta"]) * DT_SIM
    s["theta"] = torch.atan2(torch.sin(s["theta"] + w * DT_SIM), torch.cos(s["theta"] + w * DT_SIM))
    s["v_prev"], s["w_prev"] = v, w
    s["v"], s["w"] = v.item(), w.item()
    s["pasos"] += 1
    s["pose"] = (s["x"].item(), s["y"].item(), s["theta"].item())
    s["tray"].append((s["pose"][0], s["pose"][1]))

sim = reiniciar_robot()

while True:
    for evento in pygame.event.get():
        if evento.type == pygame.QUIT:
            pygame.quit()
            sys.exit()
        elif evento.type == pygame.KEYDOWN:
            if evento.key in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4, pygame.K_5):
                mapa_idx = {pygame.K_1: 0, pygame.K_2: 1, pygame.K_3: 2, pygame.K_4: 3, pygame.K_5: 4}[evento.key]
                paredes_extra = []
                sim = reiniciar_robot()
            elif evento.key == pygame.K_p:   # par inicio-meta aleatorio en zona libre del mapa actual
                par = pares_dinamicos[np.random.randint(len(pares_dinamicos))] if mapa_idx == 5 else generador.uno(mapa_idx)
                sim = reiniciar_robot(par)
            elif evento.key == pygame.K_m:   # mapa de paredes aleatorias que el modelo nunca vio
                nuevo = None
                while nuevo is None:
                    cand = gen_mapas.generar()
                    if cand is None:
                        continue
                    gp = GeneradorPares([cand], semilla=int(gen_mapas.rng.randint(1 << 30)), inicios_por_mapa=8,
                                        metas_por_inicio=1, holgura_nodo=0.65)
                    if len(gp.pool[0]) >= 3:
                        nuevo, pares_dinamicos = cand, gp.pool[0]
                nuevo["inicio"], nuevo["meta"] = pares_dinamicos[0]["inicio"], pares_dinamicos[0]["meta"]
                if len(mapas) == 5:
                    mapas.append(nuevo)
                else:
                    mapas[5] = nuevo
                mapa_idx, paredes_extra = 5, []
                sim = reiniciar_robot()
            elif evento.key == pygame.K_h:
                usar_ann = not usar_ann
            elif evento.key == pygame.K_n:
                ruido_activo = not ruido_activo
            elif evento.key == pygame.K_r:
                sim = reiniciar_robot()
            elif evento.key == pygame.K_c:
                paredes_extra = []
                sim = reiniciar_robot()
            elif evento.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                velocidad = min(8.0, velocidad * 1.5)
            elif evento.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                velocidad = max(0.25, velocidad / 1.5)
        elif evento.type == pygame.MOUSEBUTTONDOWN:
            mx, my = pygame.mouse.get_pos()
            wx, wy = px_a_mundo(mx, my)
            if 0 <= wx <= 10 and 0 <= wy <= 10:
                if evento.button == 1:  # Clic izquierdo: dibujar pared dinámica
                    inicio_dibujo = (wx, wy)
                elif evento.button == 3:  # Clic derecho: mover la meta en vivo
                    sim["meta"] = [wx, wy]
                    sim["estado_msg"] = "NAVEGANDO"
        elif evento.type == pygame.MOUSEBUTTONUP and evento.button == 1 and inicio_dibujo:
            mx, my = pygame.mouse.get_pos()
            wx, wy = px_a_mundo(mx, my)
            if np.hypot(wx - inicio_dibujo[0], wy - inicio_dibujo[1]) > 0.2:
                paredes_extra.append([inicio_dibujo[0], inicio_dibujo[1], wx, wy])
                extra_t = torch.tensor(paredes_extra, dtype=torch.float32, device=device)
                sim["paredes"] = torch.cat([mapas[mapa_idx]["paredes"], extra_t], dim=0)
            inicio_dibujo = None

    # Paso de control y física: dt de simulacion FIJO (= entrenamiento); la velocidad solo cambia cuantos pasos se avanzan por segundo real
    dt_real = min(reloj.get_time() / 1000.0, 0.05)
    if sim["estado_msg"] == "NAVEGANDO":
        acum += dt_real * velocidad
        n_pasos = 0
        while acum >= DT_SIM and n_pasos < 12:
            avanzar(sim)
            acum -= DT_SIM
            n_pasos += 1
            if sim["estado_msg"] != "NAVEGANDO":
                break
        acum = min(acum, DT_SIM)
    else:
        acum = 0.0
        sensar(sim)

    d, v_fis, w_fis, agg_w, dist_meta = sim["d"], sim["v_fis"], sim["w_fis"], sim["agg_w"], sim["dist_meta"]
    # Pose interpolada entre el paso anterior y el actual (solo visual)
    alpha = acum / DT_SIM if sim["estado_msg"] == "NAVEGANDO" else 1.0
    (px0, py0, th0), (px1, py1, th1) = sim["pose_prev"], sim["pose"]
    rx, ry = px0 + (px1 - px0) * alpha, py0 + (py1 - py0) * alpha
    rth = th0 + math.atan2(math.sin(th1 - th0), math.cos(th1 - th0)) * alpha

    # Renderizado gráfico
    pantalla.fill((22, 25, 32))
    pygame.draw.rect(pantalla, (32, 36, 46), (OFFSET_X, OFFSET_Y, 10 * ESCALA, 10 * ESCALA))

    # Cuadrícula 1m x 1m
    for g in range(11):
        p1, p2 = mundo_a_px(g, 0), mundo_a_px(g, 10)
        pygame.draw.line(pantalla, (45, 50, 62), p1, p2, 1)
        p3, p4 = mundo_a_px(0, g), mundo_a_px(10, g)
        pygame.draw.line(pantalla, (45, 50, 62), p3, p4, 1)

    # Paredes
    paredes_np = sim["paredes"].cpu().numpy()
    for idx_p, p in enumerate(paredes_np):
        color_p = (230, 140, 50) if idx_p >= mapas[mapa_idx]["paredes"].shape[0] else (180, 200, 225)
        pygame.draw.line(pantalla, color_p, mundo_a_px(p[0], p[1]), mundo_a_px(p[2], p[3]), 5)

    # Trayectoria y Meta
    if len(sim["tray"]) > 1:
        pts = [mundo_a_px(px, py) for px, py in sim["tray"]]
        pygame.draw.lines(pantalla, (50, 200, 255), False, pts, 2)
    pygame.draw.circle(pantalla, (50, 235, 110), mundo_a_px(sim["meta"][0], sim["meta"][1]), 12)

    # Robot y 3 Sensores Ultrasónicos con semáforo
    rpx, rpy = mundo_a_px(rx, ry)
    d_np = d[0].cpu().numpy()
    for s_i, ang_s in enumerate(ANG_SENS):
        dist_s = d_np[s_i]
        col_s = (255, 70, 70) if dist_s < 0.85 else ((255, 210, 60) if dist_s < 1.65 else (70, 240, 120))
        if cono > 0:    # bordes del haz (el sensor entrega la distancia minima dentro del cono)
            for borde in (-cono, cono):
                bx = rx + dist_s * np.cos(rth + ang_s + borde)
                by = ry + dist_s * np.sin(rth + ang_s + borde)
                pygame.draw.line(pantalla, tuple(int(c * 0.55) for c in col_s), (rpx, rpy), mundo_a_px(bx, by), 1)
        sx = rx + dist_s * np.cos(rth + ang_s)
        sy = ry + dist_s * np.sin(rth + ang_s)
        pygame.draw.line(pantalla, col_s, (rpx, rpy), mundo_a_px(sx, sy), 2)
        pygame.draw.circle(pantalla, col_s, mundo_a_px(sx, sy), 4)

    pygame.draw.circle(pantalla, (40, 150, 245), (rpx, rpy), int(RADIO_ROBOT * ESCALA))
    pygame.draw.circle(pantalla, (255, 255, 255), (rpx, rpy), int(RADIO_ROBOT * ESCALA), 2)
    frente_px = mundo_a_px(rx + 0.32 * np.cos(rth), ry + 0.32 * np.sin(rth))
    pygame.draw.line(pantalla, (255, 230, 60), (rpx, rpy), frente_px, 3)

    # Panel lateral de Telemetría y Visor Mamdani en Vivo
    px_panel = 735
    modo_str = "HIBRIDO (FIS + ANN + GA)" if usar_ann else "SOLO FIS BASE (27 REGLAS)"
    col_modo = (80, 240, 140) if usar_ann else (255, 110, 90)
    pantalla.blit(fuente_titulo.render("TELEMETRIA EN TIEMPO REAL", True, (255, 255, 255)), (px_panel, 40))
    pantalla.blit(fuente_texto.render(f"Escenario : {mapas[mapa_idx]['nombre']}", True, (200, 210, 230)), (px_panel, 72))
    pantalla.blit(fuente_texto.render(f"Control   : {modo_str}", True, col_modo), (px_panel, 96))
    pantalla.blit(fuente_texto.render(f"Estado    : {sim['estado_msg']}", True, (255, 220, 90)), (px_panel, 120))
    pantalla.blit(fuente_texto.render(f"Tiempo    : {sim['pasos'] * DT_SIM:5.1f} s ({sim['pasos']} pasos, dt={DT_SIM})", True, (200, 210, 230)), (px_panel, 144))
    pantalla.blit(fuente_texto.render(f"Dist Meta : {dist_meta.item():5.2f} m", True, (200, 210, 230)), (px_panel, 168))
    pantalla.blit(fuente_texto.render(f"Sensores  : F={d_np[0]:.2f}m | I={d_np[1]:.2f}m | D={d_np[2]:.2f}m", True, (200, 210, 230)), (px_panel, 192))
    pantalla.blit(fuente_texto.render(f"FIS Base  : v={v_fis.item():.2f} m/s | w={w_fis.item():+.2f} rad/s", True, (255, 140, 120)), (px_panel, 226))
    pantalla.blit(fuente_texto.render(f"Salida Tot: v={sim['v']:.2f} m/s | w={sim['w']:+.2f} rad/s", True, (100, 245, 160)), (px_panel, 250))
    pantalla.blit(fuente_texto.render(f"Reproduc. : {velocidad:.2f}x | Ruido: {('ON (%.2f)' % RUIDO_ENTRENAMIENTO) if ruido_activo else 'OFF'}", True, (200, 210, 230)), (px_panel, 274))

    # Visor gráfico de la salida agregada Mamdani (w_FIS)
    pantalla.blit(fuente_titulo.render("INFERENCIA MAMDANI (CENTROIDE w)", True, (255, 255, 255)), (px_panel, 312))
    box_x, box_y, box_w, box_h = px_panel, 342, 400, 130
    pygame.draw.rect(pantalla, (32, 36, 46), (box_x, box_y, box_w, box_h))
    agg_np = agg_w[0].cpu().numpy()
    pts_poly = [(box_x, box_y + box_h)]
    for idx_u, val_u in enumerate(agg_np):
        ux = box_x + int((idx_u / (len(agg_np) - 1)) * box_w)
        uy = box_y + box_h - int(val_u * (box_h - 10))
        pts_poly.append((ux, uy))
    pts_poly.append((box_x + box_w, box_y + box_h))
    pygame.draw.polygon(pantalla, (45, 160, 230), pts_poly)
    w_min, w_max = fis.u_w[0].item(), fis.u_w[-1].item()   # universo de w del FIS (-2.2 .. 2.2)
    cx_w = box_x + int(((w_fis.item() - w_min) / (w_max - w_min)) * box_w)
    pygame.draw.line(pantalla, (255, 70, 70), (cx_w, box_y), (cx_w, box_y + box_h), 3)

    # Controles interactivos
    controles = [
        "CONTROLES INTERACTIVOS:",
        "[1-3] Mapas de entrenamiento | [4-5] Mapas NUEVOS",
        "[P] Par inicio-meta aleatorio (no memorizado)",
        "[M] Mapa de paredes ALEATORIAS nuevo",
        "[H] Alternar Hibrido (FIS+ANN) vs Solo FIS",
        f"[N] Ruido sensorial ({RUIDO_ENTRENAMIENTO}, nominal del entrenamiento)",
        "[+ / -] Velocidad de reproduccion",
        "[R] Reiniciar Robot | [C] Limpiar Paredes",
        "[Clic Izq + Arrastrar] Crear Obstaculo Nuevo",
        "[Clic Derecho] Mover la Meta en Tiempo Real",
    ]
    for i_c, txt in enumerate(controles):
        col_c = (255, 255, 255) if i_c == 0 else (175, 190, 210)
        pantalla.blit(fuente_texto.render(txt, True, col_c), (px_panel, 496 + i_c * 24))

    pygame.display.flip()
    reloj.tick(60)
