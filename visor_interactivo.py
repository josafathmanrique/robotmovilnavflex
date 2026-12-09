import sys
import pygame
import torch
import numpy as np
from entrenar_robot_gpu import FISVectorizado, leer_sensores_gpu, verificar_colision_cuerpo, crear_mapas

# Cargar modelo entrenado en GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
checkpoint = torch.load("modelo_hibrido_gpu.pt", map_location=device, weights_only=True)
cromosoma = checkpoint["cromosoma"].unsqueeze(0).to(device)

# Decodificar pesos ANN (8 -> 12 -> 2)
n_in, n_hid, n_out = 8, 12, 2
idx1 = n_in * n_hid
W1 = cromosoma[:, :idx1].view(1, n_hid, n_in)
b1 = cromosoma[:, idx1:idx1 + n_hid].unsqueeze(2)
idx2 = idx1 + n_hid
W2 = cromosoma[:, idx2:idx2 + n_hid * n_out].view(1, n_out, n_hid)
b2 = cromosoma[:, idx2 + n_hid * n_out:].unsqueeze(2)

fis = FISVectorizado(device)
mapas = crear_mapas(device)

# Configuración visual PyGame (60 FPS)
pygame.init()
ANCHO, ALTO = 1180, 740
pantalla = pygame.display.set_mode((ANCHO, ALTO))
pygame.display.set_caption("Laboratorio Robot Móvil Autónomo (FIS + ANN + GA) - 60 FPS")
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

def reiniciar_robot():
    m = mapas[mapa_idx]
    paredes_base = m["paredes"]
    if paredes_extra:
        extra_t = torch.tensor(paredes_extra, dtype=torch.float32, device=device)
        paredes = torch.cat([paredes_base, extra_t], dim=0)
    else:
        paredes = paredes_base
    return {
        "x": torch.tensor([m["inicio"][0]], device=device),
        "y": torch.tensor([m["inicio"][1]], device=device),
        "theta": torch.tensor([m["inicio"][2]], device=device),
        "meta": list(m["meta"]),
        "paredes": paredes,
        "v_prev": torch.tensor([0.0], device=device),
        "w_prev": torch.tensor([0.0], device=device),
        "tray": [(m["inicio"][0], m["inicio"][1])],
        "pasos": 0,
        "estado_msg": "NAVEGANDO"
    }

sim = reiniciar_robot()
# ang_sensores = torch.tensor([0.0, np.pi / 4, -np.pi / 4], device=device)
ang_sensores = torch.tensor([
    0.0, -0.24, 0.24,                     # Cono Sensor Frontal (0° ± 14°)
    np.pi / 4, np.pi / 4 - 0.24, np.pi / 4 + 0.24,   # Cono Sensor Izquierdo (+45° ± 14°)
    -np.pi / 4, -np.pi / 4 - 0.24, -np.pi / 4 + 0.24 # Cono Sensor Derecho (-45° ± 14°)
], device=device)
dt = 0.05  # Paso fino para animación suave a 60 FPS

while True:
    for evento in pygame.event.get():
        if evento.type == pygame.QUIT:
            pygame.quit()
            sys.exit()
        elif evento.type == pygame.KEYDOWN:
            if evento.key == pygame.K_1:
                mapa_idx, paredes_extra = 0, []
                sim = reiniciar_robot()
            elif evento.key == pygame.K_2:
                mapa_idx, paredes_extra = 1, []
                sim = reiniciar_robot()
            elif evento.key == pygame.K_3:
                mapa_idx, paredes_extra = 2, []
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
                m = mapas[mapa_idx]
                extra_t = torch.tensor(paredes_extra, dtype=torch.float32, device=device)
                sim["paredes"] = torch.cat([m["paredes"], extra_t], dim=0)
            inicio_dibujo = None

    # Paso de control y física
    with torch.no_grad():
        # d = leer_sensores_gpu(sim["x"], sim["y"], sim["theta"], sim["paredes"], ang_sensores, 2.5)
        d_cono = leer_sensores_gpu(sim["x"], sim["y"], sim["theta"], sim["paredes"], ang_sensores, 2.5)
        d = d_cono.view(1, 3, 3).min(dim=2).values
        if ruido_activo:
            d = torch.clamp(d + torch.randn_like(d) * 0.04, 0.0, 2.5)

        v_fis, w_fis, agg_w = fis.forward(d, retornar_agg=True)

        meta_x, meta_y = sim["meta"][0], sim["meta"][1]
        dist_meta = torch.sqrt((meta_x - sim["x"]) ** 2 + (meta_y - sim["y"]) ** 2)

        if usar_ann:
            ang_meta = torch.atan2(meta_y - sim["y"], meta_x - sim["x"])
            err_ang = torch.atan2(torch.sin(ang_meta - sim["theta"]), torch.cos(ang_meta - sim["theta"]))
            x_in = torch.stack([
                d[:, 0] / 2.5, d[:, 1] / 2.5, d[:, 2] / 2.5,
                torch.clamp(dist_meta / 12.0, max=1.0),
                torch.sin(err_ang), torch.cos(err_ang),
                sim["v_prev"], sim["w_prev"] / 2.2
            ], dim=1).unsqueeze(2)
            h = torch.tanh(torch.bmm(W1, x_in) + b1)
            y_corr = torch.tanh(torch.bmm(W2, h) + b2).squeeze(2)

            w = torch.clamp(w_fis + 2.10 * y_corr[:, 1], -2.4, 2.4)
            factor_freno = torch.clamp(dist_meta / 1.4, min=0.25, max=1.0)
            cerca_meta = (dist_meta < 1.8).float()
            factor_curva = 1.0 - cerca_meta * (1.0 - 1.0 / (1.0 + 0.65 * torch.abs(w)))
            v = torch.clamp((v_fis + 0.45 * y_corr[:, 0]) * factor_freno * factor_curva, 0.05, 1.0)
        else:
            v, w = v_fis, w_fis

        if sim["estado_msg"] == "NAVEGANDO":
            if verificar_colision_cuerpo(sim["x"], sim["y"], sim["paredes"], 0.25).item():
                sim["estado_msg"] = "COLISION DETECTADA"
            elif dist_meta.item() < 0.55:
                sim["estado_msg"] = "META ALCANZADA!"
            else:
                sim["x"] = sim["x"] + v * torch.cos(sim["theta"]) * dt
                sim["y"] = sim["y"] + v * torch.sin(sim["theta"]) * dt
                sim["theta"] = torch.atan2(torch.sin(sim["theta"] + w * dt), torch.cos(sim["theta"] + w * dt))
                sim["v_prev"], sim["w_prev"] = v, w
                sim["pasos"] += 1
                sim["tray"].append((sim["x"].item(), sim["y"].item()))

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
    rx, ry, rth = sim["x"].item(), sim["y"].item(), sim["theta"].item()
    rpx, rpy = mundo_a_px(rx, ry)
    d_np = d[0].cpu().numpy()
    for s_i, ang_s in enumerate([0.0, np.pi / 4, -np.pi / 4]):
        dist_s = d_np[s_i]
        sx = rx + dist_s * np.cos(rth + ang_s)
        sy = ry + dist_s * np.sin(rth + ang_s)
        col_s = (255, 70, 70) if dist_s < 0.85 else ((255, 210, 60) if dist_s < 1.65 else (70, 240, 120))
        pygame.draw.line(pantalla, col_s, (rpx, rpy), mundo_a_px(sx, sy), 2)
        pygame.draw.circle(pantalla, col_s, mundo_a_px(sx, sy), 4)

    pygame.draw.circle(pantalla, (40, 150, 245), (rpx, rpy), int(0.25 * ESCALA))
    pygame.draw.circle(pantalla, (255, 255, 255), (rpx, rpy), int(0.25 * ESCALA), 2)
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
    pantalla.blit(fuente_texto.render(f"Tiempo    : {sim['pasos']*dt:5.1f} s ({sim['pasos']} pasos)", True, (200, 210, 230)), (px_panel, 144))
    pantalla.blit(fuente_texto.render(f"Dist Meta : {dist_meta.item():5.2f} m", True, (200, 210, 230)), (px_panel, 168))
    pantalla.blit(fuente_texto.render(f"Sensores  : F={d_np[0]:.2f}m | I={d_np[1]:.2f}m | D={d_np[2]:.2f}m", True, (200, 210, 230)), (px_panel, 192))
    pantalla.blit(fuente_texto.render(f"FIS Base  : v={v_fis.item():.2f} m/s | w={w_fis.item():+.2f} rad/s", True, (255, 140, 120)), (px_panel, 226))
    pantalla.blit(fuente_texto.render(f"Salida Tot: v={v.item():.2f} m/s | w={w.item():+.2f} rad/s", True, (100, 245, 160)), (px_panel, 250))

    # Visor gráfico de la salida agregada Mamdani (w_FIS)
    pantalla.blit(fuente_titulo.render("INFERENCIA MAMDANI (CENTROIDE w)", True, (255, 255, 255)), (px_panel, 300))
    box_x, box_y, box_w, box_h = px_panel, 330, 400, 130
    pygame.draw.rect(pantalla, (32, 36, 46), (box_x, box_y, box_w, box_h))
    agg_np = agg_w[0].cpu().numpy()
    pts_poly = [(box_x, box_y + box_h)]
    for idx_u, val_u in enumerate(agg_np):
        ux = box_x + int((idx_u / (len(agg_np) - 1)) * box_w)
        uy = box_y + box_h - int(val_u * (box_h - 10))
        pts_poly.append((ux, uy))
    pts_poly.append((box_x + box_w, box_y + box_h))
    pygame.draw.polygon(pantalla, (45, 160, 230), pts_poly)
    cx_w = box_x + int(((w_fis.item() + 1.8) / 3.6) * box_w)
    pygame.draw.line(pantalla, (255, 70, 70), (cx_w, box_y), (cx_w, box_y + box_h), 3)

    # Controles interactivos
    controles = [
        "CONTROLES INTERACTIVOS:",
        "[1 / 2 / 3] Cambiar de Mapa (Generalizacion)",
        "[H] Alternar Hibrido (FIS+ANN) vs Solo FIS",
        "[N] Activar/Desactivar Ruido Sensorial",
        "[R] Reiniciar Robot | [C] Limpiar Paredes",
        "[Clic Izq + Arrastrar] Crear Obstaculo Nuevo",
        "[Clic Derecho] Mover la Meta en Tiempo Real"
    ]
    for i_c, txt in enumerate(controles):
        col_c = (255, 255, 255) if i_c == 0 else (175, 190, 210)
        pantalla.blit(fuente_texto.render(txt, True, col_c), (px_panel, 495 + i_c * 26))

    pygame.display.flip()
    reloj.tick(60)