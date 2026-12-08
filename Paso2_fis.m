%% PASO 2: Navegación Autónoma con Controlador Difuso Mamdani (FIS Base)
clear; clc; close all;

% 1. Configuración del entorno (laberinto)
paredes = [
    0,  0, 10,  0;
    10, 0, 10, 10;
    10, 10, 0, 10;
    0, 10,  0,  0;
    2.5, 0,   2.5, 6.5;
    5.5, 10,  5.5, 3.5;
    7.5, 0,   7.5, 5.0
];

inicio = [1.2, 1.2, pi/2];
meta   = [8.8, 8.5];

radio_robot  = 0.25;
rango_max    = 2.5;
ang_sensores = [0, pi/4, -pi/4]; % [Frontal, Izquierdo, Derecho]
dt           = 0.1;
max_pasos    = 450;

% 2. Simulación del robot controlado únicamente por el FIS
estado = inicio;
trayectoria = estado(1:2);
dist_min_hist = [];

figure('Name', 'Paso 2: Control Difuso Mamdani (8 Casos)', 'Color', 'w');

for paso = 1:max_pasos
    % Leer sensores [dF, dI, dD]
    d = leerSensores(estado, paredes, ang_sensores, rango_max);
    dist_min_hist(end+1) = min(d);
    
    % Evaluar FIS Mamdani -> salidas [v, omega]
    [v, omega] = evaluarFIS(d(1), d(2), d(3));
    
    % Actualizar cinemática diferencial
    estado(1) = estado(1) + v * cos(estado(3)) * dt;
    estado(2) = estado(2) + v * sin(estado(3)) * dt;
    estado(3) = atan2(sin(estado(3) + omega * dt), cos(estado(3) + omega * dt));
    trayectoria = [trayectoria; estado(1:2)];
    
    % Condiciones de paro
    if min(d) <= radio_robot
        fprintf('Colisión en el paso %d\n', paso);
        break;
    end
    if norm(estado(1:2) - meta) < 0.5
        fprintf('¡Meta alcanzada en %d pasos (%.1f s)!\n', paso, paso*dt);
        break;
    end
    
    % Animación
    if mod(paso, 3) == 0
        clf; hold on; axis equal; xlim([-0.5 10.5]); ylim([-0.5 10.5]); grid on;
        title(sprintf('FIS Base | Paso %d | v=%.2f m/s, w=%.2f rad/s', paso, v, omega));
        for i = 1:size(paredes, 1)
            plot([paredes(i,1), paredes(i,3)], [paredes(i,2), paredes(i,4)], 'k-', 'LineWidth', 2.5);
        end
        plot(meta(1), meta(2), 'gp', 'MarkerSize', 14, 'MarkerFaceColor', 'g');
        plot(trayectoria(:,1), trayectoria(:,2), 'b-', 'LineWidth', 1.5);
        rectangle('Position', [estado(1)-radio_robot, estado(2)-radio_robot, 2*radio_robot, 2*radio_robot], ...
                  'Curvature', [1 1], 'FaceColor', [0.2 0.6 0.9]);
        for s = 1:3
            ang_g = estado(3) + ang_sensores(s);
            plot([estado(1), estado(1)+d(s)*cos(ang_g)], [estado(2), estado(2)+d(s)*sin(ang_g)], 'r-');
        end
        drawnow;
    end
end

%% ================= MOTOR DE INFERENCIA DIFUSA (MAMDANI) =================
function [v_out, w_out] = evaluarFIS(dF, dI, dD)
    % 1. Fuzzificación de entradas (rango [0, 2.5] m)
    % Etiquetas: 1=Cercano, 2=Medio, 3=Lejano
    muF = fuzzificarDistancia(dF);
    muI = fuzzificarDistancia(dI);
    muD = fuzzificarDistancia(dD);
    
    % Universos de discurso de salida
    u_v = linspace(0, 1.0, 101);     % Velocidad lineal [m/s]
    u_w = linspace(-1.8, 1.8, 121);  % Velocidad angular [rad/s]
    
    % Conjuntos difusos de salida para v: Lenta(1), Media(2), Rapida(3)
    mf_v = [
        trimf(u_v, [0.0, 0.15, 0.4]);
        trimf(u_v, [0.3, 0.55, 0.8]);
        trimf(u_v, [0.65, 0.9, 1.0])
    ];
    
    % Conjuntos difusos de salida para w:
    % DerFuerte(1), DerSuave(2), Recto(3), IzqSuave(4), IzqFuerte(5)
    mf_w = [
        trimf(u_w, [-1.8, -1.5, -0.9]);
        trimf(u_w, [-1.1, -0.6, -0.1]);
        trimf(u_w, [-0.25, 0.0, 0.25]);
        trimf(u_w, [0.1, 0.6, 1.1]);
        trimf(u_w, [0.9, 1.5, 1.8])
    ];
    
    % 2. Base de Reglas (Los 8 casos + transiciones medias)
    % Formato fila: [F, I, D, idx_v, idx_w]
    reglas = [
        1, 1, 1, 1, 5;  % Caso 1: Callejón sin salida -> Lenta, IzqFuerte (vuelta U)
        3, 1, 3, 2, 2;  % Caso 2: Pared izq cerca -> Media, DerSuave
        2, 1, 3, 2, 2;  % Caso 2b: Pared izq cerca y frente medio -> Media, DerSuave
        3, 3, 1, 2, 4;  % Caso 3: Pared der cerca -> Media, IzqSuave
        2, 3, 1, 2, 4;  % Caso 3b: Pared der cerca y frente medio -> Media, IzqSuave
        3, 1, 1, 2, 3;  % Caso 4: Pasillo estrecho -> Media, Recto
        2, 2, 2, 2, 3;  % Caso 4b: Pasillo medio -> Media, Recto
        1, 3, 3, 1, 5;  % Caso 5: Obstáculo frontal, lados libres -> Lenta, IzqFuerte
        1, 2, 2, 1, 5;  % Caso 5b: Obstáculo frontal, lados medios -> Lenta, IzqFuerte
        1, 3, 1, 1, 5;  % Caso 6: Esquina frente-derecha -> Lenta, IzqFuerte
        1, 2, 1, 1, 5;  % Caso 6b: Esquina frente-derecha (izq medio) -> Lenta, IzqFuerte
        1, 1, 3, 1, 1;  % Caso 7: Esquina frente-izquierda -> Lenta, DerFuerte
        1, 1, 2, 1, 1;  % Caso 7b: Esquina frente-izquierda (der medio) -> Lenta, DerFuerte
        3, 3, 3, 3, 3;  % Caso 8: Espacio abierto -> Rápida, Recto
        2, 3, 3, 2, 3;  % Caso 8b: Frente medio, lados libres -> Media, Recto
        3, 2, 3, 3, 2;  % Izquierda media -> Rápida, DerSuave
        3, 3, 2, 3, 4   % Derecha media -> Rápida, IzqSuave
    ];
    
    % 3. Inferencia (Mínimo) y Agregación (Máximo)
    agg_v = zeros(size(u_v));
    agg_w = zeros(size(u_w));
    
    for r = 1:size(reglas, 1)
        activacion = min([muF(reglas(r,1)), muI(reglas(r,2)), muD(reglas(r,3))]);
        if activacion > 0
            agg_v = max(agg_v, min(activacion, mf_v(reglas(r,4), :)));
            agg_w = max(agg_w, min(activacion, mf_w(reglas(r,5), :)));
        end
    end
    
    % 4. Defuzzificación por Centroide
    if sum(agg_v) > 0
        v_out = sum(u_v .* agg_v) / sum(agg_v);
    else
        v_out = 0.3;
    end
    
    if sum(agg_w) > 0
        w_out = sum(u_w .* agg_w) / sum(agg_w);
    else
        w_out = 0.0;
    end
end

function mu = fuzzificarDistancia(d)
    % [Cercano, Medio, Lejano]
    cercano = trapmf(d, [0.0, 0.0, 0.55, 1.10]);
    medio   = trimf(d,  [0.65, 1.25, 1.85]);
    lejano  = trapmf(d, [1.45, 1.95, 2.6, 2.6]); % 2.6 (>rango_max) para que d=2.5 (sin obstaculo) tenga mu=1
    mu = [cercano, medio, lejano];
end

function y = trimf(x, p)
    y = max(min((x - p(1))/(p(2) - p(1) + eps), (p(3) - x)/(p(3) - p(2) + eps)), 0);
end

function y = trapmf(x, p)
    y = max(min(min((x - p(1))/(p(2) - p(1) + eps), 1), (p(4) - x)/(p(4) - p(3) + eps)), 0);
end

%% ================= SIMULADOR DE SENSORES (RAYCASTING) ===================
function dists = leerSensores(estado, paredes, ang_sensores, rango_max)
    dists = ones(1, length(ang_sensores)) * rango_max;
    x0 = estado(1); y0 = estado(2); theta = estado(3);
    for s = 1:length(ang_sensores)
        ang = theta + ang_sensores(s);
        dx = cos(ang); dy = sin(ang);
        for p = 1:size(paredes, 1)
            x1 = paredes(p,1); y1 = paredes(p,2);
            x2 = paredes(p,3); y2 = paredes(p,4);
            v1 = [x0 - x1, y0 - y1];
            v2 = [x2 - x1, y2 - y1];
            v3 = [-dy, dx];
            denom = dot(v2, v3);
            if abs(denom) > 1e-6
                t1 = (v2(1)*v1(2) - v2(2)*v1(1)) / denom;
                t2 = dot(v1, v3) / denom;
                if t1 >= 0 && t2 >= 0 && t2 <= 1
                    dists(s) = min(dists(s), t1);
                end
            end
        end
    end
end