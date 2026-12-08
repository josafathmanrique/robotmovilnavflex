%% PASOS 3 Y 4: Robot Movil Autonomo (FIS 27 Reglas + ANN + GA) - Completo
clear; clc; close all;
rng(7); % Semilla fija para reproducibilidad

% 1. Configuracion del mapa y robot
env.paredes = [
    0,  0, 10,  0;
    10, 0, 10, 10;
    10, 10, 0, 10;
    0, 10,  0,  0;
    2.5, 0,   2.5, 6.5;
    5.5, 10,  5.5, 3.5;
    7.5, 0,   7.5, 5.0
];
env.inicio       = [1.2, 1.2, pi/2];
env.meta         = [8.8, 8.5];
env.radio_robot  = 0.25;
env.rango_max    = 2.5;
env.ang_sensores = [0, pi/4, -pi/4]; % [Frontal, Izquierdo, Derecho]
env.dt           = 0.1;
env.max_pasos    = 500;

% Puntos de referencia internos (solo para medir avance real en el fitness)
env.hitos = [1.2, 7.8; 4.0, 7.8; 4.0, 2.2; 6.5, 2.2; 6.5, 6.5; 8.8, 8.5];

% Inicializar motor difuso completo (27 reglas)
fis = crearFIS27();

% 2. Simular modelo de referencia: FIS Base (sin ANN)
res_fis = simularRobot(env, fis, []);
fprintf('FIS Base -> Pasos: %d | Meta: %d | Choque: %d | Dist. final: %.2f m\n', ...
    res_fis.pasos, res_fis.llego, res_fis.choco, res_fis.dist_meta);

% 3. Configuracion de la Red Neuronal (7 entradas -> 8 ocultas -> 2 salidas)
ann_cfg.n_in  = 7;
ann_cfg.n_hid = 8;
ann_cfg.n_out = 2;
num_genes = (ann_cfg.n_in * ann_cfg.n_hid + ann_cfg.n_hid) + ...
            (ann_cfg.n_hid * ann_cfg.n_out + ann_cfg.n_out); % 82 pesos

% 4. Algoritmo Genetico (GA) para optimizar los pesos de la ANN
pop_size   = 50;
num_gens   = 60;
prob_mut   = 0.18;
sigma_mut  = 0.45;

poblacion = randn(pop_size, num_genes) * 0.9;
hist_mejor_fit  = zeros(num_gens, 1);
hist_prom_fit   = zeros(num_gens, 1);
mejor_cromosoma = poblacion(1, :);
mejor_fitness   = -inf;

fprintf('\nOptimizando ANN con Algoritmo Genetico (%d generaciones)...\n', num_gens);
for gen = 1:num_gens
    fitness = zeros(pop_size, 1);
    for i = 1:pop_size
        ann = decodificarANN(poblacion(i, :), ann_cfg);
        sim = simularRobot(env, fis, ann);
        fitness(i) = sim.fitness;
        if sim.fitness > mejor_fitness
            mejor_fitness   = sim.fitness;
            mejor_cromosoma = poblacion(i, :);
        end
    end
    
    hist_mejor_fit(gen) = mejor_fitness;
    hist_prom_fit(gen)  = mean(fitness);
    
    % Seleccion por torneo + Elitismo + Cruza aritmetica + Mutacion Gaussiana
    nueva_pob = zeros(size(poblacion));
    nueva_pob(1, :) = mejor_cromosoma; % Elitismo
    
    for i = 2:pop_size
        p1 = torneo(poblacion, fitness);
        p2 = torneo(poblacion, fitness);
        alpha = rand();
        hijo = alpha * p1 + (1 - alpha) * p2;
        mask = rand(1, num_genes) < prob_mut;
        hijo = hijo + mask .* (randn(1, num_genes) * sigma_mut);
        nueva_pob(i, :) = max(min(hijo, 4.5), -4.5);
    end
    poblacion = nueva_pob;
    
    if mod(gen, 10) == 0 || gen == 1
        fprintf('Gen %2d/%d | Mejor Fitness: %.1f | Promedio: %.1f\n', ...
            gen, num_gens, hist_mejor_fit(gen), hist_prom_fit(gen));
    end
end

% 5. Evaluar el mejor sistema hibrido optimizado (FIS + ANN + GA)
mejor_ann = decodificarANN(mejor_cromosoma, ann_cfg);
res_hib   = simularRobot(env, fis, mejor_ann);
fprintf('\nHibrido (FIS+ANN+GA) -> Pasos: %d (%.1f s) | Meta: %d | Choque: %d | Dist. final: %.2f m\n', ...
    res_hib.pasos, res_hib.pasos*env.dt, res_hib.llego, res_hib.choco, res_hib.dist_meta);

% 6. Figura 1: Graficas Comparativas para el Reporte
figure('Name', 'Resultados Proyecto 8: Robot Movil Autonomo', 'Color', 'w', 'Position', [80 80 1250 430]);

% Grafica 1: Comparacion de Trayectorias
subplot(1, 3, 1); hold on; axis equal; xlim([-0.5 10.5]); ylim([-0.5 10.5]); grid on;
for i = 1:size(env.paredes, 1)
    plot([env.paredes(i,1), env.paredes(i,3)], [env.paredes(i,2), env.paredes(i,4)], 'k-', 'LineWidth', 2.2);
end
plot(env.inicio(1), env.inicio(2), 'ko', 'MarkerFaceColor', 'y', 'MarkerSize', 8);
plot(env.meta(1), env.meta(2), 'gp', 'MarkerFaceColor', 'g', 'MarkerSize', 14);
p2 = plot(res_hib.tray(:,1), res_hib.tray(:,2), 'b-', 'LineWidth', 2.2);
p1 = plot(res_fis.tray(:,1), res_fis.tray(:,2), 'r--', 'LineWidth', 1.8);
legend([p1, p2], {'FIS Base (27 reglas)', 'Híbrido (FIS+ANN+GA)'}, 'Location', 'southoutside');
title('Comparación de Trayectorias'); xlabel('X [m]'); ylabel('Y [m]');

% Grafica 2: Distancia minima a obstaculos
subplot(1, 3, 2); hold on; grid on;
t_fis = (1:length(res_fis.dist_obs)) * env.dt;
t_hib = (1:length(res_hib.dist_obs)) * env.dt;
plot(t_fis, res_fis.dist_obs, 'r--', 'LineWidth', 1.5);
plot(t_hib, res_hib.dist_obs, 'b-', 'LineWidth', 1.8);
yline(env.radio_robot, 'k:', 'Límite Colisión');
legend('FIS Base', 'FIS+ANN+GA', 'Location', 'best');
title('Distancia Mínima a Obstáculos'); xlabel('Tiempo [s]'); ylabel('Distancia [m]');

% Grafica 3: Evolucion del Fitness
subplot(1, 3, 3); hold on; grid on;
plot(1:num_gens, hist_mejor_fit, 'b-o', 'LineWidth', 1.8, 'MarkerSize', 4);
plot(1:num_gens, hist_prom_fit, 'g--', 'LineWidth', 1.4);
legend('Mejor Individuo', 'Promedio Población', 'Location', 'southeast');
title('Evolución del Fitness (GA)'); xlabel('Generación'); ylabel('Fitness');

% 7. Figura 2: Animacion del robot hibrido recorriendo el laberinto
figure('Name', 'Animacion Robot Hibrido Optimizado', 'Color', 'w');
for k = 1:3:size(res_hib.tray, 1)
    clf; hold on; axis equal; xlim([-0.5 10.5]); ylim([-0.5 10.5]); grid on;
    for i = 1:size(env.paredes, 1)
        plot([env.paredes(i,1), env.paredes(i,3)], [env.paredes(i,2), env.paredes(i,4)], 'k-', 'LineWidth', 2.5);
    end
    plot(env.meta(1), env.meta(2), 'gp', 'MarkerFaceColor', 'g', 'MarkerSize', 15);
    plot(res_hib.tray(1:k,1), res_hib.tray(1:k,2), 'b-', 'LineWidth', 2);
    pos = res_hib.tray(k,:);
    rectangle('Position', [pos(1)-env.radio_robot, pos(2)-env.radio_robot, 2*env.radio_robot, 2*env.radio_robot], ...
              'Curvature', [1 1], 'FaceColor', [0.1 0.6 0.9]);
    title(sprintf('Navegación Híbrida Optimizada | Tiempo: %.1f s', k*env.dt));
    drawnow;
end

%% ================= FUNCIONES DEL SISTEMA HIBRIDO ========================
function res = simularRobot(env, fis, ann)
    estado = env.inicio;
    tray = zeros(env.max_pasos + 1, 2);
    tray(1, :) = estado(1:2);
    dist_obs = zeros(env.max_pasos, 1);
    
    w_prev = 0;
    choco = false;
    llego = false;
    paso_fin = env.max_pasos;
    hito_idx = 1;
    
    for paso = 1:env.max_pasos
        d = leerSensores(estado, env.paredes, env.ang_sensores, env.rango_max);
        dist_obs(paso) = min(d);
        
        if dist_obs(paso) <= env.radio_robot
            choco = true;
            paso_fin = paso;
            break;
        end
        
        % Actualizar avance por tramos del laberinto
        if hito_idx < size(env.hitos, 1)
            if norm(env.hitos(hito_idx, :) - estado(1:2)) < 1.1
                hito_idx = hito_idx + 1;
            end
        end
        
        dist_meta = norm(env.meta - estado(1:2));
        if dist_meta < 0.55
            llego = true;
            paso_fin = paso;
            break;
        end
        
        % 1. Modulo Reactivo (FIS)
        [v_fis, w_fis] = evaluarFIS(d(1), d(2), d(3), fis);
        
        % 2. Modulo de Patrones (ANN)
        if ~isempty(ann)
            ang_meta = atan2(env.meta(2) - estado(2), env.meta(1) - estado(1));
            err_ang  = atan2(sin(ang_meta - estado(3)), cos(ang_meta - estado(3)));
            
            x_in = [d(1)/env.rango_max; d(2)/env.rango_max; d(3)/env.rango_max; ...
                    min(dist_meta/12.0, 1.0); sin(err_ang); cos(err_ang); w_prev/1.8];
            h = tanh(ann.W1 * x_in + ann.b1);
            y_corr = tanh(ann.W2 * h + ann.b2);
            
            v = min(max(v_fis + 0.45 * y_corr(1), 0.15), 1.0);
            w = min(max(w_fis + 1.65 * y_corr(2), -1.8), 1.8);
        else
            v = v_fis;
            w = w_fis;
        end
        
        w_prev = w;
        estado(1) = estado(1) + v * cos(estado(3)) * env.dt;
        estado(2) = estado(2) + v * sin(estado(3)) * env.dt;
        estado(3) = atan2(sin(estado(3) + w * env.dt), cos(estado(3) + w * env.dt));
        tray(paso + 1, :) = estado(1:2);
    end
    
    dist_final = norm(env.meta - estado(1:2));
    dist_hito  = norm(env.hitos(hito_idx, :) - estado(1:2));
    
    % Fitness por progreso en el laberinto + seguridad + rapidez
    fit = hito_idx * 450 - 70 * dist_hito + 40 * mean(dist_obs(1:paso_fin));
    if llego
        fit = fit + 2000 + 3.0 * (env.max_pasos - paso_fin);
    end
    if choco
        fit = fit - 800;
    end
    
    res.tray      = tray(1:paso_fin, :);
    res.dist_obs  = dist_obs(1:paso_fin);
    res.pasos     = paso_fin;
    res.llego     = llego;
    res.choco     = choco;
    res.dist_meta = dist_final;
    res.fitness   = fit;
end

function fis = crearFIS27()
    fis.u_v = linspace(0, 1.0, 51);
    fis.u_w = linspace(-1.8, 1.8, 61);
    fis.mf_v = [
        trimf(fis.u_v, [0.0, 0.2, 0.45]);
        trimf(fis.u_v, [0.35, 0.6, 0.85]);
        trimf(fis.u_v, [0.7, 0.92, 1.0])
    ];
    fis.mf_w = [
        trimf(fis.u_w, [-1.8, -1.5, -0.9]);
        trimf(fis.u_w, [-1.1, -0.6, -0.1]);
        trimf(fis.u_w, [-0.25, 0.0, 0.25]);
        trimf(fis.u_w, [0.1, 0.6, 1.1]);
        trimf(fis.u_w, [0.9, 1.5, 1.8])
    ];
    fis.reglas = [
        1 1 1 1 1;  1 1 2 1 1;  1 1 3 1 1;
        1 2 1 1 5;  1 2 2 1 1;  1 2 3 1 1;
        1 3 1 1 5;  1 3 2 1 5;  1 3 3 1 1;
        2 1 1 2 3;  2 1 2 2 2;  2 1 3 2 1;
        2 2 1 2 4;  2 2 2 2 2;  2 2 3 2 2;
        2 3 1 2 5;  2 3 2 2 4;  2 3 3 2 2;
        3 1 1 2 3;  3 1 2 2 2;  3 1 3 2 2;
        3 2 1 2 4;  3 2 2 3 3;  3 2 3 3 2;
        3 3 1 2 4;  3 3 2 3 4;  3 3 3 3 3
    ];
end

function [v_out, w_out] = evaluarFIS(dF, dI, dD, fis)
    % Nota: 'Lejano' llega a 2.6 (> rango_max=2.5) para que una lectura sin obstaculo (2.5) tenga mu=1
    muF = [trapmf(dF,[0 0 0.55 1.1]), trimf(dF,[0.65 1.25 1.85]), trapmf(dF,[1.45 1.95 2.6 2.6])];
    muI = [trapmf(dI,[0 0 0.55 1.1]), trimf(dI,[0.65 1.25 1.85]), trapmf(dI,[1.45 1.95 2.6 2.6])];
    muD = [trapmf(dD,[0 0 0.55 1.1]), trimf(dD,[0.65 1.25 1.85]), trapmf(dD,[1.45 1.95 2.6 2.6])];
    
    act = min([muF(fis.reglas(:,1))', muI(fis.reglas(:,2))', muD(fis.reglas(:,3))'], [], 2);
    agg_v = max(min(act, fis.mf_v(fis.reglas(:,4), :)), [], 1);
    agg_w = max(min(act, fis.mf_w(fis.reglas(:,5), :)), [], 1);
    
    v_out = sum(fis.u_v .* agg_v) / (sum(agg_v) + eps);
    w_out = sum(fis.u_w .* agg_w) / (sum(agg_w) + eps);
end

function ann = decodificarANN(crom, cfg)
    n1 = cfg.n_in * cfg.n_hid;
    ann.W1 = reshape(crom(1:n1), cfg.n_hid, cfg.n_in);
    idx = n1;
    ann.b1 = crom(idx+1 : idx+cfg.n_hid)';
    idx = idx + cfg.n_hid;
    n2 = cfg.n_hid * cfg.n_out;
    ann.W2 = reshape(crom(idx+1 : idx+n2), cfg.n_out, cfg.n_hid);
    idx = idx + n2;
    ann.b2 = crom(idx+1 : idx+cfg.n_out)';
end

function p = torneo(pob, fit)
    idx = randperm(length(fit), 3);
    [~, best] = max(fit(idx));
    p = pob(idx(best), :);
end

function y = trimf(x, p)
    y = max(min((x - p(1))/(p(2) - p(1) + eps), (p(3) - x)/(p(3) - p(2) + eps)), 0);
end

function y = trapmf(x, p)
    y = max(min(min((x - p(1))/(p(2) - p(1) + eps), 1), (p(4) - x)/(p(4) - p(3) + eps)), 0);
end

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