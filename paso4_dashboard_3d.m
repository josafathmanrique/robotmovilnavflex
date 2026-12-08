%% PASO 4 PLUS: Estacion de Control 3D y Telemetria en Vivo (FIS + ANN + GA)
clear; clc; close all;
rng(7); % Misma semilla para conservar exactamente los resultados validados

% 1. Configuracion del entorno y robot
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
env.hitos        = [1.2, 7.8; 4.0, 7.8; 4.0, 2.2; 6.5, 2.2; 6.5, 6.5; 8.8, 8.5];

fis = crearFIS27();

% 2. Entrenamiento rapido del GA (mismos parametros validados)
ann_cfg.n_in  = 7;
ann_cfg.n_hid = 8;
ann_cfg.n_out = 2;
num_genes = (ann_cfg.n_in * ann_cfg.n_hid + ann_cfg.n_hid) + ...
            (ann_cfg.n_hid * ann_cfg.n_out + ann_cfg.n_out);

pop_size   = 50;
num_gens   = 60;
prob_mut   = 0.18;
sigma_mut  = 0.45;

poblacion = randn(pop_size, num_genes) * 0.9;
mejor_cromosoma = poblacion(1, :);
mejor_fitness   = -inf;

fprintf('Entrenando controlador hibrido (60 generaciones)...\n');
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
    nueva_pob = zeros(size(poblacion));
    nueva_pob(1, :) = mejor_cromosoma;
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
end

mejor_ann = decodificarANN(mejor_cromosoma, ann_cfg);
res_hib   = simularRobot(env, fis, mejor_ann);
fprintf('Listo -> Pasos: %d (%.1f s) | Fitness: %.1f | Iniciando Dashboard 3D...\n', ...
    res_hib.pasos, res_hib.pasos*env.dt, mejor_fitness);

% 3. Renderizado del Dashboard 3D Interactivo (4 Paneles Sincronizados)
fig = figure('Name', 'Dashboard 3D: Navegacion Flexible (FIS + ANN + GA)', ...
             'Color', [0.10 0.11 0.14], 'Position', [50 50 1360 720]);

n_pasos = size(res_hib.tray, 1);
t_vec   = (0:n_pasos-1) * env.dt;
ang_cil = linspace(0, 2*pi, 24);

for k = 1:2:n_pasos
    clf;
    pos   = res_hib.tray(k, :);
    theta = res_hib.theta(k);
    d_act = res_hib.sensores(k, :);
    v_fis = res_hib.v_fis(k);  w_fis = res_hib.w_fis(k);
    v_tot = res_hib.v_tot(k);  w_tot = res_hib.w_tot(k);
    agg_w = res_hib.agg_w(k, :);
    
    %% PANEL 1 (Izquierda): Vista 3D del Laberinto y Robot
    subplot(3, 5, [1 2 3 6 7 8 11 12 13]); hold on; grid on;
    set(gca, 'Color', [0.14 0.16 0.20], 'XColor', 'w', 'YColor', 'w', 'ZColor', 'w');
    axis equal; xlim([-0.3 10.3]); ylim([-0.3 10.3]); zlim([0 1.6]);
    view(-38, 42);
    
    % Piso cuadriculado
    patch([0 10 10 0], [0 0 10 10], [0 0 0 0], [0.18 0.20 0.25], 'EdgeColor', 'none');
    
    % Paredes extruidas en 3D (altura 1.1 m)
    h_pared = 1.1;
    for i = 1:size(env.paredes, 1)
        x1 = env.paredes(i,1); y1 = env.paredes(i,2);
        x2 = env.paredes(i,3); y2 = env.paredes(i,4);
        patch([x1 x2 x2 x1], [y1 y2 y2 y1], [0 0 h_pared h_pared], ...
              [0.32 0.45 0.62], 'FaceAlpha', 0.85, 'EdgeColor', [0.7 0.85 1], 'LineWidth', 1.1);
    end
    
    % Baliza 3D de la Meta
    plot3([env.meta(1) env.meta(1)], [env.meta(2) env.meta(2)], [0 1.3], 'g-', 'LineWidth', 2.5);
    plot3(env.meta(1), env.meta(2), 1.3, 'gp', 'MarkerSize', 16, 'MarkerFaceColor', 'g');
    
    % Trayectoria recorrida en 3D
    plot3(res_hib.tray(1:k,1), res_hib.tray(1:k,2), ones(k,1)*0.03, 'c-', 'LineWidth', 2.2);
    
    % Cuerpo 3D del Robot Diferencial (cilindro + tapa + vector orientacion)
    xr = pos(1) + env.radio_robot * cos(ang_cil);
    yr = pos(2) + env.radio_robot * sin(ang_cil);
    h_rob = 0.28;
    for j = 1:length(ang_cil)-1
        patch([xr(j) xr(j+1) xr(j+1) xr(j)], [yr(j) yr(j+1) yr(j+1) yr(j)], ...
              [0.02 0.02 h_rob h_rob], [0.15 0.65 0.95], 'EdgeColor', 'none');
    end
    patch(xr, yr, ones(size(xr))*h_rob, [0.35 0.80 1.0], 'EdgeColor', 'w');
    quiver3(pos(1), pos(2), h_rob+0.02, 0.45*cos(theta), 0.45*sin(theta), 0, ...
            'y', 'LineWidth', 2.5, 'MaxHeadSize', 0.8);
    
    % Haces de los 3 sensores con semaforo dinamico (Rojo/Amarillo/Verde)
    for s = 1:3
        ang_g = theta + env.ang_sensores(s);
        px = pos(1) + d_act(s) * cos(ang_g);
        py = pos(2) + d_act(s) * sin(ang_g);
        if d_act(s) < 0.85
            col_s = [1.0 0.25 0.25]; % Cercano (Rojo)
        elseif d_act(s) < 1.65
            col_s = [1.0 0.85 0.20]; % Medio (Amarillo)
        else
            col_s = [0.25 0.95 0.45]; % Lejano (Verde)
        end
        plot3([pos(1) px], [pos(2) py], [0.18 0.18], '-', 'Color', col_s, 'LineWidth', 2.0);
        plot3(px, py, 0.18, 'o', 'Color', col_s, 'MarkerFaceColor', col_s, 'MarkerSize', 5);
    end
    
    title(sprintf('Vista 3D | Tiempo: %.1f s / %.1f s | Sensores [F,I,D]: [%.2f, %.2f, %.2f] m', ...
          t_vec(k), t_vec(end), d_act(1), d_act(2), d_act(3)), 'Color', 'w', 'FontSize', 11);
    xlabel('X [m]'); ylabel('Y [m]'); zlabel('Z [m]');
    
    %% PANEL 2 (Superior Derecha): Inferencia Difusa Mamdani en Vivo (Centroide w)
    subplot(3, 5, [4 5]); hold on; grid on;
    set(gca, 'Color', [0.14 0.16 0.20], 'XColor', 'w', 'YColor', 'w');
    area(fis.u_w, agg_w, 'FaceColor', [0.2 0.7 1.0], 'FaceAlpha', 0.45, 'EdgeColor', 'c', 'LineWidth', 1.5);
    xline(w_fis, 'r-', 'LineWidth', 2.2);
    xlim([-1.8 1.8]); ylim([0 1.05]);
    title(sprintf('Inferencia FIS (Centroide \\omega_{FIS} = %.2f rad/s)', w_fis), 'Color', 'w', 'FontSize', 9.5);
    xlabel('Giro \omega [rad/s]'); ylabel('\mu');
    
    %% PANEL 3 (Medio Derecha): FIS Reactivo vs Correccion ANN
    subplot(3, 5, [9 10]); hold on; grid on;
    set(gca, 'Color', [0.14 0.16 0.20], 'XColor', 'w', 'YColor', 'w');
    datos_bar = [v_fis, v_tot; w_fis, w_tot];
    b = bar(datos_bar);
    b(1).FaceColor = [0.95 0.45 0.35]; % Solo FIS
    b(2).FaceColor = [0.25 0.85 0.55]; % Hibrido FIS + ANN
    set(gca, 'XTick', [1 2], 'XTickLabel', {'Vel. Lineal v [m/s]', 'Giro \omega [rad/s]'});
    ylim([-1.9 1.9]);
    legend({'FIS Base', 'FIS + ANN'}, 'TextColor', 'w', 'Color', [0.18 0.2 0.25], 'Location', 'northwest');
    title(sprintf('Corrección ANN: \\Deltav=%+.2f | \\Delta\\omega=%+.2f', v_tot-v_fis, w_tot-w_fis), 'Color', 'w', 'FontSize', 9.5);
    
    %% PANEL 4 (Inferior Derecha): Telemetria de Distancias
    subplot(3, 5, [14 15]); hold on; grid on;
    set(gca, 'Color', [0.14 0.16 0.20], 'XColor', 'w', 'YColor', 'w');
    plot(t_vec(1:k), res_hib.dist_meta_hist(1:k), 'g-', 'LineWidth', 1.8);
    plot(t_vec(1:k), res_hib.dist_obs(1:k), 'c-', 'LineWidth', 1.5);
    yline(env.radio_robot, 'r:', 'LineWidth', 1.2);
    xlim([0 t_vec(end)]); ylim([0 11]);
    legend({'Dist. Meta', 'Dist. Obstáculo', 'Colisión'}, 'TextColor', 'w', 'Color', [0.18 0.2 0.25], 'Location', 'northeast');
    title(sprintf('Telemetría | Dist. Meta: %.2f m', res_hib.dist_meta_hist(k)), 'Color', 'w', 'FontSize', 9.5);
    xlabel('Tiempo [s]'); ylabel('Distancia [m]');
    
    drawnow;
end

%% ================= FUNCIONES DEL SISTEMA HIBRIDO ========================
function res = simularRobot(env, fis, ann)
    estado = env.inicio;
    tray = zeros(env.max_pasos, 2);
    theta_h = zeros(env.max_pasos, 1);
    sens_h = zeros(env.max_pasos, 3);
    dist_obs = zeros(env.max_pasos, 1);
    dist_meta_h = zeros(env.max_pasos, 1);
    vf_h = zeros(env.max_pasos, 1); wf_h = zeros(env.max_pasos, 1);
    vt_h = zeros(env.max_pasos, 1); wt_h = zeros(env.max_pasos, 1);
    agg_w_h = zeros(env.max_pasos, length(fis.u_w));
    
    w_prev = 0;
    choco = false;
    llego = false;
    paso_fin = env.max_pasos;
    hito_idx = 1;
    
    for paso = 1:env.max_pasos
        d = leerSensores(estado, env.paredes, env.ang_sensores, env.rango_max);
        dist_obs(paso) = min(d);
        dist_meta = norm(env.meta - estado(1:2));
        
        tray(paso, :) = estado(1:2);
        theta_h(paso) = estado(3);
        sens_h(paso, :) = d;
        dist_meta_h(paso) = dist_meta;
        
        if dist_obs(paso) <= env.radio_robot
            choco = true;
            paso_fin = paso;
            break;
        end
        
        if hito_idx < size(env.hitos, 1)
            if norm(env.hitos(hito_idx, :) - estado(1:2)) < 1.1
                hito_idx = hito_idx + 1;
            end
        end
        
        if dist_meta < 0.55
            llego = true;
            paso_fin = paso;
            break;
        end
        
        [v_fis, w_fis, agg_w] = evaluarFIS(d(1), d(2), d(3), fis);
        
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
        
        vf_h(paso) = v_fis; wf_h(paso) = w_fis;
        vt_h(paso) = v;     wt_h(paso) = w;
        agg_w_h(paso, :) = agg_w;
        
        w_prev = w;
        estado(1) = estado(1) + v * cos(estado(3)) * env.dt;
        estado(2) = estado(2) + v * sin(estado(3)) * env.dt;
        estado(3) = atan2(sin(estado(3) + w * env.dt), cos(estado(3) + w * env.dt));
    end
    
    dist_final = norm(env.meta - estado(1:2));
    dist_hito  = norm(env.hitos(hito_idx, :) - estado(1:2));
    fit = hito_idx * 450 - 70 * dist_hito + 40 * mean(dist_obs(1:paso_fin));
    if llego, fit = fit + 2000 + 3.0 * (env.max_pasos - paso_fin); end
    if choco, fit = fit - 800; end
    
    res.tray           = tray(1:paso_fin, :);
    res.theta          = theta_h(1:paso_fin);
    res.sensores       = sens_h(1:paso_fin, :);
    res.dist_obs       = dist_obs(1:paso_fin);
    res.dist_meta_hist = dist_meta_h(1:paso_fin);
    res.v_fis          = vf_h(1:paso_fin);
    res.w_fis          = wf_h(1:paso_fin);
    res.v_tot          = vt_h(1:paso_fin);
    res.w_tot          = wt_h(1:paso_fin);
    res.agg_w          = agg_w_h(1:paso_fin, :);
    res.pasos          = paso_fin;
    res.llego          = llego;
    res.choco          = choco;
    res.dist_meta      = dist_final;
    res.fitness        = fit;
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

function [v_out, w_out, agg_w] = evaluarFIS(dF, dI, dD, fis)
    muF = [trapmf(dF,[0 0 0.55 1.10]), trimf(dF,[0.65 1.25 1.85]), trapmf(dF,[1.45 1.95 2.6 2.6])];
    muI = [trapmf(dI,[0 0 0.55 1.10]), trimf(dI,[0.65 1.25 1.85]), trapmf(dI,[1.45 1.95 2.6 2.6])];
    muD = [trapmf(dD,[0 0 0.55 1.10]), trimf(dD,[0.65 1.25 1.85]), trapmf(dD,[1.45 1.95 2.6 2.6])];
    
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