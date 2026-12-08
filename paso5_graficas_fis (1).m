%% PASO 5: Graficas de Funciones de Membresia y Superficie de Control del FIS
clear; clc; close all;

d = linspace(0, 2.5, 250);
u_v = linspace(0, 1.0, 250);
u_w = linspace(-1.8, 1.8, 250);

% Funciones de membresia de entrada (Sensores dF, dI, dD)
cercano = max(min(min((d - 0)/(0 - 0 + eps), 1), (1.1 - d)/(1.1 - 0.55)), 0);
medio   = max(min((d - 0.65)/(1.25 - 0.65), (1.85 - d)/(1.85 - 1.25)), 0);
lejano  = max(min(min((d - 1.45)/(1.95 - 1.45), 1), (2.6 - d)/(2.6 - 2.6 + eps)), 0); % igual que en paso2/paso3

% Funciones de membresia de salida v (Velocidad Lineal)
v_lenta  = max(min((u_v - 0.0)/0.2, (0.45 - u_v)/0.25), 0);
v_media  = max(min((u_v - 0.35)/0.25, (0.85 - u_v)/0.25), 0);
v_rapida = max(min((u_v - 0.7)/0.22, (1.0 - u_v)/0.08), 0);

% Funciones de membresia de salida w (Velocidad Angular)
w_df = max(min((u_w + 1.8)/0.3, (-0.9 - u_w)/0.6), 0);
w_ds = max(min((u_w + 1.1)/0.5, (-0.1 - u_w)/0.5), 0);
w_re = max(min((u_w + 0.25)/0.25, (0.25 - u_w)/0.25), 0);
w_is = max(min((u_w - 0.1)/0.5, (1.1 - u_w)/0.5), 0);
w_if = max(min((u_w - 0.9)/0.6, (1.8 - u_w)/0.3), 0);

figure('Name', 'Funciones de Membresia del FIS', 'Color', 'w', 'Position', [100 100 1200 380]);

subplot(1,3,1); hold on; grid on;
plot(d, cercano, 'r-', d, medio, 'g-', d, lejano, 'b-', 'LineWidth', 2);
title('Entradas: Distancia Sensores (d_F, d_I, d_D)');
xlabel('Distancia [m]'); ylabel('Grado de Membresía \mu');
legend('Cercano', 'Medio', 'Lejano', 'Location', 'east');

subplot(1,3,2); hold on; grid on;
plot(u_v, v_lenta, 'r-', u_v, v_media, 'g-', u_v, v_rapida, 'b-', 'LineWidth', 2);
title('Salida 1: Velocidad Lineal (v)');
xlabel('v [m/s]'); ylabel('Grado de Membresía \mu');
legend('Lenta', 'Media', 'Rápida', 'Location', 'east');

subplot(1,3,3); hold on; grid on;
plot(u_w, w_df, u_w, w_ds, u_w, w_re, u_w, w_is, u_w, w_if, 'LineWidth', 2);
title('Salida 2: Velocidad de Giro (\omega)');
xlabel('\omega [rad/s]'); ylabel('Grado de Membresía \mu');
legend('DerFuerte', 'DerSuave', 'Recto', 'IzqSuave', 'IzqFuerte', 'Location', 'southoutside', 'Orientation', 'horizontal');