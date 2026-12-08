# Contexto de cambios — Proyecto 8: Robot móvil autónomo con navegación flexible (FIS + ANN + GA)

> Para Gemini: este documento resume lo que se cambió en el código después de tu versión original. Usa **esta versión corregida** como la base de aquí en adelante y no regreses los cambios descritos abajo.

## 1. Proyecto

- Materia: Computación Flexible, Universidad de Guanajuato (DICIS), Dr. Felipe Trujillo Romero, semestre 2026-B.
- Proyecto 8: robot móvil con FIS (reactivo) + ANN (factor de corrección) + algoritmo genético (optimiza parámetros).
- Entorno: MATLAB. Mapa de 10×10 m con 7 paredes, inicio `[1.2, 1.2, pi/2]`, meta `[8.8, 8.5]`, 3 sensores `[0, pi/4, -pi/4]` con rango máximo 2.5 m.
- Lo que pide la rúbrica (diapositivas 30-33): simulador y fitness (tiempo + distancia a obstáculos + penalizar colisiones), FIS con entradas Cercano/Medio/Lejano y salidas v y ω, ANN que corrige al FIS, EA que optimiza parámetros del FIS y/o pesos de la ANN, comparación contra control simple, gráficas de trayectoria, distancia a obstáculos y evolución del fitness.

## 2. Archivos

| Archivo | Contenido |
|---|---|
| `paso2_fis_robot.m` | FIS Mamdani base (reglas por casos), simulación con animación |
| `paso3_hibrido_ga.m` | Pasos 3 y 4: FIS de 27 reglas + ANN (7→8→2) + GA, comparación y gráficas |
| `paso5_graficas_fis.m` | Gráficas de funciones de membresía de entrada y salida |

## 3. El error encontrado

La función de membresía **"Lejano"** estaba definida como trapecio `[1.45, 1.95, 2.5, 2.5]`.

- Con `p3 = p4 = 2.5`, la membresía vale **0 exactamente en d = 2.5**.
- Pero 2.5 es el valor que devuelve el sensor cuando no detecta ninguna pared (`rango_max`).
- Al inicio los sensores leen `[F, I, D] = [2.5, 1.70, 1.84]`. Como dF = 2.5, **ninguna regla se activaba**, y la salida del FIS era `v = 0`, `ω = 0`.
- Consecuencia en `paso3`: el "FIS Base" se quedaba **quieto en el punto de inicio** los 500 pasos, así que la comparación contra el híbrido no era válida.
- En `paso2` el problema quedaba tapado por el `else v_out = 0.3` (valor por defecto cuando no hay activación), pero igual era un comportamiento incorrecto.
- Además, la gráfica de `paso5` dibujaba "Lejano" con otra fórmula (bajaba a 0 en 2.5), así que **la figura no correspondía a lo implementado**.

## 4. Cambios aplicados (exactos)

**`paso2_fis_robot.m`**, función `fuzzificarDistancia`:
```matlab
% ANTES
cercano = trapmf(d, [0.0, 0.0, 0.55, 1.05]);
lejano  = trapmf(d, [1.45, 1.95, 2.5, 2.5]);
% DESPUÉS
cercano = trapmf(d, [0.0, 0.0, 0.55, 1.10]);
lejano  = trapmf(d, [1.45, 1.95, 2.6, 2.6]);
```

**`paso3_hibrido_ga.m`**, función `evaluarFIS` (las 3 líneas `muF`, `muI`, `muD`):
```matlab
% ANTES:  trapmf(dX,[1.45 1.95 2.5 2.5])
% DESPUÉS: trapmf(dX,[1.45 1.95 2.6 2.6])
```

**`paso5_graficas_fis.m`**:
```matlab
% ANTES
lejano = max(min(min((d - 1.45)/(1.95 - 1.45), 1), (2.5 - d)/(2.5 - 1.95 + eps)), 0);
% DESPUÉS
lejano = max(min(min((d - 1.45)/(1.95 - 1.45), 1), (2.6 - d)/(2.6 - 2.6 + eps)), 0);
```

Idea del cambio: el trapecio de "Lejano" llega hasta 2.6 (mayor que `rango_max = 2.5`), así que una lectura sin obstáculo (2.5) tiene membresía 1. También se igualó "Cercano" a `[0, 0, 0.55, 1.10]` en los tres archivos.

**Importante:** si se vuelve a modificar alguna función de membresía, hay que cambiarla **en los tres archivos** para que código y gráficas coincidan.

## 5. Lo que NO se cambió

- ANN: 7 entradas → 8 ocultas → 2 salidas (82 pesos), con corrección `v = v_fis + 0.45*y(1)` y `w = w_fis + 1.65*y(2)`.
- GA: población 50, 60 generaciones, mutación 0.18 con sigma 0.45, torneo de 3, elitismo, cruza aritmética, `rng(7)`.
- Función de fitness (con hitos de progreso, `mean(dist_obs)`, bonus por llegar y penalización por choque).
- Base de reglas de 27 reglas, universos de salida y MFs de salida.

## 6. Verificación

1. **Réplica en Python del FIS Base (estimación, no es MATLAB):**
   - Antes del cambio: el robot se queda en (1.20, 1.20), a 10.54 m de la meta.
   - Después del cambio: el robot ya avanza, termina en aprox. (3.57, 0.71), a 9.39 m de la meta, sin chocar y sin llegar.
2. **Resultado real en MATLAB (corrido por el usuario con la versión corregida):**

```
Optimizando ANN con Algoritmo Genetico (60 generaciones)...
Gen 1/60 | Mejor Fitness: 720.2 | Promedio: -490.1
Gen 10/60 | Mejor Fitness: 2175.1 | Promedio: 3.4
Gen 20/60 | Mejor Fitness: 3568.4 | Promedio: 1210.1
Gen 30/60 | Mejor Fitness: 5455.5 | Promedio: 2301.3
Gen 40/60 | Mejor Fitness: 5477.7 | Promedio: 2691.6
Gen 50/60 | Mejor Fitness: 5589.3 | Promedio: 3036.1
Gen 60/60 | Mejor Fitness: 5589.3 | Promedio: 2238.8

Hibrido (FIS+ANN+GA) -> Pasos: 219 (21.9 s) | Meta: 1 | Choque: 0 | Dist. final: 0.46 m
```

3. **Lo que muestran las figuras (observación de la captura del usuario):**
   - Trayectorias: el híbrido (azul) recorre el laberinto por el camino esperado (sube por la izquierda, pasa sobre la pared de x = 2.5, baja entre las paredes, rodea por abajo la pared de x = 5.5, sube y llega a la meta). El FIS Base (rojo discontinuo) se mueve pero queda dando vueltas en la primera zona y no llega a la meta.
   - Fitness: el mejor individuo sube de forma escalonada y se estabiliza cerca de 5589 desde la generación ~50. El promedio de la población sube y fluctúa (bajó a 2238.8 en la última generación, normal por la mutación).

## 7. Consecuencias para lo que ya trabajaste

- **Todos los resultados anteriores del híbrido y del FIS Base quedan obsoletos** (el FIS Base cambió, por lo tanto el GA evoluciona distinto). Cualquier número, tabla o texto del reporte generado con la versión anterior debe rehacerse con los resultados de la sección 6.
- La línea de consola `FIS Base -> Pasos: ... | Meta: ... | Choque: ... | Dist. final: ...` **todavía no está registrada** en este documento. Hay que copiarla de MATLAB antes de escribir la comparación numérica en el reporte. No inventar ese dato.

## 8. Observaciones pendientes (opcionales, para mejorar el reporte o el código)

1. **Historial en la ANN:** la rúbrica pide "historial de posiciones/velocidades" y la ANN solo usa `w_prev`. Se podría agregar `v_prev` (pasaría a 8 entradas, y `n_in` y el número de genes cambian).
2. **Hitos en el fitness:** guían al GA con conocimiento previo del laberinto. Conviene justificarlo en el reporte.
3. **Detección de colisión:** solo usa los 3 rayos, no el cuerpo del robot. Es una limitación del simulador y debe mencionarse.
4. **Un solo escenario:** el GA entrena y se evalúa en el mismo mapa y punto de inicio. No se ha probado generalización a otros inicios o mapas.
5. **Tabla de métricas:** falta una tabla comparativa (pasos/tiempo, choque, distancia final, distancia mínima a obstáculos) para FIS Base vs. Híbrido.

## 9. Instrucciones para Gemini

- Trabaja sobre los tres archivos corregidos descritos arriba.
- No restaures `[1.45, 1.95, 2.5, 2.5]` ni los valores de "Cercano" anteriores.
- No uses ni cites resultados numéricos de la versión anterior.
- Usa únicamente los datos reales de la sección 6; si necesitas otros datos, pídeselos al usuario en lugar de estimarlos.
- Si propones cambios al código, indica cuáles archivos y funciones cambian para mantener la consistencia entre `paso2`, `paso3` y `paso5`.
