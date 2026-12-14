# Plan de Experimentos — Segmentación de Carreteras en SpaceNet 3

Este documento define la hoja de ruta experimental del proyecto. En lugar de realizar una búsqueda combinatoria ciega de hiperparámetros, cada experimento está diseñado como una **prueba de hipótesis controlada**: partimos de un *baseline* sencillo y vamos introduciendo o evaluando decisiones técnicas de una en una.

---

## Resumen de la Hoja de Ruta

| Orden | ID del Experimento | Variable Principal | Pregunta Científica que Responde |
| :--- | :--- | :--- | :--- |
| **1** | `exp01_baseline` | Punto de partida (`p_road: 0.0`, `U-Net`) | ¿Qué rendimiento base obtenemos con muestreo aleatorio uniforme y fusión de 8 bandas? |
| **2** | `exp02_guided_sampling` | Muestreo guiado (`p_road: 0.70`) | ¿Mejora la convergencia y el IoU al enfocar el entrenamiento en parches con carreteras? |
| **3** | `exp03_grid_sampling` | Muestreo en cuadrícula (`stride: 192`) | ¿Aporta ventaja recorrer deterministamente toda la escena frente al muestreo aleatorio? |
| **4** | `exp04_rgb_only` | Selección espectral (3 vs. 8 bandas) | ¿Cuánto aportan realmente las bandas RedEdge/NIR frente a usar solo RGB estándar? |
| **5** | `exp05_linknet` | Arquitectura de decoder (`LinkNet` vs. `U-Net`) | ¿Mantiene o mejora una arquitectura más ligera con *skip-connections* aditivas el rendimiento en carreteras finas? |
| **6** | `exp06_loco_khartoum` | Generalización geográfica (LOCO) | ¿Cuánto cae el rendimiento al evaluar en una ciudad nunca vista durante el entrenamiento? |

---

## Detalle de los Experimentos

### 1. `exp01_baseline` — Línea Base con Muestreo Uniforme
* **Configuración:** `U-Net` con *encoder* `ResNet34` (pesos ImageNet), entrada de **8 bandas** tras *pansharpening* Gram-Schmidt, pérdida `BCE + Dice` enmascarando `nodata` y **muestreo espacial puramente aleatorio (`p_road: 0.0`)** durante 25 épocas.
* **Resultado en validación:** **IoU Global = 0.4944** | F1 = 0.6617 | Precision = 0.6389 | Recall = 0.6862.

### 2. `exp02_guided_sampling` — Evaluación del Muestreo Guiado por Carreteras
* **Configuración:** Idéntica a `exp01_baseline`, cambiando únicamente **`p_road: 0.70`** (70% de los parches centrados con *jitter* alrededor de píxeles de carretera y 30% aleatorios).
* **Resultado en validación:** **IoU Global = 0.4914** | F1 = 0.6590 | Precision = 0.6146 | Recall = 0.7104 (sube el *Recall*, pero penaliza la *Precision* por falsos positivos en París).

### 3. `exp03_grid_sampling` — Muestreo Sistemático en Cuadrícula
* **Configuración:** Misma arquitectura (`U-Net + ResNet34`) y presupuesto equivalente de pasos (`max_steps: 4525`), sustituyendo el muestreo aleatorio por ventanas fijas solapadas (`stride: 192`).
* **Resultado en validación:** **IoU Global = 0.4937** | F1 = 0.6611 | Precision = 0.6382 | Recall = 0.6856.

### 4. `exp04_rgb_only` — Ablación Espectral (3 Bandas RGB vs. 8 Bandas VNIR)
* **Configuración:** Misma arquitectura (`U-Net + ResNet34`) y presupuesto de pasos (`max_steps: 4525`), restringiendo la entrada a las **3 bandas visibles `[Red, Green, Blue]` (`in_channels: 3`)**.
* **Resultado en validación:** **IoU Global = 0.4885** | F1 = 0.6564 | Precision = 0.6399 | Recall = 0.6738 (confirma ganancia de +0.59 puntos de IoU al usar las 8 bandas multiespectrales, especialmente en Shanghái).

### 5. `exp05_linknet` — Ablación de Arquitectura (`LinkNet` + `ResNet34`)
* **Configuración:** Mismos hiperparámetros, semillas, 8 bandas y muestreo uniforme (`p_road: 0.00`) que `exp01_baseline`, sustituyendo el decoder `U-Net` por **`LinkNet`**.
* **Motivación:** A diferencia de `U-Net` (que concatena mapas de características del encoder en cada escala incrementando el coste computacional), `LinkNet` suma directamente las características del encoder al decoder mediante conexiones residuales aditivas (*bypass*), preservando información espacial fina de bordes y carreteras con menor número de parámetros y mayor velocidad de inferencia.
* **Criterio de decisión:** Comparar su `val_IoU` global, desglose por ciudad, número de parámetros entrenables y tiempo por época frente a `exp01_baseline`.
* **Resultado en validación:** **IoU Global = 0.4907** | F1 = 0.6584 | Precision = 0.6483 | Recall = 0.6688

### 6. `exp06_loco_khartoum` — Generalización Geográfica (*Leave-One-City-Out*)
* **Tipo de experimento:** Estudio independiente de *Domain Shift*.
* **Configuración:** Entrenar utilizando **exclusivamente 3 ciudades** (`Las Vegas`, `Paris`, `Shanghai`) y evaluar en modo *zero-shot* sobre `Khartoum`.
