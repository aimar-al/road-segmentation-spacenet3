# Plan de Experimentos — Segmentación de Carreteras en SpaceNet 3

Este documento define la hoja de ruta experimental del proyecto. En lugar de realizar una búsqueda combinatoria ciega de hiperparámetros, cada experimento está diseñado como una **prueba de hipótesis controlada**: partimos de un *baseline* sencillo y vamos introduciendo o evaluando decisiones técnicas de una en una.

---

## Resumen de la Hoja de Ruta

| Orden | ID del Experimento | Variable Principal | Estado | Pregunta Científica que Responde |
| :--- | :--- | :--- | :---: | :--- |
| **1** | `exp01_baseline` | Punto de partida (`p_road: 0.0`, `U-Net`) | Completado | ¿Qué rendimiento base obtenemos con muestreo aleatorio uniforme y fusión de 8 bandas? |
| **2** | `exp02_guided_sampling` | Muestreo guiado (`p_road: 0.70`) | Completado | ¿Mejora la convergencia y el IoU al enfocar el entrenamiento en parches con carreteras? |
| **3** | `exp03_grid_sampling` | Muestreo en cuadrícula (`stride: 192`) | Completado | ¿Aporta ventaja recorrer deterministamente toda la escena frente al muestreo aleatorio? |
| **4** | `exp04_rgb_only` | Selección espectral (3 vs. 8 bandas) | Completado | ¿Cuánto aportan realmente las bandas RedEdge/NIR frente a usar solo RGB estándar? |
| **5** | `exp05_linknet` | Arquitectura de decoder (`LinkNet` vs. `U-Net`) | Completado | ¿Mantiene o mejora una arquitectura más ligera con *skip-connections* aditivas el rendimiento en carreteras finas? |
| **6** | `exp06_arch_context` | Campo receptivo (`DeepLabV3+` / `ConvNeXt` + `patch_size: 384`) | Pendiente | ¿Resuelve un mayor contexto espacial las oclusiones por árboles y sombras en ciudades densas como París? |
| **7** | `exp07_frozen_warmup` | *Transfer Learning* multiespectral (*Frozen Backbone* + LR diferencial) | Pendiente | ¿Evita el congelado inicial del *encoder* la degradación de los pesos ImageNet al adaptar de 3 a 8 bandas? |
| **8** | `exp08_tta_threshold` | Calibración post-entrenamiento (Umbral óptimo + TTA $D_4$) | Pendiente | ¿Cuánto mejora el IoU sin reentrenar al calibrar el umbral y promediar transformaciones diedrales en inferencia? |
| **9** | `exp09_loco_khartoum` | Generalización geográfica (*Leave-One-City-Out*) | Pendiente | ¿Cuánto cae el rendimiento al evaluar en una ciudad nunca vista durante el entrenamiento? |

---

## Detalle de los Experimentos

### 1. `exp01_baseline` — Línea Base con Muestreo Uniforme
- **Configuración:** `U-Net` con *encoder* `ResNet34` (pesos ImageNet), entrada de **8 bandas** tras *pansharpening* Gram-Schmidt, pérdida `BCE + Dice` enmascarando `nodata` y **muestreo espacial puramente aleatorio (`p_road: 0.0`)** durante 25 épocas.
- **Resultado en validación:** **IoU Global = 0.4944** | F1 = 0.6617 | Precision = 0.6389 | Recall = 0.6862.

### 2. `exp02_guided_sampling` — Evaluación del Muestreo Guiado por Carreteras
- **Configuración:** Idéntica a `exp01_baseline`, cambiando únicamente **`p_road: 0.70`** (70% de los parches centrados con *jitter* alrededor de píxeles de carretera y 30% aleatorios).
- **Resultado en validación:** **IoU Global = 0.4914** | F1 = 0.6590 | Precision = 0.6146 | Recall = 0.7104 (sube el *Recall*, pero penaliza la *Precision* por falsos positivos en París).

### 3. `exp03_grid_sampling` — Muestreo Sistemático en Cuadrícula
- **Configuración:** Misma arquitectura (`U-Net + ResNet34`) y presupuesto equivalente de pasos (`max_steps: 4525`), sustituyendo el muestreo aleatorio por ventanas fijas solapadas (`stride: 192`).
- **Resultado en validación:** **IoU Global = 0.4937** | F1 = 0.6611 | Precision = 0.6382 | Recall = 0.6856.

### 4. `exp04_rgb_only` — Ablación Espectral (3 Bandas RGB vs. 8 Bandas VNIR)
- **Configuración:** Misma arquitectura (`U-Net + ResNet34`) y presupuesto de pasos (`max_steps: 4525`), restringiendo la entrada a las **3 bandas visibles `[Red, Green, Blue]` (`in_channels: 3`)**.
- **Resultado en validación:** **IoU Global = 0.4885** | F1 = 0.6564 | Precision = 0.6399 | Recall = 0.6738 (confirma ganancia de +0.59 puntos de IoU al usar las 8 bandas multiespectrales, especialmente en Shanghái).

### 5. `exp05_linknet` — Ablación de Arquitectura (`LinkNet` + `ResNet34`)
- **Configuración:** Mismos hiperparámetros, semillas, 8 bandas y muestreo uniforme (`p_road: 0.00`) que `exp01_baseline`, sustituyendo el decoder `U-Net` por **`LinkNet`**.
- **Motivación:** A diferencia de `U-Net` (que concatena mapas de características del encoder en cada escala incrementando el coste computacional), `LinkNet` suma directamente las características del encoder al decoder mediante conexiones residuales aditivas (*bypass*), preservando información espacial fina de bordes y carreteras con menor número de parámetros y mayor velocidad de inferencia.
- **Criterio de decisión:** Comparar su `val_IoU` global, desglose por ciudad, número de parámetros entrenables y tiempo por época frente a `exp01_baseline`.
- **Resultado en validación:** **IoU Global = 0.4907** | F1 = 0.6584 | Precision = 0.6483 | Recall = 0.6688.

---

## Siguientes Experimentos Planificados (Hoja de Ruta Tras `exp05`)

Los experimentos `exp01`–`exp05` muestran un techo consistente en torno a **IoU ≈ 0.491–0.494**, con una caída acusada en entornos urbanos densos y arbolados (**París ≈ 0.414–0.422**) frente a zonas abiertas (**Las Vegas ≈ 0.514–0.519**). Los siguientes bloques atacan de forma secuencial las causas teóricas de este límite:

### 6. `exp06_arch_context` — Ampliación de Campo Receptivo y Contexto Multi-Escala
- **Configuración:** Manteniendo las 8 bandas, pérdida `BCE + Dice` y muestreo uniforme (`p_road: 0.00`), mantenemos `U-Net + ResNet34` ($256 \times 256$) ampliando el tamaño de parche a **`384 × 384` (o `512 × 512`)**.
- **Justificación teórica:** Las carreteras son estructuras topológicas continuas que en ciudades como París o Shanghái sufren oclusiones frecuentes por copas de árboles y sombras de edificios. Las convoluciones locales $3 \times 3$ en parches de $256 \times 256$ ($79 \times 79\text{ m}$) carecen de contexto de manzana suficiente para interpolar tramos ocultos; las convoluciones dilatadas multi-escala (ASPP) y los *kernels* $7 \times 7$ amplían el campo receptivo efectivo.
- **Criterio de decisión:** Si supera el `val_IoU` de `0.4944` (especialmente en París y Shanghái), pasa a ser la arquitectura base para los siguientes pasos.
- **Resultado en validación:** **IoU Global = 0.4850** | F1 = 0.6532 | Precision = 0.6332 | Recall = 0.6688.

### 7. `exp07_frozen_warmup` — Estabilización del *Transfer Learning* Multiespectral
- **Configuración:** Sobre la mejor arquitectura del paso anterior, aplicar un entrenamiento en **dos fases**:
  1. *Warmup* (primeras 4 épocas): congelar el *encoder* preentrenado en ImageNet (dejando entrenable únicamente la primera capa convolucional `conv1` de 8 canales y el *decoder*) con `lr = 1e-3`.
  2. *Fine-tuning* completo (épocas 5–25): descongelar todo el modelo aplicando **tasas de aprendizaje diferenciales** (`1e-4` en el *encoder*, `5e-4` en el *decoder*).
- **Justificación teórica:** Al adaptar un *backbone* RGB (3 canales) a imágenes de 8 bandas acoplado a un *decoder* inicializado aleatoriamente, los gradientes ruidosos de las primeras iteraciones degradan los detectores de bordes y texturas preentrenados (*catastrophic forgetting*). El congelado inicial alinea primero la proyección espectral y estabiliza el *decoder*.
- **Criterio de decisión:** Validar mejora en velocidad de convergencia y `val_IoU` final frente al entrenamiento sin congelado.

### 8. `exp08_tta_threshold` — Calibración de Umbral y *Test-Time Augmentation* (TTA)
- **Configuración:** Sin reentrenar el mejor modelo obtenido, realizar en inferencia:
  1. Búsqueda del umbral de binarización óptimo $\tau \in [0.35, 0.55]$ sobre `validation` (en lugar del `0.50` por defecto).
  2. Promediado de probabilidades mediante **TTA con transformaciones del grupo diedral $D_4$** (original + volteos horizontal/vertical y rotación de $90^\circ$) junto con filtrado morfológico de componentes conexas pequeñas.
- **Justificación teórica:** Con un desbalanceo del 94 % fondo / 6 % carretera, el umbral `0.50` no maximiza necesariamente la métrica no lineal $\text{IoU} = \frac{TP}{TP + FP + FN}$. Además, promediar predicciones bajo simetrías geométricas reduce la varianza del estimador y elimina falsos positivo
s aislados en los bordes de las ventanas deslizantes.
- **Criterio de decisión:** Fijar el mejor $\tau$ y configuración de TTA en `validation` y ejecutar la **evaluación final única sobre el conjunto `test`**.

### 9. `exp09_loco_khartoum` — Generalización Geográfica (*Leave-One-City-Out*)
- **Tipo de experimento:** Estudio independiente de *Domain Shift* (no modifica la *pipeline* principal, sino que evalúa su robustez ante dominios inéditos).
- **Configuración:** Entrenar la mejor configuración utilizando **exclusivamente 3 ciudades** (`Las Vegas`, `Paris`, `Shanghai`) y evaluar en modo *zero-shot* sobre `Khartoum` (Jartum).
- **Justificación teórica:** Permite distinguir si la red aprende invariantes geométricos y topológicos universales de las redes viarias o si sobreajusta a las firmas espectrales y materiales de pavimentación de las ciudades vistas durante el entrenamiento.
