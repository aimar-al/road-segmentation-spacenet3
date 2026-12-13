# Plan de Experimentos — Segmentación de Carreteras en SpaceNet 3

Este documento define la hoja de ruta experimental del proyecto. En lugar de realizar una búsqueda combinatoria ciega de hiperparámetros, cada experimento está diseñado como una **prueba de hipótesis controlada**: partimos de un *baseline* sencillo y vamos introduciendo o evaluando decisiones técnicas de una en una. Si una hipótesis demuestra mejorar los resultados de forma justificada, se incorpora a la *pipeline* para los siguientes experimentos.

---

## Resumen de la Hoja de Ruta

| Orden | ID del Experimento | Variable Principal | Pregunta Científica que Responde |
| :--- | :--- | :--- | :--- |
| **1** | `exp01_baseline` | Punto de partida (`p_road: 0.0`) | ¿Qué rendimiento base obtenemos con muestreo aleatorio uniforme y fusión de 8 bandas? |
| **2** | `exp02_guided_sampling` | Muestreo guiado (`p_road: 0.70`) | ¿Mejora la convergencia y el IoU al enfocar el entrenamiento en parches con carreteras? |
| **3** | `exp03_rgb_only` | Selección espectral (3 vs. 8 bandas) | ¿Cuánto aportan realmente las bandas RedEdge/NIR frente a usar solo RGB estándar? |
| **4** | `exp04_arch_context` | Arquitectura / Campo receptivo | ¿Mejora un modelo con mayor contexto espacial (p. ej. DeepLabV3+) en ciudades ocluidas? |
| **5** | `exp05_loco_khartoum` | Generalización geográfica (LOCO) | ¿Cuánto cae el rendimiento al evaluar en una ciudad nunca vista durante el entrenamiento? |

*(Nota: Mantenemos los nombres de directorio propuestos para trazabilidad directa con los archivos `configs/` y `models/`).*

---

## Detalle de los Experimentos

### 1. `exp01_baseline` — Línea Base con Muestreo Uniforme
* **Configuración:** `U-Net` con *encoder* `ResNet34` (pesos ImageNet), entrada de **8 bandas** tras *pansharpening* Gram-Schmidt, pérdida `BCE + Dice` enmascarando `nodata` y **muestreo espacial puramente aleatorio (`p_road: 0.0`)** durante 25 épocas.
* **Motivación:** Establecer una referencia limpia y sin sesgos de muestreo. Como vimos en el EDA, solo el ~6% de los píxeles son carreteras y el muestreo uniforme genera alrededor de un 26% de parches completamente vacíos.
* **Qué observaremos:** Velocidad de convergencia, tendencia del modelo a predecir fondo (alto *Precision* pero bajo *Recall*) y métricas base desglosadas por ciudad (Las Vegas, París, Shanghái, Jartum).

---

### 2. `exp02_uniform_sampling` — Evaluación del Muestreo Guiado por Carreteras
* **Configuración:** Idéntica a `exp01_baseline`, cambiando únicamente **`p_road: 0.70`** (70% de los parches centrados con *jitter* alrededor de píxeles de carretera y 30% aleatorios).
* **Nota sobre el nombre:** Aunque el identificador conserva el nombre acordado para el segundo bloque (`exp02_uniform_sampling`), su rol experimental es precisamente **contrastar el muestreo guiado (`p_road: 0.70`) frente al muestreo uniforme del baseline (`p_road: 0.0`)**.
* **Motivación:** Mitigar el severo desbalanceo de clases sin alterar la función de pérdida ni perder ejemplos negativos puros (el 30% restante sigue muestreando fondo libremente para evitar falsos positivos en desiertos, ríos o tejados).
* **Criterio de decisión:** Si `p_road: 0.70` supera el `val_IoU` global y el *Recall* de `exp01_baseline`, queda fijado como estándar para los experimentos 3, 4 y 5.

---

### 3. `exp03_rgb_only` — Ablación Espectral (3 Bandas RGB vs. 8 Bandas VNIR)
* **Configuración:** Misma arquitectura (`U-Net + ResNet34`) y mejor estrategia de muestreo del paso anterior, pero restringiendo la entrada a las **3 bandas visibles `[Red, Green, Blue]` (`in_channels: 3`)** frente a las 8 bandas multiespectrales completas.
* **Motivación:** En teledetección es fundamental justificar el coste computacional y de preprocesado de trabajar con 8 bandas en lugar de imágenes RGB convencionales.
* **Qué observaremos:** Diferencia de IoU por ciudad. Esperamos que las bandas *RedEdge* y *NIR1/NIR2* marquen mayor diferencia en ciudades con vegetación densa y sombras sobre la calzada (París y Shanghái) o caminos sin asfaltar (Jartum) que en entornos áridos contrastados (Las Vegas).
* **Criterio de decisión:** Confirmar si las 8 bandas aportan ganancia real o si 3 bandas bastan.

---

### 4. `exp04_arch_context` — Impacto del Contexto Espacial y la Arquitectura
* **Configuración:** Manteniendo fijos los datos, el muestreo y la pérdida de la mejor configuración previa, sustituimos la `U-Net + ResNet34` por una arquitectura con **mayor campo receptivo y capacidad de contexto multi-escala**. (Si se prueba mas de una cosa a la vez no se sabe de donde viene la mejora ni cuantificarla)
* **Opciones candidatas (estan por ver esto):**
  * **Opción A (`deeplabv3plus` + `resnet50` o `efficientnet-b3`):** Introduce el módulo *ASPP* (convoluciones dilatadas a múltiples tasas) para capturar contexto amplio sin perder resolución.
  * **Opción B (`unet` o `upernet` + `convnext_small`):** Convoluciones modernas con kernels 7*7 que amplían el campo receptivo efectivo manteniendo la estructura jerárquica de *skip-connections*.
* **Motivación:** Las carreteras son estructuras continuas que sufren oclusiones frecuentes por copas de árboles y sombras de edificios altos (especialmente en París y Shanghái). Una arquitectura con mayor contexto espacial debería inferir mejor la continuidad de tramos parcialmente ocultos.

---

### 5. `exp05_loco_khartoum` — Generalización Geográfica (*Leave-One-City-Out*)
* **Tipo de experimento:** Estudio independiente de *Domain Shift* (no modifica la *pipeline* principal, sino que evalúa su capacidad de generalización).
* **Configuración:** Entrenar el modelo utilizando **exclusivamente 3 ciudades** (`Las Vegas`, `Paris`, `Shanghai`) y evaluar en modo *zero-shot* sobre `Khartoum` (Jartum), que presenta una morfología urbana, contraste espectral y proporción de vías sin pavimentar muy distintos al resto.
* **Motivación:** Medir si el modelo aprende realmente patrones geométricos y espectrales transferibles de redes viarias o si sobreajusta a las texturas y materiales específicos de las ciudades vistas en entrenamiento.

