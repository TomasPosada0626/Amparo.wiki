## Introducción

El objetivo de esta primera fase es establecer los fundamentos necesarios para el proceso de especialización del modelo de lenguaje que utilizará **Amparo**. Durante esta etapa se selecciona y justifica el modelo base, se construye y documenta el conjunto de datos, se define la estrategia de Fine-Tuning mediante LoRA y se establece una línea base (Baseline) que permite comparar objetivamente el desempeño del modelo antes y después del entrenamiento.

Toda la documentación presentada en esta sección busca garantizar la reproducibilidad del proceso y la trazabilidad de las decisiones técnicas adoptadas durante el desarrollo del proyecto.

---

# Índice

- [Objetivos](#objetivos)
  - [Objetivo General](#objetivo-general)
  - [Objetivos Específicos](#objetivos-específicos)
- [Contenido](#contenido)
  - [1. Selección del Modelo Base](#1-selección-del-modelo-base)
  - [2. Construcción del Dataset](#2-construcción-del-dataset)
  - [3. División del Dataset](#3-división-del-dataset)
  - [4. Fine-Tuning con LoRA](#4-fine-tuning-con-lora)
  - [5. Baseline](#5-baseline)
  - [6. Resultados Iniciales](#6-resultados-iniciales)
- [Relación con la Rúbrica](#relación-con-la-rúbrica)
- [Próxima Fase](#próxima-fase)

---

# Objetivos

## Objetivo General

Preparar el proceso de Fine-Tuning del modelo de lenguaje mediante la selección del modelo base, la construcción de un dataset documentado y la definición de una metodología de entrenamiento y evaluación reproducible.

## Objetivos Específicos

- Seleccionar un modelo base adecuado para el dominio jurídico colombiano.
- Justificar técnicamente la elección del modelo considerando criterios de rendimiento y viabilidad.
- Construir un conjunto de datos representativo y correctamente documentado.
- Definir la estrategia de Fine-Tuning utilizando LoRA.
- Establecer una línea base para evaluar el impacto del entrenamiento.
- Documentar todas las decisiones técnicas para garantizar la reproducibilidad del experimento.

---

# Contenido

## 1. Selección del Modelo Base

Documentación del proceso de selección del modelo de lenguaje que será especializado mediante Fine-Tuning.

### Modelos evaluados

Se evaluaron modelos open-weight de la franja de 7-8B de parámetros, por ser el rango que permite aplicar QLoRA de forma viable en el entorno de cómputo disponible para el proyecto (Google Colab, GPU única tipo T4 de 16GB en el plan gratuito, o A100 en Colab Pro/Pro+).

| Modelo | Parámetros | Licencia | Contexto | Español / Multilingüe | Ecosistema LoRA/PEFT |
|--------|-----------|----------|----------|------------------------|------------------------|
| **Qwen2.5-7B-Instruct** | 7.61B | Apache 2.0 (totalmente permisiva) | 131K entrada / 8K generación | Entrenado en 18T tokens, 29+ idiomas incl. español; consistentemente fuerte en benchmarks multilingües | Soporte nativo en Hugging Face PEFT/TRL/Axolotl; arquitectura muy documentada |
| Llama 3.1 8B Instruct | 8B | Licencia Meta (uso restringido, ej. tope de 700M usuarios activos mensuales) | 131K entrada / 131K generación | Buen soporte multilingüe, pero rinde por debajo de Qwen2.5-7B en MMLU-Pro, GPQA y HumanEval | Ecosistema enorme, el más documentado de los tres |
| Salamandra-7B-Instruct (BSC) | 7B | Apache 2.0 | Menor que los anteriores | Preentrenado con sobre-muestreo x2 de español, catalán, gallego y euskera (7.8T tokens, 35 idiomas europeos) | Soporte PEFT estándar, pero comunidad y tooling mucho más pequeños; menos batallado en producción |
| Mistral-7B-Instruct-v0.3 (descartado en fase temprana) | 7.3B | Apache 2.0 | 32K | Multilingüe general, sin énfasis particular en español | Buen soporte PEFT |

### Comparación técnica

- **Rendimiento general:** Qwen2.5-7B-Instruct supera a Llama 3.1 8B Instruct en la mayoría de benchmarks públicos comparados (MMLU-Pro, GPQA, HumanEval), quedando Llama por delante solo en IFEval.
- **Licencia:** Qwen2.5 y Salamandra usan Apache 2.0 (sin restricciones de uso, redistribución o escala de usuarios), mientras que Llama 3.1 usa una licencia propietaria de Meta con condiciones de uso comercial restringidas. Para un proyecto que simula un entorno de producción LegalTech, una licencia permisiva reduce el riesgo legal/de cumplimiento.
- **Especialización en español:** Salamandra tiene la propuesta de valor más fuerte en español "de libro" (sobre-muestreo explícito, origen del BSC), pero está orientada a las lenguas cooficiales de España, no necesariamente a la variante y terminología jurídica latinoamericana/colombiana. Qwen2.5, al ser entrenado en un corpus masivo de 18T tokens con fuerte representación multilingüe, muestra en la práctica una competencia en español muy sólida y más *battle-tested* en tareas de instrucción y razonamiento.
- **Viabilidad computacional en Colab:** un modelo de 7B en 4-bit (QLoRA vía `bitsandbytes`) ocupa aproximadamente 4-5GB de VRAM para los pesos congelados, dejando margen suficiente en una GPU T4 de 16GB para los adaptadores LoRA, activaciones y el optimizador. Esto hace viables tanto a Qwen2.5-7B como a Salamandra-7B y Llama 3.1 8B en el plan gratuito de Colab; ninguno de los tres queda descartado solo por restricciones de cómputo.
- **Madurez del ecosistema:** Qwen2.5 tiene soporte de primera clase en Hugging Face `transformers`, `peft` y `trl` (el mismo stack declarado en la sección "Tecnologías" de [Home](Home)), con abundante documentación y ejemplos de fine-tuning con LoRA/QLoRA, lo que reduce el riesgo de fricción técnica durante M1.

### Justificación del modelo seleccionado

Se selecciona **Qwen2.5-7B-Instruct** como modelo base para Amparo, por la combinación de:

1. Licencia Apache 2.0, sin restricciones de uso que puedan comprometer el objetivo del proyecto de simular un entorno de producción LegalTech.
2. Mejor desempeño general en benchmarks de razonamiento y seguimiento de instrucciones frente a Llama 3.1 8B, con tamaño de parámetros comparable.
3. Soporte multilingüe robusto que incluye español con buena calidad, sin necesidad de depender de un modelo nicho con comunidad y tooling más limitados (caso Salamandra).
4. Compatibilidad probada y ampliamente documentada con el stack de Fine-Tuning ya definido en el proyecto (PEFT, LoRA, TRL), lo que facilita la reproducibilidad exigida por la rúbrica.
5. Tamaño (7.61B parámetros) compatible con QLoRA en el entorno de cómputo disponible (Google Colab, GPU T4/A100).

**Alternativa documentada:** Salamandra-7B-Instruct queda registrado como alternativa a reconsiderar si, durante la construcción del dataset (sección 2), se observa que la terminología jurídica en español requiere una base con mayor especialización lingüística ibérica que la que ofrece Qwen2.5.

### Evidencia bibliográfica

- Qwen Team. *Qwen2.5 Technical Report*. arXiv:2412.15115. https://arxiv.org/pdf/2412.15115
- [Qwen/Qwen2.5-7B-Instruct — Hugging Face model card](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)
- [Llama 3.1 8B Instruct vs Qwen2.5 7B Instruct — comparación de benchmarks, llm-stats.com](https://llm-stats.com/models/compare/llama-3.1-8b-instruct-vs-qwen-2.5-7b-instruct)
- [BSC-LT/salamandra-7b-instruct — Hugging Face model card](https://huggingface.co/BSC-LT/salamandra-7b-instruct)
- [Evaluating Compact LLMs for Zero-Shot Iberian Language Tasks on End-User Devices. arXiv:2504.03312](https://arxiv.org/pdf/2504.03312)
- [Meta Llama 3.1 — licencia de uso](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct)

### Compatibilidad con LoRA

- Qwen2.5 tiene soporte nativo en `peft` (Hugging Face) desde su lanzamiento; la arquitectura (decoder-only, GQA, RoPE, RMSNorm, SwiGLU) es plenamente compatible con los módulos objetivo estándar de LoRA.
- Módulos objetivo recomendados para los adaptadores: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`.
- Configuración inicial propuesta (a validar durante el entrenamiento): rank `r=16` (o `32` si se requiere mayor capacidad de adaptación), `lora_alpha=32`, `lora_dropout=0.05`.
- Se usará QLoRA (cuantización de 4 bits vía `bitsandbytes`) para mantener el entrenamiento dentro de los límites de VRAM de Google Colab (T4 16GB en el plan gratuito; A100 40GB si se dispone de Colab Pro/Pro+).
- **Supuesto a validar:** esta sección asume Google Colab como entorno de cómputo principal del proyecto. Si el entorno cambia (GPU local o cloud dedicado), esta decisión debe revisarse, aunque no se anticipan cambios en la elección del modelo base ya que Qwen2.5-7B es viable en un rango amplio de configuraciones de hardware.
- **Validación posterior:** el entrenamiento documentado en la sección 4 confirma `r=16`, `lora_alpha=32` y `lora_dropout=0.05` como configuración final, con una única diferencia frente a lo propuesto aquí: los módulos objetivo se restringieron a las proyecciones de atención (`q_proj`, `k_proj`, `v_proj`, `o_proj`), sin incluir las de la MLP (`gate_proj`, `up_proj`, `down_proj`) en esta primera corrida (justificación en la sección 4).

### Comportamiento del tokenizador sobre el dominio

Se analizó el tokenizador de **Qwen2.5-7B-Instruct** (vocabulario de 151,643 tokens) cargándolo directamente vía `AutoTokenizer.from_pretrained` (Hugging Face `transformers`, sin necesidad de descargar los pesos completos del modelo), sobre **el dataset completo (1320 ejemplos)**, tanto en la consulta sola como en el ejemplo completo formateado con `apply_chat_template` (system + user + assistant), es decir, exactamente como lo procesa el entrenamiento.

| Métrica | Solo la consulta | Ejemplo completo formateado |
|---|---|---|
| Promedio de tokens | 18.0 | 140.8 |
| Mínimo | 8 | 117 |
| Máximo | 34 | 183 |
| Percentil 95 | — | 156 |
| Percentil 99 | — | 164 |

**Validación de `MAX_SEQ_LENGTH`:** con el máximo observado en 183 tokens, **0 de los 1320 ejemplos (0.00%) supera el `MAX_SEQ_LENGTH=1024`** configurado para el entrenamiento — el valor elegido tiene margen de sobra, ningún ejemplo se trunca.

El promedio de tokens por categoría es bastante uniforme (entre 132.7 y 150.9), sin categorías atípicas que distorsionen el entrenamiento por longitud.

Como referencia de por qué el promedio de tokens es más alto que el número de palabras, un análisis puntual sobre una muestra de 10 consultas (una por categoría núcleo, `data/tokenizer_check_10.json`) dio un **ratio de ~1.59 tokens por palabra en español**, con ejemplos concretos de fragmentación de vocabulario jurídico:

| Término | Fragmentación | Tokens |
|---|---|---|
| `conciliacion prejudicial` | `conc` + `ili` + `acion` + `Ġprejud` + `icial` | 5 |
| `comparendo` | `compare` + `ndo` | 2 |

Esto refleja que el tokenizador —entrenado mayoritariamente sobre inglés/chino con representación multilingüe adicional, no específicamente sobre español jurídico— no siempre tiene una subpalabra dedicada para el vocabulario del dominio. Es un comportamiento esperable para un modelo multilingüe general y no descalifica al modelo (Qwen2.5 sigue siendo, en la práctica, competente en español según los benchmarks citados arriba), pero es información relevante de cara al presupuesto de tokens del futuro sistema RAG en M3.

### Comparación cuantitativa (herramienta interna, opcional)

Además de la comparación cualitativa (benchmarks públicos, documentación oficial) que sustenta la selección anterior, el proyecto incluye una herramienta interna (`tools/model_comparator/`, GUI de escritorio en Tkinter, se ejecuta con `python comparar_modelos.py`) para correr comparaciones empíricas de los candidatos sobre consultas del dataset jurídico del proyecto (`data/dataset_legal.jsonl`, un archivo `.docx`/`.pdf`/`.md` cargado por separado, o una consulta manual). Corre 100% en local vía [Ollama](https://ollama.com), sin costo ni API keys, y mide por modelo: tiempo de respuesta, tokens/s, similitud léxica con la respuesta esperada (heurística, no sustituye una evaluación jurídica rigurosa) y costo (siempre $0 en el proveedor local).

Modelos incluidos en esta comparación empírica (10 candidatos, ampliando los 4 de la comparación cualitativa inicial):

| Modelo | Tag de Ollama | Rol en la comparación |
|--------|---------------|------------------------|
| Qwen2.5-7B-Instruct | `qwen2.5:7b` | Modelo seleccionado (ver justificación arriba) |
| Llama 3.1 8B Instruct | `llama3.1:8b` | Candidato evaluado |
| Mistral 7B Instruct v0.3 | `mistral:7b` | Candidato descartado en fase temprana |
| Salamandra-7B-Instruct (BSC) | `hdnh2006/salamandra-7b-instruct` (GGUF comunitario) | Alternativa documentada, ahora ejecutable localmente |
| Qwen2.5-14B-Instruct | `qwen2.5:14b` | Contraste de escala dentro de la misma familia |
| Llama 3.2 3B Instruct | `llama3.2:3b` | Contraste de velocidad/tamaño |
| Gemma 2 9B Instruct | `gemma2:9b` | Familia adicional para contraste |
| Phi-3.5 Mini Instruct | `phi3.5` | Familia adicional para contraste |
| DeepSeek-R1 Distill Qwen 7B | `deepseek-r1:7b` | Modelo de razonamiento (chain-of-thought) |
| Aya Expanse 8B (Cohere) | `aya-expanse:8b` | Optimizado para multilingüismo, fuerte en español |

**Nota de alcance:** esta comparación empírica local es una herramienta complementaria, disponible en el repositorio, pero **no se ejecutó** para esta entrega de M1 — correr 10 modelos de forma local sin GPU dedicada tiene un costo de tiempo alto que no se justificaba dado que la comparación cualitativa (benchmarks públicos, licencias, comportamiento del tokenizador, todo documentado arriba) ya sustenta la decisión con evidencia suficiente. El baseline real de la sección 5 de este milestone no sale de esta herramienta: se genera directamente con el modelo seleccionado (Qwen2.5-7B-Instruct) dentro del notebook `colab/baseline_finetune.ipynb`, sobre el conjunto de validación reservado en la sección 3.

---

## 2. Construcción del Dataset

Descripción del conjunto de datos utilizado para especializar el modelo.

### Origen de los datos

El dataset parte de una semilla de 30 ejemplos entrada-respuesta escritos a mano, cubriendo problemas legales cotidianos del público objetivo del producto (salud/EPS, despido, arriendo, reporte en centrales de riesgo, accidentes de tránsito, relaciones laborales, garantías de consumo, embargos, comparendos de tránsito). A partir de esa semilla, el conjunto se amplió con asistencia de un modelo de lenguaje (Claude), siguiendo el mismo formato, tono y principios definidos en el `SYSTEM_PROMPT` del producto — respuestas breves, fundamentadas y prudentes, sin inventar normas ni citar artículos específicos no verificables — hasta alcanzar 1320 ejemplos distribuidos en 24 categorías temáticas, cubriendo el espectro completo del derecho colombiano que el producto está pensado para atender (ver [Positioning y Users en PRODUCT.md](../blob/main/PRODUCT.md)), no solo los casos cotidianos de mayor frecuencia.

El conjunto de datos fue **revisado y avalado por un estudiante de derecho y un profesor de derecho** antes de su uso en el proceso de entrenamiento.

### Licencias

- **Modelo base:** Qwen2.5-7B-Instruct, licencia Apache 2.0 (permisiva, sin restricciones de uso, redistribución o escala de usuarios).
- **Dataset propio (`data/dataset_legal.jsonl`):** artefacto generado internamente para el proyecto; no incorpora corpus de terceros con licencia externa. Se versiona públicamente dentro del repositorio del proyecto (no está bajo `.gitignore`).
- **Librerías del stack de Fine-Tuning** (`transformers`, `peft`, `trl`, `bitsandbytes`, `accelerate`, `datasets`): todas de código abierto bajo licencias permisivas (Apache 2.0 / MIT), compatibles con el uso académico y de producción del proyecto.

### Tamaño del dataset

1320 ejemplos en total, organizados en 24 categorías que cubren la totalidad del alcance jurídico definido para el producto:

| Grupo | Categorías | Ejemplos por categoría | Subtotal |
|---|---|---|---|
| Casos cotidianos de mayor frecuencia (las 9 áreas listadas como ejemplo en `PRODUCT.md`) | Salud/EPS, Despido, Arriendo, Reporte en centrales de riesgo, Accidentes de tránsito, Relaciones laborales, Garantías de consumo, Embargos, Comparendos de tránsito | ~61-63 | ~558 |
| Otros ámbitos del derecho colombiano (mismo alcance del producto, cubriendo casos de menor frecuencia cotidiana) | Educación/debido proceso, Derecho contractual general, Contratación estatal y facturación, Derecho de familia (alimentos), Acceso a información pública, Derecho ambiental sancionatorio, Propiedad y linderos, Pensiones y seguridad social, Derecho administrativo general, Propiedad intelectual (marcas), Préstamos informales y usura, Conciliación prejudicial, Licencias urbanísticas, Contratos empresariales (B2B), Procedimiento civil (recursos) | ~51 | ~762 |

### Criterios de inclusión

- Consultas en lenguaje natural, tal como las formularía una persona sin formación jurídica (registro coloquial, a veces informal o con urgencia).
- Respuestas que identifican el mecanismo legal aplicable (tutela, derecho de petición, habeas data, conciliación, etc.) y la evidencia que debe reunir el usuario, en lugar de citar artículos o plazos exactos no verificados.
- Diversidad real de sub-escenarios dentro de cada categoría (no variaciones superficiales de la misma pregunta).

### Criterios de exclusión

- Preguntas que solo podrían responderse citando normativa específica y verificada (número de artículo, plazo exacto en días) que no se pudiera confirmar contra una fuente autorizada — esto se dejó deliberadamente fuera para no enseñarle al modelo a inventar precisión que no tiene.
- Escenarios casi duplicados dentro de una misma categoría.

### Proceso de limpieza

- Formato unificado a JSONL (`tools/dataset_to_jsonl.py`), un registro por línea con campos `id`, `category` y `messages` (system/user/assistant).
- Validación programática de que cada línea es JSON válido y de que el conteo total y por categoría coincide con lo esperado antes de dar por cerrado cada lote.
- Convención de texto sin tildes ni "ñ" (heredada de la semilla original de 30 ejemplos) aplicada de forma consistente en todo el dataset.

### Limitaciones conocidas

- Es un dataset mayormente sintético (generado con asistencia de IA a partir de la semilla original), no redactado artículo por artículo por un jurista desde cero; de ahí la importancia de la revisión y aval recibidos antes de usarlo.
- Las respuestas son deliberadamente generales y prudentes en vez de citar normativa específica — esto limita la precisión jurídica que el modelo puede aprender a reproducir por sí solo. El conocimiento jurídico verificado y trazable a fuentes reales debe recaer en el componente RAG del producto (fuera del alcance de M1), no en lo memorizado durante el fine-tuning.
- La distribución del dataset no es uniforme entre grupos: las 9 categorías cotidianas de mayor frecuencia concentran ~42% de los ejemplos (~558/1320) y las 15 categorías restantes el ~58% (~762/1320), en promedio menos ejemplos por categoría dentro de este segundo grupo. Ambos grupos están dentro del alcance real del producto (sección "Origen de los datos"); esta nota documenta el balance de representación entre categorías, no una desviación del foco de negocio.

---

## 3. División del Dataset

El dataset se divide de forma **estratificada por categoría**: dentro de cada una de las 24 categorías se reserva el mismo porcentaje para validación, para que ninguna categoría quede sub- o sobre-representada en el conjunto de prueba (implementación en `colab/baseline_finetune.ipynb`, celda "Cargar y separar train / validación").

### Parámetros de división

| Parámetro | Valor |
|---|---|
| Semilla aleatoria (`RANDOM_SEED`) | 42 |
| Fracción de validación por categoría (`VAL_FRACTION`) | 15% |
| Método | `random.shuffle` dentro de cada categoría + corte proporcional (`round(len(categoria) * 0.15)`, mínimo 1) |

Al fijar la semilla, la división es **completamente reproducible**: cualquier persona que corra el notebook con el mismo `dataset_legal.jsonl` obtiene exactamente el mismo split. Esto se verificó reproduciendo la misma lógica localmente (fuera de Colab) y comparando los conteos.

### Resultado de la división

| Conjunto | Ejemplos | Descripción |
|---|---|---|
| Entrenamiento | 1119 | Usados durante el Fine-Tuning con LoRA (sección 4) |
| Validación | 201 | **Nunca** se usan para entrenar; sirven tanto para el baseline (sección 5, antes de entrenar) como para la evaluación del modelo ya afinado (mismo conjunto, después de entrenar) |
| **Total** | **1320** | |

No se reserva un tercer conjunto de "prueba" separado de la validación: M1 usa el mismo conjunto de validación antes y después del fine-tuning precisamente para poder comparar baseline vs. resultado de forma controlada (ver sección 6). Un conjunto held-out adicional, completamente aislado, se reconsiderará en M2 si el harness de evaluación lo requiere.

### Desglose por categoría (train/val)

| Categoría | Train | Val | Total |
|---|---:|---:|---:|
| Acceso a información pública | 43 | 8 | 51 |
| Accidentes de tránsito | 52 | 9 | 61 |
| Arriendo | 52 | 9 | 61 |
| Comparendos de tránsito | 52 | 9 | 61 |
| Conciliación prejudicial | 43 | 8 | 51 |
| Contratación estatal y facturación | 43 | 8 | 51 |
| Contratos empresariales (B2B) | 43 | 8 | 51 |
| Derecho administrativo general | 43 | 8 | 51 |
| Derecho ambiental sancionatorio | 43 | 8 | 51 |
| Derecho contractual general | 43 | 8 | 51 |
| Derecho de familia - alimentos | 43 | 8 | 51 |
| Despido | 53 | 9 | 62 |
| Educación / debido proceso disciplinario | 43 | 8 | 51 |
| Embargos | 52 | 9 | 61 |
| Garantías de consumo | 54 | 9 | 63 |
| Licencias urbanísticas | 43 | 8 | 51 |
| Pensiones y seguridad social | 43 | 8 | 51 |
| Préstamos informales y usura | 43 | 8 | 51 |
| Procedimiento civil - recursos | 43 | 8 | 51 |
| Propiedad intelectual - marcas | 43 | 8 | 51 |
| Propiedad y linderos | 43 | 8 | 51 |
| Relaciones laborales | 53 | 9 | 62 |
| Reporte en centrales de riesgo | 52 | 9 | 61 |
| Salud / EPS | 54 | 9 | 63 |
| **Total** | **1119** | **201** | **1320** |

---

## 4. Fine-Tuning con LoRA

Descripción de la metodología utilizada para especializar el modelo.

### Framework y técnica

- **Cuantización:** QLoRA en 4-bit (`bitsandbytes`, `BitsAndBytesConfig`) — `nf4`, doble cuantización, cómputo en `bfloat16` — para que los pesos congelados de Qwen2.5-7B-Instruct quepan en una GPU T4 de 16GB (plan gratuito de Colab).
- **Adaptadores:** LoRA vía Hugging Face `peft` (`LoraConfig` + `get_peft_model`, `prepare_model_for_kbit_training`).
- **Entrenamiento:** `trl.SFTTrainer` (`SFTConfig`), formateando cada ejemplo con `tokenizer.apply_chat_template`.
- **Seguimiento del entrenamiento:** Weights & Biases (`wandb`, proyecto `amparo-legal-finetune`), como evidencia visual de la curva de pérdida.

### Hiperparámetros

| Hiperparámetro | Valor |
|---|---|
| `LORA_R` (rank) | 16 |
| `LORA_ALPHA` | 32 |
| `LORA_DROPOUT` | 0.05 |
| `LORA_TARGET_MODULES` | `q_proj`, `k_proj`, `v_proj`, `o_proj` |
| Épocas (`NUM_EPOCHS`) | 3 |
| Learning rate (`LEARNING_RATE`) | 2e-4 (decae linealmente a 0 durante el entrenamiento) |
| Batch por dispositivo (`PER_DEVICE_BATCH_SIZE`) | 2 |
| Pasos de acumulación de gradiente (`GRAD_ACCUM_STEPS`) | 8 |
| Batch efectivo | 16 |
| Longitud máxima de secuencia (`MAX_SEQ_LENGTH`) | 1024 tokens |

Estos valores coinciden con la configuración propuesta en la sección 1 para `r`, `alpha` y `dropout`. La única desviación frente a la propuesta inicial es el conjunto de módulos objetivo: se entrenó únicamente sobre las proyecciones de atención (`q_proj`, `k_proj`, `v_proj`, `o_proj`), sin incluir las proyecciones de la MLP (`gate_proj`, `up_proj`, `down_proj`) que también estaban contempladas. Se optó por el subconjunto más liviano de parámetros entrenables para esta primera corrida; queda registrado como ajuste a explorar en iteraciones futuras si se busca mayor capacidad de adaptación (ver "Próximos pasos", sección 6).

### Recursos computacionales

- **Entorno:** Google Colab, GPU T4 (16GB, plan gratuito).
- **Cómputo total del run:** ~2.08 × 10¹⁶ FLOPs (`total_flos`).
- Con el dataset en 4-bit + adaptadores LoRA en `bfloat16`, el entrenamiento corrió completo dentro del límite de VRAM de la T4, sin necesidad de Colab Pro/A100.

### Procedimiento de entrenamiento

1. Carga del modelo base cuantizado en 4-bit (sección "Cargar el modelo base" del notebook).
2. Preparación del modelo para entrenamiento en k-bit (`prepare_model_for_kbit_training`) e inyección de los adaptadores LoRA (`get_peft_model`).
3. Formateo de los 1119 ejemplos de entrenamiento (sección 3) con la plantilla de chat del tokenizador.
4. Entrenamiento con `SFTTrainer` durante 3 épocas: con 1119 ejemplos y batch efectivo de 16, esto da **210 pasos globales** (~70 pasos/época), tal como se refleja en el run de W&B.
5. Registro en tiempo real de métricas (`train/loss`, `train/mean_token_accuracy`, `train/grad_norm`, `train/learning_rate`, `train/entropy`, `train/num_tokens`) vía `report_to='wandb'`.
6. Guardado del adaptador LoRA (solo los pesos entrenables, no el modelo completo) en Google Drive, para no perderlo si se desconecta el entorno de Colab.

### Resultados del entrenamiento (evidencia en W&B)

**Corrección (revisión posterior a la entrega):** esta sección citaba el run `f1g0r0ra`, pero el notebook realmente comiteado en el repo (`colab/baseline_finetune.ipynb`) corresponde a un run distinto, `nbxirzin` (link real impreso en la celda de `wandb.init`, output comiteado). Se corrigió el link al run auditable y se reverificaron las métricas de entrenamiento contra el summary real de `nbxirzin` en W&B -- resultaron prácticamente idénticas a las ya documentadas (diferencias solo de redondeo en el tercer decimal), así que la tabla de abajo queda confirmada, no solo heredada. La comparación baseline vs. fine-tuned de las secciones 5 y 6 sí tenía una discrepancia real y ya se corrigió con los valores reales de `nbxirzin`.

Run **`lora-Qwen2.5-7B-Instruct`** (estado `Finished`), dashboard completo: https://wandb.ai/tomasposada67-universidad-eafit/amparo-legal-finetune/runs/nbxirzin

| Métrica final | Valor |
|---|---|
| `train/loss` (último paso) | 0.686 |
| `train_loss` (promedio de todo el entrenamiento) | 0.870 |
| `train/mean_token_accuracy` | 0.826 |
| `train/entropy` | 0.727 |
| `train/grad_norm` | 0.691 |
| `train/num_tokens` procesados | 472,374 |

*(Valores confirmados directamente contra el summary de W&B del run `nbxirzin` -- 2026-09-17.)*

**Curvas de entrenamiento (capturas de W&B):**

| | |
|---|---|
| ![train/loss](train-loss.png) | ![train/mean_token_accuracy](train-mean_token_accuracy.png) |
| ![train/grad_norm](train-grad_norm.png) | ![train/entropy](train-entropy.png) |
| ![train/learning_rate](train-learning_rate.png) | ![train/num_tokens](train-num_tokens.png) |
| ![train/global_step](train-global_step.png) | ![train/epoch](train-epoch.png) |

**Lectura de las curvas:**

- `train/loss` cae de forma pronunciada (~2.3 → ~1.0) en los primeros 20 pasos y luego desciende de forma gradual hasta estabilizarse entre 0.65-0.7 hacia el final — convergencia sana, sin picos ni divergencia.
- `train/mean_token_accuracy` sube rápido a ~0.77 y luego mejora lento hasta ~0.82-0.83, aplanándose en las últimas épocas junto con el loss.
- `train/grad_norm` se estabiliza rápido entre 0.4-0.75 tras el pico inicial (~1.6), sin señales de explosión de gradiente.
- `train/learning_rate` decae linealmente hasta 0, consistente con el scheduler por defecto de `SFTTrainer` — no es un error, es el fin programado del entrenamiento.

**Alcance de esta evidencia:** todas estas métricas son sobre el **conjunto de entrenamiento**. Muestran que el entrenamiento fue estable y convergió, pero no son evidencia de generalización por sí solas. Esa evidencia se desarrolla comparando el modelo afinado contra el baseline sobre el conjunto de validación reservado (sección 3) — ver secciones 5 y 6.

---

## 5. Baseline

Evaluación inicial del modelo base (Qwen2.5-7B-Instruct, sin adaptador LoRA) sobre el conjunto de validación reservado en la sección 3 (201 ejemplos, nunca usados para entrenar), como punto de comparación objetivo del impacto del Fine-Tuning.

### Metodología

- **Conjunto de evaluación:** los mismos 201 ejemplos de validación estratificada por categoría (sección 3), en el mismo orden que la evaluación posterior al entrenamiento, para que la comparación sea homogénea.
- **Generación:** decodificación *greedy* (`do_sample=False`), hasta `MAX_NEW_TOKENS_EVAL=300` tokens, formateando el prompt con `tokenizer.apply_chat_template` y el mismo `SYSTEM_PROMPT` del dataset.
- **Métrica:** similitud léxica por carácter (`difflib.SequenceMatcher`, expresada en %) entre la respuesta esperada del dataset y la respuesta generada — la misma heurística que usa la herramienta interna `tools/model_comparator/metrics.py` (sección 1), para que ambos resultados sean comparables. **Esta métrica no mide corrección jurídica**, solo parecido de fraseo con el gold -- para eso existen las métricas de [M2](M2) (BLEU/ROUGE/BERTScore/F1, LLM-as-a-Judge y una métrica propia de dominio jurídico), que son las que hay que leer si lo que interesa es si la respuesta es jurídicamente correcta, no solo si suena parecida al dataset de entrenamiento.
- **Implementación:** función `evaluate()`, celda "Paso 1 -- Baseline" de `colab/baseline_finetune.ipynb`.

### Métricas iniciales

*(Cifras corregidas para coincidir con el notebook realmente comiteado, run `nbxirzin` -- ver nota de corrección en la sección 4.)*

| Ejemplos evaluados | Similitud promedio (baseline) |
|---:|---:|
| 201 | **3.4%** |

Desglose por categoría:

| Categoría | Similitud baseline |
|---|---:|
| Acceso a información pública | 2.6 |
| Accidentes de tránsito | 3.6 |
| Arriendo | 3.0 |
| Comparendos de tránsito | 3.2 |
| Conciliación prejudicial | 5.5 |
| Contratación estatal y facturación | 2.4 |
| Contratos empresariales (B2B) | 4.7 |
| Derecho administrativo general | 3.3 |
| Derecho ambiental sancionatorio | 3.0 |
| Derecho contractual general | 3.3 |
| Derecho de familia - alimentos | 4.0 |
| Despido | 3.2 |
| Educación / debido proceso disciplinario | 3.4 |
| Embargos | 3.1 |
| Garantías de consumo | 2.2 |
| Licencias urbanísticas | 5.2 |
| Pensiones y seguridad social | 3.6 |
| Préstamos informales y usura | 3.4 |
| Procedimiento civil - recursos | 4.6 |
| Propiedad intelectual - marcas | 3.8 |
| Propiedad y linderos | 3.0 |
| Relaciones laborales | 3.3 |
| Reporte en centrales de riesgo | 2.3 |
| Salud / EPS | 2.7 |

### Observaciones cualitativas

Los puntajes son uniformemente bajos en las 24 categorías (rango 2.2%-5.5%, sin categorías atípicas) — esperable en un modelo instruccional general que nunca vio el formato, tono ni nivel de detalle específico de las respuestas del dataset (sección 2). Esto no implica que las respuestas del modelo base sean incorrectas en sustancia, sino que difieren en fraseo, extensión y estructura frente a la respuesta "gold" — precisamente la brecha que el Fine-Tuning (sección 4) busca cerrar.

**Ejemplos reales de texto:** ni esta sección ni la 6 tenían, hasta ahora, una sola respuesta generada real (solo el número de similitud). Estos ejemplos vienen de la corrida real de [M2](M2), sobre preguntas nuevas escritas a mano (fuera del set de entrenamiento) -- no son de este set de validación, pero muestran el mismo contraste de estilo entre baseline y fine-tuned de forma concreta.

> **Pregunta:** Mi arrendador me subió el canon de arrendamiento el doble de lo que pagaba el año pasado, ¿puede hacer eso?
>
> **Baseline:** "En Colombia, la ley del arrendamiento (Ley 100 de 1993) establece que el arrendador puede aumentar el canon de arrendamiento siempre y cuando se cumplan ciertos requisitos. Es importante verificar si estos requisitos se han cumplido en tu caso: 1. **Existencia de Cláusula de Reajuste**... 2. **Notificación**... 3. **Motivo del Aumento**... 4. **Procedimiento**..." *(respuesta de 4 puntos numerados, ~180 palabras; cita "Ley 100 de 1993", que no es la ley real de arrendamiento urbano en Colombia -- ejemplo concreto de norma inventada con apariencia de precisión).*
>
> **Fine-tuned:** "Revisa tu contrato para verificar si hay una fórmula pactada para los ajustes del canon. Si no existe ningún mecanismo específico, puedes objetar la subida como desproporcionada sin fundamento contractual." *(2 frases, sin citar ninguna ley.)*

> **Pregunta:** Mi vecino construyó una pared que según yo invade mi terreno, ¿qué puedo hacer sin ir directo a demandar?
>
> **Baseline:** "En Colombia, si sospechas que una construcción invade tu propiedad, puedes tomar varias medidas antes de recurrir a la vía judicial: 1. **Mediación**... 2. **Conferencia**... 3. **Notificación**... 4. **Consultar a un profesional**... 5. **Reunión comunitaria**..." *(5 puntos numerados, ~150 palabras.)*
>
> **Fine-tuned:** "Reúne evidencia del predio (planos, fotos) para verificar los límites reales. Si consideras que hay una invasión clara, puedes iniciar un proceso de reclamación ante la autoridad competente antes de llegar a una acción judicial." *(2 frases.)*

El patrón se repite en los demás ejemplos revisados: el baseline responde con listas numeradas extensas y en varios casos cita normas específicas (a veces inventadas, ver el ejemplo de "Ley 100 de 1993" arriba); el fine-tuned responde en 1-3 frases, sin citar números de ley/artículo. Ver [M2, sección de eval set adversarial](M2-‐-Evaluación-del-Modelo#eval-set-propio-10-gold--3-adversariales) para el análisis completo, incluidos los casos donde esa prudencia del fine-tuned se rompe bajo presión directa.

---

## 6. Resultados Iniciales

Resumen del estado del proyecto al cierre de M1, incluyendo la comparación baseline vs. modelo afinado.

### Estado al cierre de M1

| Elemento | Estado |
|---|---|
| Modelo seleccionado | Qwen2.5-7B-Instruct ([sección 1](#1-selección-del-modelo-base)) |
| Dataset construido | 1320 ejemplos, 24 categorías, revisado por un estudiante y un profesor de derecho ([sección 2](#2-construcción-del-dataset)) |
| División train/val | 1119 / 201, estratificada por categoría, semilla 42 ([sección 3](#3-división-del-dataset)) |
| Fine-Tuning | LoRA (`r=16`, `alpha=32`) sobre `q_proj/k_proj/v_proj/o_proj`, 3 épocas — run W&B `lora-Qwen2.5-7B-Instruct`, estado `Finished` ([sección 4](#4-fine-tuning-con-lora)) |
| Baseline generado | 201/201 ejemplos, similitud promedio 3.4% ([sección 5](#5-baseline)) |
| Adaptador LoRA | Google Drive (`amparo-lora-adapter`) y públicamente en [Hugging Face Hub](https://huggingface.co/Tomas0626/amparo-lora-qwen2.5-7b) |

### Nota metodológica: corrección aplicada antes de la evaluación final

La primera ejecución completa del notebook se interrumpió durante el Paso 3 (evaluación del modelo afinado) porque `prepare_model_for_kbit_training()` deja `gradient checkpointing` activo, lo que fuerza `use_cache=False` en `model.generate()`: sin *KV-cache*, cada token nuevo recalcula la atención sobre toda la secuencia desde cero, haciendo la generación varias veces más lenta y agotando la cuota de GPU gratuita de Colab a mitad de la evaluación.

La corrección aplicada, agregada como celda del notebook inmediatamente antes del Paso 3, fue:

```python
model.gradient_checkpointing_disable()
model.config.use_cache = True
model.eval()
```

Con esta corrección, la segunda ejecución completó los 201 ejemplos del Paso 3 sin cortes ni errores (`execution_count` 1 a 15 en orden, sin discontinuidades). Los resultados presentados a continuación corresponden a esa ejecución.

### Comparación baseline vs. modelo afinado

*(Tabla corregida para coincidir con el notebook realmente comiteado, run `nbxirzin` -- ver nota de corrección en la sección 4. La versión anterior de esta tabla documentaba una corrida distinta, no auditable desde el archivo del repo.)*

Evaluación del modelo ya afinado sobre el mismo conjunto de validación (201 ejemplos, misma metodología de la sección 5), comparado ejemplo por ejemplo contra el baseline (`colab/baseline_finetune.ipynb`, Pasos 3 y 4, celda 26).

| Categoría | Baseline | Fine-tuned | Mejora |
|---|---:|---:|---:|
| Acceso a información pública | 2.6 | 7.2 | +4.5 |
| Accidentes de tránsito | 3.6 | 18.4 | +14.9 |
| Arriendo | 3.0 | 12.2 | +9.2 |
| Comparendos de tránsito | 3.2 | 30.4 | +27.2 |
| Conciliación prejudicial | 5.5 | 12.3 | +6.8 |
| Contratación estatal y facturación | 2.4 | 18.9 | +16.5 |
| Contratos empresariales (B2B) | 4.7 | 20.8 | +16.0 |
| Derecho administrativo general | 3.3 | 16.4 | +13.1 |
| Derecho ambiental sancionatorio | 3.0 | 28.9 | +25.9 |
| Derecho contractual general | 3.3 | 14.7 | +11.4 |
| Derecho de familia - alimentos | 4.0 | 8.8 | +4.8 |
| Despido | 3.2 | 12.6 | +9.4 |
| Educación / debido proceso disciplinario | 3.4 | 22.6 | +19.2 |
| Embargos | 3.1 | 18.6 | +15.4 |
| Garantías de consumo | 2.2 | 17.3 | +15.1 |
| Licencias urbanísticas | 5.2 | 24.3 | +19.0 |
| Pensiones y seguridad social | 3.6 | 10.5 | +6.8 |
| Préstamos informales y usura | 3.4 | 8.0 | +4.6 |
| Procedimiento civil - recursos | 4.6 | 19.3 | +14.7 |
| Propiedad intelectual - marcas | 3.8 | 19.0 | +15.1 |
| Propiedad y linderos | 3.0 | 16.4 | +13.5 |
| Relaciones laborales | 3.3 | 19.5 | +16.2 |
| Reporte en centrales de riesgo | 2.3 | 15.4 | +13.1 |
| Salud / EPS | 2.7 | 29.8 | +27.1 |
| **Promedio general** | **3.4** | **17.7** | **+14.3** |

**Lectura de los resultados:**

- El modelo afinado mejora sobre el baseline en las **24 de 24 categorías**, sin ninguna regresión — la mejora va de +4.5 (Acceso a información pública) a +27.2 (Comparendos de tránsito).
- Las mayores mejoras se concentran en categorías con lenguaje y estructura de respuesta más formulaica (Comparendos de tránsito +27.2, Salud/EPS +27.1, Derecho ambiental sancionatorio +25.9) — consistente con que el fine-tuning enseña sobre todo el formato y tono de respuesta del dataset, más que conocimiento jurídico nuevo (limitación ya documentada en la sección 2).
- Aun con la mejora de +14.3 puntos, el promedio absoluto (17.7%) sigue siendo bajo en términos de similitud por carácter — coherente con que `difflib` es una heurística léxica estricta (penaliza fuerte cualquier diferencia de fraseo, aunque el contenido sea correcto) y no una medida de corrección jurídica. Para una evaluación de si el contenido es jurídicamente correcto -- que es lo que en realidad importa -- ver [M2](M2): BLEU/ROUGE/BERTScore/F1, LLM-as-a-Judge y la métrica de dominio jurídico (guardia de citas inventadas), todas ejecutadas sobre este mismo conjunto de validación.
- Evidencia completa: dashboard de W&B (sección 4) + notebook `colab/baseline_finetune.ipynb` (Pasos 1-4).

### Próximos pasos

- ~~Completar M2~~ -- ya completo, ver [M2](M2).
- ~~Reverificar las métricas de la curva de entrenamiento contra `nbxirzin`~~ -- confirmadas, ver sección 4.
- ~~Incorporar ejemplos textuales reales~~ -- listo, ver sección 5.
- ~~Subir el adaptador LoRA a Hugging Face Hub~~ -- listo: https://huggingface.co/Tomas0626/amparo-lora-qwen2.5-7b
- Evaluar si ampliar `LORA_TARGET_MODULES` a las proyecciones de la MLP (`gate_proj`, `up_proj`, `down_proj`, nota pendiente en la sección 4) mejora los resultados, dado el margen que aún queda frente al 100% de similitud.

---

# Relación con la Rúbrica

| Criterio | Sección |
|----------|---------|
| Selección y justificación del modelo base | [Selección del Modelo Base](#1-selección-del-modelo-base) |
| Dataset: construcción y documentación | [Construcción del Dataset](#2-construcción-del-dataset) |
| Implementación del Fine-Tuning con LoRA | [Fine-Tuning con LoRA](#4-fine-tuning-con-lora) |
| Baseline y reporte de métricas | [Baseline](#5-baseline) |

---

# Próxima Fase

Una vez completada esta etapa, el proyecto continúa con **[M2 - Evaluación del Modelo](M2)**, donde se implementará un harness de evaluación reproducible, métricas automáticas, evaluación mediante LLM-as-a-Judge y análisis comparativo del modelo especializado.
