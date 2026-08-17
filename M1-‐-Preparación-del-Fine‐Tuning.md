## Introducción

El objetivo de esta primera fase es establecer los fundamentos necesarios para el proceso de especialización del modelo de lenguaje que utilizará **Amparo**. Durante esta etapa se selecciona y justifica el modelo base, se construye y documenta el conjunto de datos, se define la estrategia de Fine-Tuning mediante LoRA y se establece una línea base (Baseline) que permitirá comparar objetivamente el desempeño del modelo antes y después del entrenamiento.

Toda la documentación presentada en esta sección busca garantizar la reproducibilidad del proceso y la trazabilidad de las decisiones técnicas adoptadas durante el desarrollo del proyecto.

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
| Salamandra-7B-Instruct (BSC) | 7B | Apache 2.0 | Menor que los anteriores | Preentrenado con sobre-muestreo x2 de español, catalán, gallego y euskera (7.8T tokens, 35 idiomas europeos) | Soporte PEFT estándar, pero comunidad y tooling mucho más pequeños; menos bataneado en producción |
| Mistral-7B-Instruct-v0.3 (descartado en fase temprana) | 7.3B | Apache 2.0 | 32K | Multilingüe general, sin énfasis particular en español | Buen soporte PEFT |

### Comparación técnica

- **Rendimiento general:** Qwen2.5-7B-Instruct supera a Llama 3.1 8B Instruct en la mayoría de benchmarks públicos comparados (MMLU-Pro, GPQA, HumanEval), quedando Llama por delante solo en IFEval.
- **Licencia:** Qwen2.5 y Salamandra usan Apache 2.0 (sin restricciones de uso, redistribución o escala de usuarios), mientras que Llama 3.1 usa una licencia propietaria de Meta con condiciones de uso comercial restringidas. Para un proyecto que simula un entorno de producción LegalTech, una licencia permisiva reduce el riesgo legal/de cumplimiento.
- **Especialización en español:** Salamandra tiene la propuesta de valor más fuerte en español "de libro" (sobre-muestreo explícito, origen del BSC), pero está orientada a las lenguas cooficiales de España, no necesariamente a la variante y terminología jurídica latinoamericana/colombiana. Qwen2.5, al ser entrenado en un corpus masivo de 18T tokens con fuerte representación multilingüe, muestra en la práctica una competencia en español muy sólida y más *battle-tested* en tareas de instrucción y razonamiento.
- **Viabilidad computacional en Colab:** un modelo de 7B en 4-bit (QLoRA vía `bitsandbytes`) ocupa aproximadamente 4-5GB de VRAM para los pesos congelados, dejando margen suficiente en una GPU T4 de 16GB para los adaptadores LoRA, activaciones y el optimizador. Esto hace viables tanto a Qwen2.5-7B como a Salamandra-7B y Llama 3.1 8B en el plan gratuito de Colab; ninguno de los tres queda descartado solo por restricciones de cómputo.
- **Madurez del ecosistema:** Qwen2.5 tiene soporte de primera clase en Hugging Face `transformers`, `peft` y `trl` (el mismo stack ya declarado en la [Home](Home) de esta wiki), con abundante documentación y ejemplos de fine-tuning con LoRA/QLoRA, lo que reduce el riesgo de fricción técnica durante M1.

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

El dataset parte de una semilla de 30 ejemplos entrada-respuesta escritos a mano, cubriendo problemas legales cotidianos del público objetivo del producto (salud/EPS, despido, arriendo, reporte en centrales de riesgo, accidentes de tránsito, relaciones laborales, garantías de consumo, embargos, comparendos de tránsito). A partir de esa semilla, el conjunto se amplió con asistencia de un modelo de lenguaje (Claude), siguiendo el mismo formato, tono y principios definidos en el `SYSTEM_PROMPT` del producto — respuestas breves, fundamentadas y prudentes, sin inventar normas ni citar artículos específicos no verificables — hasta alcanzar 1320 ejemplos distribuidos en 24 categorías temáticas.

El conjunto de datos fue **revisado y avalado por un estudiante de derecho y un profesor de derecho** antes de su uso en el proceso de entrenamiento.

### Licencias

- **Modelo base:** Qwen2.5-7B-Instruct, licencia Apache 2.0 (permisiva, sin restricciones de uso, redistribución o escala de usuarios).
- **Dataset propio (`data/dataset_legal.jsonl`):** artefacto generado internamente para el proyecto; no incorpora corpus de terceros con licencia externa. Se versiona públicamente dentro del repositorio del proyecto (no está bajo `.gitignore`).
- **Librerías del stack de Fine-Tuning** (`transformers`, `peft`, `trl`, `bitsandbytes`, `accelerate`, `datasets`): todas de código abierto bajo licencias permisivas (Apache 2.0 / MIT), compatibles con el uso académico y de producción del proyecto.

### Tamaño del dataset

1320 ejemplos en total, organizados en 24 categorías:

| Grupo | Categorías | Ejemplos por categoría | Subtotal |
|---|---|---|---|
| Núcleo del producto (las 9 áreas declaradas en `PRODUCT.md`) | Salud/EPS, Despido, Arriendo, Reporte en centrales de riesgo, Accidentes de tránsito, Relaciones laborales, Garantías de consumo, Embargos, Comparendos de tránsito | ~61-63 | ~558 |
| Ampliación (derecho general, fuera del foco estricto del producto pero útil para robustez del fine-tuning) | Educación/debido proceso, Derecho contractual general, Contratación estatal y facturación, Derecho de familia (alimentos), Acceso a información pública, Derecho ambiental sancionatorio, Propiedad y linderos, Pensiones y seguridad social, Derecho administrativo general, Propiedad intelectual (marcas), Préstamos informales y usura, Conciliación prejudicial, Licencias urbanísticas, Contratos empresariales (B2B), Procedimiento civil (recursos) | ~51 | ~762 |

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
- 15 de las 24 categorías (contratos B2B, propiedad intelectual, contratación estatal, procedimiento civil general, entre otras) exceden el público objetivo declarado del producto (personas naturales sin formación jurídica ni empresas) — se incluyeron para dar mayor volumen y variedad al ejercicio de fine-tuning, con el trade-off de alejarse parcialmente del foco de negocio original.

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

No se reserva un tercer conjunto de "prueba" separado de la validación: M1 usa el mismo conjunto de validación antes y después del fine-tuning precisamente para poder comparar baseline vs. resultado de forma controlada (ver sección 5). Un conjunto held-out adicional, completamente aislado, se reconsiderará en M2 si el harness de evaluación lo requiere.

### Desglose por categoría (train / val)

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

**Nota:** los módulos objetivo usados en el entrenamiento (`q_proj`, `k_proj`, `v_proj`, `o_proj`) cubren solo las proyecciones de atención; no incluyen las proyecciones de la MLP (`gate_proj`, `up_proj`, `down_proj`) listadas como configuración "a validar" en la sección 1. Se optó por el subconjunto más liviano de parámetros entrenables para esta primera corrida; queda como ajuste a explorar si se busca mayor capacidad de adaptación en iteraciones futuras.

### Recursos computacionales

- **Entorno:** Google Colab, GPU T4 (16GB, plan gratuito).
- **Cómputo total del run:** ~2.08 × 10¹⁶ FLOPs (`total_flos`).
- Con el dataset en 4-bit + adaptadores LoRA en `bfloat16`, el entrenamiento corrió completo dentro del límite de VRAM de la T4, sin necesidad de Colab Pro/A100.

### Procedimiento de entrenamiento

1. Carga del modelo base cuantizado en 4-bit (sección "Cargar el modelo base").
2. Preparación del modelo para entrenamiento en k-bit (`prepare_model_for_kbit_training`) e inyección de los adaptadores LoRA (`get_peft_model`).
3. Formateo de los 1119 ejemplos de entrenamiento (sección 3) con la plantilla de chat del tokenizador.
4. Entrenamiento con `SFTTrainer` durante 3 épocas: con 1119 ejemplos y batch efectivo de 16, esto da **210 pasos globales** (~70 pasos/época), tal como se refleja en el run de W&B.
5. Registro en tiempo real de métricas (`train/loss`, `train/mean_token_accuracy`, `train/grad_norm`, `train/learning_rate`, `train/entropy`, `train/num_tokens`) vía `report_to='wandb'`.
6. Guardado del adaptador LoRA (solo los pesos entrenables, no el modelo completo) en Google Drive, para no perderlo si se desconecta el entorno de Colab.

### Resultados del entrenamiento (evidencia en W&B)

Run **`lora-Qwen2.5-7B-Instruct`** (estado `Finished`), dashboard completo: https://wandb.ai/tomasposada67-universidad-eafit/amparo-legal-finetune/runs/bv8lxpag

| Métrica final | Valor |
|---|---|
| `train/loss` (último paso) | 0.687 |
| `train_loss` (promedio de todo el entrenamiento) | 0.870 |
| `train/mean_token_accuracy` | 0.826 |
| `train/entropy` | 0.725 |
| `train/grad_norm` | 0.684 |
| `train/num_tokens` procesados | 472,374 |

**Lectura de las curvas:**

- `train/loss` cae de forma pronunciada (~2.3 → ~1.0) en los primeros 20 pasos y luego desciende de forma gradual hasta estabilizarse entre 0.65-0.7 hacia el final — convergencia sana, sin picos ni divergencia.
- `train/mean_token_accuracy` sube rápido a ~0.77 y luego mejora lento hasta ~0.82-0.83, aplanándose en las últimas épocas junto con el loss.
- `train/grad_norm` se estabiliza rápido entre 0.4-0.75 tras el pico inicial (~1.6), sin señales de explosión de gradiente.
- `train/learning_rate` decae linealmente hasta 0, consistente con el scheduler por defecto de `SFTTrainer` — no es un error, es el fin programado del entrenamiento.

**Importante — alcance de esta evidencia:** todas estas métricas son sobre el **conjunto de entrenamiento**. Muestran que el entrenamiento fue estable y convergió, pero **no** son evidencia de generalización por sí solas. Esa evidencia depende de comparar el modelo afinado contra el baseline sobre el conjunto de validación reservado (sección 3) — ver secciones 5 y 6, todavía pendientes de completar en esta wiki.

---

## 5. Baseline

Evaluación inicial del modelo base antes del proceso de Fine-Tuning.

**Contenido esperado**

- Conjunto de preguntas de evaluación.
- Respuestas generadas por el modelo base.
- Observaciones cualitativas.
- Métricas iniciales.

---

## 6. Resultados Iniciales

Resumen del estado del proyecto al finalizar esta fase.

**Contenido esperado**

- Modelo seleccionado.
- Dataset construido.
- Baseline generado.
- Configuración del entrenamiento.
- Próximos pasos.

---

# Relación con la rúbrica

| Criterio | Sección |
|----------|---------|
| Selección y justificación del modelo base | Selección del Modelo Base |
| Dataset: construcción y documentación | Construcción del Dataset |
| Implementación del Fine-Tuning con LoRA | Fine-Tuning con LoRA |
| Baseline y reporte de métricas | Baseline |

---

# Próxima Fase

Una vez completada esta etapa, el proyecto continúa con **[M2 - Evaluación del Modelo](M2)**, donde se implementará un harness de evaluación reproducible, métricas automáticas, evaluación mediante LLM-as-a-Judge y análisis comparativo del modelo especializado.