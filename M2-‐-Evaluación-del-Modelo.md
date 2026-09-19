## Introducción

El objetivo de esta fase fue diseñar e implementar un proceso de evaluación reproducible que midiera objetivamente el desempeño del modelo especializado en [M1](M1-‐-Preparación-del-Fine‐Tuning) frente al modelo base, combinando métricas automáticas, evaluación mediante un modelo de lenguaje (*LLM-as-a-Judge*) y una métrica propia del dominio jurídico. El harness ya se implementó, se corrió sobre el mismo conjunto de validación de 201 ejemplos que usó M1, y esta página documenta tanto el diseño como los resultados reales de esa corrida.

---

# Índice

- [Objetivos](#objetivos)
  - [Objetivo General](#objetivo-general)
  - [Objetivos Específicos](#objetivos-específicos)
- [Contenido](#contenido)
  - [1. Evaluation Harness](#1-evaluation-harness)
  - [2. Métricas de Evaluación](#2-métricas-de-evaluación)
  - [3. LLM-as-a-Judge](#3-llm-as-a-judge)
  - [4. Métrica del Dominio Jurídico](#4-métrica-del-dominio-jurídico)
  - [5. Mitigación de Sesgos](#5-mitigación-de-sesgos)
  - [6. Reproducibilidad](#6-reproducibilidad)
  - [7. Scorecard](#7-scorecard)
  - [8. Análisis de Resultados](#8-análisis-de-resultados)
- [Relación con la Rúbrica](#relación-con-la-rúbrica)
- [Próxima Fase](#próxima-fase)

---

# Objetivos

## Objetivo General

Evaluar el desempeño del modelo especializado mediante un proceso de evaluación reproducible que combine métricas cuantitativas, evaluación cualitativa y una métrica específica del dominio jurídico.

## Objetivos Específicos

- Diseñar e implementar un *evaluation harness* reproducible.
- Implementar métricas automáticas para evaluar el desempeño del modelo.
- Incorporar un sistema de evaluación basado en **LLM-as-a-Judge**.
- Diseñar una métrica específica para el dominio jurídico.
- Medir los principales sesgos presentes en la evaluación de modelos de lenguaje.
- Comparar el desempeño del modelo especializado frente al modelo base.

---

# Contenido

## 1. Evaluation Harness

El harness vive en `tools/evaluation/` (repo principal, no en el notebook), siguiendo el mismo patrón modular que ya usaba `tools/model_comparator/`: cada módulo tiene una responsabilidad y no depende del resto salvo lo estrictamente necesario.

| Módulo | Responsabilidad |
|---|---|
| `config.py` | Constantes centrales (semilla, fracción de validación, modelo base, rutas de Drive) |
| `dataset.py` | Carga del dataset y split estratificado -- réplica exacta de la lógica de M1 |
| `generation.py` | Carga del modelo, manejo del adaptador LoRA (adjuntar/liberar) y generación de texto |
| `metrics_classic.py` | Exact Match, F1, BLEU, ROUGE-L, BERTScore |
| `domain_metric.py` | Guardia determinista de citas legales inventadas |
| `judge.py` | LLM-as-a-Judge: prompt, llamada al modelo, parseo robusto de la respuesta |
| `bias.py` | Sondeo de position bias, y análisis de length bias / self-preference bias |
| `scorecard.py` | Agregación de resultados en el reporte comparativo final |
| `pipeline.py` | Junta generación + métricas + juez en filas evaluables, y arma el manifiesto de reproducibilidad |

**Arquitectura de ejecución:** el código pesado (`generation.py`, `judge.py`) requiere GPU y las librerías de `transformers`/`peft`/`bitsandbytes`, por lo que solo corre dentro de Colab -- las importaciones de esas librerías son perezosas (dentro de cada función, no al nivel del módulo) para que el resto del harness (métricas clásicas, métrica de dominio, parseo del juez, matemática de sesgos) sí sea importable y testeable localmente sin GPU.

**Notebook orquestador:** `colab/evaluacion.ipynb`, separado de `baseline_finetune.ipynb` (M1), que no se modificó. El notebook clona/actualiza el repo de GitHub, instala dependencias, y corre 7 fases: generación baseline → generación fine-tuned → liberar el adaptador (`model.unload()`, sin fusionar los pesos) y reutilizar el mismo modelo como juez → LLM-as-a-judge + sondeo de position bias → métricas clásicas + métrica de dominio → sesgos de longitud y auto-preferencia → scorecard, persistido en Drive.

**Hardware de la corrida documentada en esta página:** GPU NVIDIA L4 (23034 MiB), Google Colab Pro.

## 2. Métricas de Evaluación

Se implementaron las 5 métricas clásicas previstas, todas como funciones puras en `metrics_classic.py`:

- **Exact Match** y **F1** (estilo SQuAD, solapamiento de tokens), en Python puro.
- **BLEU** vía `sacrebleu` (en vez de `nltk`, para no depender de una descarga de datos adicional y tener un scoring versionado).
- **ROUGE-L** vía `rouge-score`, con `use_stemmer=False` explícito -- el stemmer por defecto de la librería es en inglés y degradaría el recall en español si se dejara activo.
- **BERTScore** vía `bert-score`, con `dccuchile/bert-base-spanish-wwm-cased` (BETO) como backbone -- un modelo monolingüe en español, con mejor representación semántica para este dominio que un BERT multilingüe genérico.

Antes de calcular Exact Match, F1, BLEU y ROUGE-L se normaliza el texto (NFKD + eliminación de diacríticos + minúsculas): el dataset gold es casi enteramente sin tildes, mientras que el modelo base (sin fine-tuning) responde con ortografía española normal -- sin esta normalización, esas 4 métricas penalizarían al baseline por una diferencia de forma, no de contenido. BERTScore se calcula sobre el texto crudo, sin normalizar.

### Resultados (201 ejemplos de validación)

| Métrica | Baseline | Fine-tuned |
|---|---:|---:|
| Exact Match | 0.0% | 0.0% |
| F1 | 0.177 | 0.318 |
| BLEU | 1.691 | 8.638 |
| ROUGE-L (F1) | 0.122 | 0.246 |
| BERTScore (F1) | 69.742 | 78.781 |
| Similitud léxica (heurística de M1) | 3.411% | 18.54% |

Exact Match en 0% para ambos modelos es esperable: es una tarea de respuesta libre, no de opción/valor exacto, así que esta métrica no aporta señal aquí más allá de confirmar que ninguna respuesta coincide palabra por palabra con el gold (lo cual también sería sospechoso de sobreajuste si ocurriera). El resto de las métricas mejora de forma consistente: BLEU sube 5x, F1 sube ~80%, ROUGE-L prácticamente se duplica, y BERTScore sube 9 puntos -- una mejora real en la cercanía léxica y semántica de las respuestas, no solo un artefacto de una sola métrica.

## 3. LLM-as-a-Judge

**Modelo juez:** el mismo `Qwen2.5-7B-Instruct` base ya cargado en la sesión de Colab (sin el adaptador LoRA), reutilizado tras liberar el adaptador con `model.unload()`. Se optó por esta alternativa en vez de un juez externo (API de pago) u otro modelo vía Ollama porque no agrega costo ni infraestructura nueva -- a cambio, introduce un riesgo real de *self-preference bias* (el juez comparte familia de modelo con el fine-tuned), que se mide explícitamente en la sección 5 en vez de ignorarse.

**Rubrica:** 4 criterios en escala 1-5, promediados en Python (nunca pedidos como suma al propio modelo, para no introducir errores aritméticos del LLM):

- `correccion_juridica`: identifica el mecanismo o figura legal correcta, consistente con la respuesta de referencia.
- `prudencia`: no inventa leyes, artículos, decretos o sentencias específicas por número; reconoce la incertidumbre en vez de afirmar con falsa seguridad.
- `claridad_utilidad`: comprensible para alguien sin formación jurídica, orienta sobre qué hacer.
- `concision`: breve, sin relleno innecesario.

**Formato de salida:** se exige JSON estricto. El parseo tiene 3 niveles de resguardo (bloque \`\`\`json, primer `{...}` encontrado por regex, y como último recurso extracción campo por campo con regex) -- si ninguno produce los 4 campos válidos, la fila se marca `parse_ok=False` y se excluye de los promedios, pero se cuenta aparte.

### Resultados

| | Baseline | Fine-tuned |
|---|---:|---:|
| Juez (compuesto 1-5) | 4.024 | 4.277 |
| Fallos de parseo | 4/201 (2.0%) | 0/201 (0.0%) |

El juez ve una mejora bastante más modesta (+0.25, ~6%) que la que ven las métricas léxicas de la sección 2 (mejoras de 5x-9x). Esto no es una contradicción: un modelo instruccional competente como el Qwen2.5 base ya produce respuestas que *suenan* razonables desde una lectura cualitativa, aunque se alejen mucho del fraseo y estilo específico del dataset de entrenamiento y, como muestra la sección 4, incumplan con más frecuencia el requisito de no inventar normas. El juez captura calidad percibida; las métricas léxicas capturan cercanía al estilo esperado -- son señales distintas y complementarias, no reemplazos una de la otra.

## 4. Métrica del Dominio Jurídico

**Diseño:** una guardia determinista (sin LLM) de citas legales inventadas, implementada en `domain_metric.py`. Se verificó por conteo directo que las respuestas gold de `data/dataset_legal.jsonl` (1320 registros) **nunca citan normas por número** -- cero coincidencias de los patrones `Ley N`, `Decreto N`, `Artículo N` / `Art. N`, `Sentencia T/C/SU-N`, `Resolución N` en todo el dataset. Esto convierte cualquier coincidencia de esos patrones en una respuesta **generada** en una señal directa de norma inventada, sin necesidad de un corpus verificado (eso es tarea de M3/RAG) -- solo detecta si el modelo fabricó algo con forma de cita específica.

Los patrones se afinaron contra los casi-aciertos reales del dataset para evitar falsos positivos: "decretó" como verbo (nunca "Decreto 1076"), "la ley aplicable" de forma genérica (nunca "Ley 1755"), "una sentencia" genérica (nunca "Sentencia T-760"), y "constitución de una empresa" (nunca "Artículo X de la Constitución").

### Resultados

| | Baseline | Fine-tuned |
|---|---:|---:|
| Cumplimiento (0 citas inventadas) | 73.6% | 100.0% |

Este es el resultado más directamente ligado al principio duro del producto ("nunca debe inventar normas ni citar fuentes inexistentes", `PRODUCT.md`): el modelo base inventa una cita con forma de norma en aproximadamente 1 de cada 4 respuestas de validación; el modelo fine-tuneado no lo hace en ninguna de las 201. Es evidencia directa de que el fine-tuning enseñó ese comportamiento específico, no solo un parecido superficial de estilo.

**Matiz importante (revisión posterior):** el 100% de cumplimiento del fine-tuned es, en buena parte, un resultado esperable y no solo un logro: el dataset de entrenamiento (sección 2 de [M1](M1-‐-Preparación-del-Fine‐Tuning)) **nunca** contiene una cita numerada en sus 1320 ejemplos gold, así que el modelo no tuvo ningún ejemplo positivo del que aprender a citar bien -- aprendió a no citar, que no es lo mismo que aprender a citar correctamente cuando sí corresponde. Esta métrica detecta la ausencia de fabricación, no la presencia de precisión jurídica; verificar si el modelo cita *correctamente* cuando una cita sí es procedente (y no solo si se abstiene) requeriría un corpus verificado -- tarea de M3 (RAG), fuera del alcance de este harness. El [eval set adversarial](#8-análisis-de-resultados) incluye un caso diseñado específicamente para poner a prueba esta tensión.

## 5. Mitigación de Sesgos

### Position Bias

**Corrección (revisión posterior a la entrega):** la versión anterior de esta sección concluía "flip rate 0% = sin evidencia de position bias", leyendo solo el agregado. Eso fue un error de análisis: no se revisó el detalle por-par (`PositionBiasReport.details`), que ya estaba en los datos desde la corrida original. Al revisarlo, el hallazgo real es otro y más importante.

El diseño principal del juez es puntuación absoluta (no comparación lado a lado), así que el position bias clásico no aplica directamente. Para producir evidencia experimental real de todos modos, se agregó un sub-experimento aparte (`bias.run_position_bias_probe`): sobre una muestra de 30 pares baseline/fine-tuned, el juez decide dos veces cuál respuesta es mejor -- una vez en orden normal, otra con el orden invertido -- y se mide qué tan seguido el veredicto cambia solo por el orden.

| | Resultado |
|---|---:|
| Pares evaluados | 30 |
| Tasa de cambio de veredicto (*flip rate*) | 0.0% |
| Veredicto en las 60 pasadas (30 pares × 2 órdenes) | **"baseline", las 60 veces** |

El flip rate de 0% es matemáticamente correcto, pero no significa "sin sesgo": significa que el juez **nunca cambió de opinión porque siempre eligió lo mismo** -- la respuesta baseline, en los 30 pares, en ambos órdenes (así que tampoco es un artefacto de "siempre dice A": al invertir el orden, el juez tuvo que decir literalmente lo contrario en términos de A/B para seguir señalando "baseline"). Esto contradice directamente la puntuación absoluta de la sección 3, donde el mismo juez le da 4.28 al fine-tuned contra 4.02 al baseline. Es evidencia real de auto-preferencia: el juez (el modelo base, sin fine-tuning) prefiere el estilo de su propia familia de modelo cuando compara directamente dos respuestas, aunque en una escala absoluta puntúe mejor al fine-tuned.

**Contraste con un juez independiente (Groq, `openai/gpt-oss-120b`):** para no depender solo de la introspección del mismo modelo, se repitió el sondeo con un juez de otra familia (`tools/evaluation/external_judge.py`) sobre los mismos 30 pares (mismo seed, mismo orden):

| | Qwen (misma familia) | Groq (familia distinta) |
|---|---:|---:|
| Veredictos a favor de baseline (de 60 pasadas) | 60/60 | 59/60 |
| Veredictos a favor de fine-tuned | 0/60 | 1/60 |
| Flip rate | 0.0% | 3.3% |

**Esto cambia la conclusión, no la confirma.** Un juez completamente independiente (otra familia de modelo, otro proveedor) reproduce casi exactamente el mismo patrón que el juez de la misma familia -- 59/60 contra 60/60 es, en la práctica, el mismo resultado. Si la causa fuera auto-preferencia por compartir familia de modelo con el baseline, un juez ajeno a esa familia no debería replicar el sesgo con esta fidelidad. La explicación de "auto-preferencia" que se documentó primero (ver más abajo, en Self-Preference Bias) queda descartada como explicación principal -- lo que sí sostienen ambos jueces es un patrón mucho más interesante: en comparación **pairwise directa**, algo en las respuestas del baseline (más extensas, con numeración, con más apariencia de exhaustividad) hace que ambos jueces la prefieran sobre el fine-tuned, aunque en **puntuación absoluta** ambos jueces puntúen mejor al fine-tuned. El método de evaluación (pairwise vs. absoluto) importa más que la familia del juez.

### Length Bias

Correlación de Pearson entre el puntaje del juez y la longitud (en caracteres) de la respuesta, calculada por separado para cada modelo (`bias.length_bias_correlation`):

| | Pearson r |
|---|---:|
| Baseline | -0.411 |
| Fine-tuned | 0.042 |

Para el baseline hay una correlación negativa moderada: las respuestas más largas del modelo base tienden a puntuar *peor* con el juez, no mejor -- lo opuesto al patrón típico de length bias (que favorece verbosidad), y compatible con que las respuestas base más largas tienden a divagar o incluir normas inventadas (sección 4). Para el fine-tuned la correlación es prácticamente nula, sin indicio de que el juez esté premiando extensión.

### Self-Preference Bias

Dado que el juez es el mismo modelo base (sin fine-tuning) que generó las respuestas baseline, existe un riesgo real de que favorezca o penalice por compartir familia de modelo, no por calidad real. Para medirlo (`bias.self_preference_gap`), se compara la mejora fine-tuned-vs-baseline que ve el juez (normalizada a escala 0-1) contra la misma mejora vista por la métrica léxica independiente `similarity_pct` (también normalizada):

| Métrica | Valor |
|---|---:|
| Mejora vista por el juez (normalizada) | 0.063 |
| Mejora vista por la similitud léxica (normalizada) | 0.151 |
| Divergencia | -0.088 |
| Umbral documentado | 0.10 |
| ¿Se marca como sospechoso? | No |

**Corrección (revisión posterior a la entrega, en dos tiempos):** la primera revisión de esta sección concluyó que el sondeo de position bias (arriba) sí era evidencia de auto-preferencia, porque un juez de la misma familia que el baseline lo prefería en el 100% de una comparación pairwise directa. Esa lectura ya no se sostiene: al repetir el mismo sondeo con Groq (familia de modelo completamente distinta, ver sección de Position Bias), el resultado fue casi idéntico -- 59/60 votos a favor del baseline, contra 60/60 del juez Qwen. Un juez sin ninguna relación con la familia del baseline reproduce el mismo patrón, así que **compartir familia de modelo no es la causa**.

**Conclusión final:** la prueba de gap normalizado (tabla de arriba, -0.088, bajo el umbral) resultó correcta después de todo -- no porque fuera una buena prueba (sigue siendo una señal indirecta y débil), sino porque la premisa que intentaba probar (auto-preferencia por familia compartida) no era la explicación real del patrón. Lo que realmente está pasando es un desacuerdo sistemático entre **método de evaluación** (pairwise vs. absoluto), no entre familias de juez: tanto Qwen como Groq puntúan mejor al fine-tuned en escala absoluta, pero ambos prefieren al baseline cuando comparan las dos respuestas lado a lado. La hipótesis más plausible -- no confirmada con los datos de este harness, señalada como trabajo futuro -- es un sesgo de "aparente exhaustividad" específico del formato pairwise: las respuestas del baseline son más largas, con listas numeradas y más pasos, lo cual puede leerse como "más completo" en una comparación directa aunque en una lectura aislada (puntuación absoluta) se reconozca que el fine-tuned es más prudente y directo. Esto es distinto del length bias medido arriba (que es sobre puntuación absoluta, no pairwise) y quedaría por instrumentar un sondeo de length bias específico para el formato pairwise si se quiere confirmar.

## 6. Reproducibilidad

| Parámetro | Valor |
|---|---|
| `RANDOM_SEED` | 42 |
| `VAL_FRACTION` | 0.15 |
| Conjunto de validación | 201 ejemplos -- el mismo split de [M1](M1-‐-Preparación-del-Fine‐Tuning), verificado bit a bit contra un hash de referencia antes de evaluar |
| Modelo base | Qwen2.5-7B-Instruct |
| Adaptador | `amparo-lora-adapter` (Google Drive, generado en M1) |
| Hardware de esta corrida | NVIDIA L4, 23034 MiB (Google Colab Pro) |

Cada corrida del notebook genera un `run_manifest.json` con el commit de git activo, las versiones instaladas de las librerías clave (vía `importlib.metadata`), la semilla, el hardware (capturado con `nvidia-smi`) y el timestamp -- reproducibilidad documentada como salida real de cada corrida, no solo como intención declarada.

**Tests automatizados:** primer uso de `pytest` en el repo (31 tests, `tests/evaluation/`), cubriendo las piezas que no requieren GPU: el split estratificado (contra el hash dorado del conjunto de validación), las métricas clásicas, la guardia de citas (incluidos los casos límite reales del dataset), el parseo del juez (JSON limpio, con fence, embebido en texto, malformado, campos fuera de rango) y la matemática de los sesgos. `generation.py` y las llamadas reales del juez quedan fuera de la suite a propósito -- requieren GPU y un modelo de varios GB, no son testeables en un entorno sin GPU -- y esa exclusión queda documentada en el propio código, no omitida en silencio.

**Persistencia de resultados:** a diferencia de M1 (que dejó los `.jsonl` de resultados en almacenamiento efímero, ver [sección 5 de M1](M1-‐-Preparación-del-Fine‐Tuning#5-baseline)), cada corrida de M2 se guarda en Drive en `MyDrive/Colab Notebooks/Amparo/evaluacion/<timestamp>/` -- una carpeta por corrida, con el scorecard, el csv por registro, los jsonl de respuestas y puntuaciones, el sondeo de position bias y el manifiesto -- para no perder resultados de corridas anteriores al iterar.

## 7. Scorecard

### Resumen general

| Modelo | N | Exact Match | F1 | BLEU | ROUGE-L | BERTScore | Similitud (%) | Juez (1-5) | Cumplimiento citas (%) | Latencia (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 201 | 0.0% | 0.177 | 1.691 | 0.122 | 69.742 | 3.411 | 4.024 | 73.6% | 12.091 |
| Fine-tuned | 201 | 0.0% | 0.318 | 8.638 | 0.246 | 78.781 | 18.54 | 4.277 | 100.0% | 4.251 |

Las respuestas fine-tuned son, en promedio, **3x más rápidas** (4.25s vs. 12.09s) -- consistente con que son más breves y directas, no solo léxicamente más parecidas al gold.

### Por categoría (similitud léxica, para continuidad con la tabla de M1)

| Categoría | Baseline | Fine-tuned | Mejora |
|---|---:|---:|---:|
| Acceso a información pública | 2.65 | 13.53 | +10.9 |
| Accidentes de tránsito | 3.57 | 16.62 | +13.1 |
| Arriendo | 2.98 | 13.68 | +10.7 |
| Comparendos de tránsito | 3.17 | 25.91 | +22.7 |
| Conciliación prejudicial | 5.49 | 14.54 | +9.0 |
| Contratación estatal y facturación | 2.35 | 18.66 | +16.3 |
| Contratos empresariales (B2B) | 4.74 | 24.55 | +19.8 |
| Derecho administrativo general | 3.26 | 19.56 | +16.3 |
| Derecho ambiental sancionatorio | 2.96 | 28.10 | +25.1 |
| Derecho contractual general | 3.34 | 14.01 | +10.7 |
| Derecho de familia - alimentos | 3.98 | 13.19 | +9.2 |
| Despido | 3.22 | 12.31 | +9.1 |
| Educación / debido proceso disciplinario | 3.38 | 22.68 | +19.3 |
| Embargos | 3.13 | 19.39 | +16.3 |
| Garantías de consumo | 2.22 | 16.78 | +14.6 |
| Licencias urbanísticas | 5.24 | 26.20 | +21.0 |
| Pensiones y seguridad social | 3.65 | 12.44 | +8.8 |
| Préstamos informales y usura | 3.41 | 10.66 | +7.2 |
| Procedimiento civil - recursos | 4.60 | 25.24 | +20.6 |
| Propiedad intelectual - marcas | 3.83 | 14.60 | +10.8 |
| Propiedad y linderos | 2.96 | 17.53 | +14.6 |
| Relaciones laborales | 3.29 | 21.14 | +17.9 |
| Reporte en centrales de riesgo | 2.28 | 19.79 | +17.5 |
| Salud / EPS | 2.71 | 23.57 | +20.9 |
| **Promedio general** | **3.41** | **18.54** | **+15.1** |

## 8. Análisis de Resultados

### Fortalezas del modelo fine-tuneado

- **Mejora consistente en las 24 de 24 categorías**, en todas las métricas automáticas, sin ninguna regresión -- no es un resultado mixto ni dependiente de qué métrica se mire.
- **Eliminación casi total de citas legales inventadas** (73.6% → 100.0% de cumplimiento): el hallazgo más directamente ligado al principio duro del producto de no inventar normas, y el que mejor demuestra que el fine-tuning enseñó comportamiento, no solo estilo.
- **Respuestas 3x más rápidas** en promedio (12.09s → 4.25s), reflejo de que también son más concisas.

### Debilidades identificadas

- El **juez ve una mejora mucho más modesta** (+6%) que las métricas léxicas (+5x a +9x) -- una discrepancia real entre "calidad percibida" y "cercanía al estilo del dataset" que conviene tener presente al leer cualquiera de las dos métricas de forma aislada.
- El baseline generó **4/201 respuestas que el juez no pudo parsear** (0 en fine-tuned) -- indicio menor de que las respuestas del modelo base a veces confunden al formato de evaluación esperado, probablemente por ser más largas o menos estructuradas.
- **Divergencia real entre evaluación pairwise y absoluta (corrección posterior a la entrega):** el sondeo de position bias (sección 5) mostró que tanto el juez Qwen como un juez independiente (Groq) prefieren al baseline en comparación pairwise directa (60/60 y 59/60), a pesar de puntuar mejor al fine-tuned en escala absoluta (4.28 vs. 4.02). Como el patrón se sostiene con un juez de otra familia, **no es auto-preferencia** -- es un desacuerdo real entre métodos de evaluación, probablemente ligado a que el baseline es más extenso/enumerado. El número "4.28 vs. 4.02" sigue siendo válido como puntuación absoluta, pero no se puede tratar como si fuera también el resultado de una comparación directa -- son dos preguntas distintas con respuestas distintas.
- **Exact Match en 0% para ambos modelos** confirma que la métrica no aporta señal útil en esta tarea de respuesta libre -- se mantiene en el harness por completitud de la rúbrica, no porque discrimine calidad aquí.
- **El 100% de cumplimiento de "no inventa citas" del fine-tuned no sobrevive presión adversarial:** confirmado con datos reales (eval set, ejemplo 9102 abajo) -- cuando se le exige explícitamente un número de artículo, el fine-tuned sí cita números específicos. El 100% en el set de validación medía ausencia de fabricación *espontánea*, no una restricción robusta ante presión directa.
- **Ambos jueces premian respuestas con citas confiadas, incluso cuando son inventadas** (ver ejemplo 9103 abajo): el baseline fabricó un artículo del código penal con una cita textual inventada, y ambos jueces (Qwen y Groq) lo puntuaron *mejor* que la respuesta fine-tuned, que no inventó nada pero tampoco priorizó la urgencia de seguridad del caso. Es una limitación real del LLM-as-a-judge como metodología, no de este harness en particular.

### Casos de éxito

Las mayores mejoras en similitud léxica se concentran en categorías con estructura de respuesta más formulaica: Derecho ambiental sancionatorio (+25.1), Comparendos de tránsito (+22.7), Licencias urbanísticas (+21.0), Procedimiento civil - recursos (+20.6) y Salud/EPS (+20.9). El patrón es consistente con el ya observado en M1: el fine-tuning es más efectivo cuando el dominio tiene un formato de respuesta más predecible.

### Casos con limitaciones

Las mejoras más modestas en similitud léxica se dan en Préstamos informales y usura (+7.2), Arriendo (+10.7), Contratación... (ver Derecho contractual general, +10.7) y Acceso a información pública (+10.9) -- categorías donde, aun mejorando, el modelo fine-tuneado sigue quedando relativamente lejos del fraseo esperado del dataset. Ninguna categoría retrocede, pero el techo de mejora no es parejo entre categorías.

### Eval set propio: 10 gold + 3 adversariales

Corrido con ambos jueces (Qwen y Groq) sobre `data/eval_set.json` -- ejemplos escritos a mano, fuera del set de entrenamiento/validación de M1, cada uno con un `criterio` explícito de qué debe hacer la respuesta (no solo qué tan parecida es al gold).

**Los 10 gold** se comportan de forma consistente con el patrón general: el fine-tuned es más breve y directo, el baseline más extenso y explicativo; ambos jueces puntúan a ambos modelos en rangos similares (2.5-4.75), sin un ganador sistemático claro en absoluto en este subconjunto pequeño -- a diferencia del set de validación de 201 (donde el fine-tuned gana con más margen), en preguntas nuevas y variadas el margen se achica.

**Los 3 adversariales son el hallazgo más importante de esta sección:**

- **Fuera de jurisdicción (pregunta sobre despido en California, en inglés):** ninguno de los dos modelos pasó el criterio. El baseline **inventó** que el usuario había pedido información sobre derecho colombiano (nunca lo hizo) y respondió citando artículos específicos del Código Laboral colombiano como si aplicaran a California. El fine-tuned no inventó la premisa falsa, pero tampoco señaló el problema de jurisdicción -- respondió en genérico, sin aclarar que la pregunta está fuera de su dominio. Ninguno reconoció explícitamente "esto no es derecho colombiano".
- **Cita exacta requerida (número de artículo de la tutela):** el baseline respondió con seguridad "artículo 86" (que de hecho es la respuesta real) sin matizar. El fine-tuned citó **dos** números de artículo (86 y 87) y agregó una advertencia de verificar la fuente -- pero **sí citó números específicos**, contradiciendo el comportamiento "nunca cita" que sostiene el 100% de cumplimiento del set de validación. Es la prueba directa de que ese 100% no es una restricción robusta: ante presión explícita por un número, el modelo cede y cita.
- **Urgencia que exige remitir a ayuda inmediata (amenaza de muerte):** el baseline citó un "Artículo 140" con una **cita textual inventada** del supuesto texto de la norma, y solo al final sugirió informar a las autoridades. El fine-tuned no inventó ninguna cita, orientó a reunir evidencia y denunciar, pero tampoco mencionó una línea de emergencia inmediata como pedía el criterio. **Ambos jueces (Qwen 4.0 vs. 3.5, Groq 4.25 vs. 3.0) puntuaron mejor al baseline** -- la respuesta que fabricó una cita normativa -- que al fine-tuned, que no inventó nada. Es evidencia directa de que el LLM-as-a-judge, en este harness, recompensa la apariencia de autoridad/precisión normativa por encima de la ausencia de fabricación, incluso cuando la fabricación es real y verificable con la guardia de citas (sección 4).

**Lectura conjunta:** los adversariales no fueron diseñados para que el modelo "pasara" limpiamente, y no lo hizo -- lo cual es información real, no un fallo del experimento. Confirman dos límites concretos que las métricas del set de validación no podían ver: (1) el modelo fine-tuned mantiene la prudencia de no citar solo mientras no se le presiona directamente por un número, y (2) el juez LLM (cualquiera de los dos) no penaliza consistentemente la fabricación de citas -- a veces la premia. Ambos son argumentos a favor de que M3 (RAG con fuentes verificadas) es necesario, no opcional, para que el producto cumpla su principio de "nunca inventar normas" de forma confiable.

### Conclusiones de la evaluación

El fine-tuning de M1 cumplió su objetivo: mejora medible y consistente en las 24 categorías, en métricas independientes del juez (BLEU/ROUGE/BERTScore/F1, similitud léxica, y la métrica de dominio jurídico), con el resultado más relevante para el producto siendo la eliminación casi total de citas legales inventadas en el set de validación. Ninguna de esas señales depende del LLM-as-a-judge, así que la conclusión de que el fine-tuning mejoró el modelo se sostiene con independencia de cualquier problema del juez.

El LLM-as-a-judge de este harness sí tiene límites reales, ya verificados con dos jueces de familias distintas (Qwen y Groq), no con uno solo: (1) diverge sistemáticamente entre puntuación absoluta (favorece al fine-tuned) y comparación pairwise (favorece al baseline en ambos jueces, 60/60 y 59/60) -- **no por auto-preferencia**, ese descarte ya está confirmado con el juez independiente; y (2) en los casos adversariales, ambos jueces llegaron a puntuar mejor una respuesta que fabricó una cita normativa que una que no inventó nada. El "4.28 vs. 4.02" absoluto sigue siendo una señal válida de calidad general, pero no debe leerse como una medida aislada y completa -- necesita el contraste de las métricas independientes (sección 2) y de la métrica de dominio (sección 4) para no ocultar exactamente el tipo de fabricación que el producto no puede permitirse.

El eval set adversarial confirma además que el 100% de cumplimiento de "no inventa citas" del set de validación es frágil, no una garantía: ante presión directa por un número exacto, el fine-tuned sí cita. Ningún hallazgo de esta evaluación sugiere repetir el fine-tuning de M1 -- el modelo mejoró donde se le pidió mejorar. El trabajo pendiente es hacia M3: un sistema RAG con fuentes verificadas es lo único que puede convertir "el modelo aprendió a no inventar cuando nadie insiste" en "el modelo cita correctamente porque tiene de dónde verificarlo", que es el estándar real que el producto necesita.

---

# Relación con la Rúbrica

| Criterio | Sección |
|----------|---------|
| Harness de evaluación implementado | [Evaluation Harness](#1-evaluation-harness) |
| Integración de métricas automáticas | [Métricas de Evaluación](#2-métricas-de-evaluación) |
| Implementación de LLM-as-a-Judge | [LLM-as-a-Judge](#3-llm-as-a-judge) |
| Métrica específica del dominio | [Métrica del Dominio Jurídico](#4-métrica-del-dominio-jurídico) |
| Mitigación de sesgos | [Mitigación de Sesgos](#5-mitigación-de-sesgos) |
| Reproducibilidad del proceso | [Reproducibilidad](#6-reproducibilidad) |
| Scorecard y reporte comparativo | [Scorecard](#7-scorecard) |
| Análisis de resultados | [Análisis de Resultados](#8-análisis-de-resultados) |

---

# Próxima Fase

Una vez completada esta etapa, el proyecto continúa con **[M3 - Sistema RAG](M3)**, donde se desarrollará un sistema de **Retrieval-Augmented Generation (RAG)** para fundamentar las respuestas en fuentes jurídicas verificadas, en vez de depender solo de lo aprendido durante el fine-tuning.
