# Amparo

## Descripción

**Amparo** es un sistema de **triaje de acciones constitucionales colombianas**:
lee el relato de una persona y decide **qué mecanismo le corresponde** —acción
de tutela, acción popular, acción de cumplimiento, hábeas corpus o la vía
judicial ordinaria— con el fundamento normativo que sostiene esa decisión.

No es un asistente que responda consultas jurídicas abiertas, y la distinción
importa: la salida es un bloque de cinco líneas con vocabulario cerrado
—derecho, accionado, mecanismo, procedencia, pretensión—, no texto libre. Eso
es lo que la hace medible.

El trabajo del proyecto **no está en el modelo. Está en poder creer la cifra.**

> **Los relatos del conjunto de evaluación son sintéticos, no expedientes.**
> Nada de lo medido aquí autoriza a usar el sistema para orientar a una
> persona real sobre su caso.

---

# Objetivo General

Diseñar, desarrollar y evaluar un sistema de triaje constitucional para el
dominio jurídico colombiano, especializando un modelo de lenguaje e integrando
recuperación de información y un motor de reglas determinista, de modo que
**cada cifra publicada pueda rastrearse hasta el artefacto que la produjo** y
cada limitación quede escrita junto al número que la tiene.

---

# Arquitectura General

El sistema reparte el trabajo entre el modelo y la ley, y ese reparto es la
decisión de diseño central:

```
relato  ──►  extractor de HECHOS        (modelo de lenguaje)
                    │
                    ▼
             motor de reglas            (art. 6 Decreto 2591 de 1991)
                    │                    determinista, auditable
                    ▼
             mecanismo + fundamento     (vocabulario cerrado)
```

**El mecanismo no se predice: se calcula.** El art. 6 del Decreto 2591 de 1991
es un árbol de decisión escrito en la ley, así que no se le pide a nadie —ni a
una persona ni a un modelo— que lo adivine. El modelo responde **cuestiones de
hecho** («¿existe otro medio judicial?», «¿continúa la vulneración?») y
`src/reglas.py` recorre el árbol. El art. 9 de la Ley 393 de 1997 añade la
subsidiariedad de la acción de cumplimiento.

Componentes:

| componente | qué hace | dónde |
|---|---|---|
| Motor de reglas | deriva el mecanismo y la procedencia del art. 6; rechaza codificaciones incoherentes | `src/reglas.py` |
| Extractor de hechos | lee el relato y responde solo cuestiones de hecho | `src/sistema.py` |
| Corpus normativo | artículos verificados contra la fuente oficial, con vigencia | `data/corpus.json` |
| Recuperación | denso + léxico + fusión + reranking, con la estrategia elegida por una regla | `src/rag.py` |
| Agente con herramientas | búsqueda de normas y cálculo de términos legales, con presupuesto | `src/agente.py` |
| Harness de evaluación | tres dimensiones, intervalos bootstrap, estratos de fiabilidad | `src/harness.py`, `src/metricas.py` |
| Juez automático | LLM-as-a-judge con cinco sondas sobre sí mismo | `src/juez.py` |
| Corridas y sellos | huella del código, versión de los datos, artefactos fechados | `src/corridas.py` |

---

# Tecnologías

| Categoría | Tecnologías |
|-----------|-------------|
| Lenguaje | Python 3.13 |
| Modelo base | Qwen2.5-7B-Instruct |
| Fine-tuning | PEFT / LoRA sobre `transformers.Trainer`, bf16 |
| Recuperación densa | `intfloat/multilingual-e5-base` (sentence-transformers) |
| Recuperación léxica | `rank_bm25` (BM25 Okapi) |
| Reranking | `jinaai/jina-reranker-v2-base-multilingual` (CrossEncoder) |
| Índice | en memoria, construido en cada corrida desde `data/corpus.json` |
| Juez y agente | API de Groq · `openai/gpt-oss-120b` (function calling) |
| Métricas | implementación propia (`src/metricas.py`, `src/ragas_eval.py`) |
| Contraste | `ragas==0.2.15`, solo para comparar contra la métrica propia |
| Entorno de ejecución | Google Colab (A100) + Google Drive |
| Control de versiones | Git, GitHub |

**Lo que el proyecto NO tiene, dicho a propósito:** no hay backend, ni base de
datos, ni contenedores, ni interfaz de usuario. Son tres notebooks
reproducibles y una librería en `src/`. El índice vectorial se reconstruye en
cada corrida y no se persiste —con 69 fragmentos no hay nada que una base
vectorial resuelva, y tenerla haría creer que el sistema está desplegado.

---

# Lo que hace distinto a este repositorio

Tres cosas que vale la pena mirar antes que cualquier resultado.

**1 · La etiqueta no se afirma: se deriva.** Cada caso del conjunto de
evaluación declara qué mecanismo se esperaba, y si el motor de reglas no
coincide **el caso se rechaza y no entra**. Unos hechos mal codificados
producirían una etiqueta plausible y equivocada sin que nada lo delatara.

**2 · Las etiquetas vienen con su fiabilidad.** No todas valen lo mismo, y el
conjunto lo dice caso por caso en una escalera de cuatro niveles.
`motor_de_reglas` significa **CONSISTENTE** con el árbol del art. 6, no
**INDEPENDIENTE**: los hechos los codificó el mismo equipo que puso la
etiqueta. Cada scorecard reporta las métricas partidas por ese estrato.

**3 · Lo que no se puede concluir está escrito con su cifra.** `REPORTE.md` lo
genera `data/reporte.py` leyendo los artefactos publicados, y su apéndice lista
cada cifra con el archivo del que salió. La tesis central no está escrita a
mano: la dicta la comparación de intervalos de confianza, así que **se retracta
sola** si una corrida los mueve. Ya pasó: una corrida hizo que dos brazos
dejaran de separarse y el reporte lo dijo, en lugar de seguir afirmando una
ventaja que los datos ya no sostenían.

---

# Documentación del Proyecto

| Milestone | Descripción |
|-----------|-------------|
| [M1 - Preparación del Fine-Tuning](M1-‐-Preparación-del-Fine‐Tuning) | Selección y justificación del modelo base, construcción y documentación del dataset, entrenamiento mediante LoRA y establecimiento del baseline. |
| [M2 - Evaluación del Modelo](M2-‐-Evaluación-del-Modelo) | Harness de evaluación en tres dimensiones, métricas clásicas, LLM-as-a-Judge con cinco sondas sobre el juez, métricas del dominio jurídico y análisis de sesgos. |
| [M3 - Sistema RAG](M3-‐-Sistema-RAG-—-decisiones) | Corpus jurídico verificado, chunking, cinco técnicas de recuperación con el delta medido, tool use, agente, métricas RAGAS y la comparación de los cuatro brazos. |
| [M4 - Componente visual](M4-‐-Componente-visual-—-decisiones) | El sistema ya ve: un VLM (Qwen2-VL-2B, patrón *input*) lee la foto de un documento jurídico, extrae hechos y los entrega al M3 real, que decide con el motor de reglas. Eval set con documentos sintéticos, delta medido con y sin imagen, y dónde falla. |
| **[M5 - Resultados y Conclusiones](M5)** | Consolidación de resultados, análisis final del sistema, limitaciones identificadas, conclusiones y trabajo futuro. |

> **Las páginas M1, M2 y M3 documentan la corrida del 2026-10-21**
> (`m1/20261021T115654Z`, `m2/20261021T124137Z`, `m3/20261021T140413Z`), y
> cada una lo declara en su cabecera.
>
> **La fuente de verdad sobre resultados es
> [`REPORTE.md`](https://github.com/TomasPosada0626/Amparo/blob/main/REPORTE.md),**
> que se genera a partir de `results/` y no se escribe a mano. Si una cifra de
> M1, M2 o M3 lo contradice, la del reporte es la buena — esta wiki se escribe
> a mano y por tanto puede caducar; el reporte no.

---

# Estado del Proyecto

| Fase | Estado |
|------|--------|
| Planeación | Completada |
| Selección del modelo base | Completada — Qwen2.5-7B-Instruct, elegido por fertilidad del tokenizador sobre el dominio |
| Corpus normativo | Completada — artículos verificados contra la fuente oficial, con vigencia y procedencia |
| Construcción del dataset | Completada — etiquetas derivadas por el motor de reglas, con estrato de fiabilidad por caso |
| Conjunto de evaluación | Completada — cada versión contiene a la anterior sin tocar un byte, con puente de comparación |
| Revisión humana del gold | Completada — los casos nuevos revisados por abogado (`data/revision_abogado_v3.json`) |
| Fine-Tuning (M1) | Completada — LoRA sobre Qwen2.5-7B-Instruct, con selección de checkpoint documentada |
| Evaluación (M2) | Completada — tres dimensiones, juez con cinco sondas, sesgos medidos |
| Sistema RAG y agente (M3) | Completada — cuatro brazos comparados sobre los mismos casos |
| Validación humana del juez | Completada — un abogado calificó 25 respuestas con la misma rúbrica ([detalle en M2](M2-‐-Evaluación-del-Modelo)) |
| Componente visual (M4) | Completada — VLM enchufado al brazo 4 de M3 y corrida oficial en Colab; el delta con y sin imagen está medido ([detalle en M4](M4-‐-Componente-visual-—-decisiones)) |
| Resultados y conclusiones (M5) | **Pendiente** |

**Las cifras no se repiten en esta página a propósito.** Una wiki con números
clavados queda obsoleta en la siguiente corrida y nadie se entera —que es justo
el defecto que el resto del proyecto está construido para evitar, y que ya
ocurrió aquí: esta tabla anunciaba durante semanas resultados de una versión
del proyecto que ya no existía—. Los resultados vigentes están en
[`REPORTE.md`](https://github.com/TomasPosada0626/Amparo/blob/main/REPORTE.md).

---

# Reproducir

```bash
pip install -r requirements.txt
python -I reproducir.py
```

`reproducir.py` separa **lo que se reproduce sin GPU ni API** —el motor de
reglas, las métricas, los intervalos, la validación de los datos— de lo que
necesita una corrida completa, y lo dice en la salida en vez de dejarlo
implícito.

Las comprobaciones, por separado:

```bash
python -I src/autoprueba_integracion.py   # toda la fontanería, sin GPU ni API
python -I data/auditar_notebooks.py       # orden de celdas, numeración y enganche
python -I data/auditar_proyecto.py        # coherencia entre capas
python -I data/autoprueba_reporte.py      # que la prosa del reporte siga a sus artefactos
python -I data/verificar_entrega.py       # que los artefactos sean del mismo experimento
```
