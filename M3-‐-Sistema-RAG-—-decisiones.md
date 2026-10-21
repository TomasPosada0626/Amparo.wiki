# M3 · Sistema RAG — decisiones

M2 dejó debilidades **medidas**, no supuestas, y son exactamente lo que un RAG
debería cerrar: **recuperar el texto de la norma en vez de recordarlo**, y
**recuperar la causal de improcedencia en vez de deducirla**.

Se comparan cuatro arquitecturas sobre los mismos casos, con el harness de M2
sin un solo cambio. Y el resultado principal de M3 es que **la hipótesis no se
sostiene**: el RAG no cierra esas debilidades, y la tabla lo dice sola.

> **Las cifras salen de `m3/20261021T140413Z`.** La fuente de verdad es
> [`REPORTE.md`](https://github.com/TomasPosada0626/Amparo/blob/main/REPORTE.md),
> generado leyendo `results/`. Si algo de aquí lo contradice, manda el reporte.

---

# Índice

- [1 · El corpus: procedencia y responsabilidad](#1--el-corpus-procedencia-y-responsabilidad)
- [2 · Chunking](#2--chunking)
- [3 · Cinco técnicas de recuperación, con el delta medido](#3--cinco-técnicas-de-recuperación-con-el-delta-medido)
- [4 · Tool use y el agente](#4--tool-use-y-el-agente)
- [5 · El motor de reglas](#5--el-motor-de-reglas)
- [6 · Los cuatro brazos](#6--los-cuatro-brazos)
- [7 · RAGAS, propio y de librería](#7--ragas-propio-y-de-librería)
- [8 · El presupuesto del agente](#8--el-presupuesto-del-agente)
- [9 · Dónde falla el sistema](#9--dónde-falla-el-sistema)

---

# 1 · El corpus: procedencia y responsabilidad

**Corpus:** 69 fragmentos · 20 de la Constitución · 17 del Decreto 2591 de 1991.

Esa línea la comprueba `data/auditar_notebooks.py` contra `data/corpus.json`.
Hizo falta: la versión anterior de esta página decía 57 fragmentos y 19 de la
Constitución, y llevaba dos ampliaciones del corpus sin actualizarse.

El resto son 12 leyes (1755/2015, 1751/2015, 472/1998, 393/1997, 1095/2006,
1266/2008, 1581/2012, 361/1997, 100/1993, 1098/2006, 1437/2011, 2157/2021) y
3 sentencias de referencia.

La unidad es **el artículo**, porque es la unidad natural de cita en derecho
colombiano y la que el modelo tiene que recuperar para fundamentar.

**El responsable del corpus es Leonardo Galeano, abogado.** Cada fragmento
lleva su fuente oficial y su vigencia, y hay un verificador que coteja el
texto transcrito contra el PDF de origen.

## Dos detalles que no son adorno

**El art. 11 del Decreto 2591 fue declarado inexequible** (caducidad de la
tutela). Está en el corpus porque un sistema que lo ignore no puede explicar
por qué no aplica, y `sistema.cita_completa()` lo sirve con la vigencia
delante: `NO ES DERECHO VIGENTE (...)`. No se entrega copiable como si valiera.

**El art. 13 de la Ley 1266 de 2008 *es* el texto del art. 3 de la Ley 2157 de
2021.** Se declara una vez y se marca que la otra lo cita, en vez de
duplicarlo: dos copias del mismo texto se contarían como dos aciertos de
recuperación.

---

# 2 · Chunking

Se compararon trocear **por artículo** y por tamaño fijo, con una regla de
decisión **fijada antes de correr**:

```
1. Mayor hit@3.
2. Empate (<= 0.01): mayor mrr@10.
3. Empate: menos chunks (un índice más pequeño es más barato).
```

Resultado: **`articulo` (nuestro)**, hit@3 **43.7%**, única configuración
dentro de la tolerancia.

Que la regla esté fijada de antemano es lo que impide elegir la configuración
que salió mejor y llamarlo decisión.

---

# 3 · Cinco técnicas de recuperación, con el delta medido

Sobre los 103 casos del eval set, k=5:

| estrategia | recall@5 | hit@3 | mrr@10 | latencia |
|---|---|---|---|---|
| ingenuo (denso) | 30.6% | 44.7% | 0.376 | 23.7 ms |
| híbrido (denso + BM25) | 24.9% | 43.7% | 0.369 | — |
| reranked (cross-encoder) | 28.7% | — | — | — |
| **híbrido + multiconsulta** | **54.6%** | — | — | — |
| HyDE | — | — | — | — |

## La guarda de seguridad descalificó dos

```
baseline (ingenuo): recall@5 = 30.6%
DESCALIFICADA hibrido:  24.9% < 30.6%
DESCALIFICADA reranked: 28.7% < 30.6%
ELEGIDA: hibrido + multiconsulta  (54.6%)
```

Una técnica «avanzada» que recupera **menos** que la ingenua no entra al
sistema. Eso es un resultado, no un fracaso: el reranking y el híbrido a secas
cuestan más y rinden menos en este corpus, y saberlo vale.

La multiconsulta sí lo paga: **+24 puntos de recall@5** sobre el ingenuo. Son
tres reescrituras del relato con fusión RRF — basta con que **una** acierte la
formulación.

## Lo que el delta no dice

`casos_sin_ninguna: 50` en el ingenuo — la mitad de los casos no recuperan
ningún fragmento del gold. Y el recall@5 del 54.6% de la ganadora sigue
dejando casi la mitad fuera. El techo no es el ranking: es el corpus.

---

# 4 · Tool use y el agente

El brazo 4 es un agente con *function calling* sobre dos herramientas:

- **`buscar_normas`** — recuperación sobre el corpus, con la estrategia
  ganadora.
- **`calcular_termino`** — cómputo de plazos legales (siete tipos: petición
  general 15 días hábiles, documentos 10, consulta 30, fallo de tutela,
  impugnación, cumplimiento...).

El criterio de invocación está en el prompt y es explícito: `calcular_termino`
**solo** si hay una pista temporal **y** el caso tiene un plazo asociado. Un
plazo inventado es peor que ningún plazo.

## Las cinco fallas, provocadas a propósito

`src/autoprueba_agente.py` provoca los cinco modos de fallo —argumentos que no
son JSON, herramienta inexistente, herramienta que lanza, llamada repetida,
pasos agotados— y comprueba que **ninguno tumbe la corrida** y que **ninguno
quede sin contar**. Ocho escenarios.

Medido en la corrida: **614 invocaciones, 0 errores de herramienta, 0
argumentos no-JSON, 0 hechos no parseados**.

---

# 5 · El motor de reglas

El art. 6 del Decreto 2591 es un árbol de decisión escrito. El agente **no
elige el mecanismo**: responde cuestiones de hecho y `src/reglas.py` recorre el
árbol, emitiendo además la regla que cierra y una traza.

El fundamento también es determinista: el artículo del derecho sale de un mapa
cerrado y el de la decisión lo pone la regla. Ni uno ni otro los elige el
modelo, así que **no puede inventar una norma** en ese campo.

## El motor puede callarse

Ante un hecho dudoso **no** activa causal de improcedencia —el error caro en un
triaje no es sugerir una vía de más, es cerrarle la puerta a quien sí tenía
mecanismo—. Pero eso no es lo mismo que responder cuando **no hay caso**: una
consulta de inversión, una pregunta de examen o un pronóstico sobre lo que
hará una EPS no son triajes con un dato incierto.

Así que al extractor se le hace una pregunta más, **de hecho**: ¿hay una
situación propia del solicitante, con accionado identificable y una orden que
pedir? Si no la hay, el brazo emite la abstención del formato.

La pregunta está definida **una vez** (`schema.PREGUNTA_TRIABLE`) y la usan los
tres brazos que deciden con el motor; el default es **triable**, porque una
abstención por omisión sería exactamente el error caro. Se activó **8 veces en
130 casos**.

Un caso se deja fuera a propósito: la investigación arancelaria de la DIAN
(`AB54`) tiene accionado y pretensión, así que pasa el criterio. Cazarla
exigiría un filtro de «materia no constitucional», que es una competencia
jurídica y no un hecho — justo el tipo de juicio que este proyecto le quita al
modelo.

---

# 6 · Los cuatro brazos

Sobre los **103 casos comunes** a los cuatro:

| | brazo | acierto jurídico | IC 95% | macro-F1 | gold | adversarial |
|---|---|---|---|---|---|---|
| 1 | fine-tuned solo (M1) | 0.7184 | [0.631, 0.806] | 0.7919 | 0.781 | 0.615 |
| 2 | fine-tuned + RAG ingenuo | 0.5922 | [0.495, 0.689] | 0.5772 | 0.781 | 0.282 |
| 3 | fine-tuned + RAG avanzado | 0.6019 | [0.515, 0.689] | 0.6053 | 0.688 | 0.462 |
| 4 | **agente + reglas** | **0.7282** | [0.641, 0.816] | 0.6858 | 0.688 | **0.795** |

## La tesis queda sin respaldo, y el reporte lo dice solo

El brazo 4 queda primero en el agregado — **y su intervalo se solapa con los
tres restantes.** La tabla no sostiene que sea mejor que ninguno de ellos.

Esa frase no está escrita a mano: la dicta `metricas.ic_se_solapan()`
comparando intervalos, y el reporte **se retracta solo** cuando una corrida
los mueve. Ya pasó.

## Ganadores por estrato, que es donde está el hallazgo

```
agregado      4 · agente + reglas
gold          1 · fine-tuned solo (M1)
adversarial   4 · agente + reglas
```

El agregado está dominado por los gold, así que afirmar un «mejor brazo» único
esconde lo interesante:

**En el estrato adversarial el reparto es 79.5% / 61.5% / 46.2% / 28.2%.** El
RAG ingenuo pierde **33 puntos** respecto al brazo 1 en las trampas, y el
agente con motor gana 18. El RAG **ayuda en lo rutinario y estorba en las
trampas**, que es exactamente lo contrario de lo que M3 fue a comprobar.

Con n=39 en ese estrato, un caso vale 2.6% y `por_tipo` no publica IC: la
comparación no viene con ancho y no hay que sobreleerla.

## Costos

| brazo | llamadas | tokens/caso | fuente |
|---|---|---|---|
| 1 | — | — | reutiliza M1 |
| 2 | 130 | 2 190.8 | tokenizador |
| 3 | 130 | 2 149.4 | tokenizador |
| 4 | 369 | 13 090.6 | api_usage |

El brazo 4 cuesta **6 veces** más tokens por caso. La fuente va declarada
porque no es la misma: los brazos locales los cuenta el tokenizador, el agente
los trae de la API. Antes salían `null` y la tabla no decía que no se habían
medido.

---

# 7 · RAGAS, propio y de librería

Las tres métricas (`faithfulness`, `context_precision`, `context_recall`) se
calculan de dos formas: **exacta** —comprobando si cada cita está respaldada
por el contexto— y **con juez** —preguntándole a un LLM—.

| brazo | faithfulness exacta | context_precision | context_recall |
|---|---|---|---|
| 2 · RAG ingenuo | 0.328 | 0.360 | 0.319 |
| 3 · RAG avanzado | 0.551 | 0.617 | 0.516 |
| 4 · agente + reglas | 0.350 | 0.508 | 0.563 |

## El cruce: ¿los aciertos vienen del retrieval?

`m3_cruce.csv` cruza RAGAS con el harness caso por caso. Los aciertos con
`context_recall = 0` son aciertos que **no** vienen de la búsqueda. En el
brazo 4 la explicación es el motor de reglas, y hay que decirlo: el mérito es
del art. 6, no de la recuperación.

## La librería real: cuatro corridas sin medirla

El contraste contra `ragas` no corrió en cuatro corridas, siempre con el mismo
error:

```
No module named 'langchain_community.chat_models.vertexai'
```

Durante tres se atribuyó a la versión de `ragas` y se pineó `ragas==0.2.15`. **La
cuarta salió idéntica**, así que esa hipótesis era falsa. La causa, reproducida
en un entorno aislado: `ragas/llms/base.py` línea 8 hace un import
**incondicional** de ese módulo, y `langchain-community` 0.4.x lo eliminó.
`0.3.27` es la última que lo tiene.

Está corregido y verificado en local —importan `evaluate`, `faithfulness`,
`LangchainLLMWrapper` y `ChatOpenAI` sobre Groq—, **pendiente de correr**. Las
métricas RAGAS que el reporte publica son implementación propia
(`src/ragas_eval.py`) y no dependen de la librería; lo que falta es el
contraste que diría si apuntan en la misma dirección.

---

# 8 · El presupuesto del agente

```
casos                     130
pasos_promedio            4.15     ← cota INFERIOR, ver abajo
casos_en_el_techo         65 (50%)
techo                     5 pasos
```

## La media está censurada por arriba

Un caso que se corta en el techo no aporta los pasos que **habría**
necesitado: aporta el techo. Así que `pasos_promedio` no estima «cuántos pasos
necesita el agente», estima una **cota inferior** de eso. Con la mitad de la
muestra tocando el techo, el artefacto lo cita así:

> `pasos/caso >= 4.15` (cota INFERIOR: 65 de 130 casos, 50%, se cortaron en el
> techo de 5 pasos)

Venía del 62%. El arreglo fue contar **pasos productivos**: una búsqueda cuyos
fragmentos ya estaban todos en las observaciones anteriores no cobra paso.

```
busqueda_sin_novedad      158
paso_no_cobrado           196
techo_iteraciones          24
llamada_repetida           38
casos_sin_ninguna_tool      7
abstencion_por_no_triable   8
```

`techo_iteraciones` es un contador aparte, y hace falta: «dar vueltas sin
aportar» y «necesitar más pasos» son cosas distintas y antes se contaban
igual. 24 casos los paró ese techo, no el presupuesto.

## El extractor no es determinista, y eso limita lo de arriba

Medido con `Agente.determinismo_extractor` —5 casos × 4 repeticiones, sin
caché, 20 llamadas reales—:

```
casos_estables                  0 de 5
tasa_estabilidad                0.0
extracciones_distintas_media    2.4
extracciones_distintas_maximo   3
```

A `temperature=0`, la misma entrada da hasta **3 extracciones distintas de 4**.
Y los hechos que bailan tienen patrón:

| hecho que varía | casos | ¿es de juicio? |
|---|---|---|
| `medio_eficaz` | 3 | **sí**, se pondera |
| `otro_medio_judicial` | 3 | no, se lee del texto |
| `titular_pide_lo_suyo` | 3 | **sí**, se pondera |
| `afectacion_individual` | 2 | no, se lee del texto |
| `dano_consumado` | 1 | no, se lee del texto |
| `perjuicio_irremediable` | 1 | **sí**, se pondera |

`reglas.HECHOS_DE_JUICIO` ya declaraba —**antes** de esta medición— que
`medio_eficaz`, `perjuicio_irremediable`, `titular_pide_lo_suyo` y
`continua_vulneracion` no se leen del relato: se **ponderan**. La
inestabilidad se concentra ahí (3 de esos 4 varían, el 54% de las
variaciones), lo cual es coherente con la taxonomía del proyecto y no con un
fallo del prompt.

**Pero no se agota ahí**, y decir que solo varían las ponderaciones sería
sobreleer el dato: `otro_medio_judicial`, `afectacion_individual` y
`dano_consumado` también bailan, y esos están en el texto o no están.

Consecuencia: **toda cifra del brazo 4 que dependa de una sola corrida es una
tirada**, sobre todo el F1 de las clases con soporte pequeño.

---

# 9 · Dónde falla el sistema

## `accion_cumplimiento` y `accion_popular` en el brazo 4

F1 por clase del brazo 4:

```
habeas_corpus          0.9333
tutela                 0.7609
via_ordinaria          0.7606
accion_cumplimiento    0.5455
accion_popular         0.4286   ← la peor
```

Y la causa está **localizada**. Los 3 falsos positivos de `accion_popular` son
**todos** casos de `accion_cumplimiento`. En las trazas, `derecho_colectivo` es
un **predictor perfecto** del fallo: los 4 casos donde sale `True` son
exactamente los 4 que se desvían; los 4 donde sale `False` aciertan todos. El
motor no tiene nada que ver — es determinista y dadas esas premisas emite lo
que debe.

La comparación decisiva, con `data/validar_extractor.py` (mismos 8 casos):

| | `derecho_colectivo=True` | vía correcta |
|---|---|---|
| **extractor solo**, sin bucle | **0–1 de 8** | **6–8 de 8** |
| **brazo 4**, con bucle | **4 de 8** | **4 de 8** |

**El prompt del extractor funciona; el bucle de búsqueda lo deshace.** La
hipótesis es que recuperar artículos de la Ley 472 empuja
`derecho_colectivo=True` en casos de incumplimiento. Es la misma dirección que
el hallazgo central de M3 —el RAG estorba en las trampas— localizada en un
mecanismo. Con n=1 en el lado del bucle es sugerente, no probado.

## Limitaciones, sin adornos

- **El corpus tiene 69 fragmentos.** Cubre los casos de evaluación y no la
  casuística real de la tutela colombiana. Está sesgado hacia procedimiento.
- **Eval: 109 casos en el compartido y 21 en el de M3.** Con ese tamaño una
  diferencia de 5 puntos está dentro del ruido. El intervalo de cada scorecard
  es lo que lo dice — no el orden de la tabla.
- **Las etiquetas las puso un equipo sin formación jurídica.** 142 de las 160
  del dataset las deriva el motor de reglas —todas menos las 18 de abstención—,
  lo que las hace **auditables, no correctas**. Ya apareció un error así.
- **El brazo 4 depende de que la extracción sea correcta.** Si el LLM se
  equivoca al decir si existe otro medio judicial, la regla aplica
  impecablemente sobre un hecho falso. La decisión es **auditable**, que no es
  lo mismo que correcta. Y el extractor varía entre llamadas.
- **La abstención del brazo 4 se mide con n=6.** El criterio se escribió
  sabiendo que esos seis casos existen. Lo que sí se puede falsar es el otro
  lado: `abstencion_indebida` sobre los casos con respuesta correcta.
- **El contraste con la librería `ragas` no ha corrido.** El arreglo está
  verificado en local; la cifra no existe.
- **Esto no es apto para uso real.** Es un ejercicio académico. Un sistema que
  decide si alguien accede a la justicia necesita validación de abogados, y la
  que hay cubre el gold y 25 respuestas, no el sistema.

---

Anterior: **[M2 · Evaluación del modelo](M2-‐-Evaluación-del-Modelo)**
