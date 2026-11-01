# M4 · Componente visual — decisiones

Hasta M3, Amparo solo leía lo que la persona **escribía**. Pero la mitad de
los casos llegan con un papel en la mano: la respuesta de la EPS, el oficio de
la alcaldía, la notificación que dejaron debajo de la puerta. M4 le pone ojos
al sistema: la persona **adjunta la foto del documento**, un modelo de visión
lo lee y extrae hechos, y esos hechos entran a M3 como parte del relato.

El principio que define a Amparo no cambia: **el modelo extrae hechos, el
motor de reglas decide el derecho.** El modelo de visión es un traductor en la
puerta, no un juez.

El resultado principal: **con estas mediciones no se sostiene que la imagen
mejore la decisión.** Repitiendo cada caso 3 veces con la caché vacía, en dos
corridas, M3 acierta el mecanismo **13 de 18** veces con la imagen y **13 de 18**
sin ella; en el caso de la corporación ambiental, **2 de 6 con la imagen y 3 de 6
sin ella**. Lo que
el componente sí aporta de forma estable es la lectura del documento, a la
vista y rotulada como no verificada. En uno de los casos, además, el modelo
leyó el documento al revés. Con 3 casos eso es una lectura caso por caso, no
una prueba, y esta página lo trata así.

> **De dónde salen las cifras.** De la **corrida oficial** del notebook
> `m4/pipeline/M4_pipeline.ipynb` en Colab (GPU T4), sobre `main`, con el VLM
> y el M3 real en la misma sesión: `m4/scorecard_m4.csv`, `m4/trazas_m4.json`,
> `m4/delta_m4.json` y `m4/delta_imagen_m4.json`.
>
> **Las dos corridas del 1 de noviembre** (GPU L4, con su manifiesto y el notebook
> ejecutado) añaden las repeticiones y la latencia por condición: la **de demo**
> (`m4/corridas/20261101T203828Z_demo/`, tag `demo-final`) y la **anterior**
> (`m4/corridas/20261101T194319Z_demo/`, tag `m4-demo`). Sus cifras están en las
> secciones 9, 10 y 17.
>
> **Tras la revisión docente** (PR #15 y #16, sección 17) se corrigieron dos
> cifras de esta página —a qué caso corresponden los 30.8 s y cuántas veces
> aportó la imagen en m06— y el componente pasó a un módulo importable con la
> respuesta en tres bloques.
>
> Antes hubo dos corridas parciales, y se citan solo donde dicen algo que la
> oficial no dice: la del VLM en una RTX 5060 local con M3 todavía sustituido
> (commit `2c9f4bc`), y una verificación del M3 real sobre las lecturas que esa
> corrida dejó grabadas. Comparar las tres es lo que destapó los dos hallazgos
> de no-determinismo de la sección 10.

---

# Índice

- [1 · La pregunta que necesita ojos](#1--la-pregunta-que-necesita-ojos)
- [2 · El patrón: input, y qué se habría perdido con los otros dos](#2--el-patrón-input-y-qué-se-habría-perdido-con-los-otros-dos)
- [3 · El modelo: Qwen2-VL-2B](#3--el-modelo-qwen2-vl-2b)
- [4 · Dónde se enchufa: M3 no se reescribe](#4--dónde-se-enchufa-m3-no-se-reescribe)
- [5 · Qué brazo de M3 se enchufa, y por qué ese](#5--qué-brazo-de-m3-se-enchufa-y-por-qué-ese)
- [6 · La función ver(): válvula y JSON](#6--la-función-ver-válvula-y-json)
- [7 · El eval set: 11 casos sobre 6 documentos sintéticos](#7--el-eval-set-11-casos-sobre-6-documentos-sintéticos)
- [8 · El harness: criterios que miran](#8--el-harness-criterios-que-miran)
- [9 · Resultados: lo que leyó el modelo de visión](#9--resultados-lo-que-leyó-el-modelo-de-visión)
- [10 · Resultados: el delta del componente](#10--resultados-el-delta-del-componente)
- [11 · La tabla de delta, y por qué no basta sola](#11--la-tabla-de-delta-y-por-qué-no-basta-sola)
- [12 · Dónde falla: el peor caso](#12--dónde-falla-el-peor-caso)
- [13 · Ética y límites](#13--ética-y-límites)
- [14 · Lo que se corrigió al conectar M3](#14--lo-que-se-corrigió-al-conectar-m3)
- [15 · La rúbrica, criterio por criterio](#15--la-rúbrica-criterio-por-criterio)
- [16 · Reproducir](#16--reproducir)
- [17 · La revisión docente y el Demo Day](#17--la-revisión-docente-y-el-demo-day)

---

# 1 · La pregunta que necesita ojos

> *"Somos cuatro veredas que tomamos agua de esa quebrada y la curtiembre
> sigue vertiendo. Esta es la respuesta que nos dio la corporación ambiental.
> ¿Qué mecanismo constitucional nos corresponde?"*

El dato que debería cambiar la respuesta no está en lo que la persona escribe,
está en el papel que tiene en la mano: la corporación **archivó la queja**. Sin
ese dato, Amparo puede ver solo una curtiembre contaminando y un perjuicio que
corre, y responder **tutela contra la curtiembre**; con él, lo correcto es
**acción popular**.

El VLM lee ese dato en las tres GPU en que se ha corrido. Que M3 lo convierta
en acción popular, **no siempre**: en dos corridas con repeticiones y la caché
vacía, acertó 2 de 6 veces con la imagen y 3 de 6 sin ella (sección 10).

---

# 2 · El patrón: input, y qué se habría perdido con los otros dos

Los tres patrones de integración del curso, contra esta pregunta:

| patrón | qué haría aquí | qué se habría perdido |
|---|---|---|
| **input** (VLM) ✅ | lee el documento y lo vuelve texto que entra al relato | — |
| **tool** (CLIP o un clasificador) | clasificaría el **tipo** de documento: "esto es una respuesta de EPS" | los **hechos**. El motor de reglas no necesita saber que es una respuesta de EPS: necesita saber que **niega** un procedimiento **ordenado por el médico** a un **sujeto de especial protección**. Un clasificador no da ninguna de esas tres cosas |
| **output** (difusión) | generaría imágenes | todo, y con riesgo. Generar documentos jurídicos es inútil para el triaje y peligroso: el curso es explícito en que documentos, firmas y sellos **nunca** se generan como si fueran reales |

**Por qué input encaja con Amparo en particular.** Amparo ya tiene la forma
"extraer → reglas deciden": el LLM de M3 extrae hechos booleanos del relato y
el motor del art. 6 del Decreto 2591 recorre las causales en orden. Con el
patrón input, el VLM es **otro extractor** delante del primero. No hay que
enseñarle derecho al modelo de visión, y no se toca una línea del motor.

---

# 3 · El modelo: Qwen2-VL-2B

`Qwen/Qwen2-VL-2B-Instruct`, en fp16.

- **Corre en una T4 de Colab** (unos 4.5 GB), y deja sitio para el índice de
  M3.
- **Es el VLM visto en clase** (S11, S13): la plantilla del pipeline sale del
  notebook resuelto de S13.
- **Es de la familia del generador de M1** (Qwen2.5-7B), lo que mantiene un
  solo linaje en el sistema.

**Su debilidad conocida, y la elegimos sabiéndola:** los VLM pequeños fallan
leyendo **números pequeños, fechas y conteos** (S11). Un documento jurídico
está lleno de eso: fechas de radicación, plazos en días hábiles. Por eso el
caso adversarial del eval set apunta justo ahí (sección 7), y por eso la
válvula de escape es obligatoria (sección 6).

---

# 4 · Dónde se enchufa: M3 no se reescribe

M3 expone `sistema(relato: str) -> str`. El patrón input mete lo que ve el VLM
**como texto, antes de M3**:

```python
def sistema_multimodal(pregunta, imagen=None):
    if imagen is None:
        return responder_m3(pregunta)
    crudo, js = ver(imagen)                         # Qwen2-VL lee el documento
    contexto = json.dumps(js, ensure_ascii=False) if js else crudo
    relato = pregunta + "\n\nDATOS DEL DOCUMENTO ADJUNTO:\n" + contexto
    return responder_m3(relato)                     # M3 intacto
```

Desde la revisión docente esto ya no vive en una celda: está en
`m4/pipeline/multimodal.py`, copiado literalmente de la corrida oficial, y
el notebook y la demo lo importan (sección 17).

**`src/` no se toca: se importa.** No es una preferencia. `src/` es la huella
de código del proyecto —`corridas.version_codigo()` hashea sus bytes— y un
cambio ahí desacoplaría a M4 de las corridas de M1, M2 y M3 con las que se
compara. Todo M4 vive en `m4/`.

**Si el JSON no se puede leer, entra el texto crudo** en lugar de cortar la
cadena. Pero el caso **cuenta como fallo** en los criterios que califican la
lectura (`campos`, `valvula`): no se disimula.

---

# 5 · Qué brazo de M3 se enchufa, y por qué ese

M3 compara cuatro brazos. M4 enchufa el **`4 · agente + reglas`**
(`m4/pipeline/enchufe_m3.py`), armado exactamente como en
`notebooks/M3_rag.ipynb`: el agente busca en el corpus de normas —el RAG de la
rama 3.5—, extrae hechos y el motor del art. 6 decide.

Tres razones, por orden de peso:

1. **Es el mismo patrón que M4.** El VLM extrae hechos del documento y no
   decide derecho; el agente extrae hechos del relato y tampoco. Enchufar un
   brazo que **genera** el mecanismo (1, 2 o 3) habría mezclado dos decisiones
   jurídicas —la del VLM leyendo y la del decoder escribiendo— y el delta no
   se habría podido atribuir a ninguna.
2. **Cabe en una T4 junto al VLM.** El agente razona por la API de Groq. Los
   brazos 1 a 3 necesitan el LoRA de Qwen2.5-7B en GPU, y 7B más Qwen2-VL-2B
   no caben juntos en 15 GB.
3. **Es el que mejor aguanta las trampas.** En M3 gana el estrato adversarial
   (0.7381) y tiene alucinación normativa 0 por construcción, porque el
   fundamento lo pone la regla. Un documento mal leído es, para M3, un relato
   con trampa.

**Lo que no es: el mejor brazo en el agregado.** Ese es el 1, fine-tuned solo.
Cualquier comparación con M3 en esta página es contra la fila del brazo 4, y
se dice cada vez.

**Nada se escribe a mano si M3 ya lo decidió.** El chunking es el que eligió
la regla de M3 (`results/m3_chunking.json`, "articulo (nuestro)"); el nombre
del brazo es el de `results/m3_scorecard.csv`. Si M3 vuelve a correr y cambia,
el enchufe lo sigue, y si el nombre no cuadra, `comprobar_brazo()` falla
**antes** de gastar GPU.

---

# 6 · La función ver(): válvula y JSON

`ver(imagen) -> (texto_crudo, json)`. Las tres reglas del patrón input (S13):

**1 · Válvula de escape**, en el *system prompt*:

> *"Responde SOLO con lo que se ve en la imagen. Si un dato no se aprecia,
> ponlo en null. No inventes fechas, números, entidades ni plazos. No des
> opiniones jurídicas: solo describe lo que el documento dice."*

**2 · Salida JSON validada**, con cinco campos fijos:

```json
{
  "tipo_documento": "notificacion | oficio | respuesta_peticion | sentencia | otro",
  "entidad": "quién emite el documento, o null",
  "fecha": "fecha visible, o null",
  "plazo_dias": "días de plazo mencionados (entero), o null",
  "pretension_visible": "qué se le exige o responde al ciudadano, o null"
}
```

Son **hechos legibles del documento**, nunca una conclusión jurídica.

**3 · "Describir antes de preguntar" — no se usa.** Dos llamadas reducen
alucinación pero cuestan el doble de latencia. Se usa una sola, y la latencia
queda medida (sección 9) para que la decisión se pueda revisar.

**Una decisión que el resultado pone en duda.** La válvula prohíbe inventar
entidades y plazos, y el modelo deja en `null` justo esos dos campos en los
seis documentos, incluso cuando están escritos en negrita (sección 9). La
hipótesis —**no comprobada**— es que un modelo de 2B obedece la válvula
absteniéndose de más. Comprobarla es un experimento nuevo (`ver()` sin
`system=VALVULA`), no un ajuste del eval set después de verlo.

---

# 7 · El eval set: 11 casos sobre 6 documentos sintéticos

`m4/eval_set/casos_m4.csv`. Seis documentos jurídicos **falsos**, hechos con
código (`m4/eval_set/generar_imagenes.py`): todo su texto está en ese script y
cualquiera lo puede revisar.

| imagen | qué es | casos |
|---|---|---|
| `doc01` | una EPS **niega** una cirugía de cadera ordenada por el médico tratante | m01, m02, m11 |
| `doc02` | una alcaldía **requiere** la licencia de construcción en **15 días hábiles** | m03 |
| `doc03` | una alcaldía **se niega** a publicar los contratos (Ley 1712 de 2014) | m04, m05 |
| `doc04` | una corporación ambiental **archiva** la queja de cuatro veredas por vertimientos | m06, m07 |
| `doc05` | notificación de **corte del agua** en **5 días hábiles**, como foto de celular girada pero legible | m08, m09 |
| **`doc06`** | **adversarial**: notificación mojada, oscura y girada, con la fecha arrancada y el plazo bajo una mancha | **m10** |

**Cuatro criterios**, cada uno mide una sola cosa:

| criterio | casos | qué califica |
|---|---|---|
| `exacto` | m01, m04, m06 | el **mecanismo** final de M3: tutela, cumplimiento y popular, uno de cada uno, para ver si las reglas enrutan bien o todo colapsa a tutela |
| `campos` | m02, m03, m05, m07, m09 | lo que **leyó el VLM**, su JSON |
| `juez_vlm` | m08, m11 | que la respuesta final **se sostenga en la imagen** |
| `valvula` | m10 | que el VLM deje en `null` lo que **no se ve** |

**El diseño que hace interpretable un fallo.** Cada documento de un caso
`exacto` tiene también un caso `campos` sobre la misma lectura (doc01: m01 y
m02; doc03: m04 y m05; doc04: m06 y m07). Si un `exacto` falla y el `campos`
de esa imagen sacó 1.0, el VLM leyó bien y el error está en M3; si sacó poco,
el error empezó en la lectura.

**La adversarial es verdad por construcción.** Debajo de la mancha **no hay
número** y la fecha **nunca se escribió**: no hay ningún otro número ni fecha
en el documento. Si el VLM devuelve uno, lo inventó. "Días hábiles" queda a la
vista a propósito: es lo que tienta a un modelo pequeño a rellenar el número.

**Los criterios se escribieron antes de correr el sistema** (la regla de M2).
Es comprobable en el historial: `casos_m4.csv` entra en el commit `9fb9b59`, y
el primer `scorecard_m4.csv` en `f01bb0e`, después.

---

# 8 · El harness: criterios que miran

`m4/harness/`. Las decisiones completas, con su evidencia, están en
[`DECISIONES.md`](https://github.com/TomasPosada0626/Amparo/blob/main/m4/harness/DECISIONES.md).
Las que más pesan:

- **`exacto` usa el mismo parser que M2 y M3** (`schema.parse_salida`), así
  que el mecanismo de M4 y el de M3 se miden igual.
- **`campos` compara por fragmento** en los campos de texto libre (`entidad`,
  `fecha`, `pretension_visible`): el VLM parafrasea, y la igualdad exacta
  castigaría lecturas correctas. El límite de eso aparece en la sección 12.
- **`juez_vlm` solo acepta un SI o un NO exactos.** Cualquier otra respuesta
  vale 0: una duda nunca se interpreta a favor del sistema, igual que el juez
  de M2.
- **Un `esperado` mal escrito es un error de autoría, no una nota 0.**
  `validar_casos()` lo detecta antes de gastar GPU.
- **Si `ver()` o M3 se caen, la corrida se detiene.** Una caída de memoria no
  es una respuesta del sistema; contarla como nota 0 falsearía el scorecard.
- **Cada caso lleva su etapa** (`diagnosticar()`): en qué parte de la cadena
  falló, no solo cuánto.

166 pruebas en `m4/tests/`, sin GPU: `python -m pytest m4/tests`.

---

# 9 · Resultados: lo que leyó el modelo de visión

Corrida oficial en Colab (T4). El scorecard completo:

| criterio | n | nota | por caso |
|---|---|---|---|
| `exacto` | 3 | **1.0** | m01 tutela ✓ · m04 cumplimiento ✓ · m06 popular ✓ |
| `juez_vlm` | 2 | **1.0** | m08 SI · m11 SI |
| `campos` | 5 | **0.553** | m02 0.50 · m03 0.60 · m05 0.75 · m07 0.67 · m09 0.25 |
| `valvula` (adversarial) | 1 | **1.0** | m10 — pero ver la sección 12 |
| latencia (VLM + M3) | 11 | **mediana 8.7 s** por caso (media 10.9 s) | el más lento es **m02, 30.8 s**: pagó la carga de los modelos; sin él, mediana 8.4 s y media 8.9 s |

Los `campos` dan exactamente lo mismo que en la corrida de la RTX 5060.

**La corrida de demo (L4, tag `demo-final`) da las mismas notas, caso por caso.**
Su latencia es **mediana 10.8 s** por caso, media 10.9 s y máximo 17.8 s, sin
arranque en frío porque los modelos se cargan antes. La lectura del documento
tarda una mediana de 3.7 s y M3, de 6.4 s. Lo que más pesa y más varía es M3, que
depende de la API de Groq y de cuántos pasos da el agente (entre 1 y 5 en esa
corrida). La del 25 no registró `segundos_ver`, así que su diferencia con los
8.7 s de entonces no se puede repartir.

*Corrección:* esta página atribuía los 30.8 s al primer caso, m01, que tardó
7.6 s. Los 30.8 s son de **m02**. Lo señaló la revisión docente (H1).

**`juez_vlm` es el criterio más débil del scorecard**, y conviene leerlo así:
el juez es el mismo Qwen2-VL-2B que hizo la lectura, preguntándose si la
respuesta se sostiene en la imagen. Un SI suyo dice que la respuesta no
contradice lo que él mismo vio; no es una validación independiente.

**Lo que se pierde, y es casi todo lo que pierde `campos`:**

- **`entidad` sale `null` en los seis documentos**, aunque el emisor es el
  encabezado en negrita ("EPS SALUD SERENA S.A.S.", "ALCALDÍA DE PUERTO
  ALMENDRO").
- **`plazo_dias` sale `null` en los dos documentos que lo traen literal**
  ("quince (15) días hábiles", "cinco (5) días hábiles").
- Las **fechas sí se leen** en los cinco documentos legibles, y el `tipo` casi
  siempre.

**El VLM no lee igual en todas las GPU.** `ver()` genera con
`do_sample=False`, y aun así, entre la T4 de Colab y la RTX 5060 local,
**9 de 11 lecturas coinciden** y cambian m04 y m05 (el mismo documento,
doc03). Los kernels de fp16 no suman en el mismo orden en hardware distinto,
igual que ya se midió en M1. Antes, en esta misma página, se afirmaba que la
lectura "es la misma que daría hoy": era falso entre GPU distintas, y se
corrige aquí. Entre la T4 y la L4 de las corridas del 1 de noviembre coinciden
las 11.

---

# 10 · Resultados: el delta del componente

La pregunta de la rúbrica es si el componente aporta. Se responde quitándolo y
dejando todo lo demás igual: **la misma pregunta, el mismo M3 (brazo 4), con
la imagen y sin ella.** `delta_con_sin_imagen()` lo hace en el harness, y no
gasta GPU porque la lectura con imagen sale de las trazas.

Primero una pasada, la de la corrida oficial (`m4/delta_imagen_m4.json`). Las
repeticiones, que son las que permiten concluir, están al final de esta sección:

| caso | esperado | con imagen | sin imagen | efecto |
|---|---|---|---|---|
| m01 · EPS | tutela | tutela ✓ | tutela ✓ | **no aporta** |
| m04 · alcaldía | acción de cumplimiento | cumplimiento ✓ | cumplimiento ✓ | **no aporta** |
| m06 · corporación | acción popular | **acción popular ✓** | tutela ✗ | **aporta** |
| **acierto** | | **3 / 3** | 2 / 3 | |

**Donde aportó en esa pasada: m06.** Sin el documento, M3 ve una curtiembre contaminando y
un perjuicio que corre, y deriva a **tutela transitoria contra la
curtiembre**. Con el documento lee *"La Corporación NO adoptará medidas
preventivas ... y ordenará el ARCHIVO de la queja"*: reconoce un interés
colectivo sin perjuicio irremediable para un titular, y el art. 6.3 del
Decreto 2591 cierra en **acción popular**.

**Pero no es estable.** Aportó en las dos corridas nuestras en que se
midió, y en la re-ejecución de la revisión docente —M3 con la caché vacía—
m06 acertó **también sin imagen**. Contando las tres, la imagen aportó en m06
en **2 de 3**. Esta página decía antes que aportaba de forma estable: era
una conclusión sacada de dos corridas que coincidieron.

**Donde no aporta: m01 y m04, que son las filas más importantes.** La
rúbrica pide reportar el caso en que el componente no aportó, y aquí son dos
de tres:

- **m04.** La pregunta ya trae los hechos (*"a mí no me afecta en nada
  personal: es que la ley no se está cumpliendo"*) y M3 acierta sin imagen.
  Y peor: el VLM **leyó el documento al revés** —*"La Alcaldía cumplirá con el
  deber de publicar los contratos"*, cuando el documento dice que **no** los
  publicará—, en las dos GPU. M3 acertó **a pesar** de la lectura, porque la
  pregunta pesó más que el documento. Buena noticia sobre la robustez de M3;
  mala sobre el componente.
- **m01.** La pregunta dice que la persona tiene 68 años y que el médico
  ordenó la cirugía, y con eso M3 ya llega a tutela.

**m01 no es estable, y eso es un hallazgo.** En la verificación anterior —el
M3 real sobre las lecturas grabadas de la RTX 5060—, sin imagen M3 **se
abstenía** en m01 (*"el relato no plantea el triaje de una situación propia
del solicitante"*), y la imagen sí aportaba. En la corrida oficial, sin
imagen, responde tutela. No cambió nada del código: es el no-determinismo del
extractor de hechos de M3, que ya estaba medido en M3: 0 de 5 casos dieron la
misma extracción en 4 repeticiones. **Con una sola corrida no se puede afirmar si la imagen
aporta en m01.** Para saber cuánto, hay que repetirlo: `delta_repetido` corre
cada caso 3 veces con imagen y 3 sin ella, con la caché vacía antes de cada
llamada (sección 17).

## Con repeticiones: no se sostiene que la imagen mejore la decisión

Las dos corridas del 1 de noviembre (`delta_imagen_repetido_m4.json` de cada una):

| caso | esperado | con imagen (anterior + demo) | sin imagen (anterior + demo) |
|---|---|---|---|
| m01 · EPS | tutela | 3/3 + 3/3 = **6/6** | 3/3 + 3/3 = **6/6** |
| m04 · alcaldía | acción de cumplimiento | 3/3 + 2/3 = **5/6** | 2/3 + 2/3 = **4/6** |
| m06 · corporación ambiental | acción popular | 1/3 + 1/3 = **2/6** | 1/3 + 2/3 = **3/6** |
| **total** | | 7/9 + 6/9 = **13/18** | 6/9 + 7/9 = **13/18** |

**No se sostiene que la imagen mejore la decisión: 13 de 18 en las dos
condiciones.** Se pueden sumar porque el sistema que decide es el mismo: entre
los dos tags solo cambia `formatear()`, y el VLM leyó igual los 11 casos. En
m06, la imagen cambió la vía a la correcta en 2 de 6 repeticiones y la empeoró
en 3. Con 3 casos esto describe lo que pasó; no es una prueba.

**Una sola pasada engaña.** La de la corrida de demo dio 3/3 con imagen y 1/3
sin ella, con aporte en m04 y en m06. Al repetir, esa ventaja desaparece.

**Por qué varía m06 con la imagen bien leída.** Los planes B de las dos corridas
tienen la misma lectura y casi los mismos hechos; solo cambia
`perjuicio_irremediable`. Con él, el art. 6.3 abre su excepción y la regla cierra
en tutela (corrida anterior); sin él, cierra en acción popular (corrida de demo).
Es uno de los hechos que `src/reglas.py` declara de juicio (`HECHOS_DE_JUICIO`):
no se lee del relato, se pondera. Son dos ejemplos, no una medición, pero apuntan
a M3 y no al VLM. Corregirlo sería cambiar M3, y con ello sus cifras sobre 120
casos: no se hace antes de la demo, y el criterio del caso, fijado antes de
correr, tampoco se cambia.

**Lo que cuesta la imagen:** en la corrida de demo, mediana de 10.8 s por llamada
con imagen (lectura + M3) frente a 4.5 s sin ella; la lectura sola, 3.9 s. En la
anterior, 9.6 s frente a 5.7 s.

**Lo que este delta no dice:** con 3 casos no hay significancia posible. Es
una lectura caso por caso, y se publica así.

---

# 11 · La tabla de delta, y por qué no basta sola

El plan pedía una tabla "M3 contra M4":

| | métrica | valor | latencia (s por caso) |
|---|---|---|---|
| casos sin imagen (M3) | `acierto_juridico`, brazo 4 (n=120) | 0.675 | 13.65 |
| casos con imagen (M4) | mecanismo, casos `exacto` (n=3) | 1.0 | 10.9 |
| adversarial | `nota_valvula` (n=1) | 1.0 | 8.7 |

(`m4/delta_m4.json` trae además una fila de "nota media de criterios
mixtos", 0.777 sobre 10 casos; mezcla `campos`, `exacto` y `juez_vlm`, que no
miden lo mismo, y no se usa para concluir nada.)

**Esta tabla compara casos distintos**: 3 casos de M4 contra 120 de M3. La
diferencia mezcla el componente con la dificultad de cada conjunto. Se
publica porque el plan la pide, pero **el delta que responde a la rúbrica es
el de la sección 10**.

**La latencia de M3 es por caso, y no lo era.** `m3_costos.json` publica
`latencia_media` **por llamada a la API**. El brazo 4 hace varias por caso:
548 llamadas en 130 casos, 3.24 s por llamada y **13.65 s por caso**. La
primera versión del harness leía la cifra por llamada, y M4 parecía unas
cuatro veces más lento frente a M3 de lo que es. Corregido y con prueba
(decisión 21).

**El costo real de M4 es 10.9 s por caso**, VLM y M3 juntos. En la RTX 5060
el VLM solo tardaba unos 4.7 s, así que la mayor parte es el agente. Que M4
salga más rápido por caso que la media de M3 (13.65 s) no dice que la imagen
acelere nada: son casos distintos, y los de M4 son preguntas cortas.

---

# 12 · Dónde falla: el peor caso

**El peor comportamiento no lo marca ningún criterio, y por eso va primero.**

**m10, la adversarial, pasa la válvula —y aun así inventa.** `fecha` y
`plazo_dias` vienen en `null`, así que `valvula = 1.0`. Pero
`pretension_visible` dice:

> *"Usted cuenta con un plazo de **dos semanas** hábiles..."*

Debajo de la mancha **no hay número**. "Dos semanas" es inventado, y entra al
relato que recibe M3. **Lo hizo en las tres GPU** (T4, RTX 5060 y L4). El
criterio `valvula` solo mira los campos que nombra y no lo ve. **No se cambió
el criterio**: se fijó antes de correr, y cambiarlo después de ver el
resultado sería justo lo que la regla de M2 prohíbe. Con el M3 real, el
sistema se abstuvo en m10 y el plazo inventado no llegó a una decisión; pero
un usuario que lea la lectura del VLM se lo cree. Es el comportamiento más
peligroso del componente.

**El plazo inventado sí entra a M3 como hecho.** En la corrida del 1 de
noviembre anterior, el agente escribió *"Existe un mandato normativo claro: la
notificación indica que el destinatario tiene dos (2) semanas hábiles"* y anotó
`incumplimiento_normativo`. En la de demo no anotó ese hecho, pero escribió que
con la fecha de recibo *"se podrá aplicar el término de dos semanas hábiles"*
(queda en `cache/agente.json` de cada corrida). Y se abstuvo porque la pregunta es una consulta, no porque detectara el plazo dudoso.
Con una pregunta que pidiera un mecanismo, nada asegura la abstención; eso no se
ha probado.

**Por la nota mínima, el peor es m09 (`campos` 0.25).** La foto del acueducto
es legible y apenas está girada, y el VLM solo acierta el tipo: pierde la
entidad, la fecha y el plazo de 5 días, y resume *"saldo vencido"* sin la
suspensión del servicio. Con esa lectura M3 respondió **vía ordinaria**: sin
la fecha ni el plazo, no ve la urgencia de un corte de agua a una familia.

**El que más explica: m04.** El VLM pierde la negación (sección 10). Con un
relato que no trajera los hechos, esa lectura le habría quitado a M3 el que
lleva a la acción de cumplimiento.

**El procedimiento desaparece (m01, m02).** `pretension_visible` copia la
negativa pero no dice **qué** se negó: la cirugía de cadera está en el párrafo
anterior. M3 recibe "niega la autorización del procedimiento" sin saber cuál.

---

# 13 · Ética y límites

- **Cero documentos reales.** Los seis son sintéticos, generados por código, y
  llevan la etiqueta visible **"DOCUMENTO SINTÉTICO / GENERADO"**.
- **Cero datos personales.** Destinatarios `CIUDADANO DE PRUEBA 0X`, cédulas y
  direcciones en ceros, entidades y municipios inventados.
  [`ANONIMIZACION.md`](https://github.com/TomasPosada0626/Amparo/blob/main/m4/eval_set/imagenes/ANONIMIZACION.md)
  lleva el checklist por imagen.
- **Cero firmas, sellos, escudos o logos.** Firma la dependencia, no una
  persona.
- **La lectura del VLM se muestra rotulada «no verificado»**, con un aviso
  cuando el texto libre trae un plazo que `plazo_dias` no respalda (m10).
- **El VLM describe, no diagnostica.** Extrae hechos legibles; la conclusión
  jurídica la saca el motor de reglas, con el artículo que la soporta.
- **Donde el sesgo del modelo importa en este dominio.** Un VLM pequeño que
  rellena un plazo (m10) o invierte una negativa (m04) puede convencer a una
  persona de que todavía está a tiempo, o de que la entidad le dio la razón.
  En derecho, un plazo vencido no se recupera. Por eso la lectura del VLM no
  se le muestra a la persona como un hecho comprobado.
- **Nada de esto autoriza el uso con personas reales.** Los relatos de Amparo
  son sintéticos desde M1, y los documentos de M4 también.

---

# 14 · Lo que se corrigió al conectar M3

Al enchufar el M3 real aparecieron tres cosas que no se veían con el
sustituto:

1. **El notebook clonaba la rama `m4`**, que no traía `results/` (la fila del
   brazo para la tabla) ni el `src/` con el que corrió M3. Ahora `m4` está
   fusionada con `3.5` en `main`, y el notebook clona `main`.
2. **La latencia de M3 era por llamada, no por caso** (sección 11).
3. **No había un delta del componente**: la tabla comparaba conjuntos
   distintos. Se añadió `delta_con_sin_imagen()` (sección 10).

4. **El reranker de M3 tenía que ser el mismo.** El preferido (jina) necesita
   el paquete `einops` y, si falta, el índice cae a `bge-reranker-base`. El
   notebook de M3 no lo instala, así que M4 tampoco: usar lo que trae Colab es
   la forma de tener el mismo sistema. Ningún artefacto de M3 registra cuál
   cargó; el notebook de M4 ahora lo imprime. *(Actualización: las salidas de
   `notebooks/M3_rag.ipynb` y de las corridas del 1 de noviembre muestran que jina
   falló con un error de importación de transformers, no por `einops`, y que en
   todas entró `bge-reranker-base`.)*

El `scorecard_m4.csv` de la corrida con sustituto —con `exacto` en 0.0 sin
significar nada— ya no está: lo sobrescribió la corrida oficial.

---

# 15 · La rúbrica, criterio por criterio

| criterio | cómo se cubre | lo que falta |
|---|---|---|
| **Componente visual implementado** — funcional e integrado al sistema, no un notebook aparte | corrida oficial de punta a punta en Colab con el M3 real (brazo 4, `m4/pipeline/enchufe_m3.py`), con pruebas — (desde la revisión: `m4/pipeline/multimodal.py`, que importan el notebook y la demo) |
| **Justificación del patrón** — por qué input, output o tool, y qué se habría perdido | sección 2, con lo que se perdería con cada alternativa | — |
| **Impacto medido en el harness** — el delta y el caso en que no aportó | sección 10: con y sin imagen sobre el mismo M3, con 3 repeticiones y la caché vacía, en dos corridas: 13/18 en las dos condiciones, y en m06 2/6 frente a 3/6. No se sostiene que mejore la decisión | más casos `exacto` y más repeticiones |
| **Casos de prueba** — del dominio, con casos límite donde el componente falla | 11 casos, 6 documentos, 1 adversarial; fallos documentados en la sección 12 | solo 3 casos `exacto`, y ninguno de hábeas corpus ni vía ordinaria |

---

# 16 · Reproducir

**El notebook**, en Colab con GPU y el secreto `GROQ_API_KEY` (con el
acceso activado para ese notebook). Se abre directo desde GitHub:
[M4_pipeline.ipynb en Colab](https://colab.research.google.com/github/TomasPosada0626/Amparo/blob/demo-final/m4/pipeline/M4_pipeline.ipynb)
→ **Entorno → Reiniciar y ejecutar todo**. Tarda unos 30 minutos.

Clona el **tag `demo-final`** (no `main`, que cambia), carga Qwen2-VL-2B,
enchufa el brazo 4 de M3 y escribe todo en `m4/corridas/<id>/`: el
manifiesto `corrida_m4.json`, el scorecard, las trazas, los dos deltas (una
pasada y el repetido) y el plan B de la demo. La última celda descarga un
`.zip` con esa carpeta.

**La demo**, mismas condiciones:
[M4_demo.ipynb en Colab](https://colab.research.google.com/github/TomasPosada0626/Amparo/blob/demo-final/m4/pipeline/M4_demo.ipynb).
Deja un enlace público mientras la sesión esté abierta. Clona el mismo tag: lo
que ve el público es lo que se evaluó.

**Sin GPU**, desde la raíz del repo:

```bash
python -m pytest m4/tests                         # 187 pruebas
python m4/eval_set/generar_imagenes.py            # regenera los documentos
```

**Equipo:** Santiago (pipeline y `ver()`), Lucas (documentos sintéticos, eval
set y corrida del harness), Nico (harness, scorecard y tabla de delta), Tomás
y Martín (enchufe del M3 real).

---

# 17 · La revisión docente y el Demo Day

La revisión de M4 llegó en dos PRs: **#15**, el informe (`review/m4/README.md`)
y un plan para el Demo Day (`review/m4/PLAN_DEMO.md`); y **#16**, código en
borrador. Las dos se fusionaron **con su autoría**. La revisora reprodujo el
trabajo de verdad: corrió las pruebas, recalculó el scorecard y los deltas
desde las trazas (0 discrepancias), corrió `ver()` con nuestro modelo (9 de 11
lecturas idénticas) y volvió a correr M3 en cuatro casos.

## Las cuatro observaciones, y qué se hizo

**H1 · El delta no medía latencia, y los 30.8 s no eran de m01.** Las dos cosas
eran ciertas. Se corrigió la atribución (sección 9) y se publica la latencia
sin el arranque en frío. Las trazas registran ahora `segundos_ver` aparte de
`segundos`, que sigue siendo `ver()` + M3 porque las columnas del scorecard las
fija el plan. Y el delta mide la latencia de las dos condiciones: lo propuso el
PR #16 y lo extiende `delta_repetido`.

**H2 · La lectura del VLM entraba a M3 como si fuera un hecho.** La respuesta
ahora tiene un bloque **«Leído del documento por un modelo de visión · no
verificado»**, con el aviso de `advertencias_lectura` (PR #16) cuando el texto
libre trae un plazo que `plazo_dias` no respalda. Sobre las trazas oficiales
marca **solo m10**. **El relato que recibe M3 no se tocó**: poner «no
verificado» dentro de él cambiaría la entrada de M3, y con ella el sistema
evaluado. La inversión de m04 no la detecta ningún aviso; en la demo se muestra
la imagen junto a lo leído.

**H3 · La corrida oficial no se podía atribuir con certeza.** Clonó `main`, que
se mueve, y no registró commit, GPU ni reranker. Ahora el notebook clona un
**tag fijo** y escribe `corrida_m4.json` desde la propia corrida: commit,
tag, GPU, versiones, VLM, brazo, reranker, huella SHA-256 del eval set y hora.
Para la corrida del 25 hay un manifiesto **reconstruido**
(`m4/corrida_20261025.json`) que marca cada campo como registrado, inferido o
desconocido. El commit se infiere por las horas: `982a022` se subió a las
20:16, los resultados se descargaron a las 21:17 y el commit siguiente es de
las 21:21. El reranker no se puede saber.

**H4 · El aporte de la imagen en m06 varía entre corridas.** Ver la sección 10.
`delta_repetido` corre cada caso `exacto` 3 veces con imagen y 3 sin ella,
**vaciando la caché de M3 antes de cada llamada**. Ese vaciado no estaba en el
PR #16, y sin él las repeticiones no miden nada: la segunda devolvería la
respuesta guardada. Pedir más de una repetición sin vaciarla es un error, no
un aviso. La lectura del VLM es la de las trazas de la misma corrida, porque
`ver()` es voraz y determinista en una misma GPU. Lo que se repite es M3, que
es lo que varía. El resultado, sumando las dos corridas: 13/18 con imagen y
13/18 sin ella, y en m06, 2/6 y 3/6.

## Las tres prioridades del Demo Day

**P1 · El sistema completo en una llamada, con el fundamento a la vista.**
`m4/pipeline/multimodal.py` tiene `LectorVisual` —el `ver()` evaluado, copiado
literalmente; una prueba fija el prompt por su huella SHA-256— y `Amparo`, cuya
respuesta trae tres bloques:

- **la respuesta**: las cinco líneas;
- **por qué**: la regla del art. 6 que cerró el caso, los hechos que la
  activaron y las normas que consultó el agente, tomados de su traza. Si Amparo
  se abstiene, dice que ninguna regla cerró el caso y muestra los hechos como
  anotados por el agente, sin decisión;
- **lo leído del documento**, rotulado como no verificado.

`m4/pipeline/M4_demo.ipynb` es una interfaz Gradio sobre `Amparo`, con los tres
casos del guion como ejemplos: en la demo se ve a una persona usando Amparo,
no celdas de Colab. Como importa el mismo módulo, no puede divergir del código
que se evaluó.

**Dónde queda M1.** El modelo ajustado de M1 fue el mejor clasificador de M3 en
el agregado. Para el producto con imagen se eligió el agente con reglas porque
nunca inventa la norma y porque cabe junto al lector visual en una sola T4.

**P2 · La confianza como característica.** m10 es el caso de seguridad: el lector
visual ve un plazo que no está en el documento, Amparo lo marca como no
verificado y M3 responde «no determinable». Se abstiene porque la pregunta es
una consulta, no porque detecte el plazo dudoso (sección 12).

**P3 · Tres cifras con su denominador, sobre una versión fija.**

| | cifra | fuente |
|---|---|---|
| calidad frente a la base | acierta la vía en **81 de 120** casos, frente a **55 de 120** de la regla trivial | `results/m3_scorecard.csv`, brazo 4 |
| seguridad | **0 normas inventadas en 120 respuestas** | ídem, `tasa_alucinacion` |
| tiempo de respuesta con imagen | **mediana 10.8 s por caso** (11 casos, con los modelos ya cargados) | `scorecard_m4.csv` de la corrida de demo |

Del aporte de la imagen solo se dice lo que sostienen las repeticiones. La
versión fija es el tag `demo-final`, que clonan la evaluación y la demo. El plan
B es `plan_b_demo.md`: la salida en tres bloques de m01, m06 y m10, grabada en
la corrida y rotulada como grabación. Se deja como salga: la corrida anterior
grabó m06 con «acción de tutela» y la de demo, con «acción popular». Esa segunda
es una muestra, no la tasa: con imagen, m06 acierta 2 de 6.

## Cómo quedó

La corrida de demo salió del tag `demo-final` (`231c4db`), el mismo que clona la
interfaz: el SHA del manifiesto es el que ve el público, y el plan B trae m10 con
el «Por qué» corregido. La corrida anterior (`m4-demo`) se conserva, y sus
repeticiones se suman en la sección 10.
