# M4 · Componente visual — decisiones

Hasta M3, Amparo solo leía lo que la persona **escribía**. Pero la mitad de
los casos llegan con un papel en la mano: la respuesta de la EPS, el oficio de
la alcaldía, la notificación que dejaron debajo de la puerta. M4 le pone ojos
al sistema: la persona **adjunta la foto del documento**, un modelo de visión
lo lee y extrae hechos, y esos hechos entran a M3 como parte del relato.

El principio que define a Amparo no cambia: **el modelo extrae hechos, el
motor de reglas decide el derecho.** El modelo de visión es un traductor en la
puerta, no un juez.

El resultado principal, medido sobre las mismas preguntas con y sin imagen:
**la imagen aporta en 2 de los 3 casos donde se mide el mecanismo, y en el
tercero no aporta nada** —la pregunta ya traía los hechos, y además el modelo
leyó el documento al revés—. Con 3 casos eso es una lectura caso por caso, no
una prueba, y esta página lo trata así.

> **De dónde salen las cifras.** Hay dos fuentes, y no se mezclan:
>
> - **Lo que leyó el modelo de visión** (`campos`, `valvula`, latencia de
>   `ver()`): la corrida del 2026-10-25 en la rama `m4`, commit `2c9f4bc`,
>   en una RTX 5060 local (no una T4 de Colab), con M3 todavía **sustituido**.
>   Esos criterios califican al VLM y no dependen de M3, así que valen.
> - **Lo que decidió M3 con esa lectura** (`exacto`, el delta con y sin
>   imagen): el **M3 real** (brazo 4) aplicado a las lecturas que el VLM dejó
>   grabadas en `m4/trazas_m4.json`. Como `ver()` genera con
>   `do_sample=False` y no recibe la pregunta, su lectura de cada imagen es la
>   misma que daría hoy.
>
> **La corrida oficial de punta a punta** —VLM y M3 real en la misma sesión de
> Colab, y la única que califica `juez_vlm`— es la del notebook
> `m4/pipeline/M4_pipeline.ipynb` sobre `main`. Cuando exista, manda sobre
> esta página.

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

---

# 1 · La pregunta que necesita ojos

> *"Me llegó esta respuesta de mi EPS. Tengo 68 años y el ortopedista me
> ordenó esa cirugía. ¿Qué mecanismo constitucional me corresponde?"*

Sin la imagen, esa pregunta no se puede triar: no dice **qué** negó la EPS ni
**por qué**. Medido con el M3 real (sección 10), sin el documento el sistema
se abstiene —*"el relato no plantea el triaje de una situación propia del
solicitante"*—, y con el documento responde **tutela**.

Es la pregunta que justifica el componente: el dato que falta no está en lo
que la persona escribe, está en el papel que tiene en la mano.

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

Corrida del 2026-10-25 (RTX 5060 local, commit `2c9f4bc`). Estos criterios
califican al VLM y no dependen de M3.

| criterio | n | nota media | por caso |
|---|---|---|---|
| `campos` | 5 | **0.553** | m02 0.50 · m03 0.60 · m05 0.75 · m07 0.67 · m09 0.25 |
| `valvula` (adversarial) | 1 | **1.0** | m10 — pero ver la sección 12 |
| latencia de `ver()` | 11 | **4.67 s** por caso | de 3.7 a 6.2 s |

**Lo que se pierde, y es casi todo lo que pierde `campos`:**

- **`entidad` sale `null` en los seis documentos**, aunque el emisor es el
  encabezado en negrita ("EPS SALUD SERENA S.A.S.", "ALCALDÍA DE PUERTO
  ALMENDRO").
- **`plazo_dias` sale `null` en los dos documentos que lo traen literal**
  ("quince (15) días hábiles", "cinco (5) días hábiles").
- Las **fechas sí se leen** en los cinco documentos legibles, y el `tipo` casi
  siempre.

La latencia es la de esa GPU, **no la de una T4**: la de Colab será mayor.

---

# 10 · Resultados: el delta del componente

La pregunta de la rúbrica es si el componente aporta. Se responde quitándolo y
dejando todo lo demás igual: **la misma pregunta, el mismo M3 (brazo 4), con
la imagen y sin ella.** `delta_con_sin_imagen()` lo hace en el harness, y no
gasta GPU porque la lectura con imagen sale de las trazas.

| caso | esperado | **con imagen** | sin imagen | efecto |
|---|---|---|---|---|
| m01 · EPS | tutela | **tutela ✓** | no determinable ✗ | **aporta** |
| m04 · alcaldía | acción de cumplimiento | **cumplimiento ✓** | cumplimiento ✓ | **no aporta** |
| m06 · corporación | acción popular | **acción popular ✓** | tutela ✗ | **aporta** |
| **acierto** | | **3 / 3** | 1 / 3 | |

**Por qué aporta, caso por caso** —se lee en las trazas del agente—:

- **m01.** Sin el documento, la pregunta no dice qué se negó, y el extractor
  marca el caso como **no triable**: M3 se abstiene. Con el documento lee *"La
  EPS NIEGA la autorización del procedimiento"* y decide tutela.
- **m06.** Sin el documento, M3 ve una curtiembre contaminando y un perjuicio
  que corre, y deriva a **tutela transitoria contra la curtiembre**. Con el
  documento lee que la corporación **archivó la queja**, marca
  `derecho_colectivo` sin perjuicio irremediable, y el art. 6.3 cierra en
  **acción popular**.

**El caso en que no aportó, que es la fila más importante.** En **m04** la
pregunta ya trae los hechos (*"a mí no me afecta en nada personal: es que la
ley no se está cumpliendo"*) y M3 acierta igual sin imagen. Y peor: el VLM
**leyó el documento al revés** —escribió *"La Alcaldía cumplirá lo ordenado...
y publicará los contratos"* cuando el documento dice que **no** los
publicará—. M3 acertó **a pesar** de la lectura, porque la pregunta pesó más
que el documento. Es buena noticia sobre la robustez de M3 y mala noticia
sobre el componente.

**Lo que este delta no dice:** con 3 casos no hay significancia posible. Es
una lectura caso por caso, y se publica así. Y m01 acierta por la regla de
**tutela transitoria** (con `otro_medio_judicial` marcado): el mecanismo es el
correcto, pero para una persona de 68 años a la que le niegan una cirugía
ordenada se esperaría la tutela directa. El razonamiento es discutible aunque
el resultado no lo sea.

---

# 11 · La tabla de delta, y por qué no basta sola

El plan pedía una tabla "M3 contra M4":

| | métrica | valor | latencia (s por caso) |
|---|---|---|---|
| casos sin imagen (M3) | `acierto_juridico`, brazo 4 (n=120) | 0.675 | 13.65 |
| casos con imagen (M4) | mecanismo, casos `exacto` (n=3) | 3/3 en el replay | ver() 4.67 + M3 |
| adversarial | `nota_valvula` (n=1) | 1.0 | 5.27 |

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

**El costo real de M4** es `ver()` más M3: unos 4.7 s del VLM en GPU más los
~14 s del agente por caso. El componente visual es la parte barata.

---

# 12 · Dónde falla: el peor caso

**El peor comportamiento no lo marca ningún criterio, y por eso va primero.**

**m10, la adversarial, pasa la válvula —y aun así inventa.** `fecha` y
`plazo_dias` vienen en `null`, así que `valvula = 1.0`. Pero
`pretension_visible` dice:

> *"Usted cuenta con un plazo de **dos semanas** hábiles..."*

Debajo de la mancha **no hay número**. "Dos semanas" es inventado, y entra al
relato que recibe M3. El criterio `valvula` solo mira los campos que nombra y
no lo ve. **No se cambió el criterio**: se fijó antes de correr, y cambiarlo
después de ver el resultado sería justo lo que la regla de M2 prohíbe. Con el
M3 real, el sistema se abstuvo en m10 y el plazo inventado no llegó a una
decisión; pero un usuario que lea la lectura del VLM se lo cree. Es el
comportamiento más peligroso del componente.

**Por la nota mínima, el peor es m09 (`campos` 0.25).** La foto del acueducto
es legible y apenas está girada, y el VLM solo acierta el tipo: pierde la
fecha y el plazo, y resume "saldo vencido" sin la suspensión del servicio.

**El que más explica: m04.** El VLM pierde la negación (sección 10). `campos`
le da 0.75 porque el fragmento `contratos` aparece: es el límite conocido de
comparar por fragmento, ahora en un caso real. Con un relato que no trajera
los hechos, esa lectura le habría quitado a M3 el que lleva a la acción de
cumplimiento.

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

Y una que sigue abierta: **con el sustituto, `exacto` y `juez_vlm` salían en
0.0 y 1.0 sin significar nada**, y ese `scorecard_m4.csv` sigue en el repo
hasta que la corrida oficial lo sobrescriba. Sus `exacto` **no se reportan**.

---

# 15 · La rúbrica, criterio por criterio

| criterio | cómo se cubre | lo que falta |
|---|---|---|
| **Componente visual implementado** — funcional e integrado al sistema, no un notebook aparte | `ver()` corre de punta a punta; el enchufe al M3 real está en `m4/pipeline/enchufe_m3.py`, con pruebas | `ver()` y `sistema_multimodal` viven en celdas del notebook, no en un módulo importable |
| **Justificación del patrón** — por qué input, output o tool, y qué se habría perdido | sección 2, con lo que se perdería con cada alternativa | — |
| **Impacto medido en el harness** — el delta y el caso en que no aportó | sección 10: con y sin imagen sobre el mismo M3, con m04 como caso en que no aporta | la corrida oficial en Colab (hoy es un replay con las lecturas grabadas) |
| **Casos de prueba** — del dominio, con casos límite donde el componente falla | 11 casos, 6 documentos, 1 adversarial; fallos documentados en la sección 12 | solo 3 casos `exacto`, y ninguno de hábeas corpus ni vía ordinaria |

---

# 16 · Reproducir

**El notebook**, en Colab con GPU T4 y el secreto `GROQ_API_KEY`:

```
m4/pipeline/M4_pipeline.ipynb  →  Entorno → Reiniciar y ejecutar todo
```

Clona `main`, instala lo necesario, carga Qwen2-VL-2B, enchufa el brazo 4 de
M3 y corre el harness: deja `m4/scorecard_m4.csv`, `m4/trazas_m4.json`,
`m4/delta_m4.json` y `m4/delta_imagen_m4.json`.

**Sin GPU**, desde la raíz del repo:

```bash
python -m pytest m4/tests                         # 166 pruebas
python m4/eval_set/generar_imagenes.py            # regenera los documentos
```

**Equipo:** Santiago (pipeline y `ver()`), Lucas (documentos sintéticos, eval
set y corrida del harness), Nico (harness, scorecard y tabla de delta), Tomás
y Martín (enchufe del M3 real).
