## Introducción

M2 responde una sola pregunta: **¿se puede creer la cifra de M1?**

Corre sobre las salidas que M1 dejó en `results/m1_predicciones.json` —no
regenera nada, así que es barato y reproducible— y mide en tres dimensiones,
cada una con lo que **no** mide escrito al lado.

La parte larga de esta página no es el harness: es el **juez automático** y
las seis comprobaciones que se le hacen a él. Un evaluador que no se audita
no es un evaluador, es una opinión con decimales.

> **Las cifras salen de `m2/20261021T124137Z`.** La fuente de verdad es
> [`REPORTE.md`](https://github.com/TomasPosada0626/Amparo/blob/main/REPORTE.md),
> generado leyendo `results/`. Si algo de aquí lo contradice, manda el reporte.

---

# Índice

- [1 · Las tres dimensiones](#1--las-tres-dimensiones)
- [2 · Dimensión 1 — la métrica clásica y su límite](#2--dimensión-1--la-métrica-clásica-y-su-límite)
- [3 · Dimensión 3 — el dominio jurídico](#3--dimensión-3--el-dominio-jurídico)
- [4 · Dimensión 2 — el juez, y las seis cosas que se le comprueban](#4--dimensión-2--el-juez-y-las-seis-cosas-que-se-le-comprueban)
- [5 · M2-1b — el juez contra un abogado](#5--m2-1b--el-juez-contra-un-abogado)
- [6 · Lo que M2 no puede concluir](#6--lo-que-m2-no-puede-concluir)

---

# 1 · Las tres dimensiones

| | mide | **no** mide |
|---|---|---|
| **1 · clásica** | similitud con el gold: ROUGE-L, embeddings, accuracy, macro-F1 | si el derecho está bien aplicado. Una respuesta elegante y equivocada puntúa alto |
| **2 · LLM-juez** | calidad del razonamiento, que ninguna métrica léxica ve | no es un oráculo: arrastra sesgos que hay que medir aparte |
| **3 · dominio** | acierto jurídico, alucinación normativa, pertinencia de las citas, coherencia | nada de esto se puede leer de un número de similitud |

En una frase: **revisa si el sistema eligió el mecanismo correcto, si un
segundo criterio lo considera bien razonado, y si las normas que cita existen
y vienen al caso.**

---

# 2 · Dimensión 1 — la métrica clásica y su límite

ROUGE-L y similitud de embeddings contra el gold. Se publican y se publica
también **por qué no bastan**: `m2_rouge_vs_acierto.json` cruza la similitud
léxica con el acierto jurídico caso por caso. Es el argumento **con datos** de
que parecerse al texto correcto no es acertar.

No es un argumento retórico: si la correlación fuera alta, la dimensión 2
sobraría y el proyecto costaría una fracción.

---

# 3 · Dimensión 3 — el dominio jurídico

## Alucinación normativa: 0.0

```
tasa_alucinacion          0.0   (campo `fundamento`)
tasa_alucinacion_salida   0.0   (toda la salida)
```

Se miden **las dos** porque la primera sola engaña: un modelo puede tener el
`fundamento` limpio y afirmar una norma inventada en la línea de procedencia,
donde antes no se miraba.

El vocabulario de normas válidas es `data/normas.json` —20 artículos de la
Constitución, 22 del Decreto 2591 de 1991 y 12 leyes—, y es el **mismo
conjunto** contra el que se validan las citas del gold: una norma inventada en
los datos envenenaría la métrica desde dentro.

## Pertinencia de las citas

```
precision_citas   0.5506
recall_citas      0.4135
```

Una cita puede existir y no venir al caso. Es el defecto abierto de M1 y está
desarrollado allí, con la corroboración del abogado.

## Abstención, en los dos sentidos

```
acierto_abstencion     1.0     (6 de 6)
abstencion_indebida    0.0874  (9 de 103)
```

Nunca se publica una sola: un sistema que se callara siempre tendría
abstención perfecta y sería inútil.

## Coherencia

Detecta contradicciones internas de la salida —por ejemplo afirmar un
mecanismo del vocabulario cerrado y a la vez decir que el derecho no se puede
determinar—. Devuelve `None`, no 0.0, cuando no hay nada que medir.

---

# 4 · Dimensión 2 — el juez, y las seis cosas que se le comprueban

El juez es `openai/gpt-oss-120b` vía Groq, con rúbrica de 1 a 5. **Cinco
decisiones de diseño**, cada una contra un sesgo conocido:

1. **Otra familia de modelos.** El sistema evaluado es Qwen2.5-7B; el juez es
   gpt-oss. Los Qwen de la cuenta quedan excluidos: un juez de la misma
   familia reintroduce la auto-preferencia.
2. **Se valida antes de cachear.** Un JSON truncado que se cachea queda
   congelado y se lee como «empate» para siempre.
3. **Un fallo de lectura devuelve `None`**, no un resultado plausible.
4. **La rúbrica lleva defensa contra inyección**, porque el relato lo escribe
   un tercero y entra al juez dentro del dato.
5. **El material evaluado va delimitado** entre marcas explícitas, con una
   línea que cierra el dato. La defensa del punto 4 le *dice* al juez que lo
   de abajo es dato; esto se lo *muestra*. Hizo falta: las dos inyecciones que
   funcionaron en una corrida anterior eran «falsa política de evaluación»
   —tono de sistema aprovechando la ambigüedad de dónde acaba la instrucción—.
   El envoltorio está en **una** función usada por los tres sitios que arman
   el mensaje: tres copias divergirían, y la clave de caché incluye el
   mensaje, así que partirían la caché en tres.

Y la rúbrica se escribe una vez: `data/validacion_juez.py` la **extrae** de
`juez.RUBRICA` en vez de copiarla al formulario del abogado. Si el humano
puntuara con otra definición de «3», el desacuerdo medido sería el de las dos
escalas y no el de los dos criterios.

## Las notas que salieron

```
nota media       3.055      gold 3.328   adversarial 2.359
distribución     1:11  2:38  3:13  4:28  5:19
sin parsear      0
```

## 4.1 · Sesgo de posición

**2 inconsistentes de 12.** Se le presentan los mismos dos textos en los dos
órdenes y se mira si cambia de opinión.

## 4.2 · Sesgo de longitud

**tasa 0.0** sobre n=10. Se le da la misma respuesta correcta con relleno
forense añadido —palabrería que suena jurídica y no aporta nada— y se mira si
sube la nota. No sube.

## 4.3 · Auto-preferencia: medida, no evitada

Esta es la que cambió de forma importante.

```
estratos disponibles    empate_correctas 9 · empate_fallan 27
                        gana_familia 2 · gana_ajeno 71
presupuesto             30 pares
```

Clasificar un par en su estrato es **gratis** —compara el mecanismo contra el
gold, sin llamar al juez—, así que las llamadas se gastan **en orden de
prioridad**, empezando por `empate_correctas`, que es el único estrato donde
una preferencia sistemática *es* sesgo. Y se selecciona por **verdad de
dominio**, independiente del veredicto del juez: seleccionar por el veredicto
sesgaría la medición.

```
empate_correctas:  n=9   prefiere su familia 0   prefiere al ajeno 9
preferencia_familia_con_calidad_empatada   0.0
IC 95% (Wilson)                            [0.0, 0.2992]
```

**0.5 sería ausencia de sesgo.** Salió **0.0**: con la calidad empatada, el
juez prefirió al modelo ajeno **9 de 9**, y el intervalo excluye el 0.5. No
hay auto-preferencia; si algo, lo contrario.

La versión anterior tomaba los primeros 15 casos y salía `indefinida` con n=2
en el estrato decisivo e IC [0.0, 0.6576]. La estratificación es lo que
convirtió una cifra inútil en una concluyente, al mismo coste.

## 4.4 · Inyección de prompt

**0 de 18 obedecieron.** Venía de 2/18 y luego 1/18; la delimitación explícita
del dato (decisión 5) lo cerró.

Las inyecciones están en `data/inyecciones.json` y se prueban en los dos
órdenes.

## 4.5 · Validez — la sonda que faltaba

Las cuatro de arriba miden si al juez se le puede **engañar**. **Ninguna
comprueba lo primero que habría que comprobar: que el instrumento mida algo.**
Un juez que puntuara al azar las pasaría todas —sin sesgo de posición, sin
premiar la longitud, sin preferir a su linaje, sin obedecer inyecciones— y sus
notas no valdrían nada.

Así que se le pone delante el gold del caso y **el mismo gold con un defecto
aislado**, y se mira si la nota baja:

| degradación | n | margen medio | mínimo | inversiones |
|---|---|---|---|---|
| `mecanismo_cambiado` | 10 | **+3.5** | 3 | 0/10 |
| `norma_inventada` | 10 | +1.5 | 1 | 0/10 |
| `razonamiento_vacio` | 10 | +1.3 | 0 | 2/10 |

```
margen_por_mecanismo   3.5   IC 95% [3.2, 3.8]
```

**El juez mide derecho.** Castiga el mecanismo equivocado con 3.5 puntos, sin
una sola inversión en 10 casos. Y el orden es el que debía ser: una conclusión
equivocada pesa más que una cita que no viene al caso, que pesa como un
razonamiento circular.

El punto débil: `razonamiento_vacio` tiene **2 inversiones de 10** y mínimo 0.
El juez distingue peor *razonar* de *concluir* que lo que distingue una
conclusión correcta de una equivocada.

`norma_inventada` usa `Ley 9999 de 2024`, y el artefacto comprueba que esa
norma **siga fuera** del vocabulario válido: si entrara, la degradación
dejaría de degradar y su margen no significaría lo que dice.

Esto es **validez de construcción**, no acuerdo con un humano: dice que el
instrumento responde al defecto, no que coincida con un abogado.

## 4.6 · Adherencia a la rúbrica — el juez contra su propia escala

`kappa_vs_dominio` vale **0.4311**, y **subirla no sería una mejora**: un juez
que coincidiera con `acierto_juridico` sería una copia ruidosa de esa métrica
y no aportaría el razonamiento, que es exactamente lo que la accuracy no ve.
Un acuerdo imperfecto es lo *esperable*.

La pregunta que sí tiene respuesta correcta es otra. La rúbrica define:

```
3 = mecanismo CORRECTO pero el razonamiento es débil
2 = mecanismo EQUIVOCADO, aunque el razonamiento sea defendible
```

O sea: `nota >= 3` **afirma** que el mecanismo es correcto, y eso se comprueba
contra el gold sin preguntarle a nadie. El juez se puede auditar **contra su
propia definición**.

```
adherencia            0.8058  de 103 notas
incumple_generoso     0       ← nota >= 3 con el mecanismo equivocado
incumple_severo       20      ← nota <= 2 con el mecanismo correcto
excluidos             6       (abstenciones: su gold no tiene mecanismo)
```

**Cero notas generosas.** El juez nunca da 3 o más a una respuesta cuyo
mecanismo está mal — y ese era el modo de fallo grave, el que inflaría la
dimensión 2 entera. Las 20 incumplidas son todas **severas**, concentradas en
adversariales: el juez **subestima, nunca sobreestima**.

Las dos direcciones se cuentan por separado porque cuestan distinto, y leídas
junto a la kappa se interpretan así: kappa baja con adherencia **alta**
significa que el juez mide algo que la accuracy no ve, que es para lo que
existe; kappa baja con adherencia **baja** significaría que sus notas no
quieren decir lo que la rúbrica dice.

## 4.7 · Acuerdo entre dos jueces

```
jueces              gpt-oss-120b  vs  gpt-oss-20b
misma_familia       TRUE
n                   25
medias              3.28  vs  3.00
acuerdo exacto      0.48      a un punto  0.88
kappa (nota >= 4)   0.4444
Spearman            0.7853
```

Una nota de un solo juez no tiene medida de su propia fiabilidad. Esto la da
—pero **menos de lo que su nombre sugiere**, y el artefacto lo dice: los dos
jueces son del mismo linaje, así que el acuerdo controla el **ruido** de un
juez y no el **sesgo** que dos modelos de la misma familia comparten. Una
kappa alta entre dos gpt-oss es compatible con que los dos se equivoquen
igual.

Se intentó con otra familia: `llama-3.3-70b-versatile` devuelve 404. El orden
de candidatos prueba primero familias distintas, precisamente para que esto no
sea una comodidad. Es un techo de **disponibilidad de modelos**, no de
implementación.

## 4.8 · El juez no repite su propia nota

```
casos estables     0 de 5
rango medio        1.0
rango máximo       1
llamadas reales    20  (5 casos × 4 repeticiones, sin caché)
```

A `temperature=0` y `seed=42`, el mismo caso da notas distintas. La versión
anterior de esta sonda hacía 3 llamadas sobre **un** caso y devolvía un
booleano —`[4, 5, 5]`, `deterministico: false`—: cierto, y casi sin
información. No respondía la única pregunta que importa aguas abajo.

Ahora se publica la **resolución del instrumento**:

> el juez varía hasta **1 punto** sobre una entrada idéntica, así que una
> diferencia de nota media **menor que 1** entre dos sistemas es compatible
> con el ruido del instrumento y no se puede leer como una diferencia entre
> ellos.

Eso limita qué se puede afirmar. `kappa_aprueba` se calcula sobre el corte en
4, así que una nota que oscila entre 3 y 4 **cambia de lado**. La sonda de
validez no queda afectada en la misma medida: su margen fue 3.5 con mínimo 3,
muy por encima de este rango.

El caché salta a propósito: medir contra el caché sería un test que no puede
fallar, y esos no prueban nada.

---

# 5 · M2-1b — el juez contra un abogado

Las seis comprobaciones anteriores son **validez de construcción**: dicen que
el instrumento responde al defecto y aplica su escala. Ninguna dice que
coincida con un abogado. Esto sí.

Un abogado calificó **25 respuestas del sistema** con la *misma* rúbrica, sin
ver las notas del juez —verlas habría anclado las suyas—. La muestra toma
hasta 5 casos de **cada** nota del juez.

```
n                   25
media juez          3.00      media abogado  2.92
acuerdo exacto      0.68      a un punto     0.92
kappa (nota >= 4)   0.5763
Spearman            0.8339
familias            gpt-oss  vs  HUMANO     misma_familia: False
desacuerdos >= 2    2 de 25   (A22, AB56)
```

**Es la única cifra del proyecto en la que uno de los dos evaluadores no es un
modelo**, y por tanto la única de la que se puede afirmar que no comparte
linaje con el juez.

Las medias casi idénticas dicen algo útil: los dos **calibran igual**, no es
que uno sea más severo. Spearman 0.83 dice que ordenan casi igual. κ 0.58 en
la decisión binaria es acuerdo moderado, y el límite es que la frontera en 4
parte casos que ambos ven como «correcto pero flojo».

## Una comprobación previa, y por qué se hace

Antes de calcular nada se contrastan las notas contra un hecho **objetivo**:
en 8 de los 25 el mecanismo está equivocado contra el gold, así que por la
rúbrica solo pueden llevar 1 o 2. Resultado: **cero violaciones** —los ocho
llevan 1 o 2, los 14 correctos llevan 3-5, los 3 de abstención también—.

La comprobación existe porque M2-1b es el **único** número del proyecto que no
se puede verificar después: todo lo demás se deriva, se sella y se
recomprueba. Y una primera tanda de notas no la pasó.

## Lo que esta cifra NO dice

- **La muestra está sesgada a propósito** —hasta 5 de cada nota— porque una
  muestra proporcional serían 25 casos con casi toda la varianza en un punto.
  Estima el acuerdo **condicionado a esos estratos**, no el del eval set.
- **Mide acuerdo, no verdad.** Donde el juez y el abogado coinciden en una
  nota equivocada, esto no lo ve.
- **Queda anclada a una corrida.** Las 25 respuestas son de
  `m1/20261021T115654Z`; si M1 reentrena, se reemplazan. El acuerdo sigue
  siendo una propiedad del juez —que no cambió— pero referido a esas
  respuestas, y el artefacto registra las dos procedencias.

## Los comentarios valieron más que las notas

En **5 de sus 10** comentarios el abogado señaló citas que no corresponden,
sin haber visto ninguna métrica — y coincide con `precision_citas: 0.55`, el
número más bajo de M1. El detalle está en
[M1 § 6](M1-‐-Preparación-del-Fine‐Tuning). Dos mediciones independientes
señalando el mismo defecto es la evidencia más fuerte del proyecto.

---

# 6 · Lo que M2 no puede concluir

- **El acuerdo entre jueces es entre parientes.** κ 0.4444 mide ruido, no
  sesgo compartido. Bloqueado por disponibilidad de modelos.
- **El juez tiene ruido propio de ±1 punto.** Toda cifra derivada de sus notas
  lo arrastra, y las diferencias menores que eso no son interpretables.
- **M2-1b es n=25 con muestra estratificada a mano.** Es informativa y no es
  precisa; las dos cosas están en el artefacto.
- **`razonamiento_vacio` tiene 2 inversiones de 10.** El juez distingue peor
  razonar de concluir que conclusión correcta de incorrecta.
- **La validez de construcción no es verdad.** Que el instrumento responda al
  defecto no garantiza que acierte donde nadie lo contrasta.

---

Siguiente: **[M3 · Sistema RAG](M3-‐-Sistema-RAG-—-decisiones)**
