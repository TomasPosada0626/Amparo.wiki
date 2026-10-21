## Introducción

El objetivo de M1 es especializar un modelo de lenguaje para el **triaje de
acciones constitucionales colombianas**: leer el relato de una persona y
decidir qué mecanismo le corresponde —tutela, acción popular, acción de
cumplimiento, hábeas corpus o la vía ordinaria— con su fundamento normativo.

Esta página documenta cómo se eligió el modelo base, cómo se construyó el
dataset, cómo se entrenó y, sobre todo, **contra qué se comparó**. Lo último
es lo que decide si las cifras valen algo.

> **Las cifras de esta página salen de la corrida `m1/20261021T115654Z`.** La
> fuente de verdad es
> [`REPORTE.md`](https://github.com/TomasPosada0626/Amparo/blob/main/REPORTE.md),
> que se genera leyendo `results/` y no se escribe a mano. Si algo de aquí lo
> contradice, manda el reporte.

---

# Índice

- [1 · Por qué un decoder y no un clasificador](#1--por-qué-un-decoder-y-no-un-clasificador)
- [2 · Qué decoder: la fertilidad del tokenizador](#2--qué-decoder-la-fertilidad-del-tokenizador)
- [3 · El dataset](#3--el-dataset)
- [4 · El baseline, y por qué un baseline mal medido engaña](#4--el-baseline-y-por-qué-un-baseline-mal-medido-engaña)
- [5 · Fine-tuning con LoRA](#5--fine-tuning-con-lora)
- [6 · Resultados](#6--resultados)
- [7 · Quién decide el mecanismo](#7--quién-decide-el-mecanismo)
- [8 · Reproducibilidad: la semilla no basta](#8--reproducibilidad-la-semilla-no-basta)
- [9 · Lo que M1 no puede concluir](#9--lo-que-m1-no-puede-concluir)

---

# 1 · Por qué un decoder y no un clasificador

El triaje parece una clasificación de cinco clases, y con un clasificador se
resolvería más barato. No se hizo, y la razón es la **salida**: el sistema no
tiene que emitir una etiqueta, tiene que emitir cinco campos —derecho,
accionado, mecanismo, procedencia, pretensión— y el fundamento normativo que
sostiene la decisión.

Un clasificador da la etiqueta y no da el fundamento. Y el fundamento es lo
que permite **auditar** la decisión, que es el único motivo por el que algo
así podría acercarse a un uso real.

Se midió además la cobertura que tendría un clasificador sobre el dominio
(`m1_cobertura_clasificador.json`), para que la decisión quede con su dato y
no como una preferencia.

---

# 2 · Qué decoder: la fertilidad del tokenizador

Entre modelos base comparables, la elección se hizo midiendo **fertilidad**:
cuántos tokens gasta cada tokenizador en el español jurídico colombiano del
corpus. Un tokenizador que parte «improcedencia» en seis piezas gasta
contexto y aprende peor la morfología del dominio.

Ganó **Qwen2.5-7B-Instruct**. La medición está en
`m1_fertilidad_tokenizadores.json`, con el detalle por modelo.

Es una decisión con evidencia, no una por popularidad. Y se declara su
límite: la fertilidad predice el coste del contexto, no la calidad final.

---

# 3 · El dataset

**`data/dataset.json` v3.5.0 · 160 ejemplos · 123 de train y 37 de
validation.**

Esas cifras no se escriben en dos sitios: `data/auditar_notebooks.py` las
compara con el archivo y una prueba comprueba que el `meta` del dataset no
contradiga a sus propios `ejemplos`. Hizo falta: durante dos versiones el
`meta` declaró 106 de train cuando ya había 123, y esta página citaba ese
número.

## La etiqueta no se afirma: se deriva

El art. 6 del Decreto 2591 de 1991 es **un árbol de decisión escrito en la
ley**. Así que no se le pide a nadie —ni a una persona ni a un modelo— que
adivine el mecanismo: se codifican los **hechos** y `src/reglas.py` recorre
el árbol. El art. 9 de la Ley 393 de 1997 añade la subsidiariedad de la
acción de cumplimiento.

**142 de los 160 ejemplos** llevan la etiqueta derivada por el motor —todos
menos los 18 de abstención, que por diseño no tienen hechos—. Y si los hechos
codificados no producen la etiqueta declarada, **el caso se rechaza y no
entra**: unos hechos mal codificados darían una etiqueta plausible y
equivocada sin que nada lo delatara.

El motor también rechaza codificaciones **incoherentes**: no se puede afirmar
`perjuicio_irremediable=False` si los cuatro elementos del test concurren.

## Las etiquetas vienen con su fiabilidad

No todas valen lo mismo, y el dataset lo dice caso por caso en una escalera
de cuatro niveles. `motor_de_reglas` significa **CONSISTENTE** con el árbol
del art. 6, no **INDEPENDIENTE**: los hechos los codificó el mismo equipo que
puso la etiqueta. Cada scorecard reporta las métricas **partidas por ese
estrato**, para que no se lea como independiente lo que no lo es.

Reparto medido: 103 casos en estrato `plano`, 31 en `derivado`, 8 en
`juicio`, 18 de abstención.

## La sobrecarga que ninguna métrica vio

En la v3.1.0, `derecho: "ninguno"` lo usaban **tres conclusiones distintas**:
no hay derecho fundamental que amparar (`via_ordinaria`), lo exigible es el
cumplimiento de una norma (`accion_cumplimiento`) y no se puede determinar
nada (`abstencion`). Eran 54 de 143 ejemplos con **una etiqueta para tres
razonamientos**, y encima se medía accuracy sobre ese campo.

El efecto estaba medido: de los 16 errores de `derecho` de una corrida,
**seis** fueron emitir `ninguno` donde sí había un derecho identificable.

La v3.2.0 separó solo la abstención (`derecho: no_determinable`). Los otros
dos usos sí significan lo mismo y siguen compartiendo `ninguno`.

**Por qué esto no es ajustar al conjunto de prueba:** la sobrecarga se detectó
inspeccionando *solo* el dataset —tres tipos de caso con la misma etiqueta—,
sin mirar qué casos falla el modelo en el eval set. El eval set aportó la
magnitud, no el hallazgo.

## Los relatos son sintéticos

Los casos son **relatos sintéticos**, no expedientes, salvo cinco de fuente
real (sentencias de la Corte Constitucional, con número de sentencia y
expediente). El `meta` de cada archivo lo declara.

**Nada de lo medido aquí autoriza a usar el sistema para orientar a una
persona real sobre su caso.**

## Revisión humana del gold

Los 40 casos nuevos de la v3 los revisó un abogado:
`data/revision_abogado_v3.json`, **40/40** en las cuatro columnas
(`hechos_ok`, `derecho_ok`, `normas_ok`, `realista`).

Eso valida **las etiquetas**, no al evaluador automático. Son dos cosas
distintas y la segunda se cubre en [M2](M2-‐-Evaluación-del-Modelo).

---

# 4 · El baseline, y por qué un baseline mal medido engaña

El modelo sin ajustar se mide sobre los mismos 103 casos del eval set.

| brazo | acierto jurídico | acc. mecanismo | macro-F1 |
|---|---|---|---|
| base (sin ajustar) | 0.0194 | 0.3204 | 0.1917 |
| híbrido (base + reglas) | 0.6408 | 0.6408 | 0.7467 |
| **ajustado (LoRA)** | **0.7184** | **0.7184** | **0.7919** |

Clase mayoritaria: **0.4466**. Ese es el listón real, no el cero.

## El salto de cabecera está descompuesto, y hay que mirarlo

El titular sería «+69.9 puntos de acierto jurídico». `data/descomponer_baseline.py`
lo parte:

```
                mecanismo   procedencia   los dos   mecanismo ilegible
base              32.0%        55.3%       1.9%        36 de 103
ajustado          71.8%        81.5%      71.8%         9 de 103

del salto de +69.9%:
  +39.8%  diferencia de MECANISMO     ← razonamiento jurídico
  +30.1%  el base pierde por FORMATO  ← con el mecanismo ya acertado
```

**Casi la mitad del titular es formato.** El base acierta el mecanismo en
32.0% pero solo emite los dos campos bien en 1.9%, porque en 36 de 103
salidas el mecanismo no se puede ni leer. Publicar el +69.9 sin esta
descomposición sería atribuir al razonamiento una ganancia que es en buena
parte adherencia al formato.

La columna del **híbrido** existe por lo mismo: aísla cuánto aporta el motor
de reglas sobre el mismo extractor.

---

# 5 · Fine-tuning con LoRA

```
modelo base    Qwen/Qwen2.5-7B-Instruct, bf16, attn sdpa
LoRA           r=16, alpha=32, dropout=0.05
target         q,k,v,o_proj + gate,up,down_proj
lr             1e-4, cosine
épocas         8 configuradas, con EarlyStopping(patience=2)
batch          2 × 4 de acumulación
max_len        661 tokens
semillas       seed=42, data_seed=42
```

## Las épocas sobraban, y el artefacto lo dice

`m1_seleccion_checkpoint.json` publica la curva completa:

| época | eval_loss |
|---|---|
| 1 | 1.01857 |
| 2 | 0.75555 |
| 3 | 0.69265 |
| **4** | **0.68949** ← mejor |
| 5 | 0.76635 |
| 6 | 0.84895 |

`EarlyStopping` paró en la 6 de 8 configuradas y `load_best_model_at_end`
cargó la **época 4**. El artefacto registra `las_epocas_sobraban: true`.

Esto es lo que permite **defender** la elección del checkpoint en vez de
afirmarla: sin la curva, «se entrenó 8 épocas» y «se cargó la mejor» son
indistinguibles de «se cargó la última».

---

# 6 · Resultados

## Acierto jurídico, con intervalo

```
ajustado   0.7184   IC 95% [0.6311, 0.8058]   n=103
  gold          0.7812   [0.6875, 0.8750]   n=64
  adversarial   0.6154   [0.4615, 0.7692]   n=39
```

La brecha gold/adversarial es **la medida de si el sistema razona o reconoce
formas**. El estrato adversarial es el más pequeño y por eso el de intervalo
más ancho: es justo donde no hay que sobreleer.

## Alucinación normativa: 0.0

`tasa_alucinacion` **0.0** en el campo `fundamento` y **0.0** en toda la
salida. El modelo no cita normas que no existan en `data/normas.json`.

## Degeneración: 0 de 109

El ajustado no produce colas degeneradas; el base, 2 de 109.

## Pertinencia de las citas: 0.55 — el punto débil

```
precision_citas   0.5506
recall_citas      0.4135
```

Una cita puede **existir** y no **venir al caso**. `tasa_alucinacion` mide lo
primero y da 0.0; `precision_citas` mide lo segundo y da 0.55. Es la cifra más
baja de M1.

**Y la validación humana del juez, en M2, lo corroboró por otra vía.** Sin ver
ninguna métrica, el abogado señaló citas que no corresponden en **5 de sus 10
comentarios**:

```
E18   gold: art. 43 CP; art. 48 CP; Ley 1751   →  modelo: art. 47 CP; art. 6.1 D.2591
E57   gold: art. 13 CP; art. 53 CP; Ley 361    →  modelo: art. 6.1 D.2591
E60   gold: art. 15 CP; Ley 1581               →  modelo: art. 15 CP; Ley 1266
```

El modelo usa el **art. 6.1 del Decreto 2591** —la norma de *subsidiariedad*—
como fundamento del *derecho*. Se verificó que el motor de reglas no hace eso:
en la rama de tutela cita solo `art. 86 CP`. Es el modelo ajustado. Y `E60`
confunde Ley 1266 (datos financieros) con Ley 1581 (datos sensibles), que es
la distinción exacta del caso.

Dos mediciones independientes señalando el mismo defecto es la evidencia más
fuerte de este módulo.

## Abstención: acierta 6 de 6, y tiene un precio

```
acierto_abstencion     1.0    (6 de 6)
abstencion_indebida    0.0874 (9 de 103)
```

Las dos cifras se reportan **juntas** a propósito: un sistema que se callara
siempre tendría abstención perfecta y sería inútil.

Y las 9 indebidas tienen patrón: **8 de las 9 tienen gold `via_ordinaria`**
(`A01`, `A04`, `A12`, `A16`, `A28`, `A30`, `A37`, `A38`, `E34`). El modelo
confunde «no hay mecanismo constitucional, vaya a la justicia ordinaria» con
«no se puede determinar nada». Es la misma sobrecarga que `ninguno` tenía en
el campo `derecho` —corregida ahí— reapareciendo en `mecanismo` por la válvula
de abstención.

Arreglarlo es trabajo de **dataset y reentrenamiento**, no de prompt, y queda
declarado en vez de disimulado.

## Redacción

`m1_redaccion.json`: **0** citas intrusas, dice el mecanismo en **99.1%** y la
procedencia en **100%**, 124.8 palabras de media. La capa de redacción no puede
inventar normas ni callar el mecanismo, y hay una prueba que lo fija.

---

# 7 · Quién decide el mecanismo

Los adversariales son trampas de subsidiariedad, de daño consumado, de
derechos colectivos: las causales tasadas del art. 6, o sea **un árbol
escrito**. Pedirle a un modelo que lo adivine es lo que produce el colapso a
«tutela».

El brazo híbrido reparte el trabajo —el LLM extrae hechos, el motor decide— y
la comparación de los tres brazos de la tabla de arriba es lo que mide ese
reparto.

## Por qué el extractor no puede ser el adaptador

La primera versión usaba el propio adaptador de M1 para extraer los hechos,
con el argumento de que así la única diferencia era el decisor. No es
ejecutable, y una corrida lo demostró **publicando un número que parecía un
resultado**:

> `_json_de` devolvía `{}` en **62 de 63 casos**: el default *pro homine*
> ponía los doce booleanos en `False`, el motor no encontraba ninguna causal y
> fallaba a tutela. El brazo entero cayó al **42.9% — exactamente la base
> mayoritaria**.

Lo que hizo falta aprender dos veces: **nada en la salida delataba el fallo.**
`alucinacion_normativa` daba 0.0% —cierto, dijo una sola norma siempre—,
`adherencia_estructural` daba 1.0 —mide a `render_salida`, no al modelo— y el
veredicto de los intervalos afirmaba una conclusión arquitectónica sin mirar
cuál de los dos brazos era el mayor. **Tres indicadores en verde sobre un
brazo muerto.**

Ahora hay una guarda que **aborta** por encima del 10% de fallos de
extracción, el veredicto mira el signo, y una autoprueba fija el contrato con
un extractor mudo y otro que funciona.

---

# 8 · Reproducibilidad: la semilla no basta

Sembrar `random`, `numpy` y `torch` fija de dónde salen los números
aleatorios. **No fija el orden en que la GPU los suma.** cuBLAS elige su
reducción según el workspace libre y cuDNN autotunea la convolución en la
primera llamada, así que la misma operación en bf16 puede acumular en dos
órdenes distintos — y sumar en otro orden, en coma flotante, da otro número.
Sobre 7·10⁹ parámetros eso llega a cambiar un token generado, que es un campo
distinto en el scorecard.

La generación ya era greedy (`do_sample=False`), así que el muestreo no era la
causa.

`corridas.sembrar()` añade los interruptores de kernel y **devuelve lo que
consiguió**, que es lo que `corrida.json` registra:

```
cublas_workspace_config        :4096:8
cudnn_deterministic            True
use_deterministic_algorithms   True (warn_only)
```

`CUBLAS_WORKSPACE_CONFIG` se pone al **importar** `corridas`, porque cuBLAS la
lee cuando crea su handle y ponerla después no da error: no hace nada.

Dos límites quedan declarados y no resueltos:

- **`warn_only=True` es una decisión.** Con `warn_only=False`, una sola
  operación sin kernel determinista levanta `RuntimeError` y se lleva por
  delante cincuenta minutos de A100. Eso es **menos** determinismo, y el
  artefacto lo dice en vez de prometerlo.
- **Los flags fijan el algoritmo, no el hardware.** Dos corridas en GPUs
  distintas pueden diferir igual.

## Estabilidad entre corridas

`m1_estabilidad.json` de esta corrida: `mismos_datos: true`,
`mismo_codigo: **false**`, `identicas: false`.

Y eso **no es no-determinismo**: el código cambió entre las dos corridas, así
que la diferencia la explica el cambio. La celda separa las tres causas
posibles —hardware distinto, corrida previa sin flags, no-determinismo
residual real— en vez de ofrecer una sola hipótesis. Decir «no-determinismo de
cuBLAS» cuando la causa fue otra manda a buscar donde no hay nada, y ya pasó.

---

# 9 · Lo que M1 no puede concluir

- **`precision_citas` 0.55.** El modelo cita normas que existen pero no
  siempre vienen al caso. Corroborado por el abogado. Es el defecto abierto
  más claro.
- **La abstención se come `via_ordinaria`.** 9 indebidas de 103, 8 de ellas
  con ese gold. Necesita dataset, no prompt.
- **Las etiquetas las derivó el motor, no un tercero independiente.**
  Auditable no es lo mismo que correcta.
- **Varias clases tienen soporte de un dígito.** Un F1 de 0.000 con soporte 1
  no es un hallazgo sobre el sistema: es la ausencia de muestra, y
  `clases_con_soporte_minimo` las nombra en cada scorecard.
- **El eval set es de 103 casos juzgables.** Con ese tamaño, una diferencia de
  5 puntos está dentro del ruido. Los intervalos de confianza están publicados
  justamente para no leer como hallazgo lo que es azar.

---

Siguiente: **[M2 · Evaluación del modelo](M2-‐-Evaluación-del-Modelo)**
