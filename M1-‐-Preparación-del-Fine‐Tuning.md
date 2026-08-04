# M1 - Preparación del Fine-Tuning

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

**Contenido esperado**

- Modelos evaluados.
- Comparación técnica.
- Justificación del modelo seleccionado.
- Evidencia bibliográfica.
- Compatibilidad con LoRA.

---

## 2. Construcción del Dataset

Descripción del conjunto de datos utilizado para especializar el modelo.

**Contenido esperado**

- Origen de los datos.
- Licencias.
- Tamaño del dataset.
- Criterios de inclusión.
- Criterios de exclusión.
- Proceso de limpieza.
- Limitaciones conocidas.

---

## 3. División del Dataset

Descripción de la estrategia utilizada para dividir el conjunto de datos.

**Contenido esperado**

| Conjunto | Descripción |
|----------|-------------|
| Entrenamiento | Datos utilizados durante el Fine-Tuning. |
| Validación | Datos utilizados para monitorear el entrenamiento. |
| Prueba | Datos reservados para la evaluación final. |

La división deberá ser completamente reproducible mediante una semilla fija.

---

## 4. Fine-Tuning con LoRA

Descripción de la metodología utilizada para especializar el modelo.

**Contenido esperado**

- Framework utilizado.
- Configuración del entrenamiento.
- Hiperparámetros.
- Recursos computacionales.
- Procedimiento de entrenamiento.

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