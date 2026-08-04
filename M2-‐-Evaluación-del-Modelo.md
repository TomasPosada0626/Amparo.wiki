# M2 - Evaluación del Modelo

## Introducción

El objetivo de esta fase es diseñar e implementar un proceso de evaluación reproducible que permita medir objetivamente el desempeño del modelo especializado desarrollado en la fase anterior. Para ello, se implementará un *evaluation harness* que integrará métricas automáticas, evaluación mediante un modelo de lenguaje (*LLM-as-a-Judge*) y métricas específicas del dominio jurídico.

Además de cuantificar el rendimiento del modelo, esta etapa busca garantizar la confiabilidad de los resultados mediante la mitigación de sesgos comunes en la evaluación de modelos de lenguaje y la documentación completa del proceso experimental.

---

# Objetivos

## Objetivo General

Evaluar el desempeño del modelo especializado mediante un proceso de evaluación reproducible que combine métricas cuantitativas, evaluación cualitativa y métricas específicas del dominio jurídico.

## Objetivos Específicos

- Diseñar e implementar un *evaluation harness* reproducible.
- Implementar métricas automáticas para evaluar el desempeño del modelo.
- Incorporar un sistema de evaluación basado en **LLM-as-a-Judge**.
- Diseñar una métrica específica para el dominio jurídico.
- Mitigar los principales sesgos presentes en la evaluación de modelos de lenguaje.
- Comparar el desempeño del modelo especializado frente al modelo base.

---

# Contenido

## 1. Evaluation Harness

Documentación del entorno utilizado para ejecutar todas las evaluaciones del modelo.

**Contenido esperado**

- Arquitectura del harness.
- Flujo de evaluación.
- Configuración experimental.
- Dependencias utilizadas.
- Hardware empleado.
- Procedimiento de ejecución.

---

## 2. Métricas de Evaluación

Descripción de las métricas implementadas para evaluar el modelo.

**Contenido esperado**

### Métricas clásicas

- Exact Match
- BLEU
- ROUGE
- BERTScore
- F1 Score *(si aplica)*

Para cada métrica se documentará:

- Objetivo.
- Funcionamiento.
- Ventajas.
- Limitaciones.

---

## 3. LLM-as-a-Judge

Implementación de un modelo de lenguaje como evaluador automático de respuestas.

**Contenido esperado**

- Modelo utilizado.
- Prompt de evaluación.
- Criterios de calificación.
- Escala de puntuación.
- Procedimiento de evaluación.

---

## 4. Métrica del Dominio Jurídico

Diseño e implementación de una métrica orientada al dominio legal.

**Contenido esperado**

- Objetivo de la métrica.
- Criterios evaluados.
- Método de cálculo.
- Justificación técnica.
- Limitaciones.

---

## 5. Mitigación de Sesgos

Documentación de las estrategias implementadas para reducir sesgos durante la evaluación.

**Contenido esperado**

- Position Bias.
- Length Bias.
- Self Preference Bias.
- Estrategias de mitigación.
- Evidencia experimental.

---

## 6. Reproducibilidad

Descripción del procedimiento necesario para reproducir las evaluaciones.

**Contenido esperado**

- Configuración del entorno.
- Versiones de dependencias.
- Semilla utilizada.
- Comandos de ejecución.
- Configuración del hardware.

---

## 7. Scorecard

Comparación cuantitativa entre el modelo base y el modelo ajustado.

**Contenido esperado**

- Resultados por métrica.
- Comparación entre modelos.
- Tablas resumen.
- Visualización de resultados.

---

## 8. Análisis de Resultados

Interpretación de los resultados obtenidos durante la evaluación.

**Contenido esperado**

- Fortalezas del modelo.
- Debilidades identificadas.
- Casos de éxito.
- Casos donde el modelo presenta limitaciones.
- Conclusiones de la evaluación.

---

# Relación con la Rúbrica

| Criterio | Sección |
|----------|---------|
| Harness de evaluación implementado | Evaluation Harness |
| Integración de métricas automáticas | Métricas de Evaluación |
| Implementación de LLM-as-a-Judge | LLM-as-a-Judge |
| Métrica específica del dominio | Métrica del Dominio Jurídico |
| Mitigación de sesgos | Mitigación de Sesgos |
| Reproducibilidad del proceso | Reproducibilidad |
| Scorecard y reporte comparativo | Scorecard |
| Análisis de resultados | Análisis de Resultados |

---

# Próxima Fase

Una vez completada esta etapa, el proyecto continúa con **[M3 - Sistema RAG](M3)**, donde se desarrollará un sistema de **Retrieval-Augmented Generation (RAG)** para mejorar la precisión y fundamentación de las respuestas mediante recuperación de información jurídica y técnicas avanzadas de *retrieval*.