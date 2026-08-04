## Introducción

El objetivo de esta fase es diseñar, implementar y evaluar un sistema de **Retrieval-Augmented Generation (RAG)** que permita mejorar la calidad, precisión y fundamentación de las respuestas generadas por **Amparo**. Para ello, se construirá un corpus jurídico especializado, se implementará un pipeline de recuperación de información, se integrarán técnicas avanzadas de *retrieval* y herramientas externas (*Tool Use*), y se evaluará el sistema utilizando métricas específicas para aplicaciones RAG.

Esta etapa busca complementar el modelo especializado mediante el acceso dinámico a información jurídica actualizada y verificable, reduciendo la generación de información incorrecta y mejorando la capacidad de fundamentar las respuestas en fuentes confiables.

---

# Objetivos

## Objetivo General

Desarrollar un sistema de Retrieval-Augmented Generation (RAG) para el dominio jurídico colombiano que permita recuperar información relevante y mejorar la generación de respuestas fundamentadas.

## Objetivos Específicos

- Construir un corpus jurídico estructurado y documentado.
- Implementar un pipeline de recuperación de información eficiente.
- Integrar técnicas avanzadas de recuperación para mejorar la relevancia de los documentos recuperados.
- Incorporar herramientas externas (*Tool Use*) al flujo de generación de respuestas.
- Evaluar el sistema mediante RAGAS y un *evaluation harness* reproducible.
- Comparar el desempeño del sistema RAG frente al modelo sin recuperación de información.

---

# Contenido

## 1. Construcción del Corpus

Documentación del conjunto de documentos que conforman la base de conocimiento del sistema.

**Contenido esperado**

- Fuentes de información.
- Dominio jurídico cubierto.
- Licencias.
- Cantidad de documentos.
- Proceso de recopilación.
- Frecuencia de actualización.
- Limitaciones del corpus.

---

## 2. Preparación e Indexación del Corpus

Descripción del procesamiento realizado antes de almacenar la información en la base vectorial.

**Contenido esperado**

- Limpieza de documentos.
- Normalización.
- Estrategia de *chunking*.
- Tamaño de los fragmentos.
- Solapamiento (*overlap*).
- Modelo de *embeddings*.
- Base de datos vectorial utilizada.

---

## 3. Pipeline de Retrieval

Descripción del flujo de recuperación de información implementado.

**Contenido esperado**

- Procesamiento de consultas.
- Recuperación inicial.
- Recuperación semántica.
- Selección del contexto.
- Integración con el modelo de lenguaje.
- Flujo general del sistema.

---

## 4. Técnicas Avanzadas de Retrieval

Implementación y evaluación de técnicas que mejoran la recuperación de información.

**Contenido esperado**

- Hybrid Search.
- Reranking.
- Query Expansion.
- Multi Query Retrieval.
- Otras técnicas implementadas.

Para cada técnica se documentará:

- Objetivo.
- Implementación.
- Configuración.
- Impacto sobre el rendimiento.

---

## 5. Integración de Herramientas (Tool Use)

Implementación de herramientas externas que amplían las capacidades del sistema.

**Contenido esperado**

- Herramientas utilizadas.
- Criterios para su utilización.
- Flujo de ejecución.
- Manejo de errores.
- Estrategias de recuperación ante fallos.

---

## 6. Evaluación del Sistema

Evaluación del sistema RAG utilizando métricas específicas para este tipo de arquitecturas.

**Contenido esperado**

### Evaluación mediante RAGAS

- Faithfulness.
- Answer Relevancy.
- Context Precision.
- Context Recall.

### Evaluation Harness

- Configuración del entorno.
- Dataset de evaluación.
- Procedimiento de evaluación.
- Reproducibilidad.

---

## 7. Resultados

Comparación del desempeño del sistema con y sin recuperación de información.

**Contenido esperado**

- Resultados cuantitativos.
- Comparación entre modelos.
- Comparación entre técnicas de retrieval.
- Tablas resumen.
- Visualizaciones.

---

## 8. Análisis de Resultados

Interpretación de los resultados obtenidos durante la evaluación.

**Contenido esperado**

- Impacto del sistema RAG.
- Beneficios de las técnicas implementadas.
- Limitaciones identificadas.
- Casos de éxito.
- Casos donde el sistema presenta limitaciones.
- Conclusiones.

---

# Relación con la Rúbrica

| Criterio | Sección |
|----------|---------|
| Construcción y documentación del corpus | Construcción del Corpus |
| Técnicas avanzadas de Retrieval | Técnicas Avanzadas de Retrieval |
| Integración de herramientas (Tool Use) | Integración de Herramientas |
| Evaluación mediante RAGAS y Harness | Evaluación del Sistema |
| Comparación de técnicas y análisis de resultados | Resultados y Análisis de Resultados |

---

# Próxima Fase

Una vez completada esta etapa, el proyecto continúa con **[M4 - Integración de Componentes Inteligentes](M4)**, donde se incorporarán componentes avanzados de inteligencia artificial dentro de la arquitectura de Amparo, justificando el patrón de integración seleccionado y evaluando su impacto mediante casos de prueba y métricas comparativas.