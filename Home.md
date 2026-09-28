# Amparo

## Descripción

**Amparo** es un asistente jurídico basado en Inteligencia Artificial desarrollado para el dominio del derecho colombiano. El proyecto tiene como objetivo especializar un modelo de lenguaje mediante técnicas de Fine-Tuning y Retrieval-Augmented Generation (RAG), integrando herramientas de recuperación de información y metodologías de evaluación reproducibles para mejorar la calidad, precisión y fundamentación de las respuestas generadas.

La documentación de esta wiki reúne todas las fases del desarrollo del proyecto, desde la selección del modelo base y la construcción del conjunto de datos hasta la evaluación del sistema, la integración de componentes inteligentes y la consolidación de los resultados finales.

---

# Objetivo General

Diseñar, desarrollar y evaluar un asistente jurídico inteligente para el dominio legal colombiano mediante la especialización de modelos de lenguaje y la integración de técnicas modernas de recuperación de información, siguiendo principios de reproducibilidad, trazabilidad y buenas prácticas de ingeniería de software.

---

# Arquitectura General

El sistema está compuesto por varios módulos que evolucionan durante el desarrollo del proyecto.

- Modelo de Lenguaje (LLM)
- Fine-Tuning mediante LoRA
- Base de conocimiento jurídica
- Sistema Retrieval-Augmented Generation (RAG)
- Herramientas externas (Tool Use)
- Módulo de evaluación
- Interfaz de usuario

> **Nota:** El diagrama de arquitectura será incorporado una vez finalice el diseño del sistema.

---

# Tecnologías

| Categoría | Tecnologías |
|-----------|-------------|
| Lenguaje | Python |
| Frameworks de IA | PyTorch, Hugging Face Transformers |
| Fine-Tuning | PEFT, LoRA, TRL |
| Backend | FastAPI |
| Base de Datos | PostgreSQL |
| Recuperación de Información | FAISS / pgvector *(por definir)* |
| Contenedores | Docker |
| Control de Versiones | Git, GitHub |

---

# Documentación del Proyecto

| Milestone | Descripción |
|-----------|-------------|
| [M1 - Preparación del Fine-Tuning](M1-‐-Preparación-del-Fine‐Tuning) | Selección y justificación del modelo base, construcción y documentación del dataset, entrenamiento mediante LoRA y establecimiento del baseline. |
| [M2 - Evaluación del Modelo](M2-‐-Evaluación-del-Modelo) | Implementación del harness de evaluación, métricas clásicas, LLM-as-a-Judge, métricas del dominio jurídico, mitigación de sesgos y análisis de resultados. |
| **[M3 - Sistema RAG](M3-‐-Sistema-RAG-—-decisiones)** | Construcción del corpus jurídico, implementación del pipeline de Retrieval-Augmented Generation (ingenuo + avanzado + agéntico), técnicas avanzadas de recuperación, integración de herramientas externas, optimización del prompt con DSPy y evaluación mediante RAGAS. |
| **[M4 - Integración de Componentes Inteligentes](M4)** | Integración de componentes inteligentes dentro de la arquitectura del sistema, justificación del patrón de integración seleccionado y evaluación de su impacto. |
| **[M5 - Resultados y Conclusiones](M5)** | Consolidación de resultados, análisis final del sistema, limitaciones identificadas, conclusiones y trabajo futuro. |

---

# Estado del Proyecto

| Fase | Estado |
|------|--------|
| Planeación | Completada |
| Selección del modelo base | Completada — Qwen2.5-7B-Instruct ([detalle en M1](M1-‐-Preparación-del-Fine‐Tuning)) |
| Construcción del dataset | Completada — 1320 ejemplos, 24 categorías ([detalle en M1](M1-‐-Preparación-del-Fine‐Tuning)) |
| Fine-Tuning | Completada — LoRA sobre Qwen2.5-7B-Instruct, run W&B `lora-Qwen2.5-7B-Instruct` ([detalle en M1](M1-‐-Preparación-del-Fine‐Tuning)) |
| Evaluación (Baseline M1) | Completada — baseline 3.5% → fine-tuned 17.5% (+14.0 en las 24/24 categorías) ([detalle en M1](M1-‐-Preparación-del-Fine‐Tuning)) |
| Evaluación (M2) | Completada — juez 4.02→4.28 (1-5), similitud léxica 3.4%→18.5%, cumplimiento de no-inventar-citas 73.6%→100% ([detalle en M2](M2-‐-Evaluación-del-Modelo)) |
| Implementación del sistema RAG | Completada — ingenuo (S07) + avanzado hybrid/rerank (S08) + agéntico ReAct (S10) + optimización de prompt con DSPy, evaluado con RAGAS ([detalle en M3](M3-‐-Sistema-RAG-—-decisiones)) |
| Integración de componentes inteligentes | Pendiente |
| Documentación final | Pendiente |