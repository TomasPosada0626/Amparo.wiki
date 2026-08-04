# Amparo

## Descripción

**Amparo** es un asistente jurídico basado en Inteligencia Artificial diseñado para proporcionar respuestas fundamentadas sobre el derecho colombiano mediante el uso de modelos de lenguaje especializados, técnicas de Fine-Tuning, Retrieval-Augmented Generation (RAG) y herramientas de recuperación de información.

El proyecto sigue una metodología incremental, donde cada fase documenta el proceso de diseño, implementación y evaluación del sistema, garantizando la reproducibilidad de los experimentos y la trazabilidad de las decisiones técnicas.

La documentación de esta wiki reúne toda la evidencia del desarrollo, desde la selección del modelo base hasta la evaluación final del sistema, siguiendo las mejores prácticas de ingeniería de software e inteligencia artificial aplicada.

---

# Objetivo General

Diseñar, desarrollar y evaluar un asistente jurídico inteligente para el dominio legal colombiano mediante la especialización de modelos de lenguaje y la integración de técnicas modernas de recuperación de información y evaluación de sistemas basados en IA.

---

# Arquitectura General

La arquitectura del proyecto evoluciona a lo largo de los diferentes hitos del desarrollo. En términos generales, el sistema está compuesto por los siguientes módulos:

- Modelo base de lenguaje (LLM)
- Fine-Tuning mediante LoRA
- Base de conocimiento jurídica
- Sistema RAG
- Herramientas externas (Tool Use)
- Módulo de evaluación
- Interfaz de usuario

> **Nota:** El diagrama de arquitectura será incorporado una vez finalice el diseño del sistema.

---

# Tecnologías

| Categoría | Tecnologías |
|-----------|-------------|
| Lenguaje | Python |
| Framework de IA | PyTorch, Hugging Face Transformers |
| Fine-Tuning | PEFT, LoRA, TRL |
| Backend | FastAPI |
| Base de datos | PostgreSQL |
| Recuperación | FAISS / pgvector *(por definir)* |
| Contenedores | Docker |
| Control de versiones | Git, GitHub |

---

# Documentación del Proyecto

La documentación se encuentra organizada por hitos del proyecto.

| Milestone | Descripción |
|-----------|-------------|
| **M1 - Preparación del Fine-Tuning** | Selección y justificación del modelo base, construcción del dataset, entrenamiento inicial y establecimiento del baseline. |
| **M2 - Evaluación del Modelo** | Implementación del harness de evaluación, métricas clásicas, LLM-as-a-Judge, mitigación de sesgos y análisis del desempeño. |
| **M3 - Sistema RAG** | Construcción del corpus jurídico, implementación del pipeline de recuperación, técnicas avanzadas de retrieval, tool use y evaluación mediante RAGAS. |
| **M4 - Integración de Componentes Inteligentes** | Integración de componentes inteligentes dentro del sistema, justificación de la arquitectura seleccionada y evaluación de su impacto. |
| **M5 - Entrega Final** | Documentación final del proyecto, resultados consolidados, conclusiones, limitaciones y trabajo futuro. |

---

# Estado del Proyecto

| Fase | Estado |
|------|--------|
| Planeación | En desarrollo |
| Investigación | En desarrollo |
| Implementación | Pendiente |
| Evaluación | Pendiente |
| Documentación | En desarrollo |