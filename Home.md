Welcome to the Amparo wiki!
# Amparo

## Descripción

Amparo es un asistente jurídico basado en Inteligencia Artificial desarrollado como un proyecto de especialización de modelos de lenguaje mediante Fine-Tuning con LoRA. Su propósito es mejorar el desempeño de un modelo base en tareas de comprensión, razonamiento y generación de respuestas dentro del dominio jurídico, proporcionando respuestas fundamentadas en información legal estructurada y evaluadas mediante métricas reproducibles.

El proyecto comprende todas las etapas del ciclo de desarrollo de un modelo especializado: selección y justificación del modelo base, construcción y documentación del conjunto de datos, entrenamiento mediante técnicas de adaptación eficiente de parámetros (LoRA), evaluación comparativa frente al modelo original y análisis de resultados. Todo el proceso se desarrolla bajo principios de reproducibilidad, trazabilidad y documentación técnica.

---

# Objetivos

## Objetivo General

Especializar un modelo de lenguaje para el dominio jurídico mediante Fine-Tuning con LoRA, evaluando su desempeño frente al modelo base utilizando métricas cuantitativas y análisis cualitativo.

## Objetivos Específicos

- Seleccionar un modelo base adecuado para el dominio jurídico.
- Justificar técnicamente la elección del modelo considerando tamaño, licencia, idioma, arquitectura y tokenización.
- Construir un conjunto de datos documentado y reproducible.
- Implementar el proceso de Fine-Tuning utilizando LoRA.
- Evaluar el rendimiento del modelo antes y después del entrenamiento.
- Documentar el proceso completo para garantizar su reproducibilidad.

---

# Selección del Modelo Base

La selección del modelo se realizará con base en los siguientes criterios:

- Arquitectura del modelo.
- Número de parámetros.
- Licencia de uso.
- Soporte para español.
- Calidad del tokenizador.
- Requerimientos computacionales.
- Desempeño reportado en tareas de instrucción.
- Compatibilidad con LoRA y el ecosistema Hugging Face.

La decisión final estará respaldada por evidencia técnica y bibliográfica.

---

# Dataset

El conjunto de datos será construido específicamente para el dominio jurídico y contará con documentación completa que incluirá:

- Origen de los datos.
- Licencia de uso.
- Tamaño del dataset.
- Criterios de inclusión.
- Criterios de exclusión.
- Proceso de limpieza.
- Limitaciones conocidas.
- División reproducible en entrenamiento, validación y prueba.

---

# Fine-Tuning

El entrenamiento se realizará mediante LoRA (Low-Rank Adaptation) utilizando el ecosistema de Hugging Face.

Durante el proceso se documentarán los siguientes aspectos:

- Hiperparámetros utilizados.
- Configuración del entrenamiento.
- Tiempo de ejecución.
- Recursos computacionales.
- Versiones de dependencias.
- Procedimiento de reproducibilidad.

---

# Evaluación

El modelo ajustado será comparado con el modelo base mediante una línea base (Baseline) utilizando métricas objetivas y evaluación cualitativa.

El reporte incluirá:

- Métricas de entrenamiento.
- Comparación entre modelos.
- Casos donde el modelo mejora.
- Casos donde el modelo no presenta mejoras.
- Análisis de fortalezas y limitaciones.

---

# Tecnologías

- Python
- PyTorch
- Hugging Face Transformers
- PEFT
- TRL
- LoRA
- FastAPI
- Pandas
- Scikit-learn
- PostgreSQL
- Docker
- Git
- GitHub

---

# Estado del Proyecto

| Actividad | Estado |
|------------|---------|
| Selección del modelo base | En desarrollo |
| Construcción del dataset | Pendiente |
| Fine-Tuning con LoRA | Pendiente |
| Evaluación | Pendiente |
| Documentación | En desarrollo |

---