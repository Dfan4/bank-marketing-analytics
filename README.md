# Bank Marketing Analytics

Proyecto de analítica de negocio para la evaluación y optimización de campañas de marketing directo (llamadas telefónicas) en banca minorista, enfocado en maximizar la conversión de **depósitos a plazo** mediante un enfoque reproducible en Python.

> **Estado del proyecto:** Fase inicial de configuración (*scaffolding*). Actualmente el repositorio cuenta con la estructura base, configuración de rutas y pruebas de verificación del entorno (*smoke tests*); todavía no incluye pipeline de datos, scripts de análisis ni resultados generados.

---

## 1. Problema de negocio y objetivos

En banca minorista, las campañas de comercialización telefónica de depósitos a plazo implican costes directos relevantes —tiempo de agentes, infraestructura de *contact center* y riesgo de fatiga comercial en la cartera de clientes— frente a tasas de suscripción habitualmente reducidas. Ejecutar contactos masivos sin priorización degrada el retorno sobre la inversión comercial y empeora la experiencia del cliente.

Desde una perspectiva de consultoría en servicios financieros, este proyecto busca sentar las bases analíticas para transformar el histórico de campañas de telemarketing en decisiones comerciales accionables.

### Objetivos principales

- **Identificar perfiles con mayor propensión a la suscripción:** comprender qué atributos sociodemográficos, bancarios y de historial previo se asocian con una mayor contratación de depósitos a plazo.
- **Evaluar la eficiencia del esfuerzo comercial:** analizar la relación entre el número de contactos realizados por cliente, la cadencia de contacto y el resultado de la campaña para reducir intentos improductivos.
- **Optimizar canales y estacionalidad:** examinar el desempeño según el canal de contacto telefónico y el momento del año para orientar la asignación de capacidad del *contact center*.
- **Establecer una base técnica reproducible y auditable:** estructurar el código bajo buenas prácticas de ingeniería de datos que permitan evolucionar desde análisis exploratorio local hacia persistencia relacional y entregables ejecutivos.

### Preguntas clave de negocio (alcance analítico)

- ¿Qué segmentos de clientes conviene priorizar en futuras campañas de captación de pasivo?
- ¿A partir de qué volumen de contactos por cliente disminuyen las probabilidades de conversión?
- ¿Cómo influye el historial de campañas anteriores en la respuesta actual del cliente?

---

## 2. Dataset y nota de privacidad

### Fuente de datos

El proyecto utilizará el conjunto de datos público **UCI Bank Marketing**, disponible en el repositorio de Machine Learning de la Universidad de California en Irvine:

- **Referencia oficial:** [UCI Machine Learning Repository — Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing)

Este dataset recoge registros históricos de campañas de marketing directo realizadas mediante llamadas telefónicas por una entidad bancaria portuguesa con el objetivo de comercializar suscripciones a depósitos a plazo.

### Nota de privacidad y gobierno de datos

- **Datos exclusivamente públicos:** el proyecto trabaja únicamente con un dataset público de referencia académica y analítica. No contiene datos propietarios, secretos comerciales ni información confidencial de clientes reales de ninguna entidad actual.
- **Sin datos personales identificables (PII):** el conjunto de datos no incluye nombres, documentos de identidad, números de cuenta ni teléfonos que permitan identificar directamente a personas físicas.
- **Exclusión del control de versiones:** conforme a las reglas definidas en `.gitignore`, los archivos de datos locales colocados en `data/raw/` y `data/processed/`, así como las variables de entorno sensibles (`.env`), quedan excluidos de Git para mantener buenas prácticas de seguridad y gestión de repositorios desde el inicio.

---

## 3. Arquitectura y stack tecnológico

El repositorio adopta una estructura de paquete Python en formato **`src`-layout** orientada a la reproducibilidad, la separación de responsabilidades y la trazabilidad entre datos de entrada, transformaciones, análisis y pruebas.

### Stack tecnológico actual (configurado en `requirements.txt`)

- **Lenguaje:** Python (recomendado 3.10 o superior).
- **Manipulación y análisis de datos:** `pandas` (`>=2.2.0`), `numpy` (`>=1.26.0`).
- **Visualización:** `matplotlib` (`>=3.8.0`), `seaborn` (`>=0.13.0`).
- **Gestión de configuración:** `python-dotenv` (`>=1.0.0`) y rutas centralizadas en `src/bank_marketing/config.py`.
- **Calidad y pruebas:** `pytest` (`>=8.0.0`), configurado mediante `pytest.ini`.

### Arquitectura objetivo (fases posteriores)

En iteraciones futuras, la arquitectura prevé evolucionar desde el procesamiento local en archivos hacia una capa analítica persistente:

- **Base de datos relacional:** incorporación de **PostgreSQL** (con despliegue gestionado en **Neon**) para almacenar datos depurados, modelos analíticos orientados a consulta SQL y trazabilidad de ejecuciones.
- **Separación por capas:** ingesta y validación (`src/bank_marketing/data/`), cálculo analítico y generación de entregables (`src/bank_marketing/analysis/`), y pruebas automatizadas (`tests/`).

> Actualmente la integración con PostgreSQL/Neon y los módulos de ingesta y análisis aún no están implementados; forman parte de la hoja de ruta técnica del proyecto.

---

## 4. Estructura actual del repositorio

La siguiente estructura refleja exactamente los directorios y archivos existentes en el repositorio:

```text
bank-marketing-analytics/
├── .gitignore                        # Exclusión de entornos virtuales, .env, caché y archivos de datos
├── pytest.ini                        # Configuración de pytest (pythonpath = src, testpaths = tests)
├── README.md                         # Documentación principal del proyecto
├── requirements.txt                  # Dependencias base de Python
├── data/
│   ├── raw/
│   │   └── .gitkeep                  # Destino previsto para archivos originales sin modificar
│   └── processed/
│       └── .gitkeep                  # Destino previsto para datos depurados en fases posteriores
├── reports/
│   └── figures/
│       └── .gitkeep                  # Destino previsto para gráficos y entregables visuales
├── src/
│   └── bank_marketing/
│       ├── __init__.py               # Metadatos del paquete (__version__ = "0.1.0")
│       ├── config.py                 # Rutas base centralizadas (data/raw, data/processed, reports/figures)
│       ├── data/
│       │   └── __init__.py           # Espacio reservado para módulos de carga, validación y limpieza
│       └── analysis/
│           └── __init__.py           # Espacio reservado para métricas, segmentación y análisis
└── tests/
    ├── __init__.py
    └── test_smoke.py                 # Pruebas iniciales de verificación del paquete y directorios
```

---

## 5. Estado actual e instrucciones de ejecución

### Estado actual

El proyecto se encuentra en **fase inicial de configuración**:

- La estructura de carpetas, la configuración centralizada de rutas (`src/bank_marketing/config.py`) y las pruebas básicas de humo (`tests/test_smoke.py`) están operativas.
- **Aún no existe** un pipeline de ingesta/procesamiento ejecutable, scripts de análisis de negocio, integración con base de datos ni resultados o visualizaciones generadas.
- Los directorios `data/raw/`, `data/processed/` y `reports/figures/` están vacíos (salvo por los archivos `.gitkeep`).

### Prerrequisitos

- Python 3.10 o superior
- Git

### Configuración local y verificación del entorno

1. **Clonar el repositorio:**

   ```bash
   git clone <url-del-repositorio>
   cd bank-marketing-analytics
   ```

2. **Crear y activar el entorno virtual:**

   **Windows (PowerShell):**

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   **Linux / macOS:**

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Instalar las dependencias base:**

   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **Ejecutar las pruebas de verificación actuales (*smoke tests*):**

   ```bash
   pytest
   ```

   Este comando ejecuta `tests/test_smoke.py` y valida que el paquete `bank_marketing` se importa correctamente y que existen los directorios configurados en `src/bank_marketing/config.py`.

---

## 6. Próximos pasos

La evolución planificada del proyecto sigue una hoja de ruta incremental:

1. **Ingesta y validación de datos (`src/bank_marketing/data/`):** definir la descarga/carga controlada del dataset UCI Bank Marketing en `data/raw/`, validación de esquema, control de calidad de datos y generación de datasets procesados en `data/processed/`.
2. **Análisis exploratorio y segmentación comercial (`src/bank_marketing/analysis/`):** construir módulos reproducibles para calcular tasas de conversión, analizar eficiencia por número de contactos, canales y estacionalidad, y detectar segmentos prioritarios.
3. **Generación de entregables ejecutivos (`reports/figures/`):** producir visualizaciones y resúmenes orientados a dirección comercial y equipos de marketing bancario.
4. **Persistencia analítica con PostgreSQL / Neon:** diseñar el esquema relacional, incorporar scripts de carga a base de datos y documentar consultas SQL de seguimiento de campañas.
5. **Ampliación de pruebas automatizadas (`tests/`):** incorporar pruebas unitarias para reglas de limpieza, validaciones de calidad y cálculos de negocio a medida que se implemente el pipeline.
