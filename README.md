# Bank Marketing Analytics

Proyecto de análisis de datos bancarios desarrollado con **Python** y **Pandas** mediante scripts reproducibles para evaluar y optimizar campañas de marketing directo en el sector financiero.

---

## 1. Objetivo de negocio

Las campañas de marketing bancario (por ejemplo, la promoción de depósitos a plazo u otros productos de ahorro e inversión) requieren equilibrar el coste operativo de contactar clientes con la tasa de conversión obtenida.

Este proyecto tiene como objetivo transformar datos históricos de campañas en información accionable para responder preguntas clave de negocio:

- **Perfil de conversión:** ¿Qué segmentos de clientes (edad, ocupación, situación financiera, historial de contacto) presentan mayor propensión a contratar el producto?
- **Eficiencia de campañas:** ¿Cuántos contactos son óptimos antes de generar rendimientos decrecientes o fatiga en el cliente?
- **Canales y temporalidad:** ¿Qué canales de comunicación y periodos del año ofrecen mejor tasa de respuesta?

### KPIs principales

- **Tasa de conversión global y por segmento** (`suscripciones / total de clientes contactados`).
- **Promedio de contactos por conversión** (eficiencia operativa de la campaña).
- **Distribución de conversión por canal y mes** (priorización de recursos comerciales).

---

## 2. Arquitectura del proyecto

El repositorio sigue un **`src`-layout** basado en scripts reproducibles, separando estrictamente los datos originales, la lógica de transformación/análisis y las pruebas automatizadas:

```text
bank-marketing-analytics/
├── .gitignore                        # Ignora entornos virtuales, .env, caché y datos pesados
├── pytest.ini                        # Configuración de pytest (pythonpath = src)
├── README.md                         # Documentación principal del proyecto
├── requirements.txt                  # Dependencias Python del proyecto
├── data/
│   ├── raw/                          # Datos originales e inmutables (no versionados en Git)
│   └── processed/                    # Datasets limpios y listos para análisis (no versionados)
├── reports/
│   └── figures/                      # Gráficas y entregables generados por scripts
├── src/
│   └── bank_marketing/
│       ├── __init__.py
│       ├── config.py                 # Rutas base y configuración centralizada
│       ├── data/                     # Carga, validación y limpieza de datos con Pandas
│       │   └── __init__.py
│       └── analysis/                 # Métricas, segmentación y generación de reportes
│           └── __init__.py
└── tests/
    ├── __init__.py
    └── test_smoke.py                 # Pruebas iniciales de verificación del entorno
```

### Flujo de datos

1. **Ingesta (`data/raw/`)**: Los datasets originales se depositan aquí sin modificaciones manuales para garantizar trazabilidad.
2. **Procesamiento (`src/bank_marketing/data/`)**: Scripts reproducibles con Pandas que validan esquemas, limpian valores nulos/atípicos y generan datasets normalizados en `data/processed/`.
3. **Análisis y reporte (`src/bank_marketing/analysis/`)**: Cálculo de KPIs, segmentaciones y exportación de resultados/gráficas en `reports/figures/`.
4. **Verificación (`tests/`)**: Pruebas unitarias con `pytest` para validar transformaciones y métricas críticas.

---

## 3. Cómo ejecutar el proyecto

### Prerrequisitos

- Python 3.10 o superior
- Git

### 1. Clonar el repositorio

```bash
git clone <url-del-repositorio>
cd bank-marketing-analytics
```

### 2. Crear y activar el entorno virtual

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

### 3. Instalar dependencias

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Preparar los datos de entrada

Coloca los archivos de datos originales (por ejemplo, `bank-additional-full.csv`) dentro de `data/raw/`. Estos archivos son ignorados automáticamente por Git.

### 5. Ejecutar pruebas y scripts

Para verificar que la estructura y las pruebas unitarias funcionan correctamente:

```bash
pytest
```

Para ejecutar scripts del paquete desde la raíz del proyecto:

**Windows (PowerShell):**

```powershell
$env:PYTHONPATH="src"
python -m bank_marketing.<modulo>
```

**Linux / macOS:**

```bash
PYTHONPATH=src python -m bank_marketing.<modulo>
```

## Notas de entorno (Semana 1)
- Rutas centralizadas en `src/bank_marketing/config.py`.
