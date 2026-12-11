# Bank Marketing Analytics

Proyecto de analítica de negocio para la evaluación y optimización de campañas de telemarketing en banca minorista enfocadas en la suscripción de **depósitos a plazo** —un **producto de pasivo / captación de liquidez (no un producto de crédito)**—, construido con un flujo reproducible en Python y Pandas.

> **Estado del proyecto (cierre de Semana 2):** Pipeline analítico local completado y verificado. El repositorio cuenta con auditoría de calidad en solo lectura (`audit.py`), análisis exploratorio de negocio con separación estricta EX-ANTE / EX-POST (`eda.py`), generación reproducible de 3 visualizaciones ejecutivas (`visualizations.py`), pruebas unitarias sintéticas con `pytest` y documentación de hallazgos y recomendaciones comerciales.

---

## 1. Contexto de negocio y naturaleza del producto

En banca minorista, la comercialización telefónica de **depósitos a plazo** persigue **captar pasivo y liquidez estable** para financiar el balance de la entidad, no conceder financiación ni asumir riesgo de crédito directo al cliente. Esta distinción es clave para interpretar las variables del dataset:

- El objetivo comercial mide la contratación de un **producto de ahorro y pasivo**, por lo que factores como el nivel de tipos de interés (Euríbor 3M), la liquidez disponible del cliente o el resultado de campañas anteriores pesan más que el apetito de crédito.
- Al mismo tiempo, las campañas masivas de *contact center* sin priorización generan un elevado consumo de horas de agente en llamadas no convertidas y fatiga comercial en la cartera.

### Separación estricta EX-ANTE vs. EX-POST (*Data Leakage*)

Todas las métricas y visualizaciones del proyecto se dividen de forma estricta en dos bloques:

- **Bloque EX-ANTE:** información disponible *antes* de iniciar la llamada (canal de contacto, intentos de contacto en campaña, Euríbor 3M, historial de impago, resultado de campaña previa, perfil profesional y mes). Son los únicos atributos válidos para segmentación, reglas de negocio y futuros modelos predictivos.
- **Bloque EX-POST:** la duración de la llamada solo se conoce al colgar y está directamente condicionada por el resultado comercial. Se aísla exclusivamente para estimar el **coste operativo en horas de *call center*** y queda prohibida en cualquier decisión comercial ex-ante.

---

## 2. Dataset, auditoría de calidad y gobierno de datos

### Fuente y privacidad

- **Dataset público:** [UCI Machine Learning Repository — Bank Marketing (`bank-additional-full.csv`)](https://archive.ics.uci.edu/dataset/222/bank+marketing), correspondiente a campañas telefónicas de una entidad bancaria portuguesa (2008–2010).
- **Privacidad:** datos exclusivamente públicos sin información personal identificable (PII).
- **Gobierno en Git (`.gitignore`):** `data/raw/*`, `data/processed/*` y todos los archivos de datos (`*.csv`, `*.parquet`, etc.) permanecen estrictamente bloqueados fuera del repositorio; únicamente se versionan los 3 entregables gráficos finales mediante la excepción `!reports/figures/*.png`.

### Resultados de la auditoría de calidad (`audit.py`)

| Métrica de calidad | Resultado verificado | Interpretación analítica |
| --- | ---: | --- |
| Dimensiones del dataset | **41.188 filas × 21 columnas** | Esquema validado en solo lectura (`sep=';'`). |
| Duplicados exactos | **12 filas (0,03 %)** | Impacto marginal; se preservan sin mutar el crudo. |
| Nulos reales (`NaN`) | **0 (0,00 %)** | No hay valores vacíos técnicos; los faltantes están codificados. |
| Nulos encubiertos (`'unknown'`) | **12.718 celdas** | Concentrados en `default` (8.597; 20,87 %), `education` (1.731; 4,20 %), `housing` (990; 2,40 %), `loan` (990; 2,40 %), `job` (330; 0,80 %) y `marital` (80; 0,19 %). |
| Intersección `housing` vs. `loan == 'unknown'` | **990 exactos (2,40 %)** | **Coincidencia 100 % exacta:** 990 registros tienen ambos en `'unknown'`, con **0** casos exclusivos en `housing` y **0** en `loan`. Evidencia un fallo conjunto de carga/visibilidad del bloque de productos de activo en el CRM, no ausencia aleatoria independiente. |
| Centinela `pdays == 999` | **39.673 filas (96,32 %)** | Clientes sin contacto previo en campañas anteriores (valor centinela, no magnitud numérica). |
| Variable objetivo (`y == 'yes'`) | **4.640 / 41.188 (11,27 %)** | Desbalanceo moderado: 36.548 llamadas fallidas (`no`, 88,73 %) frente a 4.640 contrataciones (`yes`). |

---

## 3. Hallazgos cuantificados de negocio (Semana 2)

### 3.1 Canal de contacto y curva de fatiga comercial (EX-ANTE)

![Canal de contacto y fatiga comercial (EX-ANTE)](reports/figures/01_ex_ante_channel_and_fatigue.png)

- **Canal de contacto:** las llamadas a móvil convierten al **14,74 %** (3.853 contrataciones sobre 26.144 llamadas; 63,47 % del volumen), casi **2,8×** la eficacia del teléfono fijo, que convierte solo al **5,23 %** (787 contrataciones sobre 15.044 llamadas; 36,53 % del volumen).
- **Fatiga comercial:** la conversión cae de forma monótona a medida que aumentan los intentos de contacto sobre el mismo cliente:
  - **1 intento:** **13,04 %** (n = 17.642; 2.300 contrataciones)
  - **2 intentos:** **11,46 %** (n = 10.570; 1.211 contrataciones)
  - **3 intentos:** **10,75 %** (n = 5.341; 574 contrataciones)
  - **4–5 intentos:** **8,68 %** (n = 4.250; 369 contrataciones)
  - **6+ intentos:** **5,49 %** (n = 3.385; 186 contrataciones) — consume el **8,22 %** de las llamadas totales para aportar solo el **4,01 %** de las contrataciones.

### 3.2 Contexto macroeconómico y señal de riesgo crediticio (EX-ANTE)

![Contexto macroeconómico y riesgo crediticio (EX-ANTE)](reports/figures/02_ex_ante_macro_and_risk.png)

- **Ciclo macroeconómico — Euríbor 3M:** es uno de los mayores impulsores de conversión en el histórico:
  - **Euríbor < 1 %:** **45,71 %** (n = 3.890; 1.778 contrataciones)
  - **Euríbor 1 % – 2 %:** **15,85 %** (n = 9.608; 1.523 contrataciones)
  - **Euríbor 2 % – 4 %:** **7,14 %** (n = 14; 1 contratación — tramo sin volumen suficiente para inferencia)
  - **Euríbor >= 4 %:** **4,83 %** (n = 27.676; 1.338 contrataciones) — concentró el **67,19 %** del esfuerzo comercial en el entorno menos favorable.
- **Riesgo crediticio — historial de impago (categoría «Sin dato» preservada):**
  - **Sin impago:** **12,88 %** (n = 32.588; 4.197 contrataciones)
  - **Sin dato:** **5,15 %** (n = 8.597; 443 contrataciones) — representa el 20,87 % de la cartera y convierte **2,5× menos** que los clientes sin impago. Eliminarlo o imputarlo a la moda destruiría una señal relevante de vinculación y calidad de perfilamiento del cliente.
  - **Con impago:** **0,00 %** (n = 3; 0 contrataciones) — muestra testimonial sin significación estadística.

### 3.3 Otros segmentos EX-ANTE y alerta de *confounding* mensual

- **Resultado de campaña previa:** quienes contrataron en la campaña anterior convierten al **65,11 %** (n = 1.373; 894 contrataciones), frente al **14,23 %** entre clientes con intento previo fallido (n = 4.252) y el **8,83 %** entre clientes sin contacto previo (n = 35.563).
- **Perfil profesional:** lideran en tasa de conversión los estudiantes (**31,43 %**, n = 875), jubilados (**25,23 %**, n = 1.720) y desempleados (**14,20 %**, n = 1.014); en volumen absoluto destaca el personal administrativo (**12,97 %**, n = 10.422; 1.352 contrataciones), mientras que los perfiles manuales y operarios convierten al **6,89 %** (n = 9.254).
- **Variable de confusión (*confounding*) entre calendario y Euríbor 3M:** marzo (**50,55 %**, n = 546), diciembre (**48,90 %**, n = 182), septiembre (**44,91 %**, n = 570) y octubre (**43,87 %**, n = 718) muestran picos aparentes frente a meses masivos como mayo (**6,43 %**, n = 13.769), julio (**9,05 %**, n = 7.174) y agosto (**10,60 %**, n = 6.178). Sin embargo, **no debe interpretarse como estacionalidad pura del calendario**:
  - En marzo, septiembre, octubre y diciembre, entre el **90,7 % y el 100,0 %** de las llamadas se realizaron con un Euríbor 3M inferior al 2 % (Euríbor medio entre **0,83 % y 1,20 %**), con volúmenes mucho menores (4,89 % del total acumulado) y predominio del canal móvil (78,4 %–89,0 %).
  - Por el contrario, mayo, julio y agosto registran un Euríbor mediano de **4,86 %–4,96 %** (y en mayo solo un 40,1 % de llamadas a móvil). El efecto calendario está fuertemente confundido con el cambio de ciclo macroeconómico (2008 frente a 2009–2010) y la estrategia de contacto aplicada en cada fase.

### 3.4 Coste operativo de *call center* (EX-POST — Advertencia de *Data Leakage*)

![Coste operativo de call center por resultado (EX-POST — Data Leakage)](reports/figures/03_ex_post_call_duration_cost.png)

> **Advertencia de *Data Leakage*:** la duración de la llamada solo se conoce cuando esta termina y está directamente condicionada por el interés del cliente. Estas métricas sirven exclusivamente para dimensionar el coste operativo ex-post.

- **Consumo total de capacidad:** **2.955,07 horas** acumuladas de teléfono.
- **Llamadas sin contratación:** **2.242,07 horas (75,87 % del tiempo total)** distribuidas en 36.548 llamadas (media: **220,84 s**, mediana: **163,50 s**).
- **Contrataciones:** **713,00 horas (24,13 % del tiempo total)** en 4.640 llamadas (media: **553,19 s**, mediana: **449,00 s** — mediana **2,75×** superior a las llamadas sin contratación).
- **Implicación operativa:** tres de cada cuatro horas de agente se consumen en contactos que no convierten; reducir llamadas de baja propensión ex-ante libera capacidad significativa para dedicar mayor tiempo consultivo a segmentos prioritarios.

---

## 4. Recomendaciones comerciales EX-ANTE y *trade-offs*

| Palanca EX-ANTE | Acción propuesta | Evidencia cuantitativa | *Trade-off* y riesgo a gestionar |
| --- | --- | --- | --- |
| **1. Tope de fatiga comercial** | Establecer un límite operativo de **3 a 4 intentos** por cliente y campaña, derivando los casos de 6 o más intentos a pausa comercial o canal digital. | El tramo de 6+ intentos cae al **5,49 %** (8,22 % del esfuerzo para 4,01 % de las contrataciones). | **Ahorro de horas vs. contrataciones marginales:** cortar a partir del 6.º intento elimina ~3.385 llamadas improductivas, pero renuncia a ~186 contrataciones marginales si no se reasigna esa capacidad a clientes de 1.º–2.º intento. |
| **2. Priorización de canal** | Priorizar el teléfono móvil en colas salientes y actualizar números móviles en CRM antes de lanzar campañas sobre teléfono fijo. | El móvil (**14,74 %**) multiplica por **2,8×** la conversión del teléfono fijo (**5,23 %**). | **Eficiencia vs. cobertura de cartera:** excluir por completo el teléfono fijo reduciría alcance en perfiles sénior (jubilados) que pueden tener buena conversión pero solo teléfono fijo registrado. |
| **3. Priorización de cartera** | Colocar en cola prioritaria a clientes con contratación previa exitosa, perfiles de estudiantes, jubilados y administrativos, y clientes sin impago; mantener el segmento «Sin dato» de impago en una cola separada de menor prioridad y saneamiento de datos. | La contratación previa exitosa convierte al **65,11 %**; el segmento «Sin dato» de impago convierte al **5,15 %** frente al **12,88 %** de los clientes sin impago. | **Concentración vs. escala:** los segmentos de máxima tasa (contratación previa exitosa, estudiantes, jubilados) representan volúmenes acotados; cumplir objetivos de captación de pasivo exige combinarlos con segmentos masivos bien filtrados (administrativos y técnicos). |
| **4. Calibración al ciclo macroeconómico** | Ajustar intensidad de campañas y propuesta de valor del depósito según el régimen de tipos de interés, evitando asumir que marzo, septiembre, octubre o diciembre repiten tasas del 45 %–50 % en contextos de Euríbor alto. | Euríbor < 1 %: **45,71 %** frente a >= 4 %: **4,83 %**; los picos mensuales coinciden con Euríbor bajo (*confounding*). | **Oportunismo macro vs. continuidad comercial:** el banco no controla el Euríbor y puede necesitar liquidez incluso con tipos altos; en esos ciclos conviene endurecer filtros ex-ante en lugar de realizar barridos masivos. |

---

## 5. Estructura del repositorio

```text
bank-marketing-analytics/
├── .gitignore                                      # Bloquea data/raw/* y data/processed/*; permite reports/figures/*.png
├── pytest.ini                                      # pythonpath = src, testpaths = tests
├── README.md                                       # Documentación ejecutiva y técnica (cierre Semana 2)
├── requirements.txt                                # Dependencias base (pandas, numpy, matplotlib, seaborn, dotenv, pytest)
├── data/
│   ├── raw/
│   │   └── .gitkeep                                # Ubicación local de bank-additional-full.csv (excluido de Git)
│   └── processed/
│       └── .gitkeep                                # Reservado para salidas procesadas (excluido de Git)
├── reports/
│   └── figures/
│       ├── .gitkeep
│       ├── 01_ex_ante_channel_and_fatigue.png      # Gráfico ejecutivo 1 (EX-ANTE)
│       ├── 02_ex_ante_macro_and_risk.png           # Gráfico ejecutivo 2 (EX-ANTE)
│       └── 03_ex_post_call_duration_cost.png       # Gráfico ejecutivo 3 (EX-POST con alerta Data Leakage)
├── src/
│   └── bank_marketing/
│       ├── __init__.py                             # Metadatos del paquete (__version__ = "0.1.0")
│       ├── config.py                               # Rutas centralizadas y nombres de figuras
│       ├── data/
│       │   ├── __init__.py
│       │   └── audit.py                            # Carga en solo lectura, validación de esquema y auditoría de calidad
│       └── analysis/
│           ├── __init__.py
│           ├── eda.py                              # EDA de negocio EX-ANTE y EX-POST
│           └── visualizations.py                   # Generación reproducible de los 3 PNG (Matplotlib Agg)
└── tests/
    ├── __init__.py
    ├── test_smoke.py                               # Verificación del paquete y directorios base
    ├── test_data_audit.py                          # Pruebas unitarias sintéticas de audit.py
    ├── test_analysis_eda.py                        # Pruebas unitarias sintéticas de eda.py
    └── test_analysis_visualizations.py             # Pruebas unitarias sintéticas de visualizations.py (tmp_path)
```

---

## 6. Instalación y comandos reproducibles

### Prerrequisitos

- Python 3.10 o superior
- Archivo original `bank-additional-full.csv` descargado desde UCI y colocado localmente en `data/raw/bank-additional-full.csv` (los tests unitarios **no** requieren este archivo).

### Preparación del entorno

**Bash (Linux / macOS / Git Bash):**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Ejecución del pipeline analítico y pruebas

> **Nota sobre `PYTHONPATH`:** el proyecto utiliza estructura `src`-layout. `pytest` configura `pythonpath = src` automáticamente mediante `pytest.ini`; para los comandos `python -m bank_marketing...` se indica `PYTHONPATH=src`.

**Bash (Linux / macOS / Git Bash):**

```bash
# 1. Auditoría de calidad de datos (solo lectura)
PYTHONPATH=src python -m bank_marketing.data.audit

# 2. Análisis exploratorio de negocio (EX-ANTE y EX-POST)
PYTHONPATH=src python -m bank_marketing.analysis.eda

# 3. Generación reproducible de los 3 gráficos PNG ejecutivos en reports/figures/
PYTHONPATH=src python -m bank_marketing.analysis.visualizations

# (Opcional) Rutas personalizadas de entrada/salida:
PYTHONPATH=src python -m bank_marketing.analysis.visualizations --path data/raw/bank-additional-full.csv --output-dir reports/figures

# 4. Suite completa de pruebas unitarias sintéticas (sin depender del CSV real)
python -m pytest -v
```

**Windows (PowerShell):**

```powershell
# 1. Auditoría de calidad de datos (solo lectura)
$env:PYTHONPATH="src"; python -m bank_marketing.data.audit

# 2. Análisis exploratorio de negocio (EX-ANTE y EX-POST)
$env:PYTHONPATH="src"; python -m bank_marketing.analysis.eda

# 3. Generación reproducible de los 3 gráficos PNG ejecutivos en reports/figures/
$env:PYTHONPATH="src"; python -m bank_marketing.analysis.visualizations

# (Opcional) Rutas personalizadas de entrada/salida:
$env:PYTHONPATH="src"; python -m bank_marketing.analysis.visualizations --path data/raw/bank-additional-full.csv --output-dir reports/figures

# 4. Suite completa de pruebas unitarias sintéticas (sin depender del CSV real)
python -m pytest -v
```

---

## 7. Limitaciones analíticas

1. **Análisis observacional y univariante:** las tasas por segmento no controlan simultáneamente variables de confusión (como el cruce entre mes, Euríbor 3M, canal de contacto y volumen de campaña). Las relaciones observadas indican asociación histórica, no causalidad directa.
2. **Ausencia de economía unitaria completa:** el dataset no incluye importe medio del depósito captado, margen financiero neto por depósito ni coste horario real del *contact center*, por lo que el ROI monetario exacto no puede calcularse sin supuestos externos.
3. **Contexto histórico específico (2008–2010):** los datos reflejan un periodo excepcional de la crisis financiera europea con caídas pronunciadas del Euríbor en Portugal; los umbrales macroeconómicos deben recalibrarse antes de trasladarlos a entornos actuales.
4. **Calidad de captura en CRM:** el bloque sin dato (20,87 % en historial de impago y la coincidencia exacta de 990 clientes sin información simultánea de hipoteca ni préstamo personal) limita la trazabilidad patrimonial completa de parte de la cartera.
5. **Restricción estricta sobre la duración de llamada:** las métricas de horas y duración media o mediana son estrictamente ex-post y no pueden incorporarse a reglas de marcación ni modelos predictivos previos a la llamada.

---

## 8. Próximo paso: persistencia analítica en PostgreSQL / Neon

El siguiente hito (Semana 3) llevará esta base analítica hacia una capa relacional persistente en **PostgreSQL gestionado en Neon**:

1. **Diseño de esquema relacional:** modelar tablas normalizadas/analíticas para campañas, atributos de cliente, contexto macroeconómico y resultados de contacto, incorporando trazabilidad de calidad (`is_housing_loan_unknown`, banderas de centinela `pdays_not_contacted`).
2. **Pipeline de carga reproducible (ETL):** módulo en `src/bank_marketing/data/` configurado mediante variables de entorno (`.env` excluido de Git) para cargar de forma idempotente los datos validados en PostgreSQL/Neon.
3. **Capa SQL de negocio:** vistas y consultas SQL versionadas para reproducir KPIs EX-ANTE/EX-POST, análisis bivariante (`month × euribor3m`, `contact × campaign`) y tablas listas para consumo en BI o modelado posterior.
