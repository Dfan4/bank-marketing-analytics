# Bank Marketing Analytics — Optimización Comercial de Depósitos a Plazo

Solución analítica integral de negocio e ingeniería de datos para evaluar y optimizar campañas telefónicas de captación de **depósitos a plazo** —un **producto de pasivo y captación de liquidez bancaria (no de crédito)**— sobre **41.188 contactos históricos**, combinando un pipeline reproducible en **Python/Pandas**, persistencia relacional en **PostgreSQL (Neon)** y una **capa analítica SQL de solo lectura** gobernada contra *data leakage*.

---

## 1. Resumen ejecutivo y problema de negocio

En banca minorista, las campañas masivas de *contact center* para captar depósitos a plazo sin priorización comercial generan una fuerte asimetría entre esfuerzo operativo y captación efectiva de pasivo. El diagnóstico cuantificado sobre el histórico de 41.188 contactos revela un problema estructural de eficiencia:

| Indicador clave | Resultado verificado | Implicación para dirección comercial y operaciones |
| --- | ---: | --- |
| Contactos analizados | **41.188 llamadas** | Cartera histórica completa preservada sin mutación del origen. |
| Conversión global (`y = 'yes'`) | **11,27 % (4.640 ventas)** | 36.548 llamadas (88,73 %) no culminan en contratación. |
| Capacidad total de *call center* (EX-POST) | **2.955,07 horas** | Consumo acumulado de tiempo de agente en campaña. |
| **Horas consumidas sin contratación (EX-POST)** | **2.242,07 h (75,87 %)** | **Tres de cada cuatro horas** de *call center* se destinan a contactos fallidos. |
| Brecha canal móvil vs. fijo (EX-ANTE) | **14,74 % vs. 5,23 %** | El canal móvil multiplica por **2,8×** la conversión del teléfono fijo. |
| Sensibilidad al ciclo de tipos (Euríbor 3M) | **45,71 % vs. 4,83 %** | El **67,19 %** del esfuerzo se concentró con Euríbor ≥ 4 % (mínima conversión). |

**Objetivo del proyecto:** dotar a dirección comercial, operaciones de *contact center* y riesgos de una base analítica auditable —reconciliada al decimal entre Python y PostgreSQL— para reasignar capacidad de marcación hacia segmentos ex-ante rentables, controlar la fatiga comercial y eliminar sesgos operativos (*confounding* macroeconómico y *data leakage*).

---

## 2. Arquitectura y estructura del proyecto

### Flujo de extremo a extremo

```mermaid
flowchart LR
    CSV["CSV UCI Bank Marketing: 41.188 filas"] --> AUDIT["audit.py y eda.py (ingesta solo lectura y EDA)"]
    AUDIT --> VIZ["visualizations.py (3 PNG headless Agg)"]
    AUDIT --> LOAD["loader.py (COPY por bloques + ON CONFLICT)"]
    DDL["sql/schema.sql (3 tablas, 19 sentencias DDL)"] --> LOAD
    LOAD --> DB[("PostgreSQL Neon: macro_indicators 375 | clients 41.188 | campaigns 41.188")]
    SQL["sql/business_queries.sql (5 bloques, 9 consultas)"] --> ANALYTICS["analytics.py (solo lectura, sin commit)"]
    DB --> ANALYTICS
    ANALYTICS --> REPORT["Informe ejecutivo reconciliado con Pandas"]
    VIEWS_SQL["sql/bi_views.sql (esquema estrella, 4 vistas)"] --> VIEWS["views.py (despliegue atómico e idempotente)"]
    DB --> VIEWS
    VIEWS --> STAR[("Capa semántica Neon: vw_dim_clients | vw_dim_macro | vw_fact_campaigns | vw_bi_kpi_reconciliation")]
    STAR --> PBI["Power BI Desktop (modo Import, medidas DAX EX-ANTE / EX-POST)"]
```

La arquitectura separa de forma estricta la exploración analítica local, la persistencia relacional y el consumo de negocio:

1. **Ingesta en solo lectura, auditoría y EDA en Python:**
   - `src/bank_marketing/data/audit.py`: valida esquema (`sep=';'`, 21 columnas esperadas), normaliza nombres sin mutar el archivo crudo y audita duplicados, nulos encubiertos (`unknown`), centinela `pdays = 999` y distribución de la variable objetivo.
   - `src/bank_marketing/analysis/eda.py`: calcula todas las métricas de negocio con separación estricta entre bloques **EX-ANTE** (decisión comercial) y **EX-POST** (coste operativo).
   - `src/bank_marketing/analysis/visualizations.py`: reutiliza íntegramente `audit.py` y `eda.py` sin duplicar lógica para generar de forma determinista las 3 figuras PNG ejecutivas en modo *headless* (backend `Agg` de Matplotlib).
2. **Base de datos relacional en PostgreSQL (Neon) — `sql/schema.sql`:**
   - **`macro_indicators` (375 filas):** dimensión deduplicada de contextos macroeconómicos únicos (`emp_var_rate`, `cons_price_idx`, `cons_conf_idx`, `euribor3m`, `nr_employed`) con clave natural única.
   - **`clients` (41.188 filas):** instantáneas anonimizadas del perfil de cliente por registro origen (`client_id` determinista `1..41188`), renombrando `default` a `credit_default` e incorporando la columna generada `is_housing_loan_unknown`.
   - **`campaigns` (41.188 filas):** eventos de contacto telefónico vinculados 1:1 con `clients` y N:1 con `macro_indicators`, con restricciones `CHECK` de dominio, índices analíticos EX-ANTE y columnas generadas `pdays_not_contacted` (`pdays = 999`) y `subscribed` (`y = 'yes'`).
3. **Carga masiva atómica e idempotente — `src/bank_marketing/db/loader.py`:**
   - Ejecuta el DDL de `sql/schema.sql` sentencia por sentencia (19 sentencias), crea tablas temporales `ON COMMIT DROP`, transfiere datos en bloques de 5.000 filas mediante `COPY ... FROM STDIN WITH (FORMAT csv, ENCODING 'UTF8')` sobre `io.BytesIO` con `pg8000`, y consolida vía `INSERT ... ON CONFLICT` en una única transacción atómica (cero duplicados en re-ejecuciones y `rollback` automático ante fallos).
4. **Capa analítica SQL de solo lectura — `sql/business_queries.sql` + `src/bank_marketing/db/analytics.py`:**
   - Catálogo versionado de **5 bloques y 9 consultas SQL** de solo lectura (`SELECT`/`WITH`) ejecutadas sin `conn.commit()`, con aritmética `NUMERIC` explícita (`NULLIF`, `ROUND`) y **reconciliación exacta al decimal** frente a los KPIs de Pandas.
5. **Capa semántica BI y cuadro de mando — `sql/bi_views.sql` + `src/bank_marketing/db/views.py` → Power BI Desktop:**
   - Despliega de forma atómica e idempotente (`CREATE OR REPLACE VIEW`) en Neon PostgreSQL un esquema estrella formado por `vw_dim_clients`, `vw_dim_macro`, `vw_fact_campaigns` y la vista de control desconectada `vw_bi_kpi_reconciliation`.
   - Alimenta a **Power BI Desktop en modo *Import*** (`docs/powerbi/bank_marketing_analytics.pbix`) con relaciones unidireccionales y **medidas DAX estrictamente separadas en bloques EX-ANTE y EX-POST**, reconciliadas al decimal con Python y SQL.

### Estructura del repositorio

```text
bank-marketing-analytics/
├── .env.example                                    # Plantilla pública de DATABASE_URL (sin secretos)
├── .gitignore                                      # Bloquea .env, desktop.ini, data/raw/* y data/processed/*; versiona reports/figures/*.png y docs/powerbi/*.png
├── pytest.ini                                      # Configuración pytest (pythonpath = src, testpaths = tests)
├── README.md                                       # Documentación ejecutiva y técnica del proyecto
├── requirements.txt                                # Dependencias (pandas, numpy, matplotlib, seaborn, dotenv, pg8000, pytest)
├── data/
│   ├── raw/
│   │   └── .gitkeep                                # Ubicación local de bank-additional-full.csv (excluido de Git)
│   └── processed/
│       └── .gitkeep                                # Salidas procesadas locales (excluidas de Git)
├── docs/
│   └── powerbi/
│       ├── bank_marketing_analytics.pbix           # Cuadro de mando Power BI Desktop (modo Import)
│       ├── model_and_dax.md                        # Guía de conexión Neon, modelo en estrella y catálogo DAX
│       ├── page_01_estrategia_ex_ante.png          # Captura Página 1: 01. Estrategia Ex-Ante
│       └── page_02_coste_ex_post_crm.png           # Captura Página 2: 02. Coste Ex-Post y CRM
├── reports/
│   └── figures/
│       ├── .gitkeep
│       ├── 01_ex_ante_channel_and_fatigue.png      # Gráfico ejecutivo 1: canal y fatiga comercial (EX-ANTE)
│       ├── 02_ex_ante_macro_and_risk.png           # Gráfico ejecutivo 2: contexto macro y riesgo crediticio (EX-ANTE)
│       └── 03_ex_post_call_duration_cost.png       # Gráfico ejecutivo 3: coste operativo de call center (EX-POST)
├── sql/
│   ├── schema.sql                                  # DDL PostgreSQL/Neon (3 tablas, CHECK, índices y COMMENT ON)
│   ├── business_queries.sql                        # Catálogo SQL de solo lectura (5 bloques, 9 consultas de negocio)
│   └── bi_views.sql                                # Capa semántica BI en esquema estrella (4 vistas CREATE OR REPLACE VIEW)
├── src/
│   └── bank_marketing/
│       ├── __init__.py                             # Metadatos del paquete (__version__ = "0.1.0")
│       ├── cli.py                                  # Orquestador CLI fail-fast de extremo a extremo (run y subcomandos)
│       ├── config.py                               # Rutas centralizadas, archivos SQL y nombres de figuras
│       ├── logging_utils.py                        # Logging estructurado estándar con sanitización de credenciales
│       ├── data/
│       │   ├── __init__.py
│       │   ├── audit.py                            # Ingesta solo lectura, validación de esquema y auditoría de calidad
│       │   └── quality.py                          # Quality gates bloqueantes fail-fast (esquema, rangos y dominios)
│       ├── analysis/
│       │   ├── __init__.py
│       │   ├── eda.py                              # EDA de negocio EX-ANTE y EX-POST en Pandas
│       │   └── visualizations.py                   # Generación reproducible de los 3 PNG (Matplotlib Agg)
│       └── db/
│           ├── __init__.py
│           ├── connection.py                       # Conexión segura pg8000/TLS, diagnóstico y saneamiento de errores
│           ├── loader.py                           # Preparación relacional y carga atómica COPY + ON CONFLICT (--dry-run)
│           ├── analytics.py                        # Validador SQL solo lectura, control anti-leakage y runner (--dry-run)
│           └── views.py                            # Validador offline y despliegue atómico de vistas BI (--dry-run)
└── tests/
    ├── __init__.py
    ├── test_smoke.py                               # Verificación base del paquete y estructura de directorios
    ├── test_data_audit.py                          # Pruebas unitarias sintéticas de audit.py
    ├── test_data_quality.py                        # Pruebas offline de quality gates fail-fast y reglas de dominio
    ├── test_analysis_eda.py                        # Pruebas unitarias sintéticas de eda.py
    ├── test_analysis_visualizations.py             # Pruebas unitarias sintéticas de visualizations.py (tmp_path)
    ├── test_db_connection.py                       # Pruebas offline de parseo URL, TLS y saneamiento de credenciales
    ├── test_db_loader.py                           # Pruebas offline de DDL, COPY por bloques, idempotencia y rollback
    ├── test_db_analytics.py                        # Pruebas offline del validador solo lectura y bloqueo anti-leakage
    ├── test_db_views.py                            # Pruebas offline de validación y despliegue atómico de vistas BI
    └── test_cli.py                                 # Pruebas offline del orquestador CLI, flags, exit codes y logging
```

---

## 3. Gobierno del dato, riesgos y controles técnicos

### Calidad del dato y preservación de señales de origen

Fuente pública: [UCI Machine Learning Repository — Bank Marketing (`bank-additional-full.csv`)](https://archive.ics.uci.edu/dataset/222/bank+marketing), correspondiente a campañas telefónicas de una entidad bancaria portuguesa (2008–2010), sin datos personales identificables (PII).

| Control de calidad | Hallazgo verificado | Criterio de gobierno aplicado |
| --- | ---: | --- |
| Dimensiones y esquema | **41.188 filas × 21 columnas** | Lectura estricta en solo lectura (`sep=';'`) y validación fail-fast previa a carga. |
| Duplicados exactos | **12 filas (0,03 %)** | Preservados íntegramente en origen y PostgreSQL mediante IDs deterministas `1..41188`. |
| Nulos técnicos (`NaN`) | **0 (0,00 %)** | Los faltantes vienen codificados como categorías o centinelas. |
| Nulos encubiertos (`'unknown'`) | **12.718 celdas** | Preservados sin imputación destructiva: `credit_default` (8.597; 20,87 %), `education` (1.731; 4,20 %), `housing` (990; 2,40 %), `loan` (990; 2,40 %), `job` (330; 0,80 %), `marital` (80; 0,19 %). |
| **Brecha de sistemas origen (`is_housing_loan_unknown`)** | **990 registros (2,40 %)** | **Intersección 100 % exacta:** 990 clientes tienen simultáneamente `housing = 'unknown'` y `loan = 'unknown'`, con **0** casos exclusivos en `housing` y **0** en `loan` (conversión **10,81 %** frente a **11,28 %** en registros informados). Evidencia una brecha de integración/visibilidad del bloque de productos de activo en CRM, materializada en PostgreSQL como columna generada `is_housing_loan_unknown`. |
| Centinela `pdays = 999` | **39.673 filas (96,32 %)** | Preservado como señal de «sin contacto previo» y expuesto mediante la bandera booleana `pdays_not_contacted` (no tratado como magnitud numérica continua). |

### Aislamiento estricto EX-ANTE vs. EX-POST (*Data Leakage*)

La duración de la llamada (`duration`) solo se conoce tras colgar y está directamente determinada por la aceptación o el rechazo del cliente. Usarla en reglas de priorización o modelos previos a la llamada invalidaría cualquier estimación comercial.

- **Control en código y SQL:** los **Bloques 1 a 4** (`sql/business_queries.sql` y `eda.py`) son estrictamente **EX-ANTE**. El validador automático de `analytics.py` inspecciona cada sentencia SQL y **bloquea automáticamente cualquier consulta fuera del Bloque 5 que referencie el identificador `duration`**.
- **Uso acotado en Bloque 5 (`EX-POST / DATA LEAKAGE`):** reservado exclusivamente para auditar horas de *call center* y etiquetado obligatoriamente con advertencia explícita tanto en la definición SQL como en la salida ejecutiva y el gráfico 3.

### Seguridad, solo lectura y verificación offline

- **Aislamiento de credenciales:** la cadena `DATABASE_URL` se gestiona únicamente mediante `.env` local (excluido en `.gitignore` junto con `.env.*`), dejando `.env.example` como plantilla pública sin secretos. La conexión con `pg8000` exige TLS (`sslmode=require` por defecto).
- **Saneamiento de errores:** `connection.py`, `loader.py` y `analytics.py` redirigen cualquier excepción de base de datos a través de `_sanitize_error_message`, eliminando URIs (`postgresql://***`) y contraseñas (tanto en texto plano como URL-encoded) de trazas y salidas de error.
- **Doble garantía de solo lectura en SQL (`analytics.py`):**
  1. Validador estático de sentencia única que exige inicio con `SELECT` o `WITH`, prohíbe múltiples sentencias, bloques *dollar-quoted* (`$...$`), cláusulas de bloqueo (`FOR UPDATE` / `FOR SHARE`) y cualquier palabra clave de escritura, DDL o control transaccional (`INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`, `CREATE`, `COPY`, `COMMIT`, `SET`, etc.).
  2. La ejecución analítica **nunca invoca `conn.commit()`** y ejecuta `conn.rollback()` al cierre para no dejar transacciones abiertas.
- **Suite de pruebas automatizada:** **141 pruebas unitarias offline en memoria** (`pytest`), que cubren auditoría, *quality gates* fail-fast, EDA, generación de figuras, parseo seguro de URLs, TLS, `COPY` por bloques, idempotencia, `rollback` atómico, validador de solo lectura, bloqueo de `duration`, orquestador CLI y saneamiento de logs, sin depender de red, credenciales reales ni del CSV local.

---

## 4. Hallazgos clave y recomendaciones accionables por oleadas

### 4.1 Canal de contacto y fatiga comercial (EX-ANTE)

![Canal de contacto y fatiga comercial (EX-ANTE)](reports/figures/01_ex_ante_channel_and_fatigue.png)

- **Efectividad por canal:** el teléfono móvil (`cellular`) convierte al **14,74 %** (3.853 contrataciones sobre 26.144 llamadas; 63,47 % del volumen), casi **2,8×** la conversión del teléfono fijo (`telephone`), que apenas alcanza el **5,23 %** (787 contrataciones sobre 15.044 llamadas; 36,53 % del volumen).
- **Curva de fatiga comercial:** la propensión a contratar desciende de forma continua al insistir sobre el mismo cliente:
  - **1 intento:** **13,04 %** (17.642 llamadas; 2.300 contrataciones)
  - **2 intentos:** **11,46 %** (10.570 llamadas; 1.211 contrataciones)
  - **3–5 intentos:** **9,83 %** agregado en SQL (9.591 llamadas; 943 contrataciones; desglose en EDA: **10,75 %** en 3 intentos y **8,68 %** en 4–5 intentos)
  - **6+ intentos:** **5,49 %** (3.385 llamadas; 186 contrataciones) — absorbe el **8,22 %** de la actividad para aportar solo el **4,01 %** de las ventas.

### 4.2 Contexto macroeconómico, *confounding* estacional y señal de riesgo (EX-ANTE)

![Contexto macroeconómico y riesgo crediticio (EX-ANTE)](reports/figures/02_ex_ante_macro_and_risk.png)

- **Impacto del Euríbor 3M:** el entorno de tipos de interés domina el nivel base de conversión:
  - **Euríbor < 1 %:** **45,71 %** (3.890 llamadas; 1.778 contrataciones; 9,44 % del volumen)
  - **Euríbor 1 % a < 4 %:** **15,84 %** agregado en SQL (9.622 llamadas; 1.524 contrataciones; 23,36 % del volumen; desglose en EDA: **15,85 %** en 1 %–2 % con n = 9.608 y **7,14 %** en 2 %–4 % con n = 14)
  - **Euríbor ≥ 4 %:** **4,83 %** (27.676 llamadas; 1.338 contrataciones) — concentró el **67,19 %** del esfuerzo comercial en el contexto más adverso.
- **Alerta de *confounding* entre calendario y ciclo macro:** los picos mensuales aparentes de marzo (**50,55 %**, n = 546), diciembre (**48,90 %**, n = 182), septiembre (**44,91 %**, n = 570) y octubre (**43,87 %**, n = 718) frente a meses masivos como mayo (**6,43 %**, n = 13.769), julio (**9,05 %**, n = 7.174) y agosto (**10,60 %**, n = 6.178) **no reflejan estacionalidad comercial pura**. En esos cuatro meses de pico, entre el 90,7 % y el 100 % de las llamadas ocurrieron con Euríbor < 2 % (Euríbor medio entre **0,83 % y 1,20 %** y predominio del canal móvil), mientras que mayo, julio y agosto registraron un Euríbor mediano de **4,86 %–4,96 %**. Planificar picos de contratación por calendario sin ajustar por tipos de interés conduciría a previsiones erróneas.
- **Señal de riesgo crediticio y perfil de cartera:**
  - En `credit_default`, los clientes sin impago (`no`) convierten al **12,88 %** (32.588 llamadas; 4.197 ventas), frente al **5,15 %** de la categoría `unknown` (8.597 llamadas; 20,87 % de la cartera; 443 ventas — **2,5× menos**). Preservar `unknown` evita perder una señal crítica de vinculación y calidad de perfilamiento CRM. Los casos con impago confirmado (`yes`) son testimoniales (n = 3; 0,00 %).
  - Por historial comercial, los clientes con **contratación previa exitosa** (`poutcome = 'success'`) convierten al **65,11 %** (n = 1.373; 894 ventas) frente al **14,23 %** tras intento previo fallido (n = 4.252) y el **8,83 %** sin contacto previo (n = 35.563). Por ocupación, lideran en tasa estudiantes (**31,43 %**, n = 875) y jubilados (**25,23 %**, n = 1.720), mientras que los perfiles administrativos concentran el mayor volumen de contrataciones (**12,97 %**, n = 10.422; 1.352 ventas).

### 4.3 Auditoría operativa del *call center* (EX-POST — Advertencia de *Data Leakage*)

![Coste operativo de call center por resultado (EX-POST — Data Leakage)](reports/figures/03_ex_post_call_duration_cost.png)

> **Advertencia de *Data Leakage*:** la duración de llamada es estrictamente EX-POST y se excluye de toda regla de segmentación o modelo previo al contacto. Se utiliza únicamente para cuantificar el consumo real de capacidad operativa.

- **Llamadas sin contratación (`y = 'no'`):** **2.242,07 horas (75,87 % del tiempo total)** en 36.548 contactos (duración media: **220,84 s**; mediana: **163,50 s**).
- **Contrataciones (`y = 'yes'`):** **713,00 horas (24,13 % del tiempo total)** en 4.640 contactos (duración media: **553,19 s**; mediana: **449,00 s**, 2,75× la mediana de las llamadas fallidas).
- **Conclusión operativa:** depurar los segmentos de baja propensión ex-ante libera capacidad significativa del *contact center* para dedicar atención consultiva de mayor calidad a los segmentos con mayor retorno.

### 4.4 Segmentación accionable (Bloque 4 SQL) y plan comercial en 3 oleadas

El cruce relacional de las 3 tablas (`campaigns × clients × macro_indicators`, consulta `b4_q1_actionable_segmentation` con filtro de soporte `>= 100` contactos) permite pasar de indicadores aislados a decisiones concretas de asignación de capacidad:

| Segmento (`credit_default` · `poutcome` · `contact` · `euribor3m`) | Llamadas | % Volumen | Contrataciones | Conversión | Lift vs. media (11,27 %) | Rol estratégico |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `no` · `success` · `cellular` · `< 1 %` | **850** | **2,06 %** | **625** | **73,53 %** | **6,53×** | Oleada 1 — Nicho líder (condicionado a Euríbor) |
| `no` · `success` · `cellular` · `1 % a < 4 %` | 337 | 0,82 % | 174 | **51,63 %** | **4,58×** | Oleada 1 — Renovación/fidelización prioritaria |
| `no` · `nonexistent` · `cellular` · `< 1 %` | 1.471 | 3,57 % | 624 | **42,42 %** | **3,77×** | Oleada 1 — Captación móvil en tipos bajos |
| `no` · `failure` · `cellular` · `< 1 %` | 882 | 2,14 % | 315 | **35,71 %** | **3,17×** | Oleada 1 — Recuperación en tipos bajos |
| **`no` · `nonexistent` · `cellular` · `1 % a < 4 %`** | **5.300** | **12,87 %** | **981** | **18,51 %** | **1,64×** | **Oleada 2 — Motor real de volumen** |
| `no` · `nonexistent` · `cellular` · `>= 4 %` | **10.327** | **25,07 %** | 614 | **5,95 %** | 0,53× | Oleada 3 — Recorte de barrido masivo |
| `no` · `nonexistent` · `telephone` · `>= 4 %` | **9.523** | **23,12 %** | 391 | **4,11 %** | 0,36× | Oleada 3 — Recorte prioritario en fijo |

> *Nota: los segmentos restantes en `Euríbor >= 4 %` con `credit_default = 'unknown'` añaden otro 17,22 % del volumen (7.091 llamadas) con conversiones de apenas 3,51 %–5,44 %.*

#### Estrategia comercial recomendada en 3 oleadas

1. **Oleada 1 — Captura de nicho de máxima propensión (gestión realista del ciclo):**
   - **Acción:** asignar cola telefónica prioritaria y guion de renovación/vinculación a clientes sin impago con contratación previa exitosa y teléfono móvil (conversión del **73,53 %**, **lift 6,53×** con Euríbor < 1 %; y **51,63 %**, **lift 4,58×** con Euríbor 1 %–4 %), complementados con nuevos contactos móviles cuando el ciclo macro es favorable (**42,42 %**).
   - **Realismo comercial y *trade-off*:** aunque el nicho líder alcanza un 73,53 % de eficacia, representa únicamente el **2,06 % del volumen total** (850 llamadas) y depende de un **Euríbor exógeno** que la entidad no controla. Garantiza máxima rentabilidad marginal, pero es insuficiente por sí solo para cumplir objetivos globales de captación de pasivo.
2. **Oleada 2 — Escala sobre el motor real de volumen:**
   - **Acción:** centrar el núcleo productivo del *contact center* en clientes sin impago, sin contacto previo y contactables por móvil en regímenes intermedios de tipos (`1 % a < 4 %`), donde se concentran **5.300 llamadas (12,87 % del volumen)** con **18,51 % de conversión (lift 1,64×)** y **981 contrataciones** —el mayor aportador absoluto de ventas accionables—. Acompañar con un **tope operativo de 3–4 intentos** por campaña y saneamiento previo de teléfonos móviles en CRM.
   - **Trade-off:** maximiza el equilibrio entre escala y productividad sin excluir por completo a perfiles sénior (jubilados) que puedan mantener teléfono fijo pero muestren elevada propensión.
3. **Oleada 3 — Recorte y reasignación de capacidad improductiva:**
   - **Acción:** eliminar barridos masivos indiscriminados en el **48,2 % del volumen** (48,19 %; 19.850 llamadas) correspondiente a clientes sin contacto previo en entornos de **Euríbor ≥ 4 %**, que solo convierten entre el **4,11 %** (teléfono fijo) y el **5,95 %** (móvil), así como frenar la marcación en `credit_default = 'unknown'` con Euríbor ≥ 4 % (3,51 %–5,44 %) y cortar el tramo de **6+ intentos** (**5,49 %**).
   - **Trade-off:** en ciclos de tipos altos donde el banco siga necesitando liquidez, sustituir la marcación masiva por canales digitales de bajo coste, mejora de la oferta de tipo del depósito y filtros estrictos de vinculación antes de consumir horas de *call center*.

### 4.5 Capa BI ejecutiva (PostgreSQL / Neon → Power BI)

Para trasladar el análisis a consumo recurrente por negocio sin duplicar lógica en el cliente de BI, se ha desplegado una **capa semántica en esquema estrella** en Neon PostgreSQL (`sql/bi_views.sql`) conectada a Power BI Desktop en modo *Import* ([`docs/powerbi/bank_marketing_analytics.pbix`](docs/powerbi/bank_marketing_analytics.pbix)). La especificación completa de conexión TLS, relaciones unidireccionales (`vw_dim_macro` y `vw_dim_clients` filtrando a `vw_fact_campaigns`, más `vw_bi_kpi_reconciliation` desconectada), ordenación semántica (`*_order`) y las 10 medidas DAX organizadas en 3 carpetas de gobierno está documentada en [`docs/powerbi/model_and_dax.md`](docs/powerbi/model_and_dax.md).

**Reconciliación auditable (Python ↔ SQL `vw_bi_kpi_reconciliation` ↔ DAX):**

| KPI de control | Valor reconciliado | Naturaleza de gobierno |
| :--- | :---: | :--- |
| Total llamadas (`Total Llamadas`) | **41.188** | Ex-Ante |
| Contrataciones (`Contrataciones`) | **4.640** | Ex-Ante |
| Tasa de conversión global (`Tasa Conversión %`) | **11,27 %** | Ex-Ante |
| Horas de *call center* (`Horas Call Center (Ex-Post)`) | **2.955,1 h** | Ex-Post (solo capacidad) |
| Horas sin conversión (`Horas Sin Conversión (Ex-Post)` / `% Horas Sin Conversión (Ex-Post)`) | **2.242,1 h / 75,87 %** | Ex-Post (solo capacidad) |
| Brecha CRM hipoteca/préstamo (`% Brecha CRM Hipoteca/Préstamo`) | **2,40 %** | Calidad CRM |

#### Página 1 — `01. Estrategia Ex-Ante`
Priorización comercial estrictamente libre de *data leakage*: combina segmentadores por régimen de Euríbor, canal e historial de impago con análisis de fatiga comercial por tramo de intentos, ciclo macroeconómico y matriz de priorización ordenada por tasa de conversión y *lift*.

![Dashboard Power BI - Estrategia Ex-Ante](docs/powerbi/page_01_estrategia_ex_ante.png)

#### Página 2 — `02. Coste Ex-Post y CRM`
Aislamiento deliberado para control operativo del *call center* y gobierno del dato: cuantifica las **2.242,1 horas** consumidas en llamadas sin contratación por tramo de fatiga y régimen de Euríbor/canal, junto con la auditoría de riesgo en `credit_default = unknown` y la brecha estructural del **2,40 %** en tenencia de hipoteca/préstamo.

![Dashboard Power BI - Coste Ex-Post y CRM](docs/powerbi/page_02_coste_ex_post_crm.png)

---

## 5. Instalación, configuración y ejecución paso a paso

### Prerrequisitos

- **Python 3.10 o superior**.
- Archivo original `bank-additional-full.csv` descargado desde UCI y ubicado localmente en `data/raw/bank-additional-full.csv` (no requerido para `pytest` ni para `analytics.py --dry-run`).
- Instancia de **PostgreSQL / Neon** (solo necesaria para la ejecución real contra base de datos; las pruebas unitarias y los modos `--dry-run` funcionan 100 % en local sin red).

### 5.1 Entorno virtual e instalación de dependencias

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

### 5.2 Configuración de credenciales (`.env`)

Copia la plantilla pública `.env.example` a `.env` y completa `DATABASE_URL` con tus credenciales de Neon (`.env` está excluido de Git y nunca debe versionarse):

**Bash:**

```bash
cp .env.example .env
```

**Windows (PowerShell):**

```powershell
Copy-Item .env.example .env
```

### 5.3 Ejecución unificada del pipeline (CLI)

> **Nota sobre `PYTHONPATH`:** el proyecto utiliza estructura `src`-layout. `pytest` resuelve `src` automáticamente mediante `pytest.ini`; para invocar módulos con `python -m bank_marketing...` usa `PYTHONPATH=src` en Bash o `$env:PYTHONPATH="src";` en PowerShell.

El comando principal orquesta el flujo completo en modo *fail-fast* (`audit + quality-gates` → `eda` → `figures` → `db-check` → `db-load` → `db-analytics`):

```bash
# Pipeline completo de extremo a extremo (requiere .env para etapas DB)
PYTHONPATH=src python -m bank_marketing.cli run

# Simulación local sin escribir figuras ni conectar a Neon DB
PYTHONPATH=src python -m bank_marketing.cli run --dry-run

# Solo flujo local omitiendo PostgreSQL (con nivel de detalle DEBUG)
PYTHONPATH=src python -m bank_marketing.cli run --skip-db --log-level DEBUG

# Validación offline y despliegue atómico de vistas semánticas BI (sql/bi_views.sql)
PYTHONPATH=src python -m bank_marketing.cli db-views --dry-run
PYTHONPATH=src python -m bank_marketing.cli db-views
```

En Windows (PowerShell):

```powershell
$env:PYTHONPATH="src"; python -m bank_marketing.cli run --dry-run
$env:PYTHONPATH="src"; python -m bank_marketing.cli db-views --dry-run
$env:PYTHONPATH="src"; python -m bank_marketing.cli db-views
```

**Flags principales de `cli run`:**

| Flag | Descripción |
| --- | --- |
| `--input <ruta>` | Ruta al CSV de entrada (por defecto `data/raw/bank-additional-full.csv`). |
| `--dry-run` | Valida *quality gates*, EDA, preparación relacional, DDL y catálogo SQL sin escribir figuras en disco ni conectar a Neon DB. |
| `--skip-db` | Ejecuta únicamente las etapas locales omitiendo `db-check`, `db-load` y `db-analytics`. |
| `--skip-figures` | Omite la generación de las 3 figuras PNG en `reports/figures/`. |
| `--log-level {INFO,DEBUG,WARNING}` | Controla el nivel del logging estructurado (por defecto `INFO`), siempre con credenciales saneadas. |

**Códigos de salida deterministas:**

| Código | Significado |
| :---: | --- |
| `0` | Pipeline completado sin errores bloqueantes. |
| `1` | Fallo operativo o de infraestructura (p. ej. timeout o caída temporal de Neon DB); susceptible de reintento automático. |
| `3` | Fallo de *quality gate* en los datos (esquema, nulos, rangos o dominio inválido); corte *fail-fast* sin reintentar hasta corregir el origen. |

Nota: el código `2` queda reservado por `argparse` para errores de uso de CLI.

### 5.4 Ejecución por módulos individuales (opcional)

Cada etapa puede invocarse también de forma aislada (`PYTHONPATH=src` en Bash o `$env:PYTHONPATH="src";` en PowerShell):

```bash
# Etapas locales
PYTHONPATH=src python -m bank_marketing.data.audit
PYTHONPATH=src python -m bank_marketing.analysis.eda
PYTHONPATH=src python -m bank_marketing.analysis.visualizations

# Validación sin conexión (--dry-run) y ejecución directa contra PostgreSQL / Neon
PYTHONPATH=src python -m bank_marketing.db.loader --dry-run
PYTHONPATH=src python -m bank_marketing.db.analytics --dry-run
PYTHONPATH=src python -m bank_marketing.db.views --dry-run
PYTHONPATH=src python -m bank_marketing.db.connection
PYTHONPATH=src python -m bank_marketing.db.loader
PYTHONPATH=src python -m bank_marketing.db.views
PYTHONPATH=src python -m bank_marketing.db.analytics --block 4
```

### 5.5 Validación

```bash
python -m pytest -v
```

- **Pruebas unitarias offline (`pytest`):** **141 tests** en memoria (sin red, `.env` ni CSV real) cubriendo auditoría, *quality gates*, EDA, figuras, conexión TLS, `loader`, `analytics`, `cli` y saneamiento de logs.
- **Idempotencia real en Neon DB:** doble ejecución consecutiva de `PYTHONPATH=src python -m bank_marketing.cli run` contra PostgreSQL (Neon) con conteos estables y sin duplicados (**375** filas en `macro_indicators`, **41.188** en `clients` y **41.188** en `campaigns`).
- **Fail-fast con CSV corrupto:** ejecución de `cli run --input <csv_corrupto>` abortada en la etapa de *quality gates* con código de salida **`3`**, sin generar figuras ni tocar Neon DB.

---

## 6. Limitaciones y evolución prevista

### Limitaciones analíticas actuales

1. **Ausencia de economía unitaria para cuantificar ROI neto en euros:** el dataset público no incluye el saldo medio del depósito contratado, el margen financiero neto del pasivo ni el coste horario efectivo del *contact center*. Por ello, la priorización se fundamenta en tasas de conversión, *lift* y ahorro de horas operativas, requiriendo parámetros internos de tesorería y operaciones para cerrar el *business case* monetario exacto.
2. **Datos anonimizados sin identificador persistente de cliente:** el origen carece de un código único longitudinal de titular entre campañas. Por rigor de modelado, `clients` representa una instantánea por registro (`client_id` determinista `1..41188`), lo que impide analizar recurrencia real a nivel de cliente único o valor de ciclo de vida (LTV).
3. **Carácter observacional y contexto histórico (2008–2010):** los resultados reflejan asociaciones históricas durante la crisis financiera europea en Portugal; las reglas y umbrales de Euríbor deben recalibrarse y validarse mediante pruebas controladas (*A/B testing* o grupos de control) antes de su despliegue en regímenes de tipos actuales.
4. **Brechas de completitud en CRM:** el 20,87 % de registros sin historial de impago (`credit_default = 'unknown'`) y los 990 clientes sin visibilidad simultánea de hipoteca ni préstamo (`is_housing_loan_unknown`) limitan la visión patrimonial completa de parte de la cartera.

### Evolución prevista

- **Capa semántica SQL y dashboard Power BI (completado — ver sección 4.5):** desplegadas las 4 vistas en esquema estrella (`sql/bi_views.sql`) y el informe ejecutivo en Power BI Desktop (`docs/powerbi/bank_marketing_analytics.pbix`) con reconciliación auditable Python ↔ SQL ↔ DAX.
- **Pipeline automatizado de extremo a extremo y *closed-loop BI*:** encapsular la ejecución programada (`audit` → `db-load` → `db-views` → `db-analytics`) con controles de frescura y deriva de datos (*data drift*), conectando refrescos automáticos en Power BI Service y flujos de alertas/acción comercial mediante Power Automate y Power Apps (ver [`docs/powerbi/model_and_dax.md`](docs/powerbi/model_and_dax.md)).
- **Capa de economía unitaria y *scoring* ex-ante gobernado:** incorporar tablas parametrizadas de importe medio de depósito, margen financiero por plazo y coste por hora de agente para optimizar directamente por margen neto esperado, complementando las reglas por oleadas con modelos predictivos estrictamente ex-ante (con exclusión verificada de `duration` en entrenamiento e inferencia).
