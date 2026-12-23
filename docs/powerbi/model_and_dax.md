# Guía de Modelado Power BI Desktop y Catálogo DAX — Bank Marketing Analytics

Esta guía documenta la conexión desde **Power BI Desktop** a la capa semántica en PostgreSQL (Neon) definida en [`sql/bi_views.sql`](../../sql/bi_views.sql), las transformaciones recomendadas en Power Query (M), la configuración del modelo en estrella y el catálogo oficial de medidas DAX listo para copiar.

---

## 1. Conexión a Neon desde Power BI Desktop

1. Despliega previamente las vistas semánticas desde tu terminal local (con `.env` configurado):
   ```bash
   python -m bank_marketing.cli db-views --dry-run
   python -m bank_marketing.cli db-views
   ```
2. En **Power BI Desktop**, selecciona **Obtener datos → Base de datos → Base de datos PostgreSQL**.
3. Introduce los parámetros de conexión de Neon:
   - **Servidor**: `<host-neon>.aws.neon.tech` (sin incluir `postgresql://` ni parámetros de query).
   - **Base de datos**: nombre de la base de datos en Neon (p. ej. `neondb`).
   - **Modo de conectividad de datos**: selecciona **`Import`** (**recomendado**).
     - *Justificación*: el dataset completo tiene **41.188 filas**, que en modo `Import` se comprimen en pocos MB dentro del motor VertiPaq, ofreciendo filtros instantáneos, compatibilidad total con DAX y sin consumo continuo de cómputo en Neon (a diferencia de `DirectQuery`).
4. **Cifrado SSL obligatorio**:
   - Power BI Desktop negocia SSL de forma predeterminada con PostgreSQL (Neon exige TLS).
   - Verifica en **Archivo → Opciones y configuración → Configuración de origen de datos → Editar permisos** que la opción **Cifrar conexiones** esté marcada.
   - Autenticación: **Base de datos** (usuario y contraseña dedicados de solo lectura recomendados para BI; nunca incrustes secretos en el repositorio ni compartas el `.pbix` con credenciales almacenadas).
5. En el **Navegador**, selecciona **exclusivamente las 4 vistas semánticas `vw_*`** (nunca las tablas crudas `clients`, `macro_indicators` ni `campaigns`):
   - `vw_dim_clients`
   - `vw_dim_macro`
   - `vw_fact_campaigns`
   - `vw_bi_kpi_reconciliation`
6. Pulsa **Transformar datos** para revisar tipos en Power Query antes de cargar el modelo.

---

## 2. Transformaciones recomendadas en Power Query (M)

Las reglas de negocio principales (tramos de edad, `euribor_regime`, `campaign_bucket`, columnas `*_order`, `was_previously_contacted`, `subscribed` entero `0/1`) ya vienen materializadas en PostgreSQL como fuente única de verdad. En Power Query solo debes asegurar tipado explícito y disciplina semántica:

- **Preservación de señales de calidad (NO limpiar destructivamente)**:
  - Mantén literal `'unknown'` en `credit_default`, `housing`, `loan`, `job`, `marital` y `education`.
  - Mantén `pdays = 999` como centinela de *"sin contacto previo"* (usa `was_previously_contacted` para filtros y tasas).
- **Tipado explícito en Power Query (M)** — ejemplo para `vw_fact_campaigns`:
  ```powerquery
  let
      Origen = PostgreSQL.Database("ep-tu-host.eu-central-1.aws.neon.tech", "neondb"),
      VistaHechos = Origen{[Schema = "public", Item = "vw_fact_campaigns"]}[Data],
      TiposAplicados = Table.TransformColumnTypes(
          VistaHechos,
          {
              {"campaign_id", Int64.Type},
              {"client_id", Int64.Type},
              {"macro_id", Int64.Type},
              {"contact", type text},
              {"month", type text},
              {"month_order", Int64.Type},
              {"day_of_week", type text},
              {"day_of_week_order", Int64.Type},
              {"campaign", Int64.Type},
              {"campaign_bucket", type text},
              {"campaign_bucket_order", Int64.Type},
              {"pdays", Int64.Type},
              {"was_previously_contacted", type logical},
              {"previous", Int64.Type},
              {"poutcome", type text},
              {"subscribed", Int64.Type},
              {"duration_seconds_ex_post", Int64.Type}
          }
      )
  in
      TiposAplicados
  ```
- **Ordenación cronológica / lógica (*Sort by Column*)** tras cargar en Power BI Desktop (vista de Tabla o Modelo):
  | Tabla | Columna visible | Ordenar por columna |
  | :--- | :--- | :--- |
  | `vw_dim_clients` | `age_group` | `age_group_order` |
  | `vw_dim_macro` | `euribor_regime` | `euribor_regime_order` |
  | `vw_fact_campaigns` | `month` | `month_order` |
  | `vw_fact_campaigns` | `day_of_week` | `day_of_week_order` |
  | `vw_fact_campaigns` | `campaign_bucket` | `campaign_bucket_order` |
- **Ocultación de columnas técnicas y anti-leakage (vista de Modelo)**:
  - Oculta todas las columnas `*_order`, las claves foráneas (`client_id`, `macro_id`) en `vw_fact_campaigns` y la columna `subscribed` (para forzar el uso de las medidas DAX).
  - **Oculta `vw_fact_campaigns[duration_seconds_ex_post]`** en la vista de Informe: solo debe consumirse desde las medidas etiquetadas `(Ex-Post)` para evitar su uso accidental en segmentadores o análisis previos a la llamada.

---

## 3. Modelo en Estrella y Relaciones

```mermaid
erDiagram
    vw_dim_clients ||--o{ vw_fact_campaigns : "client_id (filtro unico ->)"
    vw_dim_macro ||--o{ vw_fact_campaigns : "macro_id (filtro unico ->)"
```

| Origen (Dimensión) | Destino (Hechos) | Clave | Cardinalidad | Dirección de filtro cruzado |
| :--- | :--- | :--- | :--- | :--- |
| `vw_dim_macro` | `vw_fact_campaigns` | `macro_id` | `1:*` (uno a varios) | **Única** (`vw_dim_macro` → `vw_fact_campaigns`) |
| `vw_dim_clients` | `vw_fact_campaigns` | `client_id` | `1:1` (instantánea) / `1:*` (objetivo CRM) | **Única** (`vw_dim_clients` → `vw_fact_campaigns`) |
| `vw_bi_kpi_reconciliation` | *(desconectada)* | — | Tabla de control (1 fila) | Sin relación (auditoría de cuadre) |

> [!WARNING]
> **Relación `1:1` bidireccional auto-detectada entre `vw_dim_clients` y `vw_fact_campaigns`:**
> Porque el dataset público UCI Bank Marketing está anonimizado y carece de un ID persistente de cliente entre llamadas, `clients` es una **instantánea de 41.188 filas** (una por llamada). Por ello, al cargar los datos, **Power BI Desktop detectará automáticamente una relación `1:1` con dirección de filtro cruzado bidireccional (*Ambos*)** entre `vw_dim_clients[client_id]` y `vw_fact_campaigns[client_id]`.
>
> **Acción obligatoria en Power BI Desktop para mantener la disciplina de modelo en estrella:**
> 1. Abre la vista de **Modelo** y haz doble clic en la relación `vw_dim_clients[client_id]` ↔ `vw_fact_campaigns[client_id]` (o ve a **Administrar relaciones → Editar**).
> 2. En **Dirección de filtro cruzado**, cambia **Ambos** por **Única (`vw_dim_clients` filtra a `vw_fact_campaigns`)**.
> 3. Si prefieres evitar la auto-detección desde el inicio, desactiva *Detectar automáticamente nuevas relaciones después de cargar los datos* en **Opciones → Carga de datos** y crea ambas relaciones manualmente con filtro unidireccional.
> 4. *Ventaja arquitectónica*: cuando el sistema incorpore un identificador persistente de cliente en CRM, la relación pasará a `1:*` manteniendo intactas todas las medidas DAX y visuales.

---

## 4. Catálogo de Medidas DAX (10 Medidas Implementadas en `_Medidas`)

Crea una tabla vacía dedicada llamada **`_Medidas`** (*Especificar datos* → tabla de 1 columna y oculta la columna inicial tras crear la primera medida) y agrupa las **10 medidas DAX** implementadas en [`bank_marketing_analytics.pbix`](bank_marketing_analytics.pbix) en **3 carpetas de visualización** (*Display Folders*):

### Carpeta `01. EX-ANTE` (6 medidas)

```dax
Total Llamadas =
COUNTROWS ( vw_fact_campaigns )
```

```dax
Contrataciones =
SUM ( vw_fact_campaigns[subscribed] )
```

```dax
Tasa Conversión % =
DIVIDE ( [Contrataciones], [Total Llamadas], 0 )
```
*(Formato: Porcentaje `0,00%`)*

```dax
Tasa Media Global =
CALCULATE (
    [Tasa Conversión %],
    ALL ( vw_fact_campaigns ),
    ALL ( vw_dim_clients ),
    ALL ( vw_dim_macro )
)
```
*(Formato: Porcentaje `0,00%`)*

```dax
Lift vs Global =
DIVIDE ( [Tasa Conversión %], [Tasa Media Global], 0 )
```
*(Formato: Número decimal `0,00"x"`)*

```dax
% Cuota Llamadas =
DIVIDE (
    [Total Llamadas],
    CALCULATE (
        [Total Llamadas],
        ALL ( vw_fact_campaigns ),
        ALL ( vw_dim_clients ),
        ALL ( vw_dim_macro )
    ),
    0
)
```
*(Formato: Porcentaje `0,00%`)*

### Carpeta `02. Calidad CRM` (1 medida)

```dax
% Brecha CRM Hipoteca/Préstamo =
DIVIDE (
    CALCULATE (
        [Total Llamadas],
        KEEPFILTERS ( vw_dim_clients[is_housing_loan_unknown] = TRUE () )
    ),
    [Total Llamadas],
    0
)
```
*(Formato: Porcentaje `0,00%`)*

### Carpeta `03. EX-POST (Coste Operativo)` (3 medidas)

> [!CAUTION]
> **Aislamiento estricto EX-POST**: las medidas de esta carpeta dependen de `duration_seconds_ex_post` (variable solo conocida al colgar la llamada). Úsalas únicamente en la página de auditoría operativa de call center; **nunca** en reglas de priorización comercial, segmentación ni scoring *ex-ante*.

```dax
Horas Call Center (Ex-Post) =
DIVIDE ( SUM ( vw_fact_campaigns[duration_seconds_ex_post] ), 3600, 0 )
```
*(Formato: Número decimal `#,##0.00`)*

```dax
Horas Sin Conversión (Ex-Post) =
DIVIDE (
    CALCULATE (
        SUM ( vw_fact_campaigns[duration_seconds_ex_post] ),
        KEEPFILTERS ( vw_fact_campaigns[subscribed] = 0 )
    ),
    3600,
    0
)
```
*(Formato: Número decimal `#,##0.00`)*

```dax
% Horas Sin Conversión (Ex-Post) =
DIVIDE (
    [Horas Sin Conversión (Ex-Post)],
    [Horas Call Center (Ex-Post)],
    0
)
```
*(Formato: Porcentaje `0,00%`)*

### Verificación rápida de reconciliación (5 segundos)

Coloca una tarjeta con las medidas DAX anteriores junto a las columnas de la tabla desconectada `vw_bi_kpi_reconciliation` y comprueba coincidencia exacta al decimal frente a Python y SQL:

| Métrica | Medida DAX | Control (`vw_bi_kpi_reconciliation`) | Valor esperado |
| :--- | :--- | :--- | :---: |
| Volumen total | `[Total Llamadas]` | `total_calls` | **41.188** |
| Contrataciones | `[Contrataciones]` | `total_subscriptions` | **4.640** |
| Tasa de conversión | `[Tasa Conversión %]` | `conversion_rate_pct` | **11,27 %** |
| Horas sin contratación (EX-POST) | `[% Horas Sin Conversión (Ex-Post)]` | `non_converted_hours_pct` | **75,87 %** |

---

## 5. Arquitectura Objetivo con Power Platform (Power Automate y Power Apps)

Para evolucionar el cuadro de mando desde analítica descriptiva hacia operación comercial cerrada (*closed-loop BI*), la capa semántica en Neon habilita dos integraciones directas dentro de Microsoft Power Platform:

- **Power Automate (orquestación y alertas)**:
  - Disparo del refresco del modelo semántico en Power BI Service al concluir el pipeline `db-load` + `db-views` (vía webhook/API de Power BI).
  - Alertas automáticas por Microsoft Teams o correo electrónico cuando un tramo supere umbrales de fatiga (`campaign_bucket = "6+"`), cuando crezca la brecha CRM (`% Brecha CRM Hipoteca/Préstamo`) o cuando cambie el régimen de Euríbor (`euribor_regime`).
  - Exportación programada de segmentos priorizados *ex-ante* (alto `Lift vs Global`) hacia la cola operativa del call center.
- **Power Apps (acción comercial y saneamiento CRM)**:
  - Aplicación ligera incrustada en Power BI (visual nativo *Power Apps*) para que supervisores y agentes gestionen leads seleccionados en los filtros *ex-ante* y registren correcciones de datos faltantes (`housing` / `loan = 'unknown'`) en una capa intermedia segura (Dataverse / API interna), sin exponer credenciales de PostgreSQL al usuario final ni escribir directamente sobre las vistas de lectura.
