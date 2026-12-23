-- =============================================================================
-- Capa Semántica BI en Modelo en Estrella (PostgreSQL / Neon) — Bank Marketing
-- =============================================================================
-- Objetivo:
--   Exponer vistas idempotentes (CREATE OR REPLACE VIEW) optimizadas para
--   Power BI Desktop (modo Import) sobre las tablas normalizadas:
--     - clients
--     - macro_indicators
--     - campaigns
--
-- Reglas de gobierno y fuente única de verdad:
--   1. Alineación con `sql/business_queries.sql`:
--        - `euribor_regime` en 3 tramos: '< 1%', '1% a < 4%', '>= 4%'.
--        - `campaign_bucket` en 4 tramos: '1', '2', '3-5', '6+'.
--   2. Integridad semántica:
--        - Se preservan 'unknown' (incluido `credit_default`) y el centinela
--          `pdays = 999` sin imputaciones destructivas.
--        - `clients` representa una instantánea anonimizada por llamada
--          (1 fila por registro de origen, 41.188 filas).
--   3. Separación estricta EX-ANTE vs. EX-POST (DATA LEAKAGE):
--        - `campaigns.duration` se expone exclusivamente en `vw_fact_campaigns`
--          como `duration_seconds_ex_post` y en `vw_bi_kpi_reconciliation`
--          para auditoría de horas de call center. NUNCA debe usarse en reglas,
--          segmentación ni scoring previos a la llamada.
-- =============================================================================

CREATE OR REPLACE VIEW vw_dim_clients AS
SELECT
    cl.client_id,
    cl.age,
    CASE
        WHEN cl.age < 25 THEN '< 25'
        WHEN cl.age BETWEEN 25 AND 34 THEN '25-34'
        WHEN cl.age BETWEEN 35 AND 44 THEN '35-44'
        WHEN cl.age BETWEEN 45 AND 54 THEN '45-54'
        WHEN cl.age BETWEEN 55 AND 64 THEN '55-64'
        ELSE '65+'
    END AS age_group,
    CASE
        WHEN cl.age < 25 THEN 1
        WHEN cl.age BETWEEN 25 AND 34 THEN 2
        WHEN cl.age BETWEEN 35 AND 44 THEN 3
        WHEN cl.age BETWEEN 45 AND 54 THEN 4
        WHEN cl.age BETWEEN 55 AND 64 THEN 5
        ELSE 6
    END AS age_group_order,
    cl.job,
    cl.marital,
    cl.education,
    cl.credit_default,
    cl.housing,
    cl.loan,
    cl.is_housing_loan_unknown
FROM clients AS cl;

CREATE OR REPLACE VIEW vw_dim_macro AS
SELECT
    m.macro_id,
    m.euribor3m,
    CASE
        WHEN m.euribor3m < 1.0 THEN '< 1%'
        WHEN m.euribor3m >= 1.0 AND m.euribor3m < 4.0 THEN '1% a < 4%'
        ELSE '>= 4%'
    END AS euribor_regime,
    CASE
        WHEN m.euribor3m < 1.0 THEN 1
        WHEN m.euribor3m >= 1.0 AND m.euribor3m < 4.0 THEN 2
        ELSE 3
    END AS euribor_regime_order,
    m.cons_price_idx,
    m.cons_conf_idx,
    m.emp_var_rate,
    m.nr_employed
FROM macro_indicators AS m;

CREATE OR REPLACE VIEW vw_fact_campaigns AS
SELECT
    c.campaign_id,
    c.client_id,
    c.macro_id,
    c.contact,
    c.month,
    CASE c.month
        WHEN 'jan' THEN 1
        WHEN 'feb' THEN 2
        WHEN 'mar' THEN 3
        WHEN 'apr' THEN 4
        WHEN 'may' THEN 5
        WHEN 'jun' THEN 6
        WHEN 'jul' THEN 7
        WHEN 'aug' THEN 8
        WHEN 'sep' THEN 9
        WHEN 'oct' THEN 10
        WHEN 'nov' THEN 11
        WHEN 'dec' THEN 12
        ELSE 13
    END AS month_order,
    c.day_of_week,
    CASE c.day_of_week
        WHEN 'mon' THEN 1
        WHEN 'tue' THEN 2
        WHEN 'wed' THEN 3
        WHEN 'thu' THEN 4
        WHEN 'fri' THEN 5
        ELSE 6
    END AS day_of_week_order,
    c.campaign,
    CASE
        WHEN c.campaign = 1 THEN '1'
        WHEN c.campaign = 2 THEN '2'
        WHEN c.campaign BETWEEN 3 AND 5 THEN '3-5'
        ELSE '6+'
    END AS campaign_bucket,
    CASE
        WHEN c.campaign = 1 THEN 1
        WHEN c.campaign = 2 THEN 2
        WHEN c.campaign BETWEEN 3 AND 5 THEN 3
        ELSE 4
    END AS campaign_bucket_order,
    c.pdays,
    (NOT c.pdays_not_contacted) AS was_previously_contacted,
    c.previous,
    c.poutcome,
    CASE
        WHEN c.subscribed THEN 1
        ELSE 0
    END AS subscribed,
    c.duration AS duration_seconds_ex_post
FROM campaigns AS c;

CREATE OR REPLACE VIEW vw_bi_kpi_reconciliation AS
SELECT
    COUNT(*) AS total_calls,
    SUM(fc.subscribed) AS total_subscriptions,
    ROUND(
        100.0 * SUM(fc.subscribed)::NUMERIC / NULLIF(COUNT(*), 0),
        2
    ) AS conversion_rate_pct,
    ROUND(
        SUM(fc.duration_seconds_ex_post)::NUMERIC / 3600.0,
        2
    ) AS total_call_center_hours,
    ROUND(
        SUM(
            CASE
                WHEN fc.subscribed = 0 THEN fc.duration_seconds_ex_post
                ELSE 0
            END
        )::NUMERIC / 3600.0,
        2
    ) AS non_converted_hours,
    ROUND(
        100.0 * SUM(
            CASE
                WHEN fc.subscribed = 0 THEN fc.duration_seconds_ex_post
                ELSE 0
            END
        )::NUMERIC / NULLIF(SUM(fc.duration_seconds_ex_post), 0),
        2
    ) AS non_converted_hours_pct
FROM vw_fact_campaigns AS fc;

-- Documentación persistente de las vistas semánticas en el catálogo PostgreSQL
COMMENT ON VIEW vw_dim_clients IS
    'Dimensión BI de instantánea demográfica y crediticia de clientes (1 fila por llamada; preserva ''unknown'' en credit_default, housing y loan, y expone is_housing_loan_unknown).';

COMMENT ON VIEW vw_dim_macro IS
    'Dimensión BI de contexto macroeconómico con euribor_regime alineado a sql/business_queries.sql (< 1%, 1% a < 4%, >= 4%) y columna auxiliar euribor_regime_order para Power BI.';

COMMENT ON VIEW vw_fact_campaigns IS
    'Tabla de hechos BI (grano: 1 fila por llamada) con subscribed entero (0/1), tramos de fatiga campaign_bucket (1, 2, 3-5, 6+) y columnas *_order. ADVERTENCIA EX-POST (DATA LEAKAGE): duration_seconds_ex_post solo se conoce al finalizar la llamada y NO debe usarse en segmentación, filtros ni decisiones comerciales ex-ante.';

COMMENT ON VIEW vw_bi_kpi_reconciliation IS
    'Vista agregada de control (1 fila) para reconciliar Power BI al decimal frente a Python y SQL (41.188 llamadas, 11,27 % conversión, 75,87 % horas sin contratación). ADVERTENCIA EX-POST: las métricas de horas dependen de duration_seconds_ex_post.';
