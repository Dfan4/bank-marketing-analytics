-- =============================================================================
-- Catálogo de Consultas SQL de Negocio (Solo Lectura) — Bank Marketing Analytics
-- =============================================================================
-- Base de datos objetivo: PostgreSQL (Neon) sobre las tablas:
--   - macro_indicators
--   - clients
--   - campaigns
--
-- Reglas de gobierno y diseño:
--   1. Todas las consultas son ESTRICTAMENTE DE SOLO LECTURA (SELECT / WITH).
--   2. Todas las tasas, porcentajes, horas y lifts usan aritmética NUMERIC
--      explícita con NULLIF(..., 0) y ROUND(..., 2) (3 decimales en Euríbor 3m)
--      para evitar división entera y errores de tipo en PostgreSQL.
--   3. Separación estricta EX-ANTE vs. EX-POST:
--        - Bloques 1 a 4 (EX-ANTE): aptos para diagnóstico y decisión comercial
--          previa a la llamada. Ninguna consulta referencia `duration`.
--        - Bloque 5 (EX-POST / DATA LEAKAGE): auditoría operativa de horas de
--          call center usando `duration`, etiquetada y aislada explícitamente.
-- =============================================================================

-- =============================================================================
-- BLOQUE 1: Línea base y calidad/riesgo de datos (EX-ANTE)
-- =============================================================================

-- @id: b1_q1_global_baseline
-- @block: 1
-- @block_title: Línea base y calidad/riesgo de datos
-- @title: Línea base global de campañas (volumen, contrataciones y conversión)
-- @scope: EX-ANTE
-- @description: Calcula el volumen total de contactos, contrataciones, no contrataciones y tasa de conversión global.
SELECT
    COUNT(*) AS total_calls,
    SUM(CASE WHEN c.subscribed THEN 1 ELSE 0 END) AS total_conversions,
    SUM(CASE WHEN NOT c.subscribed THEN 1 ELSE 0 END) AS total_non_conversions,
    ROUND(
        100.0 * SUM(CASE WHEN c.subscribed THEN 1 ELSE 0 END)::NUMERIC
        / NULLIF(COUNT(*), 0),
        2
    ) AS conversion_rate_pct
FROM campaigns AS c;

-- @id: b1_q2_housing_loan_unknown_gap
-- @block: 1
-- @block_title: Línea base y calidad/riesgo de datos
-- @title: Auditoría de la brecha is_housing_loan_unknown (campaigns + clients)
-- @scope: EX-ANTE
-- @description: Verifica la intersección exacta entre housing='unknown' y loan='unknown' mediante is_housing_loan_unknown y compara la tasa de conversión.
WITH gap_audit AS (
    SELECT
        COUNT(*) AS total_calls,
        SUM(CASE WHEN cl.housing = 'unknown' THEN 1 ELSE 0 END) AS housing_unknown_calls,
        SUM(CASE WHEN cl.loan = 'unknown' THEN 1 ELSE 0 END) AS loan_unknown_calls,
        SUM(CASE WHEN cl.is_housing_loan_unknown THEN 1 ELSE 0 END) AS both_unknown_calls,
        SUM(
            CASE
                WHEN cl.housing = 'unknown' AND cl.loan <> 'unknown' THEN 1
                ELSE 0
            END
        ) AS only_housing_unknown_calls,
        SUM(
            CASE
                WHEN cl.housing <> 'unknown' AND cl.loan = 'unknown' THEN 1
                ELSE 0
            END
        ) AS only_loan_unknown_calls,
        SUM(
            CASE
                WHEN cl.is_housing_loan_unknown AND c.subscribed THEN 1
                ELSE 0
            END
        ) AS both_unknown_conversions,
        SUM(CASE WHEN NOT cl.is_housing_loan_unknown THEN 1 ELSE 0 END) AS known_calls,
        SUM(
            CASE
                WHEN NOT cl.is_housing_loan_unknown AND c.subscribed THEN 1
                ELSE 0
            END
        ) AS known_conversions
    FROM campaigns AS c
    INNER JOIN clients AS cl
        ON c.client_id = cl.client_id
)
SELECT
    total_calls,
    housing_unknown_calls,
    loan_unknown_calls,
    both_unknown_calls,
    only_housing_unknown_calls,
    only_loan_unknown_calls,
    ROUND(100.0 * both_unknown_calls::NUMERIC / NULLIF(total_calls, 0), 2) AS both_unknown_pct,
    (only_housing_unknown_calls = 0 AND only_loan_unknown_calls = 0) AS is_exact_intersection,
    ROUND(
        100.0 * both_unknown_conversions::NUMERIC / NULLIF(both_unknown_calls, 0),
        2
    ) AS unknown_gap_conv_rate_pct,
    ROUND(
        100.0 * known_conversions::NUMERIC / NULLIF(known_calls, 0),
        2
    ) AS known_conv_rate_pct
FROM gap_audit;

-- @id: b1_q3_conversion_by_credit_default
-- @block: 1
-- @block_title: Línea base y calidad/riesgo de datos
-- @title: Conversión por historial crediticio credit_default (campaigns + clients)
-- @scope: EX-ANTE
-- @description: Evalúa volumen, cuota y conversión por credit_default preservando 'unknown' como señal explícita de riesgo/CRM.
WITH totals AS (
    SELECT COUNT(*) AS grand_total_calls
    FROM campaigns
)
SELECT
    cl.credit_default,
    COUNT(*) AS total_calls,
    ROUND(100.0 * COUNT(*)::NUMERIC / NULLIF(t.grand_total_calls, 0), 2) AS calls_share_pct,
    SUM(CASE WHEN c.subscribed THEN 1 ELSE 0 END) AS conversions,
    ROUND(
        100.0 * SUM(CASE WHEN c.subscribed THEN 1 ELSE 0 END)::NUMERIC
        / NULLIF(COUNT(*), 0),
        2
    ) AS conversion_rate_pct
FROM campaigns AS c
INNER JOIN clients AS cl
    ON c.client_id = cl.client_id
CROSS JOIN totals AS t
GROUP BY cl.credit_default, t.grand_total_calls
ORDER BY
    CASE cl.credit_default
        WHEN 'no' THEN 1
        WHEN 'unknown' THEN 2
        WHEN 'yes' THEN 3
        ELSE 4
    END;

-- =============================================================================
-- BLOQUE 2: Eficiencia comercial ex-ante — canal y fatiga (EX-ANTE)
-- =============================================================================

-- @id: b2_q1_conversion_by_contact
-- @block: 2
-- @block_title: Eficiencia comercial ex-ante (canal y fatiga)
-- @title: Volumen y conversión por canal de contacto (contact)
-- @scope: EX-ANTE
-- @description: Compara la eficacia comercial entre canal móvil (cellular) y teléfono fijo (telephone).
WITH totals AS (
    SELECT COUNT(*) AS grand_total_calls
    FROM campaigns
)
SELECT
    c.contact,
    COUNT(*) AS total_calls,
    ROUND(100.0 * COUNT(*)::NUMERIC / NULLIF(t.grand_total_calls, 0), 2) AS calls_share_pct,
    SUM(CASE WHEN c.subscribed THEN 1 ELSE 0 END) AS conversions,
    ROUND(
        100.0 * SUM(CASE WHEN c.subscribed THEN 1 ELSE 0 END)::NUMERIC
        / NULLIF(COUNT(*), 0),
        2
    ) AS conversion_rate_pct
FROM campaigns AS c
CROSS JOIN totals AS t
GROUP BY c.contact, t.grand_total_calls
ORDER BY conversion_rate_pct DESC, total_calls DESC;

-- @id: b2_q2_conversion_by_campaign_fatigue
-- @block: 2
-- @block_title: Eficiencia comercial ex-ante (canal y fatiga)
-- @title: Fatiga comercial por tramos de intentos (1, 2, 3-5, 6+)
-- @scope: EX-ANTE
-- @description: Mide la caída de conversión conforme aumenta la insistencia comercial en la campaña actual.
WITH totals AS (
    SELECT COUNT(*) AS grand_total_calls
    FROM campaigns
),
bucketed AS (
    SELECT
        CASE
            WHEN c.campaign = 1 THEN '1'
            WHEN c.campaign = 2 THEN '2'
            WHEN c.campaign BETWEEN 3 AND 5 THEN '3-5'
            ELSE '6+'
        END AS attempt_bucket,
        CASE
            WHEN c.campaign = 1 THEN 1
            WHEN c.campaign = 2 THEN 2
            WHEN c.campaign BETWEEN 3 AND 5 THEN 3
            ELSE 4
        END AS bucket_order,
        c.subscribed
    FROM campaigns AS c
)
SELECT
    b.attempt_bucket,
    COUNT(*) AS total_calls,
    ROUND(100.0 * COUNT(*)::NUMERIC / NULLIF(t.grand_total_calls, 0), 2) AS calls_share_pct,
    SUM(CASE WHEN b.subscribed THEN 1 ELSE 0 END) AS conversions,
    ROUND(
        100.0 * SUM(CASE WHEN b.subscribed THEN 1 ELSE 0 END)::NUMERIC
        / NULLIF(COUNT(*), 0),
        2
    ) AS conversion_rate_pct
FROM bucketed AS b
CROSS JOIN totals AS t
GROUP BY b.attempt_bucket, b.bucket_order, t.grand_total_calls
ORDER BY b.bucket_order;

-- =============================================================================
-- BLOQUE 3: Contexto macro vs. estacionalidad — confounding (EX-ANTE)
-- =============================================================================

-- @id: b3_q1_conversion_by_euribor_band
-- @block: 3
-- @block_title: Contexto macro vs. estacionalidad (confounding)
-- @title: Conversión por tramos de Euríbor 3m (< 1%, 1% a < 4%, >= 4%)
-- @scope: EX-ANTE
-- @description: Cruza campaigns con macro_indicators para cuantificar el impacto del ciclo de tipos de interés.
WITH totals AS (
    SELECT COUNT(*) AS grand_total_calls
    FROM campaigns
),
euribor_banded AS (
    SELECT
        CASE
            WHEN m.euribor3m < 1.0 THEN '< 1%'
            WHEN m.euribor3m >= 1.0 AND m.euribor3m < 4.0 THEN '1% a < 4%'
            ELSE '>= 4%'
        END AS euribor_band,
        CASE
            WHEN m.euribor3m < 1.0 THEN 1
            WHEN m.euribor3m >= 1.0 AND m.euribor3m < 4.0 THEN 2
            ELSE 3
        END AS band_order,
        m.euribor3m,
        c.subscribed
    FROM campaigns AS c
    INNER JOIN macro_indicators AS m
        ON c.macro_id = m.macro_id
)
SELECT
    eb.euribor_band,
    COUNT(*) AS total_calls,
    ROUND(100.0 * COUNT(*)::NUMERIC / NULLIF(t.grand_total_calls, 0), 2) AS calls_share_pct,
    SUM(CASE WHEN eb.subscribed THEN 1 ELSE 0 END) AS conversions,
    ROUND(
        100.0 * SUM(CASE WHEN eb.subscribed THEN 1 ELSE 0 END)::NUMERIC
        / NULLIF(COUNT(*), 0),
        2
    ) AS conversion_rate_pct,
    ROUND(AVG(eb.euribor3m)::NUMERIC, 3) AS avg_euribor3m
FROM euribor_banded AS eb
CROSS JOIN totals AS t
GROUP BY eb.euribor_band, eb.band_order, t.grand_total_calls
ORDER BY eb.band_order;

-- @id: b3_q2_monthly_seasonality_vs_euribor
-- @block: 3
-- @block_title: Contexto macro vs. estacionalidad (confounding)
-- @title: Vista mensual de volumen, tasa de conversión y Euríbor 3m medio
-- @scope: EX-ANTE
-- @description: Contrasta la estacionalidad mensual en orden calendario frente al Euríbor medio para evidenciar el confounding macroeconómico.
WITH totals AS (
    SELECT COUNT(*) AS grand_total_calls
    FROM campaigns
),
monthly_base AS (
    SELECT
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
        c.subscribed,
        m.euribor3m
    FROM campaigns AS c
    INNER JOIN macro_indicators AS m
        ON c.macro_id = m.macro_id
)
SELECT
    mb.month,
    COUNT(*) AS total_calls,
    ROUND(100.0 * COUNT(*)::NUMERIC / NULLIF(t.grand_total_calls, 0), 2) AS calls_share_pct,
    SUM(CASE WHEN mb.subscribed THEN 1 ELSE 0 END) AS conversions,
    ROUND(
        100.0 * SUM(CASE WHEN mb.subscribed THEN 1 ELSE 0 END)::NUMERIC
        / NULLIF(COUNT(*), 0),
        2
    ) AS conversion_rate_pct,
    ROUND(AVG(mb.euribor3m)::NUMERIC, 3) AS avg_euribor3m
FROM monthly_base AS mb
CROSS JOIN totals AS t
GROUP BY mb.month, mb.month_order, t.grand_total_calls
ORDER BY mb.month_order;

-- =============================================================================
-- BLOQUE 4: Segmentación ex-ante accionable — cruce de 3 tablas (EX-ANTE)
-- =============================================================================

-- @id: b4_q1_actionable_segmentation
-- @block: 4
-- @block_title: Segmentación ex-ante accionable (cruce de 3 tablas)
-- @title: Top 15 segmentos accionables (credit_default + poutcome + contact + Euríbor, volumen >= 100)
-- @scope: EX-ANTE
-- @description: Cruza campaigns, clients y macro_indicators aplicando filtro mínimo de 100 contactos, cuota del volumen total, tasa de conversión y lift frente a la media global.
WITH global_stats AS (
    SELECT
        COUNT(*) AS grand_total_calls,
        SUM(CASE WHEN subscribed THEN 1 ELSE 0 END) AS grand_total_conversions
    FROM campaigns
),
segmented AS (
    SELECT
        cl.credit_default,
        c.poutcome,
        c.contact,
        CASE
            WHEN m.euribor3m < 1.0 THEN '< 1%'
            WHEN m.euribor3m >= 1.0 AND m.euribor3m < 4.0 THEN '1% a < 4%'
            ELSE '>= 4%'
        END AS euribor_band,
        COUNT(*) AS total_calls,
        SUM(CASE WHEN c.subscribed THEN 1 ELSE 0 END) AS conversions
    FROM campaigns AS c
    INNER JOIN clients AS cl
        ON c.client_id = cl.client_id
    INNER JOIN macro_indicators AS m
        ON c.macro_id = m.macro_id
    GROUP BY
        cl.credit_default,
        c.poutcome,
        c.contact,
        CASE
            WHEN m.euribor3m < 1.0 THEN '< 1%'
            WHEN m.euribor3m >= 1.0 AND m.euribor3m < 4.0 THEN '1% a < 4%'
            ELSE '>= 4%'
        END
    HAVING COUNT(*) >= 100
)
SELECT
    s.credit_default,
    s.poutcome,
    s.contact,
    s.euribor_band,
    s.total_calls,
    ROUND(100.0 * s.total_calls::NUMERIC / NULLIF(g.grand_total_calls, 0), 2) AS calls_share_pct,
    s.conversions,
    ROUND(100.0 * s.conversions::NUMERIC / NULLIF(s.total_calls, 0), 2) AS conversion_rate_pct,
    ROUND(
        (s.conversions::NUMERIC / NULLIF(s.total_calls, 0))
        / NULLIF(g.grand_total_conversions::NUMERIC / NULLIF(g.grand_total_calls, 0), 0),
        2
    ) AS lift_vs_global
FROM segmented AS s
CROSS JOIN global_stats AS g
ORDER BY conversion_rate_pct DESC, total_calls DESC
LIMIT 15;

-- =============================================================================
-- BLOQUE 5: Auditoría operativa ex-post [EX-POST / DATA LEAKAGE]
-- =============================================================================
-- ADVERTENCIA EX-POST / DATA LEAKAGE:
--   La columna `campaigns.duration` solo se conoce al finalizar la llamada y
--   determina fuertemente el resultado `y`. Esta consulta sirve exclusivamente
--   para auditar el coste operativo del call center (horas totales y tiempo
--   consumido en llamadas sin contratación) y NUNCA debe utilizarse en reglas
--   ni modelos de decisión comercial ex-ante.
-- =============================================================================

-- @id: b5_q1_ex_post_call_duration_audit
-- @block: 5
-- @block_title: Auditoría operativa ex-post [EX-POST / DATA LEAKAGE]
-- @title: [EX-POST / DATA LEAKAGE] Horas de call center y tiempo consumido sin contratación
-- @scope: EX-POST
-- @description: Cuantifica horas totales de call center, duración media y porcentaje de tiempo consumido en llamadas sin contratación (y='no') vs. con contratación (y='yes') usando duration.
WITH duration_totals AS (
    SELECT
        COUNT(*) AS grand_total_calls,
        SUM(duration) AS grand_total_seconds
    FROM campaigns
)
SELECT
    c.y AS outcome,
    CASE
        WHEN c.y = 'no' THEN 'Sin contratación'
        ELSE 'Con contratación'
    END AS outcome_label,
    COUNT(*) AS total_calls,
    ROUND(100.0 * COUNT(*)::NUMERIC / NULLIF(dt.grand_total_calls, 0), 2) AS calls_share_pct,
    ROUND(AVG(c.duration)::NUMERIC, 2) AS avg_duration_sec,
    ROUND(SUM(c.duration)::NUMERIC / 3600.0, 2) AS outcome_hours,
    ROUND(dt.grand_total_seconds::NUMERIC / 3600.0, 2) AS total_call_center_hours,
    ROUND(
        100.0 * SUM(c.duration)::NUMERIC / NULLIF(dt.grand_total_seconds, 0),
        2
    ) AS hours_share_pct
FROM campaigns AS c
CROSS JOIN duration_totals AS dt
GROUP BY c.y, dt.grand_total_calls, dt.grand_total_seconds
ORDER BY
    CASE c.y
        WHEN 'no' THEN 1
        WHEN 'yes' THEN 2
        ELSE 3
    END;
