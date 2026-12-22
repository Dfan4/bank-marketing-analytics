# ADR 0003: Aislamiento anti-*data-leakage* (`EX-ANTE` vs. `EX-POST`) y preservación de `'unknown'`

## Estado
Aceptado

## Contexto
En el dataset UCI Bank Marketing, `duration` solo se conoce tras finalizar la llamada y determina fuertemente el objetivo `y`, lo que invalida cualquier regla o modelo ex-ante. Además, existen 12.718 celdas `'unknown'` (con señal de conversión diferenciada en `credit_default` e intersección exacta de 990 filas en `housing`/`loan`) y el centinela `pdays = 999`.

## Decisión
Separar estrictamente análisis **EX-ANTE** (Bloques 1–4 SQL, EDA comercial y figuras 1–2, sin `duration`) del bloque **EX-POST** de coste operativo (Bloque 5 SQL y figura 3, etiquetados como `EX-POST / DATA LEAKAGE`), aplicando validación automática en `src/bank_marketing/db/analytics.py` que rechaza cualquier consulta de los Bloques 1–4 que referencie `duration`. Preservar `'unknown'` y `pdays = 999` sin imputación destructiva, exponiendo `is_housing_loan_unknown` y `pdays_not_contacted` en `sql/schema.sql`.

## Alternativas descartadas
- Incluir `duration` en segmentación comercial o eliminar registros con `'unknown'` / imputarlos a la moda: inflaría artificialmente métricas comerciales y destruiría señales reales de riesgo y calidad CRM.

## Consecuencias y costes
- Garantiza rigor analítico y trazabilidad auditable entre Python y PostgreSQL, evitando fugas silenciosas en evolución futura.
- Coste asumido: toda consulta analítica nueva debe declarar metadatos (`@block`, `@scope`) y pasar el validador de solo lectura; los consumidores deben tratar `'unknown'` y `pdays_not_contacted` explícitamente.
