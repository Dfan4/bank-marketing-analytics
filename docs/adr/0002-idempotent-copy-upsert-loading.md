# ADR 0002: Carga atómica e idempotente mediante tablas temporales, `COPY` y `ON CONFLICT`

## Estado
Aceptado

## Contexto
La carga relacional en `macro_indicators`, `clients` y `campaigns` debe tolerar re-ejecuciones completas del pipeline sobre Neon DB sin duplicar filas, sin dejar estados parciales ante fallos de red y manteniendo tiempos bajos sobre 41.188 registros.

## Decisión
Ejecutar en una única transacción atómica (`src/bank_marketing/db/loader.py`): aplicación de `sql/schema.sql`, creación de tablas temporales `ON COMMIT DROP`, ingesta por bloques (`batch_size=5000`) vía `COPY ... FROM STDIN WITH (FORMAT csv, ENCODING 'UTF8')` sobre `io.BytesIO`, y consolidación con `INSERT ... ON CONFLICT DO NOTHING` (`macro_indicators` por clave natural) e `INSERT ... ON CONFLICT (...) DO UPDATE` (`clients` y `campaigns`).

## Alternativas descartadas
- *Delete & Reload* (`TRUNCATE` / `DELETE` + recarga): rompe integridad referencial o deja la base vacía ante fallos y complica cargas incrementales futuras.
- `INSERT ... VALUES` fila a fila o `executemany`: latencia excesiva sobre Neon remoto por múltiples viajes de red.

## Consecuencias y costes
- Idempotencia estricta verificada (cero duplicados en re-ejecuciones) y rollback completo ante cualquier error antes de `commit()`.
- Coste asumido: mayor complejidad SQL en el `MERGE` temporal y uso transitorio de espacio en tablas temporales de sesión; los registros eliminados en origen no se purgan automáticamente.
