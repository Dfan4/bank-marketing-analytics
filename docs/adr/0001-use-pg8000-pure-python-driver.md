# ADR 0001: Uso de `pg8000` como driver puro Python para PostgreSQL (Neon)

## Estado
Aceptado

## Contexto
El proyecto persiste 41.188 registros en PostgreSQL gestionado (Neon) con TLS obligatorio (`sslmode=require`) desde entornos Windows y Linux ejecutando Python 3.14, y requiere carga masiva `COPY FROM STDIN` y consultas de solo lectura bajo DB-API 2.0.

## Decisión
Adoptar `pg8000` (`>=1.31.0`) como único driver PostgreSQL, gestionando TLS con `ssl.SSLContext` de la biblioteca estándar y saneando cualquier excepción de conexión antes de exponer trazas.

## Alternativas descartadas
- `psycopg2` / `psycopg2-binary`: depende de `libpq`/binarios C compilados, propenso a fricción de compilación en Windows y en versiones recientes de Python como 3.14.
- `psycopg` (v3) o `SQLAlchemy`: añaden mayor superficie de dependencias y abstracciones ORM innecesarias para un flujo SQL explícito y acotado.

## Consecuencias y costes
- Instalación 100 % determinista y multiplataforma sin compiladores ni librerías nativas, simplificando CI y desarrollo local.
- Coste asumido: rendimiento ligeramente inferior a drivers en C en cargas de muy alta concurrencia (irrelevante para 41k filas por lotes `COPY`) y adaptación explícita del contrato `stream=io.BytesIO` y `ssl_context` de `pg8000`.
