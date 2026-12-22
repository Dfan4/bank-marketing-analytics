---
name: Tarea técnica
about: Plantilla mínima para tareas de ingeniería, análisis o mantenimiento
title: "chore: "
labels: []
---

## Objetivo

<!-- ¿Qué problema se resuelve y por qué aporta valor? -->

## Alcance

- **Incluido:**
  -
- **Fuera de alcance:**
  -

## Definition of Done (DoD)

- [ ] Cambios implementados y verificados en rama dedicada.
- [ ] `ruff check .` y `ruff format --check .` en verde.
- [ ] `PYTHONPATH=src pytest -q` en verde (100 % offline, sin `.env` ni secretos).
- [ ] PR revisado y enlazado (`Closes #<issue>`).
