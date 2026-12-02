# Guía de recuperación durante la demostración

Plan para los **3 min 20 s** de demo en vivo. El PowerPoint incluye un anexo
con dos capturas registradas previamente en modo real.

## Antes de empezar

1. Verificar el modo real con `python deployment/check_ready.py --url http://127.0.0.1:8010`.
2. Abrir [la demo en Chrome](http://127.0.0.1:8010/), probar el permiso de cámara y revisar el encuadre.
3. Ubicar la lámina «Dos resultados registrados en modo real» en el anexo del PowerPoint.

## Árbol de decisión

| Síntoma en vivo | Acción inmediata | Si no se resuelve en ~15 s |
| --- | --- | --- |
| La cámara no activa | Revisar permiso del navegador y reintentar | Mostrar las capturas previas del anexo |
| Respuesta `retry` repetida | Mejorar encuadre (manos visibles), repetir | Mostrar un `retry` como ejemplo de robustez y continuar |
| Error 503 | Verificar `check_ready.py` en una terminal | Reiniciar contenedor; mientras tanto, usar respaldo |
| Error 429 | Esperar (hay inferencia activa) | Reintentar una vez; si persiste, respaldo |
| Error 504 | El trabajo superó el plazo | Reiniciar contenedor; usar respaldo |

## Reinicio rápido del servicio

```bash
docker restart lsc-live-demo
python deployment/check_ready.py --url http://127.0.0.1:8010
```

## Narración del respaldo

Si se usa el anexo, indiquen que muestra capturas previas. «Hola» se obtuvo al
reproducir una secuencia del corpus en el navegador. La solicitud de repetir
provino de una entrada de prueba sin manos visibles.

## Qué no hacer

- No cambiar a modo simulado para “arreglar” la demo: el modo real debe ser
  visible.
- No ajustar umbrales ni capturas para forzar una sugerencia.
- No afirmar métricas que no provengan de `reports/app/`.
