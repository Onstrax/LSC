# Guion de demostración · Módulo de aplicación (Juan)

Exposición grupal el 2 de diciembre de 2026 a las 17:30. El [PowerPoint](sustentacion-lsc-fase2.pptx)
distribuye **12 minutos de exposición** entre los tres integrantes, seguidos de
cinco minutos de preguntas. El equipo sube el PPT al Padlet antes de exponer.

> Comprueben que el servicio está en **modo real** antes de presentar. Si usan
> las capturas del anexo, identifíquenlas como registros previos.

## Estructura de la sustentación

| Tiempo | Expositor | Contenido |
| --- | --- | --- |
| 0:00–3:30 | Daniel Felipe Ortiz Vallejo | Problema, datos y preprocesamiento |
| 3:30–7:20 | Daniel Alejandro Acosta Avila | Modelos, robustez y resultados del corpus |
| 7:20–8:10 | Juan Esteban Álvarez García | Arquitectura local e interfaz |
| 8:10–11:30 | Juan Esteban Álvarez García | Demo en vivo. Consultar «Hola», capturar una seña, confirmar o corregir y provocar una repetición al sacar las manos del encuadre |
| 11:30–12:00 | Juan Esteban Álvarez García | Conclusiones y evaluación externa pendiente |

## Puntos a enfatizar

- La sugerencia **no** es una verificación de significado; el vocabulario está
  limitado a diez señas.
- El sistema separa sugerencia y corrección; no reentrena con el historial.
- La meta de latencia se refiere al tiempo desde el fin de la captura hasta el
  texto visible. La medición integral y el piloto formal siguen pendientes.

## Lista de verificación previa (equipo de exposición)

- [ ] Paquete v2 y archivos `.task` montados en solo lectura.
- [ ] `python deployment/check_ready.py --url http://127.0.0.1:8010` devuelve LISTO en modo real.
- [ ] Cámara probada en Chrome en [la demo local](http://127.0.0.1:8010/).
- [ ] Sin dependencia de Internet para la inferencia.
- [ ] Lámina «Dos resultados registrados en modo real» lista como respaldo.
- [ ] PPT subido al Padlet.

## Preguntas probables y respuestas breves

- **¿Reconoce cualquier seña?** No; solo las diez de LSC70W. Fuera de ese
  conjunto, la sugerencia no es fiable.
- **¿Guarda las imágenes?** No en operación ordinaria; se procesan de forma
  temporal.
- **¿Funciona con nuevos usuarios?** La prueba interna separó a las personas
  por conjunto. La exactitud etiquetada con webcam y usuarios externos queda por medir.
