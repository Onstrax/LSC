# LSC · Reconocimiento de señas colombianas con cámara web

Aplicación web local que reconoce una seña aislada de la **Lengua de Señas Colombiana (LSC)** y sugiere una etiqueta en español. La interfaz incluye una referencia animada por seña, guía la captura y permite confirmar, corregir o repetir el intento.

**Vocabulario:** Hola, Buenos, Días, Tardes, Noches, Yo, Nombre, Años, Gustar y Licor.

[Artículo final (PDF)](docs/article/articulo-final-lsc.pdf) · [Presentación (PDF)](docs/presentation/sustentacion-lsc-fase2.pdf) · [PowerPoint](docs/presentation/sustentacion-lsc-fase2.pptx)

## 1. Ejecutar la aplicación con reconocimiento real

**Necesitas** Git, Docker en ejecución con Docker Compose, Chrome o Chromium y una cámara. Docker instala las dependencias de la app dentro del contenedor.

```bash
git clone https://github.com/Onstrax/LSC.git
cd LSC
```

1. Descomprime el **paquete v2 entregado por el equipo** en `artifacts_v2/`, en la raíz del repositorio. Git excluye los pesos y los archivos `.task`. Si solo tienes el código, consulta [cómo generar el paquete](#generar-el-paquete-v2-desde-cero).

   ```text
   artifacts_v2/
   ├── model.keras
   ├── labels.json
   ├── feature_spec.json
   ├── preprocessing.json
   ├── thresholds.json
   ├── model_card.md
   ├── manifest.json
   ├── hand_landmarker.task
   └── pose_landmarker.task
   ```

2. Arranca el servicio desde la raíz. El modo predeterminado es `real`.

   ```bash
   docker compose -f deployment/compose.yaml up --build -d
   docker compose -f deployment/compose.yaml ps
   ```

3. Abre [el estado del servicio](http://127.0.0.1:8000/api/v1/health). Cuando veas `"ready": true` y `"mode": "real"`, entra a **[la aplicación](http://127.0.0.1:8000/)**. La primera construcción descarga dependencias y el modelo tarda unos segundos en cargar.

### Hacer un intento

1. Elige una seña del panel izquierdo y reproduce su referencia si la necesitas.
2. Pulsa **Activar cámara**, concede permiso y encuadra tu rostro, hombros y manos.
3. Pulsa **Capturar seña** y haz una sola seña al aparecer **¡Ya!**. Confirma o corrige la sugerencia. Si la interfaz pide repetir, sigue el mensaje en pantalla.

Para detener la aplicación, ejecuta `docker compose -f deployment/compose.yaml down`.

### Si hay un problema

| Síntoma | Qué revisar |
| --- | --- |
| El estado devuelve `503` | Revisa que los nueve archivos estén directamente en `artifacts_v2/` y provengan del mismo paquete. Consulta el campo de diagnóstico o usa `docker compose -f deployment/compose.yaml logs --tail=50 lsc-app`. |
| El puerto `8000` está ocupado | Arranca en otro puerto con `docker compose -f deployment/compose.yaml run --build --rm -p 127.0.0.1:8010:8000 lsc-app` y abre [127.0.0.1:8010](http://127.0.0.1:8010/). El servicio queda en primer plano. |
| Chrome no activa la cámara | Abre la URL local, permite el acceso a la cámara y cierra otras aplicaciones que la estén usando. |

## 2. Probar la interfaz con respuestas simuladas

Si quieres explorar el flujo mientras consigues el paquete v2, detén el servicio anterior y arranca explícitamente en modo de prueba.

```bash
docker compose -f deployment/compose.yaml down
docker compose -f deployment/compose.yaml run --build --rm --service-ports -e LSC_MODE=mock lsc-app
```

Abre [127.0.0.1:8000](http://127.0.0.1:8000/). El aviso **Modo de prueba · respuestas simuladas** identifica las respuestas de este modo. Pulsa `Ctrl+C` para salir.

## Generar el paquete v2 desde cero

Si solo tienes el repositorio, puedes reconstruir la configuración de la demo. Necesitas Python 3.11, acceso a Internet para descargar las dependencias y el corpus, y tiempo para extraer características y entrenar. Descarga [LSC70 v2 en Mendeley Data](https://data.mendeley.com/datasets/9ssyn8tff5/2), descomprime el archivo y ubica la carpeta `LSC70W` que contiene las carpetas `Per01`, `Per02`, etc.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r deployment/requirements-lock-py311.txt
python -m src.lsc_models prepare-data --raw-dir "/ruta/a/LSC70W"
python -m src.lsc_models run-all --config configs/train/experiments_v2.yaml --out artifacts/training-v2 --only bilstm_robust__seed17
python -m src.lsc_models export-artifacts --reports artifacts/training-v2 --run bilstm_robust__seed17 --out artifacts_v2
```

En Windows, crea el entorno con `py -3.11 -m venv .venv` y actívalo con `.venv\Scripts\Activate.ps1` desde PowerShell. El lock corresponde al entorno de referencia de Linux. Para instalar las dependencias de entrenamiento en Windows, usa `python -m pip install -e ".[features,train]"` y continúa desde `prepare-data`. Consulta la [guía de compatibilidad](docs/models/compat.md) si hay problemas con la instalación.

La preparación descarga los `.task` de MediaPipe y verifica su procedencia. La exportación reúne los archivos listados arriba. Vuelve al [arranque en modo real](#1-ejecutar-la-aplicación-con-reconocimiento-real). La reconstrucción genera una versión local de los pesos y su umbral. Los resultados publicados corresponden a las ejecuciones archivadas en [`reports/models_v2/`](reports/models_v2/).

## Código y documentación

| Componente | Rutas y recursos |
| --- | --- |
| Interfaz, API y contenedor | [`app/`](app/), [`api/`](api/), [`deployment/`](deployment/), [guía de usuario](docs/app/user-guide.md) |
| Datos, características y contrato | [`src/lsc_data/`](src/lsc_data/), [`src/lsc_features/`](src/lsc_features/), [`contracts/`](contracts/), [contrato HTTP](docs/app/http-contract.md) |
| Entrenamiento y predicción | [`src/lsc_models/`](src/lsc_models/), [`src/lsc_inference/`](src/lsc_inference/), [modelo v2](docs/models/v2_robusto.md) |
| Pruebas y evidencias | [`tests/`](tests/), [`reports/`](reports/), [guion de la sustentación](docs/presentation/guion.md) |

**Equipo:** Juan Esteban Álvarez García, Daniel Felipe Ortiz Vallejo y Daniel Alejandro Acosta Avila. La distribución de responsabilidades está en [AGENTS.md](AGENTS.md).

El corpus LSC70W se distribuye bajo CC BY 4.0. Las imágenes del corpus y los registros de consentimiento se mantienen fuera del repositorio. Las [referencias visuales](app/assets/signs/README.md) son animaciones atribuidas a partir de puntos de movimiento de secuencias etiquetadas.
