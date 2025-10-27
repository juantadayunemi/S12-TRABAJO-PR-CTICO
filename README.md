# Traffic Tracker y Contador de Vehículos

Herramienta para detección, seguimiento y conteo de vehículos (car, bus, truck) en video usando YOLOv8, Ultralytics y ByteTrack.

## Requisitos
- Python 3.10+ (recomendado)
- GPU NVIDIA (opcional, recomendado)
- Dependencias: ver `requirements.txt`

## Instalación de dependencias
```powershell
pip install -r requirements.txt
```

## Configuración de la variable de entorno (Windows PowerShell)
Si tienes varias versiones de Python y quieres forzar Python 3.10, agrega al inicio de tu terminal:
```powershell
$env:PATH = "C:\Users\juan taday\AppData\Local\Programs\Python\Python310;" + $env:PATH
```

## Configuración de la variable de entorno (Linux/Mac bash)
```bash
export PATH="/ruta/a/python310/bin:$PATH"0
```

## Uso básico
1. Coloca tu modelo YOLOv8n en `models/yolov8n.pt`.
2. Coloca tus videos en `media/videos/`.
3. Ejecuta el script de conteo:
   ```powershell
   python contador_vehiculos.py
   ```
4. Ajusta la ruta del video y la línea de conteo (`lineY`) en el script según tu caso.

## Resultados
- El video se mostrará con bounding boxes, IDs, línea de conteo y contadores por clase y dirección.
- El procesamiento es en tiempo real y usa GPU si está disponible.

## Notas
- Si tienes problemas con `cvzone`, asegúrate de instalar la última versión.
- Si usas otro entorno, asegúrate de activar el entorno virtual antes de instalar dependencias y ejecutar los scripts.
# Traffic Tracker

Herramienta simple para seguimiento y conteo de vehículos en videos usando YOLOv8 y ByteTrack.

## Requisitos
- Python 3.8+
- GPU NVIDIA (opcional, recomendado)
- Dependencias: ver `requirements.txt`

## Uso
1. Instala dependencias:
   ```powershell
   pip install -r requirements.txt
   ```
2. Ejecuta el script:
   ```powershell
   python traffic_tracker.py
   ```
3. Selecciona un video desde la carpeta `media/videos/`.
4. El resultado estará en la carpeta `outputs/` (video anotado y CSV con tracks).

## Notas
- El modelo YOLOv8n debe estar en `models/yolov8n.pt`.
- Si tienes GPU y drivers CUDA, Ultralytics lo usará automáticamente.
