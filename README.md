# Face AI - Reconocimiento Facial Multihilo e Interacción por Gestos

Face AI es una aplicación de escritorio interactiva en Python que combina reconocimiento facial de alta fidelidad con control gestual en tiempo real. 

El sistema ejecuta dos pipelines independientes de visión computacional optimizados para rendimiento:
1. **Pipeline de Rostros (Asíncrono)**: Detección, alineación, extracción de embeddings faciales y estimación de edad/sexo mediante **InsightFace** (ArcFace).
2. **Pipeline de Gestos (Síncrono)**: Procesamiento en tiempo real de landmarks de la mano con **MediaPipe Hands** para habilitar mini-aplicaciones interactivas (Air Painter y juego Rock-Paper-Scissors).

> [!TIP]
> La inferencia de modelos pesados de IA se realiza en un hilo de ejecución secundario (`inference_worker`), lo que asegura que el flujo de video y el procesamiento de manos mantengan una tasa de FPS fluida y sin lag.

---

## ⚡ Instalación Rápida

### Requisitos Previos

- **Python 3.8 o superior** (se recomienda Python 3.9 o 3.10 para asegurar compatibilidad de `mediapipe` e `insightface`).
- **Cámara web** conectada al sistema.
- Compilador de C++ / Xcode Command Line Tools (necesarios para que `pip` pueda compilar las dependencias nativas de `insightface` y `onnxruntime` si no hay wheels disponibles).
  - *En macOS*: `xcode-select --install`
  - *En Windows*: Visual Studio Build Tools con soporte C++.
  - *En Linux (Ubuntu/Debian)*: `sudo apt install build-essential python3-dev`

### Pasos de Instalación

1. **Clonar el proyecto** y posicionarse en el directorio raíz:
   ```bash
   cd Face_ai
   ```

2. **Crear y activar un entorno virtual**:
   ```bash
   # En macOS / Linux:
   python3 -m venv venv
   source venv/bin/activate

   # En Windows:
   python -m venv venv
   venv\Scripts\activate
   ```

3. **Instalar dependencias**:
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **Ejecutar la aplicación**:
   ```bash
   python main.py
   ```

> [!NOTE]
> En la primera ejecución, la aplicación descargará de forma automática el modelo de rostros (`buffalo_l` de InsightFace, ~350 MB) y el modelo de gestos (`hand_landmarker.task` de MediaPipe, ~8 MB).

---

## 🛠️ Cómo Funciona

El proyecto está diseñado bajo una arquitectura de hilos y responsabilidades desacopladas para optimizar el rendimiento:

```mermaid
graph TD
    Cam[Cámara Web] -->|Frames BGR| Flip[Giro Espejo / cv2.flip]
    Flip -->|Frame Principal| MainThread[Hilo Principal]
    Flip -->|Frame Compartido| InfState[InferenceState / Compartido]
    
    subgraph Hilo Principal
        MainThread -->|MediaPipe| Hands[MediaPipe Hands Engine]
        Hands -->|Landmarks| Gestures[Clasificador de Gestos]
        Gestures -->|Painter / Juego| UI[Renderizado de Overlays / HUD]
    end
    
    subgraph Hilo de Inferencia
        InfState -->|Recupera Frame| InfWorker[Inference Worker]
        InfWorker -->|FaceAnalysis| InsightFace[InsightFace Engine]
        InsightFace -->|Bboxes + Embeddings| Recognizer[Reconocedor de Rostros]
        Recognizer -->|Similitud Coseno| DB[(Base de Datos Embeddings.db)]
        Recognizer -->|Resultados| InfState
    end
    
    UI -->|Renderiza Face Box| Output[Pantalla / cv2.imshow]
    InfState -->|Provee Resultados| UI
```

### Componentes Clave

- **Base de Datos de Rostros Híbrida (`embeddings/`)**:
  - **SQLite (`embeddings.db`)**: Guarda metadatos de las personas registradas (nombre, cantidad de capturas, marcas de tiempo).
  - **Archivos Numpy (`.npy`)**: Almacena vectores multidimensionales (`[N, 512]`) de los rostros. Esto permite registrar hasta 10 embeddings por persona (capturados en diferentes ángulos/luces) mejorando drásticamente la precisión.
- **Detector de Gestos**: Clasifica la posición de la mano en gestos (`IDLE`, `PINCH`, `FIST`, `PALM`, `THUMB_UP`, etc.) permitiendo interactuar directamente con la interfaz dibujando en el aire o jugando.
- **Pintor Aéreo (Air Painter)**: Dibujá usando la punta del dedo índice. Podés cambiar el grosor y color del pincel haciendo un gesto de "pinch" en las paletas flotantes del HUD.
- **RPS Game (Piedra, Papel o Tijera)**: Jugá a Piedra, Papel o Tijera contra la inteligencia artificial, la cual tomará su decisión al azar cuando reconozca tu gesto.
- **Alertas de Intrusión**: Si se detecta un rostro clasificado como `UNKNOWN` por más de un tiempo de cooldown programable, se genera una alerta visual, se registra el evento y se almacena una captura del sospechoso en `logs/unknown/`.

---

## ⌨️ Controles en Pantalla

Durante la ejecución, podés interactuar utilizando las siguientes teclas sobre la ventana de la aplicación:

| Tecla | Acción | Descripción |
| :---: | :--- | :--- |
| **`R`** | **Registrar Persona** | Activa un flujo interactivo guiado para registrar a un nuevo usuario capturando múltiples poses. |
| **`D`** | **Eliminar Persona** | Activa la terminal de eliminación en pantalla. Escribí el nombre y presioná `ENTER` para confirmar o `ESC` para cancelar. |
| **`G`** | **Iniciar/Salir RPS** | Activa o detiene el juego de Piedra, Papel o Tijera contra la IA. |
| **`C`** | **Limpiar Lienzo** | Borra todos los trazos realizados con el pintor aéreo. |
| **`L`** | **Exportar Historial** | Exporta la base de datos de logs de eventos históricos a un archivo CSV en el directorio `logs/`. |
| **`ESC`** | **Salir** | Cierra la cámara y finaliza la aplicación de forma segura. |

---

## ⚙️ Configuración (`config.yaml`)

El comportamiento del sistema se puede personalizar editando el archivo `config.yaml`. Algunos parámetros destacados son:

- `model`: Modelo de detección y reconocimiento facial (`buffalo_l` recomendado para precisión, `buffalo_m` para balance y `buffalo_s` para procesadores de bajos recursos).
- `recognition.threshold`: Umbral de similitud coseno para clasificar a una persona como conocida (por defecto `0.50`).
- `camera.source`: Índice de la cámara o URL de streaming (soporta streams de ESP32-CAM).
- `hands.max_hands`: Número máximo de manos a trackear en simultáneo.
- `alerts.save_unknown_screenshot`: Define si se guardan las fotos de las personas desconocidas que activan la alarma.
