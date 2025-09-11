# 🐛 Sistema de Detección de Plagas con YOLOv8
## 🐛 Pest Detection System with YOLOv8

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1-red.svg)](https://pytorch.org)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-8.1.26-green.svg)](https://github.com/ultralytics/ultralytics)
[![CUDA](https://img.shields.io/badge/CUDA-12.1-yellow.svg)](https://developer.nvidia.com/cuda-toolkit)
[![Flask](https://img.shields.io/badge/Flask-3.1.2-lightgrey.svg)](https://flask.palletsprojects.com)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.12.0-orange.svg)](https://opencv.org)
[![License](https://img.shields.io/badge/License-MIT-purple.svg)](LICENSE)

> **Sistema de detección de plagas agrícolas en tiempo real usando YOLOv8**
> **Real-time agricultural pest detection system using YOLOv8**

## ✨ Características Principales / Key Features

- 🎯 **Detección en tiempo real** de 10 tipos de plagas agrícolas
- 🧠 **Modelo YOLOv8** optimizado para precisión y velocidad
- 🌐 **Aplicación web** moderna con interfaz intuitiva
- 📚 **Documentación educativa** completa sobre YOLO y deep learning
- 🔧 **Fácil configuración** con instrucciones paso a paso
- 📊 **Métricas detalladas** de rendimiento y evaluación
- 🌍 **Bilingüe** (Español/Inglés) para alcance global

**- 🎯 Real-time detection of 10 types of agricultural pests**
**- 🧠 YOLOv8 model optimized for accuracy and speed**
**- 🌐 Modern web application with intuitive interface**
**- 📚 Complete educational documentation about YOLO and deep learning**
**- 🔧 Easy setup with step-by-step instructions**
**- 📊 Detailed performance and evaluation metrics**
**- 🌍 Bilingual (Spanish/English) for global reach**

## 🚀 Inicio Rápido / Quick Start

### ⚡ Para Principiantes - 3 Pasos Simples / For Beginners - 3 Simple Steps

**¡Solo necesitas seguir estos 3 pasos para tener el sistema funcionando! / You only need to follow these 3 steps to get the system running!**

---

### 📥 Paso 1: Descargar el Dataset / Step 1: Download Dataset

**⚠️ IMPORTANTE: El dataset NO está incluido en este repositorio / IMPORTANT: Dataset is NOT included in this repository**

1. **Abre tu navegador** y ve a: https://universe.roboflow.com/aryan-serasinghe-mwhtn/pest-dc2xk/dataset/3
2. **Haz clic en "Download"** para descargar el archivo ZIP
3. **Extrae el contenido** del ZIP en la carpeta `dataset/` del proyecto
4. **Verifica** que tienes estas carpetas:
   ```
   dataset/
   ├── train/
   │   ├── images/
   │   └── labels/
   ├── valid/
   │   ├── images/
   │   └── labels/
   └── test/
       ├── images/
       └── labels/
   ```

---

### 🔧 Paso 2: Instalar Dependencias / Step 2: Install Dependencies

**Abre la terminal/consola en la carpeta del proyecto / Open terminal/console in the project folder**

#### En Windows:
```cmd
# Crear entorno virtual / Create virtual environment
python -m venv pest_detection_env

# Activar entorno virtual / Activate virtual environment
pest_detection_env\Scripts\activate

# Instalar dependencias / Install dependencies
pip install -r requirements.txt
```

#### En Linux/Mac:
```bash
# Crear entorno virtual / Create virtual environment
python3 -m venv pest_detection_env

# Activar entorno virtual / Activate virtual environment
source pest_detection_env/bin/activate

# Instalar dependencias / Install dependencies
pip install -r requirements.txt
```

**⏱️ Tiempo estimado: 5-10 minutos / Estimated time: 5-10 minutes**

#### Verificar Instalación / Verify Installation

```bash
# Verificar que todo esté correctamente instalado / Check that everything is correctly installed
python verificar_instalacion.py
```

Este script verificará:
- ✅ Versiones de Python y paquetes
- ✅ Disponibilidad de CUDA/GPU
- ✅ Cámara funcionando
- ✅ Archivos del proyecto presentes
- ✅ Modelo entrenado (si existe)

---

### 🚀 Paso 3: Ejecutar la Aplicación / Step 3: Run Application

#### Opción A: Aplicación Web (Recomendada) / Option A: Web Application (Recommended)

```bash
# Asegúrate de que el entorno virtual esté activado / Make sure virtual environment is activated
# Windows: pest_detection_env\Scripts\activate
# Linux/Mac: source pest_detection_env/bin/activate

# Entrenar el modelo (solo la primera vez) / Train model (first time only)
python train_pest_detection.py

# Ejecutar aplicación web / Run web application
python web_app.py
```

**¡Listo! / Done!** 
- Abre tu navegador en: **http://localhost:5000**
- Haz clic en **"Iniciar"** para comenzar la detección
- Ajusta la cámara y el umbral de confianza según necesites

#### Opción B: Script de Consola / Option B: Console Script

```bash
# Detección rápida en consola / Fast console detection
python realtime_fast.py
```

**Controles:**
- `q` - Salir / Exit
- `s` - Guardar imagen / Save image
- `+` - Aumentar confianza / Increase confidence
- `-` - Disminuir confianza / Decrease confidence

---

### 🎯 ¿Qué Esperar? / What to Expect?

**Primera vez / First time:**
- El entrenamiento tomará 30-60 minutos dependiendo de tu hardware
- Verás el progreso en la consola con métricas de entrenamiento
- Al final tendrás un modelo entrenado en `runs/train/pest_detection_yolov88/weights/best.pt`

**Uso normal / Normal use:**
- La aplicación web se abre en tu navegador
- La cámara se activa automáticamente
- Las detecciones aparecen en tiempo real con rectángulos de colores
- Puedes ajustar la sensibilidad y cambiar de cámara

---

### 🆘 ¿Problemas? / Problems?

**❌ Error: "No se pudo abrir la cámara" / Error: "Could not open camera"**
- Prueba cambiar la cámara en la aplicación web (Cámara 0, 1, 2)
- Verifica que tu cámara no esté siendo usada por otra aplicación

**❌ Error: "Modelo no encontrado" / Error: "Model not found"**
- Ejecuta primero: `python train_pest_detection.py`
- Espera a que termine el entrenamiento

**❌ Error: "Dataset no encontrado" / Error: "Dataset not found"**
- Verifica que descargaste el dataset de Roboflow
- Asegúrate de que las carpetas están en la ubicación correcta

**❌ Error de dependencias / Dependencies error**
- Asegúrate de que Python 3.8+ está instalado
- Reinstala las dependencias: `pip install -r requirements.txt --force-reinstall`

## 📋 Requisitos del Sistema / System Requirements

### 🖥️ Hardware Mínimo / Minimum Hardware

- **Python**: 3.8 o superior (probado con 3.9+) / 3.8 or higher (tested with 3.9+)
- **RAM**: Mínimo 8GB, recomendado 16GB / Minimum 8GB, recommended 16GB
- **GPU**: NVIDIA con CUDA 12.1 (opcional pero recomendado) / NVIDIA with CUDA 12.1 (optional but recommended)
- **Cámara**: Webcam para detección en tiempo real / Webcam for real-time detection
- **Espacio**: ~2GB para dependencias + dataset / ~2GB for dependencies + dataset

### 📦 Versiones Probadas / Tested Versions

| Paquete / Package | Versión / Version | Notas / Notes |
|------------------|------------------|---------------|
| **PyTorch** | 2.5.1+cu121 | Con soporte CUDA / With CUDA support |
| **YOLOv8** | 8.1.26 | Última versión estable / Latest stable |
| **OpenCV** | 4.12.0.88 | Procesamiento de imágenes / Image processing |
| **Flask** | 3.1.2 | Framework web / Web framework |
| **NumPy** | 2.0.2 | Computación numérica / Numerical computing |
| **Pandas** | 2.3.2 | Análisis de datos / Data analysis |
| **Matplotlib** | 3.9.4 | Visualización / Visualization |

### ⚡ Rendimiento Esperado / Expected Performance

| Configuración / Setup | FPS | Tiempo de Entrenamiento / Training Time |
|----------------------|-----|----------------------------------------|
| **GPU NVIDIA RTX 3080+** | 25-30 | 30-45 minutos / minutes |
| **GPU NVIDIA GTX 1660+** | 15-20 | 45-60 minutos / minutes |
| **CPU Intel i7/AMD Ryzen 7** | 5-10 | 2-3 horas / hours |
| **CPU Intel i5/AMD Ryzen 5** | 3-8 | 3-4 horas / hours |

## 🌐 Aplicación Web / Web Application

### 🎯 Características Principales / Main Features

- 🎥 **Stream de video en tiempo real** con detecciones superpuestas
- 📊 **Dashboard interactivo** con estadísticas en vivo
- ⚙️ **Controles en tiempo real** para ajustar confianza y cámara
- 📈 **Gráficos dinámicos** de detecciones por clase
- 📱 **Interfaz responsive** que funciona en móviles y tablets
- 🔄 **Actualizaciones automáticas** de datos y estadísticas
- 🖼️ **Imágenes de ejemplo** de cada tipo de plaga
- 🎨 **Interfaz moderna** con efectos visuales atractivos

### 🚀 Cómo Ejecutar / How to Run

```bash
# 1. Activar entorno virtual / Activate virtual environment
pest_detection_env\Scripts\activate  # Windows
# source pest_detection_env/bin/activate  # Linux/Mac

# 2. Ejecutar aplicación web / Run web application
python web_app.py
```

**🌐 Acceso a la aplicación / Application access:**
- **URL local**: http://localhost:5000
- **URL de red**: http://[tu-ip]:5000 (para acceso desde otros dispositivos)

### 🎮 Controles de la Aplicación / Application Controls

| Control | Función / Function |
|---------|-------------------|
| **▶️ Iniciar** | Comienza la detección en tiempo real / Start real-time detection |
| **⏹️ Detener** | Para la detección / Stop detection |
| **🎚️ Umbral de Confianza** | Ajusta la sensibilidad (0.1 - 0.9) / Adjust sensitivity |
| **📹 Cámara** | Selecciona la cámara a usar / Select camera to use |
| **🖼️ Pantalla Completa** | Modo pantalla completa para el video / Fullscreen mode |

### 📊 Información en Tiempo Real / Real-Time Information

- **FPS**: Frames por segundo actuales
- **Detecciones**: Número total de plagas detectadas
- **Estadísticas por clase**: Gráfico circular con distribución de plagas
- **Detecciones recientes**: Lista de las últimas detecciones con confianza
- **Imágenes de ejemplo**: Galería visual de cada tipo de plaga

## 💻 Scripts de Detección / Detection Scripts

### 🚀 Scripts Disponibles / Available Scripts

#### 1. 🌐 Aplicación Web (Recomendada) / Web Application (Recommended)

```bash
python web_app.py
```

**✅ Ventajas / Advantages:**
- Interfaz gráfica moderna y fácil de usar
- Controles intuitivos con sliders y botones
- Estadísticas en tiempo real con gráficos
- Imágenes de ejemplo de cada plaga
- Funciona en cualquier navegador

#### 2. ⚡ Detección Rápida en Consola / Fast Console Detection

```bash
python realtime_fast.py
```

**✅ Ventajas / Advantages:**
- ⚡ **Optimizado para velocidad** (15+ FPS)
- 🎯 **Detección precisa** con 10 clases de plagas
- 💻 **Uso directo desde terminal**
- ⌨️ **Controles de teclado**:
  - `q` - Salir / Exit
  - `s` - Guardar frame / Save frame
  - `+` - Aumentar confianza / Increase confidence
  - `-` - Disminuir confianza / Decrease confidence

#### 3. 🧠 Entrenamiento del Modelo / Model Training

```bash
python train_pest_detection.py
```

**⚙️ Configuración / Configuration:**
- **Épocas**: 100 (ajustable)
- **Tamaño de imagen**: 640x640 píxeles
- **Batch size**: 16 (ajustable según tu GPU)
- **Dispositivo**: GPU automática (CPU si no hay GPU)
- **Tiempo estimado**: 30-60 minutos

**📊 Métricas de entrenamiento / Training metrics:**
- Loss (pérdida)
- mAP (precisión promedio)
- Precision y Recall
- F1-Score

## 📊 Clases de Plagas Detectables / Detectable Pest Classes

1. **Army Worm** - Gusano cogollero
2. **Legume Blister Beetle** - Escarabajo ampolla de leguminosas
3. **Red Spider** - Araña roja
4. **Rice Gall Midge** - Mosquito de la agalla del arroz
5. **Rice Leaf Roller** - Enrollador de hojas de arroz
6. **Rice Leafhopper** - Saltahojas del arroz
7. **Rice Water Weevil** - Gorgojo acuático del arroz
8. **Wheat Phloeothrips** - Trips del trigo
9. **White Backed Plant Hopper** - Saltahojas de espalda blanca
10. **Yellow Rice Borer** - Barrenador amarillo del arroz

## ❓ Preguntas Frecuentes / FAQ

### 🎥 Cámara / Camera

**P: ¿Por qué no veo la cámara? / Q: Why can't I see the camera?**
- **R:** Prueba diferentes índices de cámara (0, 1, 2). La aplicación web usa la cámara 1 por defecto.
- **R:** Verifica que tu cámara no esté siendo usada por otra aplicación (Zoom, Teams, etc.)

**P: ¿Puedo usar mi propia cámara? / Q: Can I use my own camera?**
- **R:** Sí, la aplicación detecta automáticamente las cámaras disponibles. Cambia el índice en la configuración.

### 🎯 Precisión y Rendimiento / Accuracy and Performance

**P: ¿Cómo mejoro la precisión? / Q: How do I improve accuracy?**
- **R:** Ajusta el umbral de confianza en la aplicación web (0.5 es un buen punto de partida)
- **R:** Entrena el modelo con más datos o más épocas
- **R:** Mejora la iluminación y calidad de la imagen

**P: ¿El modelo funciona sin GPU? / Q: Does the model work without GPU?**
- **R:** Sí, pero será más lento (5-10 FPS vs 15+ FPS con GPU)
- **R:** Se recomienda usar GPU para mejor rendimiento

**P: ¿Por qué va lento? / Q: Why is it slow?**
- **R:** Sin GPU: Usa CPU, será más lento
- **R:** Resolución alta: Reduce la resolución en la configuración
- **R:** Otros procesos: Cierra aplicaciones que usen la GPU

### 📊 Datos y Entrenamiento / Data and Training

**P: ¿Puedo usar mi propio dataset? / Q: Can I use my own dataset?**
- **R:** Sí, pero necesitas anotar las imágenes en formato YOLO
- **R:** Modifica el archivo `dataset/data.yaml` con tus rutas

**P: ¿Cuánto tiempo toma el entrenamiento? / Q: How long does training take?**
- **R:** Con GPU: 30-60 minutos
- **R:** Sin GPU: 2-4 horas
- **R:** Depende del número de épocas y tamaño del dataset

### 🐛 Problemas Comunes / Common Issues

**P: Error "ModuleNotFoundError" / Q: Error "ModuleNotFoundError"**
- **R:** Activa el entorno virtual: `pest_detection_env\Scripts\activate`
- **R:** Instala dependencias: `pip install -r requirements.txt`

**P: Error "Dataset not found" / Q: Error "Dataset not found"**
- **R:** Descarga el dataset de Roboflow
- **R:** Verifica que las carpetas están en la ubicación correcta

**P: La aplicación web no se abre / Q: Web app doesn't open**
- **R:** Verifica que el puerto 5000 no esté en uso
- **R:** Prueba con otro puerto: `app.run(port=5001)`

## 🤝 Contribuciones / Contributing

Las contribuciones son bienvenidas! Por favor:

1. Fork el proyecto
2. Crea una rama para tu feature (`git checkout -b feature/AmazingFeature`)
3. Commit tus cambios (`git commit -m 'Add some AmazingFeature'`)
4. Push a la rama (`git push origin feature/AmazingFeature`)
5. Abre un Pull Request

## 📄 Licencia / License

Este proyecto está bajo la Licencia MIT. Ver el archivo `LICENSE` para más detalles.

## 👨‍💻 Autor / Author

**Asistente AI** - *Desarrollo inicial* / *Initial development*

## 🙏 Agradecimientos / Acknowledgments

- [Ultralytics](https://github.com/ultralytics/ultralytics) por YOLOv8
- [Roboflow](https://roboflow.com) por el dataset de plagas
- [OpenCV](https://opencv.org) por el procesamiento de imágenes
- [Flask](https://flask.palletsprojects.com) por el framework web

---

**¡Gracias por usar nuestro sistema de detección de plagas! / Thanks for using our pest detection system!** 🐛🌱