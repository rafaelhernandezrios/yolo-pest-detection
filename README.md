# 🐛 Sistema de Detección de Plagas con YOLOv8
## 🐛 Pest Detection System with YOLOv8

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red.svg)](https://pytorch.org)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-8.1.26-green.svg)](https://github.com/ultralytics/ultralytics)
[![CUDA](https://img.shields.io/badge/CUDA-11.0%2B-yellow.svg)](https://developer.nvidia.com/cuda-toolkit)
[![License](https://img.shields.io/badge/License-MIT-purple.svg)](LICENSE)

> **Sistema de detección de plagas agrícolas en tiempo real usando YOLOv8**  
> **Real-time agricultural pest detection system using YOLOv8**

## ✨ Características Principales / Key Features

- 🎯 **Detección en tiempo real** de 10 tipos de plagas agrícolas
- 🧠 **Modelo YOLOv8** optimizado para precisión y velocidad
- 📚 **Documentación educativa** completa sobre YOLO y deep learning
- 🔧 **Fácil configuración** con instrucciones paso a paso
- 📊 **Métricas detalladas** de rendimiento y evaluación
- 🌍 **Bilingüe** (Español/Inglés) para alcance global

**- 🎯 Real-time detection of 10 types of agricultural pests**
**- 🧠 YOLOv8 model optimized for accuracy and speed**
**- 📚 Complete educational documentation about YOLO and deep learning**
**- 🔧 Easy setup with step-by-step instructions**
**- 📊 Detailed performance and evaluation metrics**
**- 🌍 Bilingual (Spanish/English) for global reach**

## 📋 Tabla de Contenidos / Table of Contents
- [Descripción del Proyecto / Project Description](#descripción-del-proyecto--project-description)
- [¿Qué es YOLO? / What is YOLO?](#qué-es-yolo--what-is-yolo)
- [Teoría del Entrenamiento / Training Theory](#teoría-del-entrenamiento--training-theory)
- [Estructura del Dataset / Dataset Structure](#estructura-del-dataset--dataset-structure)
- [Instalación y Configuración / Installation and Setup](#instalación-y-configuración--installation-and-setup)
- [Cómo Ejecutar el Proyecto / How to Run the Project](#cómo-ejecutar-el-proyecto--how-to-run-the-project)
- [Explicación del Código / Code Explanation](#explicación-del-código--code-explanation)
- [Resultados y Métricas / Results and Metrics](#resultados-y-métricas--results-and-metrics)
- [Preguntas Frecuentes / FAQ](#preguntas-frecuentes--faq)

---

## 📖 Descripción del Proyecto / Project Description

Este proyecto implementa un sistema de detección de plagas agrícolas utilizando **YOLOv8** (You Only Look Once version 8), una red neuronal convolucional de última generación para detección de objetos en tiempo real.

**This project implements an agricultural pest detection system using YOLOv8 (You Only Look Once version 8), a state-of-the-art convolutional neural network for real-time object detection.**

### 🎯 Objetivos / Objectives
- Detectar y clasificar 10 tipos diferentes de plagas agrícolas
- Proporcionar un sistema de detección en tiempo real
- Educar sobre el funcionamiento de YOLO y el entrenamiento de redes neuronales

**- Detect and classify 10 different types of agricultural pests**
**- Provide a real-time detection system**
**- Educate about YOLO functionality and neural network training**

### 🐛 Clases de Plagas Detectadas / Detected Pest Classes
1. **Army Worm** - Gusano soldado
2. **Legume Blister Beetle** - Escarabajo ampolla de leguminosas
3. **Red Spider** - Araña roja
4. **Rice Gall Midge** - Mosquito de la agalla del arroz
5. **Rice Leaf Roller** - Enrollador de hojas de arroz
6. **Rice Leafhopper** - Saltahojas del arroz
7. **Rice Water Weevil** - Gorgojo acuático del arroz
8. **Wheat Phloeothrips** - Trips del trigo
9. **White Backed Plant Hopper** - Saltahojas de espalda blanca
10. **Yellow Rice Borer** - Barrenador amarillo del arroz

---

## 🤁E¿Qué es YOLO? / What is YOLO?

### 🔬 Conceptos Fundamentales / Fundamental Concepts

**YOLO (You Only Look Once)** es un algoritmo de detección de objetos que revolucionó el campo de la visión por computadora al ser capaz de detectar múltiples objetos en una imagen en una sola pasada de la red neuronal.

**YOLO (You Only Look Once) is an object detection algorithm that revolutionized computer vision by being able to detect multiple objects in an image in a single pass through the neural network.**

#### 🧠 ¿Cómo Funciona YOLO? / How Does YOLO Work?

1. **División de la Imagen / Image Division**
   - La imagen se divide en una cuadrícula (grid) de celdas
   - Cada celda es responsable de detectar objetos cuyo centro cae dentro de ella
   - **The image is divided into a grid of cells**
   - **Each cell is responsible for detecting objects whose center falls within it**

2. **Predicción por Celda / Prediction per Cell**
   - Cada celda predice:
     - **Bounding Box**: Coordenadas (x, y, ancho, alto) del objeto
     - **Confidence Score**: Probabilidad de que haya un objeto
     - **Class Probabilities**: Probabilidades para cada clase
   - **Each cell predicts:**
     - **Bounding Box**: Object coordinates (x, y, width, height)
     - **Confidence Score**: Probability that there's an object
     - **Class Probabilities**: Probabilities for each class

3. **Procesamiento en Tiempo Real / Real-time Processing**
   - Una sola pasada por la red neuronal
   - Muy rápido comparado con métodos de dos etapas (R-CNN, Fast R-CNN)
   - **Single pass through the neural network**
   - **Very fast compared to two-stage methods (R-CNN, Fast R-CNN)**

#### 🏗�E�EArquitectura de YOLOv8 / YOLOv8 Architecture

```
Input Image (640x640x3)
        ↁE
   Backbone (CSPDarknet)
        ↁE
   Neck (PANet + FPN)
        ↁE
   Head (Detection Head)
        ↁE
Output: Bounding Boxes + Classes + Confidence
```

**Componentes principales / Main components:**
- **Backbone**: Extrae características de la imagen
- **Neck**: Combina características de diferentes escalas
- **Head**: Genera las predicciones finales

---

## 🎓 Teoría del Entrenamiento / Training Theory

### 📊 Proceso de Entrenamiento Paso a Paso / Step-by-Step Training Process

#### 1. **Preparación de Datos / Data Preparation**

**¿Qué necesitamos? / What do we need?**
- **Imágenes**: Fotografías de las plagas en diferentes condiciones
- **Etiquetas**: Archivos de texto con coordenadas y clases de cada plaga
- **Images**: Photographs of pests under different conditions**
- **Labels**: Text files with coordinates and classes of each pest**

**Formato de etiquetas YOLO / YOLO label format:**
```
class_id center_x center_y width height
```
- `class_id`: ID de la clase (0-9 para nuestras 10 plagas)
- `center_x, center_y`: Coordenadas del centro normalizadas (0-1)
- `width, height`: Ancho y alto normalizados (0-1)

#### 2. **División del Dataset / Dataset Split**

**¿Por qué dividimos los datos? / Why do we split the data?**

- **Conjunto de Entrenamiento (70%) / Training Set (70%)**
  - Se usa para enseñar al modelo
  - El modelo "aprende" de estas imágenes
  - **Used to teach the model**
  - **The model "learns" from these images**

- **Conjunto de Validación (20%) / Validation Set (20%)**
  - Se usa para evaluar el rendimiento durante el entrenamiento
  - Ayuda a detectar overfitting
  - **Used to evaluate performance during training**
  - **Helps detect overfitting**

- **Conjunto de Prueba (10%) / Test Set (10%)**
  - Se usa para evaluación final
  - Simula el rendimiento en el mundo real
  - **Used for final evaluation**
  - **Simulates real-world performance**

#### 3. **Función de Pérdida / Loss Function**

**¿Qué es la función de pérdida? / What is the loss function?**

La función de pérdida mide qué tan "mal" está prediciendo el modelo. Queremos minimizarla.

**The loss function measures how "bad" the model is predicting. We want to minimize it.**

**Componentes de la pérdida YOLO / YOLO loss components:**

1. **Box Loss (Pérdida de Caja)**
   - Mide qué tan bien predice las coordenadas del bounding box
   - **Measures how well it predicts bounding box coordinates**

2. **Classification Loss (Pérdida de Clasificación)**
   - Mide qué tan bien predice la clase del objeto
   - **Measures how well it predicts the object class**

3. **Objectness Loss (Pérdida de Objetividad)**
   - Mide qué tan confiado está el modelo de que hay un objeto
   - **Measures how confident the model is that there's an object**

#### 4. **Optimización / Optimization**

**¿Cómo mejora el modelo? / How does the model improve?**

1. **Forward Pass**: La imagen pasa por la red y genera predicciones
2. **Cálculo de Pérdida**: Se compara con las etiquetas reales
3. **Backpropagation**: Se calculan los gradientes
4. **Actualización de Pesos**: Los pesos se ajustan para reducir la pérdida

**1. Forward Pass: Image goes through the network and generates predictions**
**2. Loss Calculation: Compared with real labels**
**3. Backpropagation: Gradients are calculated**
**4. Weight Update: Weights are adjusted to reduce loss**

#### 5. **Métricas de Evaluación / Evaluation Metrics**

**¿Cómo sabemos si el modelo es bueno? / How do we know if the model is good?**

- **Precision**: De todas las predicciones positivas, ¿cuántas son correctas?
- **Recall**: De todos los objetos reales, ¿cuántos detectó?
- **mAP (mean Average Precision)**: Métrica principal para detección de objetos
- **Precision: Of all positive predictions, how many are correct?**
- **Recall: Of all real objects, how many did it detect?**
- **mAP (mean Average Precision): Main metric for object detection**

---

## 📁 Estructura del Dataset / Dataset Structure

### 📥 Descarga del Dataset / Dataset Download

**🔗 Enlace del Dataset / Dataset Link:**
https://universe.roboflow.com/aryan-serasinghe-mwhtn/pest-dc2xk/dataset/3

**📊 Información del Dataset / Dataset Information:**
- **Total de imágenes / Total images**: 1,003
- **Conjunto de entrenamiento / Training set**: 703 imágenes (70%)
- **Conjunto de validación / Validation set**: 201 imágenes (20%)
- **Conjunto de prueba / Test set**: 99 imágenes (10%)
- **Número de clases / Number of classes**: 10
- **Formato / Format**: YOLOv8

### 📂 Estructura de Archivos / File Structure

```
dataset/
├── data.yaml                 # Configuración del dataset
├── train/                    # Conjunto de entrenamiento (70%)
━E  ├── images/              # 703 imágenes de entrenamiento
━E  └── labels/              # 703 archivos de etiquetas
├── valid/                    # Conjunto de validación (20%)
━E  ├── images/              # 201 imágenes de validación
━E  └── labels/              # 201 archivos de etiquetas
└── test/                     # Conjunto de prueba (10%)
    ├── images/              # 99 imágenes de prueba
    └── labels/              # 99 archivos de etiquetas
```

### ⚠�E�ENota Importante / Important Note

**El dataset NO está incluido en el repositorio de GitHub debido a su tamaño (>100MB).**
**The dataset is NOT included in the GitHub repository due to its size (>100MB).**

**Debes descargarlo manualmente desde el enlace de Roboflow antes de ejecutar el proyecto.**
**You must download it manually from the Roboflow link before running the project.**

### 📝 Archivo data.yaml

```yaml
# Rutas a los conjuntos de datos
train: C:\Users\mirai\OneDrive\Documentos\Vicente-project\dataset\train\images
val: C:\Users\mirai\OneDrive\Documentos\Vicente-project\dataset\valid\images
test: C:\Users\mirai\OneDrive\Documentos\Vicente-project\dataset\test\images

# Número de clases
nc: 10

# Nombres de las clases
names: ['army worm', 'legume blister beetle', 'red spider', 'rice gall midge', 
        'rice leaf roller', 'rice leafhopper', 'rice water weevil', 
        'wheat phloeothrips', 'white backed plant hopper', 'yellow rice borer']
```

---

## ⚙︁EInstalación y Configuración / Installation and Setup

### 🔧 Requisitos del Sistema / System Requirements

- **Python**: 3.8 o superior
- **CUDA**: 11.0 o superior (para GPU)
- **RAM**: Mínimo 8GB (recomendado 16GB)
- **GPU**: NVIDIA con al menos 4GB VRAM (recomendado)

### 📦 Instalación / Installation

1. **Clonar el repositorio / Clone the repository**
```bash
git clone <repository-url>
cd Vicente-project
```

2. **Descargar el dataset / Download the dataset**

**⚠�E�EIMPORTANTE: El dataset no está incluido en el repositorio debido a su tamaño (>100MB)**
**⚠�E�EIMPORTANT: The dataset is not included in the repository due to its size (>100MB)**

**Descargar desde Roboflow:**
1. Ve a: https://universe.roboflow.com/aryan-serasinghe-mwhtn/pest-dc2xk/dataset/3
2. Haz clic en "Download" y selecciona "YOLOv8" format
3. Extrae el archivo ZIP en la carpeta `dataset/`
4. Verifica que la estructura sea:
```
dataset/
├── data.yaml
├── train/
━E  ├── images/
━E  └── labels/
├── valid/
━E  ├── images/
━E  └── labels/
└── test/
    ├── images/
    └── labels/
```

**Download from Roboflow:**
1. Go to: https://universe.roboflow.com/aryan-serasinghe-mwhtn/pest-dc2xk/dataset/3
2. Click "Download" and select "YOLOv8" format
3. Extract the ZIP file in the `dataset/` folder
4. Verify the structure is:
```
dataset/
├── data.yaml
├── train/
━E  ├── images/
━E  └── labels/
├── valid/
━E  ├── images/
━E  └── labels/
└── test/
    ├── images/
    └── labels/
```

3. **Crear entorno virtual / Create virtual environment**
```bash
python -m venv pest_detection_env
```

4. **Activar entorno virtual / Activate virtual environment**

**Windows:**
```bash
pest_detection_env\Scripts\activate
```

**Linux/Mac:**
```bash
source pest_detection_env/bin/activate
```

5. **Instalar dependencias / Install dependencies**
```bash
pip install -r requirements.txt
```

### 🔍 Verificar Instalación / Verify Installation

```python
import torch
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
```

---

## 🚀 Cómo Ejecutar el Proyecto / How to Run the Project

### 🎯 Entrenamiento del Modelo / Model Training

1. **Activar el entorno virtual / Activate virtual environment**
```bash
pest_detection_env\Scripts\activate
```

2. **Ejecutar el entrenamiento / Run training**
```bash
python train_pest_detection.py
```

### 📊 ¿Qué Sucede Durante el Entrenamiento? / What Happens During Training?

1. **Carga del Modelo / Model Loading**
   - Se carga YOLOv8n (versión nano, más rápida)
   - Se inicializan los pesos pre-entrenados

2. **Carga de Datos / Data Loading**
   - Se cargan las imágenes y etiquetas
   - Se aplican transformaciones (aumento de datos)

3. **Entrenamiento por Épocas / Training by Epochs**
   - **Época 1-10**: Aprendizaje inicial
   - **Época 11-50**: Refinamiento de características
   - **Época 51-100**: Optimización final

4. **Validación / Validation**
   - Cada 10 épocas se valida el modelo
   - Se guardan los mejores pesos

### 🔍 Uso del Modelo Entrenado / Using the Trained Model

```python
from ultralytics import YOLO

# Cargar modelo entrenado / Load trained model
model = YOLO('runs/train/pest_detection_yolov88/weights/best.pt')

# Realizar predicción / Make prediction
results = model('path/to/image.jpg')

# Mostrar resultados / Show results
results[0].show()
```

---

## 💻 Explicación del Código / Code Explanation

### 📄 train_pest_detection.py

#### 🔧 Configuración del Entrenamiento / Training Configuration

```python
config = {
    'data': 'dataset/data.yaml',        # Archivo de configuración del dataset
    'epochs': 100,                      # Número de épocas
    'imgsz': 640,                       # Tamaño de imagen de entrada
    'batch': 16,                        # Tamaño de lote
    'device': device,                   # Dispositivo (GPU/CPU)
    'project': 'runs/train',            # Directorio de resultados
    'name': 'pest_detection_yolov8',    # Nombre del experimento
    'save': True,                       # Guardar checkpoints
    'save_period': 10,                  # Guardar cada 10 épocas
    'patience': 20,                     # Parada temprana
    'lr0': 0.01,                        # Tasa de aprendizaje inicial
    'lrf': 0.1,                         # Factor de tasa de aprendizaje final
    'momentum': 0.937,                  # Momentum del optimizador
    'weight_decay': 0.0005,             # Decaimiento de pesos
    'warmup_epochs': 3,                 # Épocas de calentamiento
    'box': 7.5,                         # Peso de la pérdida de caja
    'cls': 0.5,                         # Peso de la pérdida de clasificación
    'dfl': 1.5,                         # Peso de la pérdida DFL
}
```

#### 🧠 Explicación de Parámetros Clave / Key Parameters Explanation

**Épocas (Epochs)**
- Una época = una pasada completa por todo el dataset
- Más épocas = más aprendizaje, pero riesgo de overfitting
- **One epoch = one complete pass through the entire dataset**
- **More epochs = more learning, but risk of overfitting**

**Tamaño de Lote (Batch Size)**
- Número de imágenes procesadas simultáneamente
- Mayor batch = más estable, pero requiere más memoria
- **Number of images processed simultaneously**
- **Larger batch = more stable, but requires more memory**

**Tasa de Aprendizaje (Learning Rate)**
- Qué tan grandes son los ajustes a los pesos
- Muy alta = puede saltar el mínimo
- Muy baja = aprendizaje muy lento
- **How large the weight adjustments are**
- **Too high = may skip the minimum**
- **Too low = very slow learning**

---

## 📈 Resultados y Métricas / Results and Metrics

### 📊 Métricas de Entrenamiento / Training Metrics

Durante el entrenamiento, verás métricas como:

**During training, you'll see metrics like:**

- **loss**: Pérdida total (menor es mejor)
- **box_loss**: Pérdida de localización de cajas
- **cls_loss**: Pérdida de clasificación
- **dfl_loss**: Pérdida de distribución focal
- **precision**: Precisión del modelo
- **recall**: Sensibilidad del modelo
- **mAP50**: mAP con IoU threshold de 0.5
- **mAP50-95**: mAP promedio de IoU 0.5 a 0.95

### 🎯 Interpretación de Resultados / Results Interpretation

**mAP (mean Average Precision)**
- **mAP50 > 0.5**: Bueno para aplicaciones prácticas
- **mAP50 > 0.7**: Excelente rendimiento
- **mAP50 > 0.9**: Rendimiento excepcional

**Precision vs Recall**
- **Alta Precision**: Pocos falsos positivos
- **Alta Recall**: Pocos falsos negativos
- **High Precision**: Few false positives**
- **High Recall**: Few false negatives**

---

## ❁EPreguntas Frecuentes / FAQ

### 🤁EPreguntas Teóricas / Theoretical Questions

**Q: ¿Por qué YOLO es más rápido que otros métodos?**
**Q: Why is YOLO faster than other methods?**

**A:** YOLO procesa la imagen en una sola pasada, mientras que métodos como R-CNN requieren múltiples pasadas para cada región de interés.

**A: YOLO processes the image in a single pass, while methods like R-CNN require multiple passes for each region of interest.**

**Q: ¿Qué es el aumento de datos (Data Augmentation)?**
**Q: What is Data Augmentation?**

**A:** Técnicas para generar más datos de entrenamiento modificando las imágenes existentes (rotación, zoom, cambio de color, etc.).

**A: Techniques to generate more training data by modifying existing images (rotation, zoom, color change, etc.).**

**Q: ¿Qué es overfitting?**
**Q: What is overfitting?**

**A:** Cuando el modelo memoriza los datos de entrenamiento pero no generaliza bien a datos nuevos.

**A: When the model memorizes training data but doesn't generalize well to new data.**

### 🔧 Preguntas Técnicas / Technical Questions

**Q: ¿Por qué mi GPU no se está usando?**
**Q: Why isn't my GPU being used?**

**A:** Verifica que PyTorch esté instalado con soporte CUDA y que CUDA esté disponible en tu sistema.

**A: Check that PyTorch is installed with CUDA support and that CUDA is available on your system.**

**Q: ¿Cómo ajustar los hiperparámetros?**
**Q: How to adjust hyperparameters?**

**A:** Comienza con los valores por defecto y ajusta gradualmente. Usa el conjunto de validación para evaluar cambios.

**A: Start with default values and adjust gradually. Use the validation set to evaluate changes.**

**Q: ¿Qué hacer si el entrenamiento es muy lento?**
**Q: What to do if training is very slow?**

**A:** Reduce el batch size, usa una GPU más potente, o considera usar un modelo más pequeño (YOLOv8n).

**A: Reduce batch size, use a more powerful GPU, or consider using a smaller model (YOLOv8n).**

---

## 🎓 Conceptos Avanzados / Advanced Concepts

### 🔬 Arquitectura Detallada / Detailed Architecture

**YOLOv8 utiliza:**
- **CSPDarknet**: Backbone eficiente para extracción de características
- **PANet + FPN**: Neck que combina características de diferentes escalas
- **Detection Head**: Head que genera predicciones finales

**YOLOv8 uses:**
- **CSPDarknet**: Efficient backbone for feature extraction
- **PANet + FPN**: Neck that combines features from different scales
- **Detection Head**: Head that generates final predictions

### 🎯 Optimizaciones / Optimizations

**Técnicas utilizadas:**
- **Mixed Precision Training**: Usa FP16 para acelerar el entrenamiento
- **Gradient Accumulation**: Simula batches más grandes
- **Learning Rate Scheduling**: Ajusta la tasa de aprendizaje dinámicamente

**Techniques used:**
- **Mixed Precision Training**: Uses FP16 to speed up training
- **Gradient Accumulation**: Simulates larger batches
- **Learning Rate Scheduling**: Dynamically adjusts learning rate

---

## 📚 Recursos Adicionales / Additional Resources

### 📖 Documentación Oficial / Official Documentation
- [Ultralytics YOLOv8](https://docs.ultralytics.com/)
- [PyTorch Documentation](https://pytorch.org/docs/)
- [OpenCV Documentation](https://docs.opencv.org/)

### 🎥 Tutoriales Recomendados / Recommended Tutorials
- [YOLO Object Detection Explained](https://www.youtube.com/watch?v=MPUxHrF7k5I)
- [Deep Learning for Computer Vision](https://www.coursera.org/learn/convolutional-neural-networks)

### 📄 Papers Científicos / Scientific Papers
- [YOLOv8 Paper](https://arxiv.org/abs/2305.09972)
- [You Only Look Once: Unified, Real-Time Object Detection](https://arxiv.org/abs/1506.02640)

---

## 👥 Contribuciones / Contributions

¡Las contribuciones son bienvenidas! Por favor:

**Contributions are welcome! Please:**

1. Fork el proyecto / Fork the project
2. Crea una rama para tu feature / Create a feature branch
3. Commit tus cambios / Commit your changes
4. Push a la rama / Push to the branch
5. Abre un Pull Request / Open a Pull Request

---

## 📄 Licencia / License

Este proyecto está bajo la Licencia MIT. Ver el archivo `LICENSE` para más detalles.

**This project is under the MIT License. See the `LICENSE` file for more details.**

---

## 📞 Contacto / Contact

Para preguntas o sugerencias, por favor abre un issue en GitHub.

**For questions or suggestions, please open an issue on GitHub.**

---

**¡Feliz aprendizaje y detección de plagas! 🐛🔍**

**Happy learning and pest detection! 🐛🔍**
