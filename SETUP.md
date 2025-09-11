# 🚀 Guía de Configuración Rápida / Quick Setup Guide

## ⚡ Configuración en 5 Pasos / Setup in 5 Steps

### 1️⃣ Clonar el Repositorio / Clone Repository
```bash
git clone https://github.com/tu-usuario/Vicente-project.git
cd Vicente-project
```

### 2️⃣ Descargar el Dataset / Download Dataset

**🔗 IMPORTANTE: Descarga el dataset desde Roboflow**
**🔗 IMPORTANT: Download the dataset from Roboflow**

1. Ve a: https://universe.roboflow.com/aryan-serasinghe-mwhtn/pest-dc2xk/dataset/3
2. Haz clic en "Download" 
3. Selecciona formato "YOLOv8"
4. Extrae el archivo ZIP en la carpeta `dataset/`

**1. Go to: https://universe.roboflow.com/aryan-serasinghe-mwhtn/pest-dc2xk/dataset/3**
**2. Click "Download"**
**3. Select "YOLOv8" format**
**4. Extract the ZIP file in the `dataset/` folder**

### 3️⃣ Crear Entorno Virtual / Create Virtual Environment
```bash
python -m venv pest_detection_env
```

### 4️⃣ Activar Entorno / Activate Environment

**Windows:**
```bash
pest_detection_env\Scripts\activate
```

**Linux/Mac:**
```bash
source pest_detection_env/bin/activate
```

### 5️⃣ Instalar Dependencias / Install Dependencies
```bash
pip install -r requirements.txt
```

## 🎯 Ejecutar el Proyecto / Run the Project

```bash
python train_pest_detection.py
```

## ⚠️ Problemas Comunes / Common Issues

### ❌ Error: "Dataset not found"
**Solución / Solution:** Asegúrate de haber descargado y extraído el dataset en la carpeta `dataset/`
**Make sure you've downloaded and extracted the dataset in the `dataset/` folder**

### ❌ Error: "CUDA not available"
**Solución / Solution:** Instala PyTorch con soporte CUDA o usa CPU
**Install PyTorch with CUDA support or use CPU**

### ❌ Error: "Module not found"
**Solución / Solution:** Activa el entorno virtual e instala las dependencias
**Activate the virtual environment and install dependencies**

## 📚 Documentación Completa / Complete Documentation

Para más detalles, consulta el [README.md](README.md) principal.
**For more details, check the main [README.md](README.md).**
