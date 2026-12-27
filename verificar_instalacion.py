#!/usr/bin/env python3
"""
Script de verificación de instalación
Installation verification script

Verifica que todas las dependencias estén correctamente instaladas
Checks that all dependencies are correctly installed
"""

import sys
import importlib
import subprocess

def check_python_version():
    """Verificar versión de Python / Check Python version"""
    print("🐍 Verificando versión de Python / Checking Python version...")
    version = sys.version_info
    print(f"   Python {version.major}.{version.minor}.{version.micro}")
    
    if version.major == 3 and version.minor >= 8:
        print("   ✅ Versión compatible / Compatible version")
        return True
    else:
        print("   ❌ Se requiere Python 3.8+ / Python 3.8+ required")
        return False

def check_package(package_name, expected_version=None):
    """Verificar paquete instalado / Check installed package"""
    try:
        module = importlib.import_module(package_name)
        version = getattr(module, '__version__', 'Unknown')
        print(f"   ✅ {package_name}: {version}")
        
        if expected_version and version != expected_version:
            print(f"   ⚠️  Versión esperada / Expected version: {expected_version}")
            return False
        return True
    except ImportError:
        print(f"   ❌ {package_name}: No instalado / Not installed")
        return False

def check_cuda():
    """Verificar CUDA / Check CUDA"""
    print("\n🔥 Verificando CUDA / Checking CUDA...")
    try:
        import torch
        if torch.cuda.is_available():
            cuda_version = torch.version.cuda
            gpu_count = torch.cuda.device_count()
            gpu_name = torch.cuda.get_device_name(0) if gpu_count > 0 else "Unknown"
            print(f"   ✅ CUDA disponible / CUDA available: {cuda_version}")
            print(f"   🎮 GPUs detectadas / GPUs detected: {gpu_count}")
            print(f"   📱 GPU principal / Main GPU: {gpu_name}")
            return True
        else:
            print("   ⚠️  CUDA no disponible / CUDA not available (usará CPU / will use CPU)")
            return False
    except ImportError:
        print("   ❌ PyTorch no instalado / PyTorch not installed")
        return False

def check_camera():
    """Verificar cámara / Check camera"""
    print("\n📹 Verificando cámara / Checking camera...")
    try:
        import cv2
        cap = cv2.VideoCapture(0)
        if cap.isOpened():
            print("   ✅ Cámara 0 disponible / Camera 0 available")
            cap.release()
            return True
        else:
            print("   ⚠️  Cámara 0 no disponible / Camera 0 not available")
            return False
    except Exception as e:
        print(f"   ❌ Error verificando cámara / Error checking camera: {e}")
        return False

def main():
    """Función principal / Main function"""
    print("🔍 VERIFICACIÓN DE INSTALACIÓN / INSTALLATION VERIFICATION")
    print("=" * 60)
    
    all_good = True
    
    # Verificar Python
    if not check_python_version():
        all_good = False
    
    # Verificar paquetes principales
    print("\n📦 Verificando paquetes principales / Checking main packages...")
    packages = [
        ("ultralytics", "8.1.26"),
        ("torch", "2.5.1"),
        ("torchvision", "0.20.1"),
        ("cv2", "4.12.0"),
        ("numpy", "2.0.2"),
        ("flask", "3.1.2"),
        ("PIL", "11.3.0"),
        ("yaml", "6.0.2"),
        ("matplotlib", "3.9.4"),
        ("pandas", "2.3.2"),
    ]
    
    for package, expected_version in packages:
        if not check_package(package, expected_version):
            all_good = False
    
    # Verificar CUDA
    check_cuda()
    
    # Verificar cámara
    check_camera()
    
    # Verificar archivos del proyecto
    print("\n📁 Verificando archivos del proyecto / Checking project files...")
    import os
    
    required_files = [
        "web_app.py",
        "realtime_fast.py", 
        "train_pest_detection.py",
        "requirements.txt",
        "templates/index.html",
        "static/pest_examples",
        "dataset/data.yaml"
    ]
    
    for file_path in required_files:
        if os.path.exists(file_path):
            print(f"   ✅ {file_path}")
        else:
            print(f"   ❌ {file_path}: No encontrado / Not found")
            all_good = False
    
    # Verificar modelo entrenado
    model_path = os.environ.get("PEST_WEIGHTS", "runs/train/pest_detection_yolov8/weights/best.pt")
    if os.path.exists(model_path):
        print(f"   ✅ Modelo entrenado / Trained model: {model_path}")
    else:
        print(f"   ⚠️  Modelo no encontrado / Model not found: {model_path}")
        print("   💡 Ejecuta: python train_pest_detection.py")
    
    # Resultado final
    print("\n" + "=" * 60)
    if all_good:
        print("🎉 ¡INSTALACIÓN COMPLETA! / INSTALLATION COMPLETE!")
        print("✅ Todas las dependencias están correctamente instaladas")
        print("✅ All dependencies are correctly installed")
        print("\n🚀 Para ejecutar la aplicación / To run the application:")
        print("   python web_app.py")
    else:
        print("⚠️  INSTALACIÓN INCOMPLETA / INCOMPLETE INSTALLATION")
        print("❌ Algunas dependencias faltan o tienen versiones incorrectas")
        print("❌ Some dependencies are missing or have incorrect versions")
        print("\n🔧 Para solucionar / To fix:")
        print("   pip install -r requirements.txt --force-reinstall")

if __name__ == "__main__":
    main()
