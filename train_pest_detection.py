#!/usr/bin/env python3
"""
Script de entrenamiento para detección de plagas usando YOLOv8
Training script for pest detection using YOLOv8

Autor/Author: Asistente AI
Fecha/Date: 2024
"""

import os
import yaml
from ultralytics import YOLO
import torch

def main():
    """
    Función principal para entrenar el modelo YOLOv8
    Main function to train the YOLOv8 model
    """
    
    print("=== ENTRENAMIENTO DE MODELO YOLOV8 PARA DETECCIÓN DE PLAGAS ===")
    print("=== YOLOV8 MODEL TRAINING FOR PEST DETECTION ===")
    print()
    
    # Verificar si CUDA está disponible / Check if CUDA is available
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Dispositivo utilizado / Device used: {device}")
    
    if device == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Memoria GPU disponible / GPU memory available: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        print("✓ Usando GPU para entrenamiento acelerado / Using GPU for accelerated training")
    else:
        print("⚠ Usando CPU - el entrenamiento será más lento / Using CPU - training will be slower")
        print("  Para usar GPU, instala PyTorch con soporte CUDA / To use GPU, install PyTorch with CUDA support")
    print()
    
    # Cargar el modelo YOLOv8 / Load YOLOv8 model
    print("Cargando modelo YOLOv8n... / Loading YOLOv8n model...")
    model = YOLO('yolov8n.pt')  # Puedes cambiar a yolov8s.pt, yolov8m.pt, etc.
    
    # Configuración del entrenamiento / Training configuration
    config = {
        'data': 'dataset/data.yaml',
        'epochs': 100,  # Número de épocas / Number of epochs
        'imgsz': 640,   # Tamaño de imagen / Image size
        'batch': 16,    # Tamaño de lote / Batch size
        'device': device,
        'project': 'runs/train',
        'name': 'pest_detection_yolov8',
        'save': True,
        'save_period': 10,  # Guardar cada 10 épocas / Save every 10 epochs
        'patience': 20,     # Parada temprana / Early stopping
        'lr0': 0.01,        # Tasa de aprendizaje inicial / Initial learning rate
        'lrf': 0.1,         # Factor de tasa de aprendizaje final / Final learning rate factor
        'momentum': 0.937,  # Momentum
        'weight_decay': 0.0005,  # Decaimiento de pesos / Weight decay
        'warmup_epochs': 3,      # Épocas de calentamiento / Warmup epochs
        'warmup_momentum': 0.8,  # Momentum de calentamiento / Warmup momentum
        'warmup_bias_lr': 0.1,   # Tasa de aprendizaje de sesgo de calentamiento / Warmup bias learning rate
        'box': 7.5,        # Pérdida de caja / Box loss
        'cls': 0.5,        # Pérdida de clasificación / Classification loss
        'dfl': 1.5,        # Pérdida DFL / DFL loss
        'pose': 12.0,      # Pérdida de pose / Pose loss
        'kobj': 2.0,       # Pérdida de objeto clave / Keypoint object loss
        'label_smoothing': 0.0,  # Suavizado de etiquetas / Label smoothing
        'nbs': 64,         # Tamaño de lote nominal / Nominal batch size
        'overlap_mask': True,    # Máscara superpuesta / Overlap mask
        'mask_ratio': 4,         # Ratio de máscara / Mask ratio
        'dropout': 0.0,          # Dropout
        'val': True,             # Validación / Validation
        'plots': True,           # Gráficos / Plots
        'source': None,          # Fuente / Source
        'verbose': True,         # Verbose
        'seed': 0,               # Semilla / Seed
        'deterministic': True,   # Determinístico / Deterministic
        'single_cls': False,     # Clase única / Single class
        'rect': False,           # Rectangular
        'cos_lr': False,         # Tasa de aprendizaje coseno / Cosine learning rate
        'close_mosaic': 10,      # Cerrar mosaico / Close mosaic
        'resume': False,         # Reanudar / Resume
        'amp': True,             # Mixed precision
        'fraction': 1.0,         # Fracción / Fraction
        'profile': False,        # Perfil / Profile
        'freeze': None,          # Congelar / Freeze
        'multi_scale': False,    # Multi escala / Multi scale
        'overlap_mask': True,    # Máscara superpuesta / Overlap mask
        'mask_ratio': 4,         # Ratio de máscara / Mask ratio
        'dropout': 0.0,          # Dropout
    }
    
    print("Configuración del entrenamiento / Training configuration:")
    for key, value in config.items():
        if key not in ['data', 'device', 'project', 'name']:
            print(f"  {key}: {value}")
    print()
    
    # Verificar que el archivo data.yaml existe / Check that data.yaml exists
    if not os.path.exists(config['data']):
        print(f"ERROR: No se encontró el archivo {config['data']}")
        print(f"ERROR: File {config['data']} not found")
        return
    
    # Leer y mostrar información del dataset / Read and display dataset information
    with open(config['data'], 'r') as f:
        data_info = yaml.safe_load(f)
    
    print("Información del dataset / Dataset information:")
    print(f"  Número de clases / Number of classes: {data_info['nc']}")
    print(f"  Clases / Classes: {data_info['names']}")
    print(f"  Conjunto de entrenamiento / Training set: {data_info['train']}")
    print(f"  Conjunto de validación / Validation set: {data_info['val']}")
    print(f"  Conjunto de prueba / Test set: {data_info['test']}")
    print()
    
    # Iniciar entrenamiento / Start training
    print("Iniciando entrenamiento... / Starting training...")
    print("Esto puede tomar varias horas dependiendo de tu hardware.")
    print("This may take several hours depending on your hardware.")
    print()
    
    try:
        # Entrenar el modelo / Train the model
        results = model.train(**config)
        
        print("¡Entrenamiento completado! / Training completed!")
        print(f"Resultados guardados en / Results saved in: {config['project']}/{config['name']}")
        
        # Mostrar métricas finales / Show final metrics
        if hasattr(results, 'results_dict'):
            print("\nMétricas finales / Final metrics:")
            for key, value in results.results_dict.items():
                print(f"  {key}: {value}")
        
        # Validar el modelo / Validate the model
        print("\nValidando modelo... / Validating model...")
        val_results = model.val(data=config['data'])
        
        print("¡Validación completada! / Validation completed!")
        
    except Exception as e:
        print(f"Error durante el entrenamiento / Error during training: {e}")
        return
    
    print("\n=== ENTRENAMIENTO FINALIZADO ===")
    print("=== TRAINING COMPLETED ===")
    print()
    print("Para usar tu modelo entrenado:")
    print("To use your trained model:")
    print("  model = YOLO('runs/train/pest_detection_yolov8/weights/best.pt')")
    print("  results = model('path/to/image.jpg')")

if __name__ == "__main__":
    main()
