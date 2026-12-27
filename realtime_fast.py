#!/usr/bin/env python3
"""
Detección rápida de plagas en tiempo real
Fast real-time pest detection

Autor/Author: Asistente AI
Fecha/Date: 2024
"""

import cv2
import numpy as np
from ultralytics import YOLO
import time
import os
import argparse

def fast_realtime_detection(conf_threshold=0.5, camera_index=0):
    """
    Detección rápida en tiempo real
    Fast real-time detection
    """
    print("🐛 DETECCIÓN RÁPIDA EN TIEMPO REAL")
    print("🐛 FAST REAL-TIME DETECTION")
    print("="*50)
    
    # Cargar modelo / Load model
    model_path = os.environ.get("PEST_WEIGHTS", "runs/train/pest_detection_yolov8/weights/best.pt")
    
    if not os.path.exists(model_path):
        print(f"❌ Modelo no encontrado / Model not found: {model_path}")
        return
    
    print(f"📦 Cargando modelo / Loading model: {model_path}")
    model = YOLO(model_path)
    print("✅ Modelo cargado / Model loaded")
    
    # Inicializar cámara / Initialize camera
    print(f"📹 Inicializando cámara {camera_index}...")
    cap = cv2.VideoCapture(camera_index)
    
    if not cap.isOpened():
        print(f"❌ No se pudo abrir la cámara {camera_index}")
        print("💡 Probando cámara 0...")
        cap = cv2.VideoCapture(1)
        if not cap.isOpened():
            print("❌ No se pudo abrir ninguna cámara")
            return
    
    # Configuración optimizada / Optimized configuration
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 15)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Buffer mínimo
    
    print("✅ Cámara configurada / Camera configured")
    print("\nControles / Controls:")
    print("  'q' - Salir / Exit")
    print("  's' - Guardar frame / Save frame")
    print("  '+' - Aumentar confianza / Increase confidence")
    print("  '-' - Disminuir confianza / Decrease confidence")
    print("\n🚀 Iniciando detección... / Starting detection...")
    
    detection_count = 0
    fps_counter = 0
    fps_start_time = time.time()
    current_fps = 0
    
    # Colores para las clases / Colors for classes
    colors = [
        (0, 255, 0),    # Verde / Green
        (255, 0, 0),    # Rojo / Red
        (0, 0, 255),    # Azul / Blue
        (255, 255, 0),  # Amarillo / Yellow
        (255, 0, 255),  # Magenta
        (0, 255, 255),  # Cian / Cyan
        (128, 0, 128),  # Púrpura / Purple
        (255, 165, 0),  # Naranja / Orange
        (0, 128, 0),    # Verde oscuro / Dark green
        (128, 128, 0)   # Oliva / Olive
    ]
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ Error leyendo cámara / Error reading camera")
                break
            
            # Redimensionar para procesamiento más rápido / Resize for faster processing
            small_frame = cv2.resize(frame, (320, 240))
            
            # Realizar detección / Perform detection
            results = model(small_frame, conf=conf_threshold, verbose=False)
            
            # Escalar de vuelta / Scale back
            scale_x = frame.shape[1] / small_frame.shape[1]
            scale_y = frame.shape[0] / small_frame.shape[0]
            
            # Dibujar detecciones / Draw detections
            if len(results[0].boxes) > 0:
                detection_count += 1
                
                for box in results[0].boxes:
                    # Obtener coordenadas / Get coordinates
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = box.conf[0].cpu().numpy()
                    cls = int(box.cls[0].cpu().numpy())
                    class_name = model.names[cls]
                    
                    # Escalar coordenadas / Scale coordinates
                    x1 = int(x1 * scale_x)
                    y1 = int(y1 * scale_y)
                    x2 = int(x2 * scale_x)
                    y2 = int(y2 * scale_y)
                    
                    # Color para esta clase / Color for this class
                    color = colors[cls % len(colors)]
                    
                    # Dibujar rectángulo / Draw rectangle
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    
                    # Dibujar etiqueta / Draw label
                    label = f"{class_name}: {conf:.2f}"
                    cv2.putText(frame, label, (x1, y1-10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            # Calcular FPS / Calculate FPS
            fps_counter += 1
            current_time = time.time()
            if current_time - fps_start_time >= 1.0:
                current_fps = fps_counter / (current_time - fps_start_time)
                fps_counter = 0
                fps_start_time = current_time
            
            # Mostrar información en pantalla / Show information on screen
            info_text = f"Detections: {detection_count} | Conf: {conf_threshold:.2f} | FPS: {current_fps:.1f}"
            cv2.putText(frame, info_text, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Mostrar frame / Show frame
            cv2.imshow('Detección Rápida de Plagas / Fast Pest Detection', frame)
            
            # Manejar teclas / Handle keys
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                print("\n👋 Saliendo... / Exiting...")
                break
            elif key == ord('s'):
                # Guardar frame / Save frame
                filename = f"fast_detection_{detection_count}.jpg"
                cv2.imwrite(filename, frame)
                print(f"💾 Frame guardado / Frame saved: {filename}")
            elif key == ord('+') or key == ord('='):
                conf_threshold = min(0.95, conf_threshold + 0.05)
                print(f"🎯 Confianza: {conf_threshold:.2f}")
            elif key == ord('-'):
                conf_threshold = max(0.05, conf_threshold - 0.05)
                print(f"🎯 Confianza: {conf_threshold:.2f}")
    
    except KeyboardInterrupt:
        print("\n⚠️ Interrumpido / Interrupted")
    
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print(f"\n📊 Total de detecciones / Total detections: {detection_count}")
        print(f"📊 FPS promedio / Average FPS: {current_fps:.1f}")

def main():
    parser = argparse.ArgumentParser(description='Detección rápida en tiempo real / Fast real-time detection')
    parser.add_argument('--conf', type=float, default=0.5, help='Umbral de confianza / Confidence threshold')
    parser.add_argument('--camera', type=int, default=0, help='Índice de cámara / Camera index')
    
    args = parser.parse_args()
    
    fast_realtime_detection(args.conf, args.camera)

if __name__ == "__main__":
    main()
