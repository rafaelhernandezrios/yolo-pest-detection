#!/usr/bin/env python3
"""
Aplicación web Flask para detección de plagas en tiempo real
Flask web application for real-time pest detection

Autor/Author: Asistente AI
Fecha/Date: 2024
"""

import os
import cv2
import base64
import json
import time
import threading
from flask import Flask, render_template, Response, jsonify, request, send_from_directory
from ultralytics import YOLO
import numpy as np

app = Flask(__name__)

class WebPestDetector:
    def __init__(self, model_path, conf_threshold=0.5):
        """
        Inicializar detector de plagas para web
        Initialize web pest detector
        """
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.model = None
        self.cap = None
        self.detection_data = {
            'detections': [],
            'total_count': 0,
            'class_counts': {},
            'fps': 0,
            'timestamp': time.time()
        }
        self.running = False
        
        # Colores para las clases / Colors for classes
        self.colors = [
            (255, 0, 0),    # Rojo / Red
            (0, 255, 0),    # Verde / Green
            (0, 0, 255),    # Azul / Blue
            (255, 255, 0),  # Amarillo / Yellow
            (255, 0, 255),  # Magenta
            (0, 255, 255),  # Cian / Cyan
            (128, 0, 128),  # Púrpura / Purple
            (255, 165, 0),  # Naranja / Orange
            (0, 128, 0),    # Verde oscuro / Dark green
            (128, 128, 0)   # Oliva / Olive
        ]
        
        self.fps_counter = 0
        self.fps_start_time = time.time()
        
    def load_model(self):
        """
        Cargar modelo YOLO
        Load YOLO model
        """
        try:
            if not os.path.exists(self.model_path):
                print(f"❌ Modelo no encontrado / Model not found: {self.model_path}")
                return False
            
            self.model = YOLO(self.model_path)
            print("✅ Modelo cargado exitosamente / Model loaded successfully")
            return True
        except Exception as e:
            print(f"❌ Error cargando modelo / Error loading model: {e}")
            return False
    
    def initialize_camera(self, camera_index=1):
        """
        Inicializar cámara
        Initialize camera
        """
        try:
            print(f"📹 Inicializando cámara {camera_index}...")
            self.cap = cv2.VideoCapture(camera_index)
            
            if not self.cap.isOpened():
                print(f"❌ No se pudo abrir la cámara {camera_index}")
                print("💡 Probando cámara 0...")
                self.cap = cv2.VideoCapture(0)
                if not self.cap.isOpened():
                    print("❌ No se pudo abrir ninguna cámara")
                    return False
            
            # Configurar resolución / Set resolution
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.cap.set(cv2.CAP_PROP_FPS, 15)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reducir buffer
            
            print("✅ Cámara inicializada / Camera initialized")
            return True
        except Exception as e:
            print(f"❌ Error inicializando cámara / Error initializing camera: {e}")
            return False
    
    def draw_detections(self, frame, detections):
        """
        Dibujar detecciones en el frame
        Draw detections on frame
        """
        if not detections:
            return frame
        
        for box in detections:
            # Obtener coordenadas / Get coordinates
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            conf = box.conf[0].cpu().numpy()
            cls = int(box.cls[0].cpu().numpy())
            class_name = self.model.names[cls]
            
            # Color para esta clase / Color for this class
            color = self.colors[cls % len(self.colors)]
            
            # Dibujar rectángulo / Draw rectangle
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            # Dibujar etiqueta / Draw label
            label = f"{class_name}: {conf:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            
            # Dibujar fondo para etiqueta / Draw background for label
            cv2.rectangle(frame, (x1, y1 - label_size[1] - 10), 
                         (x1 + label_size[0], y1), color, -1)
            
            # Dibujar texto / Draw text
            cv2.putText(frame, label, (x1, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return frame
    
    def update_fps(self):
        """
        Actualizar contador de FPS
        Update FPS counter
        """
        self.fps_counter += 1
        current_time = time.time()
        
        if current_time - self.fps_start_time >= 1.0:
            self.detection_data['fps'] = self.fps_counter / (current_time - self.fps_start_time)
            self.fps_counter = 0
            self.fps_start_time = current_time
    
    def detection_loop(self):
        """
        Loop principal de detección optimizado
        Optimized main detection loop
        """
        while self.running:
            if self.cap is None or not self.cap.isOpened():
                time.sleep(0.1)
                continue
            
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.1)
                continue
            
            # Redimensionar para procesamiento más rápido / Resize for faster processing
            small_frame = cv2.resize(frame, (320, 240))
            
            # Realizar detección / Perform detection
            results = self.model(small_frame, conf=self.conf_threshold, verbose=False)
            detections = results[0].boxes if len(results[0].boxes) > 0 else []
            
            # Escalar de vuelta / Scale back
            scale_x = frame.shape[1] / small_frame.shape[1]
            scale_y = frame.shape[0] / small_frame.shape[0]
            
            # Actualizar datos de detección / Update detection data
            self.detection_data['detections'] = []
            self.detection_data['timestamp'] = time.time()
            
            if len(detections) > 0:
                for box in detections:
                    # Obtener coordenadas / Get coordinates
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = box.conf[0].cpu().numpy()
                    cls = int(box.cls[0].cpu().numpy())
                    class_name = self.model.names[cls]
                    
                    # Escalar coordenadas / Scale coordinates
                    x1_scaled = int(x1 * scale_x)
                    y1_scaled = int(y1 * scale_y)
                    x2_scaled = int(x2 * scale_x)
                    y2_scaled = int(y2 * scale_y)
                    
                    detection = {
                        'class': class_name,
                        'confidence': float(conf),
                        'bbox': [x1_scaled, y1_scaled, x2_scaled, y2_scaled],
                        'color': self.colors[cls % len(self.colors)]
                    }
                    self.detection_data['detections'].append(detection)
                    
                    # Actualizar contadores / Update counters
                    self.detection_data['total_count'] += 1
                    self.detection_data['class_counts'][class_name] = \
                        self.detection_data['class_counts'].get(class_name, 0) + 1
                    
                    # Dibujar detección en frame original / Draw detection on original frame
                    color = self.colors[cls % len(self.colors)]
                    cv2.rectangle(frame, (x1_scaled, y1_scaled), (x2_scaled, y2_scaled), color, 2)
                    
                    # Dibujar etiqueta / Draw label
                    label = f"{class_name}: {conf:.2f}"
                    cv2.putText(frame, label, (x1_scaled, y1_scaled-10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            # Actualizar FPS / Update FPS
            self.update_fps()
            
            # Guardar frame para streaming / Save frame for streaming
            self.current_frame = frame.copy()
            
            time.sleep(0.067)  # ~15 FPS
    
    def start_detection(self):
        """
        Iniciar detección
        Start detection
        """
        if not self.load_model():
            return False
        
        if not self.initialize_camera():
            return False
        
        self.running = True
        self.detection_thread = threading.Thread(target=self.detection_loop)
        self.detection_thread.daemon = True
        self.detection_thread.start()
        
        print("🚀 Detección iniciada / Detection started")
        return True
    
    def stop_detection(self):
        """
        Detener detección
        Stop detection
        """
        self.running = False
        if self.cap:
            self.cap.release()
        print("⏹️ Detección detenida / Detection stopped")
    
    def get_frame(self):
        """
        Obtener frame actual
        Get current frame
        """
        if hasattr(self, 'current_frame'):
            return self.current_frame
        return None
    
    def get_detection_data(self):
        """
        Obtener datos de detección
        Get detection data
        """
        return self.detection_data.copy()

# Instancia global del detector / Global detector instance
detector = WebPestDetector(os.environ.get("PEST_WEIGHTS", "runs/train/pest_detection_yolov8/weights/best.pt"))

@app.route('/')
def index():
    """
    Página principal
    Main page
    """
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    """
    Stream de video con detecciones
    Video stream with detections
    """
    def generate():
        while True:
            frame = detector.get_frame()
            if frame is not None:
                # Codificar frame como JPEG / Encode frame as JPEG
                ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
                if ret:
                    frame_bytes = buffer.tobytes()
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            time.sleep(0.067)  # ~15 FPS
    
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/detections')
def api_detections():
    """
    API para obtener datos de detección
    API to get detection data
    """
    return jsonify(detector.get_detection_data())

@app.route('/api/start', methods=['POST'])
def api_start():
    """
    Iniciar detección
    Start detection
    """
    conf_threshold = request.json.get('conf_threshold', 0.5)
    camera_index = request.json.get('camera_index', 1)  # Usar cámara 1 por defecto
    
    detector.conf_threshold = conf_threshold
    
    # Inicializar cámara con el índice especificado
    if not detector.initialize_camera(camera_index):
        return jsonify({'success': False, 'error': 'No se pudo inicializar la cámara'})
    
    # Cargar modelo si no está cargado
    if detector.model is None:
        if not detector.load_model():
            return jsonify({'success': False, 'error': 'No se pudo cargar el modelo'})
    
    # Iniciar detección
    detector.running = True
    detector.detection_thread = threading.Thread(target=detector.detection_loop)
    detector.detection_thread.daemon = True
    detector.detection_thread.start()
    
    print("🚀 Detección iniciada / Detection started")
    return jsonify({'success': True})

@app.route('/api/stop', methods=['POST'])
def api_stop():
    """
    Detener detección
    Stop detection
    """
    detector.stop_detection()
    return jsonify({'success': True})

@app.route('/api/update_conf', methods=['POST'])
def api_update_conf():
    """
    Actualizar umbral de confianza
    Update confidence threshold
    """
    conf_threshold = request.json.get('conf_threshold', 0.5)
    detector.conf_threshold = conf_threshold
    return jsonify({'success': True, 'conf_threshold': conf_threshold})

@app.route('/static/<path:filename>')
def static_files(filename):
    """
    Servir archivos estáticos
    Serve static files
    """
    return send_from_directory('static', filename)

if __name__ == '__main__':
    print("🌐 Iniciando aplicación web / Starting web application...")
    print("📱 Abre tu navegador en: http://localhost:5000")
    print("📱 Open your browser at: http://localhost:5000")
    
    app.run(host='0.0.0.0', port=5000, debug=True, threaded=True)
