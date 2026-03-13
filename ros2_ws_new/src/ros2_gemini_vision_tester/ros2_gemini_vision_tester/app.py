#!/usr/bin/env python3
import base64
import os
import threading
import time
import traceback
import uuid
from dataclasses import dataclass
from typing import Dict, List, Optional

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request
import rclpy
from rclpy.node import Node
from ament_index_python.packages import get_package_share_directory
from sensor_msgs.msg import Image as ImageMsg
from std_msgs.msg import Header
from gemini_vision_msgs.msg import DetectionResultVLM

from .visualizer import render_detection_overlay


@dataclass
class PendingJob:
    event: threading.Event
    image_bgr: np.ndarray
    result_payload: Optional[Dict] = None


class VisionTesterBridge(Node):
    def __init__(self):
        super().__init__('gemini_vision_web_tester')

        self.input_topic = os.getenv('TESTER_INPUT_TOPIC', '/camera/color/image_raw')
        self.output_topic = os.getenv('TESTER_OUTPUT_TOPIC', '/gemini_vision/detections')

        self.publisher = self.create_publisher(ImageMsg, self.input_topic, 10)
        self.subscriber = self.create_subscription(
            DetectionResultVLM,
            self.output_topic,
            self._detection_callback,
            10,
        )

        self._lock = threading.Lock()
        self._pending_jobs: Dict[str, PendingJob] = {}
        self._latest_job_id: Optional[str] = None
        self._results_by_job_id: Dict[str, Dict] = {}

        self.get_logger().info(f'Vision tester publishing to: {self.input_topic}')
        self.get_logger().info(f'Vision tester subscribing to: {self.output_topic}')

    def publish_and_wait(self, image_bgr: np.ndarray, timeout_sec: float) -> Dict:
        if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
            raise ValueError('Uploaded image must have 3 channels')

        job_id = str(uuid.uuid4())
        event = threading.Event()

        with self._lock:
            self._pending_jobs[job_id] = PendingJob(event=event, image_bgr=image_bgr.copy())
            self._latest_job_id = job_id

        image_msg = self._bgr_to_ros_image(image_bgr, job_id)
        self.publisher.publish(image_msg)
        self.get_logger().info(f'Published test image for job {job_id}')

        completed = event.wait(timeout_sec)
        if not completed:
            with self._lock:
                self._pending_jobs.pop(job_id, None)
            raise TimeoutError(
                f'No detection result received within {timeout_sec:.1f}s for job {job_id}'
            )

        with self._lock:
            payload = self._results_by_job_id.get(job_id)

        if payload is None:
            raise RuntimeError(f'Job {job_id} completed without payload')

        return payload

    def latest_result(self) -> Optional[Dict]:
        with self._lock:
            if not self._latest_job_id:
                return None
            return self._results_by_job_id.get(self._latest_job_id)

    def result_by_job(self, job_id: str) -> Optional[Dict]:
        with self._lock:
            return self._results_by_job_id.get(job_id)

    def _bgr_to_ros_image(self, image_bgr: np.ndarray, job_id: str) -> ImageMsg:
        msg = ImageMsg()
        msg.header = Header()
        msg.header.stamp = self.get_clock().now().to_msg()
        # Frame id is used as job correlation id. Upstream node forwards this header.
        msg.header.frame_id = f'web_job:{job_id}'
        msg.height = image_bgr.shape[0]
        msg.width = image_bgr.shape[1]
        msg.encoding = 'bgr8'
        msg.is_bigendian = 0
        msg.step = image_bgr.shape[1] * 3
        msg.data = image_bgr.tobytes()
        return msg

    def _detection_callback(self, msg: DetectionResultVLM) -> None:
        frame_id = msg.header.frame_id or ''
        if not frame_id.startswith('web_job:'):
            return

        job_id = frame_id.split('web_job:', 1)[1].strip()
        if not job_id:
            return

        with self._lock:
            pending = self._pending_jobs.get(job_id)

        if pending is None:
            return

        payload = self._build_payload(job_id, pending.image_bgr, msg)

        with self._lock:
            self._results_by_job_id[job_id] = payload
            # Keep memory bounded for long sessions.
            if len(self._results_by_job_id) > 20:
                stale_key = next(iter(self._results_by_job_id.keys()))
                if stale_key != job_id:
                    self._results_by_job_id.pop(stale_key, None)
            self._pending_jobs.pop(job_id, None)

        pending.event.set()

    def _build_payload(self, job_id: str, image_bgr: np.ndarray, msg: DetectionResultVLM) -> Dict:
        objects: List[Dict] = []

        for obj in msg.objects:
            attributes = [{'key': kv.key, 'value': kv.value} for kv in obj.attributes]
            relations = [
                {
                    'type': rel.type,
                    'target_object_id': int(rel.target_object_id),
                    'target_label': rel.target_label,
                }
                for rel in obj.relations
            ]
            bbox = [{'x': float(p.x), 'y': float(p.y), 'z': float(p.z)} for p in obj.bounding_box]
            segment = [{'x': float(p.x), 'y': float(p.y), 'z': float(p.z)} for p in obj.segment]

            objects.append(
                {
                    'object_id': int(obj.object_id),
                    'label': obj.label,
                    'bounding_box': bbox,
                    'segment': segment,
                    'attributes': attributes,
                    'relations': relations,
                }
            )

        annotated = render_detection_overlay(
            image_bgr,
            objects,
            msg.processing_status,
            msg.error_message,
        )

        ok_encoded, encoded = cv2.imencode('.png', annotated)
        if not ok_encoded:
            raise RuntimeError('Failed to encode annotated image')

        png_bytes = encoded.tobytes()
        image_b64 = base64.b64encode(png_bytes).decode('ascii')

        return {
            'job_id': job_id,
            'processing_status': msg.processing_status,
            'error_message': msg.error_message,
            'latency': {
                'gemini_api_latency_ms': float(msg.gemini_api_latency_ms),
                'sam3_latency_ms': float(msg.sam3_latency_ms),
                'total_latency_ms': float(msg.total_latency_ms),
            },
            'objects': objects,
            'relation_count': sum(len(o['relations']) for o in objects),
            'annotated_image_base64': image_b64,
            'annotated_image_mime': 'image/png',
            'annotated_image_bytes_base64': image_b64,
            'updated_at': time.time(),
        }


def create_app(bridge: VisionTesterBridge) -> Flask:
    share_dir = get_package_share_directory('ros2_gemini_vision_tester')
    app = Flask(
        __name__,
        template_folder=os.path.join(share_dir, 'templates'),
        static_folder=os.path.join(share_dir, 'static'),
    )

    @app.get('/')
    def index():
        return render_template('index.html')

    @app.get('/api/status')
    def status():
        latest = bridge.latest_result()
        if latest is None:
            return jsonify({'ready': True, 'has_result': False})
        return jsonify(
            {
                'ready': True,
                'has_result': True,
                'job_id': latest['job_id'],
                'processing_status': latest['processing_status'],
                'object_count': len(latest['objects']),
                'relation_count': latest['relation_count'],
                'latency': latest['latency'],
                'updated_at': latest['updated_at'],
            }
        )

    @app.post('/api/process')
    def process_image():
        if 'image' not in request.files:
            return jsonify({'ok': False, 'error': 'No file field named image provided'}), 400

        uploaded = request.files['image']
        if uploaded.filename == '':
            return jsonify({'ok': False, 'error': 'No image file selected'}), 400

        timeout_sec = float(request.form.get('timeout_sec', os.getenv('TESTER_WAIT_TIMEOUT', '120')))

        file_bytes = uploaded.read()
        np_data = np.frombuffer(file_bytes, dtype=np.uint8)
        image_bgr = cv2.imdecode(np_data, cv2.IMREAD_COLOR)
        if image_bgr is None:
            return jsonify({'ok': False, 'error': 'Could not decode image. Use PNG/JPG.'}), 400

        max_dim = int(os.getenv('TESTER_MAX_IMAGE_DIM', '1920'))
        h, w = image_bgr.shape[:2]
        scale = min(1.0, max_dim / float(max(h, w)))
        if scale < 1.0:
            image_bgr = cv2.resize(image_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

        try:
            payload = bridge.publish_and_wait(image_bgr, timeout_sec=timeout_sec)
        except Exception as exc:
            return jsonify({'ok': False, 'error': str(exc), 'trace': traceback.format_exc()}), 504

        return jsonify({'ok': True, 'result': payload})

    @app.get('/api/result/<job_id>')
    def result_details(job_id: str):
        payload = bridge.result_by_job(job_id)
        if payload is None:
            return jsonify({'ok': False, 'error': f'Unknown job_id: {job_id}'}), 404
        return jsonify({'ok': True, 'result': payload})

    return app


def main(args=None):
    rclpy.init(args=args)
    bridge = VisionTesterBridge()

    spin_thread = threading.Thread(target=rclpy.spin, args=(bridge,), daemon=True)
    spin_thread.start()

    app = create_app(bridge)

    host = os.getenv('WEB_HOST', '0.0.0.0')
    port = int(os.getenv('WEB_PORT', '8080'))

    try:
        app.run(host=host, port=port, debug=False, threaded=True)
    finally:
        bridge.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
