#!/usr/bin/env python3
"""
ROS2 Gemini Vision Node - High-performance vision pipeline for object detection and segmentation.

Pipeline:
  1. Subscribe to camera images (non-blocking queue)
  2. Send to Gemini API for object detection (2-4 concurrent workers)
  3. Pass results + image to SAM3 for open-vocabulary segmentation (1 GPU worker)
  4. Match masks to bboxes by centroid distance
  5. Assign global object IDs and publish DetectionResult messages
"""

import os
import sys
import time
import json
import logging
import queue
import threading
import base64
from typing import Dict, List, Tuple, Optional, Any
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import traceback

import cv2
import torch
import numpy as np
import google.generativeai as genai
from transformers import Sam3Processor, Sam3Model
from PIL import Image
import rclpy
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from sensor_msgs.msg import Image as ImageMsg
from builtin_interfaces.msg import Time as TimeMsg
from geometry_msgs.msg import Point32

# Import custom message types (will be available after colcon build)
from diagnostic_msgs.msg import KeyValue
from gemini_vision_msgs.msg import (
    SpatialRelationVLM,
    DetectedObjectVLM, DetectionResultVLM
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='[%(levelname)s] [%(name)s] %(asctime)s - %(message)s'
)
logger = logging.getLogger(__name__)


class GeminiVisionNode(Node):
    """Main ROS2 node for Gemini-SAM3 vision pipeline."""
    
    def __init__(self):
        super().__init__('gemini_vision_node')
        
        # Read environment variables
        self.google_api_key = os.getenv('GOOGLE_API_KEY')
        self.gemini_model = os.getenv('GEMINI_MODEL', 'gemma-3-27b-it')
        self.sam3_model_name = os.getenv('SAM3_MODEL', 'facebook/sam3')
        self.hf_token = os.getenv('HF_TOKEN')
        
        # Configuration variables
        self.image_queue_size = int(os.getenv('IMAGE_QUEUE_SIZE', '20'))
        self.api_queue_size = int(os.getenv('API_QUEUE_SIZE', '20'))
        self.api_worker_count = int(os.getenv('API_WORKER_COUNT', '3'))
        self.api_timeout = float(os.getenv('API_TIMEOUT_SECONDS', '60.0'))
        self.sam3_conf_threshold = float(os.getenv('SAM3_CONFIDENCE_THRESHOLD', '0.4'))
        self.sam3_mask_threshold = float(os.getenv('SAM3_MASK_THRESHOLD', '0.5'))
        
        # Topic configuration
        self.input_topic = os.getenv('INPUT_TOPIC', '/camera/color/image_raw')
        self.output_topic = os.getenv('OUTPUT_TOPIC', '/gemini_vision/detections')

        # Prompt customization for Gemini output schema and rules
        self.prompt_attributes = self._load_prompt_attributes()
        self.prompt_rules = self._load_prompt_rules()
        self.gemini_prompt = self._build_gemini_prompt()
        
        # Validate API key
        if not self.google_api_key:
            raise ValueError('GOOGLE_API_KEY environment variable not set')
        
        # Initialize Gemini client
        genai.configure(api_key=self.google_api_key)
        self.gemini_client = genai.GenerativeModel(
            model_name=self.gemini_model,
            generation_config={
                'temperature': 0.1,
                'top_p': 0.95,
                'max_output_tokens': 2048,
            }
        )
        logger.info(f"Initialized Gemini client with model: {self.gemini_model}")
        
        # Load SAM3 model using Transformers
        logger.info(f"Loading SAM3 model: {self.sam3_model_name} (Transformers)...")
        try:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            # Using the model name from environment and passing HF token
            self.sam3_processor = Sam3Processor.from_pretrained(self.sam3_model_name, token=self.hf_token)
            self.sam3_model = Sam3Model.from_pretrained(self.sam3_model_name, token=self.hf_token).to(self.device)
            logger.info(f"SAM3 model loaded successfully on {self.device}")
        except Exception as e:
            logger.error(f"Failed to load SAM3 model: {e}")
            raise
        
        # Flag for worker termination
        self._running = True
        
        # Global object ID counter (session-scoped, ephemeral)
        self.object_id_counter = 0
        self.id_counter_lock = threading.Lock()
        
        # Processing queues with configurable sizes
        self.image_queue = queue.Queue(maxsize=self.image_queue_size)
        self.api_result_queue = queue.Queue(maxsize=self.api_queue_size)  # Increased to match image queue
        self.final_result_queue = queue.Queue(maxsize=5)
        
        # Rate limiting state for Gemini API
        self.rate_limit_lock = threading.Lock()
        self.rate_limit_backoff = 1.0  # Start with 1 second backoff
        self.rate_limit_active = False
        
        # Thread pool executor for worker threads
        self.thread_pool = ThreadPoolExecutor(max_workers=self.api_worker_count + 3)  # API workers + 1 SAM3 + 1 Publisher + 1 Monitor
        
        # ROS2 subscriptions and publishers with callback groups
        cb_group = MutuallyExclusiveCallbackGroup()
        self.image_subscription = self.create_subscription(
            ImageMsg,
            self.input_topic,
            self.image_callback,
            qos_profile=10,
            callback_group=cb_group
        )
        
        pub_cb_group = ReentrantCallbackGroup()
        self.detection_publisher = self.create_publisher(
            DetectionResultVLM,
            self.output_topic,
            qos_profile=10,
            callback_group=pub_cb_group
        )
        
        logger.info(f"ROS2 node initialized - subscribed to {self.input_topic}")
        logger.info(f"Publishing to {self.output_topic}")
        logger.info(
            f"Prompt config - attributes: {len(self.prompt_attributes)}, "
            f"rules: {len(self.prompt_rules)}"
        )
        
        # Start worker threads
        self._start_workers()
    
    def stop_workers(self):
        """Signal workers to stop and shutdown thread pool."""
        self._running = False
        self.thread_pool.shutdown(wait=True)

    def _start_workers(self):
        """Start all worker threads."""
        # API workers (3 concurrent requests)
        for i in range(self.api_worker_count):
            self.thread_pool.submit(self._api_worker, worker_id=i)
        
        # SAM3 worker (1x, GPU-bound)
        self.thread_pool.submit(self._sam3_worker)
        
        # Publisher worker (1x, non-blocking)
        self.thread_pool.submit(self._publisher_worker)
        
        # Monitoring worker (logs queue depths)
        self.thread_pool.submit(self._monitor_worker)
        
        logger.info("Worker threads started (3 API + 1 SAM3 + 1 Publisher + 1 Monitor)")
    
    def image_callback(self, msg: ImageMsg):
        """
        ROS2 image subscription callback - non-blocking enqueue.
        Called when image arrives on /camera/color/image_raw.
        """
        try:
            self.image_queue.put_nowait(msg)
        except queue.Full:
            # Queue is full, wait for space (don't drop images)
            logger.warning(f"Image queue full ({self.image_queue.qsize()}/{self.image_queue.maxsize}), waiting...")
            try:
                self.image_queue.put(msg, timeout=30)
            except queue.Full:
                logger.error("Image queue still full after 30s timeout, dropping oldest image")
                try:
                    self.image_queue.get_nowait()  # Remove oldest
                    self.image_queue.put_nowait(msg)  # Add new
                except queue.Empty:
                    pass
    
    def _get_next_object_id(self) -> int:
        """Get next unique object ID (thread-safe)."""
        with self.id_counter_lock:
            self.object_id_counter += 1
            return self.object_id_counter
    
    def _api_worker(self, worker_id: int):
        """
        API worker thread - sends images to Gemini API.
        Handles rate limiting with exponential backoff.
        """
        logger.info(f"API Worker {worker_id} started")
        
        while self._running:
            try:
                # Get image from queue
                image_msg = self.image_queue.get(timeout=1.0)
                
                # Check rate limit
                with self.rate_limit_lock:
                    if self.rate_limit_active:
                        logger.warning(f"API Worker {worker_id}: Rate limit active, backoff {self.rate_limit_backoff}s")
                        time.sleep(self.rate_limit_backoff)
                
                # Process image through Gemini API
                api_result = self._call_gemini_api(image_msg)
                
                # Reset rate limit backoff on success
                with self.rate_limit_lock:
                    if self.rate_limit_active:
                        self.rate_limit_active = False
                        self.rate_limit_backoff = 1.0
                        logger.info("Rate limit cleared, resuming API calls")
                
                # Put result in next queue with image
                # Retry loop to ensure we don't drop expensive API results if SAM3 is busy
                while self._running:
                    try:
                        self.api_result_queue.put((image_msg, api_result), timeout=1.0)
                        break
                    except queue.Full:
                        continue
                
            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"API Worker {worker_id} error: {e}\n{traceback.format_exc()}")
                # Check if rate limit error
                if '429' in str(e) or 'rate' in str(e).lower():
                    with self.rate_limit_lock:
                        self.rate_limit_active = True
                        self.rate_limit_backoff = min(self.rate_limit_backoff * 2, 60.0)  # Cap at 60s
    
    def _call_gemini_api(self, image_msg: ImageMsg) -> Dict:
        """
        Call Gemini API with vision prompt for object detection.
        Returns: dict with 'objects', 'labels', 'latency_ms', 'timestamp'
        """
        start_time = time.time()
        
        try:
            # Convert ROS image to PIL Image
            pil_image = self._ros_image_to_pil(image_msg)
            
            prompt = self.gemini_prompt
            
            # Call Gemini API
            response = self.gemini_client.generate_content(
                [prompt, pil_image],
                request_options={'timeout': self.api_timeout}
            )
            
            if not response.text:
                logger.warning("Gemini API returned empty response")
                return {
                    'objects': [],
                    'labels': [],
                    'latency_ms': (time.time() - start_time) * 1000,
                    'timestamp': image_msg.header.stamp,
                    'status': 'error',
                    'error': 'Empty response from API'
                }
            
            # Parse JSON response
            response_text = response.text.strip()
            if response_text.startswith('```json'):
                response_text = response_text[7:]
            if response_text.endswith('```'):
                response_text = response_text[:-3]
            response_text = response_text.strip()
            
            parsed = json.loads(response_text)
            
            # Extract objects and labels
            objects = parsed.get('objects', [])
            labels = [obj.get('label', 'unknown') for obj in objects]
            
            latency_ms = (time.time() - start_time) * 1000
            logger.info(f"Gemini API: {len(objects)} objects detected in {latency_ms:.1f}ms")
            
            return {
                'objects': objects,
                'labels': labels,
                'latency_ms': latency_ms,
                'timestamp': image_msg.header.stamp,
                'status': 'success',
                'error': None
            }
            
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse Gemini response as JSON: {e}")
            latency_ms = (time.time() - start_time) * 1000
            return {
                'objects': [],
                'labels': [],
                'latency_ms': latency_ms,
                'timestamp': image_msg.header.stamp,
                'status': 'error',
                'error': f'JSON parse error: {str(e)}'
            }
        except Exception as e:
            logger.error(f"Gemini API error: {e}")
            if '429' in str(e):
                raise  # Re-raise rate limit errors
            latency_ms = (time.time() - start_time) * 1000
            return {
                'objects': [],
                'labels': [],
                'latency_ms': latency_ms,
                'timestamp': image_msg.header.stamp,
                'status': 'error',
                'error': str(e)
            }
    
    def _ros_image_to_pil(self, ros_image: ImageMsg) -> Image.Image: #manual conversion instead of cv_bridge
        """Convert ROS Image message to PIL Image manually (bypassing cv_bridge)."""
        try:
            # Map encoding to channels and conversion needs
            encoding = ros_image.encoding.lower()
            if encoding == 'rgb8':
                channels = 3
                swap_channels = False
            elif encoding == 'bgr8':
                channels = 3
                swap_channels = True
            elif encoding == 'mono8':
                channels = 1
                swap_channels = False
            else:
                # Fallback: assume RGB8 if unknown but structure matches
                if ros_image.step == ros_image.width * 3:
                    channels = 3
                    swap_channels = False
                    logger.warning(f"Unknown encoding '{encoding}', assuming RGB8")
                else:
                    raise ValueError(f"Unsupported encoding: {encoding}")

            # Create numpy array directly from buffer (avoids cv_bridge numpy version conflict)
            dtype = np.uint8
            img_data = np.frombuffer(ros_image.data, dtype=dtype)

            # Reshape to (H, W, C)
            if channels > 1:
                img_data = img_data.reshape((ros_image.height, ros_image.width, channels))
            else:
                img_data = img_data.reshape((ros_image.height, ros_image.width))

            # Swap BGR -> RGB if necessary
            if swap_channels:
                img_data = img_data[..., ::-1]

            return Image.fromarray(img_data)

        except Exception as e:
            logger.error(f"Failed to convert ROS image to PIL: {e}")
            raise
    
    def _sam3_worker(self):
        """
        SAM3 worker thread - extracts segmentation masks using open-vocabulary detection.
        Uses labels from Gemini API output to guide SAM3.
        """
        logger.info("SAM3 Worker started (GPU-bound, 1x)")
        
        while self._running:
            try:
                image_msg, api_result = self.api_result_queue.get(timeout=1.0)
                
                if api_result['status'] != 'success' or not api_result['objects']:
                    # API failed or no objects detected, pass through
                    while self._running:
                        try:
                            self.final_result_queue.put((image_msg, api_result, []), timeout=1.0)
                            break
                        except queue.Full:
                            continue
                    continue
                
                start_time = time.time()
                
                # Convert ROS image for SAM3
                pil_image = self._ros_image_to_pil(image_msg)
                image_array = np.array(pil_image)
                
                # Get labels from API for open-vocabulary detection
                labels = api_result['labels']
                
                # Call SAM3 with labels
                masks = self._call_sam3_with_labels(image_array, labels)
                
                latency_ms = (time.time() - start_time) * 1000
                logger.info(f"SAM3: Generated masks for {len(masks)} objects in {latency_ms:.1f}ms")
                
                # Store latency in api_result for later use
                api_result['sam3_latency_ms'] = latency_ms
                
                while self._running:
                    try:
                        self.final_result_queue.put((image_msg, api_result, masks), timeout=1.0)
                        break
                    except queue.Full:
                        continue
                
            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"SAM3 Worker error: {e}\n{traceback.format_exc()}")
    
    def _call_sam3_with_labels(self, image: np.ndarray, labels: List[str]) -> List[np.ndarray]:
        """
        Call SAM3 for semantic segmentation using text prompts from Gemini API.
        Uses Hugging Face Transformers Sam3Model.
        
        Args:
            image: Input image as numpy array (H, W, 3)
            labels: List of object labels to segment
            
        Returns:
            List of binary masks (one per label), same order as labels
        """
        try:
            if not labels:
                return []
            
            pil_image = Image.fromarray(image)
            
            # Prepare inputs - batching image for each label
            # We duplicate the image for each label to create a batch for the processor
            images_batch = [pil_image] * len(labels)
            
            inputs = self.sam3_processor(
                images=images_batch, 
                text=labels, 
                return_tensors="pt"
            ).to(self.device)
            
            # Inference
            with torch.no_grad():
                outputs = self.sam3_model(**inputs)
            
            # Post-process
            # Use original sizes from inputs if available, else calculate
            if "original_sizes" in inputs:
                target_sizes = inputs["original_sizes"]
                if isinstance(target_sizes, torch.Tensor):
                    target_sizes = target_sizes.tolist()
            else:
                target_sizes = [pil_image.size[::-1]] * len(labels) # (H, W)
            
            results = self.sam3_processor.post_process_instance_segmentation(
                outputs,
                threshold=self.sam3_conf_threshold,
                mask_threshold=self.sam3_mask_threshold,
                target_sizes=target_sizes
            )
            
            masks = []
            for res in results:
                # res['masks'] is typically (N, H, W)
                # res['scores'] is (N,)
                if len(res['masks']) > 0:
                    # Select mask with highest score
                    best_idx = torch.argmax(res['scores']).item()
                    mask = res['masks'][best_idx]
                    
                    if isinstance(mask, torch.Tensor):
                        mask = mask.cpu().numpy()
                    
                    # Convert to uint8 binary mask (0-255)
                    mask_uint8 = (mask * 255).astype(np.uint8)
                    masks.append(mask_uint8)
                else:
                    masks.append(np.zeros((image.shape[0], image.shape[1]), dtype=np.uint8))
            
            return masks
            
        except Exception as e:
            logger.error(f"SAM3 inference error: {e}\n{traceback.format_exc()}")
            # Return empty masks for all labels on error
            return [np.zeros((image.shape[0], image.shape[1]), dtype=np.uint8) for _ in labels]
    
    def _publisher_worker(self):
        """
        Publisher worker thread - creates ROS messages and publishes detections.
        Matches masks to bboxes, assigns IDs, remaps relations.
        """
        logger.info("Publisher Worker started")
        
        while self._running:
            try:
                image_msg, api_result, masks = self.final_result_queue.get(timeout=1.0)
                
                # Create DetectionResult message
                detection_result = self._create_detection_result(
                    image_msg, api_result, masks
                )
                
                # Publish
                self.detection_publisher.publish(detection_result)
                
                logger.info(f"Published {len(detection_result.objects)} objects to /gemini_vision/detections")
                
            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"Publisher Worker error: {e}\n{traceback.format_exc()}")
    
    def _create_detection_result(
        self,
        image_msg: ImageMsg,
        api_result: Dict,
        masks: List[np.ndarray]
    ) -> DetectionResultVLM:
        """
        Create ROS DetectionResult message from API results and masks.
        Prefers SAM3 bbox over Gemini bbox when mask is available.
        Handles ID assignment, mask matching, and relationship remapping.
        """
        detection_result = DetectionResultVLM()
        detection_result.header = image_msg.header
        detection_result.gemini_api_latency_ms = api_result['latency_ms']
        detection_result.sam3_latency_ms = api_result.get('sam3_latency_ms', 0.0)
        
        if api_result['status'] != 'success':
            detection_result.processing_status = api_result['status']
            detection_result.error_message = api_result.get('error', 'Unknown error')
            detection_result.total_latency_ms = (
                detection_result.gemini_api_latency_ms +
                detection_result.sam3_latency_ms
            )
            return detection_result
        
        detection_result.processing_status = 'success'
        
        # Create mapping from label to object IDs in this image (for relationships)
        label_to_ids = {}  # label -> list of object IDs
        
        # Process each detected object
        for idx, (api_obj, mask) in enumerate(zip(api_result['objects'], masks)):
            # Filter out objects without valid segmentation masks
            if mask is None or mask.size == 0 or np.max(mask) == 0:
                logger.warning(f"Dropping object '{api_obj.get('label', 'unknown')}' - no segmentation mask found")
                continue

            detected_obj = DetectedObjectVLM()
            detected_obj.object_id = self._get_next_object_id()
            detected_obj.label = api_obj.get('label', 'unknown')
            #TODO: Remove code if only using SAM3 bbox (more accurate))
            """Dropped gemini bbox ==> prefer SAM3
            # Parse Gemini bbox (percentile coordinates 0-999)
            # Convert to Pixel coordinates to match SAM3 output
            img_w = float(image_msg.width)
            img_h = float(image_msg.height)
            bbox_values = api_obj.get('bounding_box', [0, 0, 0, 0])
            
            x1_gemini = (float(bbox_values[0]) / 1000.0 * img_w) if len(bbox_values) > 0 else 0.0
            y1_gemini = (float(bbox_values[1]) / 1000.0 * img_h) if len(bbox_values) > 1 else 0.0
            x2_gemini = (float(bbox_values[2]) / 1000.0 * img_w) if len(bbox_values) > 2 else img_w
            y2_gemini = (float(bbox_values[3]) / 1000.0 * img_h) if len(bbox_values) > 3 else img_h
            """
            # Check if SAM3 mask exists - if so, extract bbox from mask and prefer it
            x1, y1, x2, y2 = 0,0,0,0 #x1_gemini, y1_gemini, x2_gemini, y2_gemini
            
            if mask is not None and mask.size > 0:
                # Extract bbox from SAM3 mask
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    # Get largest contour by area
                    contour = max(contours, key=cv2.contourArea)
                    x_min, y_min, w, h = cv2.boundingRect(contour)
                    x_max, y_max = x_min + w, y_min + h
                    
                    # SAM3 bbox is more accurate - use it (in pixel coordinates)
                    x1, y1, x2, y2 = float(x_min), float(y_min), float(x_max), float(y_max)
                    logger.debug(f"Using SAM3 bbox for '{detected_obj.label}': ({x1}, {y1}) to ({x2}, {y2})")
            
            # Create Point32 array for bounding box: [top_left(x1,y1), bottom_right(x2,y2)]
            detected_obj.bounding_box = [
                Point32(x=x1, y=y1, z=0.0),  # top_left
                Point32(x=x2, y=y2, z=0.0),  # bottom_right
            ]
            
            # Add attributes
            attrs = self._normalize_attributes(api_obj.get('attributes', []))
            for key, value in attrs:
                attr = KeyValue(key=key, value=str(value) if value else '')
                detected_obj.attributes.append(attr)
            
            # Extract segmentation mask contour as Point32 polygon (pixel coordinates)
            if mask is not None and mask.size > 0:
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                segment_points = []
                if contours:
                    # Get largest contour by area
                    contour = max(contours, key=cv2.contourArea)
                    # Convert contour points to Point32 (pixel coordinates, not normalized)
                    for point in contour:
                        x, y = int(point[0][0]), int(point[0][1])
                        segment_points.append(Point32(x=float(x), y=float(y), z=0.0))
                detected_obj.segment = segment_points
            
            # Store ID mapping for relationships
            if detected_obj.label not in label_to_ids:
                label_to_ids[detected_obj.label] = []
            label_to_ids[detected_obj.label].append(detected_obj.object_id)
            
            detection_result.objects.append(detected_obj)
        
        # Second pass: remap relations from label-based to ID-based (same-image only)
        for obj_idx, api_obj in enumerate(api_result['objects']):
            if obj_idx >= len(detection_result.objects):
                break
            
            ros_obj = detection_result.objects[obj_idx]
            api_relations = api_obj.get('relations', [])
            
            for api_rel in api_relations:
                target_label = api_rel.get('target', '')
                rel_type = api_rel.get('type', 'unknown')
                
                # Find target object ID in same image
                if target_label in label_to_ids and label_to_ids[target_label]:
                    # Use first matching ID (could improve with centroid matching)
                    target_id = label_to_ids[target_label][0]
                    
                    spatial_rel = SpatialRelationVLM(
                        type=rel_type,
                        target_object_id=target_id,
                        target_label=target_label
                    )
                    ros_obj.relations.append(spatial_rel)
                else:
                    logger.warning(
                        f"Relation target '{target_label}' not found in image "
                        f"(object '{ros_obj.label}' id {ros_obj.object_id})"
                    )
        
        detection_result.total_latency_ms = (
            detection_result.gemini_api_latency_ms +
            detection_result.sam3_latency_ms
        )
        
        return detection_result
    
    def _monitor_worker(self):
        """Monitor worker thread - logs queue depths and pipeline metrics."""
        logger.info("Monitor Worker started")
        
        while self._running:
            try:
                time.sleep(5)  # Log every 5 seconds
                
                img_depth = self.image_queue.qsize()
                api_depth = self.api_result_queue.qsize()
                result_depth = self.final_result_queue.qsize()
                
                logger.info(
                    f"Queue depths - Image: {img_depth}/{self.image_queue.maxsize}, "
                    f"API: {api_depth}/{self.api_result_queue.maxsize}, "
                    f"Result: {result_depth}/{self.final_result_queue.maxsize}"
                )
                
                # Warn if queues are getting full
                if img_depth > self.image_queue.maxsize * 0.8:
                    logger.warning("Image queue approaching capacity!")
                if api_depth > self.api_result_queue.maxsize * 0.8:
                    logger.warning("API result queue approaching capacity!")
                if result_depth > self.final_result_queue.maxsize * 0.8:
                    logger.warning("Final result queue approaching capacity!")
                
            except Exception as e:
                logger.error(f"Monitor Worker error: {e}")

#Prompt config section
    def _load_prompt_attributes(self) -> List[Tuple[str, str]]:
        """
        Load expected attributes for the Gemini prompt.
        Supported formats:
          1) PROMPT_ATTRIBUTES_JSON='[{"key":"color","value":"color_value"}]'
          2) PROMPT_ATTRIBUTES_JSON='{"color":"color_value","material":"material_value"}'
          3) PROMPT_ATTRIBUTES_CSV='color,material,state' (value defaults to empty string)
        """
        default_attributes = [('color', 'color_value')]

        attrs_json = os.getenv('PROMPT_ATTRIBUTES_JSON', '').strip()
        if attrs_json:
            try:
                parsed = json.loads(attrs_json)
                normalized = self._normalize_attributes(parsed)
                if normalized:
                    return normalized
                logger.warning('PROMPT_ATTRIBUTES_JSON parsed but no valid attributes found, using defaults')
            except Exception as exc:
                logger.warning(f'Invalid PROMPT_ATTRIBUTES_JSON, using defaults: {exc}')

        attrs_csv = os.getenv('PROMPT_ATTRIBUTES_CSV', '').strip()
        if attrs_csv:
            csv_attributes = []
            for key in attrs_csv.split(','):
                clean_key = key.strip()
                if clean_key:
                    csv_attributes.append((clean_key, ''))
            if csv_attributes:
                return csv_attributes

        return default_attributes

    def _load_prompt_rules(self) -> List[str]:
        """
        Load rules for the Gemini prompt.
        Supported formats:
          1) PROMPT_RULES_JSON='["rule 1", "rule 2"]'
          2) PROMPT_RULES_TEXT='rule 1||rule 2' (delimiter: ||)
        """
        default_rules = [
            'Bounding box coordinates are percentile values from 0 to 999 (0 = top/left, 999 = bottom/right)',
            'Include empty string "" for unknown attributes',
            'Relations describe spatial relationships like: "on", "under", "attached_to", "in", "at", "part_of"',
            'Attributes must be an array of key/value pairs',
            'Response must be parseable JSON only',
        ]

        rules_json = os.getenv('PROMPT_RULES_JSON', '').strip()
        if rules_json:
            try:
                parsed = json.loads(rules_json)
                if isinstance(parsed, list):
                    normalized = [str(rule).strip() for rule in parsed if str(rule).strip()]
                    if normalized:
                        return normalized
                logger.warning('PROMPT_RULES_JSON parsed but did not contain a valid list, using defaults')
            except Exception as exc:
                logger.warning(f'Invalid PROMPT_RULES_JSON, using defaults: {exc}')

        rules_text = os.getenv('PROMPT_RULES_TEXT', '').strip()
        if rules_text:
            split_rules = [rule.strip() for rule in rules_text.split('||') if rule.strip()]
            if split_rules:
                return split_rules

        return default_rules

    def _build_gemini_prompt(self) -> str:
        """Build prompt text using dynamic attributes and rule lists from env vars."""
        attribute_entries = []
        for key, value in self.prompt_attributes:
            attribute_entries.append({'key': key, 'value': value})
        prompt_schema = {
            'objects': [
                {
                    'label': 'object_name',
                    'attributes': attribute_entries,
                    'relations': [
                        {
                            'type': 'relation_type',
                            'target': 'related_object_name'
                        }
                    ]
                }
            ]
        }

        rules_lines = '\n'.join(f'- {rule}' for rule in self.prompt_rules)
        schema_json = json.dumps(prompt_schema, indent=2)

        return (
            'Analyze this image and detect all objects.\n\n'
            'CRITICAL: Your response must be valid JSON that can be parsed. '
            'Do not include any text before or after the JSON. '
            'Do not use "..." or truncate any values.\n\n'
            'Required JSON format:\n'
            f'{schema_json}\n\n'
            'Rules:\n'
            f'{rules_lines}\n'
        )

    def _normalize_attributes(self, raw_attrs: Any) -> List[Tuple[str, str]]:
        """Normalize attributes from dict/list forms into [(key, value), ...]."""
        normalized: List[Tuple[str, str]] = []

        if isinstance(raw_attrs, dict):
            for key, value in raw_attrs.items():
                clean_key = str(key).strip()
                if clean_key:
                    normalized.append((clean_key, str(value) if value is not None else ''))
            return normalized

        if isinstance(raw_attrs, list):
            for item in raw_attrs:
                if isinstance(item, dict):
                    key = str(item.get('key', '')).strip()
                    value = item.get('value', '')
                    if key:
                        normalized.append((key, str(value) if value is not None else ''))
                    continue

                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    key = str(item[0]).strip()
                    value = item[1]
                    if key:
                        normalized.append((key, str(value) if value is not None else ''))

            return normalized

        return normalized


def main(args=None):
    """Main entry point for ROS2 node."""
    rclpy.init(args=args)
    node = None
    
    try:
        node = GeminiVisionNode()
        
        # Use MultiThreadedExecutor to allow concurrent callback execution
        executor = MultiThreadedExecutor()
        rclpy.spin(node, executor=executor)
        
    except KeyboardInterrupt:
        logger.info("Shutting down node...")
    except Exception as e:
        logger.error(f"Fatal error: {e}\n{traceback.format_exc()}")
        return 1
    finally:
        if node:
            node.stop_workers()
        if rclpy.ok():
            rclpy.shutdown()
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
