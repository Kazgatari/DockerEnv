```dockercompose
  ros2-gemini-vision:
    image: ros2-gemini-vision:latest
    build:
      context: .
      dockerfile: Dockerfile.ros2-gemini-vision
    stdin_open: true
    tty: true
    volumes:
      - hf-cache:/root/.cache/huggingface # Cache for Hugging Face models REMOVE IF NO CACHE NEEDED
    environment: #API_WORKER_COUNT might need additional changes in main.py
      - GOOGLE_API_KEY=${GOOGLE_API_KEY}
      - GEMINI_MODEL=gemma-3-27b-it
      - SAM3_MODEL=facebook/sam3
      - HF_TOKEN=${HF_TOKEN}
      - ROS_DOMAIN_ID=0
      - IMAGE_QUEUE_SIZE=20
      - API_QUEUE_SIZE=20
      - API_TIMEOUT_SECONDS=60
      - API_WORKER_COUNT=3
      - SAM3_CONFIDENCE_THRESHOLD=0.45
      - SAM3_MASK_THRESHOLD=0.5
      - SAM3_TIMEOUT_SECONDS=30
      - INPUT_TOPIC=/camera/color/image_raw
      - OUTPUT_TOPIC=/gemini_vision/detections
    network_mode: host #required in main container as well (shares network between containers)
    ipc: host #required in main container as well (shares memory between containers)
    depends_on:
      - ros2-pipeline
    gpus: all
    shm_size: "8gb" # Increased for image processing (if more available, increase further)

  ros2-gemini-vision-tester:
    image: ros2-gemini-vision-tester:latest
    build:
      context: .
      dockerfile: Dockerfile.ros2-gemini-vision-tester
    stdin_open: true
    tty: true
    depends_on:
      - ros2-gemini-vision
    environment:
      - ROS_DOMAIN_ID=0
      - WEB_HOST=0.0.0.0
      - WEB_PORT=8080
      - TESTER_INPUT_TOPIC=/camera/color/image_raw
      - TESTER_OUTPUT_TOPIC=/gemini_vision/detections
      - TESTER_WAIT_TIMEOUT=120
      - TESTER_MAX_IMAGE_DIM=1920
    network_mode: host
    ipc: host
    shm_size: "2gb"
```