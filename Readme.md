# Setup

1. Copy Dockerfile and ros2_ws_new into folder with docker-compose.yaml file
2. Copy gemini service from Docker-compose.md into docker-comnpose.yaml file
3. Add gemini_vision_msgs package to main ROS2 pipeline and build with colcon
4. Add .env file (or save directly into local env) and add:

   ```dotenv
   GOOGLE_API_KEY=AI...
   ```

   ```dotenv
   HF_TOKEN=hf_...
   ```
   1. Google API key can be obtained under: <https://aistudio.google.com/api-keys>
      1. **__WARNING:__** IF created Projekt does not state: "Free Tier" => Expenses may occur
      2. IF the Free Tier is used some **__API calls might get dropped__** (IF current traffic is busy)
   2. HF_TOKEN can be obtained under: <https://huggingface.co/settings/tokens>
      1. Make sure to first agree to facebook/SAM3 Licence : <https://huggingface.co/facebook/sam3>
5. Build container with: "docker-compose build --no-cache" 
   1. "--no-cache" is optional
  2. Make sure both ROS2 services run on the same Docker network (`ros2-net`) and use the same `ROS_DOMAIN_ID`
6. Start container with: "docker-compose up -d"
   1. "-d" is optional (for clear console => no logs)

## Visual test web container

1. Build both services:

  ```bash
  docker-compose build ros2-gemini-vision ros2-gemini-vision-tester
  ```

2. Start both services:

  ```bash
  docker-compose up -d ros2-gemini-vision ros2-gemini-vision-tester
  ```

3. Open the tester UI:

  ```text
  http://localhost:8080
  ```

  The tester service is exposed with Docker port mapping `8080:8080`.

4. Upload an image in the web UI. The tester service publishes the image to:

  ```text
  /camera/color/image_raw
  ```

5. Wait for inference. The tester receives results from:

  ```text
  /gemini_vision/detections
  ```

6. The UI overlays segmentation masks, bounding boxes with IDs/labels, and relation lines, and shows all attributes in a side panel. Use the download button to export the annotated result and upload another image to repeat.

# Implementation into main ROS2 pipeline

- Topics:
  - Input and output topics are inside environment declaration part on docker-compose.yaml file
- MSG input:
  - Type: RGB ROS "Image_Msg"
  - can directly subscribe to sensor input topic if Ram and Network are shared
- MSG output (*Read comments in MSG files for more info*)
  - output topic holds Detected object array with Processing metrics
    - Detected object:
      - **ID** (Global ID for relationship mapping)
      - **Label** (object label)
      - **bbox** (SAM3 segmentation bbox  => more accurate than VLM) (2 values)
      - **segment** (SAM3 segmentation bbox)
      - **Attributes** (Key, Value pairs => currently only "color, string")
      - **Spatial Relations\[\]** (Array of relations (IF Present))
        - **Relationtype** ("on","in","part_of"...)
        - **Target ID** (Global ID of Target Object)
        - **Target Label** (Label of Target Object)
        - **__WARNING__:** Prompt holds examples => Introduces bias (Add more examples or remove examples to test performance differences)

# Other
!!!Changed!!! Not entirely accurate, check new code segment
- Prompt: (Not optimized and bbox is currently taken from SAM3 for better accuracy)

  ```python
  '''Analyze this image and detect all objects.
  
  CRITICAL: Your response must be valid JSON that can be parsed. Do not include any text before or after the JSON. Do not use "..." or truncate any values.
  
  Required JSON format:
  {
    "objects": [
      {
        "bounding_box": [x_min, y_min, x_max, y_max],
        "label": "object_name",
        "attributes": {
          "color": "color_value"
        },
        "relations": [
          {
            "type": "relation_type",
            "target": "related_object_name"
          }
        ]
      }
    ]
  }
  
  Rules:
  - Bounding box coordinates are percentile values from 0 to 999 (0 = top/left, 999 = bottom/right)
  - Include empty string "" for unknown attributes
  - Relations describe spatial relationships like: "on", "under", "attached_to", "in", "at", "part_of"
  - Response must be parseable JSON only
  '''
  ```
- Possible Improvements:
  - Currently 3 threads for API => But on my machine current Bottleneck: Local SAM3
  - Queue can be full and images can be dropped 
  - No removels of structures (Wall, floor, ...)