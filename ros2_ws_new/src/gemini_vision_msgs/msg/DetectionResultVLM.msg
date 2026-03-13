# Complete detection result for a single image with multiple objects
std_msgs/Header header
DetectedObjectVLM[] objects  # List of detected objects

# Processing metrics
float32 gemini_api_latency_ms  # API inference time
float32 sam3_latency_ms  # SAM3 segmentation time
float32 total_latency_ms  # Total pipeline time
string processing_status  # "success", "partial", "api_error", "sam3_error"
string error_message  # Error details if processing_status != "success"
