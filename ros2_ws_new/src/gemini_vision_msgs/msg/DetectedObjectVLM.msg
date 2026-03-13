# Single detected object with bbox, label, attributes, relations, segment polygon, and ID
int32 object_id  # Global unique ID across all images in session
string label  # Object class name (e.g., "chair", "desk", "person")
geometry_msgs/Point32[] bounding_box  # Bounding box: [top_left(x1,y1), bottom_right(x2,y2)] - SAM3 bbox if mask found, else Gemini bbox
geometry_msgs/Point32[] segment  # Segmentation polygon points 
diagnostic_msgs/KeyValue[] attributes  # Standard key-value pairs for attributes
SpatialRelationVLM[] relations  # Relationships to other objects (same image only)
