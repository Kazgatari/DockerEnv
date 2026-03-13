import colorsys
from typing import Dict, List, Tuple

import cv2
import numpy as np


def _color_for_object_id(object_id: int) -> Tuple[int, int, int]:
    hue = ((object_id * 37) % 360) / 360.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 0.95)
    return int(b * 255), int(g * 255), int(r * 255)


def _bbox_from_points(points: List[Dict[str, float]]) -> Tuple[int, int, int, int]:
    if len(points) < 2:
        return 0, 0, 0, 0
    x1 = int(round(points[0]['x']))
    y1 = int(round(points[0]['y']))
    x2 = int(round(points[1]['x']))
    y2 = int(round(points[1]['y']))
    return x1, y1, x2, y2


def _center_from_bbox(bbox: Tuple[int, int, int, int]) -> Tuple[int, int]:
    x1, y1, x2, y2 = bbox
    return int((x1 + x2) / 2), int((y1 + y2) / 2)


def render_detection_overlay(
    base_image_bgr: np.ndarray,
    objects: List[Dict],
    processing_status: str,
    error_message: str,
) -> np.ndarray:
    annotated = base_image_bgr.copy()
    h, w = annotated.shape[:2]

    # First pass: paint semi-transparent segmentation masks.
    for obj in objects:
        color = _color_for_object_id(obj['object_id'])
        polygon = obj.get('segment', [])
        if len(polygon) < 3:
            continue

        pts = np.array(
            [[int(round(p['x'])), int(round(p['y']))] for p in polygon], dtype=np.int32
        )
        if pts.size == 0:
            continue

        overlay = annotated.copy()
        cv2.fillPoly(overlay, [pts], color)
        annotated = cv2.addWeighted(overlay, 0.24, annotated, 0.76, 0)

    # Precompute bboxes for relationship drawing.
    bbox_by_id: Dict[int, Tuple[int, int, int, int]] = {}
    for obj in objects:
        bbox_by_id[obj['object_id']] = _bbox_from_points(obj.get('bounding_box', []))

    # Second pass: draw bboxes + labels.
    for obj in objects:
        object_id = obj['object_id']
        label = obj.get('label', 'unknown')
        color = _color_for_object_id(object_id)
        x1, y1, x2, y2 = bbox_by_id[object_id]

        x1 = max(0, min(w - 1, x1))
        x2 = max(0, min(w - 1, x2))
        y1 = max(0, min(h - 1, y1))
        y2 = max(0, min(h - 1, y2))

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        tag = f"#{object_id} {label}"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        tx = x1
        ty = max(th + 6, y1 - 8)
        cv2.rectangle(annotated, (tx - 2, ty - th - 4), (tx + tw + 6, ty + 4), color, -1)
        cv2.putText(
            annotated,
            tag,
            (tx, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (15, 15, 15),
            2,
            cv2.LINE_AA,
        )

    # Third pass: draw spatial relation links.
    for obj in objects:
        src_id = obj['object_id']
        src_bbox = bbox_by_id.get(src_id)
        if src_bbox is None:
            continue
        src_center = _center_from_bbox(src_bbox)

        for rel in obj.get('relations', []):
            dst_id = rel.get('target_object_id')
            if dst_id not in bbox_by_id:
                continue
            dst_center = _center_from_bbox(bbox_by_id[dst_id])
            cv2.line(annotated, src_center, dst_center, (255, 214, 10), 2, cv2.LINE_AA)

            rel_type = rel.get('type', 'rel')
            mid_x = int((src_center[0] + dst_center[0]) / 2)
            mid_y = int((src_center[1] + dst_center[1]) / 2)
            cv2.putText(
                annotated,
                rel_type,
                (mid_x + 4, mid_y - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (245, 245, 245),
                2,
                cv2.LINE_AA,
            )

    footer = f"status: {processing_status}"
    if error_message:
        footer += f" | error: {error_message}"

    cv2.rectangle(annotated, (0, h - 32), (w, h), (23, 27, 34), -1)
    cv2.putText(
        annotated,
        footer[:140],
        (10, h - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (230, 230, 230),
        1,
        cv2.LINE_AA,
    )

    return annotated
