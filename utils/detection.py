import cv2
import math
import numpy as np
from scipy.spatial import distance

class SpeedEstimator:
    def __init__(self, pixels_per_meter=10, fps=30, speed_limit=40):
        self.prev_centroids = {}
        self.pixels_per_meter = pixels_per_meter
        self.fps = fps
        self.speed_limit = speed_limit
        self.object_counter = 0

    def get_nearest_id(self, x, y, threshold=50):
        min_dist = float("inf")
        matched_id = None
        for oid, (px, py) in self.prev_centroids.items():
            d = distance.euclidean((x, y), (px, py))
            if d < min_dist and d < threshold:
                min_dist = d
                matched_id = oid
        return matched_id

    def update(self, detections):
        speeds = []
        new_centroids = {}

        for det in detections.get("predictions", []):
            if det["class"] != "bike":
                continue

            x, y = det["x"], det["y"]
            centroid = (x, y)

            object_id = self.get_nearest_id(x, y)
            if not object_id:
                object_id = f"obj_{self.object_counter}"
                self.object_counter += 1

            if object_id in self.prev_centroids:
                prev_x, prev_y = self.prev_centroids[object_id]
                dx = x - prev_x
                dy = y - prev_y
                pixel_distance = math.sqrt(dx**2 + dy**2)
                meters = pixel_distance / self.pixels_per_meter
                speed_mps = meters * self.fps
                speed_kmph = speed_mps * 3.6
                speeds.append({
                    "id": object_id,
                    "speed": round(speed_kmph, 2),
                    "x": int(x),
                    "y": int(y),
                    "violation": speed_kmph > self.speed_limit
                })

            new_centroids[object_id] = centroid

        self.prev_centroids = new_centroids
        return speeds

def draw_detections(img, detections, speeds=None, speed_limit=None):
    if not detections.get('predictions'):
        return img

    for det in detections['predictions']:
        x = int(det['x'] - det['width'] / 2)
        y = int(det['y'] - det['height'] / 2)
        w = int(det['width'])
        h = int(det['height'])
        label = det['class']
        conf = det['confidence']

        if "without_helmet" in label or "no_helmet" in label:
            color = (0, 0, 255)
        elif "with_helmet" in label:
            color = (0, 255, 0)
        elif "license_plate" in label:
            color = (255, 255, 0)
        else:
            color = (255, 0, 0)

        cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
        label_text = f"{label} {conf:.2f}"
        label_size, base_line = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(img, (x, y - label_size[1] - 10),
                      (x + label_size[0], y - 10),
                      color, -1)
        cv2.putText(img, label_text, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    if speeds:
        for sp in speeds:
            sx, sy, s = sp["x"], sp["y"], sp["speed"]
            text = f"{s:.1f} km/h"
            color = (0, 255, 0) if not sp["violation"] else (0, 0, 255)
            cv2.putText(img, text, (sx, sy + 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    return img

def analyze_violations(detections, speeds=None):
    if not detections.get('predictions'):
        return {
            "helmet_violation": False,
            "helmet_count": 0,
            "triple_seat": False,
            "triple_seat_count": 0,
            "license_plate_detected": False,
            "speed_violations": 0
        }

    predictions = detections['predictions']
    persons = [d for d in predictions if d['class'] == 'person']
    with_helmet = [d for d in predictions if d['class'] == 'with_helmet']
    without_helmet = [d for d in predictions if d['class'] in ['no_helmet', 'without_helmet']]
    license_plates = [d for d in predictions if d['class'] == 'license_plate']
    bikes = [d for d in predictions if d['class'] == 'bike']

    helmet_violation = len(without_helmet) > 0
    helmet_count = len(without_helmet)

    triple_seat_count = 0
    for bike in bikes:
        bike_x, bike_y = bike['x'], bike['y']
        nearby_persons = 0
        for person in persons:
            person_x, person_y = person['x'], person['y']
            if abs(bike_x - person_x) < 150 and abs(bike_y - person_y) < 150:
                nearby_persons += 1
        if nearby_persons >= 3:
            triple_seat_count += 1

    speed_violations = sum(1 for sp in speeds or [] if sp['violation'])

    return {
        "helmet_violation": helmet_violation,
        "helmet_count": helmet_count,
        "triple_seat": triple_seat_count > 0,
        "triple_seat_count": triple_seat_count,
        "license_plate_detected": len(license_plates) > 0,
        "speed_violations": speed_violations
    }
