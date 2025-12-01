import cv2
from ultralytics import YOLO
import easyocr
from config import YOLO_WEIGHTS, OCR_LANGS, CONF_THRESH, K_DISTANCE_CONST

# Load models
print("Loading YOLO model...")
model = YOLO(YOLO_WEIGHTS)

print("Initializing OCR reader...")
ocr = easyocr.Reader(OCR_LANGS, gpu=False)

def detect_objects_single(frame, conf=CONF_THRESH):
    results = model.predict(source=frame, conf=conf, imgsz=640, verbose=False)
    detections = []
    if results and len(results) > 0:
        r = results[0]
        if hasattr(r, "boxes"):
            for b in r.boxes:
                try:
                    cls = int(b.cls.item())
                    confv = float(b.conf.item())
                    x1, y1, x2, y2 = map(int, b.xyxy.tolist()[0])
                    label = r.names[cls]
                    detections.append({"label": label, "conf": confv, "bbox": (x1, y1, x2, y2)})
                except:
                    continue
    return detections

def bbox_center_and_size(bbox):
    x1, y1, x2, y2 = bbox
    return ((x1+x2)/2.0, (y1+y2)/2.0, x2-x1, y2-y1)

def direction_from_center(cx, fw):
    nx = cx/fw
    if nx < 0.35: return "left"
    elif nx > 0.65: return "right"
    return "front"

def estimate_distance_from_height(h):
    if h <= 0: return None
    dist = K_DISTANCE_CONST / float(h)
    if dist > 20: dist = 20
    return round(dist, 1)

def describe_detections(dets, frame_shape):
    fh, fw = frame_shape[:2]
    groups = {"left": [], "front": [], "right": []}
    for d in dets:
        cx, cy, w, h = bbox_center_and_size(d["bbox"])
        dirc = direction_from_center(cx, fw)
        dist = estimate_distance_from_height(h)
        phrase = f"{d['label']} about {dist} meters" if dist else d['label']
        groups[dirc].append(phrase)
    phrases = []
    for dirc in ["left", "front", "right"]:
        if groups[dirc]:
            phrases.append(f"On your {dirc}, " + ", ".join(groups[dirc]))
    return ". ".join(phrases) if phrases else "I do not see any known objects nearby."

def ocr_read_image(frame):
    try:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        txt = " ".join(ocr.readtext(rgb, detail=0)).strip()
        return txt
    except Exception as e:
        print("OCR error:", e)
        return ""
