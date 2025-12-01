import cv2

def choose_camera_source():
    """
    Try to connect to WiFi stream first (DroidCam/iVCam).
    If that fails, fall back to local camera.
    """
    # Try common DroidCam URL
    url = "http://192.168.0.7:4747/video"   # 🔹 change this to your phone's IP
    cap = cv2.VideoCapture(url)

    if cap.isOpened():
        print(f"✅ Connected to WiFi camera: {url}")
        return cap

    # Fall back to local camera
    print("⚠️ WiFi camera not found, scanning local cameras...")
    for i in range(3):   # try first 3 indices
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            print(f"✅ Using local camera index {i}")
            return cap

    print("❌ No camera available.")
    return None

def get_frame(cap):
    ok, frame = cap.read()
    return (ok, frame) if ok else (False, None)
