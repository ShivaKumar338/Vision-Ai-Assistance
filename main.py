from camera_utils import choose_camera_source, get_frame
from vision_utils import detect_objects_single, describe_detections, ocr_read_image
from audio_utils import tts_speak, listen_for_phrase, wait_for_wake_word

def main():
    print("=== Vision Assistant Prototype ===")
    cap = choose_camera_source()
    if not cap or not cap.isOpened():
        print("❌ No camera available. Exiting.")
        return

    tts_speak("Vision assistant starting. Say Hey Vision to wake me.")
    try:
        while True:
            wait_for_wake_word()
            tts_speak("Yes, I'm listening.")

            cmd = listen_for_phrase(timeout=6, phrase_time_limit=5)
            if not cmd:
                tts_speak("I didn't catch that. Try again.")
                continue

            if "stop" in cmd or "exit" in cmd:
                tts_speak("Stopping the assistant. Goodbye.")
                break

            if "read" in cmd or "text" in cmd:
                ok, frame = get_frame(cap)
                if not ok:
                    tts_speak("I couldn't capture an image.")
                    continue
                tts_speak("Reading text.")
                text = ocr_read_image(frame)
                tts_speak(text if text else "I found no readable text.")
                continue

            if any(x in cmd for x in ["left","right","front","around","ahead"]):
                tts_speak("Scanning surroundings.")
                ok, frame = get_frame(cap)
                if ok:
                    dets = detect_objects_single(frame)
                    desc = describe_detections(dets, frame.shape)
                    tts_speak(desc)
                else:
                    tts_speak("I couldn't get a clear view.")
                continue

            tts_speak("Sorry, I did not understand.")

    except KeyboardInterrupt:
        print("Interrupted.")
    finally:
        if cap: cap.release()

if __name__ == "__main__":
    main()
