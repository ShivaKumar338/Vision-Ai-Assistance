import os, sys, tempfile
import speech_recognition as sr

try:
    import pyttsx3
    TTS_PYTTSX3_AVAILABLE = True
except:
    TTS_PYTTSX3_AVAILABLE = False

try:
    from gtts import gTTS
    TTS_GTTS_AVAILABLE = True
except:
    TTS_GTTS_AVAILABLE = False

from config import WAKE_WORDS, ASR_LANGUAGE_CODE, TTS_LANGUAGE

# Init recognizer + mic
recognizer = sr.Recognizer()
try:
    microphone = sr.Microphone()
except Exception as e:
    microphone = None
    print("Microphone init error:", e)

tts_engine = pyttsx3.init() if TTS_PYTTSX3_AVAILABLE else None

def tts_speak(text: str, lang: str = TTS_LANGUAGE):
    if not text:
        return
    try:
        if tts_engine:
            tts_engine.say(text)
            tts_engine.runAndWait()
        elif TTS_GTTS_AVAILABLE:
            t = gTTS(text=text, lang=lang)
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
            tmpname = tmp.name; tmp.close()
            t.save(tmpname)
            if sys.platform.startswith("linux"):
                os.system(f"mpg123 -q {tmpname} || mpv --no-video {tmpname} >/dev/null 2>&1")
            elif sys.platform == "darwin":
                os.system(f'afplay "{tmpname}"')
            elif sys.platform == "win32":
                os.startfile(tmpname)
            try: os.remove(tmpname)
            except: pass
        else:
            print("[TTS] >>>", text)
    except Exception as e:
        print("TTS error:", e)
        print(text)

def listen_for_phrase(timeout=5, phrase_time_limit=5, language=ASR_LANGUAGE_CODE):
    if microphone is None: return ""
    with microphone as source:
        recognizer.adjust_for_ambient_noise(source, duration=0.5)
        try:
            audio = recognizer.listen(source, timeout=timeout, phrase_time_limit=phrase_time_limit)
            return recognizer.recognize_google(audio, language=language).lower()
        except: return ""

def wait_for_wake_word():
    print("🎤 Listening for wake word...")
    while True:
        text = listen_for_phrase(timeout=6, phrase_time_limit=4)
        if any(w in text for w in WAKE_WORDS):
            return True
