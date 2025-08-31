import tempfile
import os
import speech_recognition as sr
from gtts import gTTS
from pydub import AudioSegment
import playsound  
# 🎤 Convert audio file to text
def speech_to_text_from_file(file_path: str) -> str:
    try:
        tmp_wav = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
        audio = AudioSegment.from_file(file_path)
        audio.export(tmp_wav.name, format="wav")

        recognizer = sr.Recognizer()
        with sr.AudioFile(tmp_wav.name) as source:
            audio_data = recognizer.record(source)
        return recognizer.recognize_google(audio_data)
    except Exception as e:
        return f"Audio processing failed: {e}"

# 🎤 Convert microphone speech to text
def speech_to_text_from_mic(timeout=5, phrase_time_limit=8) -> str:
    r = sr.Recognizer()
    with sr.Microphone() as source:
        print("🎤 Speak now...")
        r.adjust_for_ambient_noise(source)
        audio = r.listen(source, timeout=timeout, phrase_time_limit=phrase_time_limit)
    try:
        return r.recognize_google(audio)
    except sr.UnknownValueError:
        return "Sorry, I could not understand."
    except sr.RequestError:
        return "Speech service unavailable."

# 🔊 Convert text to speech (returns file path)
def text_to_speech(text: str, lang="en") -> str:
    tts = gTTS(text=text, lang=lang)
    tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
    tts.save(tmp_file.name)
    return tmp_file.name


#  Aliases for app.py

# For uploaded audio file transcription
transcribe_audio = speech_to_text_from_file

# For single question recording
def record_single_question():
    return speech_to_text_from_mic()

# For continuous voice chatbot
def start_continuous_conversation(generate_fn=None):
    """
    Continuous chatbot mode:
    - Records mic input
    - Sends text to chatbot function (generate_fn)
    - Speaks back chatbot reply
    """
    print("🎤 Continuous conversation started. Press Ctrl+C to stop.")
    try:
        while True:
            user_text = speech_to_text_from_mic()
            if not user_text.strip():
                continue

            print(f"🧑 You: {user_text}")

            # Call chatbot function if provided
            if generate_fn:
                bot_reply = generate_fn(user_text)
            else:
                bot_reply = "I'm just echoing: " + user_text

            print(f"🤖 Bot: {bot_reply}")

            # Convert reply to speech & play
            mp3_file = text_to_speech(bot_reply)
            playsound.playsound(mp3_file)

    except KeyboardInterrupt:
        print("\n🛑 Conversation stopped.")
