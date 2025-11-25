import speech_recognition as sr
from moviepy.editor import VideoFileClip
import os

class SpeechToText:
    def __init__(self):
        self.recognizer = sr.Recognizer()

    def extract_audio_from_video(self, video_path, audio_output_path='temp_audio.wav'):
        try:
            video = VideoFileClip(video_path)
            video.audio.write_audiofile(audio_output_path, logger=None)
            video.close()
            return audio_output_path
        except Exception as e:
            print(f"Error extracting audio: {e}")
            return None

    def transcribe_audio(self, audio_path):
        try:
            with sr.AudioFile(audio_path) as source:
                audio_data = self.recognizer.record(source)

                text = self.recognizer.recognize_google(audio_data)

                return text

        except sr.UnknownValueError:
            return ""
        except sr.RequestError as e:
            print(f"Speech recognition error: {e}")
            return ""
        except Exception as e:
            print(f"Transcription error: {e}")
            return ""

    def transcribe_video(self, video_path):
        audio_path = self.extract_audio_from_video(video_path)

        if audio_path is None:
            return ""

        text = self.transcribe_audio(audio_path)

        if os.path.exists(audio_path) and audio_path == 'temp_audio.wav':
            try:
                os.remove(audio_path)
            except:
                pass

        return text
