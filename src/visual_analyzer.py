import cv2
import numpy as np

class VisualSentimentAnalyzer:
    def __init__(self):
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        self.eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_eye.xml'
        )
        self.smile_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_smile.xml'
        )

    def extract_frames(self, video_path, sample_rate=5):
        cap = cv2.VideoCapture(video_path)
        frames = []
        frame_count = 0
        fps = cap.get(cv2.CAP_PROP_FPS)

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            if frame_count % int(fps * sample_rate) == 0:
                frames.append(frame)

            frame_count += 1

        cap.release()
        return frames

    def detect_facial_expressions(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)

        if len(faces) == 0:
            return None

        x, y, w, h = faces[0]
        face_roi = gray[y:y+h, x:x+w]

        eyes = self.eye_cascade.detectMultiScale(face_roi, 1.1, 10)
        smiles = self.smile_cascade.detectMultiScale(face_roi, 1.8, 20)

        eye_openness = len(eyes) / 2.0 if len(eyes) <= 2 else 1.0

        smile_intensity = min(len(smiles) / 2.0, 1.0)

        brightness = np.mean(face_roi)

        contrast = np.std(face_roi)

        expression_features = {
            'eye_openness': eye_openness,
            'smile_intensity': smile_intensity,
            'brightness': brightness / 255.0,
            'contrast': contrast / 128.0,
            'face_detected': True
        }

        return expression_features

    def analyze_video(self, video_path):
        frames = self.extract_frames(video_path, sample_rate=1)

        if len(frames) == 0:
            return {'sentiment': 'neutral', 'confidence': 0.0}

        all_features = []

        for frame in frames:
            features = self.detect_facial_expressions(frame)
            if features:
                all_features.append(features)

        if len(all_features) == 0:
            return {'sentiment': 'neutral', 'confidence': 0.0}

        avg_smile = np.mean([f['smile_intensity'] for f in all_features])
        avg_eye_openness = np.mean([f['eye_openness'] for f in all_features])
        avg_brightness = np.mean([f['brightness'] for f in all_features])

        sentiment, confidence = self._classify_expression(
            avg_smile, avg_eye_openness, avg_brightness
        )

        return {
            'sentiment': sentiment,
            'confidence': confidence,
            'smile_intensity': avg_smile,
            'eye_openness': avg_eye_openness,
            'brightness': avg_brightness,
            'frames_analyzed': len(all_features)
        }

    def _classify_expression(self, smile, eye_openness, brightness):
        if smile > 0.3:
            return 'positive', min(0.6 + smile * 0.3, 0.95)
        elif smile < 0.1 and eye_openness < 0.5:
            return 'negative', 0.7
        elif brightness < 0.3:
            return 'negative', 0.6
        else:
            return 'neutral', 0.5
