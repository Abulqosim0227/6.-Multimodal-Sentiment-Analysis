import numpy as np
import librosa
import soundfile as sf

class AudioSentimentAnalyzer:
    def __init__(self):
        self.sample_rate = 22050

    def extract_audio_features(self, audio_path):
        try:
            y, sr = librosa.load(audio_path, sr=self.sample_rate)

            if len(y) == 0:
                print("Empty audio file")
                return None

            features = {}

            try:
                mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
                features['mfcc_mean'] = np.mean(mfccs, axis=1)
                features['mfcc_std'] = np.std(mfccs, axis=1)
            except Exception as e:
                print(f"MFCC extraction error: {e}")
                features['mfcc_mean'] = np.zeros(13)
                features['mfcc_std'] = np.zeros(13)

            try:
                spectral_centroids = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
                features['spectral_centroid_mean'] = np.mean(spectral_centroids)
                features['spectral_centroid_std'] = np.std(spectral_centroids)
            except Exception as e:
                print(f"Spectral centroid error: {e}")
                features['spectral_centroid_mean'] = 0.0
                features['spectral_centroid_std'] = 0.0

            try:
                spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
                features['spectral_rolloff_mean'] = np.mean(spectral_rolloff)
            except Exception as e:
                print(f"Spectral rolloff error: {e}")
                features['spectral_rolloff_mean'] = 0.0

            try:
                zero_crossing_rate = librosa.feature.zero_crossing_rate(y)[0]
                features['zcr_mean'] = np.mean(zero_crossing_rate)
                features['zcr_std'] = np.std(zero_crossing_rate)
            except Exception as e:
                print(f"ZCR error: {e}")
                features['zcr_mean'] = 0.0
                features['zcr_std'] = 0.0

            try:
                rms = librosa.feature.rms(y=y)[0]
                features['rms_mean'] = np.mean(rms)
                features['rms_std'] = np.std(rms)
            except Exception as e:
                print(f"RMS error: {e}")
                features['rms_mean'] = 0.0
                features['rms_std'] = 0.0

            try:
                tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
                features['tempo'] = tempo
            except Exception as e:
                print(f"Tempo extraction error: {e}")
                features['tempo'] = 120

            try:
                chroma = librosa.feature.chroma_stft(y=y, sr=sr)
                features['chroma_mean'] = np.mean(chroma)
            except Exception as e:
                print(f"Chroma error: {e}")
                features['chroma_mean'] = 0.0

            return features

        except Exception as e:
            print(f"Error extracting audio features: {e}")
            import traceback
            traceback.print_exc()
            return None

    def analyze_prosody(self, audio_path):
        features = self.extract_audio_features(audio_path)

        if features is None:
            return {'sentiment': 'neutral', 'confidence': 0.0, 'arousal': 0.5, 'valence': 0.5}

        arousal = self._compute_arousal(features)
        valence = self._compute_valence(features)

        sentiment, confidence = self._classify_sentiment(arousal, valence)

        return {
            'sentiment': sentiment,
            'confidence': confidence,
            'arousal': arousal,
            'valence': valence,
            'energy': features['rms_mean'],
            'pitch': features['spectral_centroid_mean'],
            'tempo': features['tempo']
        }

    def _compute_arousal(self, features):
        energy = features['rms_mean']
        tempo = features['tempo']
        zcr = features['zcr_mean']

        arousal = (energy * 0.5 + (tempo / 200) * 0.3 + zcr * 0.2)
        arousal = np.clip(arousal, 0, 1)

        return float(arousal)

    def _compute_valence(self, features):
        spectral_centroid = features['spectral_centroid_mean']
        chroma = features['chroma_mean']

        valence = (spectral_centroid / 5000) * 0.6 + chroma * 0.4
        valence = np.clip(valence, 0, 1)

        return float(valence)

    def _classify_sentiment(self, arousal, valence):
        if valence > 0.6:
            if arousal > 0.6:
                return 'positive', 0.8
            else:
                return 'positive', 0.6
        elif valence < 0.4:
            if arousal > 0.6:
                return 'negative', 0.8
            else:
                return 'negative', 0.6
        else:
            return 'neutral', 0.5
