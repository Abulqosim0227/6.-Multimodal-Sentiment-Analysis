## Multimodal Sentiment Analysis

Advanced sentiment analysis combining text, audio, and visual modalities for comprehensive emotion detection.

## Overview

Unlike traditional single-modality sentiment analysis, this system analyzes multiple data types simultaneously:
- **Text**: Linguistic content from speech transcription
- **Audio**: Prosodic features (tone, pitch, energy)
- **Visual**: Facial expressions and micro-expressions

By fusing these modalities, the system achieves more accurate and robust sentiment predictions.

### Key Features

- Multi-modal analysis (text + audio + visual)
- Automatic speech-to-text transcription
- Audio prosody and tone analysis
- Facial expression detection
- Weighted and adaptive fusion strategies
- Real-time video processing
- Interactive web dashboard

## Business Value

**Customer Experience:**
- Analyze customer service calls with emotional context
- Detect dissatisfaction before explicit complaints
- Measure genuine satisfaction beyond words

**Healthcare:**
- Mental health assessment
- Patient emotional state monitoring
- Therapy effectiveness tracking

**Education:**
- Student engagement analysis
- Online learning effectiveness
- Teacher performance feedback

## Project Structure

```
6. Multimodal Sentiment Analysis/
├── data/                        # Video/audio data
├── models/                      # Trained fusion models
├── src/
│   ├── text_analyzer.py        # Text sentiment (VADER, TextBlob)
│   ├── audio_analyzer.py       # Audio prosody analysis
│   ├── visual_analyzer.py      # Facial expression detection
│   ├── speech_to_text.py       # Transcription
│   ├── multimodal_fusion.py    # Fusion strategies
│   └── utils.py                 # Utilities
├── dashboard/
│   └── app.py                   # Streamlit interface
├── requirements.txt
└── README.md
```

## Installation

```bash
cd "6. Multimodal Sentiment Analysis"
pip install -r requirements.txt
```

**Additional Requirements:**

For audio processing (Windows):
- FFmpeg: Download from https://ffmpeg.org/download.html
- Add to PATH environment variable

For Linux/Mac:
```bash
sudo apt-get install ffmpeg  # Ubuntu/Debian
brew install ffmpeg          # macOS
```

## Quick Start

### Launch Dashboard

```bash
streamlit run dashboard/app.py
```

### Upload and Analyze

1. **Upload Video**: Click "Choose a video file" and select MP4/AVI/MOV
2. **Adjust Weights**: Set importance of each modality (text/audio/visual)
3. **Choose Fusion Mode**: Weighted (fixed) or Adaptive (dynamic)
4. **Analyze**: Click "Analyze Video" and wait for results

### Python API Usage

```python
from src.text_analyzer import TextSentimentAnalyzer
from src.audio_analyzer import AudioSentimentAnalyzer
from src.visual_analyzer import VisualSentimentAnalyzer
from src.multimodal_fusion import MultimodalFusion

text_analyzer = TextSentimentAnalyzer()
audio_analyzer = AudioSentimentAnalyzer()
visual_analyzer = VisualSentimentAnalyzer()

text_result = text_analyzer.analyze("I love this product!")
audio_result = audio_analyzer.analyze_prosody("audio.wav")
visual_result = visual_analyzer.analyze_video("video.mp4")

fusion = MultimodalFusion(text_weight=0.4, audio_weight=0.3, visual_weight=0.3)
final_result = fusion.fuse_sentiments(text_result, audio_result, visual_result)

print(f"Sentiment: {final_result['final_sentiment']}")
print(f"Confidence: {final_result['confidence']:.2%}")
```

## Modality Details

### 1. Text Analysis

**Methods:**
- VADER (Valence Aware Dictionary)
- TextBlob (Pattern-based)
- Ensemble combination

**Features:**
- Sentiment polarity (-1 to +1)
- Confidence scores
- Subjectivity measurement

**Example:**
```python
text_analyzer = TextSentimentAnalyzer()
result = text_analyzer.analyze("This is amazing!")

# Output:
# {
#   'sentiment': 'positive',
#   'confidence': 0.78,
#   'vader': {...},
#   'textblob': {...}
# }
```

### 2. Audio Analysis

**Features Extracted:**
- **MFCCs**: Mel-Frequency Cepstral Coefficients
- **Spectral Centroid**: Brightness of sound
- **Spectral Rolloff**: High-frequency content
- **Zero Crossing Rate**: Noisiness
- **RMS Energy**: Loudness
- **Tempo**: Speed of speech
- **Chroma**: Harmonic content

**Arousal & Valence:**
- **Arousal**: Energy/activation level (0-1)
- **Valence**: Positivity/negativity (0-1)

**Classification:**
```
High arousal + High valence = Excited positive
Low arousal + High valence = Calm positive
High arousal + Low valence = Angry negative
Low arousal + Low valence = Sad negative
```

**Example:**
```python
audio_analyzer = AudioSentimentAnalyzer()
result = audio_analyzer.analyze_prosody("speech.wav")

# Output:
# {
#   'sentiment': 'positive',
#   'confidence': 0.75,
#   'arousal': 0.68,
#   'valence': 0.72,
#   'energy': 0.045,
#   'pitch': 2145.3,
#   'tempo': 120
# }
```

### 3. Visual Analysis

**Detection:**
- Face detection (Haar Cascade)
- Eye detection (openness level)
- Smile detection (intensity)

**Features:**
- Smile intensity (0-1)
- Eye openness (0-1)
- Brightness and contrast
- Frame-by-frame analysis

**Expression Classification:**
- Smiling → Positive
- Neutral face → Neutral
- Frowning/closed eyes → Negative

**Example:**
```python
visual_analyzer = VisualSentimentAnalyzer()
result = visual_analyzer.analyze_video("video.mp4")

# Output:
# {
#   'sentiment': 'positive',
#   'confidence': 0.70,
#   'smile_intensity': 0.65,
#   'eye_openness': 0.85,
#   'frames_analyzed': 45
# }
```

## Fusion Strategies

### Weighted Fusion

Fixed weights for each modality:

```python
fusion = MultimodalFusion(
    text_weight=0.4,    # 40% weight
    audio_weight=0.3,   # 30% weight
    visual_weight=0.3   # 30% weight
)

result = fusion.fuse_sentiments(text_result, audio_result, visual_result)
```

**Use when:**
- You know modality reliability in advance
- Consistent data quality across samples
- Specific modality is more important

### Adaptive Fusion

Dynamic weights based on confidence:

```python
result = fusion.adaptive_fusion(text_result, audio_result, visual_result)

# Automatically adjusts weights:
# If text confidence = 0.9, audio = 0.5, visual = 0.6
# Then text weight ≈ 0.45, audio ≈ 0.25, visual ≈ 0.30
```

**Use when:**
- Variable data quality
- Missing modalities possible
- Want automatic adaptation

### Agreement Analysis

Checks consistency across modalities:

```python
agreement = fusion.analyze_agreement(text_result, audio_result, visual_result)

# Output:
# {
#   'agreement': 'full',      # or 'partial', 'conflict'
#   'consistency': 1.0,       # 0.0 to 1.0
#   'sentiments': ['positive', 'positive', 'positive']
# }
```

## Speech-to-Text

Automatic transcription using Google Speech Recognition:

```python
from src.speech_to_text import SpeechToText

stt = SpeechToText()

# From video
transcript = stt.transcribe_video("video.mp4")

# From audio
transcript = stt.transcribe_audio("audio.wav")
```

**Limitations:**
- Requires internet connection
- Works best with clear audio
- English language only (customizable)

## Dashboard Features

### Video Analysis Tab

1. Upload video file
2. Adjust modality weights
3. Select fusion mode
4. View results:
   - Final sentiment with confidence
   - Individual modality results
   - Probability distribution
   - Agreement analysis
   - Detailed JSON output

### Individual Modalities Tab

Test each modality separately:
- **Text**: Paste text for analysis
- **Audio**: Upload WAV/MP3 file
- **Visual**: Upload video for expression detection

### About Tab

Documentation and technical details

## Performance Expectations

**Accuracy by Modality:**
- Text: 75-85% (depends on transcript quality)
- Audio: 65-75% (basic features only)
- Visual: 60-70% (Haar Cascade limitations)
- **Multimodal Fusion: 80-90%** (benefit of combination)

**Processing Time:**
- Text: < 1 second
- Audio: 2-5 seconds (per minute of audio)
- Visual: 5-10 seconds (per minute of video)
- Total: ~15-30 seconds for 30-second video

## Limitations

### Technical

- **No Deep Learning**: Uses traditional ML for speed
- **Face Detection**: Struggles with side profiles, occlusion
- **Audio Features**: Basic prosody, no advanced emotion models
- **Single Speaker**: Assumes one person in video
- **Short Videos**: Optimized for < 1 minute clips

### Data Quality

- Clear audio required for good transcription
- Well-lit videos for face detection
- Frontal face view works best
- Background noise affects audio analysis

## Advanced Usage

### Custom Weights by Context

```python
# Customer service (prioritize audio tone)
fusion = MultimodalFusion(text_weight=0.3, audio_weight=0.5, visual_weight=0.2)

# Video testimonials (prioritize visual)
fusion = MultimodalFusion(text_weight=0.3, audio_weight=0.2, visual_weight=0.5)

# Text-heavy content
fusion = MultimodalFusion(text_weight=0.6, audio_weight=0.2, visual_weight=0.2)
```

### Batch Processing

```python
import glob

video_files = glob.glob("videos/*.mp4")

results = []
for video in video_files:
    result = analyze_video(video)  # Your analysis function
    results.append(result)

# Save results
import pandas as pd
df = pd.DataFrame(results)
df.to_csv("batch_results.csv", index=False)
```

### Custom Fusion Logic

```python
class CustomFusion(MultimodalFusion):
    def fuse_sentiments(self, text_result, audio_result, visual_result):
        # Your custom logic
        # Example: Veto negative audio even if text is positive
        if audio_result['sentiment'] == 'negative' and audio_result['confidence'] > 0.7:
            return {'final_sentiment': 'negative', 'confidence': 0.8}

        return super().fuse_sentiments(text_result, audio_result, visual_result)
```

## Dataset: CMU-MOSEI

For training advanced models:

**Download:**
- Website: http://multicomp.cs.cmu.edu/resources/cmu-mosei-dataset/
- 23,500 video segments
- 1,000+ speakers
- Sentiment and emotion labels

**Format:**
- Raw videos (MP4)
- Aligned transcripts
- Audio segments (WAV)
- Sentiment annotations (-3 to +3 scale)

**Usage:**
```python
# Load CMU-MOSEI data
# Train custom models
# Fine-tune fusion weights
```

## Future Enhancements

### Deep Learning

- **Text**: BERT, RoBERTa transformers
- **Audio**: wav2vec 2.0, HuBERT
- **Visual**: FER2013, AffectNet models
- **Fusion**: Attention-based mechanisms

### Features

- Multi-speaker detection and separation
- Real-time streaming analysis
- Emotion granularity (joy, anger, fear, etc.)
- Multi-language support
- API deployment

### Technical

- GPU acceleration
- Model quantization for edge devices
- Temporal modeling (RNNs, LSTMs)
- Early fusion strategies

## Real-World Deployment

### API Endpoint

```python
from fastapi import FastAPI, UploadFile

app = FastAPI()

@app.post("/analyze")
async def analyze_video(file: UploadFile):
    # Save uploaded file
    # Run analysis
    # Return results
    pass
```

### Docker Deployment

```dockerfile
FROM python:3.9

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

CMD ["streamlit", "run", "dashboard/app.py"]
```

### Cloud Integration

- AWS S3 for video storage
- AWS Lambda for serverless processing
- AWS Comprehend for text enhancement

## Troubleshooting

### Speech Recognition Fails

- Check internet connection
- Verify audio quality (clear speech, low noise)
- Try shorter video clips
- Ensure FFmpeg is installed

### Face Not Detected

- Ensure frontal face view
- Check lighting conditions
- Increase video resolution
- Try different camera angle

### Slow Processing

- Reduce video length (< 30 seconds)
- Lower video resolution
- Process audio/visual separately
- Use batch processing

## Use Cases

### Customer Support

Analyze support calls to:
- Detect frustrated customers
- Measure satisfaction
- Identify training needs
- Quality assurance

### Marketing Research

Evaluate product reactions:
- Focus group videos
- Advertisement testing
- Product unboxing reviews
- Brand sentiment tracking

### Healthcare

Monitor patient emotions:
- Therapy session analysis
- Mental health assessment
- Patient satisfaction surveys
- Telemedicine consultations

### Education

Assess student engagement:
- Online class participation
- Learning comprehension
- Teacher effectiveness
- Student well-being

## License

MIT License

---

**Note:** This is an educational project demonstrating multimodal learning concepts. For production use, consider deep learning models and comprehensive datasets like CMU-MOSEI.
