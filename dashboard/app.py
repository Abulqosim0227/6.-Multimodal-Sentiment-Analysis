import sys
from pathlib import Path

current_dir = Path(__file__).parent
project_root = current_dir.parent
sys.path.insert(0, str(project_root))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.text_analyzer import TextSentimentAnalyzer
from src.advanced_text_analyzer import AdvancedTextSentimentAnalyzer
from src.audio_analyzer import AudioSentimentAnalyzer
from src.visual_analyzer import VisualSentimentAnalyzer
from src.speech_to_text import SpeechToText
from src.multimodal_fusion import MultimodalFusion
from src.utils import create_temp_file, cleanup_temp_file, get_sentiment_color, get_sentiment_emoji

st.set_page_config(
    page_title="Multimodal Sentiment Analysis",
    page_icon="🎭",
    layout="wide"
)

def main():
    st.title("Multimodal Sentiment Analysis")
    st.markdown("Analyze sentiment from text, audio tone, and facial expressions simultaneously")

    tabs = st.tabs([
        "Video Analysis",
        "Individual Modalities",
        "About Multimodal Learning"
    ])

    with tabs[0]:
        st.header("Upload Video for Multimodal Analysis")

        st.info("Upload a video file (MP4, AVI, MOV) to analyze sentiment across text, audio, and visual modalities")

        uploaded_file = st.file_uploader(
            "Choose a video file",
            type=['mp4', 'avi', 'mov'],
            help="Upload a short video (< 30 seconds recommended for faster processing)"
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            text_weight = st.slider("Text Weight", 0.0, 1.0, 0.4, 0.1)
        with col2:
            audio_weight = st.slider("Audio Weight", 0.0, 1.0, 0.3, 0.1)
        with col3:
            visual_weight = st.slider("Visual Weight", 0.0, 1.0, 0.3, 0.1)

        fusion_mode = st.radio(
            "Fusion Mode",
            ["Weighted", "Adaptive"],
            help="Weighted uses your weights, Adaptive adjusts based on confidence"
        )

        if uploaded_file is not None:
            if st.button("Analyze Video", type="primary"):
                temp_video_path = None

                try:
                    with st.spinner("Processing video..."):
                        temp_video_path = create_temp_file(uploaded_file, '.mp4')

                        st.subheader("Analysis Progress")

                        progress_bar = st.progress(0)
                        status_text = st.empty()

                        status_text.text("1/4: Extracting audio and transcribing...")
                        progress_bar.progress(25)

                        stt = SpeechToText()
                        transcript = stt.transcribe_video(temp_video_path)

                        if transcript:
                            st.success(f"✓ Transcription: {transcript[:100]}{'...' if len(transcript) > 100 else ''}")
                        else:
                            st.warning("⚠ No speech detected in video")

                        status_text.text("2/4: Analyzing text sentiment...")
                        progress_bar.progress(50)

                        text_analyzer = AdvancedTextSentimentAnalyzer()
                        text_result = text_analyzer.analyze(transcript) if transcript else None

                        status_text.text("3/4: Analyzing audio prosody...")
                        progress_bar.progress(75)

                        audio_path = stt.extract_audio_from_video(temp_video_path)
                        audio_analyzer = AudioSentimentAnalyzer()
                        audio_result = audio_analyzer.analyze_prosody(audio_path) if audio_path else None

                        status_text.text("4/4: Analyzing facial expressions...")
                        progress_bar.progress(100)

                        visual_analyzer = VisualSentimentAnalyzer()
                        visual_result = visual_analyzer.analyze_video(temp_video_path)

                        status_text.text("✓ Analysis complete!")

                        st.markdown("---")
                        st.subheader("Multimodal Fusion Results")

                        fusion = MultimodalFusion(text_weight, audio_weight, visual_weight)

                        if fusion_mode == "Adaptive":
                            final_result = fusion.adaptive_fusion(text_result, audio_result, visual_result)
                        else:
                            final_result = fusion.fuse_sentiments(text_result, audio_result, visual_result)

                        agreement = fusion.analyze_agreement(text_result, audio_result, visual_result)

                        col1, col2, col3 = st.columns(3)

                        with col1:
                            sentiment = final_result['final_sentiment']
                            emoji = get_sentiment_emoji(sentiment)
                            st.markdown(f"### {emoji} {sentiment.upper()}")

                        with col2:
                            st.metric("Confidence", f"{final_result['confidence']:.1%}")

                        with col3:
                            st.metric("Agreement", agreement['agreement'].upper())

                        fig = go.Figure(data=[go.Bar(
                            x=list(final_result['scores'].keys()),
                            y=list(final_result['scores'].values()),
                            marker_color=[get_sentiment_color(s) for s in final_result['scores'].keys()]
                        )])
                        fig.update_layout(
                            title="Sentiment Probability Distribution",
                            xaxis_title="Sentiment",
                            yaxis_title="Probability",
                            showlegend=False
                        )
                        st.plotly_chart(fig, use_container_width=True)

                        st.subheader("Individual Modality Results")

                        col1, col2, col3 = st.columns(3)

                        with col1:
                            st.markdown("**📝 Text Analysis**")
                            if text_result:
                                label = text_analyzer.get_sentiment_label(
                                    text_result['sentiment'],
                                    text_result.get('intensity')
                                )
                                st.write(f"**{label}**")
                                st.write(f"Confidence: {text_result['confidence']:.1%}")
                                if text_result.get('categories'):
                                    st.write(f"Tags: {', '.join(text_result['categories'][:3])}")
                            else:
                                st.write("No text detected")

                        with col2:
                            st.markdown("**🎵 Audio Analysis**")
                            if audio_result:
                                st.write(f"Sentiment: {audio_result['sentiment']}")
                                st.write(f"Confidence: {audio_result['confidence']:.1%}")
                                st.write(f"Arousal: {audio_result['arousal']:.2f}")
                                st.write(f"Valence: {audio_result['valence']:.2f}")
                            else:
                                st.write("No audio detected")

                        with col3:
                            st.markdown("**👤 Visual Analysis**")
                            if visual_result:
                                st.write(f"Sentiment: {visual_result['sentiment']}")
                                st.write(f"Confidence: {visual_result['confidence']:.1%}")
                                st.write(f"Frames: {visual_result.get('frames_analyzed', 0)}")
                            else:
                                st.write("No faces detected")

                        if fusion_mode == "Adaptive":
                            st.subheader("Adaptive Weights Used")
                            weights_df = pd.DataFrame({
                                'Modality': list(final_result['modality_weights'].keys()),
                                'Weight': list(final_result['modality_weights'].values())
                            })
                            fig = px.pie(weights_df, values='Weight', names='Modality', title="Dynamic Modality Weights")
                            st.plotly_chart(fig, use_container_width=True)

                        with st.expander("Detailed Analysis"):
                            st.json({
                                'text': text_result,
                                'audio': audio_result,
                                'visual': visual_result,
                                'fusion': final_result,
                                'agreement': agreement
                            })

                except Exception as e:
                    st.error(f"Error processing video: {str(e)}")
                    import traceback
                    st.error(traceback.format_exc())

                finally:
                    if temp_video_path:
                        cleanup_temp_file(temp_video_path)

    with tabs[1]:
        st.header("Test Individual Modalities")

        modality = st.selectbox("Select Modality", ["Text", "Audio", "Visual"])

        if modality == "Text":
            st.subheader("Advanced Text Sentiment Analysis")

            text_input = st.text_area("Enter text to analyze:", height=150,
                                     placeholder="Try: 'This is amazing!' or 'Yeah right, that's just perfect' or 'I appreciate your help, but this is disappointing'")

            if st.button("Analyze Text"):
                if text_input:
                    analyzer = AdvancedTextSentimentAnalyzer()
                    result = analyzer.analyze(text_input)

                    label = analyzer.get_sentiment_label(result['sentiment'], result.get('intensity'))

                    col1, col2, col3 = st.columns(3)

                    with col1:
                        st.metric("Sentiment", result['sentiment'].replace('_', ' ').title())

                    with col2:
                        st.metric("Intensity", result.get('intensity', 'N/A').replace('_', ' ').title())

                    with col3:
                        st.metric("Confidence", f"{result['confidence']:.1%}")

                    st.markdown(f"### {label}")

                    if result.get('categories'):
                        st.subheader("Detected Patterns")
                        for category in result['categories']:
                            st.write(f"- {category.replace('_', ' ').title()}")

                    if result.get('features'):
                        st.subheader("Text Features")
                        features = result['features']
                        col1, col2 = st.columns(2)

                        with col1:
                            if features.get('has_negation'):
                                st.info("✓ Contains negation words")
                            if features.get('is_sarcastic'):
                                st.warning("⚠ Possible sarcasm detected")
                            if features.get('is_mixed'):
                                st.info("✓ Mixed sentiment indicators")

                        with col2:
                            if features.get('is_polite'):
                                st.success("✓ Polite language detected")
                            if features.get('has_complaint'):
                                st.warning("⚠ Complaint indicators found")
                            if features.get('is_short'):
                                st.info("✓ Short text")

                    with st.expander("Detailed Analysis"):
                        st.json(result)
                else:
                    st.warning("Please enter some text")

        elif modality == "Audio":
            st.subheader("Audio Prosody Analysis")

            audio_file = st.file_uploader("Upload audio file (WAV, MP3)", type=['wav', 'mp3'])

            if audio_file and st.button("Analyze Audio"):
                temp_path = create_temp_file(audio_file, '.wav')

                try:
                    analyzer = AudioSentimentAnalyzer()
                    result = analyzer.analyze_prosody(temp_path)

                    col1, col2 = st.columns(2)

                    with col1:
                        st.metric("Sentiment", result['sentiment'].upper())

                    with col2:
                        st.metric("Confidence", f"{result['confidence']:.1%}")

                    st.subheader("Audio Features")
                    col1, col2, col3 = st.columns(3)

                    with col1:
                        st.metric("Arousal", f"{result['arousal']:.2f}")
                    with col2:
                        st.metric("Valence", f"{result['valence']:.2f}")
                    with col3:
                        st.metric("Energy", f"{result['energy']:.4f}")

                    st.json(result)

                finally:
                    cleanup_temp_file(temp_path)

        else:
            st.subheader("Visual/Facial Expression Analysis")

            video_file = st.file_uploader("Upload video file", type=['mp4', 'avi', 'mov'])

            if video_file and st.button("Analyze Video"):
                temp_path = create_temp_file(video_file, '.mp4')

                try:
                    analyzer = VisualSentimentAnalyzer()
                    result = analyzer.analyze_video(temp_path)

                    col1, col2 = st.columns(2)

                    with col1:
                        st.metric("Sentiment", result['sentiment'].upper())

                    with col2:
                        st.metric("Confidence", f"{result['confidence']:.1%}")

                    st.json(result)

                finally:
                    cleanup_temp_file(temp_path)

    with tabs[2]:
        st.header("About Multimodal Sentiment Analysis")

        st.markdown("""
        ### What is Multimodal Learning?

        Multimodal sentiment analysis combines multiple types of data (modalities) to understand sentiment
        more accurately than using any single modality alone.

        ### Three Modalities

        **1. Text (Linguistic)**
        - Analyzes spoken or written words
        - Uses NLP techniques (VADER, TextBlob)
        - Captures explicit sentiment

        **2. Audio (Acoustic)**
        - Analyzes voice tone, pitch, energy
        - Prosodic features reveal emotional state
        - Detects arousal and valence

        **3. Visual (Facial Expressions)**
        - Detects facial features and expressions
        - Smile detection, eye openness
        - Non-verbal emotional cues

        ### Fusion Strategies

        **Weighted Fusion:**
        - Combines modalities with fixed weights
        - User controls importance of each modality
        - Simple but effective

        **Adaptive Fusion:**
        - Adjusts weights based on confidence
        - More reliable modalities get higher weight
        - Handles missing or weak signals

        ### Applications

        **Customer Service:**
        - Analyze customer calls for satisfaction
        - Detect frustration or happiness
        - Improve service quality

        **Healthcare:**
        - Mental health assessment
        - Patient emotion monitoring
        - Therapy effectiveness tracking

        **Education:**
        - Student engagement detection
        - Online learning effectiveness
        - Teacher feedback analysis

        **Marketing:**
        - Product review analysis
        - Advertisement testing
        - Brand sentiment tracking

        ### Technical Approach

        **Text Processing:**
        - VADER: Rule-based lexicon
        - TextBlob: Pattern analysis
        - Ensemble for robustness

        **Audio Processing:**
        - MFCC (Mel-Frequency Cepstral Coefficients)
        - Spectral features
        - Prosody analysis

        **Visual Processing:**
        - Haar Cascade face detection
        - Facial landmark detection
        - Expression classification

        **Fusion:**
        - Late fusion (decision-level)
        - Weighted combination
        - Confidence-based adaptation

        ### Advantages

        - **Robustness**: Multiple signals reduce errors
        - **Context**: Captures nuanced emotions
        - **Reliability**: Cross-modal validation
        - **Completeness**: Holistic understanding

        ### Challenges

        - Synchronization across modalities
        - Missing or noisy data handling
        - Computational complexity
        - Real-time processing requirements

        ### Dataset: CMU-MOSEI

        The CMU Multimodal Opinion Sentiment and Emotion Intensity (CMU-MOSEI) dataset contains:
        - 23,500 annotated video segments
        - 1,000 distinct speakers
        - Text transcripts, audio, and video
        - Sentiment and emotion labels

        ### Future Enhancements

        - Deep learning models (LSTMs, Transformers)
        - Attention mechanisms for modality weighting
        - Real-time video streaming analysis
        - Emotion recognition (beyond sentiment)
        - Multi-language support

        ### Technical Stack

        - **Text**: NLTK, VADER, TextBlob
        - **Audio**: Librosa, SpeechRecognition
        - **Visual**: OpenCV, Haar Cascades
        - **Integration**: Streamlit, NumPy
        """)

if __name__ == "__main__":
    main()
