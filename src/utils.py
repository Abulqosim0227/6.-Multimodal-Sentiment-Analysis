import pickle
import json
from pathlib import Path
import tempfile
import os

def save_model(model, filepath):
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    with open(filepath, 'wb') as f:
        pickle.dump(model, f)

    print(f"Model saved to: {filepath}")

def load_model(filepath):
    with open(filepath, 'rb') as f:
        model = pickle.load(f)

    print(f"Model loaded from: {filepath}")
    return model

def save_results(results, filepath):
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    results_serializable = convert_to_serializable(results)

    with open(filepath, 'w') as f:
        json.dump(results_serializable, f, indent=2)

    print(f"Results saved to: {filepath}")

def convert_to_serializable(obj):
    if isinstance(obj, dict):
        return {k: convert_to_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_serializable(item) for item in obj]
    elif isinstance(obj, (int, float, str, bool, type(None))):
        return obj
    elif hasattr(obj, 'item'):
        return obj.item()
    else:
        return str(obj)

def create_temp_file(uploaded_file, suffix):
    temp_dir = tempfile.mkdtemp()
    temp_path = os.path.join(temp_dir, f"temp{suffix}")

    with open(temp_path, 'wb') as f:
        f.write(uploaded_file.read())

    return temp_path

def cleanup_temp_file(filepath):
    try:
        if os.path.exists(filepath):
            os.remove(filepath)

        temp_dir = os.path.dirname(filepath)
        if os.path.exists(temp_dir) and os.path.isdir(temp_dir):
            os.rmdir(temp_dir)
    except Exception as e:
        print(f"Error cleaning up temp file: {e}")

def format_confidence(confidence):
    return f"{confidence * 100:.1f}%"

def get_sentiment_color(sentiment):
    colors = {
        'positive': '#2ecc71',
        'negative': '#e74c3c',
        'neutral': '#95a5a6'
    }
    return colors.get(sentiment, '#95a5a6')

def get_sentiment_emoji(sentiment):
    emojis = {
        'positive': '😊',
        'negative': '😞',
        'neutral': '😐'
    }
    return emojis.get(sentiment, '😐')
