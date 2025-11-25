from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from textblob import TextBlob
import re
import nltk

class AdvancedTextSentimentAnalyzer:
    def __init__(self):
        self.vader = SentimentIntensityAnalyzer()

        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt', quiet=True)

        self.negation_words = ['not', 'no', 'never', 'neither', 'nobody', 'nothing',
                               "don't", "doesn't", "didn't", "won't", "wouldn't",
                               "shouldn't", "can't", "cannot", "couldn't"]

        self.polite_words = ['please', 'kindly', 'appreciate', 'thank', 'sorry',
                            'excuse', 'pardon', 'understand', 'hopefully', 'perhaps']

        self.complaint_words = ['issue', 'problem', 'concern', 'disappointed',
                               'unfortunately', 'however', 'but', 'although']

        self.sarcasm_indicators = [
            r'yeah right',
            r'sure thing',
            r'oh great',
            r'fantastic.*problem',
            r'love.*fail',
            r'perfect.*mess',
            r'brilliant.*disaster'
        ]

    def analyze(self, text):
        if not text or len(text.strip()) == 0:
            return {
                'sentiment': 'ambiguous',
                'intensity': 'neutral',
                'confidence': 0.0,
                'categories': ['empty']
            }

        vader_result = self.vader.polarity_scores(text)
        compound = vader_result['compound']

        blob = TextBlob(text)
        polarity = blob.sentiment.polarity
        subjectivity = blob.sentiment.subjectivity

        text_lower = text.lower()

        has_negation = any(word in text_lower.split() for word in self.negation_words)
        is_polite = sum(word in text_lower for word in self.polite_words) >= 2
        has_complaint = any(word in text_lower for word in self.complaint_words)
        is_sarcastic = any(re.search(pattern, text_lower) for pattern in self.sarcasm_indicators)
        is_short = len(text.split()) <= 3

        pos_score = vader_result['pos']
        neg_score = vader_result['neg']
        is_mixed = (pos_score > 0.2 and neg_score > 0.2)

        sentiment_category = self._classify_sentiment(
            compound, polarity, has_negation, is_polite,
            has_complaint, is_sarcastic, is_mixed, is_short
        )

        intensity = self._determine_intensity(compound, polarity)

        confidence = self._calculate_confidence(
            compound, polarity, is_sarcastic, is_mixed, subjectivity
        )

        categories = self._get_categories(
            has_negation, is_polite, has_complaint,
            is_sarcastic, is_mixed, is_short
        )

        return {
            'sentiment': sentiment_category,
            'intensity': intensity,
            'confidence': confidence,
            'compound': compound,
            'polarity': polarity,
            'subjectivity': subjectivity,
            'categories': categories,
            'vader_scores': vader_result,
            'text_length': len(text.split()),
            'features': {
                'has_negation': has_negation,
                'is_polite': is_polite,
                'has_complaint': has_complaint,
                'is_sarcastic': is_sarcastic,
                'is_mixed': is_mixed,
                'is_short': is_short
            }
        }

    def _classify_sentiment(self, compound, polarity, has_negation,
                           is_polite, has_complaint, is_sarcastic,
                           is_mixed, is_short):
        if is_sarcastic:
            return 'sarcastic'

        if is_mixed:
            return 'mixed'

        if is_polite and has_complaint:
            return 'polite_complaint'

        if abs(compound) < 0.1 and abs(polarity) < 0.1:
            return 'neutral'

        if abs(compound) < 0.3:
            return 'ambiguous'

        if has_negation:
            if compound > 0.2:
                return 'positive_with_negation'
            elif compound < -0.2:
                return 'negative_with_negation'

        if compound >= 0.05:
            if is_short:
                return 'short_positive'
            return 'positive'
        elif compound <= -0.05:
            if is_short:
                return 'short_negative'
            return 'negative'
        else:
            return 'neutral'

    def _determine_intensity(self, compound, polarity):
        avg_score = (compound + polarity) / 2

        if avg_score >= 0.7:
            return 'very_positive'
        elif avg_score >= 0.3:
            return 'positive'
        elif avg_score >= 0.05:
            return 'slightly_positive'
        elif avg_score <= -0.7:
            return 'very_negative'
        elif avg_score <= -0.3:
            return 'negative'
        elif avg_score <= -0.05:
            return 'slightly_negative'
        else:
            return 'neutral'

    def _calculate_confidence(self, compound, polarity, is_sarcastic,
                             is_mixed, subjectivity):
        if is_sarcastic:
            return 0.6

        if is_mixed:
            return 0.5

        agreement = abs(compound - polarity) < 0.3

        base_confidence = abs((compound + polarity) / 2)

        if agreement:
            confidence = min(base_confidence + 0.2, 0.95)
        else:
            confidence = base_confidence * 0.7

        if subjectivity < 0.3:
            confidence *= 0.8

        return max(0.1, min(confidence, 0.95))

    def _get_categories(self, has_negation, is_polite, has_complaint,
                       is_sarcastic, is_mixed, is_short):
        categories = []

        if has_negation:
            categories.append('contains_negation')
        if is_polite:
            categories.append('polite_language')
        if has_complaint:
            categories.append('complaint_indicators')
        if is_sarcastic:
            categories.append('sarcasm_detected')
        if is_mixed:
            categories.append('mixed_sentiment')
        if is_short:
            categories.append('short_text')

        return categories if categories else ['standard']

    def get_sentiment_label(self, sentiment, intensity):
        labels = {
            'sarcastic': 'Sarcastic 😏',
            'mixed': 'Mixed Feelings 🤔',
            'polite_complaint': 'Polite Complaint 🙏😞',
            'positive_with_negation': 'Positive (with negation) ✅',
            'negative_with_negation': 'Negative (with negation) ❌',
            'short_positive': 'Brief Positive 👍',
            'short_negative': 'Brief Negative 👎',
            'ambiguous': 'Ambiguous 🤷',
            'positive': 'Positive 😊',
            'negative': 'Negative 😞',
            'neutral': 'Neutral 😐'
        }

        if sentiment in ['positive', 'negative', 'neutral'] and intensity:
            intensity_labels = {
                'very_positive': 'Very Positive 🌟',
                'positive': 'Positive 😊',
                'slightly_positive': 'Slightly Positive 🙂',
                'very_negative': 'Very Negative 💔',
                'negative': 'Negative 😞',
                'slightly_negative': 'Slightly Negative 😕',
                'neutral': 'Neutral 😐'
            }
            return intensity_labels.get(intensity, labels.get(sentiment, 'Unknown'))

        return labels.get(sentiment, 'Unknown')
