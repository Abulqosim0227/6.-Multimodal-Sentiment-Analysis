from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from textblob import TextBlob
import nltk

class TextSentimentAnalyzer:
    def __init__(self):
        self.vader = SentimentIntensityAnalyzer()

        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt', quiet=True)

    def analyze_vader(self, text):
        scores = self.vader.polarity_scores(text)
        compound = scores['compound']

        if compound >= 0.05:
            sentiment = 'positive'
        elif compound <= -0.05:
            sentiment = 'negative'
        else:
            sentiment = 'neutral'

        confidence = abs(compound)

        return {
            'sentiment': sentiment,
            'confidence': confidence,
            'compound': compound,
            'positive': scores['pos'],
            'negative': scores['neg'],
            'neutral': scores['neu']
        }

    def analyze_textblob(self, text):
        blob = TextBlob(text)
        polarity = blob.sentiment.polarity
        subjectivity = blob.sentiment.subjectivity

        if polarity > 0.1:
            sentiment = 'positive'
        elif polarity < -0.1:
            sentiment = 'negative'
        else:
            sentiment = 'neutral'

        confidence = abs(polarity)

        return {
            'sentiment': sentiment,
            'confidence': confidence,
            'polarity': polarity,
            'subjectivity': subjectivity
        }

    def analyze(self, text):
        if not text or len(text.strip()) == 0:
            return {
                'sentiment': 'neutral',
                'confidence': 0.0,
                'method': 'none'
            }

        vader_result = self.analyze_vader(text)
        textblob_result = self.analyze_textblob(text)

        if vader_result['sentiment'] == textblob_result['sentiment']:
            sentiment = vader_result['sentiment']
            confidence = (vader_result['confidence'] + textblob_result['confidence']) / 2
        else:
            if vader_result['confidence'] > textblob_result['confidence']:
                sentiment = vader_result['sentiment']
                confidence = vader_result['confidence']
            else:
                sentiment = textblob_result['sentiment']
                confidence = textblob_result['confidence']

        return {
            'sentiment': sentiment,
            'confidence': confidence,
            'vader': vader_result,
            'textblob': textblob_result,
            'text_length': len(text)
        }
