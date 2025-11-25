import numpy as np

class MultimodalFusion:
    def __init__(self, text_weight=0.4, audio_weight=0.3, visual_weight=0.3):
        self.text_weight = text_weight
        self.audio_weight = audio_weight
        self.visual_weight = visual_weight

        self.sentiment_to_score = {
            'very_positive': 1.0,
            'positive': 0.7,
            'short_positive': 0.7,
            'positive_with_negation': 0.5,
            'slightly_positive': 0.3,
            'neutral': 0.0,
            'ambiguous': 0.0,
            'mixed': 0.0,
            'slightly_negative': -0.3,
            'negative': -0.7,
            'short_negative': -0.7,
            'negative_with_negation': -0.5,
            'very_negative': -1.0,
            'sarcastic': -0.4,
            'polite_complaint': -0.5
        }

    def fuse_sentiments(self, text_result, audio_result, visual_result):
        modalities = []
        weights = []

        if text_result and text_result.get('confidence', 0) > 0:
            modalities.append(('text', text_result))
            weights.append(self.text_weight)

        if audio_result and audio_result.get('confidence', 0) > 0:
            modalities.append(('audio', audio_result))
            weights.append(self.audio_weight)

        if visual_result and visual_result.get('confidence', 0) > 0:
            modalities.append(('visual', visual_result))
            weights.append(self.visual_weight)

        if len(modalities) == 0:
            return {
                'final_sentiment': 'neutral',
                'confidence': 0.0,
                'scores': {'positive': 0.33, 'neutral': 0.34, 'negative': 0.33}
            }

        weights = np.array(weights)
        weights = weights / weights.sum()

        weighted_score = 0
        weighted_confidence = 0

        for i, (modality, result) in enumerate(modalities):
            sentiment = result.get('sentiment', 'neutral')
            confidence = result.get('confidence', 0.0)

            score = self.sentiment_to_score[sentiment]
            weighted_score += score * weights[i] * confidence
            weighted_confidence += confidence * weights[i]

        if weighted_score > 0.15:
            final_sentiment = 'positive'
        elif weighted_score < -0.15:
            final_sentiment = 'negative'
        else:
            final_sentiment = 'neutral'

        positive_score = max(0, weighted_score)
        negative_score = max(0, -weighted_score)
        neutral_score = 1 - abs(weighted_score)

        total = positive_score + negative_score + neutral_score
        scores = {
            'positive': positive_score / total,
            'negative': negative_score / total,
            'neutral': neutral_score / total
        }

        return {
            'final_sentiment': final_sentiment,
            'confidence': weighted_confidence,
            'weighted_score': weighted_score,
            'scores': scores,
            'modalities_used': [m[0] for m in modalities],
            'modality_weights': {m[0]: w for m, w in zip(modalities, weights)}
        }

    def adaptive_fusion(self, text_result, audio_result, visual_result):
        text_conf = text_result.get('confidence', 0) if text_result else 0
        audio_conf = audio_result.get('confidence', 0) if audio_result else 0
        visual_conf = visual_result.get('confidence', 0) if visual_result else 0

        total_conf = text_conf + audio_conf + visual_conf

        if total_conf == 0:
            return self.fuse_sentiments(text_result, audio_result, visual_result)

        self.text_weight = text_conf / total_conf
        self.audio_weight = audio_conf / total_conf
        self.visual_weight = visual_conf / total_conf

        return self.fuse_sentiments(text_result, audio_result, visual_result)

    def analyze_agreement(self, text_result, audio_result, visual_result):
        sentiments = []

        if text_result:
            sentiments.append(text_result.get('sentiment', 'neutral'))
        if audio_result:
            sentiments.append(audio_result.get('sentiment', 'neutral'))
        if visual_result:
            sentiments.append(visual_result.get('sentiment', 'neutral'))

        if len(sentiments) == 0:
            return {'agreement': 'none', 'consistency': 0.0}

        unique_sentiments = len(set(sentiments))

        if unique_sentiments == 1:
            agreement = 'full'
            consistency = 1.0
        elif unique_sentiments == 2:
            agreement = 'partial'
            consistency = 0.5
        else:
            agreement = 'conflict'
            consistency = 0.0

        return {
            'agreement': agreement,
            'consistency': consistency,
            'sentiments': sentiments
        }
