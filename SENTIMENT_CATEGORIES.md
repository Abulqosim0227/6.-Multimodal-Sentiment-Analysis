# Advanced Sentiment Categories

## 11 Sentiment Categories Supported

### 1. **Very Positive** 🌟
- High positive sentiment (compound > 0.7)
- **Examples:**
  - "This is absolutely amazing! Best experience ever!"
  - "I love this so much! Incredible quality!"

### 2. **Positive** 😊
- Moderate positive sentiment
- **Examples:**
  - "This is good, I like it"
  - "Nice product, works well"

### 3. **Slightly Positive** 🙂
- Weak positive sentiment
- **Examples:**
  - "It's okay, not bad"
  - "Decent enough"

### 4. **Neutral** 😐
- No clear sentiment
- **Examples:**
  - "The package arrived today"
  - "It is what it is"

### 5. **Slightly Negative** 😕
- Weak negative sentiment
- **Examples:**
  - "Could be better"
  - "Not great but okay"

### 6. **Negative** 😞
- Moderate negative sentiment
- **Examples:**
  - "I'm disappointed with this"
  - "This didn't work as expected"

### 7. **Very Negative** 💔
- Strong negative sentiment (compound < -0.7)
- **Examples:**
  - "Absolutely terrible! Complete waste of money!"
  - "Worst experience ever, totally awful!"

### 8. **Mixed Sentiment** 🤔
- Both positive and negative elements
- **Examples:**
  - "Great quality but terrible customer service"
  - "I love the design but hate the price"

### 9. **Sarcastic** 😏
- Ironic or sarcastic tone detected
- **Examples:**
  - "Oh great, another problem"
  - "Yeah right, that's just perfect"
  - "Love how this failed again"

### 10. **Polite Complaint** 🙏😞
- Negative feedback expressed politely
- **Examples:**
  - "I appreciate your service, but I'm disappointed with the quality"
  - "Thank you for trying, however there are some issues"
  - "I understand, but unfortunately this doesn't meet my needs"

### 11. **Ambiguous** 🤷
- Unclear or uncertain sentiment
- **Examples:**
  - "Hmm, I don't know"
  - "Maybe, perhaps"
  - Low confidence scores

## Additional Detection

### Negation Handling ✅❌
Detects and handles negation words:
- **Positive with Negation:**
  - "Not bad at all" (negative words but positive meaning)
  - "Can't complain"

- **Negative with Negation:**
  - "Not good" (negation of positive = negative)
  - "Never satisfied"

### Short Text 👍👎
Brief expressions detected separately:
- **Short Positive:**
  - "Great!"
  - "Love it"
  - "Thanks!"

- **Short Negative:**
  - "Terrible"
  - "Hate it"
  - "Bad"

## Feature Detection

### Categories Tagged:
- `contains_negation` - Has negation words
- `polite_language` - Uses polite expressions
- `complaint_indicators` - Contains complaint words
- `sarcasm_detected` - Sarcasm patterns found
- `mixed_sentiment` - Mixed positive/negative
- `short_text` - Very brief text

## Test Examples

### Copy-paste these into the dashboard:

**Very Positive:**
```
This is absolutely fantastic! I'm so happy with this purchase. Best decision ever!
```

**Mixed:**
```
The product quality is excellent but the delivery was terrible and customer service was unhelpful.
```

**Sarcastic:**
```
Oh great, another software update that breaks everything. Brilliant work, just brilliant.
```

**Polite Complaint:**
```
Thank you for your assistance. I appreciate your help, but unfortunately the issue is still not resolved and I'm quite disappointed.
```

**Positive with Negation:**
```
Not bad at all! I can't complain, it's actually pretty good.
```

**Ambiguous:**
```
Well, it's kind of okay I guess, maybe, I'm not really sure to be honest.
```

**Short Positive:**
```
Love it!
```

**Short Negative:**
```
Awful
```

## Intensity Levels

Each basic sentiment (positive/negative) has intensity:
- **Very**: |score| > 0.7
- **Moderate**: 0.3 < |score| < 0.7
- **Slight**: 0.05 < |score| < 0.3

## Confidence Scores

- **High (>0.7)**: Strong agreement between analyzers
- **Medium (0.4-0.7)**: Moderate confidence
- **Low (<0.4)**: Uncertain, possibly ambiguous

## Usage in Multimodal Context

When combined with audio and visual:
- Text says "I'm fine" (neutral)
- Audio shows sadness (negative tone)
- Visual shows frown (negative expression)
- **Result**: Mixed or actually negative (sarcasm/politeness)

This helps detect when people say one thing but mean another!
