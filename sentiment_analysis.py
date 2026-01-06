"""
Sentiment Analysis Script
-------------------------
Performs sentiment analysis on text input using NLTK's
VADER Sentiment Analyzer and classifies sentiment as:
Positive, Negative, or Neutral.

Author: Akash Salan
"""

from nltk.sentiment import SentimentIntensityAnalyzer
import nltk
from typing import Tuple, Dict


def ensure_vader_lexicon():
    try:
        nltk.data.find("sentiment/vader_lexicon.zip")
    except LookupError:
        nltk.download("vader_lexicon")


def classify_sentiment(scores: Dict[str, float]) -> str:
    compound = scores.get("compound", 0.0)

    if compound >= 0.05:
        return "Positive"
    elif compound <= -0.05:
        return "Negative"
    return "Neutral"


def analyze_text(
    text: str, analyzer: SentimentIntensityAnalyzer
) -> Tuple[str, Dict[str, float]]:
    scores = analyzer.polarity_scores(text)
    sentiment = classify_sentiment(scores)
    return sentiment, scores


def display_result(label: str, text: str, sentiment: str, scores: Dict[str, float]):
    print(f"\n{label}")
    print(f"Text      : {text}")
    print(f"Sentiment : {sentiment}")
    print(f"Scores    : {scores}")


def main():
    print("=== Sentiment Analysis using VADER (NLTK) ===")

    ensure_vader_lexicon()
    analyzer = SentimentIntensityAnalyzer()

    user_input = input("\nEnter a sentence to analyze: ").strip()
    sentiment, scores = analyze_text(user_input, analyzer)
    display_result("Result", user_input, sentiment, scores)

    test_sentences = [
        "I absolutely loved the service, it was amazing!",
        "This is the worst experience I have ever had.",
        "The meeting is scheduled for 3 PM tomorrow."
    ]

    print("\n=== Test Sentences ===")
    for idx, sentence in enumerate(test_sentences, start=1):
        sentiment, scores = analyze_text(sentence, analyzer)
        display_result(f"Test {idx}", sentence, sentiment, scores)


if __name__ == "__main__":
    main()
