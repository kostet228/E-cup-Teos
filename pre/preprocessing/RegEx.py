# RegEx.py
import re


def clean_pattern(text_with_patterns):
    text = re.sub(r'https?://\S+|www\.\S+', '', text_with_patterns)
    text = re.sub(r'\S+@\S+', '', text)
    text = re.sub(r'\+?\d[\d\s\(\)-]{10,}', '', text)
    text = re.sub(r'[^а-яёa-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text