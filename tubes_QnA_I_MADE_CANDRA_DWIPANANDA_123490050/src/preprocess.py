# src/preprocess.py
import re

# optional sastrawi stemmer (fallback if not installed)
try:
    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
    factory = StemmerFactory()
    stemmer = factory.create_stemmer()
    _HAS_STEMMER = True
except Exception:
    stemmer = None
    _HAS_STEMMER = False

# simple Indonesian stopwords (small set) + you can extend
try:
    import nltk
    _ = nltk.corpus.stopwords.words('indonesian')
    IND_STOP = set(nltk.corpus.stopwords.words('indonesian'))
except Exception:
    # fallback small list
    IND_STOP = set(["yang","dan","di","ke","dari","untuk","dengan","itu","apa","siapa","bagaimana","mengapa","kapan","ada","akan","oleh"])

# keep some keywords even if in stopwords
KEYWORD_WHITELIST = {"ia","ria","rekinsa","rekinsa","automasi","instrumentasi"}

def normalize_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+|\S+@\S+", " ", text)
    text = re.sub(r"[^0-9a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def tokenize(text: str):
    return text.split()

def remove_stopwords(tokens):
    return [t for t in tokens if (t not in IND_STOP) or (t in KEYWORD_WHITELIST)]

def stem_tokens(tokens):
    if _HAS_STEMMER and stemmer:
        return [stemmer.stem(t) for t in tokens]
    return tokens

def preprocess(text: str) -> str:
    t = normalize_text(text)
    toks = tokenize(t)
    toks = remove_stopwords(toks)
    toks = stem_tokens(toks)
    return " ".join(toks)
