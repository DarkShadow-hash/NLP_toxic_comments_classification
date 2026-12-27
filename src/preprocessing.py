"""Model-specific text preprocessing pipelines for toxicity classification.

Two deliberately distinct pipelines are provided:
1. `clean_text_baseline`: Aggressive normalization tailored to bag-of-n-grams
   TF-IDF representations (lowercasing, URL/IP/HTML removal, contraction
   expansion, punctuation stripping, optional negation-safe stopword removal).
2. `clean_text_transformer`: Minimal cleaning tailored to pretrained subword
   Transformers (`distilroberta-base` / `roberta-base`), removing only HTML,
   URLs, and excess whitespace while preserving capitalization (`STOP!`) and
   punctuation (`!!!`) that carry strong toxicity signals.
"""

from __future__ import annotations

import html
import re
import unicodedata
from typing import Iterable, Literal, Optional

import pandas as pd

# ---------------------------------------------------------------------------
# Compiled Regular Expressions
# ---------------------------------------------------------------------------
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"(?:https?://\S+|www\.\S+)", flags=re.IGNORECASE)
_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
# IPv6 addresses: either the full 8-group form, or the compressed "::" form.
# The previous pattern also matched clock times ("12:30:45") and ratios ("1:2:3").
_IPV6_RE = re.compile(
    r"\b(?:[0-9a-fA-F]{1,4}:){7}[0-9a-fA-F]{1,4}\b"
    r"|\b(?:[0-9a-fA-F]{1,4}:){1,6}:(?:[0-9a-fA-F]{1,4}(?::[0-9a-fA-F]{1,4}){0,5})?"
)
# Common Wikipedia talk-page timestamps, e.g. "14:32, 12 March 2011 (UTC)"
_WIKI_TIMESTAMP_RE = re.compile(
    r"\b\d{1,2}:\d{2},\s+\d{1,2}\s+[A-Za-z]+\s+\d{4}\s*\(UTC\)",
    flags=re.IGNORECASE,
)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]")
_WHITESPACE_RE = re.compile(r"\s+")

# Typographic apostrophes (’ ‘) appear in 932 training comments (EDA §5). They are
# normalized to "'" so that contractions such as "don’t" are expanded and the
# negation "not" is not lost.
_APOSTROPHE_TABLE = str.maketrans({"\u2019": "'", "\u2018": "'"})

# Placeholder tokens (EDA §5): Wikipedia artifacts are replaced rather than deleted.
# Their presence is a weak signal (URLs and signatures are more frequent in clean
# comments, IPv4 addresses in toxic ones), while each unique URL or IP would
# otherwise create its own useless sparse feature.
URL_TOKEN = " URL "
IP_TOKEN = " IPADDR "
TIMESTAMP_TOKEN = " WIKITIMESTAMP "

# Common English contractions expanded before stripping punctuation so that
# negation cues ("not") are never lost in the TF-IDF pipeline.
_CONTRACTION_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bcan't\b", re.IGNORECASE), "cannot"),
    (re.compile(r"\bwon't\b", re.IGNORECASE), "will not"),
    (re.compile(r"\bshan't\b", re.IGNORECASE), "shall not"),
    (re.compile(r"\bain't\b", re.IGNORECASE), "is not"),
    (re.compile(r"n't\b", re.IGNORECASE), " not"),
    (re.compile(r"'re\b", re.IGNORECASE), " are"),
    (re.compile(r"'s\b", re.IGNORECASE), " is"),
    (re.compile(r"'d\b", re.IGNORECASE), " would"),
    (re.compile(r"'ll\b", re.IGNORECASE), " will"),
    (re.compile(r"'ve\b", re.IGNORECASE), " have"),
    (re.compile(r"'m\b", re.IGNORECASE), " am"),
)

# Negation tokens that MUST NEVER be removed as stopwords, because flipping
# "not an idiot" -> "idiot" reverses toxicity semantics.
NEGATION_WORDS: frozenset[str] = frozenset(
    {
        "no",
        "not",
        "nor",
        "never",
        "neither",
        "none",
        "nothing",
        "nowhere",
        "hardly",
        "barely",
        "scarcely",
        "cannot",
        "without",
    }
)

# Compact, dependency-free English stopword list explicitly excluding negations.
BASELINE_STOPWORDS: frozenset[str] = (
    frozenset(
        {
            "a",
            "about",
            "above",
            "after",
            "again",
            "against",
            "all",
            "am",
            "an",
            "and",
            "any",
            "are",
            "as",
            "at",
            "be",
            "because",
            "been",
            "before",
            "being",
            "below",
            "between",
            "both",
            "but",
            "by",
            "could",
            "did",
            "do",
            "does",
            "doing",
            "down",
            "during",
            "each",
            "few",
            "for",
            "from",
            "further",
            "had",
            "has",
            "have",
            "having",
            "he",
            "her",
            "here",
            "hers",
            "herself",
            "him",
            "himself",
            "his",
            "how",
            "i",
            "if",
            "in",
            "into",
            "is",
            "it",
            "its",
            "itself",
            "just",
            "me",
            "more",
            "most",
            "my",
            "myself",
            "of",
            "off",
            "on",
            "once",
            "only",
            "or",
            "other",
            "our",
            "ours",
            "ourselves",
            "out",
            "over",
            "own",
            "same",
            "she",
            "should",
            "so",
            "some",
            "such",
            "than",
            "that",
            "the",
            "their",
            "theirs",
            "them",
            "themselves",
            "then",
            "there",
            "these",
            "they",
            "this",
            "those",
            "through",
            "to",
            "too",
            "under",
            "until",
            "up",
            "very",
            "was",
            "we",
            "were",
            "what",
            "when",
            "where",
            "which",
            "while",
            "who",
            "whom",
            "why",
            "will",
            "with",
            "would",
            "you",
            "your",
            "yours",
            "yourself",
            "yourselves",
        }
    )
    - NEGATION_WORDS
)


def _safe_str(text: Optional[str]) -> str:
    """Convert raw input (including None or NaN) safely into a Python string."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    return str(text)

def _strip_accents(text: str) -> str:
    """Remove accents while keeping the base letter (e.g. "café" -> "cafe").

    Accented Latin letters are the third most frequent non-ASCII characters in
    the corpus (EDA §5); deleting them would split words ("café" -> "caf").
    """
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))

def clean_text_baseline(
    text: Optional[str],
    remove_stopwords: bool = False,
) -> str:
    """Clean and normalize raw comment text for TF-IDF + Logistic Regression.

    Steps:
        1. Unescape HTML entities and strip HTML tags.
        2. Replace URLs, Wikipedia UTC timestamps and IPv4/IPv6 addresses with placeholder tokens (URL, WIKITIMESTAMP, IPADDR).
        3. Lowercase and expand English contractions (preserving negations).
        4. Normalize punctuation to whitespace and collapse repeated spaces.
        5. Optionally drop non-negation stopwords.

    Args:
        text: Raw comment text.
        remove_stopwords: If True, remove stopwords from `BASELINE_STOPWORDS`
            while preserving all words in `NEGATION_WORDS`.

    Returns:
        Normalized string ready for TF-IDF vectorization.
    """
    cleaned = html.unescape(_safe_str(text))
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = _URL_RE.sub(URL_TOKEN, cleaned)
    cleaned = _WIKI_TIMESTAMP_RE.sub(TIMESTAMP_TOKEN, cleaned)
    cleaned = _IPV4_RE.sub(IP_TOKEN, cleaned)
    cleaned = _IPV6_RE.sub(IP_TOKEN, cleaned)

    cleaned = cleaned.translate(_APOSTROPHE_TABLE)
    cleaned = _strip_accents(cleaned)
    cleaned = cleaned.lower()
    for pattern, replacement in _CONTRACTION_PATTERNS:
        cleaned = pattern.sub(replacement, cleaned)

    cleaned = _NON_ALNUM_RE.sub(" ", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()

    if remove_stopwords and cleaned:
        tokens = [tok for tok in cleaned.split(" ") if tok not in BASELINE_STOPWORDS]
        cleaned = " ".join(tokens)

    return cleaned


def clean_text_transformer(text: Optional[str]) -> str:
    """Apply minimal cleaning tailored to pretrained subword Transformers.

    Preserves capitalization (e.g., ALL-CAPS shouting), punctuation (`!!!`),
    and original word morphology because RoBERTa/DistilRoBERTa BPE tokenizers
    were pretrained on cased natural text and leverage these cues.

    Steps:
        1. Unescape HTML entities and strip HTML tags.
        2. Replace URLs and IPv4 addresses with placeholder tokens (URL, IPADDR).
        3. Collapse excessive whitespace/newlines into single spaces.

    Args:
        text: Raw comment text.

    Returns:
        Lightly cleaned cased text ready for a Hugging Face tokenizer.
    """
    cleaned = html.unescape(_safe_str(text))
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = _URL_RE.sub(URL_TOKEN, cleaned)
    cleaned = _IPV4_RE.sub(IP_TOKEN, cleaned)
    cleaned = _IPV6_RE.sub(IP_TOKEN, cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def preprocess_texts(
    texts: Iterable[Optional[str]],
    mode: Literal["baseline", "transformer"] = "baseline",
    remove_stopwords: bool = False,
) -> list[str]:
    """Batch-preprocess an iterable of texts using the selected pipeline.

    Args:
        texts: Iterable of raw text comments.
        mode: Either `"baseline"` or `"transformer"`.
        remove_stopwords: Passed to `clean_text_baseline` when `mode="baseline"`.

    Returns:
        List of preprocessed strings in the same order.

    Raises:
        ValueError: If `mode` is not `"baseline"` or `"transformer"`.
    """
    if mode == "baseline":
        return [
            clean_text_baseline(text, remove_stopwords=remove_stopwords)
            for text in texts
        ]
    if mode == "transformer":
        return [clean_text_transformer(text) for text in texts]
    raise ValueError(f"Unsupported preprocessing mode: {mode!r}. Expected 'baseline' or 'transformer'.")


def preprocess_series(
    series: pd.Series,
    mode: Literal["baseline", "transformer"] = "baseline",
    remove_stopwords: bool = False,
) -> pd.Series:
    """Preprocess a pandas Series of comments while preserving its index.

    Args:
        series: Pandas Series containing raw comments.
        mode: Either `"baseline"` or `"transformer"`.
        remove_stopwords: Passed to `clean_text_baseline` when `mode="baseline"`.

    Returns:
        Pandas Series of cleaned text with the original index.
    """
    cleaned = preprocess_texts(
        series.tolist(),
        mode=mode,
        remove_stopwords=remove_stopwords,
    )
    return pd.Series(cleaned, index=series.index, dtype="object")
