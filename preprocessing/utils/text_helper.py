"""
Text processing and metadata extraction utilities.
Handles HTML stripping, unicode fixing, and calculates heuristic metrics 
(word counts, stopword density) for dataset quality filtering.
"""

import warnings
import logging

import nltk
from ftfy import fix_text
from bs4 import BeautifulSoup, MarkupResemblesLocatorWarning
from spacy.lang.pt import Portuguese

# Suppress BeautifulSoup warnings about URLs looking like filenames
warnings.filterwarnings("ignore", category=MarkupResemblesLocatorWarning)

# Initialize SpaCy for advanced sentence boundary detection
nlp = Portuguese()
nlp.add_pipe("sentencizer")
nltk.download("stopwords")
stopwords = nltk.corpus.stopwords.words("portuguese")

# Pre-compute a set for O(1) stopword lookups (significantly faster than list iteration)
STOPWORDS_SET = set(nltk.corpus.stopwords.words("portuguese"))

logger = logging.getLogger(__name__)

def paragraph_to_document(example):
    """
    Cleans raw HTML and fixes encoding errors in web-scraped corpora (e.g., brWaC).
    Reconstructs full documents from disjointed paragraph lists.
    """
    list_doc = []

    for row in example["text"]:
        str_doc = ""
        for paragraph in row["paragraphs"]:
            for doc in paragraph:
                soup = BeautifulSoup(doc, "html.parser")

                str_doc += fix_text(soup.get_text()) + "\n"

        list_doc.append(str_doc)
    return {"text": list_doc}


def get_document_metadata_paragraphs_spacy(row):
    """
    Uses SpaCy's sentencizer to strictly segment documents into natural paragraphs,
    then calculates quality heuristics for each segment.
    """

    list_paragraph = []
    list_words = []
    list_stopwords = []
    list_average = []

    for doc in row["text"]:
        nlp.max_length = 100_000_000 
        output = nlp(doc[:100_000_000])

        for pgraph in output.sents:
            paragraph = pgraph.text
            paragraph = paragraph.strip()

            if len(paragraph.split()) < 2:
                continue

            stopwords_cnt = 0
            for word in paragraph.split():
                for stop in stopwords:
                    if stop.casefold() == word.casefold():  
                        stopwords_cnt += 1
                        break  

            characters = 0
            for word in paragraph.split():
                characters += len(word)

            list_paragraph.append(paragraph)
            list_words.append(len(paragraph.split()))
            list_stopwords.append(stopwords_cnt)
            list_average.append(characters / len(paragraph.split()))

    return {
        "paragraphs": list_paragraph,
        "num_words": list_words,
        "stopwords": list_stopwords,
        "average": list_average,
    }

def get_document_metadata_paragraphs(row):
    """
    Fast, newline-based paragraph segmentation. Calculates quality heuristics 
    for each paragraph without the overhead of the SpaCy engine.
    """

    list_paragraph = []
    list_words = []
    list_stopwords = []
    list_average = []

    for doc in row["text"]:
        for paragraph in doc.split("\n"):
            paragraph = paragraph.strip()

            # Skip single or empty-worded paragraphs
            if len(paragraph.split()) < 2:
                continue

            # Count how many stopwords are in the paragraph
            stopwords_cnt = 0
            for word in paragraph.split():
                for stop in stopwords:
                    if stop.casefold() == word.casefold():  # insensitive case
                        stopwords_cnt += 1
                        break  # count once and speed up everything

            # Count non whitespace characters
            characters = 0
            for word in paragraph.split():
                characters += len(word)

            list_paragraph.append(paragraph)
            list_words.append(len(paragraph.split()))
            list_stopwords.append(stopwords_cnt)
            list_average.append(characters / len(paragraph.split()))

    return {
        "paragraphs": list_paragraph,
        "num_words": list_words,
        "stopwords": list_stopwords,
        "average": list_average,
    }

def get_document_metadata_entire_text(row):
    """
    Calculates metadata for the ENTIRE document as a single unit, avoiding 
    paragraph fragmentation. Optimized for long-context models (e.g., 8192 tokens).
    """
    list_docs = []
    list_words = []
    list_stopwords = []
    list_average = []

    for doc in row["text"]:
        words = doc.split()
        num_words = len(words)

        # Skip if doc is too short (e.g. < 100 words) to save compute
        if num_words < 100:
            continue

        stopwords_cnt = 0
        total_chars = 0

        for word in words:
            total_chars += len(word)
            # Fast lookup using set
            if word.casefold() in STOPWORDS_SET:
                stopwords_cnt += 1

        avg_word_len = total_chars / num_words if num_words > 0 else 0

        list_docs.append(doc)
        list_words.append(num_words)
        list_stopwords.append(stopwords_cnt)
        list_average.append(avg_word_len)

    return {
        "text": list_docs,
        "num_words": list_words,
        "stopwords": list_stopwords,
        "average": list_average,
    }
