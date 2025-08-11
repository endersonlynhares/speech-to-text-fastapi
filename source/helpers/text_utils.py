import re
from better_profanity import profanity
from rapidfuzz import fuzz
import numpy as np
import jellyfish

WORD_RE = re.compile(r"\w+")

CONTRACTION_SPACE = {
    "shes": "she is", "hes": "he is", "its": "it is",
    "whos": "who is", "whats": "what is", "wheres": "where is",
    "hows": "how is", "whens": "when is", "whys": "why is",
    "im": "i am"
}

def preprocess_text(text: str) -> str:
    text = text.lower()
    text = text.replace("-", " ")
    for k, v in CONTRACTION_SPACE.items():
        text = re.sub(rf"\b{k}\b", v, text)
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def match_with_wildcards_regex(transcribed: str, target: str) -> bool:
    parts = [re.escape(part.strip()) for part in target.lower().split("...") if part.strip()]
    if not parts:
        return True

    pattern = ".*".join(parts)
    regex = re.compile(pattern)
    return bool(regex.search(transcribed.lower()))

def contains_profanity(text: str) -> bool:
    return profanity.contains_profanity(text)

def censor_profanity(text: str) -> str:
    return profanity.censor(text)

def tokenize(text: str) -> list[str]:
    return WORD_RE.findall(text.lower())

def metaphone_phrase(words: list[str]) -> str:
    # metaphone por palavra e junta com espaço
    return " ".join(jellyfish.metaphone(w) for w in words)

def get_fixed_parts(target: str) -> list[str]:
    # partes fixas já preprocessadas e sem vazios
    return [p.strip() for p in target.split("...") if p.strip()]

def best_window_similarity(transcribed: str, part: str) -> float:
    """
    Para uma parte fixa, procura a melhor janela no transcribed (n-grama) e combina:
    - similaridade textual (ratio, partial, token_sort)
    - similaridade fonética (metaphone + distância normalizada)
    Retorna [0..1].
    """
    t_tokens = tokenize(transcribed)
    p_tokens = tokenize(part)

    if not p_tokens or not t_tokens:
        return 0.0

    p_len = len(p_tokens)
    win_sizes = set([max(1, p_len - 1), p_len, p_len + 1])

    p_meta = metaphone_phrase(p_tokens)
    best = 0.0

    for w in win_sizes:
        if w > len(t_tokens):
            continue
        for i in range(0, len(t_tokens) - w + 1):
            win_tokens = t_tokens[i:i+w]
            win_text = " ".join(win_tokens)

            # Texto
            ratio = fuzz.ratio(win_text, part) / 100.0
            partial = fuzz.partial_ratio(win_text, part) / 100.0
            token_sort = fuzz.token_sort_ratio(win_text, part) / 100.0
            text_score = 0.3 * ratio + 0.4 * partial + 0.3 * token_sort

            # Fonética
            win_meta = metaphone_phrase(win_tokens)
            denom = max(len(p_meta), len(win_meta), 1)
            phon_score = 1.0 - (jellyfish.levenshtein_distance(p_meta, win_meta) / denom)

            # Combina
            final = 0.5 * text_score + 0.5 * phon_score
            if final > best:
                best = final

    return float(best)

def calculate_fixed_similarity(transcribed: str, fixed_parts: list[str]) -> float:
    """
    Média das melhores similaridades por parte fixa, usando janelas.
    """
    if not fixed_parts:
        return 1.0
    scores = [best_window_similarity(transcribed, part) for part in fixed_parts]
    return float(np.mean(scores))


def _tok(s: str) -> list[str]:
    return WORD_RE.findall(s.lower())

def anchors_match_exact(transcribed: str, fixed_parts: list[str], require_word_in_gap=True) -> bool:
    T = _tok(transcribed)
    start = 0
    prev_end = -1

    for k, part in enumerate(fixed_parts):
        P = _tok(part)
        if not P:
            continue
        found = False
        for j in range(start, len(T) - len(P) + 1):
            if T[j:j+len(P)] == P:
                if require_word_in_gap and k > 0 and j <= prev_end:
                    continue
                found = True
                prev_end = j + len(P) - 1
                start = prev_end + 1
                break
        if not found:
            return False
    return True