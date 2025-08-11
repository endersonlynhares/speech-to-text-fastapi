import jellyfish
from rapidfuzz import fuzz

def calculate_phonetic_similarity(text1: str, text2: str) -> float:
    codes1 = [jellyfish.metaphone(w) for w in text1.split()]
    codes2 = [jellyfish.metaphone(w) for w in text2.split()]
    if not codes1 or not codes2:
        return 0.0
    scores = []
    for c1 in codes1:
        best = max((1 - jellyfish.levenshtein_distance(c1, c2) / max(len(c1), len(c2), 1)) for c2 in codes2)
        scores.append(best)
    return sum(scores) / len(scores)

def calculate_semantic_similarity(text1: str, text2: str) -> float:
    return fuzz.token_set_ratio(text1, text2) / 100.0
