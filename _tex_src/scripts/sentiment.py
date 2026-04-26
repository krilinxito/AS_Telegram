"""
sentiment.py [U+2014] Clasifica cada mensaje con dos metodos complementarios:

  1. Lexicon + suma de scores  (campos: sentiment_score, sentiment, emotion_vector, dominant_emotion)
  2. Similitud de coseno TF-IDF vs vector de direccion del lexicon
     (campos: cosine_score, cosine_sentiment)

Los NEG_ tokens invierten score y emociones en ambos metodos.
Guarda en data/results/sentiment_results.json
"""

import json
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

# Emojis en texto [U+2192] score + emociones NRC
EMOJI_MAP = {
    "[FACE_WITH_TEARS]": {"score":  2, "emotions": ["joy", "positive"]},
    "[SMILING_FACE_WI]": {"score":  2, "emotions": ["joy", "positive", "trust"]},
    "[PERSON_WITH_FOL]": {"score":  1, "emotions": ["trust", "positive", "anticipation"]},
    "[ROCKET]": {"score":  2, "emotions": ["anticipation", "joy", "positive"]},
    "[WHITE_HEAVY_CHE]": {"score":  2, "emotions": ["positive", "trust"]},
    "[ELECTRIC_LIGHT_]": {"score":  1, "emotions": ["anticipation", "joy"]},
    "[THUMBS_UP_SIGN]": {"score":  2, "emotions": ["positive", "trust"]},
    "[PENSIVE_FACE]": {"score": -2, "emotions": ["sadness", "negative"]},
    "[CRYING_FACE]": {"score": -2, "emotions": ["sadness", "negative", "fear"]},
    "[FACE_WITH_PLEAD]": {"score": -1, "emotions": ["fear", "sadness"]},
    "[MELTING_FACE]": {"score": -2, "emotions": ["disgust", "sadness", "negative"]},
    "[SMILING_FACE_WI]": {"score": -1, "emotions": ["sadness", "joy"]},
    "[POLICE_CARS_REV]": {"score": -1, "emotions": ["fear", "anticipation", "negative"]},
    "[WARNING_SIGN]":  {"score": -1, "emotions": ["fear", "anticipation"]},
    "[LARGE_RED_CIRCL]": {"score": -1, "emotions": ["negative", "anger"]},
}

# Reacciones recibidas [U+2192] score + emociones (respuesta colectiva del grupo)
REACTION_MAP = {
    "[THUMBS_UP_SIGN]":    {"score":  2, "emotions": ["positive", "trust"]},
    "[THUMBS_DOWN_SIG]":    {"score": -2, "emotions": ["negative", "anger"]},
    "[HEAVY_BLACK_HEA][U+200D][FIRE]": {"score":  3, "emotions": ["joy", "positive", "trust"]},
    "[HEAVY_BLACK_HEA]":    {"score":  2, "emotions": ["joy", "positive", "trust"]},
    "[FACE_WITH_TEARS]":    {"score":  2, "emotions": ["joy", "positive"]},
    "[CRYING_FACE]":    {"score": -2, "emotions": ["sadness", "negative"]},
}


def is_emoji(char: str) -> bool:
    cat = unicodedata.category(char)
    return cat in ("So", "Sm") or ord(char) > 0x1F300


def extract_emoji_signal(text: str) -> tuple[float, dict]:
    """Score y conteo de emociones de los emojis presentes en el texto."""
    score = 0.0
    emotions: dict[str, int] = defaultdict(int)
    for ch in text:
        if is_emoji(ch) and ch in EMOJI_MAP:
            entry = EMOJI_MAP[ch]
            score += entry["score"]
            for e in entry["emotions"]:
                emotions[e] += 1
    return score, dict(emotions)


def extract_reaction_signal(reactions: dict) -> tuple[float, dict]:
    """Score y conteo de emociones de las reacciones recibidas por el mensaje."""
    score = 0.0
    emotions: dict[str, int] = defaultdict(int)
    for emoji, count in reactions.items():
        if emoji in REACTION_MAP:
            entry = REACTION_MAP[emoji]
            score += entry["score"] * count
            for e in entry["emotions"]:
                emotions[e] += count
    return score, dict(emotions)

PROCESSED_PATH = Path("data/processed/processed_messages.json")
LEXICON_PATH   = Path("../data/lexicon.json")
OUTPUT_PATH    = Path("../data/results/sentiment_results.json")

EMOTIONS = ["anger", "anticipation", "disgust", "fear", "joy", "sadness", "surprise", "trust"]

# Cuando un token esta negado, sus emociones se invierten con este mapa
NEG_EMOTION_MAP = {
    "joy":          "sadness",
    "sadness":      "joy",
    "anger":        "trust",
    "trust":        "anger",
    "fear":         "trust",
    "disgust":      "trust",
    "anticipation": "surprise",
    "surprise":     "anticipation",
    "positive":     "negative",
    "negative":     "positive",
}


def load_lexicon(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    return {k: v for k, v in raw.items() if not k.startswith("_")}


def score_message(tokens: list[str], lexicon: dict) -> dict:
    score        = 0.0
    emotion_vec  = defaultdict(int)
    tokens_scored = 0

    for tok in tokens:
        is_neg  = tok.startswith("NEG_")
        base    = tok[4:] if is_neg else tok
        entry   = lexicon.get(base)

        if entry is None:
            continue

        tokens_scored += 1
        tok_score    = entry["score"]
        tok_emotions = entry["emotions"]

        if is_neg:
            tok_score = -tok_score
            tok_emotions = [NEG_EMOTION_MAP.get(e, e) for e in tok_emotions]

        score += tok_score
        for e in tok_emotions:
            emotion_vec[e] += 1

    # Emocion dominante (excluyendo positive/negative)
    filtered = {e: emotion_vec[e] for e in EMOTIONS if emotion_vec[e] > 0}
    dominant = max(filtered, key=filtered.get) if filtered else "neutral"

    sentiment = "positive" if score > 0 else ("negative" if score < 0 else "neutral")

    return {
        "sentiment_score":  round(score, 3),
        "sentiment":        sentiment,
        "emotion_vector":   {e: emotion_vec[e] for e in EMOTIONS},
        "dominant_emotion": dominant,
        "tokens_scored":    tokens_scored,
    }


def build_cosine_scores(msgs: list[dict], lexicon: dict) -> dict[int, dict]:
    """
    Calcula similitud de coseno entre cada mensaje y el vector de direccion
    del lexicon en el espacio TF-IDF.

    Retorna {msg_id: {"cosine_score": float, "cosine_sentiment": str}}
    """
    # Corpus: todos los tokens (incluyendo NEG_) como texto
    corpus, ids = [], []
    for m in msgs:
        toks = m["tokens"]
        if toks:
            corpus.append(" ".join(toks))
            ids.append(m["id"])

    vectorizer = TfidfVectorizer(min_df=1)
    X = vectorizer.fit_transform(corpus)           # (n_docs, n_features)
    features = vectorizer.get_feature_names_out()  # (n_features,)

    # Vector de direccion del lexicon: cada feature recibe su score
    direction = np.zeros(len(features))
    for i, feat in enumerate(features):
        if feat.startswith("neg_"):
            # TfidfVectorizer lowercases por defecto [U+2192] NEG_X [U+2192] neg_x
            base = feat[4:]
            entry = lexicon.get(base)
            if entry:
                direction[i] = -entry["score"]
        else:
            entry = lexicon.get(feat)
            if entry:
                direction[i] = entry["score"]

    sent_norm = np.linalg.norm(direction)
    if sent_norm == 0:
        return {msg_id: {"cosine_score": 0.0, "cosine_sentiment": "neutral"} for msg_id in ids}

    # Producto punto X [U+00B7] direction, normalizado por normas
    dot   = X.dot(direction)                             # (n_docs,)
    norms = np.sqrt(X.power(2).sum(axis=1)).A1          # (n_docs,)
    cosines = dot / (norms * sent_norm + 1e-10)

    result = {}
    for i, msg_id in enumerate(ids):
        s = float(cosines[i])
        result[msg_id] = {
            "cosine_score":     round(s, 4),
            "cosine_sentiment": "positive" if s > 0.01 else ("negative" if s < -0.01 else "neutral"),
        }
    return result


def main():
    lexicon = load_lexicon(LEXICON_PATH)

    with open(PROCESSED_PATH, encoding="utf-8") as f:
        msgs = json.load(f)

    # Metodo 1: lexicon + suma
    results = []
    for msg in msgs:
        scored = score_message(msg["tokens"], lexicon)
        results.append({
            "id":          msg["id"],
            "date":        msg["date"],
            "sender_id":   msg["sender_id"],
            "sender_name": msg["sender_name"],
            **scored,
        })

    # Metodo 2: similitud de coseno [U+2014] enriquece los resultados in-place
    print("Calculando similitud de coseno...")
    cosine_by_id = build_cosine_scores(msgs, lexicon)
    for r in results:
        extra = cosine_by_id.get(r["id"], {"cosine_score": 0.0, "cosine_sentiment": "neutral"})
        r.update(extra)

    # Metodo 3: enriquecimiento con emojis + reacciones
    print("Enriqueciendo con emojis y reacciones...")
    msg_by_id = {m["id"]: m for m in msgs}
    for r in results:
        msg = msg_by_id[r["id"]]
        emoji_score, emoji_emo  = extract_emoji_signal(msg.get("text", ""))
        react_score, react_emo  = extract_reaction_signal(msg.get("reactions", {}))

        combined_score = r["sentiment_score"] + emoji_score + react_score

        # Fusionar emotion_vectors
        combined_vec = defaultdict(int)
        for e in EMOTIONS:
            combined_vec[e] += r["emotion_vector"].get(e, 0)
        for e, c in emoji_emo.items():
            if e in EMOTIONS:
                combined_vec[e] += c
        for e, c in react_emo.items():
            if e in EMOTIONS:
                combined_vec[e] += c

        filtered = {e: combined_vec[e] for e in EMOTIONS if combined_vec[e] > 0}
        combined_dominant = max(filtered, key=filtered.get) if filtered else "neutral"

        r.update({
            "emoji_score":               round(emoji_score, 3),
            "emoji_emotions":            emoji_emo,
            "reaction_score":            round(react_score, 3),
            "reaction_emotions":         react_emo,
            "combined_score":            round(combined_score, 3),
            "combined_sentiment":        "positive" if combined_score > 0 else ("negative" if combined_score < 0 else "neutral"),
            "combined_emotion_vector":   dict(combined_vec),
            "combined_dominant_emotion": combined_dominant,
        })

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # Log
    from collections import Counter
    sentiments = Counter(r["sentiment"] for r in results)
    emotions   = Counter(r["dominant_emotion"] for r in results)
    no_cov     = sum(1 for r in results if r["tokens_scored"] == 0)

    print(f"Mensajes clasificados: {len(results)}")
    print(f"Sin cobertura lexica:  {no_cov} ({100*no_cov/len(results):.1f}%) [U+2192] neutral por defecto")
    print()
    print("Distribucion de sentimiento:")
    for s, c in sentiments.most_common():
        print(f"  {s:<10} {c:>5}  ({100*c/len(results):.1f}%)")
    print()
    print("Emocion dominante mas frecuente:")
    for e, c in emotions.most_common(8):
        print(f"  {e:<15} {c:>5}  ({100*c/len(results):.1f}%)")
    from collections import Counter

    agree_cosine   = sum(1 for r in results if r["sentiment"] == r["cosine_sentiment"])
    agree_combined = sum(1 for r in results if r["sentiment"] == r["combined_sentiment"])
    msgs_enriched  = sum(1 for r in results if r["emoji_score"] != 0 or r["reaction_score"] != 0)

    print(f"\nAcuerdo lexicon vs coseno:    {agree_cosine}/{len(results)} ({100*agree_cosine/len(results):.1f}%)")
    print(f"Acuerdo lexicon vs combined:  {agree_combined}/{len(results)} ({100*agree_combined/len(results):.1f}%)")
    print(f"Mensajes enriquecidos (emoji/reaccion): {msgs_enriched}")

    print("\nDistribucion combined_sentiment:")
    for s, c in Counter(r["combined_sentiment"] for r in results).most_common():
        print(f"  {s:<10} {c:>5}  ({100*c/len(results):.1f}%)")

    print(f"\nGuardado en {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
