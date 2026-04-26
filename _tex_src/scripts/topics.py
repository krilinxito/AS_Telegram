"""
topics.py [U+2014] Descubre topicos con LDA y cruza con emociones NRC por mensaje.

Flujo:
  1. TF-IDF sobre tokens procesados
  2. LDA con K topicos (default 5, muestra coherencia para K=3..8)
  3. Asigna topico dominante a cada mensaje
  4. Cruza topico [U+00D7] emocion con los resultados de sentiment.py
  5. Guarda data/results/topic_emotion.json

Output:
  {
    "k": 5,
    "topics": [{ "id": 0, "top_words": [...], "emotion_dist": {...}, "sentiment_mean": -0.3 }],
    "messages": [{ "id": ..., "topic": 0, "topic_weight": 0.72 }]
  }
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import TfidfVectorizer

PROCESSED_PATH  = Path("data/processed/processed_messages.json")
SENTIMENT_PATH  = Path("../data/results/sentiment_results.json")
OUTPUT_PATH     = Path("../data/results/topic_emotion.json")

N_TOPICS   = 5
TOP_WORDS  = 12   # palabras por topico en el output
MIN_DF     = 3    # ignorar tokens que aparecen en < 3 mensajes

EMOTIONS = ["anger", "anticipation", "disgust", "fear", "joy", "sadness", "surprise", "trust"]


def build_corpus(msgs: list[dict]) -> tuple[list[str], list[int]]:
    """Devuelve (textos, ids) filtrando mensajes sin tokens."""
    texts, ids = [], []
    for m in msgs:
        tokens = [t for t in m["tokens"] if not t.startswith("NEG_")]
        if tokens:
            texts.append(" ".join(tokens))
            ids.append(m["id"])
    return texts, ids


def run_lda(texts: list[str], n_topics: int):
    vec = TfidfVectorizer(min_df=MIN_DF, max_df=0.85, ngram_range=(1, 2))
    X   = vec.fit_transform(texts)

    lda = LatentDirichletAllocation(
        n_components=n_topics,
        random_state=42,
        max_iter=20,
        learning_method="online",
    )
    doc_topics = lda.fit_transform(X)   # shape (n_docs, n_topics)
    return lda, vec, doc_topics


def top_words_for_topic(lda, vectorizer, topic_idx: int, n: int) -> list[str]:
    feature_names = vectorizer.get_feature_names_out()
    top_idxs = lda.components_[topic_idx].argsort()[-n:][::-1]
    return [feature_names[i] for i in top_idxs]


def run_kmeans(X, texts: list[str], doc_ids: list[int], vectorizer, n_clusters: int):
    """
    Agrupa mensajes con K-means sobre TF-IDF.
    Retorna (labels, topic_words) donde topic_words[k] = top palabras del cluster k.
    """
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = km.fit_predict(X)

    features = vectorizer.get_feature_names_out()
    topic_words = []
    for k in range(n_clusters):
        top_idxs = km.cluster_centers_[k].argsort()[-TOP_WORDS:][::-1]
        topic_words.append([features[i] for i in top_idxs])

    return labels, topic_words


def cross_topic_emotion(
    doc_ids: list[int],
    doc_topics: np.ndarray,
    sentiment_by_id: dict,
    n_topics: int,
) -> list[dict]:
    """
    Para cada topico calcula:
      - distribucion de emociones dominantes (%)
      - score de sentimiento promedio
    """
    topic_emotions   = [defaultdict(int) for _ in range(n_topics)]
    topic_scores     = [[] for _ in range(n_topics)]
    topic_msg_counts = [0] * n_topics

    for idx, msg_id in enumerate(doc_ids):
        dominant_topic  = int(np.argmax(doc_topics[idx]))
        topic_msg_counts[dominant_topic] += 1

        if msg_id in sentiment_by_id:
            s = sentiment_by_id[msg_id]
            topic_emotions[dominant_topic][s["dominant_emotion"]] += 1
            topic_scores[dominant_topic].append(s["sentiment_score"])

    topics_out = []
    for t in range(n_topics):
        total = topic_msg_counts[t] or 1
        emotion_dist = {e: round(topic_emotions[t].get(e, 0) / total, 3) for e in EMOTIONS}
        emotion_dist["neutral"] = round(topic_emotions[t].get("neutral", 0) / total, 3)
        scores = topic_scores[t]
        topics_out.append({
            "id":             t,
            "n_messages":     topic_msg_counts[t],
            "emotion_dist":   emotion_dist,
            "sentiment_mean": round(float(np.mean(scores)), 3) if scores else 0.0,
        })

    return topics_out


def main():
    with open(PROCESSED_PATH, encoding="utf-8") as f:
        msgs = json.load(f)
    with open(SENTIMENT_PATH, encoding="utf-8") as f:
        sentiment_list = json.load(f)

    sentiment_by_id = {s["id"]: s for s in sentiment_list}

    texts, doc_ids = build_corpus(msgs)
    print(f"Mensajes con tokens para LDA: {len(texts)}")

    # Explorar coherencia basica (perplexity) para K=3..8
    print("\nPerplexity por numero de topicos (menor = mejor ajuste al corpus):")
    for k in range(3, 9):
        vec_tmp = TfidfVectorizer(min_df=MIN_DF, max_df=0.85, ngram_range=(1, 2))
        X_tmp   = vec_tmp.fit_transform(texts)
        lda_tmp = LatentDirichletAllocation(n_components=k, random_state=42, max_iter=10)
        lda_tmp.fit(X_tmp)
        print(f"  K={k}: perplexity={lda_tmp.perplexity(X_tmp):.1f}")

    # --- LDA ---
    print(f"\nEntrenando LDA con K={N_TOPICS}...")
    lda, vectorizer, doc_topics = run_lda(texts, N_TOPICS)

    print(f"\nTopicos LDA (top {TOP_WORDS} palabras):")
    lda_words = []
    for t in range(N_TOPICS):
        words = top_words_for_topic(lda, vectorizer, t, TOP_WORDS)
        lda_words.append(words)
        print(f"  T{t}: {', '.join(words)}")

    topics_data = cross_topic_emotion(doc_ids, doc_topics, sentiment_by_id, N_TOPICS)
    for t, td in enumerate(topics_data):
        td["top_words"] = lda_words[t]

    lda_messages = [
        {
            "id":           doc_ids[i],
            "topic":        int(np.argmax(doc_topics[i])),
            "topic_weight": round(float(np.max(doc_topics[i])), 3),
        }
        for i in range(len(doc_ids))
    ]

    # --- K-Means (misma vectorizacion, distinto algoritmo) ---
    print(f"\nEntrenando K-Means con K={N_TOPICS}...")
    vec_km = TfidfVectorizer(min_df=MIN_DF, max_df=0.85, ngram_range=(1, 2))
    X_km   = vec_km.fit_transform(texts)
    km_labels, km_words = run_kmeans(X_km, texts, doc_ids, vec_km, N_TOPICS)

    print(f"\nClusteres K-Means (top {TOP_WORDS} palabras):")
    for k in range(N_TOPICS):
        print(f"  C{k}: {', '.join(km_words[k])}")

    # Cruce K-Means [U+00D7] emocion (mismo helper, adaptado con labels en vez de distribucion)
    km_emotion_counts  = [defaultdict(int) for _ in range(N_TOPICS)]
    km_scores          = [[] for _ in range(N_TOPICS)]
    km_msg_counts      = [0] * N_TOPICS
    for i, msg_id in enumerate(doc_ids):
        k = int(km_labels[i])
        km_msg_counts[k] += 1
        if msg_id in sentiment_by_id:
            s = sentiment_by_id[msg_id]
            km_emotion_counts[k][s["dominant_emotion"]] += 1
            km_scores[k].append(s["sentiment_score"])

    kmeans_data = []
    for k in range(N_TOPICS):
        total = km_msg_counts[k] or 1
        emotion_dist = {e: round(km_emotion_counts[k].get(e, 0) / total, 3) for e in EMOTIONS}
        emotion_dist["neutral"] = round(km_emotion_counts[k].get("neutral", 0) / total, 3)
        sc = km_scores[k]
        kmeans_data.append({
            "id":             k,
            "top_words":      km_words[k],
            "n_messages":     km_msg_counts[k],
            "emotion_dist":   emotion_dist,
            "sentiment_mean": round(float(np.mean(sc)), 3) if sc else 0.0,
        })

    km_messages = [
        {"id": doc_ids[i], "cluster": int(km_labels[i])}
        for i in range(len(doc_ids))
    ]

    output = {
        "k": N_TOPICS,
        "lda": {
            "topics":   topics_data,
            "messages": lda_messages,
        },
        "kmeans": {
            "clusters":  kmeans_data,
            "messages":  km_messages,
        },
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    def print_topic_table(label, items, id_key="id"):
        print(f"\n{label}")
        print(f"  {'ID':<5} {'Msgs':>5} {'Sent.':>7}  Top emocion")
        print("  " + "-" * 45)
        for td in items:
            top_e = max({e: td["emotion_dist"][e] for e in EMOTIONS}, key=lambda e: td["emotion_dist"][e])
            print(f"  {td[id_key]:<5} {td['n_messages']:>5}  {td['sentiment_mean']:>+.3f}    {top_e} ({td['emotion_dist'][top_e]*100:.0f}%)")

    print_topic_table("LDA [U+2014] Topicos [U+00D7] Emocion:", topics_data)
    print_topic_table("K-Means [U+2014] Clusteres [U+00D7] Emocion:", kmeans_data)

    print(f"\nGuardado en {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
