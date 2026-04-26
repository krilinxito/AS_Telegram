"""
preprocess.py [U+2014] Tokeniza, lematiza y aplica negation tagging a filtered_messages.json.
Produce processed_messages.json con tokens listos para analisis de sentimiento y vectorizacion.

Pipeline por mensaje:
  1. Contextualizar mensajes cortos (is_short=True):
       - Si tiene reply_to_id [U+2192] prepender texto del mensaje referenciado
       - Si no [U+2192] prepender texto del mensaje anterior en la lista (retroceso posicional)
  2. Lowercase + limpiar URLs y caracteres no alfabeticos
  3. Lematizar con spaCy (es_core_news_sm)
  4. Negation tagging: tokens tras negador [U+2192] prefijo NEG_ (ventana de 3)
  5. Eliminar stopwords (NLTK espanol), conservando tokens NEG_*
  6. Filtrar tokens vacios o de 1 caracter (excepto NEG_*)
"""

import json
import re
from pathlib import Path

import spacy
from nltk.corpus import stopwords

INPUT_PATH  = Path("data/filtered/filtered_messages.json")
OUTPUT_PATH = Path("data/processed/processed_messages.json")

# Tokens que disparan negation tagging (se eliminan como stopwords despues)
NEGATORS = {"no", "ni", "nunca", "jamas", "tampoco", "sin", "nada", "nadie"}

# Ventana de tokens a marcar tras una negacion
NEG_WINDOW = 3

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
NON_ALPHA_RE = re.compile(r"[^a-zaeiouun\s]", re.IGNORECASE)


def load_resources():
    nlp = spacy.load("es_core_news_sm", disable=["ner", "parser"])
    # Negators stay in sw so they're removed after triggering negation tagging
    sw = set(stopwords.words("spanish"))
    return nlp, sw


def clean_text(text: str) -> str:
    text = text.lower()
    text = URL_RE.sub(" ", text)
    text = NON_ALPHA_RE.sub(" ", text)
    return " ".join(text.split())


def lemmatize(text: str, nlp) -> list[str]:
    """Devuelve lista de lemas para el texto dado."""
    doc = nlp(text)
    return [token.lemma_ for token in doc if token.lemma_.strip()]


def apply_negation_tagging(tokens: list[str]) -> list[str]:
    """
    Recorre los tokens y cuando encuentra un negador, prefija los
    siguientes NEG_WINDOW tokens con 'NEG_'. El negador mismo se mantiene
    (se eliminara como stopword en el paso siguiente).
    """
    result = []
    neg_remaining = 0
    for tok in tokens:
        if tok in NEGATORS:
            neg_remaining = NEG_WINDOW
            result.append(tok)
        elif neg_remaining > 0:
            result.append(f"NEG_{tok}")
            neg_remaining -= 1
        else:
            result.append(tok)
    return result


def remove_stopwords(tokens: list[str], sw: set) -> list[str]:
    """Elimina stopwords, conservando siempre los tokens NEG_*."""
    return [
        tok for tok in tokens
        if tok.startswith("NEG_") or (tok not in sw and len(tok) > 1)
    ]


def build_context_text(msg: dict, id_to_text: dict, prev_text: str | None) -> str | None:
    """
    Devuelve el texto de contexto para un mensaje is_short, o None si no aplica.
    Prioridad: reply_to_id > mensaje anterior posicional.
    """
    if not msg.get("is_short"):
        return None

    if msg["reply_to_id"] and msg["reply_to_id"] in id_to_text:
        return id_to_text[msg["reply_to_id"]]

    return prev_text  # puede ser None si es el primer mensaje


def process_message(msg: dict, context_text: str | None, nlp, sw: set) -> dict:
    # Construir texto a procesar: contexto (si existe) + texto propio
    if context_text:
        full_text = f"{context_text} {msg['text']}"
    else:
        full_text = msg["text"]

    cleaned   = clean_text(full_text)
    lemmas    = lemmatize(cleaned, nlp)
    tagged    = apply_negation_tagging(lemmas)
    tokens    = remove_stopwords(tagged, sw)

    return {
        "id":           msg["id"],
        "date":         msg["date"],
        "sender_id":    msg["sender_id"],
        "sender_name":  msg["sender_name"],
        "text":         msg["text"],
        "context_text": context_text,
        "tokens":       tokens,
        "reply_to_id":  msg["reply_to_id"],
        "is_short":     msg.get("is_short", False),
        "reactions":    msg.get("reactions", {}),
        "type":         msg["type"],
    }


def main():
    print("Cargando recursos (spaCy + stopwords)...")
    nlp, sw = load_resources()

    with open(INPUT_PATH, encoding="utf-8") as f:
        filtered = json.load(f)

    # Indice id [U+2192] texto para resolver reply_to_id
    id_to_text = {msg["id"]: msg["text"] for msg in filtered}

    processed = []
    ctx_by_reply    = 0
    ctx_by_position = 0
    ctx_none        = 0

    for i, msg in enumerate(filtered):
        prev_text = filtered[i - 1]["text"] if i > 0 else None
        context_text = build_context_text(msg, id_to_text, prev_text)

        if msg.get("is_short"):
            if msg["reply_to_id"] and msg["reply_to_id"] in id_to_text:
                ctx_by_reply += 1
            elif context_text:
                ctx_by_position += 1
            else:
                ctx_none += 1

        processed.append(process_message(msg, context_text, nlp, sw))

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(processed, f, ensure_ascii=False, indent=2)

    # Log
    all_tokens = [tok for msg in processed for tok in msg["tokens"]]
    vocab      = set(all_tokens)
    from collections import Counter
    top20 = Counter(all_tokens).most_common(20)

    print(f"\nTotal mensajes procesados: {len(processed)}")
    print(f"\nContextualizacion de mensajes cortos (is_short):")
    print(f"  Por reply_to_id:  {ctx_by_reply}")
    print(f"  Por posicion:     {ctx_by_position}")
    print(f"  Sin contexto:     {ctx_none}")
    print(f"\nVocabulario total (tokens unicos): {len(vocab)}")
    print(f"\nTop 20 tokens mas frecuentes:")
    for tok, cnt in top20:
        print(f"  {tok:<20} {cnt}")
    print(f"\nGuardado en {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
