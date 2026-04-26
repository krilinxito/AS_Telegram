"""
filter.py [U+2014] Filtra raw_messages.json y produce filtered_messages.json.

Excluye:
  - Mensajes de servicio (entradas/salidas de miembros, etc.)
  - Media sin texto (sticker, gif, voice, audio, video)
  - Fotos y documentos sin caption
  - Forwards (contenido externo, no refleja sentimiento del grupo)
  - Texto vacio o que solo contiene URLs

Agrega:
  - is_short: True si el mensaje tiene exactamente 1 palabra
    [U+2192] en Fase 3 se contextualizara con el mensaje que responde via reply_to_id
"""

import json
import re
from pathlib import Path

INPUT_PATH  = Path("data/raw/raw_messages.json")
OUTPUT_PATH = Path("data/filtered/filtered_messages.json")

# Tipos de media que no tienen texto util para NLP
MEDIA_NO_TEXT = {"sticker", "gif", "voice", "audio", "video"}

# Regex: detecta si el texto es solo URL(s) y nada mas
URL_ONLY_RE = re.compile(
    r"^[\s]*"
    r"(https?://\S+|www\.\S+)"
    r"[\s]*$",
    re.IGNORECASE,
)


def is_url_only(text: str) -> bool:
    return bool(URL_ONLY_RE.match(text))


def filter_message(msg: dict) -> str | None:
    """
    Devuelve la razon de descarte, o None si el mensaje pasa el filtro.
    """
    if msg["type"] == "service":
        return "service"

    if msg["is_forward"]:
        return "forward"

    if msg["type"] in MEDIA_NO_TEXT:
        return "media_no_text"

    # Foto o documento sin caption
    if msg["type"] in ("photo", "document") and not msg["text"].strip():
        return "media_no_caption"

    text = msg["text"].strip()

    if not text:
        return "empty_text"

    if is_url_only(text):
        return "url_only"

    return None  # pasa


def main():
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(INPUT_PATH, encoding="utf-8") as f:
        raw = json.load(f)

    filtered = []
    discarded = {}  # razon [U+2192] count

    for msg in raw:
        reason = filter_message(msg)
        if reason:
            discarded[reason] = discarded.get(reason, 0) + 1
            continue

        # Marcar mensajes de 1 palabra para contextualizacion en Fase 3
        word_count = len(msg["text"].split())
        msg["is_short"] = word_count == 1

        filtered.append(msg)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(filtered, f, ensure_ascii=False, indent=2)

    # Log de resultados
    total_raw      = len(raw)
    total_kept     = len(filtered)
    total_discarded = total_raw - total_kept

    print(f"Total raw:       {total_raw}")
    print(f"Conservados:     {total_kept}  ({100 * total_kept / total_raw:.1f}%)")
    print(f"Descartados:     {total_discarded}  ({100 * total_discarded / total_raw:.1f}%)")
    print()
    print("Desglose de descartados:")
    for reason, count in sorted(discarded.items(), key=lambda x: -x[1]):
        print(f"  {reason:<20} {count}")
    print()
    shorts = sum(1 for m in filtered if m.get("is_short"))
    print(f"Mensajes is_short (1 palabra): {shorts}")
    print(f"\nGuardado en {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
