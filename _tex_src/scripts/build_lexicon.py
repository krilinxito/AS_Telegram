"""
build_lexicon.py [U+2014] Analiza cobertura del lexicon sobre los mensajes procesados.

Genera data/lexicon_gaps.json: lista de tokens frecuentes sin score asignado,
ordenados por frecuencia, para revision manual.

Flujo de uso:
  1. python build_lexicon.py        [U+2192] ver cobertura y gaps
  2. Editar data/lexicon.json       [U+2192] asignar scores a los gaps relevantes
  3. python build_lexicon.py        [U+2192] verificar que la cobertura mejoro
"""

import json
from collections import Counter
from pathlib import Path

LEXICON_PATH   = Path("../data/lexicon.json")
PROCESSED_PATH = Path("data/processed/processed_messages.json")
GAPS_PATH      = Path("../data/lexicon_gaps.json")

# Tokens a ignorar en el analisis de gaps (no aportan sentimiento por naturaleza)
IGNORE_PREFIXES = {"NEG_"}
IGNORE_TOKENS   = {
    # verbos auxiliares y copulativos
    "ser", "estar", "haber", "tener", "hacer", "ir", "poder", "deber",
    "querer", "saber", "decir", "dar", "pasar", "salir", "tomar", "venir",
    # pronombres y determinantes que spaCy no siempre elimina
    "alguien", "alguno", "algo", "mismo", "solo", "tal", "igual",
    # terminos del dominio sin carga emocional (universidad)
    "materia", "grupo", "lic", "horario", "paralelo", "docente", "clase",
    "link", "dato", "comunicado", "curso", "base", "favor", "carrera",
    "kardex", "semestre", "examen", "whatsapp", "companero", "enlace",
    "hora", "inscripcion", "red", "plan", "retiro", "manana", "noche",
    "verano", "consulta", "virtual", "antiguo", "carta", "sis", "web",
    "seg", "dia", "dia", "hoy", "tarde", "nuevo", "temporada", "programacion",
    "ii", "ssa", "inf", "disculpar", "seguridad", "tomar", "recomendar",
    # abreviaciones y ruido
    "si", "xd", "bro", "broo", "porfas", "porfa", "ojo",
}


def load_lexicon(path: Path) -> dict:
    """Carga lexicon. Soporta formato viejo {word: score} y nuevo {word: {score, emotions}}."""
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    result = {}
    for k, v in raw.items():
        if k.startswith("_"):
            continue
        result[k] = v["score"] if isinstance(v, dict) else v
    return result


def main():
    lexicon = load_lexicon(LEXICON_PATH)

    with open(PROCESSED_PATH, encoding="utf-8") as f:
        msgs = json.load(f)

    # Contar frecuencias de tokens (ignorar NEG_ para el gap analysis)
    all_tokens = [
        tok for m in msgs for tok in m["tokens"]
        if not any(tok.startswith(p) for p in IGNORE_PREFIXES)
    ]
    freq = Counter(all_tokens)
    total_tokens   = len(all_tokens)
    unique_tokens  = len(freq)

    # Separar cubiertos vs no cubiertos
    covered   = {tok: cnt for tok, cnt in freq.items() if tok in lexicon}
    uncovered = {tok: cnt for tok, cnt in freq.items()
                 if tok not in lexicon and tok not in IGNORE_TOKENS}

    tokens_covered   = sum(covered.values())
    tokens_uncovered = sum(v for k, v in freq.items() if k not in lexicon)

    print("=" * 55)
    print("COBERTURA DEL LEXICON")
    print("=" * 55)
    print(f"Tokens totales (ocurrencias):  {total_tokens:>6}")
    print(f"Tipos unicos:                  {unique_tokens:>6}")
    print(f"Palabras en lexicon:           {len(lexicon):>6}")
    print()
    print(f"Ocurrencias cubiertas:         {tokens_covered:>6}  ({100*tokens_covered/total_tokens:.1f}%)")
    print(f"Ocurrencias NO cubiertas:      {tokens_uncovered:>6}  ({100*tokens_uncovered/total_tokens:.1f}%)")
    print()

    # Top tokens cubiertos (verificacion)
    print("Top 15 tokens cubiertos (score | token | frec):")
    for tok, cnt in sorted(covered.items(), key=lambda x: -x[1])[:15]:
        print(f"  {lexicon[tok]:+d}  {tok:<20} {cnt}")

    print()
    print("Top 40 tokens SIN cobertura (para revision manual):")
    gaps = sorted(uncovered.items(), key=lambda x: -x[1])[:40]
    for tok, cnt in gaps:
        print(f"  {tok:<25} {cnt:>4}  [U+2192] [U+00BF]score?")

    # Guardar gaps para edicion manual
    gaps_data = {tok: 0 for tok, _ in gaps}
    GAPS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(GAPS_PATH, "w", encoding="utf-8") as f:
        json.dump(gaps_data, f, ensure_ascii=False, indent=2)

    print(f"\nGaps guardados en {GAPS_PATH}")
    print("Asigna scores (-5 a +5) a los relevantes y copia las entradas a data/lexicon.json")
    print("Los tokens con score 0 en el gap file son ignorados en el analisis.")


if __name__ == "__main__":
    main()
