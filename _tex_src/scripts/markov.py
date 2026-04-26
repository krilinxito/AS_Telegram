"""
markov.py [U+2014] Modela transiciones de estado emocional del grupo como cadena de Markov.

Estados: positive / negative / neutral  (basado en combined_sentiment)
Mensajes ordenados temporalmente [U+2192] secuencia de estados [U+2192] matriz de transicion.

Metricas calculadas:
  - Matriz de transicion P[i][j] = P(ir a j | estar en i)
  - Distribucion estacionaria [U+03C0] (a que estados converge el grupo a largo plazo)
  - Tiempo medio de permanencia en cada estado
  - Tiempo medio de primera pasada de negativo a no-negativo
"""

import json
from pathlib import Path

import numpy as np

SENTIMENT_PATH = Path("../data/results/sentiment_results.json")
OUTPUT_PATH    = Path("../data/results/markov_results.json")

STATES     = ["positive", "negative", "neutral"]
STATE_IDX  = {s: i for i, s in enumerate(STATES)}


def build_transition_matrix(sequence: list[str]) -> np.ndarray:
    """Cuenta transiciones y normaliza por fila [U+2192] P[i][j]."""
    n = len(STATES)
    counts = np.zeros((n, n), dtype=float)

    for a, b in zip(sequence[:-1], sequence[1:]):
        counts[STATE_IDX[a], STATE_IDX[b]] += 1

    # Normalizar filas (si una fila es todo ceros, dejar uniforme)
    row_sums = counts.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    return counts / row_sums


def stationary_distribution(P: np.ndarray) -> np.ndarray:
    """
    Distribucion estacionaria [U+03C0] tal que [U+03C0][U+00B7]P = [U+03C0].
    Se obtiene como el eigenvector izquierdo con eigenvalue 1 de P^T.
    """
    eigenvalues, eigenvectors = np.linalg.eig(P.T)
    # Eigenvalue mas cercano a 1
    idx = np.argmin(np.abs(eigenvalues - 1.0))
    pi = np.real(eigenvectors[:, idx])
    pi = np.abs(pi)
    return pi / pi.sum()


def mean_first_passage_time(P: np.ndarray, from_state: int, to_states: list[int]) -> float:
    """
    Tiempo medio de primera pasada desde `from_state` hasta cualquier estado en `to_states`.
    Resuelve el sistema lineal: m[i] = 1 + [U+03A3]_j P[i,j] * m[j]  para i [U+2209] to_states
    """
    n = len(STATES)
    absorbing = set(to_states)
    transient = [i for i in range(n) if i not in absorbing]

    if from_state in absorbing:
        return 0.0
    if not transient:
        return float("inf")

    # Sistema: (I - Q) [U+00B7] m = ones   donde Q = submatriz de P para estados transientes
    Q = P[np.ix_(transient, transient)]
    ones = np.ones(len(transient))
    try:
        m = np.linalg.solve(np.eye(len(transient)) - Q, ones)
        from_idx = transient.index(from_state)
        return round(float(m[from_idx]), 2)
    except np.linalg.LinAlgError:
        return float("inf")


def main():
    with open(SENTIMENT_PATH, encoding="utf-8") as f:
        results = json.load(f)

    # Ordenar por fecha y extraer secuencia de estados
    results.sort(key=lambda r: r["date"])
    sequence = [r["combined_sentiment"] for r in results]

    state_counts = {s: sequence.count(s) for s in STATES}
    print(f"Mensajes en secuencia: {len(sequence)}")
    print("Conteo de estados:")
    for s, c in state_counts.items():
        print(f"  {s:<10} {c:>5}  ({100*c/len(sequence):.1f}%)")

    # Matriz de transicion
    P = build_transition_matrix(sequence)

    print("\nMatriz de transicion P[origen [U+2192] destino]:")
    header = f"{'':>12}" + "".join(f"{s:>12}" for s in STATES)
    print(header)
    for i, s in enumerate(STATES):
        row = f"  {s:<10}" + "".join(f"{P[i,j]:>12.3f}" for j in range(len(STATES)))
        print(row)

    # Distribucion estacionaria
    pi = stationary_distribution(P)
    print("\nDistribucion estacionaria (largo plazo):")
    for i, s in enumerate(STATES):
        print(f"  {s:<10} {pi[i]:.3f}")

    # Tiempo medio de permanencia
    print("\nTiempo medio de permanencia (mensajes consecutivos en el mismo estado):")
    for i, s in enumerate(STATES):
        if P[i, i] < 1.0:
            t = 1.0 / (1.0 - P[i, i])
        else:
            t = float("inf")
        print(f"  {s:<10} {t:.2f} mensajes")

    # Tiempo de recuperacion desde negativo
    neg_idx  = STATE_IDX["negative"]
    pos_neu  = [STATE_IDX["positive"], STATE_IDX["neutral"]]
    mfpt_neg = mean_first_passage_time(P, neg_idx, pos_neu)
    print(f"\nTiempo medio de recuperacion desde negativo: {mfpt_neg} mensajes")

    # Guardar
    output = {
        "states":        STATES,
        "n_messages":    len(sequence),
        "state_counts":  state_counts,
        "transition_matrix": {
            STATES[i]: {STATES[j]: round(float(P[i, j]), 4) for j in range(len(STATES))}
            for i in range(len(STATES))
        },
        "stationary_distribution": {
            STATES[i]: round(float(pi[i]), 4) for i in range(len(STATES))
        },
        "mean_residence_time": {
            STATES[i]: round(1.0 / (1.0 - P[i, i]), 2) if P[i, i] < 1.0 else None
            for i in range(len(STATES))
        },
        "mean_first_passage_from_negative": mfpt_neg,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"\nGuardado en {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
