"""Взаимно однозначное сопоставление по весам пар."""

import math


def assignment(weights: list[list[float]]) -> dict[int, int]:
    """Венгерский алгоритм максимизирует сумму весов. Нулевой вес означает отсутствие пары."""
    if not weights or not weights[0]:
        return {}
    rows = len(weights)
    cols = max(rows, len(weights[0]))
    # Дополняем матрицу нулевыми столбцами. Поиск пути начинается со служебного столбца 0.
    cost = [[-w for w in row] + [0.] * (cols - len(row)) for row in weights]
    owner = [0] * (cols + 1)
    u, v = [0.] * (rows + 1), [0.] * (cols + 1)
    for row in range(1, rows + 1):
        owner[0] = row
        previous = [0] * (cols + 1)
        slack = [math.inf] * (cols + 1)
        seen = set()
        col = 0
        while owner[col]:
            seen.add(col)
            i = owner[col]
            for j in range(1, cols + 1):
                if j not in seen:
                    reduced = cost[i - 1][j - 1] - u[i] - v[j]
                    if reduced < slack[j]:
                        slack[j], previous[j] = reduced, col
            best = min((j for j in range(1, cols + 1) if j not in seen), key=slack.__getitem__)
            delta = slack[best]
            for j in range(cols + 1):
                if j in seen:
                    u[owner[j]] += delta
                    v[j] -= delta
                else:
                    slack[j] -= delta
            col = best
        while col:
            owner[col] = owner[previous[col]]
            col = previous[col]
    return {i - 1: j - 1 for j, i in enumerate(owner[1:], 1) if i and cost[i - 1][j - 1] < 0}
