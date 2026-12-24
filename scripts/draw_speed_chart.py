"""Draw speed against quality for the search variants from the result tables."""

import math
from pathlib import Path

import pandas as pd

RESULTS_FOLDER = Path("results")
LEFT, RIGHT, TOP, BOTTOM = 70, 590, 70, 360
MIN_MS, MAX_MS = 20, 2000
MIN_RECALL, MAX_RECALL = 0.56, 0.68
INK, SOFT_INK, GRID = "#191919", "#666666", "#e7e7e7"


def x_position(milliseconds):
    share = math.log(milliseconds / MIN_MS) / math.log(MAX_MS / MIN_MS)
    return LEFT + share * (RIGHT - LEFT)


def y_position(recall):
    return BOTTOM - (recall - MIN_RECALL) / (MAX_RECALL - MIN_RECALL) * (BOTTOM - TOP)


def text(x, y, content, color=INK, anchor="start", size=13):
    return f'<text x="{x:.0f}" y="{y:.0f}" fill="{color}" text-anchor="{anchor}" font-size="{size}">{content}</text>'


def draw_model(points, color, name, label_offset):
    path = " ".join(f"{x:.0f},{y:.0f}" for x, y, _ in points)
    parts = [f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="2"/>']
    for x, y, _ in points:
        parts.append(f'<circle cx="{x:.0f}" cy="{y:.0f}" r="5" fill="{color}" stroke="#fff" stroke-width="2"/>')
    last_x, last_y, _ = points[-1]
    return parts + [text(last_x + 10, last_y + label_offset, name)]


if __name__ == "__main__":
    reranking = pd.read_csv(RESULTS_FOLDER / "reranking_development.csv", index_col="variant")
    reranking["total ms"] = reranking["search median ms"] + reranking["rerank median ms"]

    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 420" font-family="system-ui, sans-serif">',
        '<rect width="760" height="420" fill="#fff"/>',
        text(LEFT, 28, "The fine-tuned small re-ranker is close to the large one and much faster", size=16),
        text(LEFT, 50, "Recall@5 on 200 development questions, with 20, 50 and 100 candidates (left to right)", SOFT_INK),
    ]
    for recall in [0.56, 0.60, 0.64, 0.68]:
        y = y_position(recall)
        svg += [f'<line x1="{LEFT}" x2="{RIGHT}" y1="{y:.0f}" y2="{y:.0f}" stroke="{GRID}"/>',
                text(LEFT - 10, y + 4, f"{recall:.2f}", SOFT_INK, "end", 12)]
    for milliseconds in [20, 50, 100, 200, 500, 1000, 2000]:
        svg.append(text(x_position(milliseconds), BOTTOM + 20, f"{milliseconds:,}", SOFT_INK, "middle", 12))
    svg.append(text((LEFT + RIGHT) / 2, BOTTOM + 44, "Median time for search and re-ranking, ms (log scale)", SOFT_INK, "middle", 12))

    hybrid = reranking.loc["hybrid"]
    x, y = x_position(hybrid["search median ms"]), y_position(hybrid["Recall@5"])
    svg += [f'<circle cx="{x:.0f}" cy="{y:.0f}" r="5" fill="#9c9c9c"/>', text(x, y + 20, "No re-ranking", anchor="middle")]

    for model, color, name, label_offset in [
        ("small", "#f47230", "Small", 14),
        ("tuned", "#00b894", "Small, fine-tuned", 4),
        ("large", "#257de0", "Large", 4),
    ]:
        rows = reranking[reranking.index.str.startswith(model + "-")].sort_values("total ms")
        points = [(x_position(row["total ms"]), y_position(row["Recall@5"]), row) for _, row in rows.iterrows()]
        svg += draw_model(points, color, name, label_offset)
    svg.append("</svg>")
    (RESULTS_FOLDER / "speed_quality.svg").write_text("\n".join(svg) + "\n", encoding="utf-8")
