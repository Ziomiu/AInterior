from __future__ import annotations

import math
from collections.abc import Sequence


FURNITURE_CATEGORIES = (
    "chair", "sofa", "table", "bed", "cabinet", "shelf", "desk", "stool", "bench", "lamp",
    "rug", "ottoman", "nightstand", "dresser", "tv_stand", "mirror", "artwork", "curtain",
)
CLASSIFICATION_LABELS = FURNITURE_CATEGORIES + (
    "other object", "wall", "floor", "ceiling", "window", "door", "room background",
    "person", "plant", "appliance",
)
CATEGORY_DESCRIPTIONS = {
    "chair": "an armchair, dining chair, lounge chair, or upholstered chair with armrests",
    "sofa": "a sofa, couch, loveseat, or sectional seating",
    "table": "a coffee table, side table, dining table, or end table",
    "bed": "a bed frame with mattress and pillows",
    "cabinet": "a cabinet, cupboard, wardrobe, or storage unit with doors",
    "shelf": "a bookshelf, bookcase, or shelving unit",
    "desk": "a writing desk, study desk, or office desk",
    "stool": "a bar stool, counter stool, or wooden stool",
    "bench": "a bench or hallway seating bench",
    "lamp": "a floor lamp, standing lamp, table lamp, or pendant light fixture",
    "rug": "an area rug or woven floor carpet",
    "ottoman": "an upholstered ottoman, pouf, or footstool",
    "nightstand": "a bedside table or nightstand next to a bed",
    "dresser": "a chest of drawers or bedroom dresser",
    "tv_stand": "a TV stand, media console, or low sideboard credenza",
    "mirror": "a wall mirror or standing full-length mirror",
    "artwork": "a framed wall painting, poster, or decorative picture frame",
    "curtain": "window curtains, drapes, or fabric blinds",
}
CLASSIFICATION_PROMPTS = tuple(
    f"a photo of {CATEGORY_DESCRIPTIONS.get(label, 'a ' + label)}"
    for label in CLASSIFICATION_LABELS
)
MIN_COSINE_SIMILARITY = 0.24
MIN_CATEGORY_MARGIN = 0.03
RELATIVE_SCORE_TEMPERATURE = 0.07


def unknown_classification(confidence: float = 0.0) -> dict:
    return {
        "category": "unknown",
        "label": "other object",
        "confidence": round(confidence, 4),
        "uncertain": True,
        "confidence_kind": "relative_clip_score",
    }


def rank_categories(similarities: Sequence[float]) -> dict:
    scores = tuple(float(score) for score in similarities)
    if len(scores) != len(CLASSIFICATION_LABELS) or not all(math.isfinite(score) for score in scores):
        return unknown_classification()
    ranked = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
    winner, runner_up = ranked[:2]
    peak = scores[winner]
    confidence = 1.0 / sum(
        math.exp((score - peak) / RELATIVE_SCORE_TEMPERATURE) for score in scores
    )
    category = CLASSIFICATION_LABELS[winner]
    if (category not in FURNITURE_CATEGORIES or peak < MIN_COSINE_SIMILARITY
            or peak - scores[runner_up] < MIN_CATEGORY_MARGIN):
        return unknown_classification(confidence)
    return {
        "category": category,
        "label": category.replace("_", " "),
        "confidence": round(confidence, 4),
        "uncertain": False,
        "confidence_kind": "relative_clip_score",
    }
