from __future__ import annotations

import math
from collections import defaultdict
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
MIN_COSINE_SIMILARITY = 0.21
MIN_CATEGORY_MARGIN = 0.015
RELATIVE_SCORE_TEMPERATURE = 0.07

# Qdrant visual k-NN thresholds (CLIP image-to-image cosine is much higher than image-to-text)
QDRANT_MIN_TOP_SIMILARITY = 0.58
QDRANT_STRONG_TOP_SIMILARITY = 0.70
QDRANT_MIN_VOTE_SHARE = 0.45

_CATEGORY_ALIASES = {
    "armchair": "chair",
    "chairs": "chair",
    "couch": "sofa",
    "sofas": "sofa",
    "tables": "table",
    "bookshelf": "shelf",
    "shelving": "shelf",
    "wardrobe": "cabinet",
    "beds": "bed",
}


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


def _normalize_catalog_category(raw: str | None) -> str | None:
    cat = (raw or "").strip().lower()
    cat = _CATEGORY_ALIASES.get(cat, cat)
    return cat if cat in FURNITURE_CATEGORIES else None


def fuse_qdrant_neighbors(
    similarities: Sequence[float],
    neighbors: Sequence[dict] | None,
) -> dict:
    """
    Combine CLIP zero-shot text scoring with Qdrant visual k-NN voting.

    - Still rejects obvious non-furniture background clicks (wall, floor, person)
      when a background label clearly dominates CLIP text similarity.
    - Otherwise uses similarity-weighted visual votes from the closest catalog
      products in Qdrant (image-to-image CLIP similarity is far stronger than
      image-to-text on real cropped room photos).
    """
    text_result = rank_categories(similarities)
    scores = tuple(float(s) for s in similarities) if len(similarities) == len(CLASSIFICATION_LABELS) else ()

    # If a background distractor clearly wins text similarity by >= 0.04, respect it
    if scores and all(math.isfinite(s) for s in scores):
        ranked = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
        top_label = CLASSIFICATION_LABELS[ranked[0]]
        if top_label not in FURNITURE_CATEGORIES and top_label != "other object":
            if scores[ranked[0]] - scores[ranked[1]] >= 0.04:
                return unknown_classification(text_result.get("confidence", 0.0))

    if not neighbors:
        return text_result

    votes: dict[str, float] = defaultdict(float)
    top_sim = 0.0
    for hit in neighbors:
        sim = float(hit.get("similarity", 0.0))
        cat = _normalize_catalog_category(hit.get("category"))
        if not cat or not math.isfinite(sim) or sim < 0.45:
            continue
        top_sim = max(top_sim, sim)
        votes[cat] += max(0.0, sim - 0.45) ** 2

    if not votes or top_sim < QDRANT_MIN_TOP_SIMILARITY:
        return text_result

    total_weight = sum(votes.values())
    best_cat, best_weight = max(votes.items(), key=lambda kv: kv[1])
    vote_share = best_weight / total_weight if total_weight > 0 else 0.0

    # Accept Qdrant visual k-NN when top match is strong OR majority of neighbors agree
    if top_sim >= QDRANT_STRONG_TOP_SIMILARITY or vote_share >= QDRANT_MIN_VOTE_SHARE:
        # Calibrated intuitive confidence combining top visual cosine and neighbor consensus
        conf = min(0.99, max(0.5, 0.55 * top_sim + 0.45 * vote_share))
        return {
            "category": best_cat,
            "label": best_cat.replace("_", " "),
            "confidence": round(conf, 4),
            "uncertain": False,
            "confidence_kind": "hybrid_qdrant_clip",
        }

    return text_result
