"""Find the characters in every panel and group them by appearance across the chapter.

A person detector boxes each character; a head detector, when pinned, finds the head
inside the box (the point a speech bubble's tail aims at). Every box is cropped and
embedded with CCIP, whose pairwise differences drive average-linkage clustering with the
model's own "same character" threshold. Two boxes in the same panel are never merged:
a panel rarely shows the same character twice, and the rule stops two similar-looking
characters standing side by side from collapsing into one.

The clusters are only a proposal. At Gate 1 the user names them, merges the ones that are
the same person and drops the ones that are not characters.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from mangamotion.backends.engines import Detection
from mangamotion.core.contracts import BBox, CharacterDetection, Page, Panel

Array = Any


@dataclass(frozen=True)
class CastParams:
    min_score: float = 0.35
    min_panel_fraction: float = 0.004  # boxes smaller than this share of their panel are background figures
    head_fraction: float = 0.14  # with no head box, the head is taken this far down the body box
    cluster_factor: float = 1.0  # multiplies the embedder's threshold; below 1 splits more, above 1 merges more


def _area(b: BBox) -> float:
    return b.w * b.h


def overlap(a: BBox, b: BBox) -> float:
    w = min(a.x + a.w, b.x + b.w) - max(a.x, b.x)
    h = min(a.y + a.h, b.y + b.h) - max(a.y, b.y)
    return max(0.0, w) * max(0.0, h)


def to_bbox(d: Detection, width: int, height: int) -> BBox | None:
    x0, y0 = max(0.0, d.x), max(0.0, d.y)
    x1, y1 = min(float(width), d.x + d.w), min(float(height), d.y + d.h)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    return BBox(x=x0, y=y0, w=x1 - x0, h=y1 - y0)


def match_head(person: BBox, heads: Sequence[BBox]) -> BBox | None:
    """The head box that lies mostly inside the upper part of ``person``, if any."""
    upper = BBox(x=person.x, y=person.y, w=person.w, h=max(1.0, person.h * 0.6))
    best, best_share = None, 0.5
    for head in heads:
        share = overlap(head, upper) / _area(head)
        if share > best_share:
            best, best_share = head, share
    return best


def head_point(det: CharacterDetection, params: CastParams | None = None) -> tuple[float, float]:
    """Where a bubble's tail would aim: the head's centre, or a point near the top of the body box."""
    p = params or CastParams()
    if det.head is not None:
        return det.head.x + det.head.w / 2, det.head.y + det.head.h / 2
    return det.bbox.x + det.bbox.w / 2, det.bbox.y + det.bbox.h * p.head_fraction


def home_panel(box: BBox, panels: Sequence[Panel]) -> Panel | None:
    best = max(panels, key=lambda p: overlap(box, p.bbox), default=None)
    if best is None or overlap(box, best.bbox) < 0.5 * _area(box):
        return None
    return best


def find_characters(
    page: Page, people: Sequence[Detection], heads: Sequence[Detection], params: CastParams | None = None
) -> list[CharacterDetection]:
    """Character boxes on one page, each assigned to the panel that holds most of it."""
    p = params or CastParams()
    head_boxes = [b for d in heads if d.score >= p.min_score and (b := to_bbox(d, page.width, page.height))]
    found = []
    ranked = sorted(people, key=lambda d: (-d.score, d.y, d.x))
    for d in ranked:
        if d.score < p.min_score:
            continue
        box = to_bbox(d, page.width, page.height)
        if box is None:
            continue
        panel = home_panel(box, page.panels)
        if panel is None or _area(box) < p.min_panel_fraction * _area(panel.bbox):
            continue
        found.append((panel, box, match_head(box, head_boxes), d.score))
    # Stable ids in reading order: panel first, then right-to-left or left-to-right by the page's layout.
    rtl = page.layout.value == "manga_rtl"
    found.sort(key=lambda f: (f[0].reading_index, -f[1].x if rtl else f[1].x, f[1].y))
    return [
        CharacterDetection(
            id=f"{panel.id}-c{i}", page_id=page.id, panel_id=panel.id, bbox=box, head=head, score=min(1.0, max(0.0, score))
        )
        for i, (panel, box, head, score) in enumerate(found)
    ]


def crop(image: Array, box: BBox) -> Array:
    h, w = image.shape[:2]
    x0, y0 = max(0, int(box.x)), max(0, int(box.y))
    x1, y1 = min(w, int(round(box.x + box.w))), min(h, int(round(box.y + box.h)))
    return image[y0:y1, x0:x1]


def cluster(differences: Array, threshold: float, groups: Sequence[str]) -> list[int]:
    """Average-linkage clustering that never merges two members of the same group (panel).

    Lance-Williams updates keep it fast enough for a chapter's few hundred boxes. Returns one
    label per item, numbered by cluster size (largest first), then by first member.
    """
    import numpy as np

    d: Any = np.array(differences, dtype=np.float64)
    n = d.shape[0]
    if n == 0:
        return []
    members: dict[int, list[int]] = {i: [i] for i in range(n)}
    group_sets = [{groups[i]} for i in range(n)]
    same_group = np.array([[groups[i] == groups[j] for j in range(n)] for i in range(n)])
    d[same_group] = np.inf
    active = np.ones(n, dtype=bool)
    while True:
        masked = np.where(np.outer(active, active), d, np.inf)
        np.fill_diagonal(masked, np.inf)
        flat = int(np.argmin(masked))
        a, b = divmod(flat, n)
        if not np.isfinite(masked[a, b]) or masked[a, b] > threshold:
            break
        a, b = min(a, b), max(a, b)
        na, nb = len(members[a]), len(members[b])
        merged = (na * d[a] + nb * d[b]) / (na + nb)
        d[a], d[:, a] = merged, merged
        members[a] = sorted(members[a] + members.pop(b))
        group_sets[a] |= group_sets[b]
        active[b] = False
        for k in np.flatnonzero(active):
            if k != a and group_sets[a] & group_sets[k]:
                d[a, k] = d[k, a] = np.inf
    ordered = sorted(members.values(), key=lambda m: (-len(m), m[0]))
    labels = [0] * n
    for label, group in enumerate(ordered):
        for i in group:
            labels[i] = label
    return labels


def cosine_differences(features: Sequence[Array]) -> Array:
    """1 - cosine similarity; the stand-in metric when an embedder has no metric model of its own."""
    import numpy as np

    if not features:
        return np.zeros((0, 0), dtype=np.float32)
    f = np.stack([np.asarray(x, dtype=np.float64).ravel() for x in features])
    f = f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-12)
    return np.clip(1.0 - f @ f.T, 0.0, 2.0)


def assign_clusters(
    detections: Sequence[CharacterDetection], differences: Array | None, threshold: float, params: CastParams | None = None
) -> list[CharacterDetection]:
    """Copies of ``detections`` with ``cluster_id`` set ("c1" is the most frequent character).

    With no embedder (``differences`` is None) every box is its own cluster, for the user to merge at Gate 1.
    """
    import numpy as np

    p = params or CastParams()
    n = len(detections)
    matrix = differences if differences is not None else np.full((n, n), np.inf)
    if differences is None:
        np.fill_diagonal(matrix, 0.0)
    labels = cluster(matrix, threshold * p.cluster_factor, [det.panel_id for det in detections])
    return [det.model_copy(update={"cluster_id": f"c{label + 1}"}) for det, label in zip(detections, labels, strict=True)]


__all__ = [
    "CastParams",
    "assign_clusters",
    "cluster",
    "cosine_differences",
    "crop",
    "find_characters",
    "head_point",
    "match_head",
    "overlap",
]
