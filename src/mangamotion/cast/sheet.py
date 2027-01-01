"""The contact sheet for Gate 1: one self-contained HTML file, no server and no extra packages.

It shows every cluster's crops under its id, and every unsure line with its text and the
speaker the linker guessed, so the cast file can be filled in from any browser (Colab's
file viewer, Kaggle's output tab or a laptop).
"""

from __future__ import annotations

import base64
import html
from collections.abc import Mapping, Sequence

from mangamotion.cast.castfile import CastFile, ClusterSummary
from mangamotion.core.contracts import SpeakerLink

_STYLE = """
body{font-family:system-ui,sans-serif;margin:24px;color:#222;max-width:1100px}
h1{font-size:22px}h2{font-size:17px;margin-top:28px}
.cluster{border:1px solid #ddd;border-radius:8px;padding:10px 12px;margin:10px 0}
.crops img{height:120px;margin:4px;border:1px solid #eee;background:#fafafa}
table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #eee;padding:6px;text-align:left;vertical-align:top}
.low{color:#a33}.mono{font-family:ui-monospace,monospace;font-size:13px}
"""


def _img(png: bytes) -> str:
    return f'<img alt="" src="data:image/png;base64,{base64.b64encode(png).decode("ascii")}">'


def render_sheet(
    title: str,
    clusters: Sequence[ClusterSummary],
    crops: Mapping[str, Sequence[bytes]],
    cast: CastFile,
    links: Sequence[SpeakerLink],
    text: Mapping[str, str],
    max_crops: int = 10,
) -> str:
    """HTML for the clusters (with their draft names) and the lines waiting for review."""
    e = html.escape
    names = {cl: f"{c.name} ({c.id})" for c in cast.characters for cl in c.clusters}
    parts = [
        "<!doctype html><html><head><meta charset='utf-8'>",
        f"<title>{e(title)} - cast</title><style>{_STYLE}</style></head><body>",
        f"<h1>{e(title)}: who is who</h1>",
        "<p>Each box is one group of look-alike crops. Name them in <span class='mono'>cast.toml</span>, merge boxes that "
        "show the same character and ignore boxes that are not characters.</p>",
        "<h2>Characters</h2>",
    ]
    if not clusters:
        parts.append("<p>No characters were detected. Add them to cast.toml by hand and set each line's speaker.</p>")
    for cl in clusters:
        pics = "".join(_img(png) for png in list(crops.get(cl.cluster_id, []))[:max_crops])
        pages = ", ".join(map(str, cl.pages))
        parts.append(
            f"<div class='cluster'><b class='mono'>{e(cl.cluster_id)}</b> &middot; {e(names.get(cl.cluster_id, 'unassigned'))}"
            f" &middot; {cl.count} crop{'s' if cl.count != 1 else ''}, pages {e(pages)}<div class='crops'>{pics}</div></div>"
        )
    review = [link for link in links if link.block_id in cast.lines]
    parts.append(f"<h2>Lines to check ({len(review)})</h2>")
    if review:
        parts.append("<table><tr><th>block</th><th>text</th><th>guess</th><th>confidence</th></tr>")
        for link in review:
            parts.append(
                f"<tr><td class='mono'>{e(link.block_id)}</td><td>{e(text.get(link.block_id, ''))}</td>"
                f"<td class='mono'>{e(cast.lines.get(link.block_id, ''))}</td>"
                f"<td class='low'>{link.confidence:.2f} ({e(link.method.value)})</td></tr>"
            )
        parts.append("</table>")
    else:
        parts.append("<p>Every line was linked with confidence.</p>")
    parts.append("</body></html>")
    return "\n".join(parts) + "\n"


__all__ = ["render_sheet"]
