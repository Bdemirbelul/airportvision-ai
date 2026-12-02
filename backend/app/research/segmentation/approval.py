"""Review pages for the proposed class map.

Nothing in this module sets verified, official AVSS ids, or trainingUse.
"""

from __future__ import annotations

import html
import json
from pathlib import Path

from app.research.segmentation.mapping import SemanticClassMap


def write_mapping_approval(
    destination: Path,
    mapping: SemanticClassMap,
    review: dict[str, object],
) -> dict[str, str]:
    """Write a JSON table and a local HTML review page. Both stay unverified."""

    destination.mkdir(parents=True, exist_ok=True)
    rows = list(review.get("rows") or [])
    classes = [
        {
            "proposedClassId": item.id,
            "name": item.name,
            "proposedFrom": list(item.proposed_from),
            "status": item.status,
            "verified": False,
            "officialAvssClassId": None,
        }
        for item in mapping.classes
    ]
    document = {
        "verified": False,
        "officialAvssClassIds": False,
        "trainingUse": mapping.training_use,
        "classCount": len(classes),
        "rawLabelCount": len(rows),
        "classes": classes,
        "rows": rows,
        "keptSeparate": ["car", "other car", "boarding bridge", "boarding bridge car"],
        "note": (
            "This report lists proposed research ids. It does not approve them, "
            "does not assign official AVSS class ids, and does not change trainingUse."
        ),
    }
    json_path = destination / "mapping-approval.json"
    html_path = destination / "mapping-approval.html"
    json_path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    html_path.write_text(_page(document), encoding="utf-8")
    return {"json": str(json_path), "html": str(html_path)}


def _page(document: dict[str, object]) -> str:
    class_rows = []
    for item in document["classes"]:
        sources = ", ".join(html.escape(str(name)) for name in item["proposedFrom"])
        class_rows.append(
            "<tr>"
            f"<td>{item['proposedClassId']}</td>"
            f"<td>{html.escape(str(item['name']))}</td>"
            f"<td>{sources}</td>"
            "<td>proposed</td>"
            "<td>false</td>"
            "<td>null</td>"
            "</tr>"
        )
    label_rows = []
    for index, row in enumerate(document["rows"]):
        flags = ", ".join(html.escape(str(flag)) for flag in row.get("ambiguity") or [])
        label_rows.append(
            "<tr>"
            f"<td>{html.escape(str(row.get('rawLabel')))}</td>"
            f"<td>{html.escape(str(row.get('normalizedLabel')))}</td>"
            f"<td>{row.get('proposedClassId')}</td>"
            f"<td>{row.get('polygonCount')}</td>"
            f"<td>{flags}</td>"
            "<td>false</td>"
            "<td>null</td>"
            f"<td><select data-row=\"{index}\">"
            "<option value=\"undecided\" selected>undecided</option>"
            "<option value=\"approve-proposed-id\">approve proposed id</option>"
            "<option value=\"keep-separate\">keep separate</option>"
            "<option value=\"reject\">reject</option>"
            "</select></td>"
            "</tr>"
        )
    payload = json.dumps(
        [
            {
                "rawLabel": row.get("rawLabel"),
                "normalizedLabel": row.get("normalizedLabel"),
                "proposedClassId": row.get("proposedClassId"),
            }
            for row in document["rows"]
        ]
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>AVSS class mapping review</title>
<style>
body {{ font-family: sans-serif; margin: 24px; }}
table {{ border-collapse: collapse; width: 100%; margin: 16px 0 32px; }}
th, td {{ border: 1px solid #ccc; padding: 6px 8px; text-align: left; vertical-align: top; }}
th {{ background: #f4f4f4; }}
.banner {{ background: #fff4d6; border: 1px solid #e0c36a; padding: 12px 16px; }}
</style>
</head>
<body>
<p class="banner">This page does not approve the class map. verified stays false, official AVSS class ids stay null, and trainingUse stays {html.escape(str(document["trainingUse"]))}.</p>
<h1>Proposed classes ({document["classCount"]})</h1>
<table>
<thead><tr><th>Proposed id</th><th>Normalized name</th><th>Raw labels folded into the proposal</th><th>Status</th><th>Verified</th><th>Official AVSS id</th></tr></thead>
<tbody>
{''.join(class_rows)}
</tbody>
</table>
<h1>Raw labels ({document["rawLabelCount"]})</h1>
<p>car, other car, boarding bridge, and boarding bridge car stay on separate proposed ids until a person decides otherwise.</p>
<table>
<thead><tr><th>Raw label</th><th>Normalized</th><th>Proposed id</th><th>Polygons</th><th>Ambiguity</th><th>Verified</th><th>Official AVSS id</th><th>Operator decision</th></tr></thead>
<tbody>
{''.join(label_rows)}
</tbody>
</table>
<button id="download" type="button">Download review decisions</button>
<script>
const rows = {payload};
document.getElementById("download").addEventListener("click", () => {{
  const decisions = rows.map((row, index) => {{
    const choice = document.querySelector(`select[data-row="${{index}}"]`).value;
    return Object.assign({{}}, row, {{
      operatorDecision: choice,
      verified: false,
      officialAvssClassId: null
    }});
  }});
  const body = JSON.stringify({{
    verified: false,
    officialAvssClassIds: false,
    trainingUse: "unresolved",
    decisions
  }}, null, 2);
  const blob = new Blob([body], {{type: "application/json"}});
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = "mapping-decisions.json";
  link.click();
}});
</script>
</body>
</html>
"""
