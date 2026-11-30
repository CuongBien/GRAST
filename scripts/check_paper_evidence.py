"""Audit the WP11 claim ledger and grading coverage without model/data access."""

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    if path.suffix == ".json":
        payload = json.dumps(
            read_json(path), ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    else:
        payload = path.read_text(encoding="utf-8").replace("\r\n", "\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def pointer(value, path: str):
    if not path:
        return value
    if not path.startswith("/"):
        raise ValueError(f"Invalid JSON pointer: {path}")
    for item in path[1:].split("/"):
        key = item.replace("~1", "/").replace("~0", "~")
        value = value[int(key)] if isinstance(value, list) else value[key]
    return value


def claims_markdown(data) -> str:
    lines = [
        "# Claim and evidence ledger",
        "",
        "Sources are repository-relative. Exact JSON pointers and normalized-source hashes",
        "are in `claims.json`. This is a documentation audit, not a rerun of experiments.",
        "",
    ]
    for c in data["claims"]:
        lines += [
            f"## {c['id']}: {c['title']}",
            "",
            c["statement"],
            "",
            f"**Scope / limitation:** {c['scope']}",
            "",
            f"**Do not claim:** {c['do_not_claim']}",
            "",
            "Evidence:",
            "",
        ]
        for e in c["evidence"]:
            label = e["path"] + ("#" + e["pointer"] if "pointer" in e else "")
            lines.append(f"- `{label}`")
        lines.append("")
    return "\n".join(lines)


def rubric_markdown(data) -> str:
    lines = [
        "# Official grading rubric: evidence and remaining work",
        "",
        "User-provided weights, 30 November 2026. Total: 100%. No grades are assigned.",
        "Readiness labels describe evidence availability, not marks or instructor approval.",
        "",
        "| Criterion | Weight | Evidence readiness | Claims | Next deliverable |",
        "| --- | ---: | --- | --- | --- |",
    ]
    for row in data["criteria"]:
        lines.append(
            f"| {row['name_en']} | {row['weight_percent']}% | {row['readiness']} | "
            f"{', '.join(row['claim_ids']) or 'Pending'} | {row['next_phase']} |"
        )
    for row in data["criteria"]:
        lines += [
            "",
            f"## {row['id']}: {row['name_en']}",
            "",
            f"Original label: {row['name_vi']} ({row['weight_percent']}%).",
            "",
            row["evidence_summary"],
            "",
            f"**Remaining:** {row['remaining']}",
            "",
            "Evidence:",
            "",
        ]
        lines += [f"- `{p}`" for p in row["evidence_paths"]]
    return "\n".join(lines) + "\n"


def check(paper_dir: Path) -> dict:
    claims = read_json(paper_dir / "claims.json")
    rubric = read_json(paper_dir / "rubric.json")
    claim_ids = [c["id"] for c in claims["claims"]]
    if len(claim_ids) != len(set(claim_ids)):
        raise ValueError("Duplicate claim IDs")
    checked = set()
    assertions = 0
    for claim in claims["claims"]:
        for field in ("statement", "scope", "do_not_claim", "evidence"):
            if not claim[field]:
                raise ValueError(f"Empty {field} in {claim['id']}")
        for evidence in claim["evidence"]:
            path = (ROOT / evidence["path"]).resolve()
            if not path.is_relative_to(ROOT) or not path.is_file():
                raise ValueError(f"Missing/outside evidence: {evidence['path']}")
            if digest(path) != evidence["normalized_sha256"]:
                raise ValueError(f"Evidence hash drift: {evidence['path']}")
            checked.add(evidence["path"])
            if "pointer" in evidence:
                actual = pointer(read_json(path), evidence["pointer"])
                if actual != evidence["expected"]:
                    raise ValueError(f"Claim value mismatch: {claim['id']} {evidence['pointer']}")
                assertions += 1
    rows = rubric["criteria"]
    if len(rows) != 9 or len({r["id"] for r in rows}) != 9:
        raise ValueError("Rubric must contain nine distinct official criteria")
    if sorted(r["weight_percent"] for r in rows) != [10] * 8 + [20]:
        raise ValueError("Official rubric weights must be eight 10% and one 20%")
    if sum(r["weight_percent"] for r in rows) != 100:
        raise ValueError("Rubric does not sum to 100%")
    for row in rows:
        if not set(row["claim_ids"]).issubset(claim_ids):
            raise ValueError(f"Unknown claim in {row['id']}")
        for source in row["evidence_paths"]:
            path = (ROOT / source).resolve()
            if not path.is_relative_to(ROOT) or not path.is_file():
                raise ValueError(f"Missing rubric evidence: {source}")
    expected = {"claims.md": claims_markdown(claims), "rubric.md": rubric_markdown(rubric)}
    for filename, text in expected.items():
        if (paper_dir / filename).read_text(encoding="utf-8") != text:
            raise ValueError(f"Human-readable matrix drift: {filename}")
    proposal = read_json(paper_dir / "proposal.json")
    if len(proposal["pages"]) != 2:
        raise ValueError("Proposal source must have two explicit pages")
    return {
        "status": "passed",
        "claims": len(claim_ids),
        "source_files": len(checked),
        "exact_assertions": assertions,
        "rubric_criteria": len(rows),
        "rubric_weight": 100,
        "model_loaded": False,
        "experiments_rerun": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper-dir", type=Path, default=ROOT / "reports/paper")
    args = parser.parse_args()
    print(json.dumps(check(args.paper_dir), indent=2))
