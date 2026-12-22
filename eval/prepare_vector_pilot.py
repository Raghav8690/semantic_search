"""Prepare the two embedding inputs from a local transaction export."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path

from pipeline.preprocess import build_semantic_doc, clean_ws, strip_junk

CATEGORIES = {
    "URBAN_FLAT": "apartment flat",
    "PLOT_LAND": "land plot",
    "AGRI_LAND": "agricultural land farmland",
    "ROW_HOUSE": "row house",
    "CHAWL_ROOM": "chawl room",
}
PAN = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b", re.IGNORECASE)
GENERIC_LABEL = re.compile(
    r"\b(?:other information|other description|additional description|other details)\s*[:,]",
    re.IGNORECASE,
)
BHK = re.compile(r"\b([1-9])\s*B\.?\s*H\.?\s*K\b", re.IGNORECASE)
SQUARE_FEET = re.compile(r"\bsq\.?\s*ft\.?(?!\w)", re.IGNORECASE)
SQUARE_METRES = re.compile(r"\bsq\.?\s*m(?:tr)?\.?(?!\w)", re.IGNORECASE)


def redact_pan(text: str) -> str:
    return PAN.sub(" ", text)


def normalize_description(text: str) -> str:
    text = unicodedata.normalize("NFKC", redact_pan(text))
    text = re.sub(r"\b([1-9])\s*B\.?\s*H\.?\s*K\b", r"\1 BHK (\1 bedroom)", text, flags=re.I)
    text = re.sub(r"\bsq\.?\s*ft\b\.?", "square feet", text, flags=re.I)
    text = re.sub(r"\bsq\.?\s*m(?:tr)?\b\.?", "square metres", text, flags=re.I)
    text = re.sub(r"(?<=\s)[|;]+(?=\s)", ". ", text)
    sentences = (strip_junk(part) for part in re.split(r"(?<=[.!?।])\s+", text))
    return " ".join(dict.fromkeys(part for part in sentences if part))


def property_text(doc: dict) -> str:
    category = clean_ws(doc.get("property_category"))
    category = CATEGORIES.get(category, category.replace("_", " ").lower())
    places = {}
    for field in ("village", "taluka", "district_name"):
        place = clean_ws(doc.get(field))
        if place.casefold() not in {"", "-", "0", "none", "null", "n/a"}:
            places.setdefault(place.casefold(), place)
    area = doc.get("area_sq_feet")
    parts = [
        category,
        clean_ws(doc.get("property_type")),
        f"Location: {', '.join(places.values())}" if places else "",
        f"Area: {area} square feet" if isinstance(area, (int, float)) and area > 0 else "",
        normalize_description(doc.get("property_description", "")),
    ]
    return strip_junk(redact_pan(". ".join(part.rstrip(".") for part in parts if part)))


def cleaned_combined_text(doc: dict) -> str:
    """Retain the combined fields and the full description for GPU token packing."""
    category = clean_ws(doc.get("property_category"))
    category_label = CATEGORIES.get(category)
    if category_label:
        category = f"{category} ({category_label})"

    parts = []
    for label, value in (
        ("Transaction type", doc.get("property_type")),
        ("Property category", category),
        ("Seller", ", ".join(doc.get("seller_names", []))),
        ("Buyer", ", ".join(doc.get("buyer_names", []))),
        ("Building", doc.get("building_name")),
        ("Survey no", doc.get("survey_no")),
    ):
        if text := clean_ws(value):
            parts.append(f"{label}: {text}")

    places = {}
    for field in ("village", "taluka", "district_name", "pincode"):
        if place := clean_ws(doc.get(field)):
            places.setdefault(place.casefold(), place)
    if places:
        parts.append(f"Location: {', '.join(places.values())}")

    description = clean_ws(GENERIC_LABEL.sub(" ", doc.get("property_description", "")))
    description = BHK.sub(lambda match: f"{match[0]} ({match[1]} bedroom)", description)
    description = SQUARE_FEET.sub(lambda match: f"{match[0]} (square feet)", description)
    description = SQUARE_METRES.sub(lambda match: f"{match[0]} (square metres)", description)
    if description:
        parts.append(f"Description: {description}")
    return "\n".join(clean_ws(redact_pan(part)) for part in parts)


def sampled_docs(source: Path, limit: int, stride: int):
    with source.open(encoding="utf-8") as handle:
        for pos, line in enumerate(handle):
            if pos % stride:
                continue
            if pos // stride >= limit:
                break
            hit = json.loads(line)
            yield hit["_id"], build_semantic_doc(hit["_source"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("exports/rv_transactions.jsonl"))
    parser.add_argument("--variant", choices=("property", "cleaned-combined"), default="property")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--limit", type=int, default=10_000)
    parser.add_argument("--stride", type=int, default=20)
    args = parser.parse_args()
    is_cleaned_combined = args.variant == "cleaned-combined"
    variant_field = "cleaned_combined_text" if is_cleaned_combined else "property_text"
    build_variant = cleaned_combined_text if is_cleaned_combined else property_text
    if args.output is None:
        args.output = Path(
            "exports/vector_cleaned_combined_input.jsonl" if is_cleaned_combined
            else "exports/vector_pilot_input.jsonl"
        )
    if args.limit < 1 or args.stride < 1:
        parser.error("--limit and --stride must be positive")
    if args.source.resolve() == args.output.resolve():
        parser.error("--source and --output must be different")

    seen_ids = set()
    digest = hashlib.sha256()
    # Exclusive creation protects any previously prepared input.
    with args.output.open("xb") as output:
        for row_id, (doc_id, doc) in enumerate(sampled_docs(args.source, args.limit, args.stride)):
            if doc_id in seen_ids:
                raise ValueError("The sample contains duplicate transaction IDs")
            seen_ids.add(doc_id)
            row = {
                "row_id": row_id,
                "combined_text": redact_pan(doc["search_text"]),
                variant_field: build_variant(doc),
            }
            line = (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
            output.write(line)
            digest.update(line)
    if len(seen_ids) != args.limit:
        raise ValueError(f"Expected {args.limit:,} rows, generated {len(seen_ids):,}")
    print(f"Prepared {len(seen_ids):,} rows at {args.output}")
    print(f"Input SHA-256 {digest.hexdigest()}")


if __name__ == "__main__":
    main()
