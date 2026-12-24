"""Searchable fields and the E5 passage for the enriched index."""
from __future__ import annotations

import json
import re
import unicodedata

from pipeline.preprocess import SENSITIVE_ID, build_semantic_doc, clean_ws, parse_persons

CATEGORY_LABELS = {
    "URBAN_FLAT": "apartment flat",
    "PLOT_LAND": "land plot",
    "AGRI_LAND": "agricultural land farmland",
    "ROW_HOUSE": "row house",
    "CHAWL_ROOM": "chawl room",
}
GENERIC_LABEL = re.compile(
    r"\b(?:other information|other description|additional description|other details)\s*[:,]",
    re.I,
)
BHK = re.compile(r"(?<!\w)([1-9])\s*b\.?\s*h\.?\s*k\b", re.I)
BHK_NEGATION = re.compile(r"\b(?:not|no|without|except)\s+(?:an?\s+)?$", re.I)
IDENTIFIER_SEPARATOR = re.compile(r"\s*([/.-])\s*")
MISSING = {"", "-", "n/a", "none", "null", "not_found", "nan", "unknown"}
IDENTIFIER_LABELS = {
    "survey_numbers": "Survey number",
    "gat_numbers": "Gat number",
    "cts_numbers": "CTS number",
    "hissa_numbers": "Hissa number",
    "plot_numbers": "Plot number",
    "flat_numbers": "Flat number",
    "shop_numbers": "Shop number",
    "room_numbers": "Room number",
}


def normalized_text(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).split())


def normalized_identifier(value: str) -> str:
    digits = "".join(str(unicodedata.decimal(ch)) if ch.isdecimal() else ch
                     for ch in normalized_text(value))
    return IDENTIFIER_SEPARATOR.sub(r"\1", digits).casefold()


def values(*items) -> list[str]:
    result = {}
    for item in items:
        for value in item if isinstance(item, (list, tuple)) else (item,):
            if isinstance(value, (str, int)) and not isinstance(value, bool):
                text = clean_ws(SENSITIVE_ID.sub(" ", str(value)))
                key = normalized_text(text).casefold()
                if key not in MISSING:
                    result.setdefault(key, text)
    return list(result.values())


def identifiers(*items) -> list[str]:
    return list(dict.fromkeys(normalized_identifier(value) for value in values(*items)))


def build_search_document(source: dict) -> dict:
    doc = build_semantic_doc(source)
    geo = source.get("geo_measurement") or {}
    details = geo.get("details") or {}
    survey = details.get("survey") or {}
    building = details.get("building") or {}
    location = details.get("location") or {}
    geo_ids = source.get("rv_geo") or {}

    for role in ("buyer", "seller"):
        person = source.get(role) or {}
        names, _ = parse_persons(person.get("latin"), expanded=True)
        native, _ = parse_persons(person.get("org"), expanded=True)
        doc[f"{role}_names"] = values(names, doc[f"{role}_names"])
        doc[f"{role}_name_text"] = " ".join(doc[f"{role}_names"])
        doc[f"{role}_name_aliases"] = values(doc[f"{role}_names"], native)

    for field, level, alternatives in (
        ("district_name", "district", [source.get("district_name"), location.get("district_name"), source.get("district")]),
        ("taluka", "taluka", [source.get("taluka"), location.get("taluka")]),
        ("village", "village", [source.get("village_eng"), location.get("village"), source.get("village")]),
    ):
        aliases = [name for name in values(*alternatives) if name != "0"]
        doc[field] = aliases[0] if aliases else ""
        doc[f"{level}_aliases"] = aliases
        geo_id = geo_ids.get(f"{level}_id")
        if isinstance(geo_id, int) and geo_id > 0:
            doc[f"{level}_id"] = geo_id

    doc.update(
        survey_numbers=identifiers(doc["survey_no"], survey.get("survey_no"), survey.get("all_survey_nos"),
                                   details.get("survey_no"), source.get("surveyno")),
        gat_numbers=identifiers(survey.get("gat_no")),
        cts_numbers=identifiers(survey.get("cts_no"), details.get("cts_no")),
        hissa_numbers=identifiers(survey.get("hissa_no")),
        plot_numbers=identifiers(survey.get("plot_no"), details.get("plot_no")),
        final_plot_numbers=identifiers(survey.get("final_plot_no")),
        flat_numbers=identifiers(building.get("flat_no"), details.get("flat_no")),
        shop_numbers=identifiers(building.get("shop_no")),
        room_numbers=identifiers(building.get("room_no")),
        building_wing=next(iter(values(building.get("wing"), details.get("wing"))), ""),
        property_description_native=next(iter(values(geo.get("org"))), ""),
    )
    for key in ("property_description", "building_name"):
        doc[key] = clean_ws(SENSITIVE_ID.sub(" ", doc[key]))
    for key in ("buyer_addresses", "seller_addresses"):
        doc[key] = values(doc[key])

    # A bedroom count is evidence only when it is unambiguous and affirmative.
    desc = doc["property_description"]
    bhk_mentions = list(BHK.finditer(desc))
    bedroom_counts = {match[1] for match in bhk_mentions}
    if len(bedroom_counts) == 1 and not any(
        BHK_NEGATION.search(desc[max(0, match.start() - 20):match.start()])
        for match in bhk_mentions
    ):
        doc["bedrooms"] = int(bedroom_counts.pop())
    doc["search_text"] = build_passage(doc)
    return doc


def build_passage(doc: dict) -> str:
    category = doc.get("property_category", "")
    if alias := CATEGORY_LABELS.get(category):
        category = f"{category} ({alias})"
    fields = [
        ("Transaction type", doc["property_type"]),
        ("Property category", category),
        ("Building", doc["building_name"]),
        ("Wing", doc["building_wing"]),
        ("Location", ", ".join(values(doc["village_aliases"], doc["taluka_aliases"],
                                      doc["district_aliases"], doc["pincode"]))),
    ]
    fields.extend((label, ", ".join(doc[field])) for field, label in IDENTIFIER_LABELS.items())
    fields.extend((("Final plot number", ", ".join(doc["final_plot_numbers"])),
                   ("Seller", ", ".join(doc["seller_names"])), ("Buyer", ", ".join(doc["buyer_names"]))))
    desc = GENERIC_LABEL.sub(" ", doc["property_description"])
    desc = BHK.sub(lambda m: f"{m[0]} ({m[1]} bedroom)", desc)
    fields.append(("Description", desc or doc["property_description_native"]))
    return "\n".join(f"{label}: {text}" for label, value in fields if (text := clean_ws(value)))


def embedding_row(row_id: int, doc: dict) -> bytes:
    """Canonical input shared by the Kaggle exporter and bundle validation."""
    row = {"row_id": row_id, "search_text": doc["search_text"]}
    return (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
