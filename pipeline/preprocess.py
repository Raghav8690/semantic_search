"""Turn a raw rv_transactions _source doc into the clean semantic doc (Recipe A).

Key realities handled here (from data analysis):
- buyer.eng/seller.eng are empty; buyer.latin/seller.latin hold transliterated
  blobs like "1): nava:-<name> vaya:-43; patta:-<address> 2): nava:-...".
- geo_measurement.eng is the clean English property description.
- district_name/taluka are sparse at top level -> coalesce nested location fields.
- PANs must never enter embedded/searchable text (privacy).
"""

from __future__ import annotations

import re

PAN_RE = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
SEGMENT_RE = re.compile(r"\d+\)\s*")
NAME_RE = re.compile(r"(?:nava|nav|name)\s*:-\s*(.*?)(?=\s*(?:vaya|vay|age)\s*:-|;|$)", re.I)
ADDR_RE = re.compile(r"(?:patta|pattaa|address|pata)\s*:-\s*(.*)", re.I | re.S)
PARTY_LABEL = re.compile(
    r"(?<!\w)(?:nava|nav|name|नाव|नाम)\s*[:：]\s*-?\s*(.*?)"
    r"(?=\s*(?:vaya|vay|age|patta|pattaa|address|pata|वय|पत्ता|उम्र|पता)\s*[:：]|[;।]|$)",
    re.I,
)
SENSITIVE_ID = re.compile(r"(?<!\w)[A-Z]{5}[0-9]{4}[A-Z](?!\w)", re.I)
REPRESENTATIVE_MARKER = re.compile(r"\b(?:chya|tarphe|dastaaivaja|praveshasathi)\b", re.I)
HONORIFIC = re.compile(r"\b(?:ku\.?\s*mu\.?|shri|shrimati|smt\.?|mr\.?|mrs\.?)\b", re.I)
PARTY_METADATA = re.compile(r"\b(?:address|age|vaya|years|patta)\b", re.I)
JUNK_PATTERNS = [
    re.compile(r"\b(?:nam(?:a)?|no|number)\s*:\s*(?:0|-)\b", re.I),
    re.compile(r":\s*-\s*[,;]"),
    re.compile(r"\b0\s*,\s*"),
]


def clean_ws(text) -> str:
    if not text:
        return ""
    return " ".join(str(text).split()).strip(" ,;")


def strip_junk(text: str) -> str:
    for pat in JUNK_PATTERNS:
        text = pat.sub(" ", text)
    text = " ".join(text.split()).strip(" ,;-")
    return PAN_RE.sub(" ", text)  # absolutely no PAN in searchable/embedded text


def clean_person_name(name: str) -> str:
    """Trim role prefixes / 'on behalf of' clauses that pollute .latin name captures."""
    # "Karja Ghenara (Lihuna Ghenara)Gajendra Patil" -> take text after last ')'
    if "(" in name and ")" in name:
        name = name.rsplit(")", 1)[-1].strip()
    # "... chya tarphe ..." (on behalf of ...) -> keep only the person's own name
    name = REPRESENTATIVE_MARKER.split(name, maxsplit=1)[0]
    name = HONORIFIC.sub("", name)
    return strip_junk(name)


def parse_persons(latin_text: str, *, expanded: bool = False):
    """Extract (names, addresses) from a buyer/seller .latin blob."""
    text = clean_ws(latin_text)
    if not text:
        return [], []
    # Drop the leading "1):" enumerators, split into per-person segments.
    segments = [s.strip() for s in SEGMENT_RE.split(text) if s.strip()]
    names, addresses = [], []
    seen_names = set()
    name_pattern = PARTY_LABEL if expanded else NAME_RE
    for seg in segments:
        m = name_pattern.search(seg)
        if m:
            name = clean_person_name(m.group(1))
            if expanded:
                name = clean_ws(SENSITIVE_ID.sub(" ", name)).strip("- .")
                if PARTY_METADATA.search(name):
                    continue
            if name and len(name) > 1:
                name = name.title() if name.islower() else name
                key = name.lower()
                if key not in seen_names:
                    seen_names.add(key)
                    names.append(name)
        a = ADDR_RE.search(seg)
        if a:
            addr = strip_junk(a.group(1))
            if addr:
                addresses.append(addr)
    return names, addresses


def _get(d, *keys, default=""):
    cur = d or {}
    for k in keys:
        if not isinstance(cur, dict):
            return default
        cur = cur.get(k)
        if cur is None:
            return default
    return cur


def coalesce(primary, *fallbacks):
    for v in (primary, *fallbacks):
        if v not in (None, "", [], {}):
            return v
    return ""


def build_semantic_doc(src: dict) -> dict:
    buyer_names, buyer_addrs = parse_persons(src.get("buyer", {}).get("latin", ""))
    seller_names, seller_addrs = parse_persons(src.get("seller", {}).get("latin", ""))

    details = src.get("geo_measurement", {}).get("details", {}) or {}
    location = details.get("location", {}) or {}
    building = details.get("building", {}) or {}
    survey = details.get("survey", {}) or {}

    district_name = coalesce(src.get("district_name"), location.get("district_name"))
    taluka = coalesce(src.get("taluka"), location.get("taluka"))
    village = coalesce(src.get("village_eng"), location.get("village"))
    pincode = coalesce(location.get("pincode"), details.get("pincode"))
    building_name = clean_ws(details.get("building_name") or building.get("building_name"))
    property_category = details.get("property_category", "")
    property_desc = clean_ws(src.get("geo_measurement", {}).get("eng") or details.get("source_text"))
    survey_no = coalesce(survey.get("primary_survey_no"), src.get("surveyno"))

    parts = []
    ptype = clean_ws(src.get("property_type"))
    if ptype or property_category:
        parts.append(f"{ptype} ({property_category}).".strip())
    if seller_names:
        parts.append("Seller: " + ", ".join(seller_names) + ".")
    if buyer_names:
        parts.append("Buyer: " + ", ".join(buyer_names) + ".")
    if building_name:
        parts.append(f"Building: {building_name}.")
    if property_desc:
        parts.append(property_desc[:400])
    loc = [x for x in (village, taluka, district_name, pincode) if x]
    if loc:
        parts.append("Location: " + ", ".join(str(x) for x in loc) + ".")
    if survey_no:
        parts.append(f"Survey no: {survey_no}.")
    search_text = strip_junk(" ".join(parts))

    return {
        "id": src.get("id", ""),
        "search_text": search_text,
        "buyer_names": buyer_names,
        "seller_names": seller_names,
        "buyer_name_text": " ".join(buyer_names),
        "seller_name_text": " ".join(seller_names),
        "buyer_addresses": buyer_addrs,
        "seller_addresses": seller_addrs,
        "buyer_pan": (src.get("buyer", {}) or {}).get("pan") or "",
        "seller_pan": (src.get("seller", {}) or {}).get("pan") or "",
        "property_description": property_desc,
        "building_name": building_name,
        "flat_no": str(building.get("flat_no") or ""),
        "property_type": ptype,
        "property_category": property_category,
        "district_name": str(district_name or ""),
        "taluka": str(taluka or ""),
        "village": str(village or ""),
        "pincode": str(pincode or ""),
        "survey_no": str(survey_no or ""),
        "serials": src.get("serials", ""),
        "doc_no": str(src.get("DocNo", "")),
        "year": str(src.get("year", "")),
        "sro_code": str(src.get("SROCode", "")),
        "sro_name": clean_ws(src.get("SROName")),
        "doc_date": src.get("RDate_parsed") or src.get("doc_date") or "",
        "market_value": src.get("market_value"),
        "area_sq_feet": _get(src, "area", "conversion", "sq_feet", default=None),
    }
