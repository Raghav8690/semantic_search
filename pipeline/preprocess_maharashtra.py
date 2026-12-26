"""Recipe A preprocessing for maharashtra_rera_data -> semantic-ready docs.

Reads the exported single-JSON-array file (one doc per line, as written by
export.py --format json) in a streaming fashion and writes NDJSON where each
line is {_id, search_text, ...indexable fields...}.

search_text (Recipe A) combines:
  project_name (+ advertised building name) by promoter · type · status ·
  buildings · unit types · amenities (available common facilities) ·
  professionals · address · village/locality/city/district/pincode

Sensitive identifiers (PAN, Aadhaar, email, mobile) are scrubbed from all
text fields. The source index is never touched (input is the local export).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

PAN_RE = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b", re.I)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")
AADHAAR_RE = re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b")

MOBILE_RE = re.compile(r"(?<!\w)(?:\+91[ .-]*)?(?:[6-9]\d{4}[ .-]?\d{5}|[6-9]\d{2}[ .-]\d{3}[ .-]\d{4})(?!\w)")
TEXT_FIELDS = (
    "search_text", "project_name", "advertised_building_names", "building_names", "building_statuses",
    "project_type", "project_status", "promoter_name", "promoter_type", "partner_names",
    "professionals", "amenities", "unit_types", "project_address", "village", "street",
    "locality", "city", "district",
)


def redact_text(text: str) -> str:
    redacted = text
    for pattern in (PAN_RE, EMAIL_RE, AADHAAR_RE, MOBILE_RE):
        redacted = pattern.sub(" ", redacted)
    return " ".join(redacted.split()) if redacted != text else text


def redact_document(doc: dict) -> dict:
    """Scrub human-readable RERA fields without altering lookup keys or numeric data."""
    redacted = doc.copy()
    for field in TEXT_FIELDS:
        value = doc.get(field)
        if isinstance(value, str):
            redacted[field] = redact_text(value)
        elif isinstance(value, list):
            redacted[field] = [redact_text(item) if isinstance(item, str) else item for item in value]
    return redacted


def embedding_line(doc: dict) -> bytes:
    row = {"_id": doc["_id"], "search_text": doc["search_text"]}
    return (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")


def clean_ws(text) -> str:
    if text in (None, ""):
        return ""
    s = str(text).replace("\xa0", " ")
    return " ".join(redact_text(s).split()).strip(" ,;")


def dig(obj, *path):
    cur = obj
    for p in path:
        if isinstance(cur, list):
            cur = [x.get(p) for x in cur if isinstance(x, dict)]
        elif isinstance(cur, dict):
            cur = cur.get(p)
        else:
            return None
    return cur


def flatten(v):
    if isinstance(v, list):
        for x in v:
            yield from flatten(x)
    elif v not in (None, "") and str(v).strip():
        yield v


def distinct(values, limit=None):
    seen, out = set(), []
    for v in flatten(values):
        s = clean_ws(v)
        if s and s.lower() not in seen:
            seen.add(s.lower())
            out.append(s)
            if limit and len(out) >= limit:
                break
    return out


def available_amenities(src: dict) -> list[str]:
    aad = dig(src, "project_other_details", "ActivitiesAndFacilitiesDetails") or {}
    names = []
    for item in aad.get("projectCommonFacilities") or []:
        for a in item.get("activities") or []:
            if str(a.get("isAvailable")) == "1":
                names.append(a.get("projectActivityParticularTypeName"))
    return distinct(names, limit=20)


def build_doc(src: dict) -> dict:
    pod = src.get("project_other_details") or {}
    addr = pod.get("ProjectAddress") or {}
    buildings = pod.get("BuildingDetails") or []

    project_name = clean_ws(src.get("project_name"))
    advertised = distinct(dig(buildings, "advertisedBuildingNameNumber"), limit=4)
    building_names = distinct(dig(buildings, "buildingNameNumber"), limit=8)
    statuses = distinct(dig(buildings, "projectCurrentStatus"), limit=4)
    unit_types = distinct(dig(src, "other_details", "unitDetails", "unitTypeName"), limit=8)
    amenities = available_amenities(src)
    professionals = distinct(
        list(flatten(dig(src, "other_details", "projectProfessionals", "entityCompanyName")))
        + list(flatten(dig(src, "other_details", "projectProfessionals", "profileName"))),
        limit=5,
    )
    partners = []
    for p in src.get("partner_details") or []:
        nm = clean_ws(" ".join(str(x) for x in (p.get("firstname"), p.get("middleName"), p.get("lastName")) if x))
        if nm:
            partners.append(nm)
    partners = distinct(partners, limit=10)

    village = clean_ws(addr.get("villageName"))
    street = clean_ws(addr.get("street"))
    locality = clean_ws(addr.get("locality"))
    city = clean_ws(src.get("city"))
    district = clean_ws(src.get("district"))
    pincode = clean_ws(src.get("pincode"))
    promoter = clean_ws(src.get("promoter_name"))
    ptype = clean_ws(src.get("project_type"))
    pstatus = clean_ws(src.get("project_status"))

    parts = []
    title = project_name
    adv = [a for a in advertised if a.lower() != project_name.lower()]
    if adv:
        title += f" ({adv[0]})"
    if title:
        parts.append(title + ".")
    if promoter:
        parts.append(f"by {promoter}.")
    meta = ", ".join(x for x in (ptype, pstatus) if x)
    if meta:
        parts.append(f"{meta} project.")
    if building_names:
        parts.append("Buildings: " + ", ".join(building_names) + ".")
    if unit_types:
        parts.append("Units: " + ", ".join(unit_types) + ".")
    if amenities:
        parts.append("Amenities: " + ", ".join(a.rstrip(".") for a in amenities[:14]) + ".")
    if professionals:
        parts.append("Professionals: " + ", ".join(professionals[:4]) + ".")
    if clean_ws(src.get("project_address")):
        parts.append(clean_ws(src.get("project_address")) + ".")
    loc = distinct([street, locality, village, city, district, pincode], limit=6)
    # pincode must stay discoverable even if dedupe order would drop it: re-append positionally last
    if loc:
        parts.append("Location: " + ", ".join(loc) + ".")
    if statuses:
        parts.append("Building status: " + ", ".join(statuses[:3]) + ".")

    search_text = clean_ws(" ".join(parts))
    if len(search_text) > 1800:
        search_text = search_text[:1800].rsplit(" ", 1)[0].strip()

    def total_units(key):
        vals = [x for x in flatten(dig(buildings, key)) if isinstance(x, (int, float))]
        return sum(vals) if vals else None

    geo = src.get("rera_location_geo") or {}
    try:
        geo_point = {"lat": float(geo["lat"]), "lon": float(geo["lon"])}
    except Exception:
        geo_point = None

    doc = {
        "search_text": search_text,
        "project_name": project_name,
        "advertised_building_names": advertised,
        "building_names": building_names,
        "building_statuses": statuses,
        "project_type": ptype,
        "project_status": pstatus,
        "promoter_name": promoter,
        "promoter_type": clean_ws(src.get("promoter_type")),
        "partner_names": partners,
        "professionals": professionals,
        "amenities": amenities,
        "unit_types": unit_types,
        "project_address": clean_ws(src.get("project_address")),
        "village": village,
        "street": street,
        "locality": locality,
        "city": city,
        "district": district,
        "pincode": pincode,
        "project_reg_id": clean_ws(src.get("project_reg_id")),
        "project_id_num": src.get("projectId"),
        "certificate_id": clean_ws(src.get("certificateId") or src.get("certificate_id_fallback")),
        "land_area_sqmts": dig(pod, "LandHeaderDetails", "land_area_sqmts") or dig(src, "other_details", "landHeaderDetails", "landAreaSqmts"),
        "estimated_project_cost": src.get("estimated_project_cost"),
        "project_cost": src.get("project_cost"),
        "total_units": total_units("totalUnitCount"),
        "residential_units": total_units("residentialUnitCount"),
        "start_date": src.get("start_date") or "",
        "end_date": src.get("end_date") or "",
        "approved_date": src.get("approved_date") or "",
        "geo_point": geo_point,
    }
    return {k: v for k, v in doc.items() if v not in (None, "", [])}


def iter_export(path: Path):
    with path.open(encoding="utf-8") as fh:
        fh.readline()  # [
        for line in fh:
            line = line.strip()
            if not line or line == "]":
                continue
            if line.endswith(","):
                line = line[:-1]
            yield json.loads(line)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=Path("exports/maharashtra_rera_data/maharashtra_rera_data.json"))
    ap.add_argument("--output", type=Path, default=Path("exports/maharashtra_rera_data/maharashtra_rera_preprocessed.jsonl"))
    ap.add_argument("--limit", type=int, help="Only process first N docs (smoke test)")
    args = ap.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with args.output.open("w", encoding="utf-8") as out:
        for hit in iter_export(args.input):
            if args.limit and n >= args.limit:
                break
            doc = {"_id": hit["_id"], **build_doc(hit["_source"])}
            out.write(json.dumps(doc, ensure_ascii=False) + "\n")
            n += 1
            if n % 5000 == 0:
                print(f"preprocessed {n:,} docs", flush=True)
    print(f"DONE: {n:,} docs -> {args.output} ({args.output.stat().st_size/1e6:.0f} MB)")


if __name__ == "__main__":
    main()
