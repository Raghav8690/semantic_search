"""Deterministic query normalization and evidence used by Auto search."""
from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher

from pipeline.search_document import normalized_identifier, normalized_text

IDENTIFIER_FIELDS = {
    "survey": ("survey_numbers", "survey_no"),
    "gat": ("gat_numbers",),
    "cts": ("cts_numbers",),
    "hissa": ("hissa_numbers",),
    "plot": ("plot_numbers",),
    "final plot": ("final_plot_numbers",),
    "flat": ("flat_numbers", "flat_no"),
    "shop": ("shop_numbers",),
    "room": ("room_numbers",),
    "document": ("doc_no",),
}

LABELS = {
    "गट": "gat", "सर्वे": "survey", "हिस्सा": "hissa", "प्लॉट": "plot",
    "फ्लॅट": "flat", "फ्लैट": "flat", "doc": "document",
}
IDENTIFIER = re.compile(
    r"^(?P<label>final plot|survey|gat|cts|hissa|plot|flat|shop|room|document|doc|"
    r"गट|सर्वे|हिस्सा|प्लॉट|फ्लॅट|फ्लैट)"
    r"(?:[\s_.-]+(?:n(?:o|umber)\.?|क्रमांक|नंबर|क्र\.?))?[\s_.:#-]+"
    r"(?P<value>[a-z]*\d[\w]*(?:\s*[/.-]\s*\w+)*)"
    r"(?:\s+(?:in|at|मध्ये)\s+(?P<location>.+))?$", re.I,
)
# Keep complete terms for each concept. Expansion supplements the user's own wording.
ALIASES = {
    "1 BHK": ("1bhk", "1 bhk", "one bedroom", "एक बेडरूमचा", "एक बेडरूम का"),
    "2 BHK": ("2bhk", "2 bhk", "two bedrooms", "two bedroom", "दोन बेडरूमचा", "दो बेडरूम का"),
    "3 BHK": ("3bhk", "3 bhk", "three bedrooms", "three bedroom", "तीन बेडरूमचा", "तीन बेडरूम का"),
    "4 BHK": ("4bhk", "4 bhk", "four bedrooms", "four bedroom", "चार बेडरूमचा", "चार बेडरूम का"),
    "apartment flat": ("flat", "apartment", "फ्लॅट", "फ्लैट", "सदनिका"),
    "parking": ("parking", "space to park a car", "वाहनतळ", "गाडी लावण्याची जागा", "पार्किंग",
                "गाड़ी खड़ी करने की जगह"),
    "balcony terrace": ("balcony", "terrace", "private outdoor space or terrace",
                        "बाल्कनी", "गच्ची", "बालकनी", "छत"),
    "farmland": ("farmland", "agricultural land", "शेतजमीन", "शेती", "कृषि भूमि", "खेती की जमीन"),
    "irrigation": ("irrigation", "सिंचन", "सिंचनाची सोय", "सिंचाई", "सिंचाई की सुविधा"),
    "well": ("well", "विहीर", "कुआँ"),
    "borewell": ("borewell", "bore well", "tube well", "बोअरवेल", "बोरवेल"),
    "warehouse godown": ("warehouse", "godown", "space for storage in a warehouse", "गोदाम"),
    "lift elevator": ("lift", "elevator", "लिफ्ट"),
    "road access": ("approach road", "road access", "access to a road", "रस्त्याची सोय", "सड़क की सुविधा"),
    "plot": ("plot", "land plot", "भूखंड", "प्लॉट"),
    "house": ("house", "घर", "मकान"),
}
FILLER = set(
    "a an the for in at near is of to on from with and or are this that show find "
    "property properties transaction transactions available space private access facility has having "
    "असलेला असलेले असलेली जवळ मध्ये किंवा वाला वाली वाले का की के में और या की".split()
)
BROAD = {"property", "flat", "house", "plot", "land", "sale", "apartment", "farm", "farmland"}
NEGATION = {"not", "no", "without", "except", "नाही", "बिना", "नहीं", "विना"}
MARKET_VALUE = re.compile(
    r"\bmarket value\s+(under|below|over|above|at most|at least)\s+"
    r"(?:₹\s*|rs\.?\s*)?([0-9][0-9,]*(?:\.[0-9]+)?)"
    r"(?:\s*(crores?|lakhs?|lacs?))?\b(?![,.\d]|\s*(?:%|thousand\b|million\b|billion\b))", re.I,
)
REGISTERED_YEAR = re.compile(r"\b(?:registered in|registration year)\s+(19\d{2}|20\d{2})\b", re.I)
SQUARE_FEET = re.compile(
    r"\b(?:total )?area\s+(under|below|over|above|at most|at least)\s+"
    r"([0-9][0-9,]*(?:\.[0-9]+)?)\s*(?:sq\.?\s*ft\.?|square feet)\b", re.I,
)


def words(text: str) -> list[str]:
    # A combining mark continues its base character, including Devanagari vowel signs.
    cleaned = "".join(str(unicodedata.decimal(ch)) if ch.isdecimal()
                      else ch if unicodedata.category(ch)[0] in "LMN" else " "
                      for ch in normalized_text(text).casefold())
    return cleaned.split()


def _phrase(tokens: list[str], phrase: str) -> bool:
    return f" {' '.join(words(phrase))} " in f" {' '.join(tokens)} "


def concepts(query: str) -> dict[str, tuple[str, ...]]:
    tokens = words(query)
    if NEGATION.intersection(tokens):
        return {}
    return {label: aliases for label, aliases in ALIASES.items()
            if any(_phrase(tokens, alias) for alias in aliases)}


def semantic_query(query: str, matches: dict[str, tuple[str, ...]]) -> str:
    added = [label for label in matches if not _phrase(words(query), label)]
    return f"{query} ({', '.join(added)})" if added else query


def property_intent(query: str, matches: dict[str, tuple[str, ...]]) -> bool:
    tokens = set(words(query))
    return bool(matches or tokens.intersection(BROAD | {
        "bhk", "under", "lakh", "crore", "commercial", "rent", "मालमत्ता", "जमीन",
    }))


def explicit_identifier(query: str):
    if not (match := IDENTIFIER.fullmatch(normalized_text(query))):
        return None
    label = match["label"].casefold()
    return (IDENTIFIER_FIELDS[LABELS.get(label, label)],
            normalized_identifier(match["value"]), match["location"])


def extract_constraints(query: str) -> tuple[str, list[dict]]:
    """Use only explicitly labeled fields whose meaning matches the index."""
    if (NEGATION | {"or", "किंवा", "या"}).intersection(words(query)):
        return query, []
    clauses = []
    operators = {"under": "lt", "below": "lt", "over": "gt", "above": "gt",
                 "at most": "lte", "at least": "gte"}

    def remove(pattern: re.Pattern, field: str) -> None:
        nonlocal query
        matches = list(pattern.finditer(query))
        if len(matches) != 1:
            return
        match = matches[0]
        if field == "year":
            clause = {"term": {"year": match[1]}}
        else:
            op = operators[match[1].lower()]
            if ",," in match[2] or match[2].endswith(","):
                return
            value = float(match[2].replace(",", ""))
            if field == "market_value" and match[3]:
                value *= 10_000_000 if match[3].lower().startswith("crore") else 100_000
            if not 0 < value < 1e15:
                return
            clause = {"range": {field: {op: value}}}
        clauses.append(clause)
        query = query[:match.start()] + " " + query[match.end():]

    remove(MARKET_VALUE, "market_value")
    if not set(words(query)).intersection({"carpet", "builtup", "built", "plot"}):
        remove(SQUARE_FEET, "area_sq_feet")
    remove(REGISTERED_YEAR, "year")
    return query.strip(" ,"), clauses


def evidence(query: str, source: dict, matches: dict[str, tuple[str, ...]], *, fuzzy: bool = False):
    tokens = words(query)
    meaningful = set(tokens) - FILLER
    source_tokens = words(" ".join(str(source.get(field, "")) for field in (
        "property_description", "property_description_native", "search_text", "property_category",
        "buyer_name_text", "seller_name_text", "buyer_name_aliases", "seller_name_aliases",
        "building_name", "district_name", "taluka", "village",
        "district_aliases", "taluka_aliases", "village_aliases", "bedrooms",
    )))
    source_words = set(source_tokens)
    covered = meaningful & source_words
    for label, alternatives in matches.items():
        found = any(_phrase(source_tokens, alias) for alias in alternatives)
        if label.endswith(" BHK") and source.get("bedrooms") == int(label.split()[0]):
            found = True
        if found:
            for alias in alternatives:
                if _phrase(tokens, alias):
                    covered.update(meaningful.intersection(words(alias)))
    if fuzzy:
        for token in meaningful - covered:
            if token.isalpha() and len(token) >= 5 and any(
                word.isalpha() and abs(len(word) - len(token)) <= 1
                and SequenceMatcher(None, token, word).ratio() >= 0.8 for word in source_words
            ):
                covered.add(token)

    unmatched = meaningful - covered
    specified = meaningful - BROAD
    # Two unknown terms can otherwise overwhelm a single generic category match.
    strong = bool(meaningful and (not unmatched or (
        len(covered & specified) >= 2 and len(covered) / len(meaningful) >= 0.75
    )))
    return strong, len(covered & specified), len(unmatched)
