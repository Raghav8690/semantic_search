"""Deterministic query normalization and evidence used by Auto search."""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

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
    "for rent": ("rent", "rental", "for rent", "भाड्याने", "भाड्यासाठी", "किरायावर", "किराया",
                 "किराये पर", "भाड़े पर", "किरायाने"),
    "for sale": ("for sale", "विक्रीसाठी", "विक्रीस", "बिक्री के लिए", "बेचने के लिए"),
    "swimming pool": ("swimming pool", "swimmingpool"),
    "others type": ("others", "other type", "other"),
    "lift elevator": ("lift", "elevator", "लिफ्ट"),
    "road access": ("approach road", "road access", "access to a road", "रस्त्याची सोय", "सड़क की सुविधा"),
    "plot": ("plot", "land plot", "भूखंड", "प्लॉट"),
    "house": ("house", "घर", "मकान"),
}
FILLER = set(
    "a an the for in at near is of to on from with and or are this that show find what use paas looking want suitable ideal "
    "property properties project projects transaction transactions available space private access facility has having all "
    # Generic Hinglish / Marathi-latin function words (not query-specific):
    "ki ke ka liye hai hain mein mujhe chahiye bhi aur ko se ne yeh woh kya bohot bahut "
    "accha achi koi madhil madhye aahe ahe mala mhanje hyat hyala tyat "
    "असलेला असलेले असलेली जवळ मध्ये किंवा वाला वाली वाले का की के में और या की "
    "मधील आहे आहेत मला".split()
)
BROAD = {"property", "flat", "house", "plot", "land", "sale", "apartment", "farm", "farmland",
         # Generic descriptive/intent words in EN/Hinglish/Marathi/Hindi: these may be
         # absent verbatim from a relevant doc and must not count as evidence "missing".
         "residential", "commercial", "village", "rent", "rental", "cheap", "sasta", "buy",
         "kharidna", "lena", "new", "big", "small", "housing",
         "parcel", "purchase", "mixed", "development", "price", "range", "cost", "rate",
         "other", "others", "home", "title",
         "makan", "bikri", "jagah", "zameen", "kharidni",
         "घर", "जमीन", "मालमत्ता", "प्लॉट", "भूखंड", "शेतजमीन", "सदनिका", "खरेदी", "विक्री", "भाड्याने"}
NEGATION = {"not", "no", "without", "except", "नाही", "बिना", "नहीं", "विना"}
# The unit or an explicit field label distinguishes area and price from IDs.
COMPARISON = r"under|below|over|above|at most|at least|se\s+kam|se\s+zyada|kam|zyada|neeche|upar"
POSTFIX = r"se\s+kam|se\s+zyada|se\s+neeche|se\s+upar|kam|zyada"
NUMBER = r"(?:\d{1,3}(?:,\d{3})+|\d{1,2}(?:,\d{2})+,\d{3}|\d+)(?:\.\d+)?"
CURRENCY = r"₹\s*|rs\.?\s*|inr\s+"
SCALE = r"crores?|lakhs?|lacs?|thousands?|millions?|billions?|k"
AREA_UNIT = r"sq\.?\s*ft\.?|square\s+feet|sq\.?\s*m\.?(?:eters?|etres?)?|square\s+met(?:er|re)s?"
AREA_LABEL = r"(?P<area_label>\b(?:total\s+)?area\s+)?"
MARKET_LABEL = r"(?P<market_label>\b(?:market value|(?:estimated\s+)?project cost)\s+)?"
MARKET_END = (
    rf"(?!\w|,\s*\d|\.\d|\s*(?:,\s*)?(?:{SCALE}|lkh|cr|"
    rf"usd|eur|dollars?|{AREA_UNIT})\b|\s*[%$€£])"
)
AREA_RANGE = re.compile(
    rf"{AREA_LABEL}\b(?:between\s+(?P<between>{NUMBER})|within\s+(?P<within>{NUMBER}))"
    rf"(?:\s*(?P<first_unit>{AREA_UNIT}))?\s+(?(between)and|to)\s+"
    rf"(?P<upper>{NUMBER})\s*(?P<unit>{AREA_UNIT})(?!\w)", re.I,
)
AREA_COMPARISON = re.compile(
    rf"{AREA_LABEL}\b(?P<op>{COMPARISON})\s+(?P<number>{NUMBER})\s*(?P<unit>{AREA_UNIT})(?!\w)"
    rf"|\b(?P<post_number>{NUMBER})\s*(?P<post_unit>{AREA_UNIT})\s+(?P<post_op>{POSTFIX})\b",
    re.I,
)
MARKET_RANGE = re.compile(
    rf"{MARKET_LABEL}\bbetween\s+(?P<currency>{CURRENCY})?(?P<lower>{NUMBER})"
    rf"(?:\s*(?P<lower_scale>{SCALE}))?\s+and\s+(?P<upper_currency>{CURRENCY})?"
    rf"(?P<upper>{NUMBER})(?:\s*(?P<upper_scale>{SCALE}))?{MARKET_END}", re.I,
)
MARKET_COMPARISON = re.compile(
    rf"{MARKET_LABEL}\b(?P<op>{COMPARISON})\s+(?P<currency>{CURRENCY})?(?P<number>{NUMBER})"
    rf"(?:\s*(?P<scale>{SCALE}))?{MARKET_END}"
    rf"|\b(?P<post_number>{NUMBER})\s*(?P<post_scale>{SCALE})\s+(?P<post_op>{POSTFIX})\b",
    re.I,
)
AREA_QUALIFIERS = {"carpet", "builtup", "built", "usable", "saleable", "super"}
SQFT_PER_SQM = 10.7639
COMPARISON_OPERATORS = {
    "under": "lt", "below": "lt", "over": "gt", "above": "gt",
    "at most": "lte", "at least": "gte",
    "se kam": "lt", "kam": "lt", "neeche": "lt", "se neeche": "lt",
    "se zyada": "gt", "zyada": "gt", "upar": "gt", "se upar": "gt",
}
YEAR_NUMBER = r"(19\d{2}|20\d{2})"
YEAR_END = r"(?![\w/-]|\.\d|,\s*\d)"
YEAR_BETWEEN = re.compile(
    rf"\b(?:registered(?: in)?|registration years?)\s+between\s+{YEAR_NUMBER}\s+and\s+{YEAR_NUMBER}{YEAR_END}",
    re.I,
)
REGISTERED_YEAR = re.compile(rf"\b(?:registered in|registration year)\s+{YEAR_NUMBER}{YEAR_END}", re.I)


class _WordTranslation(dict[int, int]):
    def __missing__(self, codepoint: int) -> int:
        char = chr(codepoint)
        if char.isdecimal():
            replacement = ord("0") + unicodedata.decimal(char)
        elif unicodedata.category(char)[0] in "LMN":
            # Combining marks continue their base character, including Devanagari vowels.
            replacement = codepoint
        else:
            replacement = ord(" ")
        if len(self) < 4096:
            self[codepoint] = replacement
        return replacement


_WORD_TRANSLATION = _WordTranslation()


_LOCATIVE_SUFFIXES = ("मधील", "मध्ये", "मधून", "तील")


def _split_locative(token: str) -> list[str]:
    """Split generic Marathi locative compounds: जळगावमधील -> [जळगाव, मधील]."""
    for suf in _LOCATIVE_SUFFIXES:
        if token.endswith(suf) and len(token) > len(suf) + 2:
            return [token[:-len(suf)], suf]
    return [token]


def words(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    out: list[str] = []
    for tok in normalized.translate(_WORD_TRANSLATION).split():
        if tok.endswith(_LOCATIVE_SUFFIXES):
            out.extend(_split_locative(tok))
        else:
            out.append(tok)
    return out


def _within_edits(left: str, right: str, limit: int) -> bool:
    """Check a small edit budget, counting adjacent transposition as one edit."""
    if abs(len(left) - len(right)) > limit:
        return False
    for index, (a, b) in enumerate(zip(left, right)):
        if a != b:
            break
    else:
        return True
    if not limit:
        return False
    left, right = left[index:], right[index:]
    limit -= 1
    return (
        _within_edits(left[1:], right[1:], limit)
        or _within_edits(left[1:], right, limit)
        or _within_edits(left, right[1:], limit)
        or (
            len(left) >= 2 and len(right) >= 2 and left[0] == right[1] and left[1] == right[0]
            and _within_edits(left[2:], right[2:], limit)
        )
    )


SPELLABLE_ALIASES = frozenset(
    alias for aliases in ALIASES.values() for alias in aliases
    if alias.isascii() and alias.isalpha() and len(alias) >= 4
)
SPELLING_TOKEN = re.compile(r"(?<![\w/-])[A-Za-z]{4,}(?![\w/-])")
PLACE_PREPOSITION = re.compile(r"\b(?:in|at|near)\s*$", re.I)
PLACE_SUFFIX = re.compile(r"\b(?:in|at|near)\s+([a-z]{4,})[.,!?]?$", re.I | re.ASCII)
PLACE_NAME_FIELDS = ("district_name", "district", "city", "taluka", "village")
PLACE_ALIAS_FIELDS = ("district_aliases", "taluka_aliases", "village_aliases")
PERSON_BUILDING_FIELDS = (
    "buyer_name_text", "seller_name_text", "buyer_name_aliases", "seller_name_aliases", "building_name",
)


def place_suffix(query: str) -> str | None:
    match = PLACE_SUFFIX.search(query)
    return match[1].lower() if match else None


def place_words(source: dict) -> list[str]:
    return words(" ".join(str(source.get(field, "")) for field in (*PLACE_NAME_FIELDS, *PLACE_ALIAS_FIELDS)))


def correct_property_spelling(query: str) -> str:
    """Correct only unambiguous one-edit matches to known property terms."""
    if NEGATION.intersection(words(query)):
        return query

    def replace(match: re.Match) -> str:
        original = match[0]
        token = original.lower()
        if (token in SPELLABLE_ALIASES or token in FILLER or token in BROAD
                or PLACE_PREPOSITION.search(query, 0, match.start())):
            return original
        candidates = [
            alias for alias in SPELLABLE_ALIASES
            if (len(alias) >= 5 or sorted(alias) == sorted(token)) and _within_edits(token, alias, 1)
        ]
        return candidates[0] if len(candidates) == 1 else original

    return SPELLING_TOKEN.sub(replace, query)


@lru_cache(maxsize=256)
def _phrase_tokens(phrase: str) -> tuple[str, ...]:
    return tuple(words(phrase))


@lru_cache(maxsize=256)
def _alias_phrase(phrase: str) -> str:
    return f" {' '.join(_phrase_tokens(phrase))} "


def concepts(query: str) -> dict[str, tuple[str, ...]]:
    tokens = words(query)
    if NEGATION.intersection(tokens):
        return {}
    text = f" {' '.join(tokens)} "
    return {label: aliases for label, aliases in ALIASES.items()
            if any(_alias_phrase(alias) in text for alias in aliases)}


def semantic_query(query: str, matches: dict[str, tuple[str, ...]]) -> str:
    if not matches:
        return query
    text = f" {' '.join(words(query))} "
    added = [label for label in matches if _alias_phrase(label) not in text]
    return f"{query} ({', '.join(added)})" if added else query


def property_intent(query: str, matches: dict[str, tuple[str, ...]]) -> bool:
    tokens = set(words(query))
    return bool(matches or tokens.intersection(BROAD | {
        "bhk", "under", "lakh", "crore", "commercial", "rent", "मालमत्ता", "जमीन",
    }))


def explicit_identifier(query: str):
    if not (match := IDENTIFIER.fullmatch(normalized_text(query))):
        return None
    # Reject hyphenated phrases misread as identifiers ("PLOT-4-SALE-YAWAL"):
    # real identifier segments after the first are numeric/short codes, not words.
    segments = [s for s in re.split(r"[\s_./-]+", match["value"]) if s]
    if any(seg.isalpha() and len(seg) >= 3 for seg in segments[1:]):
        return None
    label = match["label"].casefold()
    return (IDENTIFIER_FIELDS[LABELS.get(label, label)],
            normalized_identifier(match["value"]), match["location"])


def _market_amount(number: str, scale: str | None) -> float:
    value = float(number.replace(",", ""))
    if scale:
        unit = scale.casefold().rstrip("s")
        value *= {
            "crore": 10_000_000, "lakh": 100_000, "lac": 100_000,
            "k": 1_000, "thousand": 1_000, "million": 1_000_000, "billion": 1_000_000_000,
        }[unit]
    return value


def _area_sqft(number: str, unit: str) -> float:
    value = float(number.replace(",", ""))
    unit = unit.casefold()
    return value if "ft" in unit or "feet" in unit else value * SQFT_PER_SQM


# Generic place-negation triggers across English, Hinglish, Marathi-latin and Devanagari.
# The place phrase that follows becomes a must_not filter; the phrase is then removed
# from the searchable text so evidence/concepts don't penalize its tokens.
NEGATION_TRIGGERS = (
    ("except",), ("excluding",), ("exclude",), ("other", "than"),
    ("not", "in"), ("not", "from"),
    ("ke", "alawa"), ("ko", "chhodkar"), ("chhod", "ke"),
    ("shivay",), ("vyatirikt",),
    ("शिवाय",), ("व्यतिरिक्त",), ("सोडून",), ("वगळता",),
)
_PLACE_STOP = {"and", "or", "aur", "या", "किंवा", "plus", "with", "in", "at", "near",
               "under", "over", "between", "registered", "excluding", "except", "without"}
_PLACE_SUFFIX_WORDS = {"city", "town", "district", "taluka", "village", "शहर", "गाव"}


_AMENITY_LABELS = ("parking", "balcony terrace", "swimming pool", "lift elevator")
_AMENITY_ALIASES = {
    alias: ALIASES[label] for label in _AMENITY_LABELS for alias in ALIASES[label]
}
_AMENITY_EXCLUSION = re.compile(
    r"(?<!\w)(?:without|bina|बिना|विना)\s+(?:a\s+)?("
    + "|".join(re.escape(alias) for alias in sorted(_AMENITY_ALIASES, key=len, reverse=True))
    + r")(?!\w)", re.I,
)


def _amenity_clause(alias: str) -> dict:
    aliases = _AMENITY_ALIASES[alias.casefold()]
    shoulds = [
        {"match_phrase": {field: term}} for term in aliases
        for field in ("search_text", "property_description", "property_description_native")
    ]
    shoulds.extend({"term": {"amenities": {"value": term, "case_insensitive": True}}} for term in aliases)
    if aliases == ALIASES["parking"]:
        shoulds.append({"term": {"amenities": {"value": "Open Parking", "case_insensitive": True}}})
    return {"bool": {"should": shoulds, "minimum_should_match": 1}}


def required_amenities(query: str) -> list[dict]:
    """Only an explicit positive amenity phrase becomes a kNN pre-filter."""
    tokens = words(query)
    if (NEGATION | {"or", "किंवा", "या"}).intersection(tokens):
        return []
    text = f" {' '.join(tokens)} "
    clauses = []
    for label in _AMENITY_LABELS:
        for alias in ALIASES[label]:
            normalized = " ".join(_phrase_tokens(alias))
            if f" with {normalized} " in text or f" with a {normalized} " in text:
                clauses.append(_amenity_clause(alias))
                break
    return clauses


def _extract_negation(query: str) -> tuple[str, list[dict]]:
    clauses = [{"bool": {"must_not": [_amenity_clause(match[1])]}}
               for match in _AMENITY_EXCLUSION.finditer(query)]
    if clauses:
        query = _AMENITY_EXCLUSION.sub(" ", query)
    place_excluded = False
    tokens = words(query)
    while True:
        hit = None
        compound_place: list[str] = []
        for trigger in NEGATION_TRIGGERS:
            n = len(trigger)
            for i in range(len(tokens) - n + 1):
                if tuple(tokens[i:i + n]) == trigger:
                    hit = (i, i + n)
                    break
            if hit:
                break
            # Compound form: single token ending with a 1-word trigger, e.g. पुण्याशिवाय = पुण्या + शिवाय.
            if n == 1 and not trigger[0].isascii():
                for i, tok in enumerate(tokens):
                    stem = tok[:-len(trigger[0])] if tok.endswith(trigger[0]) else ""
                    if stem and len(stem) >= 2:
                        hit = (i, i + 1)
                        compound_place = [stem]
                        break
            if hit:
                break
        if not hit:
            break
        i, j = hit
        place: list[str] = list(compound_place)
        if not place:
            while j < len(tokens) and len(place) < 4 and tokens[j] not in _PLACE_STOP:
                place.append(tokens[j])
                j += 1
        while len(place) > 1 and place[-1] in _PLACE_SUFFIX_WORDS:
            place.pop()
        if not place:
            break
        phrase = " ".join(place)
        if phrase in {"active", "completed", "lapsed", "revoked", "de-registered", "de registered", "abeyance"}:
            break
        shoulds = [
            {"term": {field: {"value": phrase, "case_insensitive": True}}}
            for field in (*PLACE_NAME_FIELDS, "village.keyword", *(f"{field}.exact" for field in PLACE_ALIAS_FIELDS))
        ]
        shoulds.extend({"match_phrase": {field: phrase}} for field in PLACE_ALIAS_FIELDS)
        clauses.append({"bool": {"must_not": [{"bool": {"should": shoulds, "minimum_should_match": 1}}]}})
        tokens = tokens[:i] + tokens[j:]
        place_excluded = True
    return (" ".join(tokens) if place_excluded else query), clauses


def extract_constraints(query: str) -> tuple[str, list[dict]]:
    """Extract supported ranges and exclusions. Keep ambiguous numbers in the text."""
    query, clauses = _extract_negation(query)
    tokens = set(words(query))
    if (NEGATION | {"or", "किंवा", "या"}).intersection(tokens):
        return query, clauses

    spans = []
    years = [*REGISTERED_YEAR.finditer(query), *YEAR_BETWEEN.finditer(query)]
    if len(years) == 1:
        year = years[0]
        lower = int(year[1])
        upper = int(year[2]) if year.re is YEAR_BETWEEN else lower
        if lower <= upper:
            clause = {"term": {"year": str(lower)}} if lower == upper else {
                "terms": {"year": [str(value) for value in range(lower, upper + 1)]}
            }
            clauses.append(clause)
            spans.append(year.span())

    def add_range(match: re.Match, field: str, bounds: dict) -> None:
        if (all(0 < value < 1e15 for value in bounds.values())
                and bounds.get("gte", 0) <= bounds.get("lte", float("inf"))
                and not any(match.start() < end and start < match.end() for start, end in spans)):
            if field == "market_value" and set(bounds) <= {"lt", "lte"}:
                bounds["gt"] = 0
            clauses.append({"range": {field: bounds}})
            spans.append(match.span())

    for pattern in (AREA_RANGE, AREA_COMPARISON):
        for match in pattern.finditer(query):
            parts = match.groupdict()
            if tokens.intersection(AREA_QUALIFIERS) or (
                "plot" in tokens and parts.get("area_label") and not parts["area_label"].lower().startswith("total")
            ):
                continue
            unit = parts.get("unit") or parts.get("post_unit")
            if pattern is AREA_RANGE:
                low = _area_sqft(parts["between"] or parts["within"], parts["first_unit"] or unit)
                bounds = {"gte": low, "lte": _area_sqft(parts["upper"], unit)}
            else:
                op = " ".join((parts["op"] or parts["post_op"]).lower().split())
                bounds = {COMPARISON_OPERATORS[op]: _area_sqft(parts["number"] or parts["post_number"], unit)}
            add_range(match, "area_sq_feet", bounds)

    for pattern in (MARKET_RANGE, MARKET_COMPARISON):
        for match in pattern.finditer(query):
            parts = match.groupdict()
            if not any(value for key, value in parts.items()
                       if key == "market_label" or "currency" in key or "scale" in key):
                continue
            if pattern is MARKET_RANGE:
                lower_scale = parts["lower_scale"] or (None if parts["currency"] else parts["upper_scale"])
                bounds = {"gte": _market_amount(parts["lower"], lower_scale),
                          "lte": _market_amount(parts["upper"], parts["upper_scale"])}
            else:
                op = " ".join((parts["op"] or parts["post_op"]).lower().split())
                bounds = {COMPARISON_OPERATORS[op]: _market_amount(
                    parts["number"] or parts["post_number"], parts["scale"] or parts["post_scale"]
                )}
            add_range(match, "market_value", bounds)

    for start, end in sorted(spans, reverse=True):
        query = query[:start] + " " + query[end:]
    if clauses:
        query = re.sub(r"^[\s,]*(?:and\b[\s,]*)+|(?:\band[\s,.]*)+$", "", query, flags=re.I)
        if not (set(words(query)) - FILLER - {"me", "please", "all", "list"}):
            return "", clauses
    return query.strip(" ,"), clauses


def evidence(query: str, source: dict, matches: dict[str, tuple[str, ...]], *,
             fuzzy: bool = False, fuzzy_place: str | None = None,
             query_tokens: list[str] | None = None, candidate_places: set[str] | None = None):
    tokens = words(query) if query_tokens is None else query_tokens
    meaningful = set(tokens) - FILLER
    source_tokens = words(" ".join(str(source.get(field, "")) for field in (
        "property_description", "property_description_native", "search_text", "property_category",
        *PERSON_BUILDING_FIELDS, *PLACE_NAME_FIELDS, *PLACE_ALIAS_FIELDS, "bedrooms",
        # Identifier fields: an exact ID hit is evidence even if the ID is not in prose text.
        "project_reg_id", "serials", "doc_no", "survey_no", "pincode", "certificate_id", "project_id_num",
    )))
    source_words = set(source_tokens)
    covered = meaningful & source_words
    source_text = f" {' '.join(source_tokens)} " if matches else ""
    query_text = f" {' '.join(tokens)} " if matches else ""
    for label, alternatives in matches.items():
        found = any(_alias_phrase(alias) in source_text for alias in alternatives)
        if label.endswith(" BHK") and source.get("bedrooms") == int(label.split()[0]):
            found = True
        if found:
            for alias in alternatives:
                if _alias_phrase(alias) in query_text:
                    covered.update(meaningful.intersection(_phrase_tokens(alias)))
    if candidate_places is None and (fuzzy or fuzzy_place):
        candidate_places = set(place_words(source))
    if fuzzy and meaningful - covered:
        fuzzy_words = set(candidate_places or ())
        fuzzy_words.update(words(" ".join(str(source.get(field, "")) for field in PERSON_BUILDING_FIELDS)))
        for token in meaningful - covered:
            if token.isalpha() and len(token) >= 4 and any(
                word.isalpha() and _within_edits(token, word, 1 if len(token) < 10 else 2)
                for word in fuzzy_words
            ):
                covered.add(token)
    if fuzzy_place and fuzzy_place in meaningful - covered:
        if any(_within_edits(fuzzy_place, word, 1) for word in candidate_places or () if word.isalpha()):
            covered.add(fuzzy_place)

    unmatched = meaningful - covered
    specified = meaningful - BROAD
    # Specific (non-generic) tokens are the evidence that matters: if every specified
    # token is covered, missing generic category words don't block the hit. The older
    # >=2-specified + 75% rule remains as an alternative path.
    strong = bool(meaningful and (not unmatched or (
        len(covered & specified) >= 2 and len(covered) / len(meaningful) >= 0.75
    ) or (
        bool(specified) and len(covered & specified) >= 1 and not (specified - covered)
    )))
    return strong, len(covered & specified), len(unmatched)
