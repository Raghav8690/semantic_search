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
# Accept standard and Indian digit grouping. Treat an unqualified first amount
# as using the trailing scale, as in "between 20 and 50 lakh".
# Comparisons include generic Hinglish forms (se kam / zyada / upar / neeche).
COMPARISON = r"under|below|over|above|at most|at least|se\s+kam|se\s+zyada|kam|zyada|neeche|upar"
NUMBER = r"(?:\d{1,3}(?:,\d{3})+|\d{1,2}(?:,\d{2})+,\d{3}|\d+)(?:\.\d+)?"
CURRENCY = r"(?:₹\s*|rs\.?\s*|inr\s+)?"
SCALE = r"crores?|lakhs?|lacs?"
SQ_FT = r"(?:sq\.?\s*ft\.?|square\s+feet|sq\.?\s*m\.?(?:eter|etres?)?|square\s+met(?:er|re)s?)"
# Bare forms: the unit/scale itself identifies the field, so no label word is required
# ("under 1000 sqft", "over 2 crore", "50 lakh se kam"). Unlabeled bare numbers never match.
SQUARE_FEET_BARE = re.compile(rf"\b({COMPARISON})\s+({NUMBER})\s*({SQ_FT})(?!\w)", re.I)
MARKET_BARE = re.compile(
    rf"\b({COMPARISON})\s+({CURRENCY})({NUMBER})\s*({SCALE}|k|thousand|million)s?\b", re.I,
)
# Hinglish postfix comparatives: "1000 sqft se kam", "50 lakh se zyada" (operator after value).
AREA_POSTFIX = re.compile(rf"\b({NUMBER})\s*({SQ_FT})\s+(se\s+kam|se\s+zyada|se\s+neeche|se\s+upar|kam|zyada)\b", re.I)
MARKET_POSTFIX = re.compile(rf"\b({NUMBER})\s*({SCALE}|k|thousand|million)s?\s+(se\s+kam|se\s+zyada|kam|zyada)\b", re.I)
MARKET_BARE_BETWEEN = re.compile(
    rf"\bbetween\s+{CURRENCY}({NUMBER})(?:\s*({SCALE}))?\s+and\s+{CURRENCY}({NUMBER})(?:\s*({SCALE}))?"
    rf"(?!\w|,\s*\d|\.\d|\s*[%$€£])", re.I,
)
MARKET_END = (
    rf"(?!\w|,\s*\d|\.\d|\s*(?:,\s*)?(?:{SCALE}|lkh|cr|k|thousand|million|billion|"
    rf"usd|eur|dollars?|{SQ_FT})\b|\s*[%$€£])"
)
MARKET_VALUE = re.compile(
    rf"\bmarket value\s+({COMPARISON})\s+{CURRENCY}({NUMBER})(?:\s*({SCALE}))?{MARKET_END}", re.I,
)
MARKET_VALUE_BETWEEN = re.compile(
    rf"\bmarket value\s+between\s+{CURRENCY}({NUMBER})(?:\s*({SCALE}))?"
    rf"\s+and\s+{CURRENCY}({NUMBER})(?:\s*({SCALE}))?{MARKET_END}", re.I,
)
SQUARE_FEET = re.compile(
    rf"\b(?:total )?area\s+({COMPARISON})\s+({NUMBER})\s*{SQ_FT}(?!\w)", re.I,
)
AREA_BETWEEN = re.compile(
    rf"\b(?:total )?area\s+between\s+({NUMBER})(?:\s*{SQ_FT})?"
    rf"\s+and\s+({NUMBER})\s*({SQ_FT})(?!\w)",
    re.I,
)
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
        out.extend(_split_locative(tok))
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
        value *= 10_000_000 if scale.lower().startswith("crore") else 100_000
    return value


# Generic place-negation triggers across English, Hinglish, Marathi-latin and Devanagari.
# The place phrase that follows becomes a must_not filter; the phrase is then removed
# from the searchable text so evidence/concepts don't penalize its tokens.
NEGATION_TRIGGERS = (
    ("except",), ("excluding",), ("exclude",), ("other", "than"),
    ("not", "in"), ("not", "from"), ("without",),
    ("ke", "alawa"), ("ko", "chhodkar"), ("chhod", "ke"), ("bina",),
    ("shivay",), ("vyatirikt",),
    ("शिवाय",), ("व्यतिरिक्त",), ("सोडून",), ("वगळता",),
)
_PLACE_STOP = {"and", "or", "aur", "या", "किंवा", ",", "plus", "with"}
_PLACE_SUFFIX_WORDS = {"city", "town", "district", "taluka", "village", "शहर", "गाव"}


def _extract_negation(query: str) -> tuple[str, list[dict]]:
    tokens = words(query)
    clauses: list[dict] = []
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
            if n == 1:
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
        while not place and j < len(tokens) and len(place) < 3 and tokens[j] not in _PLACE_STOP:
            place.append(tokens[j])
            j += 1
        while len(place) > 1 and place[-1] in _PLACE_SUFFIX_WORDS:
            place.pop()
        if not place:
            break
        variants = list(dict.fromkeys([" ".join(place), *place]))
        shoulds: list[dict] = []
        for field in PLACE_NAME_FIELDS:
            for v in variants:
                shoulds.append({"term": {field: {"value": v, "case_insensitive": True}}})
        for field in PLACE_ALIAS_FIELDS:
            for t in place:
                shoulds.append({"wildcard": {field: f"*{t.lower()}*"}})
        clauses.append({"bool": {"must_not": [{"bool": {"should": shoulds, "minimum_should_match": 1}}]}})
        tokens = tokens[:i] + tokens[j:]
    if not clauses:
        return query, clauses  # untouched: never rewrite non-negation queries (serials etc.)
    return " ".join(tokens), clauses


def extract_constraints(query: str) -> tuple[str, list[dict]]:
    """Extract structured constraints: place negation, labeled ranges, and bare
    unit/scale ranges (sqft, lakh/crore) whose unit identifies the field."""
    query, clauses = _extract_negation(query)
    tokens = set(words(query))
    if (NEGATION | {"or", "किंवा", "या"}).intersection(tokens):
        return query, clauses
    operators = {"under": "lt", "below": "lt", "over": "gt", "above": "gt",
                 "at most": "lte", "at least": "gte",
                 "se kam": "lte", "kam": "lte", "neeche": "lte", "se neeche": "lte",
                 "se zyada": "gte", "zyada": "gte", "upar": "gte", "se upar": "gte"}

    def remove(pattern: re.Pattern, between: re.Pattern, field: str) -> None:
        nonlocal query
        matches = [*pattern.finditer(query), *between.finditer(query)]
        if len(matches) != 1:
            return
        match = matches[0]
        if field == "area_sq_feet":
            if not match[0].lower().startswith("total ") and tokens.intersection({
                "carpet", "builtup", "built", "plot", "usable", "saleable", "super",
            }):
                return
        if match.re is between:
            if field == "year":
                lower, upper = int(match[1]), int(match[2])
                if lower > upper:
                    return
                clause = {"terms": {"year": [str(year) for year in range(lower, upper + 1)]}}
            else:
                if field == "market_value":
                    lower = _market_amount(match[1], match[2] or match[4])
                    upper = _market_amount(match[3], match[4])
                else:
                    lower = float(match[1].replace(",", ""))
                    upper = float(match[2].replace(",", ""))
                    if field == "area_sq_feet" and len(match.groups()) >= 3 and match[3]:
                        unit = match[3].lower()
                        if "ft" not in unit and "feet" not in unit:
                            # trailing sqm unit governs both numbers -> convert to sq ft
                            lower *= 10.7639
                            upper *= 10.7639
                if not 0 < lower <= upper < 1e15:
                    return
                clause = {"range": {field: {"gte": lower, "lte": upper}}}
        elif field == "year":
            clause = {"term": {"year": str(int(match[1]))}}
        else:
            op = operators[match[1].lower()]
            value = _market_amount(match[2], match[3] if field == "market_value" else None)
            if not 0 < value < 1e15:
                return
            clause = {"range": {field: {op: value}}}
        clauses.append(clause)
        query = query[:match.start()] + " " + query[match.end():]

    def bare_area() -> None:
        nonlocal query
        for _ in range(2):  # allow e.g. "over 500 and under 1000 sqft"
            m = SQUARE_FEET_BARE.search(query)
            postfix = False
            if not m:
                m = AREA_POSTFIX.search(query)
                postfix = bool(m)
            if not m:
                return
            if postfix:
                value = float(m[1].replace(",", ""))
                unit = m[2].lower()
                op = operators[re.sub(r"\s+", " ", m[3].lower())]
            else:
                op = operators[re.sub(r"\s+", " ", m[1].lower())]
                value = float(m[2].replace(",", ""))
                unit = m[3].lower()
            if "ft" not in unit and "feet" not in unit:  # square-metre unit -> convert to sq ft
                value *= 10.7639
            if not 0 < value < 1e12:
                return
            clauses.append({"range": {"area_sq_feet": {op: value}}})
            query = query[:m.start()] + " " + query[m.end():]

    def bare_market() -> None:
        nonlocal query
        for _ in range(2):  # allow e.g. "over 10 lakh and under 50 lakh"
            mb = MARKET_BARE_BETWEEN.search(query)
            if mb:
                lower = _market_amount(mb[1], mb[2] or mb[4])
                upper = _market_amount(mb[3], mb[4])
                if 0 < lower <= upper < 1e15:
                    clauses.append({"range": {"market_value": {"gte": lower, "lte": upper}}})
                    query = query[:mb.start()] + " " + query[mb.end():]
                    continue
                return
            m = MARKET_BARE.search(query)
            postfix = False
            if not m:
                m = MARKET_POSTFIX.search(query)
                postfix = bool(m)
            if not m:
                return
            if postfix:
                op = operators[re.sub(r"\s+", " ", m[3].lower())]
                value = _market_amount(m[1], m[2])
            else:
                op = operators[re.sub(r"\s+", " ", m[1].lower())]
                value = _market_amount(m[3], m[4])
            if not 0 < value < 1e15:
                return
            clauses.append({"range": {"market_value": {op: value}}})
            query = query[:m.start()] + " " + query[m.end():]

    remove(MARKET_VALUE, MARKET_VALUE_BETWEEN, "market_value")
    remove(SQUARE_FEET, AREA_BETWEEN, "area_sq_feet")
    remove(REGISTERED_YEAR, YEAR_BETWEEN, "year")
    bare_area()
    bare_market()
    if clauses:
        query = re.sub(r"^[\s,]*(?:and\b[\s,]*)+|(?:\band[\s,.]*)+$", "", query, flags=re.I)
        if not (set(words(query)) - FILLER - {"me", "please", "all", "list"}):
            return "", clauses
    return query.strip(" ,"), clauses


def evidence(query: str, source: dict, matches: dict[str, tuple[str, ...]], *,
             fuzzy: bool = False, fuzzy_place: str | None = None):
    tokens = words(query)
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
    if fuzzy and meaningful - covered:
        fuzzy_words = set(place_words(source))
        fuzzy_words.update(words(" ".join(str(source.get(field, "")) for field in PERSON_BUILDING_FIELDS)))
        for token in meaningful - covered:
            if token.isalpha() and len(token) >= 4 and any(
                word.isalpha() and _within_edits(token, word, 1 if len(token) < 10 else 2)
                for word in fuzzy_words
            ):
                covered.add(token)
    if fuzzy_place and fuzzy_place in meaningful - covered:
        if any(_within_edits(fuzzy_place, word, 1) for word in place_words(source) if word.isalpha()):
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
