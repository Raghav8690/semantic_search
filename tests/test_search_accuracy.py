import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from backend.query_intent import concepts, evidence, explicit_identifier, extract_constraints
from backend.search_service import SearchService, SearchUnavailable, detect_exact
from pipeline.index_pilot import INDEX_BODY, load_embedding_bundle
from pipeline.search_document import build_search_document, embedding_row


def hit(doc_id, score=None, **fields):
    return {"_id": doc_id, "_source": fields, "_score": score}


class SearchAccuracyTests(unittest.TestCase):
    def setUp(self):
        self.service = SearchService.__new__(SearchService)
        self.service._source_excludes = {"excludes": ["combined_vector"]}
        self.service.client = Mock()
        self.service.embedder = Mock()
        self.service.embedder.embed.return_value = [1.0]

    def responses(self, *lists):
        self.service.client.search.side_effect = [{"hits": {"hits": hits}} for hits in lists]

    def test_parking_survives_gate_and_user_filters_apply_to_both_branches(self):
        relevant = hit("parking", property_description="One reserved parking space.")
        self.responses([relevant], [hit("unrelated", 0.95, property_description="Two flats for sale")])
        result = self.service.search("property with parking", filters={"district_name": ["Pune"]})
        self.assertEqual([h["_id"] for h in result["hits"]], ["parking"])
        lexical, vector = [c.kwargs["body"] for c in self.service.client.search.call_args_list]
        self.assertEqual(lexical["query"]["bool"]["filter"], vector["knn"]["filter"]["bool"]["filter"])

    def test_nonsense_with_generic_category_stays_empty(self):
        candidate = hit("plot", 0.94, property_description="Plot for sale")
        self.responses([candidate], [candidate])
        result = self.service.search("zzzzqq plot sale asdfgh")
        self.assertEqual(result["hits"], [])
        self.assertTrue(result["effective_route"].endswith("quality_gate:empty"))

    def test_name_containing_language_hint_stays_lexical(self):
        self.responses([hit("person", buyer_name_text="Dinesh Patil")])
        result = self.service.search("Dinesh Patil")
        self.assertEqual(result["effective_route"], "auto:lexical")
        self.assertEqual(len(result["hits"]), 1)
        self.service.embedder.embed.assert_not_called()

    def test_typed_identifier_preserves_short_number_and_place_filter(self):
        self.assertEqual(explicit_identifier("गट क्र. ७ in Pune"),
                         (("gat_numbers",), "7", "Pune"))
        self.responses([hit("matched")])
        result = self.service.search("गट क्र. ७ in Pune", filters={"year": ["2024"]})
        query = self.service.client.search.call_args.kwargs["body"]["query"]["bool"]
        self.assertEqual(query["should"][0]["term"]["gat_numbers"]["value"], "7")
        self.assertEqual(query["filter"][0], {"terms": {"year": ["2024"]}})
        self.assertEqual(result["effective_route"], "exact:structured_identifier")

    def test_number_compares_exact_fields_before_id_prefix(self):
        self.assertEqual(detect_exact("12345678")[2], "number")
        self.assertEqual(detect_exact("234/2024")[2], "serial")
        self.responses([hit("matched")])
        self.service.search("12345678")
        clauses = self.service.client.search.call_args.kwargs["body"]["query"]["bool"]["should"]
        self.assertTrue(any("doc_no" in clause.get("term", {}) for clause in clauses))
        self.assertEqual(clauses[-1]["prefix"]["id"]["boost"], 0.1)

    def test_multilingual_expansion_uses_whole_phrases(self):
        query = "दोन बेडरूमचा फ्लॅट"
        fields = {"property_description": "Apartment with 2 BHK"}
        self.assertTrue(evidence(query, fields, concepts(query))[0])
        self.assertFalse(concepts("without parking"))

    def test_explicit_market_value_and_year_constrain_both_branches(self):
        self.responses([], [])
        self.service.search("flat market value under 50 lakh registered in 2022",
                            filters={"max_market_value": 6_000_000})
        lexical, vector = [c.kwargs["body"] for c in self.service.client.search.call_args_list]
        filters = lexical["query"]["bool"]["filter"]
        self.assertEqual(filters, vector["knn"]["filter"]["bool"]["filter"])
        self.assertIn({"range": {"market_value": {"lt": 5_000_000}}}, filters)
        self.assertIn({"term": {"year": "2022"}}, filters)
        self.assertEqual(extract_constraints("flat under 50 lakh")[1], [])
        self.assertEqual(extract_constraints("market value under 50 thousand")[1], [])
        self.assertEqual(extract_constraints("flat carpet area over 500 sq ft")[1], [])

    def test_hybrid_does_not_compute_unused_aggregations(self):
        self.responses([], [])
        self.service.search("flat with parking", facets=True)
        lexical, vector = [call.kwargs["body"] for call in self.service.client.search.call_args_list]
        self.assertNotIn("aggs", lexical)
        self.assertNotIn("aggs", vector)
        self.assertTrue(all(body["track_total_hits"] is False for body in (lexical, vector)))

    def test_keyword_can_request_facets(self):
        self.responses([])
        self.service.search("Pune", mode="keyword", facets=True)
        self.assertIn("aggs", self.service.client.search.call_args.kwargs["body"])

    def test_partial_lexical_response_fails_and_skips_vector_search(self):
        self.service.client.search.return_value = {"timed_out": True, "hits": {"hits": []}}
        with self.assertRaises(SearchUnavailable):
            self.service.search("flat with parking")
        self.service.client.search.assert_called_once()
        self.assertEqual(self.service.client.search.call_args.kwargs["body"]["timeout"], "3s")
        self.service.embedder.embed.assert_not_called()

    def test_health_uses_one_count_and_no_ping(self):
        self.service.client.count.return_value = {"count": 200_034}
        self.assertEqual(self.service.health()["doc_count"], 200_034)
        self.service.client.count.assert_called_once()
        self.service.client.ping.assert_not_called()


class PassageTests(unittest.TestCase):
    def test_typed_fields_native_text_and_name_parsing_survive(self):
        doc = build_search_document({
            "buyer": {"latin": "Name: Sample Buyer Age: 45 Address: Lane 2",
                      "org": "नाव: नमुना व्यक्ती; वय: 45"},
            "village": "पुणे", "village_eng": "pune",
            "taluka": "NOT_FOUND", "rv_geo": {"taluka_id": 123},
            "geo_measurement": {
                "eng": "Other Information: Flat No. 010, a 2 BHK flat, reference ABCDE1234F.",
                "org": "मालमत्ता तपशील",
                "details": {"survey": {"all_survey_nos": ["001", "09/2"], "gat_no": "001"},
                            "building": {"wing": "C", "flat_no": "010"}},
            },
        })
        self.assertEqual(doc["village_aliases"],
                         ["pune", "पुणे"])
        self.assertEqual(doc["taluka"], "")
        self.assertEqual(doc["taluka_id"], 123)
        self.assertEqual(doc["buyer_names"], ["Sample Buyer"])
        self.assertIn("नमुना व्यक्ती", doc["buyer_name_aliases"])
        self.assertEqual(doc["survey_numbers"], ["001", "09/2"])
        self.assertEqual(doc["flat_numbers"], ["010"])
        self.assertEqual(doc["bedrooms"], 2)
        self.assertEqual(doc["property_description_native"], "मालमत्ता तपशील")
        self.assertNotIn("ABCDE1234F", doc["search_text"])
        self.assertNotIn("Other Information:", doc["search_text"])
        self.assertFalse(set(doc) - set(INDEX_BODY["mappings"]["properties"]))

    def test_negated_and_ambiguous_bedroom_counts_stay_unknown(self):
        for text in ("Not a 2 BHK unit", "1 BHK and 2 BHK units"):
            self.assertNotIn("bedrooms", build_search_document({"geo_measurement": {"eng": text}}))

    def test_embedding_bundle_binds_row_order_and_passage_content(self):
        rows = [("id", {"search_text": "a passage"})]
        digest = hashlib.sha256(embedding_row(0, rows[0][1])).hexdigest()
        meta = {"schema_version": 1, "model": "intfloat/multilingual-e5-base", "input_sha256": digest}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "vectors.npz"
            vectors = np.zeros((1, 768), dtype=np.float32)
            vectors[0, 0] = 1
            np.savez(path, row_ids=[0], vectors=vectors, metadata_json=json.dumps(meta))
            np.testing.assert_array_equal(load_embedding_bundle(path, rows), vectors)
            with self.assertRaises(ValueError):
                load_embedding_bundle(path, [("id", {"search_text": "different passage"})])


if __name__ == "__main__":
    unittest.main()
