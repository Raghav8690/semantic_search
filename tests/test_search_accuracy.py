import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, call, patch

import numpy as np

from backend.query_intent import concepts, evidence, explicit_identifier, extract_constraints
from backend.search_service import PROFILES, SearchService, SearchUnavailable, detect_exact
from pipeline.index_maharashtra import verify_passage_input
from pipeline.index_pilot import INDEX_BODY, load_embedding_bundle
from pipeline.preprocess_maharashtra import build_doc, embedding_line
from pipeline.search_document import build_search_document, embedding_row


def hit(doc_id, score=None, **fields):
    return {"_id": doc_id, "_source": fields, "_score": score}


class SearchAccuracyTests(unittest.TestCase):
    def setUp(self):
        default_scope = patch("backend.search_service.DEFAULT_SCOPE", "rv")
        default_scope.start()
        self.addCleanup(default_scope.stop)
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

    def test_auto_corrects_place_suffix_only_with_location_evidence(self):
        relevant = hit("relevant", property_description="A flat", district_name="Pune")
        description_only = hit("description", property_description="A flat near Pune", district_name="Nashik")
        self.responses([description_only, relevant], [])

        result = self.service.search("flat in Puen")

        self.assertEqual([h["_id"] for h in result["hits"]], ["relevant"])
        body = self.service.client.search.call_args_list[0].kwargs["body"]
        place_matches = [
            clause["multi_match"] for clause in body["query"]["bool"]["should"]
            if clause.get("multi_match", {}).get("fuzziness") == 1
        ]
        self.assertEqual(len(place_matches), 1)
        self.assertEqual(place_matches[0]["query"], "puen")
        self.assertIn("district_name.text", place_matches[0]["fields"])

    def test_auto_prefers_exact_place_suffix_when_available(self):
        exact = hit("exact", property_description="A flat", district_name="Pune")
        similar = hit("similar", property_description="A flat", village="Pure")
        self.responses([similar, exact], [])

        result = self.service.search("flat in Pune")

        self.assertEqual([h["_id"] for h in result["hits"]], ["exact"])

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

    def test_typed_identifier_remains_exact_with_year_range(self):
        self.responses([hit("match")])
        result = self.service.search("flat 305 and registered between 2018 and 2021")
        query = self.service.client.search.call_args.kwargs["body"]["query"]["bool"]
        self.assertEqual(result["effective_route"], "exact:structured_identifier")
        self.assertEqual(query["should"][0]["term"]["flat_numbers"]["value"], "305")
        self.assertIn({"terms": {"year": ["2018", "2019", "2020", "2021"]}}, query["filter"])
        self.service.embedder.embed.assert_not_called()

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
        self.assertIn({"range": {"market_value": {"lt": 5_000_000, "gt": 0}}}, filters)
        self.assertIn({"term": {"year": "2022"}}, filters)
        self.assertEqual(extract_constraints("flat carpet area over 500 sq ft")[1], [])

    def test_inclusive_query_ranges_and_selected_filters_apply_to_both_branches(self):
        self.responses([], [])
        self.service.search(
            "flat market value between 40 and 60 lakh, registered between 2020 and 2023",
            filters={"max_market_value": 5_500_000},
        )
        lexical, vector = [call.kwargs["body"] for call in self.service.client.search.call_args_list]
        clauses = lexical["query"]["bool"]["filter"]
        self.assertEqual(clauses, vector["knn"]["filter"]["bool"]["filter"])
        self.assertIn({"range": {"market_value": {"gte": 4_000_000, "lte": 6_000_000}}}, clauses)
        self.assertIn({"range": {"market_value": {"lte": 5_500_000}}}, clauses)
        self.assertIn({"terms": {"year": ["2020", "2021", "2022", "2023"]}}, clauses)
        self.assertEqual(lexical["query"]["bool"]["should"][0]["multi_match"]["query"], "flat")

    def test_range_only_search_does_not_require_embeddings(self):
        self.responses([hit("range-match")])
        result = self.service.search("show me properties with area between 500 and 900 sq ft")
        self.assertEqual(result["effective_route"], "auto:structured_filters")
        self.assertEqual([item["_id"] for item in result["hits"]], ["range-match"])
        query = self.service.client.search.call_args.kwargs["body"]["query"]["bool"]
        self.assertEqual(query, {"filter": [{"range": {"area_sq_feet": {"gte": 500, "lte": 900}}}]})
        self.service.embedder.embed.assert_not_called()

    def test_mixed_market_value_units_compare_normalized_amounts(self):
        self.assertEqual(
            extract_constraints("market value between 90 lakh and 1.2 crore"),
            ("", [{"range": {"market_value": {"gte": 9_000_000, "lte": 12_000_000}}}]),
        )

    def test_bare_and_labeled_constraints_keep_their_units(self):
        self.assertEqual(extract_constraints("market value between 40 and 60 thousand"),
                         ("", [{"range": {"market_value": {"gte": 40_000, "lte": 60_000}}}]))
        self.assertEqual(extract_constraints("under 2 million"),
                         ("", [{"range": {"market_value": {"lt": 2_000_000, "gt": 0}}}]))
        self.assertEqual(extract_constraints("flat under 50 lakh"),
                         ("flat", [{"range": {"market_value": {"lt": 5_000_000, "gt": 0}}}]))
        self.assertEqual(extract_constraints("900 sqft se kam"),
                         ("", [{"range": {"area_sq_feet": {"lt": 900}}}]))
        self.assertEqual(extract_constraints("within 500 to 850 square feet"),
                         ("", [{"range": {"area_sq_feet": {"gte": 500, "lte": 850}}}]))
        _, clauses = extract_constraints("area under 100 sqm")
        self.assertAlmostEqual(clauses[0]["range"]["area_sq_feet"]["lt"], 1076.39)
        _, clauses = extract_constraints("area between 500 and 900 square meters")
        self.assertAlmostEqual(clauses[0]["range"]["area_sq_feet"]["lte"], 9687.51)

    def test_negation_keeps_full_place_and_excludes_amenities_separately(self):
        text, clauses = extract_constraints("projects except Navi Mumbai")
        self.assertEqual(text, "")
        places = clauses[0]["bool"]["must_not"][0]["bool"]["should"]
        self.assertIn({"term": {"city": {"value": "navi mumbai", "case_insensitive": True}}}, places)
        self.assertFalse(any("wildcard" in clause for clause in places))
        text, clauses = extract_constraints("flat without swimming pool in Pune")
        self.assertEqual(text.split(), ["flat", "in", "Pune"])
        amenities = clauses[0]["bool"]["must_not"][0]["bool"]["should"]
        self.assertIn({"match_phrase": {"search_text": "swimming pool"}}, amenities)
        self.assertFalse(any("city" in clause.get("term", {}) for clause in amenities))

    def test_ambiguous_or_invalid_ranges_do_not_become_filters(self):
        for query in (
            "flat under 40 lakh or market value between 80 and 90 lakh",
            "flat not registered between 2020 and 2023",
            "market value between 60 and 40 lakh",
            "between 400 and 800",
            "carpet area between 500 and 900 sq ft",
            "carpet area under 500 sq ft",
        ):
            with self.subTest(query=query):
                self.assertEqual(extract_constraints(query), (query, []))

    def test_auto_corrects_property_typos_without_admitting_generic_hits(self):
        for typo, amenity in (("parkng", "parking"), ("praking", "parking"), ("balcnoy", "balcony")):
            with self.subTest(typo=typo):
                query = f"flat with {typo}"
                relevant = hit("match", property_description=f"Flat with {amenity}")
                unrelated = hit("generic", 0.99, property_description="Flat for sale")
                self.responses([unrelated, relevant], [unrelated])
                result = self.service.search(query)
                self.assertEqual(result["query"], query)
                self.assertEqual([item["_id"] for item in result["hits"]], ["match"])
                lexical = self.service.client.search.call_args_list[-2].kwargs["body"]["query"]["bool"]
                self.assertTrue(any(
                    clause.get("multi_match", {}).get("query") == amenity
                    for group in lexical["should"]
                    for clause in group.get("dis_max", {}).get("queries", [])
                ))

    def test_auto_accepts_short_place_transposition_with_lexical_evidence(self):
        self.responses([hit("match", district_name="Pune")])
        result = self.service.search("Puen")
        self.assertEqual([item["_id"] for item in result["hits"]], ["match"])
        self.service.embedder.embed.assert_not_called()

    def test_auto_preserves_exact_name_that_resembles_a_property_typo(self):
        self.responses([hit("person", buyer_name_text="Parkign")])
        result = self.service.search("Parkign")
        self.assertEqual([item["_id"] for item in result["hits"]], ["person"])
        self.service.embedder.embed.assert_not_called()

    def test_manual_modes_keep_literal_query(self):
        query = "flat with parkng market value between 40 and 60 lakh"
        for mode, response_count in (("keyword", 1), ("hybrid", 2)):
            with self.subTest(mode=mode):
                self.service.client.search.reset_mock()
                self.responses(*([[]] * response_count))
                self.service.search(query, mode=mode)
                request = self.service.client.search.call_args_list[0].kwargs["body"]["query"]["bool"]
                self.assertEqual(request["should"][0]["multi_match"]["query"], query)
                self.assertEqual(request["filter"], [])
        self.service.embedder.embed.assert_called_once_with(query)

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

    def test_rera_filters_use_profile_fields_in_both_retrieval_branches(self):
        self.responses([], [])
        self.service.search(
            "residential with parking and registered between 2018 and 2019",
            filters={"district_name": ["Pune"], "min_market_value": 10_000_000},
            index_scope="maharashtra",
        )
        lexical, vector = [request.kwargs["body"] for request in self.service.client.search.call_args_list]
        clauses = lexical["query"]["bool"]["filter"]
        self.assertEqual(clauses, vector["knn"]["filter"]["bool"]["filter"])
        self.assertIn({"range": {"estimated_project_cost": {"gte": 10_000_000}}}, clauses)
        self.assertIn({"range": {"approved_date": {"gte": "2018-01-01", "lte": "2019-12-31"}}}, clauses)
        self.assertIn({"terms": {"project_type": ["Residential / Group Housing"]}}, clauses)
        self.assertIn({"bool": {"should": [{"term": {"district": {"value": "Pune",
                         "boost": 1, "case_insensitive": True}}}], "minimum_should_match": 1}}, clauses)

    def test_negated_project_status_uses_must_not(self):
        self.responses([])
        result = self.service.search("not completed projects", index_scope="maharashtra")
        body = self.service.client.search.call_args.kwargs["body"]
        self.assertEqual(result["effective_route"], "auto:structured_filters")
        self.assertEqual(body["query"]["bool"]["filter"],
                         [{"bool": {"must_not": [{"terms": {"project_status": ["Completed"]}}]}}])

    def test_rera_registration_and_certificate_route_to_rera_only(self):
        for identifier, field in (("P52100016677", "project_reg_id"),
                                  ("58161f82-fe53-4320-a154-7ce4157787ef", "certificate_id")):
            with self.subTest(identifier=identifier):
                self.responses([hit("match")])
                self.service.client.search.reset_mock()
                result = self.service.search(identifier, index_scope="both")
                request = self.service.client.search.call_args.kwargs
                self.assertEqual(request["index"], PROFILES["maharashtra"])
                self.assertIn(field, request["body"]["query"]["bool"]["should"][0]["term"])
                self.service.client.search.assert_called_once()
                self.assertEqual(result["hits"][0]["source_index"], "maharashtra")
        self.service.embedder.embed.assert_not_called()

    def test_numeric_identifiers_reach_profile_specific_lookups(self):
        self.responses([hit("rv-survey")])
        result = self.service.search("71", index_scope="rv")
        self.assertEqual(result["effective_route"], "exact:number")
        self.responses([hit("rera-project")])
        result = self.service.search("21008", index_scope="maharashtra")
        should = self.service.client.search.call_args.kwargs["body"]["query"]["bool"]["should"]
        self.assertIn({"term": {"project_id_num": {"value": 21008, "boost": 10}}}, should)

    def test_semantic_with_elevator_keeps_knn_only_and_filters_for_lift_evidence(self):
        self.responses([hit("match", property_description="Lift to all floors")])
        result = self.service.search("apartment with elevator access", mode="semantic", index_scope="rv")
        filters = self.service.client.search.call_args.kwargs["body"]["knn"]["filter"]["bool"]["filter"]
        self.assertIn({"match_phrase": {"property_description": "lift"}}, filters[0]["bool"]["should"])
        self.assertEqual(result["effective_route"], "semantic")
        self.service.client.search.assert_called_once()

    def test_exact_building_name_survives_candidate_address_tokens(self):
        self.responses([hit("other", district_name="Block No 1"),
                        hit("building", building_name="BLOCK NO 1")])
        result = self.service.search("BLOCK NO 1", index_scope="rv")
        self.assertIn("building", [item["_id"] for item in result["hits"]])

    def test_semantic_both_uses_lexical_only_when_neither_index_has_vectors(self):
        def search(**request):
            if "knn" in request["body"]:
                return {"hits": {"hits": [] if request["index"] == PROFILES["rv"]
                                 else [hit("semantic-result", 0.9)]}}
            self.fail("Lexical ran despite a vector result in the other index")
        self.service.client.search.side_effect = search
        result = self.service.search("parking", mode="semantic", index_scope="both")
        self.assertEqual([item["_id"] for item in result["hits"]], ["semantic-result"])

    def test_search_rejects_out_of_scope_targets_before_any_request(self):
        with self.assertRaises(ValueError):
            self.service.search("parking", index_scope="*")
        with self.assertRaises(ValueError):
            self.service._search_index({}, "_all")
        self.service.client.search.assert_not_called()

    def test_rera_search_redacts_legacy_result_text_but_preserves_ids(self):
        certificate = "58161f82-fe53-4320-a154-7ce4157787ef"
        self.responses([hit("project", project_address="Desk +91 98765 43210 abcde1234f",
                            certificate_id=certificate)])
        result = self.service.search(certificate, index_scope="maharashtra")
        source = result["hits"][0]["_source"]
        self.assertEqual(source["project_address"], "Desk")
        self.assertEqual(source["certificate_id"], certificate)

    def test_health_reads_only_both_allowed_indexes_without_ping(self):
        self.service.client.count.return_value = {"count": 200_034}
        self.assertEqual(self.service.health()["doc_count"], 200_034)
        self.assertEqual(self.service.client.count.call_args_list,
                         [call(index=index) for index in PROFILES.values()])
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

    def test_rera_preprocessing_scrubs_contact_identifiers_with_missing_nested_fields(self):
        doc = build_doc({"project_address": "Desk +91 98765 43210 abcde1234f",
                         "pincode": "411018", "project_reg_id": "P52100016677"})
        self.assertEqual(doc["project_address"], "Desk")
        self.assertNotIn("abcde1234f", doc["search_text"])
        self.assertNotIn("98765", doc["search_text"])
        self.assertEqual(doc["project_reg_id"], "P52100016677")
        self.assertEqual(doc["pincode"], "411018")

    def test_rera_bundle_provenance_checks_passages_before_ingest(self):
        row = {"_id": "42", "search_text": "Clean passage", "project_name": "Project"}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "docs.jsonl"
            path.write_text(json.dumps(row) + "\n")
            metadata = {"schema_version": 1, "model": "intfloat/multilingual-e5-base",
                        "input_sha256": hashlib.sha256(embedding_line(row)).hexdigest()}
            verify_passage_input(path, metadata, ["42"])
            row["search_text"] = "Different passage"
            path.write_text(json.dumps(row) + "\n")
            with self.assertRaisesRegex(ValueError, "does not match"):
                verify_passage_input(path, metadata, ["42"])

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
