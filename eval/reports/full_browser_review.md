# Full-data browser search review

The completed Auto run on the approved 200,034-document index produced **57 correct results out of 66 queries (86.4%)**, with seven misses and two cases needing review. All 66 requests completed without API errors or degraded responses.

Exact IDs and serials had to match at rank one. Name, building, location, and survey queries needed an attribute match in the first ten. Property queries needed at least one result whose description supported the requested feature and property type. Explicit constraints were checked against the returned records. No-match controls had to return an empty page.

| Class | Correct | Missed | Needs review | Total |
|---|---:|---:|---:|---:|
| IDs, names, buildings, places and survey or pincode lookups | 22 | 0 | 0 | 22 |
| Multilingual property searches and district filters | 22 | 5 | 1 | 28 |
| Property details | 6 | 1 | 0 | 7 |
| Value, year and area constraints | 1 | 1 | 1 | 3 |
| No-match controls | 6 | 0 | 0 | 6 |

## Misses and cases needing review

- Query 35, “agricultural land with a water source for crops”. Both narratives describe agricultural land and water rights. Their indexed categories are row house and chawl room.
- Query 38, “agricultural land with a water source for crops in Jalgaon”. The sole record explicitly says the land has no water source and the nearby well carries no access right.
- Query 41, “सड़क के पास की खेती की जमीन”. The only result was categorized as a flat and did not establish farmland near a road.
- Query 42, “farmland near a road in Ahilyanagar”. The records matched the district and farmland category. Their descriptions did not establish road proximity.
- Query 48, “रस्त्याची सोय असलेला भूखंड”. The results showed road evidence for a row house and agricultural land. Neither was a clear land-plot match.
- Query 49, “सड़क की सुविधा वाला जमीन का प्लॉट”. The sole result described a bungalow property and did not establish road access.
- Query 52, “property with a water tank”. The hits describe planned construction, land donated for a public tank, or a nearby tank.
- Query 58, “flat market value under 50 lakh”. All stored amounts are below ₹50 lakh, but the page includes non-flats and a flat with a stored value of zero.
- Query 59, “flat registered in 2022”. All results were registered in 2022, but no returned record was confirmed as a flat.

Result IDs were resolved against the local transaction export. This is a review of the returned pages, so the score measures whether the UI returned a defensible result for each query. It does not estimate recall across all properties in the index. [Query suite](../suites/full_browser_queries.json)
