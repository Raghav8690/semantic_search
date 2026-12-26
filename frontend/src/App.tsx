import { useEffect, useRef, useState } from "react";
import {
  AlertTriangle, ArrowRight, Building2, Calendar, ChevronLeft, ChevronRight, IndianRupee,
  MapPin, Pause, Play, Search, Sparkles, User, X, Zap,
} from "lucide-react";
import { getRefreshInterval, health, search, setRefreshInterval, type Hit, type IndexScope, type SearchFilters, type SearchResponse } from "./api";
import LiveSearchTest from "./LiveSearchTest";

const MODES = [
  { id: "auto", label: "Auto" },
  { id: "hybrid", label: "Hybrid" },
  { id: "semantic", label: "Semantic" },
  { id: "keyword", label: "Keyword" },
] as const;

const EXAMPLES = [
  "2120/2025",
  "samadhan kadu patil",
  "residential plot for sale in Yawal village",
  "2BHK flat in Dhule",
  "plot for sale in Jalgaon",
];

const PROPERTY_TYPES = ["Sale", "Mortgage", "Rental", "Gift Deed", "Conveyance", "Cancellation", "Other"];
const CATEGORIES = ["URBAN_FLAT", "PLOT_LAND", "ROW_HOUSE", "AGRI_LAND", "CHAWL_ROOM"];
const PROJECT_TYPES = ["Residential / Group Housing", "Commercial", "Plotted", "Mixed", "Others"];
const PROJECT_STATUSES = ["Active", "Completed", "Lapsed", "Revoked", "De-Registered", "Under Abeyance As Per Order"];
const PAGE = 10;

const inr = (v: unknown) =>
  typeof v === "number" ? "₹" + new Intl.NumberFormat("en-IN", { maximumFractionDigits: 0 }).format(v) : null;

export default function App() {
  const [q, setQ] = useState("");
  const [mode, setMode] = useState<string>("auto");
  const [scope, setScope] = useState<IndexScope>("both");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<SearchResponse | null>(null);
  const [facetOptions, setFacetOptions] = useState<SearchResponse["facets"]>();
  const searchInFlight = useRef(false);
  const [selected, setSelected] = useState<Hit | null>(null);
  const [docCount, setDocCount] = useState<number | null>(null);
  const [esOk, setEsOk] = useState<boolean | null>(null);
  const [rvHealth, setRvHealth] = useState<{ index: string; doc_count: number | null }>();
  const [refreshEnabled, setRefreshEnabled] = useState<boolean | null>(null);
  const [refreshBusy, setRefreshBusy] = useState(false);
  const [view, setView] = useState<"search" | "live-test">(
    () => new URLSearchParams(window.location.search).get("view") === "live-test" ? "live-test" : "search",
  );

  const [fType, setFType] = useState("");
  const [fCategory, setFCategory] = useState("");
  const [fStatus, setFStatus] = useState("");
  const [fDistrict, setFDistrict] = useState("");
  const [fPincode, setFPincode] = useState("");
  const [fMin, setFMin] = useState("");
  const [fMax, setFMax] = useState("");

  useEffect(() => {
    health()
      .then((h) => { setEsOk(h.elasticsearch); setDocCount(h.doc_count); setRvHealth(h.indexes?.rv); })
      .catch(() => setEsOk(false));
    getRefreshInterval()
      .then((r) => setRefreshEnabled(r.enabled))
      .catch(() => setRefreshEnabled(null));
  }, []);

  async function toggleRefresh() {
    if (refreshEnabled === null || refreshBusy) return;
    setRefreshBusy(true);
    try {
      const r = await setRefreshInterval(!refreshEnabled);
      setRefreshEnabled(r.enabled);
    } catch {
      // keep current state on failure; backend startup/shutdown defaults still apply
    } finally {
      setRefreshBusy(false);
    }
  }

  const filters = (): SearchFilters => ({
    ...(fType ? (scope === "maharashtra" ? { project_type: [fType] } : { property_type: [fType] }) : {}),
    ...(fCategory && scope !== "maharashtra" ? { property_category: [fCategory] } : {}),
    ...(fStatus && scope === "maharashtra" ? { project_status: [fStatus] } : {}),
    ...(fDistrict ? { district_name: [fDistrict] } : {}),
    ...(fPincode ? { pincode: [fPincode] } : {}),
    ...(fMin ? { min_market_value: Number(fMin) } : {}),
    ...(fMax ? { max_market_value: Number(fMax) } : {}),
  });

  async function run(query: string, offset = 0, includeFacets = false) {
    const text = query.trim();
    if (!text || searchInFlight.current) return;
    searchInFlight.current = true;
    setLoading(true); setError(null); setSelected(null);
    try {
      const response = await search(text, mode, offset, filters(), { facets: includeFacets, indexScope: scope });
      setResult(response);
      if (includeFacets) setFacetOptions(response.facets);
    } catch (error) {
      setError(error instanceof Error ? error.message : "Search failed");
    } finally {
      searchInFlight.current = false;
      setLoading(false);
    }
  }

  return (
    <div className="min-h-screen">
      <header className="bg-slate-900 text-white">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center gap-3 px-4 py-4">
          <Sparkles className="h-6 w-6 text-amber-400" />
          <div>
            <h1 className="text-lg font-semibold leading-tight">RV Transactions — Semantic Search</h1>
            <p className="text-xs text-slate-400">
              Adaptive hybrid · multilingual-e5-base (CPU) · {docCount?.toLocaleString("en-IN") ?? "…"} docs indexed
            </p>
          </div>
          <button
            type="button"
            onClick={toggleRefresh}
            disabled={refreshEnabled === null || refreshBusy}
            title={refreshEnabled ? "Index refresh every 1s — click to stop (set -1) and reduce server load" : "Index refresh stopped (-1) — click to start (set 1s)"}
            className={`ml-auto flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-medium transition disabled:opacity-50 ${refreshEnabled ? "bg-emerald-500/20 text-emerald-300 hover:bg-emerald-500/30" : "bg-amber-500/20 text-amber-300 hover:bg-amber-500/30"}`}
          >
            {refreshEnabled ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
            Refresh {refreshEnabled === null ? "…" : refreshEnabled ? "ON · 1s" : "OFF · -1"}
          </button>
          <span className="flex items-center gap-2 rounded-full bg-white/10 px-3 py-1 text-xs">
            <span className={`h-2 w-2 rounded-full ${esOk ? "bg-emerald-400" : "bg-red-400"}`} />
            Elasticsearch {esOk === null ? "…" : esOk ? "connected" : "offline"}
          </span>
        </div>
      </header>

      <main className="mx-auto max-w-7xl px-4 py-6">
        <nav aria-label="Search views" className="mb-4 flex gap-2">
          {(["search", "live-test"] as const).map((option) => (
            <button key={option} type="button" aria-pressed={view === option}
              onClick={() => { setSelected(null); setView(option); }}
              className={`rounded-lg px-4 py-2 text-sm font-medium ${view === option
                ? "bg-indigo-600 text-white" : "bg-white text-slate-700 hover:bg-slate-50"}`}>
              {option === "search" ? "Search" : "Live test"}
            </button>
          ))}
        </nav>
        {view === "live-test" ? (
          <LiveSearchTest index={esOk ? rvHealth?.index ?? null : null} docCount={rvHealth?.doc_count ?? null}
            renderHit={(hit, rank) => <HitCard key={`${hit.source_index ?? ""}:${hit._id}`} hit={hit} rank={rank} onOpen={() => setSelected(hit)} />} />
        ) : <>
        {/* Search bar */}
        <form
          onSubmit={(e) => { e.preventDefault(); run(q); }}
          className="flex flex-col gap-3 rounded-2xl bg-white p-4 shadow-sm md:flex-row md:items-center"
        >
          <div className="flex flex-1 items-center gap-2 rounded-xl border border-slate-300 px-3 py-2 focus-within:border-indigo-500">
            <Search className="h-5 w-5 shrink-0 text-slate-400" />
            <input
              value={q}
              onChange={(e) => setQ(e.target.value)}
              placeholder="Search by ID, buyer/seller name, property, village… or describe it naturally"
              className="w-full bg-transparent text-base outline-none"
            />
            {q && (
              <button type="button" onClick={() => setQ("")} className="text-slate-400 hover:text-slate-600"><X className="h-4 w-4" /></button>
            )}
          </div>
          <div className="flex overflow-hidden rounded-xl border border-slate-300">
            {MODES.map((m) => (
              <button
                key={m.id} type="button" onClick={() => setMode(m.id)}
                className={`px-4 py-2 text-sm font-medium ${mode === m.id ? "bg-indigo-600 text-white" : "bg-white text-slate-600 hover:bg-slate-50"}`}
              >
                {m.label}
              </button>
            ))}
          </div>
          <select
            aria-label="Index scope"
            value={scope}
            onChange={(e) => {
              setScope(e.target.value as IndexScope);
              setFType("");
              setFCategory("");
              setFStatus("");
              setFacetOptions(undefined);
            }}
            className="rounded-xl border border-slate-300 px-3 py-2.5 text-sm font-medium text-slate-700"
            title="Choose which index(es) to search"
          >
            <option value="both">Both indexes</option>
            <option value="rv">RV Transactions</option>
            <option value="maharashtra">Maharashtra RERA</option>
          </select>
          <button type="submit" disabled={loading || !q.trim()} className="rounded-xl bg-indigo-600 px-6 py-2.5 font-medium text-white hover:bg-indigo-700 disabled:opacity-50">
            {loading ? "Searching…" : "Search"}
          </button>
        </form>

        <div className="mt-3 flex flex-wrap gap-2">
          {EXAMPLES.map((ex) => (
            <button key={ex} onClick={() => { setQ(ex); run(ex); }}
              className="rounded-full border border-slate-300 bg-white px-3 py-1 text-xs text-slate-600 hover:border-indigo-400 hover:text-indigo-700">
              {ex}
            </button>
          ))}
        </div>

        <div className="mt-6 grid gap-6 lg:grid-cols-[240px_1fr]">
          {/* Filters */}
          <aside className="h-fit rounded-2xl bg-white p-4 shadow-sm">
            <h2 className="mb-3 text-sm font-semibold text-slate-800">Filters</h2>
            {scope === "maharashtra" ? <>
              <FilterSelect label="Project type" value={fType} onChange={setFType} options={PROJECT_TYPES} />
              <FilterSelect label="Project status" value={fStatus} onChange={setFStatus} options={PROJECT_STATUSES} />
            </> : <>
              <FilterSelect label="Property type" value={fType} onChange={setFType} options={[...new Set([...PROPERTY_TYPES, ...(facetOptions?.property_type?.map((f) => f.key) ?? [])])]} />
              <FilterSelect label="Category" value={fCategory} onChange={setFCategory} options={[...new Set([...CATEGORIES, ...(facetOptions?.property_category?.map((f) => f.key) ?? [])])]} />
            </>}
            <FilterText label="District" value={fDistrict} onChange={setFDistrict} placeholder="e.g. Jalgaon" />
            <FilterText label="Pincode" value={fPincode} onChange={setFPincode} placeholder="e.g. 425001" />
            <div className="mb-3 grid grid-cols-2 gap-2">
              <FilterText label="Min ₹" value={fMin} onChange={setFMin} placeholder="0" inputMode="numeric" />
              <FilterText label="Max ₹" value={fMax} onChange={setFMax} placeholder="Any" inputMode="numeric" />
            </div>
            <button onClick={() => run(q)} disabled={!q.trim() || loading}
              className="w-full rounded-lg bg-slate-900 py-2 text-sm font-medium text-white hover:bg-slate-800 disabled:opacity-50">
              Apply filters
            </button>
            {mode === "keyword" && (
              <button type="button" onClick={() => run(q, 0, true)} disabled={!q.trim() || loading}
                className="mt-2 w-full rounded-lg border border-slate-200 py-2 text-sm text-slate-700 disabled:opacity-40">
                Discover filter values
              </button>
            )}
            <p className="mt-3 text-xs leading-relaxed text-slate-500">
              Filters apply to every retrieval branch and are never relaxed to fill a page.
            </p>
          </aside>

          {/* Results */}
          <section>
            {error && (
              <div className="flex items-center gap-2 rounded-xl bg-red-50 px-4 py-3 text-sm text-red-700"><AlertTriangle className="h-4 w-4" />{error}</div>
            )}

            {result && (
              <div className="mb-4 flex flex-wrap items-center gap-2 text-sm text-slate-600">
                <span><b className="text-slate-900">{result.total_in_window}</b> candidate(s) in fused window</span>
                <span className="rounded-full bg-indigo-100 px-2.5 py-0.5 text-xs font-medium text-indigo-800">route: {result.effective_route}</span>
                <span className="flex items-center gap-1 rounded-full bg-emerald-100 px-2.5 py-0.5 text-xs font-medium text-emerald-800">
                  <Zap className="h-3 w-3" />{result.took_ms} ms
                </span>
                {Object.entries(result.timings).map(([k, v]) => (
                  <span key={k} className="rounded-full bg-slate-200 px-2 py-0.5 text-xs">{k}: {v}ms</span>
                ))}
                {result.degraded && <span className="rounded-full bg-amber-100 px-2.5 py-0.5 text-xs font-medium text-amber-800">degraded — semantic unavailable</span>}
              </div>
            )}

            {result?.degraded && (
              <div className="mb-4 rounded-xl bg-amber-50 px-4 py-3 text-sm text-amber-800">
                Semantic branch unavailable — showing lexical results only.
              </div>
            )}

            {loading && (
              <div className="space-y-3">
                {[0, 1, 2].map((i) => <div key={i} className="h-28 animate-pulse rounded-2xl bg-white" />)}
              </div>
            )}

            {!loading && result && result.hits.length === 0 && (
              <div className="rounded-2xl bg-white px-6 py-12 text-center shadow-sm">
                <Search className="mx-auto mb-3 h-8 w-8 text-slate-300" />
                <p className="font-medium text-slate-800">No matches for “{result.query}”</p>
                <p className="mt-1 text-sm text-slate-500">Try fewer words, a village name, or switch to Hybrid mode.</p>
              </div>
            )}

            <div className="space-y-3">
              {result?.hits.map((hit, i) => (
                <HitCard key={`${hit.source_index ?? ""}:${hit._id}`} hit={hit} rank={result.offset + i + 1} onOpen={() => setSelected(hit)} />
              ))}
            </div>

            {result && result.total_in_window > 0 && (
              <div className="mt-5 flex items-center justify-between">
                <button disabled={loading || result.offset === 0} onClick={() => run(q, Math.max(0, result.offset - PAGE))}
                  className="flex items-center gap-1 rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm disabled:opacity-40">
                  <ChevronLeft className="h-4 w-4" /> Prev
                </button>
                <span className="text-sm text-slate-500">Showing {result.offset + 1}–{Math.min(result.offset + PAGE, result.total_in_window)} of {result.total_in_window}</span>
                <button disabled={loading || result.offset + PAGE >= result.total_in_window} onClick={() => run(q, result.offset + PAGE)}
                  className="flex items-center gap-1 rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm disabled:opacity-40">
                  Next <ChevronRight className="h-4 w-4" />
                </button>
              </div>
            )}

            {!result && !loading && (
              <div className="rounded-2xl border-2 border-dashed border-slate-300 bg-white/60 px-6 py-16 text-center">
                <Sparkles className="mx-auto mb-3 h-8 w-8 text-indigo-400" />
                <p className="font-medium text-slate-800">Try a name, an ID, or describe a property</p>
                <p className="mx-auto mt-1 max-w-md text-sm text-slate-500">
                  Auto mode routes each query: exact IDs skip embeddings, names use lexical search,
                  and natural-language property queries use hybrid BM25 + vector retrieval.
                </p>
              </div>
            )}
          </section>
        </div>
        </>}
      </main>

      {selected && <DetailDrawer hit={selected} onClose={() => setSelected(null)} />}
    </div>
  );
}

function FilterSelect({ label, value, onChange, options }: { label: string; value: string; onChange: (v: string) => void; options: string[] }) {
  return (
    <label className="mb-3 block">
      <span className="mb-1 block text-xs font-medium text-slate-500">{label}</span>
      <select value={value} onChange={(e) => onChange(e.target.value)} className="w-full rounded-lg border border-slate-300 px-2 py-1.5 text-sm">
        <option value="">Any</option>
        {options.map((o) => <option key={o} value={o}>{o}</option>)}
      </select>
    </label>
  );
}

function FilterText({ label, value, onChange, placeholder, inputMode }: { label: string; value: string; onChange: (v: string) => void; placeholder?: string; inputMode?: string }) {
  return (
    <label className="mb-3 block">
      <span className="mb-1 block text-xs font-medium text-slate-500">{label}</span>
      <input value={value} onChange={(e) => onChange(e.target.value)} placeholder={placeholder} inputMode={inputMode as never}
        className="w-full rounded-lg border border-slate-300 px-2 py-1.5 text-sm" />
    </label>
  );
}

function names(v: unknown): string[] {
  return Array.isArray(v) ? (v as string[]) : v ? [String(v)] : [];
}

function HitCard({ hit, rank, onOpen }: { hit: Hit; rank: number; onOpen: () => void }) {
  const s = hit._source;
  const seller = names(s.seller_names);
  const buyer = names(s.buyer_names);
  const price = inr(s.market_value);
  const chips = [s.village, s.taluka, s.city, s.district_name, s.district, s.pincode].filter(Boolean).map(String);
  const amenities = names(s.amenities);
  const bStatuses = names(s.building_statuses);
  const figures: string[] = [];
  if (typeof s.land_area_sqmts === "number") figures.push(`Land ${s.land_area_sqmts.toLocaleString("en-IN")} sqm`);
  if (s.total_units != null) figures.push(`Units ${String(s.total_units)}`);
  if (s.residential_units != null) figures.push(`Residential ${String(s.residential_units)}`);
  if (s.start_date) figures.push(`Start ${String(s.start_date)}`);
  const isMaha = hit.source_index === "maharashtra" || !!s.project_name;
  const title = s.project_name ? String(s.project_name) : String(s.property_type ?? "Property");
  return (
    <article onClick={onOpen} className="cursor-pointer rounded-2xl bg-white p-4 shadow-sm transition hover:shadow-md">
      <div className="flex flex-wrap items-start gap-2">
        <span className="mt-0.5 rounded-md bg-slate-900 px-2 py-0.5 text-xs font-semibold text-white">{rank}</span>
        <span className={`mt-0.5 rounded-md px-2 py-0.5 text-xs font-semibold text-white ${isMaha ? "bg-teal-600" : "bg-indigo-600"}`}>
          {isMaha ? "RERA" : "RV"}
        </span>
        <div className="min-w-0 flex-1">
          <h3 className="font-semibold text-slate-900">
            {title}
            {s.property_type && s.project_name ? <span className="ml-2 text-sm font-normal text-slate-500">{String(s.property_type)}</span> : null}
            {s.property_category ? <span className="ml-2 text-sm font-normal text-slate-500">{String(s.property_category).replaceAll("_", " ")}</span> : null}
            {s.building_name ? <span className="ml-2 text-sm font-normal text-indigo-700">{String(s.building_name)}</span> : null}
          </h3>
          <div className="mt-1 flex flex-wrap items-center gap-x-4 gap-y-1 text-sm text-slate-600">
            {s.project_name && s.promoter_name
              ? <span className="flex items-center gap-1"><Building2 className="h-3.5 w-3.5 text-slate-400" />{String(s.promoter_name)}{s.promoter_type ? <span className="text-slate-400">· {String(s.promoter_type)}</span> : null}</span>
              : seller[0] ? <span className="flex items-center gap-1"><User className="h-3.5 w-3.5 text-slate-400" />{seller[0]}<ArrowRight className="h-3.5 w-3.5 text-slate-300" />{buyer[0] ?? "—"}</span> : null}
            {price && <span className="flex items-center gap-1 font-medium text-emerald-700"><IndianRupee className="h-3.5 w-3.5" />{price.slice(1)}</span>}
            {s.doc_date ? <span className="flex items-center gap-1"><Calendar className="h-3.5 w-3.5 text-slate-400" />{String(s.doc_date)}</span> : null}
          </div>
          {figures.length > 0 ? (
            <div className="mt-1 text-xs font-medium text-slate-500">{figures.join(" · ")}</div>
          ) : null}
          {s.property_description ? (
            <p className="mt-2 line-clamp-2 text-sm leading-relaxed text-slate-600">{String(s.property_description)}</p>
          ) : null}
          {amenities.length > 0 ? (
            <p className="mt-1.5 text-xs leading-relaxed text-slate-500">
              <span className="font-medium text-slate-600">Amenities:</span>{" "}
              {amenities.slice(0, 4).join(", ")}{amenities.length > 4 ? ` +${amenities.length - 4} more` : ""}
            </p>
          ) : null}
          <div className="mt-2 flex flex-wrap items-center gap-1.5">
            {chips.map((c) => (
              <span key={c} className="flex items-center gap-1 rounded-full bg-slate-100 px-2 py-0.5 text-xs text-slate-600">
                <MapPin className="h-3 w-3" />{c}
              </span>
            ))}
            {s.survey_no ? <span className="rounded-full bg-slate-100 px-2 py-0.5 text-xs text-slate-600">Survey {String(s.survey_no)}</span> : null}
            {s.serials ? <span className="rounded-full bg-slate-100 px-2 py-0.5 text-xs text-slate-600">Serial {String(s.serials)}</span> : null}
            {s.project_reg_id ? <span className="rounded-full bg-slate-100 px-2 py-0.5 text-xs text-slate-600">Reg {String(s.project_reg_id)}</span> : null}
            {s.project_status ? <span className="rounded-full bg-slate-100 px-2 py-0.5 text-xs text-slate-600">{String(s.project_status)}</span> : null}
            {bStatuses.map((b) => (
              <span key={b} className="flex items-center gap-1 rounded-full bg-teal-50 px-2 py-0.5 text-xs text-teal-700">
                <Building2 className="h-3 w-3" />{b}
              </span>
            ))}
          </div>
        </div>
        <div className="text-right text-xs text-slate-500">
          {hit.bm25_rank != null && <div>BM25 #{hit.bm25_rank}</div>}
          {hit.knn_rank != null && <div>Vector #{hit.knn_rank}{hit.knn_score != null ? ` · ${hit.knn_score.toFixed(3)}` : ""}</div>}
          {hit.rrf != null && <div className="font-medium text-indigo-700">RRF {hit.rrf.toFixed(4)}</div>}
        </div>
      </div>
    </article>
  );
}

function DetailDrawer({ hit, onClose }: { hit: Hit; onClose: () => void }) {
  const s = hit._source;
  const geo = s.geo_point && typeof s.geo_point === "object"
    ? `${(s.geo_point as Record<string, unknown>).lat}, ${(s.geo_point as Record<string, unknown>).lon}`
    : undefined;
  const sections: { title: string; rows: [string, unknown][] }[] = [
    {
      title: "Project", rows: [
        ["Project name", s.project_name],
        ["Building names", names(s.building_names).join(", ")],
        ["Advertised names", names(s.advertised_building_names).join(", ")],
        ["Building statuses", names(s.building_statuses).join(", ")],
        ["Project type", s.project_type], ["Project status", s.project_status],
        ["Reg ID", s.project_reg_id], ["Project ID", s.project_id_num], ["Certificate ID", s.certificate_id],
        ["Start date", s.start_date], ["End date", s.end_date], ["Approved date", s.approved_date],
        ["Building", s.building_name], ["Flat no", s.flat_no],
      ],
    },
    {
      title: "Promoter", rows: [
        ["Promoter name", s.promoter_name], ["Promoter type", s.promoter_type],
        ["Partner names", names(s.partner_names).join(", ")],
        ["Professionals", names(s.professionals).join(", ")],
      ],
    },
    {
      title: "Location", rows: [
        ["Project address", s.project_address],
        ["Village", s.village], ["Street", s.street], ["Locality", s.locality],
        ["City", s.city], ["Taluka", s.taluka], ["District", s.district_name || s.district],
        ["Pincode", s.pincode], ["Geo point", geo],
      ],
    },
    {
      title: "Units & land", rows: [
        ["Land area", typeof s.land_area_sqmts === "number" ? `${s.land_area_sqmts.toLocaleString("en-IN")} sqm` : undefined],
        ["Total units", s.total_units], ["Residential units", s.residential_units],
        ["Unit types", names(s.unit_types).join(", ")],
        ["Market value", inr(s.market_value)], ["Area (sq ft)", s.area_sq_feet],
      ],
    },
    { title: "Amenities", rows: [["Amenities", names(s.amenities).join(", ")]] },
    {
      title: "Transaction", rows: [
        ["Document ID (internal)", hit._id], ["Source index", hit.source_index],
        ["Record ID", s.id], ["Serial", s.serials], ["Doc No / Year", [s.doc_no, s.year].filter(Boolean).join(" / ")],
        ["SRO", [s.sro_name, s.sro_code].filter(Boolean).join(" ")],
        ["Date", s.doc_date], ["Type", s.property_type], ["Category", s.property_category],
        ["Survey no", s.survey_no],
      ],
    },
    {
      title: "Parties", rows: [
        ["Seller names", names(s.seller_names).join(", ")], ["Buyer names", names(s.buyer_names).join(", ")],
        ["Seller addresses", names(s.seller_addresses).join(" | ")], ["Buyer addresses", names(s.buyer_addresses).join(" | ")],
      ],
    },
  ];
  return (
    <div className="fixed inset-0 z-50 flex justify-end bg-black/40" onClick={onClose}>
      <div className="h-full w-full max-w-xl overflow-y-auto bg-white p-6 shadow-xl" onClick={(e) => e.stopPropagation()}>
        <div className="mb-4 flex items-center justify-between">
          <h2 className="flex items-center gap-2 text-lg font-semibold"><Building2 className="h-5 w-5 text-indigo-600" />Document detail</h2>
          <button onClick={onClose} className="rounded-lg p-1 hover:bg-slate-100"><X className="h-5 w-5" /></button>
        </div>
        {s.property_description ? (
          <p className="mb-4 rounded-xl bg-slate-50 p-3 text-sm leading-relaxed text-slate-700">{String(s.property_description)}</p>
        ) : null}
        {sections.map((sec) => {
          const visible = sec.rows.filter(([, v]) => v !== undefined && v !== null && v !== "");
          if (!visible.length) return null;
          return (
            <div key={sec.title} className="mb-5">
              <h3 className="mb-2 text-sm font-semibold uppercase tracking-wide text-slate-400">{sec.title}</h3>
              <dl className="space-y-2">
                {visible.map(([k, v]) => (
                  <div key={k} className="grid grid-cols-[150px_1fr] gap-2 text-sm">
                    <dt className="font-medium text-slate-500">{k}</dt>
                    <dd className="break-words text-slate-800">{String(v)}</dd>
                  </div>
                ))}
              </dl>
            </div>
          );
        })}
        <p className="mt-4 text-xs text-slate-400">Vector arrays are never returned in search responses (guide §4).</p>
      </div>
    </div>
  );
}
