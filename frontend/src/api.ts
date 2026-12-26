export interface Hit {
  _id: string;
  source_index?: string;
  _source: Record<string, unknown>;
  bm25_rank: number | null;
  knn_rank: number | null;
  knn_score: number | null;
  rrf: number | null;
}

export type IndexScope = "rv" | "maharashtra" | "both";

export interface SearchResponse {
  query: string;
  mode_requested: string;
  index_scope?: IndexScope;
  effective_route: string;
  degraded: boolean;
  took_ms: number;
  timings: Record<string, number>;
  total_in_window: number;
  offset: number;
  size: number;
  hits: Hit[];
  facets?: Record<string, { key: string; count: number }[]>;
}

export interface SearchFilters {
  property_type?: string[];
  property_category?: string[];
  project_type?: string[];
  project_status?: string[];
  district_name?: string[];
  taluka?: string[];
  village?: string[];
  pincode?: string[];
  year?: string[];
  min_market_value?: number;
  max_market_value?: number;
}

export async function search(
  q: string,
  mode: string,
  offset: number,
  filters: SearchFilters,
  options: { signal?: AbortSignal; facets?: boolean; indexScope?: IndexScope } = {},
): Promise<SearchResponse> {
  const res = await fetch("/api/search", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    signal: options.signal,
    body: JSON.stringify({
      q, mode, size: 10, offset,
      facets: options.facets ?? false,
      index_scope: options.indexScope ?? "both",
      ...filters,
    }),
  });
  if (res.status === 503) throw new Error("Search temporarily unavailable. Try again shortly.");
  if (!res.ok) throw new Error(`Search failed (${res.status})`);
  return res.json();
}

export interface RefreshIntervalState {
  index: string;
  refresh_interval: string;
  enabled: boolean;
}

export async function getRefreshInterval(): Promise<RefreshIntervalState> {
  const res = await fetch("/api/refresh-interval");
  if (!res.ok) throw new Error("refresh-interval fetch failed");
  return res.json();
}

export async function setRefreshInterval(enabled: boolean): Promise<RefreshIntervalState> {
  const res = await fetch("/api/refresh-interval", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ enabled }),
  });
  if (!res.ok) throw new Error("refresh-interval update failed");
  return res.json();
}

interface IndexHealth {
  doc_count: number | null;
  index: string;
}

export async function health(): Promise<IndexHealth & {
  elasticsearch: boolean;
  indexes: Record<Exclude<IndexScope, "both">, IndexHealth>;
}> {
  const res = await fetch("/api/health");
  if (!res.ok) throw new Error("health failed");
  return res.json();
}
