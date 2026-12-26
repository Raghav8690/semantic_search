import { useEffect, useRef, useState, type ReactNode } from "react";
import rawCases from "../../eval/suites/full_browser_queries.json";
import { search, type Hit, type SearchFilters, type SearchResponse } from "./api";

const TEST_INDEX = "rv_vector_benchmark_dcad23b9c90c40769211934cf6314a20";
const EXPECTED_COUNT = 200_034;
const TYPE_MS = 50;
const RESULT_MS = 3000;
const segmenter = new Intl.Segmenter("en", { granularity: "grapheme" });

interface TestCase {
  n: number;
  class: string;
  query: string;
  filters: SearchFilters;
  check: string;
}

type RunEntry = TestCase & ({
  route: string;
  ms: number;
  degraded: boolean;
  candidate_count: number;
  result_ids: string[];
} | { error: string });

const cases: TestCase[] = rawCases;
const controls = "rounded-lg border border-slate-200 bg-white px-3 py-2 text-sm font-medium text-slate-700 disabled:opacity-40";

function delay(ms: number, signal: AbortSignal) {
  return new Promise<void>((resolve, reject) => {
    signal.throwIfAborted();
    const cancel = () => { window.clearTimeout(timer); reject(signal.reason); };
    const timer = window.setTimeout(() => {
      signal.removeEventListener("abort", cancel);
      resolve();
    }, ms);
    signal.addEventListener("abort", cancel, { once: true });
  });
}

export default function LiveSearchTest({ index, docCount, renderHit }: {
  index: string | null;
  docCount: number | null;
  renderHit: (hit: Hit, rank: number) => ReactNode;
}) {
  const authorized = index === TEST_INDEX && docCount === EXPECTED_COUNT;
  const run = useRef<AbortController | null>(null);
  const paused = useRef(false);
  const [isRunning, setIsRunning] = useState(false);
  const [isPaused, setIsPaused] = useState(false);
  const [current, setCurrent] = useState<TestCase | null>(null);
  const [typed, setTyped] = useState("");
  const [entries, setEntries] = useState<RunEntry[]>([]);
  const [result, setResult] = useState<SearchResponse | null>(null);
  const [status, setStatus] = useState("Ready");
  const [failed, setFailed] = useState(false);

  useEffect(() => () => run.current?.abort(), []);

  async function wait(ms: number, signal: AbortSignal) {
    while (ms > 0) {
      const step = Math.min(ms, 100);
      if (paused.current) {
        await delay(100, signal);
      } else {
        await delay(step, signal);
        if (!paused.current) ms -= step;
      }
    }
  }

  async function start() {
    if (!authorized || run.current) return;
    const controller = new AbortController();
    run.current = controller;
    const { signal } = controller;
    setEntries([]);
    setIsRunning(true);
    setIsPaused(false);
    paused.current = false;
    try {
      for (const test of cases) {
        await wait(1, signal);
        setCurrent(test);
        setTyped("");
        setResult(null);
        setFailed(false);
        setStatus("Typing…");
        let text = "";
        for (const { segment } of segmenter.segment(test.query)) {
          await wait(TYPE_MS, signal);
          text += segment;
          setTyped(text);
        }
        await wait(350, signal);
        setStatus("Searching…");
        try {
          const response = await search(text, "auto", 0, test.filters, { signal, facets: false, indexScope: "rv" });
          signal.throwIfAborted();
          setResult(response);
          setStatus(`${response.effective_route} · ${response.took_ms} ms · ${response.total_in_window} candidates${response.degraded ? " · degraded" : ""}`);
          setEntries((previous) => [...previous, {
            ...test, route: response.effective_route, ms: response.took_ms, degraded: response.degraded,
            candidate_count: response.total_in_window, result_ids: response.hits.map((hit) => hit._id),
          }]);
        } catch (error) {
          signal.throwIfAborted();
          const message = error instanceof Error ? error.message : "Search failed";
          setFailed(true);
          setStatus(message);
          setEntries((previous) => [...previous, { ...test, error: message }]);
        }
        await wait(RESULT_MS, signal);
      }
      setStatus("Run complete");
    } catch {
      setStatus(signal.aborted ? "Run stopped" : "Run interrupted");
    } finally {
      run.current = null;
      paused.current = false;
      setIsRunning(false);
      setIsPaused(false);
    }
  }

  function togglePause() {
    paused.current = !paused.current;
    setIsPaused(paused.current);
  }

  function downloadLog() {
    const url = URL.createObjectURL(new Blob([JSON.stringify({ index, entries }, null, 2)], {
      type: "application/json",
    }));
    const link = document.createElement("a");
    link.href = url;
    link.download = "rv-full-browser-run.json";
    link.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  const failureCount = entries.filter((entry) => "error" in entry || entry.degraded).length;
  return (
    <section aria-label="Live search benchmark" className="space-y-4">
      <div className="rounded-2xl bg-white p-4 shadow-sm sm:p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-lg font-semibold text-slate-900">Live search test</h2>
            <p className="text-sm text-slate-600" aria-live="polite">
              {entries.length}/{cases.length} completed · {failureCount} failed or degraded
            </p>
          </div>
          <div className="flex flex-wrap gap-2">
            <button type="button" onClick={() => void start()} disabled={!authorized || isRunning}
              className="rounded-lg bg-indigo-600 px-3 py-2 text-sm font-medium text-white disabled:opacity-40">
              Start {cases.length} queries
            </button>
            <button type="button" className={controls} disabled={!isRunning} onClick={togglePause}>
              {isPaused ? "Resume" : "Pause"}
            </button>
            <button type="button" className={controls} disabled={!isRunning} onClick={() => run.current?.abort()}>
              Stop
            </button>
            <button type="button" className={controls} disabled={!entries.length} onClick={downloadLog}>
              Download log
            </button>
          </div>
        </div>
        {!authorized && (
          <p className="mt-3 rounded-lg bg-amber-50 p-3 text-sm text-amber-900">
            Connect the backend to the approved {EXPECTED_COUNT.toLocaleString()}-document benchmark index to run the suite.
          </p>
        )}
        <div className="mt-4">
          <label htmlFor="live-query" className="text-sm font-medium text-slate-700">
            {current ? `Query ${current.n} of ${cases.length} · ${current.class}` : "Auto search"}
          </label>
          <input id="live-query" value={typed} readOnly
            className="mt-1 w-full rounded-xl border border-indigo-200 bg-slate-50 px-3 py-2.5 text-base" />
          {current && <p className="mt-2 text-sm text-slate-600">{current.check}</p>}
          {current && Object.entries(current.filters).map(([key, value]) => (
            <span key={key} className="mr-2 mt-2 inline-block rounded-full bg-slate-100 px-2 py-1 text-xs text-slate-700">
              {key.replaceAll("_", " ")} · {Array.isArray(value) ? value.join(", ") : value}
            </span>
          ))}
          <p role="status" className={`mt-2 text-sm ${failed ? "text-red-700" : "text-slate-600"}`}>
            {isPaused ? "Paused" : status}
          </p>
        </div>
      </div>
      {result && (result.hits.length
        ? <div className="space-y-3">{result.hits.map((hit, i) => renderHit(hit, i + 1))}</div>
        : <p className="rounded-xl bg-white p-5 text-sm text-slate-700">No results</p>)}
    </section>
  );
}
