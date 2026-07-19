// Shared Together AI + Tavily calling logic. Two-stage pipeline per call:
//   1. Tavily runs a live web search for the product (real pricing/pros/cons
//      data).
//   2. Together AI (OpenAI-compatible chat-completions API) ingests the raw
//      Tavily results as context and returns the structured JSON analysis,
//      running Llama 3 70B.
//
// 2026-07-19 note: plain "Llama 3 70B" (the original 8192-context model) is
// Together's oldest/reference build and isn't the one you want for this —
// Together's own current recommendation for Llama-3-family 70B chat is
// meta-llama/Llama-3.3-70B-Instruct-Turbo (same lineage, newer post-training,
// faster Turbo-quantized serving, still marketed and billed today). That's
// PRIMARY_MODEL below. FALLBACK_MODEL is meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo
// — a genuinely different model/quota bucket, mirroring the primary/fallback
// pattern used previously. Both are live, non-preview models on Together as
// of this writing — reconfirm at together.ai/models if it's been a while,
// since like every provider here, their lineup moves.
const PRIMARY_MODEL = "meta-llama/Llama-3.3-70B-Instruct-Turbo";
const FALLBACK_MODEL = "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo";

export interface AiUsage {
  promptTokens: number;
  outputTokens: number;
  totalTokens: number;
  searchQueryCount: number; // number of Tavily search calls billed for this request (0 or 1)
}

interface TavilyResult {
  title: string;
  url: string;
  content: string;
}

// ---- Tavily: unchanged from the previous provider setup ----
async function searchTavily(query: string): Promise<{ results: TavilyResult[]; answer: string | null }> {
  const apiKey = process.env.TAVILY_API_KEY;
  if (!apiKey) throw new Error("Missing TAVILY_API_KEY env var");

  const res = await fetch("https://api.tavily.com/search", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${apiKey}`,
    },
    body: JSON.stringify({
      query,
      search_depth: "advanced", // better relevance for pricing/spec research than "basic"
      max_results: 8,
      include_answer: true,
      include_raw_content: false,
    }),
  });

  if (!res.ok) {
    const errText = await res.text();
    throw new Error(`Tavily search error ${res.status}: ${errText}`);
  }

  const json = await res.json();
  const results: TavilyResult[] = Array.isArray(json?.results)
    ? json.results.map((r: any) => ({ title: r.title || "", url: r.url || "", content: r.content || "" }))
    : [];

  return { results, answer: json?.answer || null };
}

// Pulls a clean search query out of the analyst prompt instead of sending
// the whole multi-hundred-word prompt to Tavily. Handles both the single-
// product shape from analyze.ts/ask.ts ("PRODUCT: ...") and the two-product
// shape from compare.ts ("PRODUCT A: ..." / "PRODUCT B: ...").
function buildSearchQuery(prompt: string): string {
  const productA = prompt.match(/PRODUCT A:\s*(.+)/i);
  const productB = prompt.match(/PRODUCT B:\s*(.+)/i);
  if (productA && productB) {
    return `${productA[1].trim()} vs ${productB[1].trim()} price comparison`;
  }
  const single = prompt.match(/PRODUCT:\s*(.+)/i);
  const product = single ? single[1].trim() : prompt.slice(0, 200);
  return `${product} current market price pros and cons review`;
}

function formatSearchContext(results: TavilyResult[], answer: string | null): string {
  if (results.length === 0) return "No live web search results were available for this query.";
  const items = results
    .slice(0, 8)
    .map((r, i) => `[${i + 1}] ${r.title} (${r.url})\n${r.content.slice(0, 800)}`)
    .join("\n\n");
  return `${answer ? `SEARCH SUMMARY: ${answer}\n\n` : ""}SEARCH RESULTS:\n${items}`;
}

// ---- Together AI: OpenAI-compatible chat-completions endpoint ----
async function callTogetherModel(
  model: string,
  systemPrompt: string,
  userPrompt: string
): Promise<{ text: string; usage: Omit<AiUsage, "searchQueryCount"> }> {
  const apiKey = process.env.TOGETHER_API_KEY;
  if (!apiKey) throw new Error("Missing TOGETHER_API_KEY env var");

  const res = await fetch("https://api.together.xyz/v1/chat/completions", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${apiKey}`,
    },
    body: JSON.stringify({
      model,
      messages: [
        { role: "system", content: systemPrompt },
        { role: "user", content: userPrompt },
      ],
      temperature: 0.4,
      // Together's OpenAI-compatible JSON mode — same idea as Gemini's
      // responseMimeType: "application/json" / other providers' response_format.
      response_format: { type: "json_object" },
    }),
  });

  if (!res.ok) {
    const errText = await res.text();
    throw new Error(`Together ${model} error ${res.status}: ${errText}`);
  }

  const json = await res.json();
  const text = json?.choices?.[0]?.message?.content;
  if (!text) throw new Error(`Together ${model} returned no text content`);

  return {
    text,
    usage: {
      promptTokens: json?.usage?.prompt_tokens || 0,
      outputTokens: json?.usage?.completion_tokens || 0,
      totalTokens: json?.usage?.total_tokens || 0,
    },
  };
}

function tryParseJson(text: string): any {
  // Strip markdown code fences if the model added them despite instructions
  const cleaned = text.replace(/^```json\s*/i, "").replace(/```\s*$/i, "").trim();
  return JSON.parse(cleaned);
}

function isRateLimitError(err: unknown): boolean {
  const msg = err instanceof Error ? err.message : String(err);
  return msg.includes(" 429") || msg.includes("rate_limit") || msg.includes("quota");
}

// Drop-in replacement, same signature/return shape as before — analyze.ts,
// ask.ts, compare.ts, and cron/daily.ts only need an import-line + function-
// name change to use this.
export async function callAiWithFallback(
  prompt: string,
  imageBase64?: { data: string; mimeType: string },
  useSearch: boolean = true
): Promise<{ data: any; modelUsed: string; usage: AiUsage; usedSearch: boolean }> {
  if (imageBase64) {
    // Neither Llama-3.3-70B-Instruct-Turbo nor Llama-3.1-70B-Instruct-Turbo
    // accept image input — these are text-only chat models. Gemini's flow
    // supported photo-based analysis (e.g. a screenshot of a listing); that
    // capability has no direct equivalent here. Rather than silently mis-
    // handling it, this logs loudly and proceeds text-only. If image
    // support matters, route imageBase64 requests to one of Together's
    // vision models instead (check together.ai/models — filter by "Vision")
    // and merge the result the same way this function does.
    console.warn(
      "[TogetherTavily] imageBase64 provided but the configured Together models are text-only — proceeding without image analysis."
    );
  }

  let searchContext = "";
  let searchQueryCount = 0;

  if (useSearch) {
    try {
      const query = buildSearchQuery(prompt);
      const { results, answer } = await searchTavily(query);
      searchContext = formatSearchContext(results, answer);
      searchQueryCount = 1; // one billed Tavily search call for this request
    } catch (e) {
      console.error("[TogetherTavily] Tavily search failed — proceeding on the model's own knowledge only:", e);
      searchContext =
        "Live web search was unavailable for this request. Use your best general knowledge, and prefer a wider/more conservative price range since this isn't confirmed by live data.";
    }
  }

  const systemPrompt =
    "You are a purchase-decision analyst. Respond with ONLY a single valid JSON object — no markdown formatting, no code fences, no explanatory text before or after it.";

  const userPrompt = useSearch
    ? `${prompt}\n\n---\nLIVE WEB SEARCH CONTEXT (treat this as your primary source for current pricing/market data):\n${searchContext}`
    : prompt;

  // 1. Try primary model
  try {
    const { text, usage } = await callTogetherModel(PRIMARY_MODEL, systemPrompt, userPrompt);
    return {
      data: tryParseJson(text),
      modelUsed: PRIMARY_MODEL,
      usage: { ...usage, searchQueryCount },
      usedSearch: useSearch,
    };
  } catch (e1) {
    console.error(`[TogetherTavily] Primary model (${PRIMARY_MODEL}) failed:`, e1);
    if (isRateLimitError(e1)) {
      console.error("[TogetherTavily] Primary hit its rate limit — going straight to fallback's separate quota.");
    }
  }

  // 2. Fall back to a different model — own quota bucket, silent to the user
  try {
    const strictSuffix = "\n\nCRITICAL: Return ONLY valid JSON. No markdown, no code fences, no text before or after the JSON object.";
    const { text, usage } = await callTogetherModel(FALLBACK_MODEL, systemPrompt, userPrompt + strictSuffix);
    return {
      data: tryParseJson(text),
      modelUsed: FALLBACK_MODEL,
      usage: { ...usage, searchQueryCount },
      usedSearch: useSearch,
    };
  } catch (e2) {
    console.error(`[TogetherTavily] Fallback model (${FALLBACK_MODEL}) also failed:`, e2);
    throw new Error("ai_unavailable");
  }
}
