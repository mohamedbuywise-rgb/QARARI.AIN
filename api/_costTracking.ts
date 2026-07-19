import type { AiUsage } from "./_together_tavily.js";

// ---- ESTIMATED pricing table (USD per 1M tokens) ----
// Together AI's published per-token pricing (together.ai/pricing) for the
// two models wired into _together_tavily.ts. These exist so the AI Cost
// Dashboard (Section 25) can show a directional cost estimate, not an
// invoice-accurate figure (actual billing always comes from Together).
// NOTE: keys must match PRIMARY_MODEL / FALLBACK_MODEL in
// _together_tavily.ts exactly — a mismatch here silently falls back to
// DEFAULT_PRICING and understates cost. Re-check together.ai/pricing
// periodically, same as with any provider.
const MODEL_PRICING_PER_1M_TOKENS: Record<string, { input: number; output: number }> = {
  "meta-llama/Llama-3.3-70B-Instruct-Turbo": { input: 0.88, output: 0.88 },
  "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo": { input: 0.88, output: 0.88 },
};
const DEFAULT_PRICING = { input: 0.9, output: 0.9 };

// Tavily bills per search call, not per token — unchanged from before.
// "advanced" depth (used in _together_tavily.ts for better result quality)
// typically costs 2 credits instead of 1 for "basic". Treat this as a
// directional estimate and confirm your actual plan's per-call price at
// tavily.com/pricing.
const TAVILY_COST_USD_PER_SEARCH = 0.016;

export function estimateCostUsd(model: string, usage: AiUsage): number {
  const pricing = MODEL_PRICING_PER_1M_TOKENS[model];
  if (!pricing) {
    // Surface this loudly instead of silently understating cost — if a model
    // name changes in _together_tavily.ts without updating this table, the
    // Dashboard would otherwise report artificially low numbers with no
    // visible sign.
    console.error(`[costTracking] No pricing entry for model "${model}" — falling back to DEFAULT_PRICING. Update MODEL_PRICING_PER_1M_TOKENS.`);
  }
  const resolvedPricing = pricing || DEFAULT_PRICING;
  const inputCost = (usage.promptTokens / 1_000_000) * resolvedPricing.input;
  const outputCost = (usage.outputTokens / 1_000_000) * resolvedPricing.output;
  const searchCost = (usage.searchQueryCount || 0) * TAVILY_COST_USD_PER_SEARCH;
  return Number((inputCost + outputCost + searchCost).toFixed(6));
}

// Fire-and-forget-safe logger (still awaited by callers so it completes
// before the serverless function returns, but never throws upward).
export async function logAiUsage(
  admin: any,
  opts: {
    endpoint: string;
    model: string;
    tier: "free" | "premium" | "guest";
    userId?: string | null;
    usage: AiUsage;
  }
) {
  try {
    const costUsd = estimateCostUsd(opts.model, opts.usage);
    await admin.from("ai_usage_log").insert({
      endpoint: opts.endpoint,
      model: opts.model,
      tier: opts.tier,
      user_id: opts.userId || null,
      prompt_tokens: opts.usage.promptTokens,
      output_tokens: opts.usage.outputTokens,
      total_tokens: opts.usage.totalTokens,
      search_query_count: opts.usage.searchQueryCount || 0,
      estimated_cost_usd: costUsd,
    });
  } catch (e) {
    console.error("[costTracking] Failed to log AI usage:", e);
  }
}
