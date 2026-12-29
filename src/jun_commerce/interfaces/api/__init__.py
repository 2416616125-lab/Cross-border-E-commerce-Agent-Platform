"""REST and server-sent events."""

# The workbench requires a local session for these calls and allows enough time
# for multi-step model requests to finish or fall back to business rules.
LLM_PATHS = frozenset(
    {
        "/api/v1/product-research/chat",
        "/api/v1/product-research/pipeline/stream",
        "/api/v1/procurement/v2/plan",
        "/api/v1/supply-chain/explain",
        "/api/v1/profit/explain",
        "/api/v1/profit/hypotheses",
        "/api/v1/service/inquiry",
        "/api/v1/service/conversations/turn",
        "/api/v1/service/draft",
        "/api/v1/service/compliance-precheck",
        "/api/v1/service/history-audit",
        "/api/v1/service/multilingual",
        "/data-lab/knowledge/search",
    }
)
