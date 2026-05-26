import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import RLock


def _env_str(name: str, default: str = "") -> str:
    return str(os.getenv(name, default) or "").strip()


def _env_int(name: str, default: int) -> int:
    try:
        return int(str(os.getenv(name, default)).strip())
    except (TypeError, ValueError, AttributeError):
        return default


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    try:
        return float(str(os.getenv(name, default)).strip())
    except (TypeError, ValueError, AttributeError):
        return float(default)


RAG_LOG_PATH = Path("rag.log")
MODEL_CACHE_DIR = Path(os.getenv("MODEL_CACHE_DIR", "backend/models"))
MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HF_HOME", str(MODEL_CACHE_DIR))
os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", str(MODEL_CACHE_DIR))
DEBUG_PIPELINE_TRACE = str(os.getenv("DEBUG_PIPELINE_TRACE", "false")).strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
_LLM_DEFAULT_MODEL = _env_str("LLM_DEFAULT_MODEL")
LLM_PROVIDER_ENV = _env_str("LLM_PROVIDER")
LLM_PROVIDER = (LLM_PROVIDER_ENV or "groq").lower() or "groq"
LLM_MODEL = (
    _env_str("LLM_MODEL")
    or _env_str("GROQ_MODEL")
    or _env_str("GROK_MODEL")
    or _env_str("OPENAI_MODEL")
    or _env_str("GEMINI_MODEL")
    or _LLM_DEFAULT_MODEL
)
LLM_FALLBACK_MODEL = (
    _env_str("LLM_FALLBACK_MODEL")
    or _env_str("GROQ_FALLBACK_MODEL")
    or _env_str("GROK_FALLBACK_MODEL")
    or LLM_MODEL
)
GROQ_API_KEY = _env_str("GROQ_API_KEY")
GROQ_BASE_URL = _env_str("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
GROK_API_KEY = _env_str("GROK_API_KEY") or _env_str("XAI_API_KEY") or _env_str("OPENAI_API_KEY")
GROK_BASE_URL = _env_str("GROK_BASE_URL", "https://api.x.ai/v1")
OPENAI_API_KEY = _env_str("OPENAI_API_KEY")
OPENAI_BASE_URL = _env_str("OPENAI_API_BASE", "https://api.openai.com/v1")
OPENROUTER_API_KEY = _env_str("OPENROUTER_API_KEY") or OPENAI_API_KEY
OPENROUTER_BASE_URL = _env_str("OPENROUTER_BASE_URL") or _env_str("OPENAI_API_BASE", "https://openrouter.ai/api/v1")
VECTOR_DB_DIR = "vector_db"
VECTOR_COLLECTION_NAME = os.getenv("QDRANT_COLLECTION_NAME", "documents")
TOP_K_CANDIDATES = max(int(os.getenv("TOP_K_CANDIDATES", "10")), 3)
RETRIEVAL_QUALITY_OVERSAMPLE_K = max(int(os.getenv("RETRIEVAL_QUALITY_OVERSAMPLE_K", "30")), TOP_K_CANDIDATES)
TOP_K_RESULTS = max(int(os.getenv("TOP_K_RESULTS", "5")), 3)
RETRIEVAL_FALLBACK_TOP_K = max(
    int(os.getenv("RETRIEVAL_FALLBACK_TOP_K", str(max(TOP_K_CANDIDATES * 2, 20)))),
    TOP_K_CANDIDATES,
)
RAW_VECTOR_LOG_LIMIT = 10
VECTOR_SNAPSHOT_PAGE_SIZE = max(int(os.getenv("VECTOR_SNAPSHOT_PAGE_SIZE", "1000")), 100)
MIN_VECTOR_RESULTS_TO_KEEP = max(int(os.getenv("MIN_VECTOR_RESULTS_TO_KEEP", "3")), 1)
MAX_VECTOR_RESULTS_TO_KEEP = max(
    int(os.getenv("MAX_VECTOR_RESULTS_TO_KEEP", "5")),
    MIN_VECTOR_RESULTS_TO_KEEP,
)
PRIMARY_DOCUMENT_SEARCH_K = max(
    int(os.getenv("PRIMARY_DOCUMENT_SEARCH_K", str(MAX_VECTOR_RESULTS_TO_KEEP))),
    MAX_VECTOR_RESULTS_TO_KEEP,
)
SECTION_REFINEMENT_K = max(int(os.getenv("SECTION_REFINEMENT_K", "8")), MIN_VECTOR_RESULTS_TO_KEEP)
PARAGRAPH_REFINEMENT_K = max(
    int(os.getenv("PARAGRAPH_REFINEMENT_K", "12")),
    MAX_VECTOR_RESULTS_TO_KEEP,
)
SCORE_THRESHOLD_MIN_CANDIDATES = max(int(os.getenv("SCORE_THRESHOLD_MIN_CANDIDATES", "20")), 1)
MAX_CHUNKS_PER_DOCUMENT = 6
MIN_CONTEXT_DOCUMENTS = 2
MIN_RELATIVE_RELEVANCE = 0.65
MIN_SECONDARY_DOCUMENT_RELEVANCE = 0.45
MIN_CANDIDATE_SIMILARITY = max(float(os.getenv("MIN_CANDIDATE_SIMILARITY", "0.35")), 0.25)
USER_TIER_SIMILARITY_THRESHOLD = max(float(os.getenv("USER_TIER_SIMILARITY_THRESHOLD", "0.50")), 0.0)
DOCUMENT_SCOPE_HINT_SIMILARITY_THRESHOLD = min(
    max(float(os.getenv("DOCUMENT_SCOPE_HINT_SIMILARITY_THRESHOLD", "0.45")), 0.0),
    1.0,
)
LEXICAL_SIMILARITY_DIVISOR = max(float(os.getenv("LEXICAL_SIMILARITY_DIVISOR", "200")), 1.0)
LEXICAL_TOP_DOCUMENTS = 8
LEXICAL_TOP_CHUNKS_PER_DOCUMENT = 12
HYBRID_LEXICAL_LIMIT = max(int(os.getenv("HYBRID_LEXICAL_LIMIT", str(RETRIEVAL_FALLBACK_TOP_K))), TOP_K_CANDIDATES)
HYBRID_MIN_STRONG_RESULTS = max(int(os.getenv("HYBRID_MIN_STRONG_RESULTS", str(MIN_VECTOR_RESULTS_TO_KEEP))), 1)
HYBRID_BM25_K1 = max(float(os.getenv("HYBRID_BM25_K1", "1.5")), 0.1)
HYBRID_BM25_B = min(max(float(os.getenv("HYBRID_BM25_B", "0.75")), 0.0), 1.0)
LEXICAL_RETRIEVAL_ENABLED = str(os.getenv("LEXICAL_RETRIEVAL_ENABLED", "true")).strip().lower() not in {
    "0",
    "false",
    "no",
}
HYBRID_VECTOR_WEIGHT = min(max(float(os.getenv("HYBRID_VECTOR_WEIGHT", "0.48")), 0.0), 1.0)
HYBRID_BM25_WEIGHT = min(max(float(os.getenv("HYBRID_BM25_WEIGHT", "0.26")), 0.0), 1.0)
if LEXICAL_RETRIEVAL_ENABLED and HYBRID_BM25_WEIGHT <= 0.0:
    HYBRID_BM25_WEIGHT = 0.01
HYBRID_RRF_WEIGHT = min(max(float(os.getenv("HYBRID_RRF_WEIGHT", "0.14")), 0.0), 1.0)
HYBRID_EXACT_MATCH_WEIGHT = min(max(float(os.getenv("HYBRID_EXACT_MATCH_WEIGHT", "0.07")), 0.0), 1.0)
HYBRID_POLICY_BOOST_WEIGHT = min(max(float(os.getenv("HYBRID_POLICY_BOOST_WEIGHT", "0.03")), 0.0), 1.0)
HYBRID_COMPLETENESS_WEIGHT = min(max(float(os.getenv("HYBRID_COMPLETENESS_WEIGHT", "0.02")), 0.0), 1.0)
DOCUMENT_REPEAT_PENALTY = min(max(float(os.getenv("DOCUMENT_REPEAT_PENALTY", "0.05")), 0.0), 0.2)
CONTEXT_SENTENCE_DEDUPE_THRESHOLD = min(
    max(float(os.getenv("CONTEXT_SENTENCE_DEDUPE_THRESHOLD", "0.92")), 0.75),
    0.999,
)
VECTOR_DB_LOCK = RLock()
VECTOR_CACHE_VERSION = 0
RETRIEVAL_PIPELINE_CACHE_VERSION = 12  # bumped after pre-fusion quality filtering to invalidate stale candidate pools (2026-05-26)
SINGLE_TIER_FAST_PATH = os.getenv("SINGLE_TIER_FAST_PATH", "true").lower() == "true"
VECTOR_SYNC_VALIDATED = False
VECTOR_FILTERS_BROKEN = False
MANAGEMENT_ROLE_ALIASES = {"management", "admin", "hr"}
POLICY_PRIORITY_TERMS = {
    "benefits",
    "carry",
    "casual",
    "code",
    "conveyance",
    "confidentiality",
    "conduct",
    "data",
    "employee",
    "employees",
    "encash",
    "encashment",
    "expense",
    "expenses",
    "forward",
    "hr",
    "leave",
    "limit",
    "maternity",
    "maximum",
    "minimum",
    "policy",
    "privilege",
    "privacy",
    "remote",
    "reimbursement",
    "sick",
    "travel",
    "unwell",
    "unused",
    "workstation",
}
POLICY_PRIORITY_PHRASES = (
    "carry forward",
    "carry forward limit",
    "casual leave",
    "code of conduct",
    "conveyance reimbursement",
    "domestic travel",
    "expense reimbursement",
    "employee policy",
    "hr policy",
    "leave policy",
    "leave carry forward",
    "leave encashment",
    "leave travel allowance",
    "leave travel concession",
    "leave without pay",
    "loss of pay",
    "maternity leave",
    "maximum leave",
    "prior approval",
    "prior consent",
    "privilege leave",
    "purpose of",
    "confidentiality integrity availability",
    "data privacy",
    "data protection",
    "ethical behavior",
    "ethical behaviour",
    "information security",
    "sick leave",
    "work from home",
    "travel allowance",
    "travel reimbursement",
    "unused casual",
    "unused sick",
    "unused leave",
)
DOCUMENT_PRIORITY_HINTS = {
    "leave": ("leave policy", "leave_policy", "leave and holiday policy", "holiday policy"),
    "password": ("security policy", "securitypolicy", "password policy", "security", "credentials"),
    "reimbursement": ("hr policy", "leave policy", "travel", "allowance", "benefits"),
    "security": ("security policy", "securitypolicy", "password policy", "security"),
    "travel": ("hr policy", "leave policy", "travel", "allowance", "benefits"),
    "it": ("it policy", "it-policy", "technology policy", "technology", "information technology"),
    "privacy": ("data privacy", "privacy policy", "security policy", "information security"),
    "confidentiality": ("security policy", "information security", "data privacy", "confidentiality"),
    "workstation": ("security policy", "information security", "workstation security"),
    "remote": ("work from home", "remote work", "wfh"),
    "home": ("work from home", "remote work", "wfh"),
    "working": ("work from home", "remote work", "wfh"),
    "conduct": ("code of conduct", "ethical conduct", "ethics", "compliance"),
    "code": ("code of conduct", "ethical conduct", "ethics", "compliance"),
    "expense": ("hr policy", "travel", "reimbursement", "benefits"),
}
PREFERRED_SECTION_TERMS = (
    "definition",
    "definitions",
    "entitlement",
    "entitlements",
    "eligibility",
    "leave type",
    "leave types",
    "policy definition",
    "policy",
    "scope",
    "purpose",
)
REDUCED_SECTION_TERMS = (
    "procedure",
    "procedures",
    "approval",
    "approval workflow",
    "workflow",
    "disclaimer",
    "appendix",
)
QUERY_EXPANSION_MAP = {
    "it": ("technology", "security", "policy", "information", "access"),
    "leave": ("hr", "policy", "employee", "vacation", "maternity", "entitlement", "privilege", "carry", "forward"),
    "calculated": ("calculation", "pro", "rata", "date", "joins", "january", "december"),
    "vacation": ("hr", "policy", "leave", "employee"),
    "join": ("joins", "joining", "organization", "date", "january", "december", "pro", "rata", "leave"),
    "joined": ("joins", "joining", "organization", "date", "january", "december", "pro", "rata", "leave"),
    "joining": ("joins", "organization", "date", "january", "december", "pro", "rata", "leave"),
    "mid": ("joins", "organization", "date", "january", "december", "pro", "rata", "leave"),
    "midyear": ("joins", "organization", "date", "january", "december", "pro", "rata", "leave"),
    "maternity": ("hr", "policy", "leave", "employee"),
    "types": ("classification", "description", "privilege", "casual", "sick", "maternity", "paternity", "bereavement", "relocation", "loss", "pay"),
    "encash": ("leave", "policy", "encashment"),
    "encashed": ("leave", "policy", "encash", "encashment"),
    "encashment": ("leave", "policy", "encash"),
    "carry": ("leave", "policy", "forward", "limit"),
    "forward": ("leave", "policy", "carry", "limit"),
    "privilege": ("leave", "policy", "hr", "employee", "annual"),
    "purpose": ("leave", "policy", "objective", "scope"),
    "pto": ("hr", "policy", "leave"),
    "payroll": ("hr", "policy", "employee", "salary"),
    # Leave exhaustion / loss-of-pay synonyms — bridges user vocabulary to document terms
    "exhausted": ("leave", "loss", "pay", "without", "lop", "privilege", "casual", "sick", "carry"),
    "exhaust": ("leave", "loss", "pay", "without", "lop", "privilege", "casual", "sick"),
    "balance": ("leave", "privilege", "casual", "sick", "carry", "forward", "unused", "lapse"),
    "balances": ("leave", "privilege", "casual", "sick", "carry", "forward", "unused", "lapse"),
    "casual": ("leave", "sick", "annual", "entitlement", "lapse"),
    "sick": ("leave", "casual", "unwell", "illness", "entitlement", "lapse"),
    "unused": ("leave", "lapse", "carry", "forward", "casual", "sick", "privilege"),
    "lapse": ("leave", "unused", "casual", "sick", "end", "year", "forfeit"),
    "forfeit": ("leave", "unused", "lapse", "casual", "sick"),
    "unwell": ("sick", "sick leave", "medical leave", "illness", "medical", "health"),
    "combine": ("holiday", "holidays", "prefix", "suffix", "leave"),
    "combined": ("holiday", "holidays", "prefix", "suffix", "leave"),
    "prefix": ("prefixed", "holiday", "holidays", "leave"),
    "prefixed": ("prefix", "holiday", "holidays", "leave"),
    "suffix": ("suffixed", "holiday", "holidays", "leave"),
    "suffixed": ("suffix", "holiday", "holidays", "leave"),
    "lop": ("loss", "pay", "leave", "without", "hr", "approval"),
    "unpaid": ("leave", "loss", "pay", "without", "lop", "hr"),
    "before": ("prior", "approval", "advance", "leave", "application"),
    "approval": ("prior", "leave", "manager", "line", "application", "hr"),
    "apply": ("leave", "application", "prior", "approval", "hr", "system"),
    "password": ("security", "policy", "credentials", "authentication", "access", "definition"),
    "passwords": ("security", "policy", "credentials", "authentication", "access", "definition"),
    "credential": ("security", "policy", "password", "authentication", "access"),
    "credentials": ("security", "policy", "password", "authentication", "access"),
    "security": ("security", "policy", "information", "confidentiality", "integrity", "availability", "access"),
    "confidentiality": ("security", "privacy", "information", "integrity", "availability"),
    "integrity": ("security", "information", "confidentiality", "availability"),
    "availability": ("security", "information", "confidentiality", "integrity"),
    "privacy": ("data", "security", "confidentiality", "unauthorized", "access"),
    "workstation": ("security", "confidentiality", "acceptable", "use"),
    "remote": ("work", "home", "productivity", "confidentiality"),
    "home": ("work", "remote", "productivity", "discipline"),
    "working": ("work", "home", "remote", "productivity", "discipline", "standards"),
    "wfh": ("work", "home", "remote", "productivity"),
    "code": ("conduct", "ethics", "ethical", "compliance"),
    "conduct": ("ethics", "ethical", "compliance", "guidelines"),
    "ethical": ("ethics", "conduct", "compliance"),
    "violation": ("disciplinary", "action", "compliance", "guidelines"),
    "violated": ("disciplinary", "action", "compliance", "guidelines"),
    "login": ("security", "policy", "password", "authentication", "access"),
    "travel": ("policy", "reimbursement", "expense", "benefits", "conveyance", "allowance"),
    "reimbursement": ("policy", "travel", "expense", "finance", "claim", "approval", "allowance"),
    "reimburse": ("policy", "travel", "expense", "benefits", "allowance"),
    "reimbursed": ("policy", "travel", "expense", "finance", "claim", "approval"),
    "approval": ("approval workflow", "manager approval", "prior approval", "request"),
    "approvals": ("approval workflow", "manager approval", "prior approval", "request"),
    "approve": ("approval workflow", "manager approval", "prior approval", "request"),
    "approved": ("approval workflow", "manager approval", "prior approval", "request"),
    "request": ("approval", "approval workflow", "manager approval"),
    "requests": ("approval", "approval workflow", "manager approval"),
    "expense": ("policy", "travel", "reimbursement", "benefits"),
    "expenses": ("policy", "travel", "reimbursement", "benefits"),
    "conveyance": ("policy", "travel", "reimbursement", "expense", "allowance"),
    "holiday": ("hr", "policy", "leave", "employee"),
    "holidays": ("hr", "policy", "leave", "employee"),
}
POLICY_DOMAIN_TERMS = {
    "hr": frozenset(
        {
            "attendance",
            "carry",
            "forward",
            "holiday",
            "holidays",
            "hr",
            "leave",
            "maternity",
            "payroll",
            "privilege",
            "casual",
            "sick",
            "unused",
            "lapse",
            "lop",
            "unwell",
            "vacation",
        }
    ),
    "benefits": frozenset(
        {
            "allowance",
            "allowances",
            "benefit",
            "benefits",
            "conveyance",
            "expense",
            "expenses",
            "fare",
            "lta",
            "ltc",
            "reimburse",
            "reimbursed",
            "reimbursement",
            "travel",
        }
    ),
    "finance": frozenset(
        {
            "allowance",
            "allowances",
            "claim",
            "claims",
            "conveyance",
            "expense",
            "expenses",
            "fare",
            "finance",
            "reimburse",
            "reimbursed",
            "reimbursement",
            "travel",
        }
    ),
    "workflow": frozenset(
        {
            "approval",
            "approvals",
            "approve",
            "approved",
            "consent",
            "manager",
            "prior",
            "request",
            "requests",
            "workflow",
        }
    ),
    "security": frozenset(
        {
            "access",
            "authentication",
            "availability",
            "asset",
            "assets",
            "confidentiality",
            "credential",
            "credentials",
            "data",
            "integrity",
            "technology",
            "information",
            "it",
            "login",
            "password",
            "passwords",
            "privacy",
            "protect",
            "protecting",
            "protection",
            "security",
            "unauthorized",
            "workstation",
        }
    ),
    "remote_work": frozenset(
        {
            "discipline",
            "home",
            "productivity",
            "remote",
            "standards",
            "telework",
            "wfh",
            "work",
            "working",
        }
    ),
    "compliance": frozenset(
        {
            "code",
            "conduct",
            "compliance",
            "comply",
            "disciplinary",
            "ethic",
            "ethical",
            "ethics",
            "guideline",
            "guidelines",
            "violation",
            "violated",
        }
    ),
}
DOMAIN_SCOPED_EXPANSION_REGISTRY = {
    "hr": (
        "casual leave",
        "leave request",
        "leave without pay",
        "privilege leave",
        "sick leave",
    ),
    "finance": (
        "conveyance reimbursement",
        "expense reimbursement",
        "reimbursement approval",
        "reimbursement claim",
        "travel reimbursement",
    ),
    "workflow": (
        "approval workflow",
        "manager approval",
        "prior approval",
        "request approval",
    ),
    "security": (
        "access control",
        "confidentiality",
        "data privacy",
        "encryption",
        "information assets",
        "information security",
        "threat",
        "unauthorized access",
    ),
    "remote_work": (
        "remote work",
        "work from home",
        "working from home",
    ),
    "compliance": (
        "code of conduct",
        "disciplinary action",
        "ethical behaviour",
        "ethical behavior",
    ),
}
GENERIC_RELEVANCE_TERMS = {
    "according",
    "allow",
    "allowed",
    "annually",
    "annual",
    "answer",
    "approximately",
    "day",
    "days",
    "document",
    "documents",
    "follow",
    "following",
    "give",
    "given",
    # NOTE: "happen"/"happens" intentionally NOT in GENERIC_RELEVANCE_TERMS —
    # they are meaningful in policy questions like "What happens if leave is exhausted?"
    # and must not be suppressed from keyword scoring.
    "important",
    "many",
    "must",
    "need",
    "number",
    "organization",
    "page",
    "pages",
    "part",
    "per",
    "provided",
    "provide",
    "take",
    # NOTE: "purpose" intentionally NOT in GENERIC_RELEVANCE_TERMS —
    # it is a meaningful term in "purpose of the leave policy" queries
    # and must not be suppressed from scoring.
    "required",
    "section",
    "show",
    "type",
    "used",
    "what",
    "when",
    "where",
    "which",
    "who",
    "year",
    "years",
}
QUERY_STOPWORDS = {
    "according",
    "about",
    "allowed",
    "annual",
    "annually",
    "are",
    "day",
    "days",
    "does",
    "from",
    "have",
    "how",
    "important",
    "into",
    "many",
    "number",
    "only",
    "organization",
    "per",
    "provide",
    "provided",
    "section",
    "take",
    "tell",
    "that",
    "the",
    "their",
    "there",
    "these",
    "this",
    "type",
    "used",
    "what",
    "when",
    "where",
    "which",
    "why",
    "with",
    "year",
    "years",
    "your",
}
FOCUS_PHRASE_STOPWORDS = {
    "about",
    "are",
    "count",
    "does",
    "from",
    "have",
    "how",
    "into",
    "is",
    "many",
    "number",
    "only",
    "tell",
    "that",
    "the",
    "their",
    "there",
    "these",
    "this",
    "what",
    "when",
    "where",
    "which",
    "with",
    "your",
}
FOCUS_PHRASE_GENERIC_TERMS = {
    "allowed",
    "count",
    "day",
    "days",
    "many",
    "number",
}
RETRIEVAL_EMPTY_MESSAGE = "Not found in document"
NO_RELEVANT_INFORMATION_MESSAGE = "Not found in document"
SMALL_TALK_REDIRECT_MESSAGE = "Hello! Please ask a document-related question."
MIN_COMBINED_SCORE_THRESHOLD = min(
    max(float(os.getenv("MIN_COMBINED_SCORE_THRESHOLD", "0.32")), 0.0),
    1.0,
)
MIN_ABSOLUTE_SCORE = min(max(float(os.getenv("MIN_ABSOLUTE_SCORE", "0.30")), 0.0), 1.0)
MIN_VECTOR_SIMILARITY = min(max(float(os.getenv("MIN_VECTOR_SIMILARITY", "0.60")), 0.0), 1.0)
MIN_RELEVANT_ANSWER_SCORE = min(max(float(os.getenv("MIN_RELEVANT_ANSWER_SCORE", "0.40")), 0.0), 1.0)
VECTOR_SEARCH_TIMEOUT_SECONDS = max(float(os.getenv("VECTOR_SEARCH_TIMEOUT_SECONDS", "8.0")), 0.1)
QUERY_VECTOR_TIMEOUT_SECONDS = max(float(os.getenv("QUERY_VECTOR_TIMEOUT_SECONDS", "8.0")), 0.1)
RECURSIVE_REFINEMENT_TIMEOUT_SECONDS = max(
    float(os.getenv("RECURSIVE_REFINEMENT_TIMEOUT_SECONDS", "1.0")),
    0.1,
)
CONTEXT_BUILD_TIMEOUT_SECONDS = max(
    float(os.getenv("CONTEXT_BUILD_TIMEOUT_SECONDS", "0.2")),
    0.05,
)
LEXICAL_FALLBACK_TIMEOUT_SECONDS = max(float(os.getenv("LEXICAL_FALLBACK_TIMEOUT_SECONDS", "1.0")), 0.1)
HYBRID_RECURSIVE_ENABLED = str(os.getenv("HYBRID_RECURSIVE_ENABLED", "true")).strip().lower() not in {
    "0",
    "false",
    "no",
}
LLM_MAX_RETRIES = max(int(os.getenv("LLM_MAX_RETRIES", "2")), 0)
QUERY_TIMEOUT_EXECUTOR = ThreadPoolExecutor(
    max_workers=max(2, min(8, int(os.getenv("RAG_QUERY_WORKERS", "4"))))
)
PREPROCESSING_EXECUTOR = ThreadPoolExecutor(
    max_workers=max(2, min(8, int(os.getenv("RAG_PREPROCESSING_WORKERS", "4"))))
)
DOCUMENT_RUNTIME_CACHE_TTL_SECONDS = max(int(os.getenv("DOCUMENT_RUNTIME_CACHE_TTL_SECONDS", "300")), 60)
VECTOR_INFO_CACHE_TTL_SECONDS = max(int(os.getenv("VECTOR_INFO_CACHE_TTL_SECONDS", "300")), 60)
ANSWER_CACHE_TTL_SECONDS = max(int(os.getenv("ANSWER_CACHE_TTL_SECONDS", "21600")), 60)
ANSWER_CACHE_MAX_ITEMS = max(int(os.getenv("ANSWER_CACHE_MAX_ITEMS", "512")), 32)
MAX_VECTOR_RESULTS = max(int(os.getenv("MAX_VECTOR_RESULTS", "5")), 1)
MAX_RERANK_CANDIDATES = max(int(os.getenv("MAX_RERANK_CANDIDATES", str(TOP_K_CANDIDATES))), TOP_K_RESULTS)
MAX_CHUNKS_TO_LLM = 5
FINAL_CONTEXT_CHUNKS = max(1, min(int(os.getenv("FINAL_CONTEXT_CHUNKS", str(min(TOP_K_RESULTS, MAX_CHUNKS_TO_LLM)))), MAX_CHUNKS_TO_LLM))
MAX_CONTEXT_CHUNKS = FINAL_CONTEXT_CHUNKS
MIN_SEMANTIC_RELEVANCE = min(max(float(os.getenv("MIN_SEMANTIC_RELEVANCE", "0.5")), 0.0), 1.0)
NEAR_DUPLICATE_SIMILARITY_THRESHOLD = min(
    max(float(os.getenv("NEAR_DUPLICATE_SIMILARITY_THRESHOLD", "0.92")), 0.80),
    0.999,
)
FINAL_CONTEXT_SIMILARITY_THRESHOLD = min(
    max(float(os.getenv("FINAL_CONTEXT_SIMILARITY_THRESHOLD", "0.88")), 0.50),
    0.999,
)
MAX_FINAL_CHUNKS_PER_PAGE = max(1, int(os.getenv("MAX_FINAL_CHUNKS_PER_PAGE", "1")))
MAX_FINAL_CHUNKS_PER_DOCUMENT = max(1, int(os.getenv("MAX_FINAL_CHUNKS_PER_DOCUMENT", "2")))
DIVERSITY_MMR_LAMBDA = min(max(float(os.getenv("DIVERSITY_MMR_LAMBDA", "0.72")), 0.0), 1.0)
MIN_DIVERSE_CHUNKS = max(3, min(int(os.getenv("MIN_DIVERSE_CHUNKS", "3")), FINAL_CONTEXT_CHUNKS))
RERANKER_ENABLED = str(os.getenv("RAG_RERANKER_ENABLED", "true")).strip().lower() not in {
    "0",
    "false",
    "no",
}
RERANKER_MODEL_NAME = (
    os.getenv("RAG_RERANKER_MODEL_NAME", "cross-encoder/ms-marco-MiniLM-L-6-v2").strip()
    or "cross-encoder/ms-marco-MiniLM-L-6-v2"
)
RERANKER_LOCAL_MODEL_PATH = (
    _env_str("LOCAL_MODEL_PATH")
    or _env_str("RERANKER_LOCAL_MODEL_PATH")
    or _env_str("RAG_RERANKER_LOCAL_MODEL_PATH")
    or str(Path("backend/models/reranker"))
)
if os.getenv("ALLOW_REMOTE_DOWNLOADS") is not None:
    ALLOW_REMOTE_DOWNLOADS = _env_bool("ALLOW_REMOTE_DOWNLOADS", False)
elif os.getenv("ALLOW_REMOTE_MODEL_DOWNLOADS") is not None:
    ALLOW_REMOTE_DOWNLOADS = _env_bool("ALLOW_REMOTE_MODEL_DOWNLOADS", False)
else:
    ALLOW_REMOTE_DOWNLOADS = _env_bool("RAG_RERANKER_ALLOW_DOWNLOAD", False)
RERANKER_ALLOW_DOWNLOAD = ALLOW_REMOTE_DOWNLOADS and not _env_bool("POLICYGPT_OFFLINE_MODE", False)
RERANKER_LOAD_TIMEOUT_SECONDS = max(
    _env_float(
        "RAG_RERANKER_LOAD_TIMEOUT_SECONDS",
        _env_float("RERANKER_LOAD_TIMEOUT_SECONDS", 30.0),
    ),
    1.0,
)
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
LEXICAL_FALLBACK_LIMIT = max(int(os.getenv("LEXICAL_FALLBACK_LIMIT", "20")), 1)
MAX_CONTEXT_TOKENS = 1500
CONTEXT_MAX_PROMPT_TOKENS = min(max(int(os.getenv("CONTEXT_MAX_PROMPT_TOKENS", str(MAX_CONTEXT_TOKENS))), 256), MAX_CONTEXT_TOKENS)
CONTEXT_PREVIEW_CHARS = max(int(os.getenv("CONTEXT_PREVIEW_CHARS", "300")), 100)
RETRIEVAL_WARNING_MS = max(float(os.getenv("RETRIEVAL_WARNING_MS", "3000")), 500.0)
RETRIEVAL_TIMEOUT_SECONDS = max(float(os.getenv("RETRIEVAL_TIMEOUT_SECONDS", "3")), 1.0)
RETRIEVAL_CACHE_TTL_SECONDS = max(int(os.getenv("RETRIEVAL_CACHE_TTL_SECONDS", "3600")), 30)
QUERY_RESULT_CACHE_TTL_SECONDS = max(int(os.getenv("QUERY_RESULT_CACHE_TTL_SECONDS", "3600")), 30)
QUERY_RESULT_CACHE_MAX_ITEMS = max(int(os.getenv("QUERY_RESULT_CACHE_MAX_ITEMS", "256")), 32)
POLL_RESPONSE_CACHE_TTL_SECONDS = max(float(os.getenv("POLL_RESPONSE_CACHE_TTL_SECONDS", "2")), 0.5)
LLM_TIMEOUT_SECONDS = max(_env_float("LLM_TIMEOUT", _env_float("LLM_TIMEOUT_SECONDS", 45.0)), 1.0)
LLM_REQUEST_TIMEOUT_SECONDS = max(_env_float("LLM_REQUEST_TIMEOUT_SECONDS", LLM_TIMEOUT_SECONDS), 1.0)
LLM_HEALTH_TIMEOUT_SECONDS = max(_env_float("LLM_HEALTH_TIMEOUT_SECONDS", 5.0), 1.0)
LLM_HEALTH_MAX_TOKENS = max(_env_int("LLM_HEALTH_MAX_TOKENS", 128), 1)
LLM_MAX_TOKENS = max(_env_int("LLM_MAX_TOKENS", _env_int("LLM_MAX_OUTPUT_TOKENS", 300)), 1)
LLM_MAX_OUTPUT_TOKENS = max(LLM_MAX_TOKENS, 128)
# Keep generation grounded while allowing complete policy prose.
LLM_TEMPERATURE = _env_float("LLM_TEMPERATURE", 0.2)
LLM_TOP_P = _env_float("LLM_TOP_P", 1.0)
