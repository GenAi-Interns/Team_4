import re
from dataclasses import dataclass
from functools import lru_cache

from . import config
from .logging_utils import log_event
from .normalization import cached_normalize_text, normalize_text
from .query_normalizer import normalize_query_for_retrieval

_SMALL_TALK_EXACT_MATCHES = {
    "good day",
    "good afternoon",
    "good evening",
    "good morning",
    "hello",
    "hello there",
    "how are you",
    "how are you doing",
    "how is it going",
    "hey",
    "hey there",
    "hi",
    "hi there",
    "thank you",
    "thanks",
    "thanks a lot",
}
_SMALL_TALK_PREFIXES = (
    "good day ",
    "good afternoon ",
    "good evening ",
    "good morning ",
    "hello ",
    "how are you ",
    "how is it going ",
    "hey ",
    "hi ",
    "thank you ",
    "thanks ",
)


def extract_terms(value: str):
    short_allowlist = {"hr", "it"}
    return [
        term
        for term in normalize_text(value).split()
        if len(term) > 2 or term in short_allowlist
    ]


def significant_terms(value: str):
    return [term for term in extract_terms(value) if term not in config.QUERY_STOPWORDS]


_AGGRESSIVE_LEAVE_EXPANSION_TERMS = {"carry", "forward", "encash", "encashment", "limit", "privilege", "entitlement"}
_GENERIC_LEAVE_QUERY_TERMS = {"leave", "policy", "employee", "employees", "hr"}
_HEALTH_LEAVE_QUERY_TERMS = {"health", "ill", "illness", "medical", "sick", "unwell"}
_HEALTH_LEAVE_EXPANSION_TERMS = {"sick", "sick leave", "medical", "medical leave", "illness", "health", "unwell"}
_LEAVE_EXPANSION_CONFIDENCE_THRESHOLD = 0.75
_DOMAIN_GENERIC_EXPANSIONS = {
    "action",
    "definition",
    "disciplinary",
    "employee",
    "employees",
    "objective",
    "policy",
    "scope",
}
_INTENT_CATEGORY_TERMS = {
    "security": {
        "access",
        "acceptable",
        "authentication",
        "availability",
        "confidentiality",
        "credential",
        "credentials",
        "integrity",
        "information",
        "it",
        "password",
        "passwords",
        "privacy",
        "protect",
        "protecting",
        "protection",
        "security",
        "unauthorized",
        "workstation",
        "data",
        "asset",
        "assets",
    },
    "hr": {"employee", "employees", "hr", "policy"},
    "leave": {
        "balance",
        "balances",
        "casual",
        "encash",
        "encashment",
        "exhausted",
        "forward",
        "holiday",
        "holidays",
        "health",
        "illness",
        "leave",
        "medical",
        "privilege",
        "sick",
        "unused",
        "unwell",
    },
    "reimbursement": {
        "allowance",
        "allowances",
        "benefit",
        "benefits",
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
    },
    "approval": {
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
    },
    "compliance": {
        "behavior",
        "behaviour",
        "code",
        "comply",
        "compliance",
        "conduct",
        "disciplinary",
        "ethical",
        "ethics",
        "guidelines",
        "violation",
        "violated",
    },
    "remote_work": {"discipline", "home", "productivity", "remote", "standards", "wfh", "work", "working"},
    "payroll": {"pay", "payroll", "salary", "wage", "wages"},
    "policy": {"objective", "policy", "purpose", "scope"},
}
_INTENT_ALLOWED_DOMAIN = {
    "security": {"security"},
    "leave": {"hr"},
    "hr": {"hr", "benefits"},
    "reimbursement": {"finance", "benefits", "workflow"},
    "approval": {"workflow", "hr", "finance"},
    "payroll": {"hr"},
    "remote_work": {"remote_work", "security"},
    "compliance": {"compliance"},
}
_INTENT_DOMAIN = {
    "security": "security",
    "leave": "hr",
    "hr": "hr",
    "reimbursement": "finance",
    "approval": "workflow",
    "payroll": "hr",
    "remote_work": "remote_work",
    "compliance": "compliance",
}
_INTENT_DOMAINS = {
    "security": ("security",),
    "leave": ("hr",),
    "hr": ("hr",),
    "reimbursement": ("finance",),
    "approval": ("workflow",),
    "payroll": ("hr",),
    "remote_work": ("remote_work", "security"),
    "compliance": ("compliance",),
}
_DOMAIN_CLASSIFICATION_IGNORE_TERMS = {"employee", "employees", "policy"}


@dataclass(frozen=True)
class RetrievalIntentState:
    primary_intent: str
    secondary_intents: list[str]
    domains: list[str]
    confidence_scores: dict

    @property
    def all_intents(self) -> tuple[str, ...]:
        return tuple(
            intent
            for intent in (self.primary_intent, *tuple(self.secondary_intents or ()))
            if intent and intent != "generic"
        )


FINANCE_TERMS = {
    "reimbursement": (
        "expense reimbursement",
        "travel reimbursement",
        "claim",
        "allowance",
    )
}

HR_TERMS = {
    "leave": (
        "casual leave",
        "sick leave",
        "leave request",
    )
}

WORKFLOW_TERMS = {
    "approval": (
        "manager approval",
        "approval workflow",
        "prior approval",
    )
}

_INTENT_EXPANSION_REGISTRY = {
    "reimbursement": FINANCE_TERMS,
    "leave": HR_TERMS,
    "approval": WORKFLOW_TERMS,
}


def _confidence_from_score(score: float) -> float:
    if score <= 0.0:
        return 0.0
    return round(min(0.99, 0.45 + (float(score) * 0.12)), 2)


def _intent_domains(intent_category: str) -> tuple[str, ...]:
    return tuple(_INTENT_DOMAINS.get(str(intent_category or "").strip().lower(), ()))


def classify_query_intents(query_terms, normalized_question: str = "") -> dict[str, object]:
    normalized_terms = {
        str(term or "").strip().lower()
        for term in (query_terms or ())
        if str(term or "").strip()
    }
    normalized_question = cached_normalize_text(normalized_question or " ".join(sorted(normalized_terms)))
    scores = {category: 0.0 for category in _INTENT_CATEGORY_TERMS}

    for category, terms in _INTENT_CATEGORY_TERMS.items():
        scores[category] += sum(1.0 for term in normalized_terms if term in terms)

    phrase_boosts = (
        ("security", ("information security", "information assets", "access control", "acceptable use", "data privacy")),
        ("remote_work", ("work from home", "remote work", "working from home")),
        ("leave", ("casual leave", "sick leave", "privilege leave", "leave without pay")),
        ("reimbursement", ("expense reimbursement", "travel reimbursement", "conveyance reimbursement", "reimbursement claim", "reimbursement approval")),
        ("approval", ("manager approval", "prior approval", "approval workflow", "request approval", "reimbursement approval")),
        ("compliance", ("disciplinary action", "code of conduct", "policy violated")),
    )
    for category, phrases in phrase_boosts:
        if any(phrase in normalized_question for phrase in phrases):
            scores[category] += 3.0

    if "privacy" in normalized_terms or "confidentiality" in normalized_terms:
        scores["security"] += 2.0
    if "home" in normalized_terms and ("work" in normalized_terms or "working" in normalized_terms):
        scores["remote_work"] += 2.0
    if "leave" in normalized_terms:
        scores["leave"] += 2.0
    if {"reimbursement", "reimburse", "expense", "expenses", "claim", "claims"} & normalized_terms:
        scores["reimbursement"] += 3.0
    if {"approval", "approvals", "approve", "approved"} & normalized_terms:
        scores["approval"] += 2.0
    if "request" in normalized_terms or "requests" in normalized_terms:
        scores["approval"] += 0.8
    if (
        {"reimbursement", "reimburse", "expense", "expenses", "claim", "claims"} & normalized_terms
        and {"approval", "approvals", "approve", "approved", "request", "requests"} & normalized_terms
    ):
        scores["reimbursement"] += 1.25

    primary_priority = {
        "reimbursement": 0,
        "leave": 1,
        "approval": 2,
        "security": 3,
        "remote_work": 4,
        "compliance": 5,
        "payroll": 6,
        "hr": 7,
        "policy": 8,
    }
    ranked_scores = sorted(scores.items(), key=lambda item: (-item[1], primary_priority.get(item[0], 99), item[0]))
    primary_intent, primary_score = ranked_scores[0]
    if primary_score <= 0.0:
        return {
            "primary_intent": "generic",
            "secondary_intents": (),
            "domains": (),
            "confidence_scores": {},
            "intent_weights": {},
        }

    selected = [
        (intent, score)
        for intent, score in ranked_scores
        if score > 0.0 and (score >= 1.5 or score >= primary_score * 0.45)
    ]
    if primary_intent == "hr" and any(intent in {"leave", "reimbursement", "approval"} for intent, _score in selected):
        selected = [(intent, score) for intent, score in selected if intent != "hr"]
        if selected:
            primary_intent, primary_score = selected[0]

    confidence_scores = {
        intent: _confidence_from_score(score)
        for intent, score in selected
    }
    total_confidence = sum(confidence_scores.values()) or 1.0
    intent_weights = {
        intent: round(float(confidence / total_confidence), 4)
        for intent, confidence in confidence_scores.items()
    }
    domains = []
    for intent, _score in selected:
        for domain in _intent_domains(intent):
            if domain not in domains:
                domains.append(domain)

    return {
        "primary_intent": primary_intent,
        "secondary_intents": tuple(intent for intent, _score in selected if intent != primary_intent),
        "domains": tuple(domains),
        "confidence_scores": confidence_scores,
        "intent_weights": intent_weights,
    }


def freeze_intent_state(classification: dict[str, object] | RetrievalIntentState | None) -> RetrievalIntentState:
    if isinstance(classification, RetrievalIntentState):
        return classification

    classification = dict(classification or {})
    primary_intent = str(classification.get("primary_intent") or "generic").strip().lower() or "generic"
    secondary_intents = [
        str(intent or "").strip().lower()
        for intent in (classification.get("secondary_intents") or ())
        if str(intent or "").strip()
    ]
    domains = [
        str(domain or "").strip().lower()
        for domain in (classification.get("domains") or ())
        if str(domain or "").strip()
    ]
    confidence_scores = {
        str(intent or "").strip().lower(): float(score or 0.0)
        for intent, score in dict(classification.get("confidence_scores") or {}).items()
        if str(intent or "").strip()
    }
    return RetrievalIntentState(
        primary_intent=primary_intent,
        secondary_intents=list(dict.fromkeys(secondary_intents)),
        domains=list(dict.fromkeys(domains)),
        confidence_scores=confidence_scores,
    )


def intent_state_payload(intent_state: RetrievalIntentState) -> dict[str, object]:
    return {
        "primary_intent": intent_state.primary_intent,
        "secondary_intents": list(intent_state.secondary_intents or []),
        "domains": list(intent_state.domains or []),
        "confidence_scores": dict(intent_state.confidence_scores or {}),
    }


def classify_query_intent_category(query_terms, normalized_question: str = "") -> str:
    classification = classify_query_intents(query_terms, normalized_question)
    return str(classification.get("primary_intent") or "generic")


def _domain_for_intent(intent_category: str) -> str:
    return _INTENT_DOMAIN.get(str(intent_category or "").strip().lower(), "")


def _term_domains(term: str) -> set[str]:
    normalized_term = str(term or "").strip().lower()
    return {
        domain
        for domain, domain_terms in config.POLICY_DOMAIN_TERMS.items()
        if normalized_term in domain_terms
    }


def _classify_policy_domain(query_terms, normalized_question: str = "") -> str:
    normalized_terms = {
        str(term or "").strip().lower()
        for term in (query_terms or ())
        if str(term or "").strip()
    }
    domain_scores = {domain: 0 for domain in config.POLICY_DOMAIN_TERMS}
    for term in normalized_terms:
        if term in _DOMAIN_CLASSIFICATION_IGNORE_TERMS:
            continue
        for domain in _term_domains(term):
            domain_scores[domain] = domain_scores.get(domain, 0) + 1

    normalized_question = cached_normalize_text(normalized_question or " ".join(sorted(normalized_terms)))
    if (
        "information security" in normalized_question
        or "data privacy" in normalized_question
        or "data protection" in normalized_question
        or {"password", "privacy", "confidentiality", "integrity", "availability", "security", "unauthorized", "data", "assets", "asset", "protecting", "protection"} & normalized_terms
    ):
        domain_scores["security"] = domain_scores.get("security", 0) + 4
    if {
        "leave",
        "payroll",
        "attendance",
        "casual",
        "sick",
        "privilege",
        "holiday",
        "holidays",
        "unused",
        "lapse",
        "exhausted",
        "balance",
        "balances",
        "health",
        "illness",
        "medical",
        "unwell",
    } & normalized_terms:
        domain_scores["hr"] = domain_scores.get("hr", 0) + 4
    if (
        "work from home" in normalized_question
        or "working from home" in normalized_question
        or "remote work" in normalized_question
        or ("home" in normalized_terms and ("work" in normalized_terms or "working" in normalized_terms))
    ):
        domain_scores["remote_work"] = domain_scores.get("remote_work", 0) + 4
    if (
        "code of conduct" in normalized_question
        or {"code", "conduct", "ethical", "ethics", "compliance", "disciplinary", "violation", "violated"} & normalized_terms
    ):
        domain_scores["compliance"] = domain_scores.get("compliance", 0) + 4
    if {"travel", "reimbursement", "reimburse", "reimbursed", "expense", "expenses", "claim", "claims", "conveyance"} & normalized_terms:
        domain_scores["finance"] = domain_scores.get("finance", 0) + 4
        domain_scores["benefits"] = domain_scores.get("benefits", 0) + 2
    if {"approval", "approvals", "approve", "approved", "request", "requests", "manager", "prior", "consent", "workflow"} & normalized_terms:
        domain_scores["workflow"] = domain_scores.get("workflow", 0) + 4

    best_domain, best_score = max(domain_scores.items(), key=lambda item: item[1])
    return best_domain if best_score > 0 else ""


def _expansion_allowed_for_domain(term: str, expanded_term: str, intent_domain: str) -> bool:
    return _expansion_allowed_for_domains(term, expanded_term, (intent_domain,) if intent_domain else ())


def _expansion_allowed_for_domains(term: str, expanded_term: str, intent_domains) -> bool:
    normalized_domains = {
        str(domain or "").strip().lower()
        for domain in (intent_domains or ())
        if str(domain or "").strip()
    }
    if not normalized_domains:
        return True
    normalized_expansion = str(expanded_term or "").strip().lower()
    if not normalized_expansion or normalized_expansion in _DOMAIN_GENERIC_EXPANSIONS:
        return True
    expansion_domains = _term_domains(normalized_expansion)
    if not expansion_domains:
        return True
    if expansion_domains & normalized_domains:
        return True
    if normalized_domains == {"security"}:
        return expansion_domains <= {"security"}
    if "hr" in normalized_domains and expansion_domains <= {"hr", "workflow"}:
        return True
    if "finance" in normalized_domains and expansion_domains <= {"finance", "benefits", "workflow"}:
        return True
    if "workflow" in normalized_domains and expansion_domains <= {"workflow", "hr", "finance", "benefits"}:
        return True
    if "benefits" in normalized_domains:
        return "security" not in expansion_domains and normalized_expansion not in {"leave", "payroll", "attendance"}
    return False


def _expansion_allowed_for_intent(expanded_term: str, intent_category: str) -> bool:
    if not intent_category or intent_category == "generic":
        return True

    normalized_expansion = str(expanded_term or "").strip().lower()
    if not normalized_expansion or normalized_expansion in _DOMAIN_GENERIC_EXPANSIONS:
        return True

    expansion_domains = _term_domains(normalized_expansion)
    allowed_domains = _INTENT_ALLOWED_DOMAIN.get(intent_category, set())
    if expansion_domains and allowed_domains and not (expansion_domains & allowed_domains):
        return False

    for category, category_terms in _INTENT_CATEGORY_TERMS.items():
        if category == intent_category:
            continue
        if normalized_expansion not in category_terms:
            continue
        if intent_category == "security" and category in {"hr", "leave", "payroll"}:
            return False
        if intent_category in {"leave", "hr", "payroll"} and category == "security":
            return False
        if intent_category == "remote_work" and category in {"leave", "payroll"}:
            return False
    return True


def _allow_aggressive_leave_expansion(query_terms) -> bool:
    normalized_terms = tuple(str(term or "").strip().lower() for term in (query_terms or ()) if str(term or "").strip())
    if _HEALTH_LEAVE_QUERY_TERMS & set(normalized_terms):
        return False
    if any(term in _AGGRESSIVE_LEAVE_EXPANSION_TERMS for term in normalized_terms):
        return True

    confidence = _leave_query_expansion_confidence(normalized_terms)
    return confidence < _LEAVE_EXPANSION_CONFIDENCE_THRESHOLD


def _leave_query_expansion_confidence(query_terms) -> float:
    focused_terms = [
        term
        for term in query_terms
        if len(term) > 2
        and term not in config.QUERY_STOPWORDS
        and term not in config.GENERIC_RELEVANCE_TERMS
        and term not in _GENERIC_LEAVE_QUERY_TERMS
    ]
    return min(1.0, len(focused_terms) / 2.0)


def _domain_scoped_expansions(domains) -> tuple[str, ...]:
    scoped_terms = []
    seen_terms = set()
    for domain in domains or ():
        for term in config.DOMAIN_SCOPED_EXPANSION_REGISTRY.get(domain, ()):
            normalized_term = str(term or "").strip().lower()
            if not normalized_term or normalized_term in seen_terms:
                continue
            scoped_terms.append(normalized_term)
            seen_terms.add(normalized_term)
    return tuple(scoped_terms)


def isolated_domain_expansions(
    intent_state: RetrievalIntentState,
    query_terms=(),
) -> dict[str, tuple[str, ...]]:
    normalized_query_terms = {
        str(term or "").strip().lower()
        for term in (query_terms or ())
        if str(term or "").strip()
    }
    expansions_by_intent: dict[str, tuple[str, ...]] = {}
    for intent in intent_state.all_intents:
        registry = _INTENT_EXPANSION_REGISTRY.get(intent)
        if not registry:
            expansions_by_intent[intent] = ()
            continue

        selected_terms = []
        seen_terms = set()
        seed_terms = tuple(dict.fromkeys((intent, *normalized_query_terms)))
        for seed_term in seed_terms:
            for expansion in registry.get(seed_term, ()):
                normalized_expansion = str(expansion or "").strip().lower()
                if not normalized_expansion or normalized_expansion in seen_terms:
                    continue
                selected_terms.append(normalized_expansion)
                seen_terms.add(normalized_expansion)
        expansions_by_intent[intent] = tuple(selected_terms)
    return expansions_by_intent


def _fallback_intent_terms(intent: str) -> tuple[str, ...]:
    normalized_intent = str(intent or "").strip().lower()
    category_terms = tuple(sorted(_INTENT_CATEGORY_TERMS.get(normalized_intent, ())))
    domain_terms = tuple(
        term
        for domain in _intent_domains(normalized_intent)
        for term in sorted(config.POLICY_DOMAIN_TERMS.get(domain, ()))
    )
    isolated_terms = tuple(
        term
        for expansion_terms in _INTENT_EXPANSION_REGISTRY.get(normalized_intent, {}).values()
        for term in expansion_terms
    )
    return tuple(dict.fromkeys((normalized_intent, *category_terms, *domain_terms, *isolated_terms)))


def intent_match_terms(intent: str) -> tuple[str, ...]:
    return tuple(term for term in _fallback_intent_terms(intent) if term)


def semantic_match(text: str, intent: str) -> bool:
    normalized_text = cached_normalize_text(text or "")
    if not normalized_text:
        return False
    for term in intent_match_terms(intent):
        normalized_term = cached_normalize_text(term)
        if not normalized_term:
            continue
        if " " in normalized_term:
            if normalized_term in normalized_text:
                return True
        elif re.search(rf"\b{re.escape(normalized_term)}\b", normalized_text):
            return True
    return False


def matched_intents_for_text(text: str, intents) -> tuple[str, ...]:
    return tuple(
        intent
        for intent in tuple(dict.fromkeys(str(item or "").strip().lower() for item in (intents or ()) if str(item or "").strip()))
        if semantic_match(text, intent)
    )


def compute_intent_coverage(doc_text: str, intents) -> float:
    intent_list = tuple(
        dict.fromkeys(
            str(intent or "").strip().lower()
            for intent in (intents or ())
            if str(intent or "").strip()
        )
    )
    if not intent_list:
        return 0.0
    matches = len(matched_intents_for_text(doc_text, intent_list))
    return round(matches / len(intent_list), 4)


def weighted_intent_queries(
    intent_state: RetrievalIntentState,
    query_terms=(),
) -> tuple[dict[str, object], ...]:
    intents = intent_state.all_intents
    if not intents:
        return ()

    if len(intents) == 1:
        weights = (1.0,)
    elif len(intents) == 2:
        weights = (0.6, 0.4)
    elif len(intents) == 3:
        weights = (0.45, 0.30, 0.25)
    else:
        remainder = 0.60 / max(1, len(intents) - 1)
        weights = tuple(0.40 if index == 0 else remainder for index, _intent in enumerate(intents))

    normalized_query_terms = tuple(
        dict.fromkeys(
            str(term or "").strip().lower()
            for term in (query_terms or ())
            if str(term or "").strip()
        )
    )
    isolated_expansions = isolated_domain_expansions(intent_state, normalized_query_terms)
    plans = []
    for intent, weight in zip(intents, weights):
        intent_terms = tuple(
            dict.fromkeys(
                term
                for term in (
                    intent,
                    *[
                        term
                        for term in normalized_query_terms
                        if term in _INTENT_CATEGORY_TERMS.get(intent, set())
                        or semantic_match(term, intent)
                    ],
                    *isolated_expansions.get(intent, ()),
                )
                if term
            )
        )
        plans.append(
            {
                "intent": intent,
                "weight": round(float(weight), 4),
                "terms": list(intent_terms),
                "expansions": list(isolated_expansions.get(intent, ())),
                "query": " ".join(intent_terms).strip(),
            }
        )
    return tuple(plans)


def _log_domain_expansion_filtered(*, source_term: str, blocked_term: str, domains, reason: str = "cross_domain_block") -> None:
    log_event(
        "DOMAIN_EXPANSION_FILTERED",
        source_term=source_term,
        blocked_term=blocked_term,
        reason=reason,
        intent_domain=",".join(domains or ()),
        intent_domains=list(domains or ()),
    )


def expand_query_terms(
    query_terms,
    normalized_question: str = "",
    *,
    classification: dict[str, object] | RetrievalIntentState | None = None,
    query_metadata: dict[str, object] | None = None,
):
    if query_metadata is not None and query_metadata.get("expanded"):
        log_event(
            "EXPANSION_SKIPPED",
            reason="query_already_expanded",
            normalized_question=str(normalized_question or "")[:200],
        )
        intent_state = freeze_intent_state(classification)
        return tuple(query_terms or ()), tuple(intent_state.domains or ())

    if query_metadata is not None:
        query_metadata["expanded"] = True

    expanded_terms = []
    seen_terms = set()
    applied_expansion_pairs = []
    required_policy_domains = set()
    allow_aggressive_leave_expansion = _allow_aggressive_leave_expansion(query_terms)
    if classification is None:
        classification = classify_query_intents(query_terms, normalized_question)
    intent_state = freeze_intent_state(classification)
    intent_category = intent_state.primary_intent
    intent_domains = tuple(str(domain or "").strip().lower() for domain in (intent_state.domains or ()) if str(domain or "").strip())
    classified_domain = _classify_policy_domain(query_terms, normalized_question)
    if classified_domain and classified_domain not in intent_domains:
        intent_domains = (*intent_domains, classified_domain)
    intent_domain = intent_domains[0] if intent_domains else (_domain_for_intent(intent_category) or classified_domain)
    health_leave_intent = intent_category == "leave" and bool(
        _HEALTH_LEAVE_QUERY_TERMS
        & (
            {str(term or "").strip().lower() for term in (query_terms or ())}
            | set(cached_normalize_text(normalized_question or "").split())
        )
    )

    for term in query_terms:
        if term not in seen_terms:
            expanded_terms.append(term)
            seen_terms.add(term)

        if health_leave_intent and term == "leave":
            expansions = tuple(sorted(_HEALTH_LEAVE_EXPANSION_TERMS))
        else:
            expansions = config.QUERY_EXPANSION_MAP.get(term, ())
        for expanded_term in expansions:
            if health_leave_intent and expanded_term not in _HEALTH_LEAVE_EXPANSION_TERMS and expanded_term != "leave":
                _log_domain_expansion_filtered(
                    source_term=term,
                    blocked_term=expanded_term,
                    domains=intent_domains,
                    reason="non_local_leave_expansion",
                )
                continue
            if (
                not allow_aggressive_leave_expansion
                and term == "leave"
                and expanded_term not in ({"hr", "policy", "employee"} | (_HEALTH_LEAVE_EXPANSION_TERMS if health_leave_intent else set()))
            ):
                continue
            if (
                not allow_aggressive_leave_expansion
                and term in {"leave", "vacation", "holiday", "holidays", "maternity", "types"}
                and expanded_term in _AGGRESSIVE_LEAVE_EXPANSION_TERMS
            ):
                continue
            intent_allowed = True if len(intent_domains) > 1 else _expansion_allowed_for_intent(expanded_term, intent_category)
            if not _expansion_allowed_for_domains(term, expanded_term, intent_domains) or not intent_allowed:
                _log_domain_expansion_filtered(
                    source_term=term,
                    blocked_term=expanded_term,
                    domains=intent_domains,
                )
                continue
            if expanded_term not in seen_terms:
                expanded_terms.append(expanded_term)
                seen_terms.add(expanded_term)
                applied_expansion_pairs.append((term, expanded_term))

        for domain, domain_terms in config.POLICY_DOMAIN_TERMS.items():
            allowed_expansions = [
                expanded_term
                for expanded_term in expansions
                if _expansion_allowed_for_domains(term, expanded_term, intent_domains)
            ]
            if term in domain_terms or any(expanded_term in domain_terms for expanded_term in allowed_expansions):
                if intent_domains and domain not in intent_domains and domain in {"hr", "security", "benefits", "finance", "workflow", "remote_work", "compliance"}:
                    continue
                required_policy_domains.add(domain)

    for scoped_term in _domain_scoped_expansions(intent_domains):
        if scoped_term in seen_terms:
            continue
        if not _expansion_allowed_for_domains(scoped_term, scoped_term, intent_domains):
            _log_domain_expansion_filtered(
                source_term="domain_scoped_registry",
                blocked_term=scoped_term,
                domains=intent_domains,
            )
            continue
        expanded_terms.append(scoped_term)
        seen_terms.add(scoped_term)
        for domain, domain_terms in config.POLICY_DOMAIN_TERMS.items():
            if scoped_term in domain_terms and (not intent_domains or domain in intent_domains):
                required_policy_domains.add(domain)

    for domain in intent_domains:
        if domain in config.POLICY_DOMAIN_TERMS:
            required_policy_domains.add(domain)

    if applied_expansion_pairs:
        log_event(
            "DOMAIN_EXPANSION_APPLIED",
            intent_domain=intent_domain,
            intent_category=intent_category,
            intent_domains=list(intent_domains),
            expansion_count=len(applied_expansion_pairs),
            expansions=[
                {"source_term": source_term, "expanded_term": expanded_term}
                for source_term, expanded_term in applied_expansion_pairs[:12]
            ],
        )

    return tuple(expanded_terms), tuple(sorted(required_policy_domains))


def intent_fusion_score(profile, text: str) -> float:
    normalized_text = cached_normalize_text(text or "")
    if not normalized_text:
        return 0.0

    intent_weights = dict((profile or {}).get("intent_weights") or {})
    if not intent_weights:
        intent = str((profile or {}).get("intent_category") or "").strip().lower()
        intent_weights = {intent: 1.0} if intent and intent != "generic" else {}

    score = 0.0
    for intent, weight in intent_weights.items():
        try:
            normalized_weight = float(weight)
        except (TypeError, ValueError):
            normalized_weight = 0.0
        if normalized_weight <= 0.0:
            continue

        intent_terms = _INTENT_CATEGORY_TERMS.get(intent, set())
        domain_terms = {
            term
            for domain in _intent_domains(intent)
            for term in config.POLICY_DOMAIN_TERMS.get(domain, ())
        }
        scoped_terms = {
            term
            for domain in _intent_domains(intent)
            for term in config.DOMAIN_SCOPED_EXPANSION_REGISTRY.get(domain, ())
        }
        terms = tuple(dict.fromkeys((*intent_terms, *domain_terms, *scoped_terms)))
        if not terms:
            continue

        matched = 0
        for term in terms:
            normalized_term = cached_normalize_text(term)
            if not normalized_term:
                continue
            if " " in normalized_term:
                if normalized_term in normalized_text:
                    matched += 1
            elif re.search(rf"\b{re.escape(normalized_term)}\b", normalized_text):
                matched += 1
        if matched:
            score += normalized_weight * min(1.0, matched / 3.0)

    return round(max(0.0, min(1.0, score)), 4)


def _flexible_phrase_match(terms, normalized_text: str, *, gap_limit: int = 2) -> bool:
    if len(terms) < 2 or not normalized_text:
        return False

    pattern = rf"\b{re.escape(terms[0])}\b"

    for term in terms[1:]:
        pattern += rf"(?:\s+\w+){{0,{gap_limit}}}\s+\b{re.escape(term)}\b"

    return re.search(pattern, normalized_text) is not None


def phrase_match_size(query_terms, normalized_text: str, *, gap_limit: int = 2) -> int:
    if len(query_terms) < 2 or not normalized_text:
        return 0

    max_size = min(4, len(query_terms))

    for size in range(max_size, 1, -1):
        for start in range(0, len(query_terms) - size + 1):
            if _flexible_phrase_match(query_terms[start:start + size], normalized_text, gap_limit=gap_limit):
                return size

    return 0


def classify_query_intent(question: str):
    normalized_question = cached_normalize_text(question)
    words = [token for token in normalized_question.split() if token]
    word_count = len(words)
    is_small_talk = (
        normalized_question in _SMALL_TALK_EXACT_MATCHES
        or any(normalized_question.startswith(prefix) for prefix in _SMALL_TALK_PREFIXES)
    )

    return {
        "classification": "small_talk" if is_small_talk else "document_query",
        "normalized_question": normalized_question,
        "word_count": word_count,
        "skip_retrieval": is_small_talk,
    }


@lru_cache(maxsize=256)
def build_query_profile(question: str):
    normalized_query = normalize_query_for_retrieval(question)
    analysis_question = normalized_query.rewritten_question or str(question or "")
    normalized_question = cached_normalize_text(analysis_question)
    original_query_terms = tuple(dict.fromkeys(extract_terms(analysis_question)))
    short_focus_allowlist = {"hr", "it"}
    phrase_query_terms = tuple(
        term
        for term in original_query_terms
        if len(term) > 1 and term not in config.QUERY_STOPWORDS
    )
    phrase_terms = tuple(
        term for term in original_query_terms if len(term) > 1 and term not in config.FOCUS_PHRASE_STOPWORDS
    )
    multi_intent_classification = classify_query_intents(original_query_terms, normalized_question)
    intent_state = freeze_intent_state(multi_intent_classification)
    log_event(
        "INTENT_FROZEN",
        question=str(question or "")[:200],
        **intent_state_payload(intent_state),
    )
    query_metadata: dict[str, object] = {"expanded": False}
    query_terms, required_policy_domains = expand_query_terms(
        original_query_terms,
        normalized_question,
        classification=intent_state,
        query_metadata=query_metadata,
    )
    isolated_expansions = isolated_domain_expansions(intent_state, original_query_terms)
    intent_queries = weighted_intent_queries(intent_state, original_query_terms)
    ranked_terms = tuple(term for term in query_terms if term not in config.QUERY_STOPWORDS)
    query_term_set = frozenset(query_terms)
    ranked_term_set = frozenset(ranked_terms)
    anchor_terms = tuple(term for term in ranked_terms if term not in config.GENERIC_RELEVANCE_TERMS)
    original_focus_terms = tuple(
        term
        for term in original_query_terms
        if len(term) > 2 and term not in config.QUERY_STOPWORDS and term not in config.GENERIC_RELEVANCE_TERMS
    )
    priority_terms = tuple(term for term in query_terms if term in config.POLICY_PRIORITY_TERMS)
    matched_priority_phrases = tuple(
        phrase
        for phrase in config.POLICY_PRIORITY_PHRASES
        if phrase in normalized_question
    )
    document_priority_terms = tuple(
        term
        for term in original_query_terms
        if term in config.DOCUMENT_PRIORITY_HINTS
    )
    asks_numeric_answer = bool(
        re.search(r"\b(how many|number|days|count|maximum|minimum|limit|carry forward|carryforward)\b", normalized_question)
    )
    focus_phrases = tuple(
        dict.fromkeys(
            " ".join(phrase_terms[index:index + 2])
            for index in range(max(0, len(phrase_terms) - 1))
            if len(phrase_terms[index:index + 2]) == 2
            and not any(
                term in config.FOCUS_PHRASE_GENERIC_TERMS
                or term in config.QUERY_STOPWORDS
                or term in config.GENERIC_RELEVANCE_TERMS
                for term in phrase_terms[index:index + 2]
            )
        )
    )
    priority_phrases = tuple(dict.fromkeys((*matched_priority_phrases, *focus_phrases)))
    specific_focus_terms = tuple(
        term
        for term in phrase_terms
        if (
            (len(term) > 2 or term in short_focus_allowlist)
            and term not in config.QUERY_STOPWORDS
            and term not in config.GENERIC_RELEVANCE_TERMS
            and term
            not in {
                "day",
                "days",
                # NOTE: "leave" intentionally NOT excluded — it is the primary domain
                # signal for leave-policy queries and must contribute to scoring.
                "policy",
                "rule",
                "rules",
            }
        )
    )
    intent_category = intent_state.primary_intent
    secondary_intents = tuple(intent_state.secondary_intents or ())
    confidence_scores = dict(intent_state.confidence_scores or {})
    intent_weights = dict(multi_intent_classification.get("intent_weights") or {})
    detected_domains = tuple(intent_state.domains or ())
    intent_policy_domain = _domain_for_intent(intent_category)
    classified_policy_domain = intent_policy_domain or _classify_policy_domain(original_query_terms, normalized_question)
    policy_domains = tuple(
        dict.fromkeys(
            domain
            for domain in (
                *detected_domains,
                *(required_policy_domains or ()),
                *(((classified_policy_domain,) if classified_policy_domain else ())),
            )
            if domain
        )
    )
    log_event(
        "QUERY_INTENT_CLASSIFIED",
        question=str(question or "")[:200],
        intent_category=intent_category,
        policy_domain=classified_policy_domain or "",
        terms=list(original_query_terms),
    )
    log_event(
        "MULTI_INTENT_CLASSIFICATION",
        query=str(question or "")[:300],
        primary_intent=intent_category,
        secondary_intents=list(secondary_intents),
        domains=list(policy_domains),
        confidence_scores=confidence_scores,
    )
    domain_hint = None
    is_multi_domain = len({domain for domain in policy_domains if domain in {"hr", "security", "finance", "workflow", "remote_work", "compliance"}}) > 1
    if is_multi_domain:
        domain_hint = "multi_policy"
    elif classified_policy_domain == "security" or intent_category == "security" or (
        "password" in normalized_question
        or "security" in normalized_question
        or "information security" in normalized_question
        or "data privacy" in normalized_question
        or "it policy" in normalized_question
        or "information technology" in normalized_question
        or "it" in original_query_terms
    ):
        domain_hint = "security_policy"
    elif classified_policy_domain == "remote_work" or intent_category == "remote_work":
        domain_hint = "remote_work_policy"
    elif classified_policy_domain == "compliance" or intent_category == "compliance":
        domain_hint = "compliance_policy"
    elif classified_policy_domain == "hr" or intent_category == "leave" or "leave" in normalized_question:
        domain_hint = "leave_policy"

    main_keywords = list(specific_focus_terms)
    if domain_hint == "leave_policy" and "leave" not in main_keywords:
        main_keywords.insert(0, "leave")
    if "password" in normalized_question and "password" not in main_keywords:
        main_keywords.insert(0, "password")
    elif domain_hint == "security_policy":
        for security_term in ("it", "security"):
            if security_term in original_query_terms and security_term not in main_keywords:
                main_keywords.insert(0, security_term)
        if not any(term in {"it", "security", "password"} for term in main_keywords):
            main_keywords.insert(0, "security")
    elif domain_hint == "remote_work_policy":
        for remote_term in ("home", "remote", "working"):
            if remote_term in original_query_terms and remote_term not in main_keywords:
                main_keywords.insert(0, remote_term)
        if not any(term in {"home", "remote", "wfh", "working", "productivity"} for term in main_keywords):
            main_keywords.insert(0, "remote")
    elif domain_hint == "compliance_policy":
        for compliance_term in ("code", "conduct", "ethical"):
            if compliance_term in original_query_terms and compliance_term not in main_keywords:
                main_keywords.insert(0, compliance_term)
        if not any(term in {"code", "conduct", "ethical", "ethics", "compliance"} for term in main_keywords):
            main_keywords.insert(0, "conduct")

    if not main_keywords:
        fallback_terms = (
            specific_focus_terms
            or tuple(
                term
                for term in phrase_query_terms
                if term not in config.QUERY_STOPWORDS and term not in config.GENERIC_RELEVANCE_TERMS
            )
            or tuple(
                term
                for term in ranked_terms
                if term not in config.GENERIC_RELEVANCE_TERMS and (len(term) > 2 or term in short_focus_allowlist)
            )
        )
        if fallback_terms:
            main_keywords.append(fallback_terms[0])

    main_keywords = tuple(dict.fromkeys(main_keywords))
    asks_applicability = bool(
        re.search(r"\b(apply|applies|applicability|scope|eligible|eligibility)\b", normalized_question)
        or normalized_question.startswith("who does")
    )
    asks_reason = bool(
        re.search(r"\b(why|reason|reasons|importance|important)\b", normalized_question)
    )
    asks_objective = bool(
        re.search(r"\b(objective|purpose|intent|aim|goal|overview)\b", normalized_question)
    )
    asks_password_guidance = bool(
        "password" in normalized_question
        and re.search(r"\b(strong|characteristics|minimum|length|special|controls?)\b", normalized_question)
    )
    expanded_query_terms = tuple(term for term in query_terms if term not in original_query_terms)
    domain_phrases = tuple(
        dict.fromkeys(
            phrase
            for domain in policy_domains
            for phrase in config.DOMAIN_SCOPED_EXPANSION_REGISTRY.get(domain, ())
            if phrase in query_terms or any(token in normalized_question for token in str(phrase).split())
        )
    )
    grounding_query_terms = tuple(
        dict.fromkeys(
            term
            for term in (
                specific_focus_terms
                or main_keywords
                or original_focus_terms
                or ranked_terms
                or query_terms
                or original_query_terms
            )
            if term
            and term not in config.QUERY_STOPWORDS
            and (len(term) > 2 or term in short_focus_allowlist)
        )
    )
    hybrid_query = {
        "original_query": str(question or "").strip(),
        "semantic_rewrite": analysis_question,
        "keyword_rewrite": " ".join(ranked_terms or query_terms or original_query_terms).strip(),
        "keywords": list(dict.fromkeys(specific_focus_terms or original_focus_terms or ranked_terms)),
        "phrases": list(dict.fromkeys((*priority_phrases, *domain_phrases))),
        "domains": list(policy_domains),
    }
    return {
        "normalized_question": normalized_question,
        "original_query_terms": original_query_terms,
        "phrase_query_terms": phrase_query_terms,
        "query_terms": query_terms,
        "expanded_query_terms": expanded_query_terms,
        "intent_state": intent_state,
        "intent_expansions": isolated_expansions,
        "intent_queries": intent_queries,
        "query_term_set": query_term_set,
        "ranked_terms": ranked_terms,
        "ranked_term_set": ranked_term_set,
        "anchor_terms": anchor_terms,
        "anchor_term_set": frozenset(anchor_terms),
        "original_focus_terms": original_focus_terms,
        "original_focus_term_set": frozenset(original_focus_terms),
        "priority_terms": priority_terms,
        "priority_phrases": priority_phrases,
        "focus_phrases": focus_phrases,
        "grounding_query_terms": grounding_query_terms,
        "specific_focus_terms": specific_focus_terms,
        "specific_focus_term_set": frozenset(specific_focus_terms),
        "main_keywords": main_keywords,
        "domain_hint": domain_hint,
        "intent_category": intent_category,
        "primary_intent": intent_category,
        "secondary_intents": secondary_intents,
        "confidence_scores": confidence_scores,
        "intent_weights": intent_weights,
        "domains": policy_domains,
        "policy_domain": classified_policy_domain,
        "asks_applicability": asks_applicability,
        "asks_reason": asks_reason,
        "asks_objective": asks_objective,
        "asks_password_guidance": asks_password_guidance,
        "document_priority_terms": document_priority_terms,
        "required_policy_domains": policy_domains,
        "prefer_company_policy": bool(policy_domains or priority_terms or priority_phrases),
        "asks_numeric_answer": asks_numeric_answer,
        "rewritten_question": analysis_question,
        "hybrid_query": hybrid_query,
        "rewrite_applied": bool(normalized_query.rewrite_applied),
        "embedding_query": str(question or "").strip(),
        "vector_query": str(question or "").strip(),
        "is_policy_query": bool(priority_terms or priority_phrases or required_policy_domains),
    }
