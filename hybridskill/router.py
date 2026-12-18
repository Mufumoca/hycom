"""Pure-stdlib Okapi BM25 + AppWorld domain keyword router for skill/card selection."""

from __future__ import annotations

from collections import Counter
import math
import re
from typing import Any

APPWORLD_USER_APPS: tuple[str, ...] = (
    "amazon",
    "spotify",
    "venmo",
    "gmail",
    "splitwise",
    "simple_note",
    "todoist",
    "phone",
    "file_system",
)

APP_KEYWORDS: dict[str, set[str]] = {
    "amazon": {
        "amazon", "order", "orders", "product", "products", "cart", "buy",
        "bought", "purchase", "purchased", "return", "returned", "delivery",
        "deliver", "shipping", "item", "items", "price", "seller", "shopping",
    },
    "spotify": {
        "spotify", "song", "songs", "music", "playlist", "playlists", "album",
        "albums", "artist", "artists", "track", "tracks", "listen", "listened",
        "play", "played", "playing", "player", "queue", "genre", "classical",
        "liked", "library", "libraries", "stream", "recommendation", "recommended",
    },
    "venmo": {
        "venmo", "payment", "payments", "send", "sent", "request", "requests",
        "transaction", "transactions", "money", "paid", "pay", "feed", "social",
        "balance", "transfer", "approve", "approved", "refund",
    },
    "gmail": {
        "gmail", "email", "emails", "inbox", "draft", "drafts", "thread",
        "threads", "subject", "mail", "attachment", "attachments", "sender",
        "recipient", "unread", "starred", "trash",
    },
    "splitwise": {
        "splitwise", "split", "splitting", "expense", "expenses", "group",
        "groups", "owe", "owes", "owed", "settle", "debt", "balances", "share",
        "shared", "equally",
    },
    "simple_note": {
        "simple_note", "simplenote", "note", "notes", "bucket", "checklist",
        "notebook", "todo", "workout", "plan", "recommendations", "movie",
    },
    "todoist": {
        "todoist", "task", "tasks", "project", "projects", "due", "deadline",
        "priority", "label", "labels", "collaborate", "section", "overdue",
        "completed",
    },
    "phone": {
        "phone", "contact", "contacts", "roommate", "roommates", "coworker",
        "coworkers", "friend", "friends", "family", "text", "texts", "message",
        "messages", "sms", "voice", "voicemail", "alarm", "alarms", "spam",
        "number", "call",
    },
    "file_system": {
        "file_system", "filesystem", "file", "files", "folder", "folders",
        "directory", "directories", "path", "csv", "zip", "compress", "archive",
        "backup", "backups", "bill", "bills", "photograph", "photographs",
        "photo", "photos", "vacation", "vacations", "sub", "move", "export",
    },
}

_RELATIONAL_CONTACT_TERMS: frozenset[str] = frozenset({
    "roommate", "roommates", "coworker", "coworkers", "friend", "friends",
    "family", "mother", "father", "mom", "dad", "brother", "sister",
    "colleague", "colleagues", "partner", "manager", "boss",
})

_STOPWORDS: frozenset[str] = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "for", "of", "with", "by", "from", "as", "into",
    "my", "me", "i", "you", "your", "our", "we", "they", "them", "their",
    "it", "its", "this", "that", "these", "those", "and", "or", "but", "if",
    "then", "than", "so", "any", "all", "some", "each", "other", "others",
    "have", "has", "had", "do", "does", "did", "can", "will", "should",
    "what", "which", "who", "whom", "how", "when", "where", "why",
    "def", "return", "none", "true", "false", "apis", "skill", "skills",
    "str", "int", "float", "bool", "dict", "list", "optional", "any",
})


def _stem_token(tok: str) -> str:
    """Deterministic light suffix stemmer without external NLP dependencies."""
    if len(tok) <= 3:
        return tok
    if tok.endswith("ies") and len(tok) > 4:
        return tok[:-3] + "y"
    if tok.endswith("ing") and len(tok) > 5:
        base = tok[:-3]
        if len(base) >= 3 and base[-1] == base[-2]:
            base = base[:-1]
        return base
    if tok.endswith("ed") and len(tok) > 4 and not tok.endswith("eed"):
        base = tok[:-2]
        if base.endswith("i"):
            return base[:-1] + "y"
        return base
    if tok.endswith("es") and len(tok) > 4 and tok[-3] in ("s", "x", "z", "h"):
        return tok[:-2]
    if tok.endswith("s") and len(tok) > 3 and not tok.endswith(("ss", "us", "is")):
        return tok[:-1]
    return tok


def tokenize(text: str) -> list[str]:
    """Split snake_case/camelCase/punctuation into normalized stemmed tokens."""
    if not text:
        return []
    # Split camelCase before lowercasing
    expanded = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    raw_tokens = re.findall(r"[a-z0-9]+", expanded.lower())
    out: list[str] = []
    for tok in raw_tokens:
        if tok in _STOPWORDS or (len(tok) == 1 and not tok.isdigit()):
            continue
        out.append(_stem_token(tok))
    return out


_STEMMED_APP_KEYWORDS: dict[str, set[str]] = {
    app: {_stem_token(w) for p in words for w in re.findall(r"[a-z0-9]+", p.lower())}
    for app, words in APP_KEYWORDS.items()
}


def infer_instruction_apps(instruction: str) -> list[str]:
    """Infer relevant AppWorld user apps from task instruction deterministically."""
    if not instruction:
        return []
    lower = instruction.lower()
    raw_words = set(re.findall(r"[a-z0-9]+", lower))
    stemmed_words = set(tokenize(instruction))

    scores: dict[str, float] = {}
    for app in APPWORLD_USER_APPS:
        score = 0.0
        app_phrase = app.replace("_", " ")
        if app in lower or app_phrase in lower:
            score += 3.5
        kw_hits = len(stemmed_words & _STEMMED_APP_KEYWORDS[app])
        if kw_hits > 0:
            score += min(float(kw_hits), 4.0) * 0.85
        if score > 0.0:
            scores[app] = score

    # Relational terms ("roommates", "coworkers", etc.) or mid-sentence capitalized
    # given names frequently require looking up emails/numbers in `phone` contacts.
    has_relational = bool(raw_words & _RELATIONAL_CONTACT_TERMS)
    mid_sentence_names = re.findall(r"(?<=[a-z,\s])\b[A-Z][a-z]{2,}\b", instruction)
    non_app_names = [
        w for w in mid_sentence_names
        if w.lower() not in {"spotify", "venmo", "amazon", "gmail", "splitwise", "todoist", "simple", "note"}
    ]
    if has_relational:
        scores["phone"] = scores.get("phone", 0.0) + 1.6
    elif non_app_names:
        social_apps_active = any(a in scores for a in ("venmo", "splitwise", "gmail"))
        scores["phone"] = scores.get("phone", 0.0) + (0.95 if social_apps_active else 0.45)

    ranked = sorted(scores.items(), key=lambda kv: (-round(kv[1], 6), kv[0]))
    return [app for app, sc in ranked if sc >= 0.8]


def _extract_skill_apps(skill: dict[str, Any]) -> set[str]:
    apps_field = skill.get("apps")
    out: set[str] = set()
    if isinstance(apps_field, (list, tuple, set)):
        for a in apps_field:
            if isinstance(a, str) and a.strip():
                out.add(a.strip().lower())
    elif isinstance(apps_field, str) and apps_field.strip():
        out.add(apps_field.strip().lower())
    single_app = skill.get("app")
    if isinstance(single_app, str) and single_app.strip():
        out.add(single_app.strip().lower())

    code = skill.get("code", "")
    if isinstance(code, str) and code:
        for match in re.findall(r"apis\.([a-z_]+)\.", code):
            if match in APPWORLD_USER_APPS:
                out.add(match)
        for match in re.findall(r'hs_get_token\(\s*apis\s*,\s*["\']([a-z_]+)["\']', code):
            if match in APPWORLD_USER_APPS:
                out.add(match)
    return {a for a in out if a in APPWORLD_USER_APPS}


def _build_skill_document_tokens(skill: dict[str, Any]) -> list[str]:
    tokens: list[str] = []
    # High-weight identifier & app fields (3x)
    high_parts: list[str] = []
    for key in ("name", "func_name", "title"):
        val = skill.get(key)
        if isinstance(val, str):
            high_parts.append(val)
    for key in ("apps", "triggers", "tags"):
        val = skill.get(key)
        if isinstance(val, list):
            high_parts.extend(str(x) for x in val)
        elif isinstance(val, str):
            high_parts.append(val)
    if isinstance(skill.get("app"), str):
        high_parts.append(skill["app"])
    high_toks = tokenize(" ".join(high_parts))
    tokens.extend(high_toks * 3)

    # Medium-weight description/docstring/signature fields (2x)
    med_parts: list[str] = []
    for key in ("docstring", "description", "summary", "signature"):
        val = skill.get(key)
        if isinstance(val, str):
            med_parts.append(val)
    med_toks = tokenize(" ".join(med_parts))
    tokens.extend(med_toks * 2)

    # Base-weight procedural body / API endpoint references (1x)
    low_parts: list[str] = []
    for key in ("skill_md", "content", "workflow"):
        val = skill.get(key)
        if isinstance(val, str):
            low_parts.append(val)
    for key in ("steps", "example_apis", "pitfalls_and_fixes", "api_patterns"):
        val = skill.get(key)
        if isinstance(val, list):
            low_parts.extend(str(x) for x in val)
    code = skill.get("code")
    if isinstance(code, str) and code:
        api_refs = re.findall(r"apis\.([a-z_]+\.[a-z_]+)", code)
        low_parts.extend(api_refs)
    tokens.extend(tokenize(" ".join(low_parts)))
    return tokens


def score_skills(
    instruction: str,
    skills: list[dict[str, Any]],
    k1: float = 1.5,
    b: float = 0.75,
) -> list[tuple[float, dict[str, Any]]]:
    """Compute deterministic BM25 + app-domain match scores for candidate skills."""
    if not skills:
        return []

    query_tokens = tokenize(instruction)
    query_apps = infer_instruction_apps(instruction)
    primary_apps = set(query_apps[:2])
    all_query_apps = set(query_apps)

    docs: list[list[str]] = [_build_skill_document_tokens(s) for s in skills]
    doc_freqs: list[Counter[str]] = [Counter(d) for d in docs]
    n_docs = len(docs)
    avgdl = sum(len(d) for d in docs) / max(n_docs, 1)
    if avgdl <= 0.0:
        avgdl = 1.0

    # Document frequency per unique query token
    unique_q = list(dict.fromkeys(query_tokens))
    df: dict[str, int] = {
        qt: sum(1 for tf_map in doc_freqs if qt in tf_map)
        for qt in unique_q
    }

    scored_with_idx: list[tuple[float, int, dict[str, Any]]] = []
    for idx, (skill, d_toks, tf_map) in enumerate(zip(skills, docs, doc_freqs)):
        dl = len(d_toks)
        bm25 = 0.0
        for qt in unique_q:
            tf = tf_map.get(qt, 0)
            if tf <= 0:
                continue
            n_q = df[qt]
            idf = math.log(1.0 + (n_docs - n_q + 0.5) / (n_q + 0.5))
            denom = tf + k1 * (1.0 - b + b * (dl / avgdl))
            bm25 += idf * ((tf * (k1 + 1.0)) / max(denom, 1e-9))

        skill_apps = _extract_skill_apps(skill)
        app_boost = 0.0
        if skill_apps and all_query_apps:
            primary_overlap = len(skill_apps & primary_apps)
            secondary_overlap = len((skill_apps & all_query_apps) - primary_apps)
            app_boost += 2.6 * primary_overlap + 1.2 * secondary_overlap
            if primary_overlap == 0 and secondary_overlap == 0:
                app_boost -= 0.75

        total_score = bm25 + app_boost
        scored_with_idx.append((total_score, idx, skill))

    scored_with_idx.sort(key=lambda item: (-round(item[0], 8), item[1]))
    return [(sc, sk) for sc, _, sk in scored_with_idx]


def select_top_k_skills(
    instruction: str,
    skills: list[dict[str, Any]],
    k: int = 5,
) -> list[dict[str, Any]]:
    """Select top-k most relevant skills/cards deterministically using BM25 + app routing."""
    if k <= 0 or not skills:
        return []
    ranked = score_skills(instruction=instruction, skills=skills)
    return [sk for _, sk in ranked[:k]]
