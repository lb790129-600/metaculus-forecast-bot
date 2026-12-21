"""Free, zero-key live research retrieval via Google News RSS and Wikipedia API."""

from __future__ import annotations

import html
import re
import xml.etree.ElementTree as ET
from typing import Any

import httpx

USER_AGENT = "metaculus-forecast-bot/1.0 (https://github.com/lb790129-600/metaculus-forecast-bot)"

_LEADING_BOILERPLATE = re.compile(
    r"^(?:will|what\s+will(?:\s+be)?|how\s+many|how\s+much|when\s+will|which|who\s+will|does|is|are|can)\b\s*",
    re.IGNORECASE,
)
_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "before",
    "between",
    "by",
    "during",
    "end",
    "for",
    "from",
    "how",
    "in",
    "into",
    "is",
    "its",
    "many",
    "more",
    "much",
    "of",
    "on",
    "or",
    "than",
    "that",
    "the",
    "their",
    "there",
    "this",
    "to",
    "total",
    "what",
    "when",
    "which",
    "will",
    "with",
}
_HTML_TAG = re.compile(r"<[^>]+>")


def build_search_queries(title: str) -> list[str]:
    """Generate up to 2 clean keyword queries from a Metaculus question title."""
    cleaned = title.strip().rstrip("?.!")
    cleaned = _LEADING_BOILERPLATE.sub("", cleaned)
    cleaned = re.sub(r"[“”\"'()\[\]]", " ", cleaned)
    tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9'-]*", cleaned)
    meaningful = [tok for tok in tokens if tok.lower() not in _STOPWORDS and len(tok) > 1]
    if not meaningful:
        fallback = " ".join(tokens[:6]).strip()
        return [fallback] if fallback else []

    queries: list[str] = []
    # Focused 5-8 keyword news query (preferring non-year words first while keeping key year)
    q1 = " ".join(meaningful[:8])
    queries.append(q1)

    # Broader 3-5 keyword core-entity query (strip standalone 4-digit years for Wikipedia/fallback)
    no_years = [tok for tok in meaningful if not re.fullmatch(r"20\d{2}", tok)]
    q2_tokens = no_years[:5] if no_years else meaningful[:4]
    q2 = " ".join(q2_tokens)
    if q2 and q2.lower() != q1.lower():
        queries.append(q2)
    return queries


def parse_google_news_rss(xml_text: str, max_items: int = 8) -> list[dict[str, str]]:
    """Parse Google News RSS XML into a list of {title, pubDate, source} dicts."""
    if not xml_text.strip():
        return []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []
    items: list[dict[str, str]] = []
    for node in root.findall("./channel/item"):
        title = (node.findtext("title") or "").strip()
        if not title:
            continue
        pub_date = (node.findtext("pubDate") or "").strip()
        source = (node.findtext("source") or "").strip()
        items.append({"title": title, "pubDate": pub_date, "source": source})
        if len(items) >= max_items:
            break
    return items


def fetch_google_news_rss(
    query: str,
    max_items: int = 8,
    client: httpx.Client | None = None,
) -> list[dict[str, str]]:
    if not query.strip():
        return []
    owns_client = client is None
    http = client or httpx.Client(timeout=12.0, headers={"User-Agent": USER_AGENT}, follow_redirects=True)
    try:
        resp = http.get(
            "https://news.google.com/rss/search",
            params={"q": query, "hl": "en-US", "gl": "US", "ceid": "US:en"},
        )
        if resp.status_code != 200:
            return []
        return parse_google_news_rss(resp.text, max_items=max_items)
    except Exception:
        return []
    finally:
        if owns_client:
            http.close()


def fetch_wikipedia_snippets(
    query: str,
    max_items: int = 3,
    client: httpx.Client | None = None,
) -> list[dict[str, str]]:
    if not query.strip():
        return []
    owns_client = client is None
    http = client or httpx.Client(timeout=12.0, headers={"User-Agent": USER_AGENT}, follow_redirects=True)
    try:
        resp = http.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "list": "search",
                "srsearch": query,
                "format": "json",
                "utf8": 1,
                "srlimit": max_items,
            },
        )
        if resp.status_code != 200:
            return []
        data: Any = resp.json()
        results = (data.get("query") or {}).get("search") or []
        snippets: list[dict[str, str]] = []
        for entry in results:
            if not isinstance(entry, dict):
                continue
            page_title = str(entry.get("title") or "").strip()
            raw_snip = str(entry.get("snippet") or "")
            clean_snip = html.unescape(_HTML_TAG.sub("", raw_snip)).strip()
            if page_title and clean_snip:
                snippets.append({"title": page_title, "snippet": clean_snip})
        return snippets[:max_items]
    except Exception:
        return []
    finally:
        if owns_client:
            http.close()


def gather_free_research(title: str, resolution_criteria: str = "") -> str:
    """Gather concise dated news headlines + Wikipedia background at $0 cost."""
    queries = build_search_queries(title)
    if not queries:
        return ""

    news_items: list[dict[str, str]] = []
    seen_titles: set[str] = set()
    wiki_items: list[dict[str, str]] = []

    with httpx.Client(
        timeout=12.0,
        headers={"User-Agent": USER_AGENT},
        follow_redirects=True,
        transport=httpx.HTTPTransport(retries=2),
    ) as client:
        for q in queries:
            for item in fetch_google_news_rss(q, max_items=8, client=client):
                key = item["title"].lower()
                if key not in seen_titles:
                    seen_titles.add(key)
                    news_items.append(item)
                if len(news_items) >= 10:
                    break
            if len(news_items) >= 10:
                break

        wiki_query = queries[-1]
        wiki_items = fetch_wikipedia_snippets(wiki_query, max_items=3, client=client)

    sections: list[str] = []
    if news_items:
        lines = ["### Live News Headlines (Google News RSS)"]
        for it in news_items[:10]:
            date_str = f" ({it['pubDate']})" if it.get("pubDate") else ""
            src_str = f" [{it['source']}]" if it.get("source") and it["source"] not in it["title"] else ""
            lines.append(f"- {it['title']}{src_str}{date_str}")
        sections.append("\n".join(lines))

    if wiki_items:
        lines = ["### Reference Background (Wikipedia)"]
        for wk in wiki_items:
            lines.append(f"- **{wk['title']}**: {wk['snippet']}")
        sections.append("\n".join(lines))

    return "\n\n".join(sections)
