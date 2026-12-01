"""Web tools: search, read a page, weather. Free by default; Google (through Gemini grounding), Tavily or Brave make search more reliable.

* search: Google Search via Gemini grounding, Groq browser search, Tavily or Brave when a key is set, plus the `ddgs` metasearch library (several engines), then DuckDuckGo's
  HTML endpoint, then Wikipedia search, whichever answers first.
* read_webpage: downloads a page and strips it to readable text.
* weather: Open-Meteo geocoding + forecast APIs.
"""

from __future__ import annotations

import os
import re
import time
from urllib.parse import parse_qs, unquote, urlparse

from .base import ToolContext, ToolRegistry

HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) adam-agent/1.0"}
TIMEOUT = 15
SEARCH_TIMEOUT = 6      # a search engine that has not answered in 6 s is skipped: the next one is usually faster
CACHE_SECONDS = 600     # identical searches within 10 minutes are answered from memory
_cooldown: dict[str, float] = {}  # engine name -> time until which it is skipped after an error
COOLDOWN_SECONDS = 600
_search_cache: dict[tuple[str, int], tuple[float, str]] = {}

# WMO weather interpretation codes used by Open-Meteo.
WMO = {0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast", 45: "fog", 48: "rime fog",
       51: "light drizzle", 53: "drizzle", 55: "dense drizzle", 61: "light rain", 63: "rain", 65: "heavy rain",
       71: "light snow", 73: "snow", 75: "heavy snow", 80: "rain showers", 81: "heavy rain showers",
       82: "violent rain showers", 95: "thunderstorm", 96: "thunderstorm with hail", 99: "severe thunderstorm with hail"}


def _clean_ddg_link(href: str) -> str:
    """DuckDuckGo wraps results as //duckduckgo.com/l/?uddg=<real url>."""
    if "uddg=" in href:
        return unquote(parse_qs(urlparse(href).query).get("uddg", [href])[0])
    return href if href.startswith("http") else "https:" + href


def metasearch(query: str, max_results: int) -> list[dict]:
    from ddgs import DDGS  # optional dependency; ImportError just moves on to the next engine

    hits = DDGS(timeout=SEARCH_TIMEOUT).text(query, max_results=max_results) or []
    return [{"title": h.get("title", ""), "url": h.get("href", ""), "snippet": h.get("body", "")} for h in hits if h.get("href")]


def ddg_search(query: str, max_results: int) -> list[dict]:
    import requests
    from bs4 import BeautifulSoup

    r = requests.post("https://html.duckduckgo.com/html/", data={"q": query}, headers=HEADERS, timeout=SEARCH_TIMEOUT)
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "html.parser")
    results = []
    for block in soup.select(".result"):
        a = block.select_one("a.result__a")
        if not a or "ad_provider" in (a.get("href") or ""):
            continue
        snippet = block.select_one(".result__snippet")
        results.append({"title": a.get_text(" ", strip=True), "url": _clean_ddg_link(a["href"]),
                        "snippet": snippet.get_text(" ", strip=True) if snippet else ""})
        if len(results) >= max_results:
            break
    return results


def google_search(query: str, max_results: int) -> list[dict]:
    """Google Search through Gemini's "grounding with Google Search" tool. It uses the same GEMINI_API_KEY (no extra
    signup) and returns a short answer written from live Google results plus the source pages."""
    import requests

    model = os.getenv("ADAM_SEARCH_MODEL") or os.getenv("LLM_MODEL") or "gemini-3.5-flash-lite"
    r = requests.post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                      headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]}, timeout=SEARCH_TIMEOUT + 6,
                      json={"contents": [{"parts": [{"text": f"{query}\n\nAnswer briefly with the current figures and dates."}]}],
                            "tools": [{"google_search": {}}]})
    r.raise_for_status()
    cand = (r.json().get("candidates") or [{}])[0]
    text = "".join(p.get("text", "") for p in cand.get("content", {}).get("parts", [])).strip()
    sources = [c["web"] for c in cand.get("groundingMetadata", {}).get("groundingChunks", []) if c.get("web", {}).get("uri")]
    if not text:
        return []
    hits = [{"title": "Google Search answer (live)", "url": sources[0]["uri"] if sources else "https://www.google.com/search?q=" + query.replace(" ", "+"),
             "snippet": text[:1500]}]
    hits += [{"title": src.get("title", "source"), "url": src["uri"], "snippet": ""} for src in sources[: max(0, max_results - 1)]]
    return hits


def groq_search(query: str, max_results: int) -> list[dict]:
    """Live web search through Groq's built-in `browser_search` tool, which the gpt-oss models run on Groq's side.
    Uses the GROQ_API_KEY and a different quota from Gemini."""
    import requests

    r = requests.post("https://api.groq.com/openai/v1/chat/completions", timeout=SEARCH_TIMEOUT + 14,
                      headers={"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"},
                      json={"model": os.getenv("ADAM_GROQ_SEARCH_MODEL", "openai/gpt-oss-120b"), "temperature": 0.1,
                            "messages": [{"role": "user", "content": f"{query}\n\nAnswer briefly with the current figures and dates, "
                                                                       "and name your sources."}],
                            "tools": [{"type": "browser_search"}], "tool_choice": "required"})
    r.raise_for_status()
    msg = r.json()["choices"][0]["message"]
    text = (msg.get("content") or "").strip()
    urls = []
    for tool in msg.get("executed_tools") or []:
        for res in (tool.get("search_results") or {}).get("results", []):
            if res.get("url"):
                urls.append({"title": res.get("title", "source"), "url": res["url"], "snippet": (res.get("content") or "")[:300]})
    if not text:
        return urls[:max_results]
    first = urls[0]["url"] if urls else "https://www.google.com/search?q=" + query.replace(" ", "+")
    return [{"title": "Live web search answer (Groq)", "url": first, "snippet": text[:1500]}] + urls[: max(0, max_results - 1)]


def tavily_search(query: str, max_results: int) -> list[dict]:
    """Tavily search API (free tier, key in TAVILY_API_KEY): built for AI agents and reliable from any network."""
    import requests

    r = requests.post("https://api.tavily.com/search", timeout=SEARCH_TIMEOUT,
                      headers={"Authorization": f"Bearer {os.environ['TAVILY_API_KEY']}"},
                      json={"query": query, "max_results": max_results, "search_depth": "basic"})
    r.raise_for_status()
    return [{"title": h.get("title", ""), "url": h.get("url", ""), "snippet": h.get("content", "")[:500]}
            for h in r.json().get("results", []) if h.get("url")]


def brave_search(query: str, max_results: int) -> list[dict]:
    """Brave Search API (free tier, key in BRAVE_API_KEY)."""
    import requests

    r = requests.get("https://api.search.brave.com/res/v1/web/search", timeout=SEARCH_TIMEOUT,
                     headers={"X-Subscription-Token": os.environ["BRAVE_API_KEY"], "Accept": "application/json"},
                     params={"q": query, "count": max_results})
    r.raise_for_status()
    return [{"title": h.get("title", ""), "url": h.get("url", ""), "snippet": re.sub(r"<[^>]+>", "", h.get("description", ""))}
            for h in r.json().get("web", {}).get("results", []) if h.get("url")]


def wikipedia_search(query: str, max_results: int) -> list[dict]:
    import requests

    r = requests.get("https://en.wikipedia.org/w/api.php", headers=HEADERS, timeout=SEARCH_TIMEOUT, params={
        "action": "query", "list": "search", "srsearch": query, "format": "json", "srlimit": max_results})
    r.raise_for_status()
    return [{"title": h["title"], "url": "https://en.wikipedia.org/wiki/" + h["title"].replace(" ", "_"),
             "snippet": re.sub(r"<[^>]+>", "", h.get("snippet", ""))} for h in r.json()["query"]["search"]]


def page_text(html: str) -> tuple[str, str]:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "nav", "footer", "header", "form", "svg", "aside"]):
        tag.decompose()
    title = soup.title.get_text(strip=True) if soup.title else ""
    main = soup.find("article") or soup.find("main") or soup.body or soup
    lines = [ln.strip() for ln in main.get_text("\n").splitlines()]
    text = "\n".join(ln for ln in lines if len(ln) > 1)
    return title, re.sub(r"\n{3,}", "\n\n", text)


def _format(hits: list[dict]) -> str:
    return "\n\n".join(f"[{i}] {h['title']}\n{h['url']}\n{h['snippet']}" for i, h in enumerate(hits, 1))


def _search_all(query: str, max_results: int) -> str:
    """Ask all web engines at the same time and take the first that has results, so one slow or blocked engine
    no longer adds its whole timeout. Wikipedia is only a last resort and is labelled as not being live data."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from concurrent.futures import TimeoutError as FutureTimeout  # a different class from TimeoutError before Python 3.11

    errors: list[str] = []
    engines = ([google_search] if os.getenv("GEMINI_API_KEY") and os.getenv("ADAM_GOOGLE_SEARCH", "1") != "0" else []) \
        + ([tavily_search] if os.getenv("TAVILY_API_KEY") else []) + ([brave_search] if os.getenv("BRAVE_API_KEY") else []) \
        + ([groq_search] if os.getenv("GROQ_API_KEY") else []) + [metasearch, ddg_search]  # keyed APIs only when a key is configured
    now = time.time()
    engines = [e for e in engines if _cooldown.get(e.__name__, 0) <= now] or engines  # skip engines that just failed
    pool = ThreadPoolExecutor(max_workers=len(engines))
    try:
        futures = {pool.submit(engine, query, max_results): engine.__name__ for engine in engines}
        try:
            for future in as_completed(futures, timeout=SEARCH_TIMEOUT + 7):
                try:
                    hits = future.result()
                except Exception as exc:  # network blocked, layout change, quota, ...
                    errors.append(f"{futures[future]}: {str(exc)[:120]}")
                    _cooldown[futures[future]] = time.time() + COOLDOWN_SECONDS  # do not wait for it again for a while
                    continue
                if hits:
                    return _format(hits)
                errors.append(f"{futures[future]}: no results")
        except FutureTimeout:
            errors.append("web engines timed out")
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    try:
        hits = wikipedia_search(query, max_results)
    except Exception as exc:
        return "No results. " + "; ".join(errors + [f"wikipedia_search: {str(exc)[:120]}"])
    if not hits:
        return "No results. " + "; ".join(errors)
    return ("NOTE: the live web search engines returned nothing (" + "; ".join(errors) + "), so these are Wikipedia "
            "articles, not current data. Do not repeat this search; tell the user live data could not be fetched, "
            "or try read_webpage on a specific source page.\n\n" + _format(hits))


def register(reg: ToolRegistry, ctx: ToolContext) -> None:

    @reg.register("web_search", "Search the web. Returns titles, URLs and snippets. Use read_webpage to read a result in full.",
                  {"query": ("string", "Search query"), "max_results": ("integer", "1-10, default 6")}, required=["query"])
    def web_search(query: str, max_results: int = 6) -> str:
        max_results = max(1, min(int(max_results), 10))
        cached = _search_cache.get((query.lower().strip(), max_results))
        if cached and time.time() - cached[0] < CACHE_SECONDS:
            return cached[1]
        text = _search_all(query, max_results)
        _search_cache[(query.lower().strip(), max_results)] = (time.time(), text)
        return text

    @reg.register("read_webpage", "Download a web page and return its readable text (truncated).",
                  {"url": ("string", "Full http(s) URL"), "max_chars": ("integer", "Default 6000")}, required=["url"])
    def read_webpage(url: str, max_chars: int = 6000) -> str:
        import requests

        if not url.startswith(("http://", "https://")):
            return "ERROR: only http(s) URLs are supported"
        r = requests.get(url, headers=HEADERS, timeout=TIMEOUT)
        r.raise_for_status()
        if "html" not in r.headers.get("content-type", "html"):
            return f"ERROR: not an HTML page ({r.headers.get('content-type')})"
        title, text = page_text(r.text)
        max_chars = max(500, min(int(max_chars), 15000))
        more = f"\n...[truncated, {len(text)} chars total]" if len(text) > max_chars else ""
        return f"TITLE: {title}\nURL: {url}\n\n{text[:max_chars]}{more}"

    @reg.register("get_weather", "Current weather and a daily forecast (up to 7 days) for a place.",
                  {"place": ("string", "City name, e.g. 'Pune' or 'Goa, India'"),
                   "days": ("integer", "Forecast days 1-7, default 3")}, required=["place"])
    def get_weather(place: str, days: int = 3) -> dict:
        import requests

        city = place.split(",")[0].strip()
        geo = requests.get("https://geocoding-api.open-meteo.com/v1/search", headers=HEADERS, timeout=TIMEOUT,
                           params={"name": city, "count": 5}).json().get("results") or []
        if not geo:
            return {"error": f"place '{place}' not found"}
        # Prefer a match on the country/region the user wrote, e.g. "Goa, India".
        hint = place.lower()
        loc = next((g for g in geo if g.get("country", "").lower() in hint or g.get("admin1", "").lower() in hint), geo[0])
        days = max(1, min(int(days), 7))
        fc = requests.get("https://api.open-meteo.com/v1/forecast", headers=HEADERS, timeout=TIMEOUT, params={
            "latitude": loc["latitude"], "longitude": loc["longitude"], "timezone": "auto", "forecast_days": days,
            "current": "temperature_2m,apparent_temperature,relative_humidity_2m,weather_code,wind_speed_10m",
            "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
        }).json()
        cur, d = fc["current"], fc["daily"]
        return {
            "location": f"{loc['name']}, {loc.get('admin1', '')}, {loc.get('country', '')}".replace(", ,", ","),
            "now": {"temp_c": cur["temperature_2m"], "feels_like_c": cur["apparent_temperature"],
                    "humidity_pct": cur["relative_humidity_2m"], "wind_kmh": cur["wind_speed_10m"],
                    "conditions": WMO.get(cur["weather_code"], f"code {cur['weather_code']}")},
            "daily": [{"date": d["time"][i], "min_c": d["temperature_2m_min"][i], "max_c": d["temperature_2m_max"][i],
                       "rain_chance_pct": d["precipitation_probability_max"][i],
                       "conditions": WMO.get(d["weather_code"][i], f"code {d['weather_code'][i]}")} for i in range(len(d["time"]))],
        }
