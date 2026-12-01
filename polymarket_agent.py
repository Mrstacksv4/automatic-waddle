from datetime import datetime, timezone, timedelta
import json
import os
import re
import subprocess
import time
import requests
from openai import OpenAI
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# ================= CONFIGURATION (LOADED FROM GITHUB SECRETS) =================
TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID   = os.environ.get("TELEGRAM_CHAT_ID")

LLM_API_KEY  = os.environ.get("LLM_API_KEY")
LLM_BASE_URL = os.environ.get("LLM_BASE_URL",
                              "https://generativelanguage.googleapis.com/v1beta/openai/")
LLM_MODEL    = os.environ.get("LLM_MODEL", "gemini-flash-latest")

# Optional Groq fallback — only activates if GROQ_API_KEY is set.
GROQ_API_KEY  = os.environ.get("GROQ_API_KEY", "")
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_MODEL    = os.environ.get("GROQ_MODEL", "llama-3.1-70b-versatile")

TAVILY_API_KEY = os.environ.get("TAVILY_API_KEY")

INCLUDE_SPORTS = os.environ.get("INCLUDE_SPORTS", "false").lower() == "true"

BANKROLL_USD          = 100.0
MAX_BET_PERCENT       = 0.07
MIN_EDGE_PERCENT      = 12.0
MAX_DAYS_TO_RESOLVE   = 7
PRICE_SHIFT_THRESHOLD = 0.08
STATE_FILE            = "alerted_markets.json"
MAX_MARKETS_PER_RUN   = 3
SLEEP_BETWEEN_MARKETS = 4.0

GAMMA_URL    = "https://gamma-api.polymarket.com/markets"
TAVILY_URL   = "https://api.tavily.com/search"
TELEGRAM_URL = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
# ==============================================================================

client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL, timeout=30.0, max_retries=3)
groq_client = (
    OpenAI(api_key=GROQ_API_KEY, base_url=GROQ_BASE_URL, timeout=30.0, max_retries=2)
    if GROQ_API_KEY else None
)


# ---------- HTTP SESSION ----------
def _build_session() -> requests.Session:
    retry = Retry(
        total=5, connect=5, read=5, status=5,
        backoff_factor=0.8,
        status_forcelist=[408, 425, 429, 500, 502, 503, 504],
        allowed_methods=frozenset(["GET", "POST", "HEAD"]),
        respect_retry_after_header=True,
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=10, pool_maxsize=10)
    s = requests.Session()
    s.mount("http://", adapter)
    s.mount("https://", adapter)
    s.headers.update({"User-Agent": "polymarket-agent/2.4"})
    return s


session = _build_session()


def safe_get_json(url, **kw):
    try:
        kw.setdefault("timeout", 10)
        r = session.get(url, **kw)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        print(f"[GET] {url} failed: {e}")
        return None


def safe_post_json(url, **kw):
    try:
        kw.setdefault("timeout", 15)
        r = session.post(url, **kw)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        print(f"[POST] {url} failed: {e}")
        return None


# ---------- STATE ----------
def load_alert_history() -> dict:
    if not os.path.exists(STATE_FILE):
        return {}
    try:
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except Exception as e:
        print(f"[STATE] load failed: {e}")
        return {}


def save_alert_history(history: dict) -> None:
    try:
        tmp = f"{STATE_FILE}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2, sort_keys=True)
        os.replace(tmp, STATE_FILE)
    except Exception as e:
        print(f"[STATE] save failed: {e}")


def persist_state_to_git() -> None:
    if os.getenv("GITHUB_ACTIONS") != "true":
        return
    try:
        subprocess.run(["git", "config", "user.name", "github-actions[bot]"], check=False)
        subprocess.run(
            ["git", "config", "user.email", "github-actions[bot]@users.noreply.github.com"],
            check=False,
        )
        subprocess.run(["git", "add", STATE_FILE], check=False)
        c = subprocess.run(
            ["git", "commit", "-m", "chore: update alerted_markets.json [skip ci]"],
            capture_output=True, text=True,
        )
        if c.returncode == 0:
            # First try to push
            push = subprocess.run(["git", "push"], capture_output=True, text=True, timeout=60)
            if push.returncode != 0:
                # If rejected, pull latest and try again
                print("[STATE] Push rejected, pulling remote changes...")
                subprocess.run(["git", "pull", "--rebase"], check=False, timeout=60)
                subprocess.run(["git", "push"], check=False, timeout=60)
        else:
            print("[STATE] no changes to commit.")
    except Exception as e:
        print(f"[STATE] git persist failed: {e}")


def should_analyze_or_alert(slug: str, current_yes_price: float, history: dict) -> bool:
    if slug not in history:
        return True
    try:
        last_price = float(history[slug].get("last_yes_price", 0.0))
    except (TypeError, ValueError):
        return True
    return abs(current_yes_price - last_price) >= PRICE_SHIFT_THRESHOLD


# ---------- DATA FETCHERS ----------
def get_live_crypto_prices() -> dict:
    prices = {}
    for symbol in ["BTC", "ETH", "SOL"]:
        data = safe_get_json(f"https://api.coinbase.com/v2/prices/{symbol}-USD/spot", timeout=5)
        if data and "data" in data and "amount" in data["data"]:
            try:
                prices[f"{symbol}USDT"] = float(data["data"]["amount"])
            except (TypeError, ValueError):
                pass
    return prices


def fetch_polymarket_markets(limit: int = 100) -> list:
    now = datetime.now(timezone.utc)
    min_end = (now + timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    max_end = (now + timedelta(days=MAX_DAYS_TO_RESOLVE)).strftime("%Y-%m-%dT%H:%M:%SZ")
    data = safe_get_json(
        GAMMA_URL,
        params={
            "active":       "true",
            "closed":       "false",
            "order":        "volume24hr",
            "ascending":    "false",
            "end_date_min": min_end,
            "end_date_max": max_end,
            "limit":        limit,
        },
        timeout=15,
    )
    return data if isinstance(data, list) else []


def _parse_outcome_prices(raw):
    if isinstance(raw, list):
        return raw
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return []
    return []


KEYWORDS = [
    "bitcoin", "btc", "ethereum", "eth", "solana", "sol", "xrp",
    "etf", "binance", "crypto",
    "sec", "fed", "trump", "election", "tariff", "rate",
    "openai", "ai",
]

SPORTS_KEYWORDS = [
    "nba", "nfl", "mlb", "nhl", "mls", "ufc", "f1",
    "premier league", "la liga", "champions league",
]

KW_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(k) + r"s?" for k in KEYWORDS) + r")\b",
    re.I,
)

SPORTS_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(k) + r"s?" for k in SPORTS_KEYWORDS) + r")\b",
    re.I,
) if INCLUDE_SPORTS else None

MATCHUP_PATTERN = re.compile(r"\bvs\.?\b", re.I) if INCLUDE_SPORTS else None


def filter_target_markets(markets: list, history: dict) -> list:
    filtered = []
    now = datetime.now(timezone.utc)

    for m in markets:
        try:
            question     = m.get("question", "") or ""
            description  = m.get("description", "") or ""
            end_date_str = m.get("endDate")
            slug         = m.get("slug", "") or ""
            condition_id = m.get("conditionId", "") or ""

            if not slug:
                continue

            text_blob = question + " " + description
            is_match = bool(KW_PATTERN.search(text_blob))
            if not is_match and INCLUDE_SPORTS:
                is_match = bool(
                    (SPORTS_PATTERN and SPORTS_PATTERN.search(text_blob))
                    or (MATCHUP_PATTERN and MATCHUP_PATTERN.search(question))
                )
            if not is_match:
                continue

            if not end_date_str:
                continue
            try:
                end_dt = datetime.fromisoformat(end_date_str.replace("Z", "+00:00"))
                days_left = (end_dt - now).total_seconds() / 86400
                if days_left < 0.05 or days_left > MAX_DAYS_TO_RESOLVE:
                    continue
            except Exception:
                continue

            raw = _parse_outcome_prices(m.get("outcomePrices", "[]"))
            if len(raw) < 2:
                continue
            yes_price = float(raw[0])
            no_price  = float(raw[1])
            if yes_price < 0.12 or yes_price > 0.88:
                continue

            if not should_analyze_or_alert(slug, yes_price, history):
                continue

            filtered.append({
                "question":     question,
                "rules":        description[:1200],
                "yes_price":    yes_price,
                "no_price":     no_price,
                "end_date":     end_date_str,
                "slug":         slug,
                "condition_id": condition_id,
            })
        except Exception as e:
            print(f"[FILTER] skipped market: {e}")
            continue

    return filtered[:MAX_MARKETS_PER_RUN]


def fetch_whale_activity(condition_id: str, top_n: int = 3, max_trades: int = 200) -> str:
    if not condition_id:
        return "Whale data unavailable (no conditionId)."

    data = safe_get_json(
        "https://data-api.polymarket.com/v2/trades",
        params={"condition": condition_id, "limit": max_trades},
        timeout=10,
    )
    if not isinstance(data, dict):
        return "Whale data unavailable (v2/trades bad response)."
    rows = data.get("data") or []
    if not rows:
        return "No recent whale trades found."

    wallets: dict[str, dict] = {}
    for r in rows:
        try:
            wallet = (
                r.get("proxy_wallet")
                or r.get("proxyWallet")
                or r.get("user")
                or r.get("maker")
                or ""
            ).lower()
            if not wallet:
                continue

            price = float(r.get("price") or 0)
            size  = float(r.get("size")  or 0)
            usd   = price * size
            if usd <= 0:
                continue

            side = str(r.get("side") or "").lower()
            sign = 1.0 if "buy" in side else (-1.0 if "sell" in side else 1.0)

            outcome_l = str(r.get("outcome") or "").strip().lower()
            if outcome_l in ("yes", "no"):
                bucket = outcome_l
            else:
                idx = r.get("outcome_index")
                if idx == 0:
                    bucket = "yes"
                elif idx == 1:
                    bucket = "no"
                else:
                    continue

            w = wallets.setdefault(wallet, {"vol": 0.0, "yes": 0.0, "no": 0.0})
            w["vol"] += usd
            w[bucket] += sign * usd
        except Exception:
            continue

    if not wallets:
        return "No parseable whale trades."

    top = sorted(wallets.items(), key=lambda kv: kv[1]["vol"], reverse=True)[:top_n]
    lines = []
    for wallet, w in top:
        net_yes = w["yes"]
        net_no  = -w["no"]
        if net_yes > net_no * 1.2:
            direction = "net BUY YES"
        elif net_no > net_yes * 1.2:
            direction = "net BUY NO"
        else:
            direction = "mixed / balanced"
        lines.append(f"- {wallet[:6]}…{wallet[-4:]} | ${w['vol']:.0f} vol | {direction}")
    return "\n".join(lines)


def search_live_news(query: str) -> str:
    data = safe_post_json(
        TAVILY_URL,
        json={
            "api_key": TAVILY_API_KEY,
            "query": query,
            "search_depth": "basic",
            "max_results": 4,
            "include_answer": True,
        },
        timeout=15,
    )
    if not data:
        return "Search unavailable."
    try:
        snippets = [
            f"- {r['title']}: {r['content'][:250]}"
            for r in data.get("results", [])
        ]
        return "\n".join(snippets) if snippets else "No verified news found."
    except Exception as e:
        return f"Search parse error: {e}"


# ---------- LLM ----------
def _skip_result(market: dict, reason: str) -> dict:
    return {
        "verdict": "SKIP",
        "true_yes_prob": 50.0,
        "edge_percent": 0.0,
        "suggested_limit_price": market["yes_price"],
        "reasons": [reason],
    }


def _call_llm(client_obj, model_name: str, prompt: str, market: dict) -> dict:
    """Single API call + JSON parse. Raises on any failure."""
    resp = client_obj.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        temperature=0.1,
    )
    raw = resp.choices[0].message.content or ""
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.split("```", 2)[1]
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.rsplit("```", 1)[0].strip()
    data = json.loads(raw)

    verdict = str(data.get("verdict", "SKIP")).upper().strip()
    if verdict not in {"BUY YES", "BUY NO", "SKIP"}:
        verdict = "SKIP"
    return {
        "verdict":               verdict,
        "true_yes_prob":         float(data.get("true_yes_prob", 50)),
        "edge_percent":          float(data.get("edge_percent", 0.0)),
        "suggested_limit_price": float(
            data.get("suggested_limit_price", market["yes_price"])
        ),
        "reasons":               list(data.get("reasons", []))[:5],
    }


def analyze_market(market: dict, crypto_prices: dict,
                   news_context: str, whale_context: str) -> dict:
    prompt = f"""
You are an elite Polymarket quantitative analyst. Evaluate this market objectively.

MARKET QUESTION: {market['question']}
EXACT RESOLUTION RULES: {market['rules']}
DEADLINE (UTC): {market['end_date']}
CURRENT POLYMARKET ODDS: YES = ${market['yes_price']:.2f} ({market['yes_price']*100:.1f}%) | NO = ${market['no_price']:.2f} ({market['no_price']*100:.1f}%)

LIVE CRYPTO SPOT PRICES: {json.dumps(crypto_prices)}

RECENT VERIFIED WEB NEWS:
{news_context}

TOP-VOLUME WALLET ACTIVITY ON THIS MARKET (last ~200 trades):
{whale_context}

INSTRUCTIONS:
1. Check the exact resolution source and criteria in the rules.
2. Estimate the TRUE probability (0-100%) of YES based strictly on verified facts and current prices.
3. Treat whale flow as a SECONDARY signal — smart-money confirmation, not proof.
4. Calculate edge: (True Probability - Market Price).
5. Only recommend "BUY YES" or "BUY NO" if edge >= {MIN_EDGE_PERCENT}%. Otherwise output "SKIP".

Respond ONLY in valid JSON with these exact keys:
{{
  "verdict": "BUY YES" | "BUY NO" | "SKIP",
  "true_yes_prob": 65,
  "edge_percent": 15.0,
  "suggested_limit_price": 0.51,
  "reasons": ["Bullet 1", "Bullet 2", "Bullet 3"]
}}
"""
    # --- Pass 1: Gemini family ---
    gemini_models = [
        LLM_MODEL,
        "gemini-3.8-flash",
        "gemini-3.5-flash",
        "gemini-flash-lite-latest",
    ]
    seen = set()
    gemini_models = [m for m in gemini_models if not (m in seen or seen.add(m))]

    gemini_exhausted = False
    for attempt in range(1, 3):
        for model in gemini_models:
            try:
                return _call_llm(client, model, prompt, market)
            except Exception as e:
                msg = str(e)
                if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                    print(f"[LLM] {model}: rate-limited — switching to Groq fallback")
                    gemini_exhausted = True
                    break
                if "404" in msg or "NOT_FOUND" in msg:
                    print(f"[LLM] {model}: retired — trying next model")
                    continue
                if "503" in msg or "UNAVAILABLE" in msg:
                    print(f"[LLM] {model}: overloaded — trying next model")
                    continue
                print(f"[LLM] {model}: {msg[:120]} — trying next model")
                continue
        if gemini_exhausted:
            break
        print(f"[LLM] all gemini models failed (round {attempt}); backing off {2 ** attempt}s")
        time.sleep(2 ** attempt)

    # --- Pass 2: Groq fallback (separate quota, separate infrastructure) ---
    if groq_client is not None:
        try:
            print(f"[LLM] trying Groq fallback ({GROQ_MODEL})…")
            return _call_llm(groq_client, GROQ_MODEL, prompt, market)
        except Exception as e:
            print(f"[LLM] Groq also failed: {str(e)[:120]}")
    else:
        print("[LLM] no Groq fallback configured (GROQ_API_KEY not set)")

    return _skip_result(market, "All LLM providers unavailable — skipped.")


# ---------- TELEGRAM ----------
def send_telegram_alert(market: dict, analysis: dict, is_price_update: bool = False) -> bool:
    max_stake = round(BANKROLL_USD * MAX_BET_PERCENT, 2)
    url = (
        f"https://polymarket.com/event/{market['slug']}"
        if market["slug"] else "https://polymarket.com"
    )
    reasons_text = "\n".join(f"• {r}" for r in analysis.get("reasons", []))
    tag = "🔄 *PRICE SHIFT ALERT*" if is_price_update else "🚨 *NEW POLYMARKET EDGE*"

    msg = (
        f"{tag}\n\n"
        f"*Market:* {market['question']}\n"
        f"*Current Odds:* YES `${market['yes_price']:.2f}` | NO `${market['no_price']:.2f}`\n"
        f"*AI True YES Prob:* `{analysis['true_yes_prob']}%` (Edge: `+{analysis['edge_percent']}%`)\n\n"
        f"✅ *VERDICT:* *{analysis['verdict']}*\n"
        f"🎯 *Suggested Limit:* `${analysis['suggested_limit_price']}` "
        f"(Max Stake: `${max_stake}`)\n\n"
        f"*Diligent Research Summary:*\n{reasons_text}\n\n"
        f"🔗 [Open Market on Polymarket]({url})"
    )

    resp = safe_post_json(
        TELEGRAM_URL,
        json={
            "chat_id": TELEGRAM_CHAT_ID,
            "text": msg,
            "parse_mode": "Markdown",
            "disable_web_page_preview": True,
        },
        timeout=10,
    )
    return bool(resp and resp.get("ok"))


# ---------- ORCHESTRATOR ----------
def run_agent() -> None:
    groq_status = "on" if groq_client else "off"
    print(f"[{datetime.now(timezone.utc).isoformat()}] Scan starting "
          f"(model={LLM_MODEL}, groq={groq_status}, sports={INCLUDE_SPORTS})…")
    history = load_alert_history()

    crypto_prices  = get_live_crypto_prices()
    raw_markets    = fetch_polymarket_markets()
    target_markets = filter_target_markets(raw_markets, history)

    print(f"Live prices: {crypto_prices}")
    label = "News/Crypto/Sports" if INCLUDE_SPORTS else "News/Crypto"
    print(f"Found {len(target_markets)} new/updated {label} markets.")

    new_alerts = 0
    for m in target_markets:
        try:
            news     = search_live_news(m["question"])
            whale    = fetch_whale_activity(m["condition_id"])
            analysis = analyze_market(m, crypto_prices, news, whale)

            print(
                f"→ {m['question'][:50]}… | {analysis['verdict']} "
                f"(edge {analysis['edge_percent']}%)"
            )

            if analysis["verdict"] not in ("BUY YES", "BUY NO"):
                continue
            if analysis["edge_percent"] < MIN_EDGE_PERCENT:
                continue

            is_update = m["slug"] in history
            if send_telegram_alert(m, analysis, is_price_update=is_update):
                history[m["slug"]] = {
                    "last_yes_price": m["yes_price"],
                    "verdict":        analysis["verdict"],
                    "edge_percent":   analysis["edge_percent"],
                    "alerted_at":     datetime.now(timezone.utc).isoformat(),
                }
                new_alerts += 1
                print("  ↳ alert sent.")
            else:
                print("  ↳ Telegram send failed (will retry next run).")
        except Exception as e:
            print(f"[MARKET] skipped due to error: {e}")
        finally:
            time.sleep(SLEEP_BETWEEN_MARKETS)

    save_alert_history(history)
    persist_state_to_git()
    print(f"Scan complete. New alerts: {new_alerts}. Tracked: {len(history)}.")


if __name__ == "__main__":
    run_agent()

