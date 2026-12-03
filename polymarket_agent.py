from datetime import datetime, timezone, timedelta
import json
import os
import re
import subprocess
import time
import csv
import requests
from openai import OpenAI
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# Optional Polymarket Execution imports
try:
    from py_clob_client.client import ClobClient
    from py_clob_client.clob_types import OrderArgs, OrderType
    from py_clob_client.order_builder.constants import BUY
    CLOB_AVAILABLE = True
except ImportError:
    CLOB_AVAILABLE = False

# ================= CONFIGURATION =================
TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID   = os.environ.get("TELEGRAM_CHAT_ID")

LLM_API_KEY  = os.environ.get("LLM_API_KEY")
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/")
LLM_MODEL    = os.environ.get("LLM_MODEL", "gemini-flash-latest")

GROQ_API_KEY  = os.environ.get("GROQ_API_KEY", "")
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_MODEL    = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")

TAVILY_API_KEY = os.environ.get("TAVILY_API_KEY")

# Execution Settings
POLYMARKET_PRIVATE_KEY = os.environ.get("POLYMARKET_PRIVATE_KEY", "")
POLYMARKET_FUNDER_ADDRESS = os.environ.get("POLYMARKET_FUNDER_ADDRESS", "")
DRY_RUN = os.environ.get("DRY_RUN", "true").lower() == "true"

# Bankroll & Kelly Settings
BANKROLL_USD          = 100.0
MAX_BET_PERCENT       = 0.07  # Absolute cap (7%)
KELLY_FRACTION        = 0.5   # Half-Kelly to reduce variance
MIN_EDGE_PERCENT      = 12.0
MAX_DAYS_TO_RESOLVE   = 7
PRICE_SHIFT_THRESHOLD = 0.08
STATE_FILE            = "alerted_markets.json"
TRADE_LOG_FILE        = "trade_history.csv"
MAX_MARKETS_PER_RUN   = 5  # Increased from 3 to cover more categories
SLEEP_BETWEEN_MARKETS = 4.0

GAMMA_URL    = "https://gamma-api.polymarket.com/markets"
TAVILY_URL   = "https://api.tavily.com/search"
TELEGRAM_URL = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
# ==============================================================================

client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL, timeout=30.0, max_retries=3)
groq_client = OpenAI(api_key=GROQ_API_KEY, base_url=GROQ_BASE_URL, timeout=30.0) if GROQ_API_KEY else None

def _build_session() -> requests.Session:
    retry = Retry(total=5, backoff_factor=0.8, status_forcelist=[408, 425, 429, 500, 502, 503, 504])
    adapter = HTTPAdapter(max_retries=retry)
    s = requests.Session()
    s.mount("http://", adapter)
    s.mount("https://", adapter)
    s.headers.update({"User-Agent": "polymarket-agent/3.1"})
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

# ---------- STATE & TRACKING ----------
def load_alert_history() -> dict:
    if not os.path.exists(STATE_FILE): return {}
    try:
        with open(STATE_FILE, "r", encoding="utf-8") as f: return json.load(f)
    except: return {}

def save_alert_history(history: dict) -> None:
    try:
        with open(f"{STATE_FILE}.tmp", "w", encoding="utf-8") as f: json.dump(history, f, indent=2)
        os.replace(f"{STATE_FILE}.tmp", STATE_FILE)
    except: pass

def log_trade_to_csv(market: dict, analysis: dict, bet_size: float):
    file_exists = os.path.isfile(TRADE_LOG_FILE)
    try:
        with open(TRADE_LOG_FILE, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["Date", "Market", "Verdict", "Entry Price", "AI Prob", "Edge", "Bet Size", "Dry Run"])
            writer.writerow([
                datetime.now(timezone.utc).isoformat(),
                market["question"],
                analysis["verdict"],
                market["yes_price"] if "YES" in analysis["verdict"] else market["no_price"],
                analysis["true_yes_prob"],
                analysis["edge_percent"],
                bet_size,
                DRY_RUN
            ])
    except Exception as e:
        print(f"[CSV] Log failed: {e}")

def persist_state_to_git() -> None:
    if os.getenv("GITHUB_ACTIONS") != "true": return
    try:
        subprocess.run(["git", "config", "user.name", "github-actions[bot]"], check=False)
        subprocess.run(["git", "config", "user.email", "github-actions[bot]@users.noreply.github.com"], check=False)
        subprocess.run(["git", "add", STATE_FILE, TRADE_LOG_FILE], check=False)
        c = subprocess.run(["git", "commit", "-m", "chore: update state and trade log [skip ci]"], capture_output=True, text=True)
        if c.returncode == 0:
            push = subprocess.run(["git", "push"], capture_output=True, text=True)
            if push.returncode != 0:
                subprocess.run(["git", "pull", "--rebase"], check=False)
                subprocess.run(["git", "push"], check=False)
    except: pass

# ---------- DATA FETCHERS ----------
def get_live_crypto_prices() -> dict:
    prices = {}
    for symbol in ["BTC", "ETH", "SOL"]:
        data = safe_get_json(f"https://api.coinbase.com/v2/prices/{symbol}-USD/spot", timeout=5)
        if data and "data" in data:
            prices[f"{symbol}USDT"] = float(data["data"]["amount"])
    return prices

def fetch_polymarket_markets(limit=100) -> list:
    now = datetime.now(timezone.utc)
    params = {
        "active": "true", "closed": "false", "order": "volume24hr", "ascending": "false",
        "end_date_min": (now + timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "end_date_max": (now + timedelta(days=MAX_DAYS_TO_RESOLVE)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "limit": limit,
    }
    data = safe_get_json(GAMMA_URL, params=params, timeout=15)
    return data if isinstance(data, list) else []

def _parse_outcome_prices(raw):
    if isinstance(raw, list): return raw
    if isinstance(raw, str): return json.loads(raw)
    return []

def filter_target_markets(markets: list, history: dict) -> list:
    # Expanded to cover all requested categories
    KEYWORDS = [
        "breaking", "news", "politics", "sports", "crypto", "tech", "esports", "iran",
        "finance", "geopolitics", "elections", "culture", "economy", "weather", "art", "compute",
        "bitcoin", "btc", "ethereum", "eth", "solana", "sol", "xrp", "etf", "binance",
        "sec", "fed", "trump", "tariff", "rate", "harris", "biden",
        "nba", "nfl", "mlb", "nhl", "mls", "ufc", "f1", "league", "cup", "match", "vs",
        "openai", "ai", "apple", "google", "meta", "tesla",
        "rain", "snow", "temperature", "heat", "storm", "movie", "album", "grammy", "oscar"
    ]
    KW_PATTERN = re.compile(r"\b(" + "|".join(re.escape(k) + r"s?" for k in KEYWORDS) + r")\b", re.I)
    
    filtered = []
    now = datetime.now(timezone.utc)

    for m in markets:
        try:
            q = m.get("question", "") or ""
            desc = m.get("description", "") or ""
            slug = m.get("slug", "") or ""
            cond_id = m.get("conditionId", "") or ""
            end_date_str = m.get("endDate")

            # Check if any category matches
            if not slug or not KW_PATTERN.search(q + " " + desc): continue
            if not end_date_str: continue

            end_dt = datetime.fromisoformat(end_date_str.replace("Z", "+00:00"))
            days_left = (end_dt - now).total_seconds() / 86400
            if days_left < 0.05 or days_left > MAX_DAYS_TO_RESOLVE: continue

            raw_prices = _parse_outcome_prices(m.get("outcomePrices", "[]"))
            if len(raw_prices) < 2: continue
            
            yes_price, no_price = float(raw_prices[0]), float(raw_prices[1])
            if yes_price < 0.12 or yes_price > 0.88: continue

            # Dedupe check
            if slug in history and abs(yes_price - float(history[slug].get("last_yes_price", 0))) < PRICE_SHIFT_THRESHOLD:
                continue

            filtered.append({
                "question": q, "rules": desc[:1200], "yes_price": yes_price, "no_price": no_price,
                "end_date": end_date_str, "slug": slug, "condition_id": cond_id,
                "token_id_yes": m.get("clobTokenIds", ["", ""])[0] if m.get("clobTokenIds") else None
            })
        except: continue
    return filtered[:MAX_MARKETS_PER_RUN]

def fetch_whale_activity(condition_id: str) -> str:
    if not condition_id: return "Unavailable."
    data = safe_get_json("https://data-api.polymarket.com/v2/trades", params={"condition": condition_id, "limit": 200})
    if not isinstance(data, dict) or not data.get("data"): return "No recent trades."

    wallets = {}
    for r in data["data"]:
        try:
            w = r.get("proxy_wallet", "").lower()
            usd = float(r.get("price", 0)) * float(r.get("size", 0))
            side = str(r.get("side", "")).lower()
            sign = 1.0 if "buy" in side else -1.0
            outcome = str(r.get("outcome", "")).lower()
            if not w or usd <= 0: continue

            if w not in wallets: wallets[w] = {"vol": 0.0, "yes": 0.0, "no": 0.0}
            wallets[w]["vol"] += usd
            if "yes" in outcome: wallets[w]["yes"] += sign * usd
            elif "no" in outcome: wallets[w]["no"] += sign * usd
        except: continue

    top = sorted(wallets.items(), key=lambda x: x[1]["vol"], reverse=True)[:3]
    lines = []
    for w, d in top:
        net_yes, net_no = d["yes"], -d["no"]
        dir = "net BUY YES" if net_yes > net_no * 1.2 else ("net BUY NO" if net_no > net_yes * 1.2 else "mixed")
        lines.append(f"- {w[:6]}... | ${d['vol']:.0f} vol | {dir}")
    return "\n".join(lines) if lines else "No top wallets identified."

def search_live_news(query: str, is_sports: bool = False) -> str:
    search_query = query
    if is_sports:
        search_query = f"{query} betting odds moneyline prediction"
        
    data = safe_post_json(TAVILY_URL, json={"api_key": TAVILY_API_KEY, "query": search_query, "max_results": 4, "include_answer": True})
    if not data: return "Search unavailable."
    return "\n".join([f"- {r['title']}: {r['content'][:250]}" for r in data.get("results", [])])

# ---------- KELLY CRITERION ----------
def calculate_kelly_bet(true_prob_pct: float, market_price: float) -> float:
    p = true_prob_pct / 100.0
    q = 1.0 - p
    c = market_price
    if p <= c: return 0.0
    b = (1.0 - c) / c
    f_star = (p * b - q) / b
    bet_size = BANKROLL_USD * (f_star * KELLY_FRACTION)
    max_stake = BANKROLL_USD * MAX_BET_PERCENT
    return round(min(bet_size, max_stake), 2)

# ---------- LLM ANALYSIS ----------
def analyze_market(market: dict, crypto_prices: dict, news: str, whale: str) -> dict:
    prompt = f"""
You are an elite Polymarket quantitative analyst. Evaluate this market objectively.
MARKET: {market['question']}
RULES: {market['rules']}
DEADLINE: {market['end_date']}
ODDS: YES = ${market['yes_price']:.2f} | NO = ${market['no_price']:.2f}

LIVE CRYPTO PRICES: {json.dumps(crypto_prices)}
NEWS: {news}
WHALE ACTIVITY: {whale}

INSTRUCTIONS:
1. Determine the category of this market (Crypto, Sports, Politics, Weather, etc.).
2. Based on the category, use the provided news and live prices to estimate the TRUE probability of YES.
   - If Crypto: compare live Coinbase prices to the target.
   - If Sports: look for injury/lineup news in the search results.
   - If Politics/Geopolitics: assess the latest polling or legislative news.
3. Calculate edge: (True Prob - Market Price).
4. Only recommend BUY if edge >= 12%. Otherwise output SKIP.

Respond ONLY in valid JSON:
{{
  "verdict": "BUY YES" | "BUY NO" | "SKIP",
  "true_yes_prob": 65,
  "edge_percent": 15.0,
  "suggested_limit_price": 0.51,
  "reasons": ["Bullet 1", "Bullet 2"]
}}
"""
    gemini_models = [LLM_MODEL, "gemini-3.8-flash", "gemini-3.5-flash", "gemini-flash-lite-latest"]
    gemini_exhausted = False
    for model in gemini_models:
        try:
            res = client.chat.completions.create(model=model, messages=[{"role":"user","content":prompt}], response_format={"type":"json_object"})
            raw = res.choices[0].message.content.replace("```json","").replace("```","").strip()
            return json.loads(raw)
        except Exception as e:
            if "429" in str(e): gemini_exhausted = True; break
            continue

    if groq_client:
        try:
            print(f"[LLM] trying Groq fallback ({GROQ_MODEL})...")
            res = groq_client.chat.completions.create(model=GROQ_MODEL, messages=[{"role":"user","content":prompt}], response_format={"type":"json_object"})
            raw = res.choices[0].message.content.replace("```json","").replace("```","").strip()
            return json.loads(raw)
        except Exception as e:
            print(f"[LLM] Groq failed: {e}")
            
    return {"verdict": "SKIP", "true_yes_prob": 50.0, "edge_percent": 0.0, "suggested_limit_price": 0, "reasons": ["LLM Unavailable"]}

# ---------- EXECUTION ----------
def execute_trade(market: dict, analysis: dict, bet_size: float) -> bool:
    if DRY_RUN:
        print(f"  ↳ [DRY RUN] Would buy {analysis['verdict']} for ${bet_size}")
        return True
        
    if not CLOB_AVAILABLE or not POLYMARKET_PRIVATE_KEY or not market.get("token_id_yes"):
        print("  ↳ [EXEC] Failed: Missing CLOB library, private key, or token ID.")
        return False

    try:
        clob = ClobClient("https://clob.polymarket.com", key=POLYMARKET_PRIVATE_KEY, chain_id=137)
        clob.set_api_creds(clob.create_or_derive_api_creds())
        
        price = analysis["suggested_limit_price"] if analysis["suggested_limit_price"] > 0 else market["yes_price"]
        shares = round(bet_size / price, 2)
        
        order_args = OrderArgs(price=price, size=shares, side=BUY, token_id=market["token_id_yes"])
        signed_order = clob.create_order(order_args)
        resp = clob.post_order(signed_order, OrderType.GTC)
        
        if resp.get("success"):
            print(f"  ↳ [EXEC] Successfully bought {shares} shares at ${price}")
            return True
        else:
            print(f"  ↳ [EXEC] Order failed: {resp}")
            return False
    except Exception as e:
        print(f"  ↳ [EXEC] Exception: {e}")
        return False

# ---------- TELEGRAM ----------
def send_telegram(market: dict, analysis: dict, bet_size: float):
    url = f"https://polymarket.com/event/{market['slug']}"
    msg = (
        f"{'🧪 [PAPER TRADE]' if DRY_RUN else '🚨 [LIVE EXECUTION]'}\n\n"
        f"*Market:* {market['question']}\n"
        f"*Edge:* `+{analysis['edge_percent']}%` | *AI Prob:* `{analysis['true_yes_prob']}%`\n"
        f"*Verdict:* *{analysis['verdict']}*\n"
        f"*Kelly Bet Size:* `${bet_size}` (Max 7%)\n\n"
        f"🔗 [Market Link]({url})"
    )
    safe_post_json(TELEGRAM_URL, json={"chat_id": TELEGRAM_CHAT_ID, "text": msg, "parse_mode": "Markdown"})

# ---------- MAIN ----------
def run_agent():
    print(f"[{datetime.now(timezone.utc).isoformat()}] Scan starting (Dry Run: {DRY_RUN})...")
    history = load_alert_history()
    
    crypto_prices = get_live_crypto_prices()
    markets = fetch_polymarket_markets()
    targets = filter_target_markets(markets, history)

    for m in targets:
        # 1. Detect if this is a sports/esports matchup
        is_sports = bool(re.search(r"\bvs\.?\b", m["question"], re.I))
        
        # 2. Pass the boolean to the search function
        news = search_live_news(m["question"], is_sports=is_sports)
        
        whale = fetch_whale_activity(m["condition_id"])
        analysis = analyze_market(m, crypto_prices, news, whale)
        
        print(f"→ {m['question'][:45]}... | {analysis['verdict']} (edge {analysis['edge_percent']}%)")

                # Calculate what the bet WOULD be
        entry_price = m["yes_price"] if "YES" in analysis["verdict"] else m["no_price"]
        kelly_bet = calculate_kelly_bet(analysis["true_yes_prob"], entry_price)
        
        # Log EVERYTHING to the CSV so you can see the bot is working
        log_trade_to_csv(m, analysis, kelly_bet)

        # Only execute if it passes filters
        if analysis["verdict"] not in ("BUY YES", "BUY NO"): continue
        if analysis["edge_percent"] < MIN_EDGE_PERCENT: continue
        if kelly_bet < 1.0: 
            print("  ↳ Kelly bet size too small (<$1). Skipping.")
            continue

        if execute_trade(m, analysis, kelly_bet):
            send_telegram(m, analysis, kelly_bet)
            history[m["slug"]] = {"last_yes_price": m["yes_price"], "verdict": analysis["verdict"]}
            
        time.sleep(SLEEP_BETWEEN_MARKETS)

    save_alert_history(history)
    persist_state_to_git()

if __name__ == "__main__":
    run_agent()
