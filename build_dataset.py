"""
build_dataset.py

Rebuilds a slice of the vgregoire/polymarket-users dataset from raw sources,
using the same table layouts and column names as the HF release.

Sources
  - Polymarket Gamma API   -> events, markets, predictions (metadata + resolution)
  - Goldsky orderbook subgraph -> raw on-chain OrderFilled events

Output (in --out)
  events.parquet, markets.parquet, predictions.parquet
  trades/year=YYYY/month=MM/day=DD/data.parquet
  ohlcv_1d.parquet
  user_pnl_summary.parquet
  user_event_pnl.parquet      (extra: per user per event PnL, for the skill test)
  user_features.parquet       (core subset of the 87 HF features)
  cleaning_log.json

Trades come from one of two places (--trades-source):
  hf (default)  reconciled on-chain trades from the HF dataset, filtered to the markets
                collected above. The public Goldsky subgraph is rate limited and being retired.
  subgraph      raw OrderFilled events from Goldsky, reconciled here (build_trades)

Usage
  python build_dataset.py --start 2025-10-01 --end 2025-10-31 --category Sports --max-events 300
  python build_dataset.py --start 2025-10-01 --end 2025-10-31 --trades-source subgraph
  python build_dataset.py --validate --start 2025-10-01 --end 2025-10-07
"""


# python build_dataset.py --start 2025-11-01 --end 2025-11-30 --category Sports Politics Culture Tech --max-events 100000 --lookback-days 30 --out data_big


import argparse
import json
import os
import time
from datetime import datetime, timedelta, timezone

import polars as pl
import requests

GAMMA_URL = "https://gamma-api.polymarket.com/events"
SUBGRAPH_URL = ("https://api.goldsky.com/api/public/project_cl6mb8i9h0003e201j6li0diw"
                "/subgraphs/orderbook-subgraph/0.0.1/gn")
HF_ROOT = "hf://datasets/vgregoire/polymarket-users"

# exchange contracts. a fill with taker == exchange is the duplicate taker-side event
EXCHANGES = {
    "0x4bfb41d5b3570defd03c39a9a4d8de6bd8b8982e",  # CTF exchange
    "0xc5d563a36ae78145c45a50134d48a1215220f80a",  # NegRisk CTF exchange
}

CATEGORIES = ["Sports", "Crypto", "Finance", "Politics", "Tech", "Culture", "Weather"]

# tag keyword -> canonical category
CATEGORY_KEYWORDS = {
    "Sports": ["sports", "nba", "nfl", "nhl", "mlb", "soccer", "football", "basketball", "baseball",
               "hockey", "tennis", "golf", "ufc", "mma", "boxing", "f1", "formula", "esports",
               "cricket", "ncaa", "olympics", "chess", "epl", "champions league"],
    "Crypto": ["crypto", "bitcoin", "btc", "ethereum", "eth", "solana", "nft", "memecoin", "airdrop", "xrp"],
    "Politics": ["politics", "election", "trump", "congress", "geopolitics", "ukraine", "middle east",
                 "world", "senate", "president"],
    "Finance": ["finance", "business", "economy", "economics", "stocks", "fed", "earnings",
                "inflation", "ipo", "commodities", "interest rates"],
    "Tech": ["tech", "ai", "science", "openai", "spacex", "apple", "google"],
    "Culture": ["culture", "pop-culture", "pop culture", "movies", "music", "awards", "entertainment",
                "celebrities", "tv", "art", "mentions", "tweets"],
    "Weather": ["weather", "climate", "temperature", "hurricane", "coronavirus", "covid"],
}

DEC = 1_000_000  # USDC and outcome tokens both use 6 decimals
HALF_SPREAD = 0.005


# ---------------------------------------------------------------- helpers

def get_json(url, params=None, body=None, tries=8):
    wait = 5.0
    for attempt in range(tries):
        sleep_for = wait
        try:
            if body is None:
                r = requests.get(url, params=params, timeout=60)
            else:
                r = requests.post(url, json=body, timeout=60)
            if r.status_code == 200:
                return r.json()
            # 4xx (not 429) = bad request / paging limit, retrying won't help
            if 400 <= r.status_code < 500 and r.status_code != 429:
                print(f"  http {r.status_code}: {r.text[:120]}")
                return None
            # rate limited: respect the server's wait if it gives one
            if r.status_code == 429 and r.headers.get("Retry-After", "").isdigit():
                sleep_for = max(sleep_for, float(r.headers["Retry-After"]))
            print(f"  http {r.status_code}, waiting {sleep_for:.0f}s, retry {attempt + 1}")
        except requests.RequestException as e:
            print(f"  error {e}, retry {attempt + 1}")
        time.sleep(sleep_for)
        wait = min(wait * 2, 120)
    raise RuntimeError(f"failed after {tries} tries: {url}")


def to_dt(s):
    if s is None or s == "":
        return None
    s = str(s).replace("Z", "+00:00").replace(" ", "T")
    try:
        d = datetime.fromisoformat(s)
    except ValueError:
        return None
    if d.tzinfo is None:
        d = d.replace(tzinfo=timezone.utc)
    return d


def map_category(tags):
    # first tag that matches a keyword wins
    labels = []
    for t in tags:
        labels.append(str(t.get("label") or t.get("slug") or ""))
    original = labels[0] if len(labels) > 0 else None
    for lab in labels:
        low = lab.lower()
        for cat in CATEGORY_KEYWORDS:
            for kw in CATEGORY_KEYWORDS[cat]:
                if low == kw or low.startswith(kw + " ") or low.endswith(" " + kw):
                    return cat, original
    return "Untagged", original


def parse_list(x):
    # gamma sends lists as json strings
    if x is None:
        return []
    if isinstance(x, list):
        return x
    try:
        return json.loads(x)
    except (ValueError, TypeError):
        return []


# ---------------------------------------------------------------- 1. metadata

def collect_events(start, end, category, max_events):
    if isinstance(category, str):
        category = [category]
    event_rows = []
    market_rows = []
    pred_rows = []
    start_dt = to_dt(start + "T00:00:00Z")
    end_dt = to_dt(end + "T23:59:59Z")

    # one day window at a time: the api refuses offsets past ~2000 (http 422)
    seen_events = set()
    day = start_dt
    while day <= end_dt and len(event_rows) < max_events:
        day_end = day + timedelta(days=1) - timedelta(seconds=1)
        offset = 0
        n_before = len(event_rows)
        while True:
            params = {
                "closed": "true",
                "limit": 100,
                "offset": offset,
                "end_date_min": day.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "end_date_max": day_end.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "order": "endDate",
                "ascending": "true",
            }
            page = get_json(GAMMA_URL, params=params)
            if page is None:
                print(f"  {day.date()}: paging limit hit at offset {offset}, some events this day may be missing")
                break
            if len(page) == 0:
                break

            for ev in page:
                if len(event_rows) >= max_events:
                    break
                # client side date check too, in case the api ignores the filter
                ev_end = to_dt(ev.get("endDate"))
                if ev_end is None or ev_end < start_dt or ev_end > end_dt:
                    continue
                cat, cat_orig = map_category(ev.get("tags") or [])
                if category is not None and cat not in category:
                    continue

                if str(ev.get("id")) in seen_events:
                    continue
                seen_events.add(str(ev.get("id")))

                markets = ev.get("markets") or []
                series = ev.get("series") or []
                series_id = series[0].get("slug") if len(series) > 0 else None
                event_id = str(ev.get("id"))

                event_rows.append({
                    "event_id": event_id,
                    "event_ticker": ev.get("ticker") or ev.get("slug"),
                    "series_id": series_id,
                    "title": ev.get("title"),
                    "category": cat,
                    "category_original": cat_orig,
                    "event_start_time": to_dt(ev.get("startDate")),
                    "mutually_exclusive": ev.get("negRisk"),
                    "volume": float(ev.get("volume") or 0.0),
                    "open_interest": float(ev.get("openInterest") or 0.0),
                    "n_questions": len(markets),
                    "multi_category_flag": False,
                })

                for m in markets:
                    outcomes = parse_list(m.get("outcomes"))
                    tokens = parse_list(m.get("clobTokenIds"))
                    prices = parse_list(m.get("outcomePrices"))
                    if len(tokens) == 0 or len(tokens) != len(outcomes):
                        continue

                    # winner: only when settled cleanly at 1/0
                    winners = []
                    clean = bool(m.get("closed")) and len(prices) == len(tokens)
                    for p in prices:
                        p = float(p)
                        if p >= 0.99:
                            winners.append(True)
                        elif p <= 0.01:
                            winners.append(False)
                        else:
                            clean = False
                    if not clean or sum(winners) != 1:
                        winners = [None] * len(tokens)

                    fee = int(float(m.get("takerBaseFee") or 0))
                    market_rows.append({
                        "market_id": int(m.get("id")),
                        "question": m.get("question"),
                        "category": cat,
                        "category_original": cat_orig,
                        "event_id": event_id,
                        "outcome_yes": [str(o).lower() for o in outcomes] == ["yes", "no"],
                        "market_start_time": to_dt(m.get("startDate")),
                        "close_time": to_dt(m.get("closedTime")),
                        "expiration_time": to_dt(m.get("endDate")),
                        "can_close_early": None,
                        "taker_base_fee": fee,
                        "has_fee": fee > 0,
                    })

                    for i in range(len(tokens)):
                        other = None
                        if len(tokens) == 2:
                            other = str(tokens[1 - i])
                        pred_rows.append({
                            "prediction_id": str(tokens[i]),
                            "market_id": int(m.get("id")),
                            "outcome": str(outcomes[i]),
                            "outcome_idx": i,
                            "n_outcomes": len(tokens),
                            "negative_token": other,
                            "winner": winners[i],
                        })

            if len(event_rows) >= max_events or len(page) < 100:
                break
            offset += 100
            time.sleep(0.2)
        print(f"  {day.date()}: +{len(event_rows) - n_before} events | total {len(event_rows)} events, {len(market_rows)} markets")
        day = day + timedelta(days=1)

    events = pl.DataFrame(event_rows, infer_schema_length=None)
    markets = pl.DataFrame(market_rows, infer_schema_length=None)
    preds = pl.DataFrame(pred_rows, infer_schema_length=None)
    return events, markets, preds


# ---------------------------------------------------------------- 2. raw fills

def collect_fills(token_ids, batch_size=50):
    fields = "id transactionHash timestamp maker taker makerAssetId takerAssetId makerAmountFilled takerAmountFilled fee"
    rows = []
    seen = set()

    # a token shows up as makerAsset (maker sells) or takerAsset (maker buys), so query both
    for side in ["makerAssetId_in", "takerAssetId_in"]:
        for b in range(0, len(token_ids), batch_size):
            batch = token_ids[b:b + batch_size]
            ids_str = json.dumps(batch)
            last_ts = 0
            skip = 0
            while True:
                query = ("{ orderFilledEvents(first: 1000, skip: %d, orderBy: timestamp, orderDirection: asc, "
                         "where: {%s: %s, timestamp_gte: \"%d\"}) { %s } }") % (skip, side, ids_str, last_ts, fields)
                data = get_json(SUBGRAPH_URL, body={"query": query})
                if "errors" in data:
                    raise RuntimeError(str(data["errors"])[:500])
                evs = data["data"]["orderFilledEvents"]

                for e in evs:
                    if e["id"] in seen:
                        continue
                    seen.add(e["id"])
                    rows.append(e)

                if len(evs) < 1000:
                    break
                # page forward by timestamp, skip handles ties
                new_ts = int(evs[-1]["timestamp"])
                if new_ts == last_ts:
                    skip += len(evs)
                else:
                    tie = 0
                    for e in evs:
                        if int(e["timestamp"]) == new_ts:
                            tie += 1
                    skip = tie
                    last_ts = new_ts
                time.sleep(0.1)
            print(f"  {side} batch {b // batch_size + 1}: {len(rows)} fills so far")
    return rows


# ---------------------------------------------------------------- 2b. trades from HF (default)

TRADE_COLS = ["trade_id", "timestamp", "market_id", "event_id", "prediction_id", "outcome", "winner",
              "category", "category_original", "price", "quantity", "maker_address", "taker_address", "taker_bought"]


def collect_trades_hf(markets, preds, start, end, lookback_days):
    # reconciled on-chain trades, one parquet per day (~20MB/day in late 2025)
    token_ids = preds.get_column("prediction_id").cast(pl.Utf8).to_list()
    market_ids = markets.get_column("market_id").cast(pl.Utf8).to_list()
    d = datetime.strptime(start, "%Y-%m-%d") - timedelta(days=lookback_days)
    end_d = datetime.strptime(end, "%Y-%m-%d") + timedelta(days=1)

    frames = []
    log = {"trades_source": "hf", "days_read": 0, "days_missing": 0, "hf_rows_scanned": 0}
    while d <= end_d:
        path = f"{HF_ROOT}/trades/year={d.year}/month={d.month:02d}/day={d.day:02d}/data.parquet"
        try:
            day = pl.read_parquet(path)
        except Exception as e:
            print(f"  {d.date()}: missing ({str(e)[:60]})")
            log["days_missing"] += 1
            d = d + timedelta(days=1)
            continue
        log["days_read"] += 1
        log["hf_rows_scanned"] += day.height
        day = day.with_columns([pl.col("market_id").cast(pl.Utf8), pl.col("prediction_id").cast(pl.Utf8)])
        # match on token or market, whichever id format lines up
        day = day.filter(pl.col("prediction_id").is_in(token_ids) | pl.col("market_id").is_in(market_ids))
        frames.append(day.select(TRADE_COLS))
        print(f"  {d.date()}: {day.height} trades kept")
        d = d + timedelta(days=1)

    if len(frames) == 0:
        raise RuntimeError("no HF trade files could be read, check internet / HF_TOKEN")
    trades = pl.concat(frames, how="vertical_relaxed")
    trades = trades.with_columns([
        pl.col("timestamp").cast(pl.Datetime("ns", "UTC")),
        pl.col("event_id").cast(pl.Utf8),
    ]).sort("timestamp")
    log["trades_kept"] = trades.height
    if trades.height == 0:
        print("  WARNING: 0 trades matched. Your markets may be outside the HF window (ends 2026-03-29).")
    return trades, log


# ---------------------------------------------------------------- 3. trades

def build_trades(fills, markets, preds, events):
    log = {"raw_fills": len(fills), "dropped_taker_side_duplicate": 0, "dropped_no_usdc_leg": 0,
           "dropped_unknown_token": 0, "dropped_zero_qty": 0, "dropped_bad_price": 0}

    pred_lookup = {}
    for r in preds.iter_rows(named=True):
        pred_lookup[r["prediction_id"]] = r

    ts_list = []
    trade_id = []
    pred_id = []
    price = []
    qty = []
    maker = []
    taker = []
    taker_bought = []
    for f in fills:
        mk = f["maker"]["id"] if isinstance(f["maker"], dict) else f["maker"]
        tk = f["taker"]["id"] if isinstance(f["taker"], dict) else f["taker"]
        mk = str(mk).lower()
        tk = str(tk).lower()

        # dedup: taker-side copy of the same fills
        if tk in EXCHANGES:
            log["dropped_taker_side_duplicate"] += 1
            continue

        m_asset = str(f["makerAssetId"])
        t_asset = str(f["takerAssetId"])
        m_amt = int(f["makerAmountFilled"])
        t_amt = int(f["takerAmountFilled"])

        if m_asset == "0":
            # maker paid usdc -> maker bought token, taker sold
            token = t_asset
            usdc = m_amt
            shares = t_amt
            bought = False
        elif t_asset == "0":
            # maker gave token -> maker sold, taker bought
            token = m_asset
            usdc = t_amt
            shares = m_amt
            bought = True
        else:
            log["dropped_no_usdc_leg"] += 1
            continue

        if token not in pred_lookup:
            log["dropped_unknown_token"] += 1
            continue
        if shares == 0:
            log["dropped_zero_qty"] += 1
            continue
        p = usdc / shares
        if p <= 0 or p > 1.0:
            log["dropped_bad_price"] += 1
            continue

        ts_list.append(datetime.fromtimestamp(int(f["timestamp"]), tz=timezone.utc))
        trade_id.append(f["transactionHash"])
        pred_id.append(token)
        price.append(p)
        qty.append(shares / DEC)
        maker.append(mk)
        taker.append(tk)
        taker_bought.append(bought)

    trades = pl.DataFrame({
        "trade_id": trade_id,
        "timestamp": ts_list,
        "prediction_id": pred_id,
        "price": price,
        "quantity": qty,
        "maker_address": maker,
        "taker_address": taker,
        "taker_bought": taker_bought,
    }, schema_overrides={"timestamp": pl.Datetime("ns", "UTC")})

    # attach metadata
    meta = (preds.select(["prediction_id", "market_id", "outcome", "winner"])
            .join(markets.select(["market_id", "event_id", "category", "category_original"]), on="market_id", how="left"))
    trades = trades.join(meta, on="prediction_id", how="left")
    trades = trades.with_columns(pl.col("market_id").cast(pl.Utf8)).sort("timestamp")

    cols = ["trade_id", "timestamp", "market_id", "event_id", "prediction_id", "outcome", "winner",
            "category", "category_original", "price", "quantity", "maker_address", "taker_address", "taker_bought"]
    trades = trades.select(cols)
    log["trades_kept"] = trades.height
    return trades, log


def write_partitioned(df, out_dir, name):
    df = df.with_columns(pl.col("timestamp").dt.date().alias("_d"))
    days = df.get_column("_d").unique().sort().to_list()
    for d in days:
        path = os.path.join(out_dir, name, f"year={d.year}", f"month={d.month:02d}", f"day={d.day:02d}")
        os.makedirs(path, exist_ok=True)
        df.filter(pl.col("_d") == d).drop("_d").write_parquet(os.path.join(path, "data.parquet"))
    print(f"  wrote {name} for {len(days)} days")


def build_ohlcv(trades):
    return (trades.sort("timestamp")
            .with_columns(pl.col("timestamp").dt.truncate("1d").alias("timestamp_day"))
            .group_by(["prediction_id", "timestamp_day"])
            .agg([
                pl.col("price").first().alias("open"),
                pl.col("price").max().alias("high"),
                pl.col("price").min().alias("low"),
                pl.col("price").last().alias("close"),
                pl.col("quantity").sum().alias("volume"),
                pl.len().alias("trade_count"),
            ])
            .rename({"timestamp_day": "timestamp"})
            .sort(["prediction_id", "timestamp"]))


# ---------------------------------------------------------------- 4. pnl

def make_legs(trades):
    # every trade -> one row for the taker, one for the maker
    base = ["trade_id", "timestamp", "market_id", "event_id", "prediction_id", "winner",
            "category", "price", "quantity", "taker_bought"]
    taker_leg = trades.select(base + [
        pl.col("taker_address").alias("user_address"),
        pl.col("maker_address").alias("counterparty"),
        pl.lit(False).alias("is_maker"),
        pl.col("taker_bought").alias("bought"),
    ])
    maker_leg = trades.select(base + [
        pl.col("maker_address").alias("user_address"),
        pl.col("taker_address").alias("counterparty"),
        pl.lit(True).alias("is_maker"),
        (~pl.col("taker_bought")).alias("bought"),
    ])
    legs = pl.concat([taker_leg, maker_leg])

    # spread adj: taker gets 0.5c better price, maker uses the same price (stays zero-sum)
    legs = legs.with_columns(
        pl.when(pl.col("taker_bought")).then(pl.col("price") - HALF_SPREAD)
        .otherwise(pl.col("price") + HALF_SPREAD).alias("price_adj"))
    return legs


def variant_pnl(legs, last_px, prefix, spread=False):
    px = pl.col("price_adj") if spread else pl.col("price")
    q = pl.col("quantity")
    df = legs.with_columns([
        pl.when(pl.col("bought")).then(-px * q).otherwise(px * q).alias("cash"),
        pl.when(pl.col("bought")).then(q).otherwise(-q).alias("shares"),
    ])
    pos = (df.group_by(["user_address", "prediction_id", "category", "winner"])
           .agg([pl.col("cash").sum(), pl.col("shares").sum()])
           .join(last_px, on="prediction_id", how="left"))
    # settled -> payout, open -> mark at last trade price
    pos = pos.with_columns(
        pl.when(pl.col("winner").is_not_null())
        .then(pl.col("shares") * pl.col("winner").cast(pl.Float64))
        .otherwise(pl.col("shares") * pl.col("last_price")).alias("value"))
    pos = pos.with_columns((pl.col("cash") + pl.col("value")).alias("pnl"))

    aggs = [pl.col("pnl").sum().alias(prefix + "_total")]
    for c in CATEGORIES:
        aggs.append(pl.col("pnl").filter(pl.col("category") == c).sum().alias(prefix + "_" + c.lower()))
    if prefix == "pnl":
        aggs.append(pl.col("value").filter(pl.col("winner").is_null()).sum().alias("portfolio_value"))
        aggs.append((pl.col("cash") + pl.col("value")).filter(pl.col("winner").is_not_null()).sum()
                    .alias("_settled"))
        aggs.append(pl.col("cash").filter(pl.col("winner").is_null()).sum().alias("_open_cash"))
    out = pos.group_by("user_address").agg(aggs)
    if prefix == "pnl":
        out = out.with_columns((pl.col("_settled") + pl.col("_open_cash")).alias("usdc_balance")).drop(
            ["_settled", "_open_cash"])
    return out


def build_pnl(trades, markets):
    legs = make_legs(trades)
    last_px = trades.sort("timestamp").group_by("prediction_id").agg(pl.col("price").last().alias("last_price"))
    fee_markets = markets.filter(pl.col("has_fee")).get_column("market_id").cast(pl.Utf8).to_list()

    resolved = legs.filter(pl.col("winner").is_not_null())
    no_fee = legs.filter(~pl.col("market_id").is_in(fee_markets))

    summary = variant_pnl(legs, last_px, "pnl")
    others = [
        variant_pnl(resolved, last_px, "pnl_resolved"),
        variant_pnl(no_fee, last_px, "pnl_no_fee"),
        variant_pnl(legs, last_px, "pnl_spread_adj", spread=True),
        variant_pnl(resolved, last_px, "pnl_spread_adj_resolved", spread=True),
    ]
    for o in others:
        summary = summary.join(o, on="user_address", how="left")
    summary = summary.fill_null(0.0).sort("pnl_total", descending=True)

    # per user per event, resolved only:  sum q * d * (Y - p)   (paper 1, eq 1)
    event_pnl = (resolved
                 .with_columns([
                     pl.when(pl.col("bought")).then(1.0).otherwise(-1.0).alias("d"),
                     pl.col("winner").cast(pl.Float64).alias("y"),
                 ])
                 .with_columns((pl.col("quantity") * pl.col("d") * (pl.col("y") - pl.col("price"))).alias("pnl"))
                 .group_by(["user_address", "event_id"])
                 .agg([
                     pl.col("pnl").sum().alias("event_pnl"),
                     pl.len().alias("n_trades"),
                     pl.col("quantity").sum().alias("volume"),
                     pl.col("is_maker").mean().alias("frac_maker"),
                     pl.col("timestamp").min().alias("first_trade"),
                 ]))
    return summary, event_pnl, legs


# ---------------------------------------------------------------- 5. features

def hhi(legs, key, name):
    shares = (legs.group_by(["user_address", key]).agg(pl.col("quantity").sum().alias("v"))
              .with_columns((pl.col("v") / pl.col("v").sum().over("user_address")).alias("s")))
    return shares.group_by("user_address").agg((pl.col("s") ** 2).sum().alias(name))


def build_features(legs):
    q = pl.col("quantity")
    p = pl.col("price")
    feats = legs.group_by("user_address").agg([
        pl.len().alias("n_trades"),
        pl.col("trade_id").n_unique().alias("n_transactions"),
        pl.col("is_maker").sum().alias("n_maker_trades"),
        pl.col("market_id").n_unique().alias("n_markets"),
        pl.col("event_id").n_unique().alias("n_events"),
        pl.col("category").n_unique().alias("n_categories"),
        pl.col("counterparty").n_unique().alias("n_counterparties"),
        q.sum().alias("total_volume"),
        q.mean().alias("avg_trade_volume"),
        q.median().alias("median_trade_volume"),
        q.max().alias("max_trade_volume"),
        ((p * q).sum() / q.sum()).alias("avg_price_traded"),
        p.std().alias("price_std"),
        ((p < 0.10) | (p > 0.90)).mean().alias("frac_extreme_price"),
        (p < 0.10).mean().alias("frac_longshot"),
        (p > 0.90).mean().alias("frac_sureshot"),
        pl.col("is_maker").mean().alias("frac_maker"),
        q.filter(pl.col("is_maker")).sum().alias("maker_volume"),
        pl.col("bought").mean().alias("frac_buys"),
        q.filter(pl.col("bought")).sum().alias("buy_volume"),
        q.filter(~pl.col("bought")).sum().alias("sell_volume"),
        pl.col("timestamp").min().alias("first_trade"),
        pl.col("timestamp").max().alias("last_trade"),
        pl.col("timestamp").dt.date().n_unique().alias("active_days"),
        (pl.col("timestamp").dt.weekday() >= 6).mean().alias("frac_weekend_trading"),
    ])
    feats = feats.with_columns([
        (pl.col("maker_volume") / pl.col("total_volume")).alias("frac_maker_volume"),
        (pl.col("buy_volume") - pl.col("sell_volume")).alias("net_volume"),
    ])

    # both sides of the same market
    both = (legs.group_by(["user_address", "market_id"]).agg(pl.col("prediction_id").n_unique().alias("k"))
            .group_by("user_address").agg((pl.col("k") > 1).mean().alias("frac_both_sides")))

    feats = (feats.join(hhi(legs, "category", "category_hhi"), on="user_address", how="left")
             .join(hhi(legs, "counterparty", "counterparty_hhi"), on="user_address", how="left")
             .join(hhi(legs, "market_id", "market_hhi"), on="user_address", how="left")
             .join(both, on="user_address", how="left"))

    # wash flag, paper threshold
    feats = feats.with_columns(
        ((pl.col("counterparty_hhi") >= 0.5) & (pl.col("n_trades") >= 100)).alias("wash_suspect"))
    return feats


# ---------------------------------------------------------------- 6. validate vs HF

def validate(out_dir, start, end):
    mine = pl.scan_parquet(os.path.join(out_dir, "trades", "**", "*.parquet")).collect()
    start_d = datetime.strptime(start, "%Y-%m-%d")
    end_d = datetime.strptime(end, "%Y-%m-%d")
    mine = mine.filter((pl.col("timestamp").dt.date() >= start_d.date()) &
                       (pl.col("timestamp").dt.date() <= end_d.date()))
    market_ids = mine.get_column("market_id").unique().to_list()

    paths = []
    d = start_d
    while d <= end_d:
        paths.append(f"{HF_ROOT}/trades/year={d.year}/month={d.month:02d}/day={d.day:02d}/data.parquet")
        d = d + timedelta(days=1)
    print(f"  reading {len(paths)} HF trade days ...")
    ref = (pl.scan_parquet(paths).filter(pl.col("market_id").cast(pl.Utf8).is_in(market_ids)).collect()
           .with_columns(pl.col("market_id").cast(pl.Utf8)))

    report = {"my_trades": mine.height, "hf_trades": ref.height}

    # fill-level match
    key = ["trade_id", "prediction_id", "maker_address", "taker_address"]
    a = mine.with_columns(pl.col("quantity").round(4)).select(key + ["quantity"])
    b = ref.with_columns(pl.col("quantity").round(4)).select(key + ["quantity"])
    report["exact_fill_matches"] = a.join(b, on=key + ["quantity"], how="inner").height
    report["tx_hash_coverage"] = (ref.get_column("trade_id").is_in(mine.get_column("trade_id").unique())).mean()

    # per market volume
    vm = mine.group_by("market_id").agg(pl.col("quantity").sum().alias("vol_mine"))
    vr = ref.group_by("market_id").agg(pl.col("quantity").sum().alias("vol_hf"))
    vol = vm.join(vr, on="market_id", how="full", coalesce=True).fill_null(0.0)
    vol = vol.with_columns(((pl.col("vol_mine") - pl.col("vol_hf")).abs() /
                            pl.max_horizontal(pl.col("vol_hf"), pl.lit(1e-9))).alias("rel_diff"))
    report["markets_within_1pct_volume"] = (vol.get_column("rel_diff") <= 0.01).mean()

    # same pnl code on both -> per user agreement
    ref_markets = pl.DataFrame({"market_id": market_ids, "has_fee": [False] * len(market_ids)})
    pm, _, _ = build_pnl(mine, ref_markets.with_columns(pl.col("market_id").cast(pl.Utf8)))
    pr, _, _ = build_pnl(ref.select(mine.columns), ref_markets.with_columns(pl.col("market_id").cast(pl.Utf8)))
    both = pm.select(["user_address", pl.col("pnl_total").alias("mine")]).join(
        pr.select(["user_address", pl.col("pnl_total").alias("hf")]), on="user_address", how="full", coalesce=True
    ).fill_null(0.0)
    report["users_compared"] = both.height
    report["users_pnl_within_1usd"] = ((both.get_column("mine") - both.get_column("hf")).abs() <= 1.0).mean()
    report["pnl_corr"] = both.select(pl.corr("mine", "hf")).item()

    for k in report:
        print(f"  {k}: {report[k]}")
    with open(os.path.join(out_dir, "validation_report.json"), "w") as f:
        json.dump(report, f, indent=2, default=str)
    vol.sort("rel_diff", descending=True).write_csv(os.path.join(out_dir, "validation_market_volume.csv"))
    return report


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True, help="YYYY-MM-DD, by event end date")
    ap.add_argument("--end", required=True)
    ap.add_argument("--category", default=None, nargs="+", choices=CATEGORIES,
                    help="one or more, e.g. --category Sports Politics Culture")
    ap.add_argument("--max-events", type=int, default=500)
    ap.add_argument("--out", default="data")
    ap.add_argument("--trades-source", default="hf", choices=["hf", "subgraph"],
                    help="hf = reconciled trades from the HF dataset (default), subgraph = raw Goldsky fills")
    ap.add_argument("--lookback-days", type=int, default=30,
                    help="hf mode: read trade days this far before --start, markets open before they end")
    ap.add_argument("--validate", action="store_true", help="compare existing --out against HF (subgraph mode)")
    args = ap.parse_args()

    if args.validate:
        validate(args.out, args.start, args.end)
        return

    os.makedirs(args.out, exist_ok=True)

    print("1. events / markets / predictions")
    events, markets, preds = collect_events(args.start, args.end, args.category, args.max_events)
    events.write_parquet(os.path.join(args.out, "events.parquet"))
    markets.write_parquet(os.path.join(args.out, "markets.parquet"))
    preds.write_parquet(os.path.join(args.out, "predictions.parquet"))

    if args.trades_source == "subgraph":
        print("2. raw fills from subgraph")
        token_ids = preds.get_column("prediction_id").to_list()
        fills = collect_fills(token_ids)
        with open(os.path.join(args.out, "raw_fills.json"), "w") as f:
            json.dump(fills, f)
        print("3. trades")
        trades, log = build_trades(fills, markets, preds, events)
        log["trades_source"] = "subgraph"
    else:
        print("2-3. trades from HF reference (reconciled on-chain fills)")
        trades, log = collect_trades_hf(markets, preds, args.start, args.end, args.lookback_days)
    write_partitioned(trades, args.out, "trades")
    build_ohlcv(trades).write_parquet(os.path.join(args.out, "ohlcv_1d.parquet"))

    print("4. pnl")
    summary, event_pnl, legs = build_pnl(trades, markets)
    summary.write_parquet(os.path.join(args.out, "user_pnl_summary.parquet"))
    event_pnl.write_parquet(os.path.join(args.out, "user_event_pnl.parquet"))
    log["pnl_sum_check"] = summary.get_column("pnl_total").sum()  # should be ~0 (zero-sum)

    print("5. user features")
    build_features(legs).write_parquet(os.path.join(args.out, "user_features.parquet"))

    log["n_events"] = events.height
    log["n_markets"] = markets.height
    log["n_users"] = summary.height
    with open(os.path.join(args.out, "cleaning_log.json"), "w") as f:
        json.dump(log, f, indent=2)
    for k in log:
        print(f"  {k}: {log[k]}")


if __name__ == "__main__":
    main()