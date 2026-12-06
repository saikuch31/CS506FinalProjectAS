import os
import sys

import polars as pl
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import build_dataset as bd

CTF = "0x4bfb41d5b3570defd03c39a9a4d8de6bd8b8982e"
A = "0xaaa"
B = "0xbbb"
C = "0xccc"


def fake_gamma_page():
    return [{
        "id": 1, "ticker": "ev-one", "title": "Event one", "endDate": "2025-10-05T00:00:00Z",
        "startDate": "2025-10-01T00:00:00Z", "negRisk": False, "volume": "100", "openInterest": "5",
        "tags": [{"label": "UFC"}, {"label": "Sports"}], "series": [{"slug": "ufc"}],
        "markets": [
            {"id": "10", "question": "Will A win?", "outcomes": '["Yes", "No"]',
             "clobTokenIds": '["111", "222"]', "outcomePrices": '["1", "0"]', "closed": True,
             "startDate": "2025-10-01T00:00:00Z", "endDate": "2025-10-05T00:00:00Z",
             "closedTime": "2025-10-05 03:00:00+00"},
            {"id": "20", "question": "Will B win?", "outcomes": '["Yes", "No"]',
             "clobTokenIds": '["333", "444"]', "outcomePrices": '["0.2", "0.8"]', "closed": False},
        ],
    }]


def fake_fills():
    return [
        # A sells 100 yes @ .40 to B  (maker-side event)
        {"id": "f1", "transactionHash": "0xt1", "timestamp": "1759600000", "maker": A, "taker": B,
         "makerAssetId": "111", "takerAssetId": "0", "makerAmountFilled": "100000000", "takerAmountFilled": "40000000"},
        # same match, taker-side duplicate -> must be dropped
        {"id": "f1b", "transactionHash": "0xt1", "timestamp": "1759600000", "maker": B, "taker": CTF,
         "makerAssetId": "0", "takerAssetId": "111", "makerAmountFilled": "40000000", "takerAmountFilled": "100000000"},
        # C (maker) buys 50 yes @ .60, A is taker and sells
        {"id": "f2", "transactionHash": "0xt2", "timestamp": "1759600100", "maker": C, "taker": A,
         "makerAssetId": "0", "takerAssetId": "111", "makerAmountFilled": "30000000", "takerAmountFilled": "50000000"},
        # unresolved market: B sells 10 of token 333 @ .20 to C
        {"id": "f3", "transactionHash": "0xt3", "timestamp": "1759690000", "maker": B, "taker": C,
         "makerAssetId": "333", "takerAssetId": "0", "makerAmountFilled": "10000000", "takerAmountFilled": "2000000"},
        # token not in our markets
        {"id": "f4", "transactionHash": "0xt4", "timestamp": "1759690000", "maker": B, "taker": C,
         "makerAssetId": "999", "takerAssetId": "0", "makerAmountFilled": "10000000", "takerAmountFilled": "2000000"},
    ]


@pytest.fixture
def built(monkeypatch):
    calls = {"n": 0}

    def fake_get_json(url, params=None, body=None, tries=6):
        calls["n"] += 1
        return fake_gamma_page() if calls["n"] == 1 else []

    monkeypatch.setattr(bd, "get_json", fake_get_json)
    events, markets, preds = bd.collect_events("2025-10-01", "2025-10-31", "Sports", 100)
    trades, log = bd.build_trades(fake_fills(), markets, preds, events)
    summary, event_pnl, legs = bd.build_pnl(trades, markets)
    feats = bd.build_features(legs)
    return events, markets, preds, trades, log, summary, event_pnl, feats


def test_metadata_schema(built):
    events, markets, preds = built[0], built[1], built[2]
    assert events.get_column("category").to_list() == ["Sports"]
    assert events.get_column("category_original").to_list() == ["UFC"]
    assert set(["market_id", "question", "event_id", "outcome_yes", "has_fee"]).issubset(markets.columns)
    win = dict(zip(preds.get_column("prediction_id").to_list(), preds.get_column("winner").to_list()))
    assert win["111"] is True and win["222"] is False
    assert win["333"] is None  # unresolved
    assert preds.filter(pl.col("prediction_id") == "111").get_column("negative_token").item() == "222"


def test_trade_reconciliation(built):
    trades, log = built[3], built[4]
    assert log["dropped_taker_side_duplicate"] == 1
    assert log["dropped_unknown_token"] == 1
    assert trades.height == 3
    t1 = trades.filter(pl.col("trade_id") == "0xt1").row(0, named=True)
    assert t1["price"] == pytest.approx(0.40)
    assert t1["quantity"] == pytest.approx(100.0)
    assert t1["taker_bought"] is True and t1["maker_address"] == A
    t2 = trades.filter(pl.col("trade_id") == "0xt2").row(0, named=True)
    assert t2["taker_bought"] is False and t2["price"] == pytest.approx(0.60)


def test_pnl_values_and_zero_sum(built):
    summary = built[5]
    pnl = dict(zip(summary.get_column("user_address").to_list(), summary.get_column("pnl_total").to_list()))
    assert pnl[A] == pytest.approx(-80.0)
    assert pnl[B] == pytest.approx(60.0)
    assert pnl[C] == pytest.approx(20.0)
    for col in ["pnl_total", "pnl_resolved_total", "pnl_spread_adj_total", "pnl_no_fee_total"]:
        assert summary.get_column(col).sum() == pytest.approx(0.0, abs=1e-9)
    # pnl = portfolio + cash
    s = summary.with_columns((pl.col("portfolio_value") + pl.col("usdc_balance") - pl.col("pnl_total")).abs().alias("gap"))
    assert s.get_column("gap").max() < 1e-9


def test_spread_adjustment(built):
    summary = built[5]
    adj = dict(zip(summary.get_column("user_address").to_list(), summary.get_column("pnl_spread_adj_total").to_list()))
    assert adj[B] == pytest.approx(60.45)   # +0.5 as taker in mkt 1, -0.05 as maker in mkt 2
    assert adj[A] == pytest.approx(-80.25)


def test_event_pnl_matches_paper_formula(built):
    event_pnl = built[6]
    a = event_pnl.filter(pl.col("user_address") == A).get_column("event_pnl").item()
    assert a == pytest.approx(-80.0)  # 100*(-1)*(1-.4) + 50*(-1)*(1-.6)


def test_features(built):
    feats = built[7]
    a = feats.filter(pl.col("user_address") == A).row(0, named=True)
    assert a["n_trades"] == 2
    assert a["frac_maker"] == pytest.approx(0.5)
    assert a["frac_buys"] == pytest.approx(0.0)
    assert a["category_hhi"] == pytest.approx(1.0)


def test_fill_pagination_handles_ties(monkeypatch):
    # 2500 fills all at the same timestamp -> must page with skip and stop
    all_rows = []
    for i in range(2500):
        all_rows.append({"id": f"x{i}", "timestamp": "100", "transactionHash": "h", "maker": A, "taker": B,
                         "makerAssetId": "111", "takerAssetId": "0", "makerAmountFilled": "1", "takerAmountFilled": "1"})

    def fake_get_json(url, params=None, body=None, tries=6):
        q = body["query"]
        if "takerAssetId_in" in q:
            return {"data": {"orderFilledEvents": []}}
        skip = int(q.split("skip: ")[1].split(",")[0])
        return {"data": {"orderFilledEvents": all_rows[skip:skip + 1000]}}

    monkeypatch.setattr(bd, "get_json", fake_get_json)
    monkeypatch.setattr(bd.time, "sleep", lambda s: None)
    rows = bd.collect_fills(["111"])
    assert len(rows) == 2500
