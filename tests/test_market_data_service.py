import json
import time

import pytest

from market_maker.market_data_service import (
    AlpacaAuthError,
    AlpacaMarketDataSource,
    MarketDataService,
    SimulatedMarketDataSource,
    parse_alpaca_timestamp,
)


def test_debug_mode_uses_simulated_data_source():
    service = MarketDataService({"key": "x", "secret": "y"}, ["AAPL"], debug=True)

    assert isinstance(service.data_source, SimulatedMarketDataSource)


def test_live_mode_uses_alpaca_data_source():
    service = MarketDataService({"key": "x", "secret": "y"}, ["AAPL"], debug=False)

    assert isinstance(service.data_source, AlpacaMarketDataSource)


def test_spy_is_always_added_to_the_symbol_list():
    service = MarketDataService({}, ["AAPL", "MSFT"], debug=True)

    assert "SPY" in service.symbols


def test_spy_is_not_duplicated_if_already_present():
    service = MarketDataService({}, ["AAPL", "SPY"], debug=True)

    assert service.symbols.count("SPY") == 1


async def test_process_message_stores_data_and_notifies_callbacks():
    service = MarketDataService({}, ["AAPL"], debug=True)
    received = []

    async def callback(symbol, quote):
        received.append((symbol, quote))

    service.register_callback(callback)
    await service._process_message("AAPL", {"bid": 100.0, "ask": 101.0})

    assert service.get_market_data("AAPL") == {"bid": 100.0, "ask": 101.0}
    assert service.get_current_price("AAPL") == 100.5
    assert service.get_current_spread("AAPL") == 1.0
    assert received == [("AAPL", {"bid": 100.0, "ask": 101.0})]


def test_get_current_price_returns_none_without_data():
    service = MarketDataService({}, ["AAPL"], debug=True)

    assert service.get_current_price("AAPL") is None
    assert service.get_current_spread("AAPL") is None


# --- Alpaca stream handling -------------------------------------------------

CONNECTED = json.dumps([{"T": "success", "msg": "connected"}])
AUTHENTICATED = json.dumps([{"T": "success", "msg": "authenticated"}])
SUBSCRIBED = json.dumps([{"T": "subscription", "quotes": ["AAPL"]}])


def _quote_msg(symbol="AAPL", bid=100.0, ask=100.1, t="2024-03-14T15:51:44.208123456Z"):
    return json.dumps([{"T": "q", "S": symbol, "bp": bid, "ap": ask, "bs": 3, "as": 4, "t": t}])


class _FakeSocket:
    """Replays scripted server messages; raising an exception mimics a dropped connection."""

    def __init__(self, messages):
        self.messages = list(messages)
        self.sent = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def send(self, message):
        self.sent.append(json.loads(message))

    async def recv(self):
        if not self.messages:
            raise ConnectionError("connection closed")
        message = self.messages.pop(0)
        if isinstance(message, Exception):
            raise message
        return message


def _make_source(sessions):
    sockets = list(sessions)
    opened = []

    def connect_fn(url):
        sock = sockets.pop(0)
        opened.append(sock)
        return sock

    source = AlpacaMarketDataSource({"key": "k", "secret": "s"}, connect_fn=connect_fn, initial_backoff=0)
    return source, opened


def test_parse_alpaca_timestamp_handles_nanosecond_rfc3339():
    assert parse_alpaca_timestamp("2024-03-14T15:51:44.208123456Z") == pytest.approx(1710431504.208123)
    assert parse_alpaca_timestamp("2024-03-14T15:51:44Z") == pytest.approx(1710431504.0)
    assert parse_alpaca_timestamp(1710431504208123456) == pytest.approx(1710431504.208123)


async def test_stream_authenticates_subscribes_and_delivers_quotes():
    source, opened = _make_source([_FakeSocket([CONNECTED, AUTHENTICATED, SUBSCRIBED, _quote_msg()])])
    received = []

    async def callback(symbol, quote):
        received.append((symbol, quote))
        source.stop()

    await source.connect(["AAPL"], callback)

    assert opened[0].sent[0] == {"action": "auth", "key": "k", "secret": "s"}
    assert opened[0].sent[1] == {"action": "subscribe", "quotes": ["AAPL"]}
    (symbol, quote), = received
    assert symbol == "AAPL"
    assert quote["bid"] == 100.0 and quote["ask"] == 100.1
    assert quote["bid_size"] == 3 and quote["ask_size"] == 4
    assert quote["timestamp"] == pytest.approx(1710431504.208123)


async def test_stream_reconnects_after_connection_drops():
    first = _FakeSocket([CONNECTED, AUTHENTICATED, SUBSCRIBED, _quote_msg(bid=100.0)])  # then closes
    second = _FakeSocket([CONNECTED, AUTHENTICATED, SUBSCRIBED, _quote_msg(bid=101.0)])
    source, opened = _make_source([first, second])
    bids = []

    async def callback(symbol, quote):
        bids.append(quote["bid"])
        if len(bids) == 2:
            source.stop()

    await source.connect(["AAPL"], callback)

    assert len(opened) == 2
    assert bids == [100.0, 101.0]


async def test_stream_stops_retrying_on_auth_failure():
    rejected = json.dumps([{"T": "error", "code": 402, "msg": "auth failed"}])
    source, opened = _make_source([_FakeSocket([CONNECTED, rejected]), _FakeSocket([])])

    await source.connect(["AAPL"], callback=None)

    assert len(opened) == 1
    assert source.running is False


async def test_stream_skips_bad_messages_and_other_symbols():
    source, _ = _make_source([_FakeSocket([
        CONNECTED, AUTHENTICATED, SUBSCRIBED,
        "not json",
        json.dumps([{"T": "error", "code": 405, "msg": "symbol limit exceeded"}]),
        _quote_msg(symbol="MSFT"),
        json.dumps([{"T": "q", "S": "AAPL", "bp": "oops", "ap": 1, "t": "2024-03-14T15:51:44Z"}]),
        _quote_msg(bid=99.0),
    ])])
    received = []

    async def callback(symbol, quote):
        received.append((symbol, quote["bid"]))
        source.stop()

    await source.connect(["AAPL"], callback)

    assert received == [("AAPL", 99.0)]


# --- Quote validation and freshness ----------------------------------------

@pytest.mark.parametrize("quote", [
    {"bid": 0, "ask": 100.0},
    {"bid": 100.0, "ask": 0},
    {"bid": 101.0, "ask": 100.0},
    {"bid": None, "ask": 100.0},
])
async def test_invalid_quotes_are_ignored(quote):
    service = MarketDataService({}, ["AAPL"], debug=True)
    received = []

    async def callback(symbol, q):
        received.append(q)

    service.register_callback(callback)
    await service._process_message("AAPL", {"bid": 100.0, "ask": 100.2})
    await service._process_message("AAPL", quote)

    assert service.get_market_data("AAPL") == {"bid": 100.0, "ask": 100.2}
    assert len(received) == 1


async def test_quote_age_tracks_last_valid_quote(monkeypatch):
    service = MarketDataService({}, ["AAPL"], debug=True)
    assert service.get_quote_age("AAPL") is None

    now = [1000.0]
    monkeypatch.setattr(time, "time", lambda: now[0])
    await service._process_message("AAPL", {"bid": 100.0, "ask": 100.2})
    now[0] = 1012.5
    await service._process_message("AAPL", {"bid": 0, "ask": 100.2})  # invalid: doesn't refresh

    assert service.get_quote_age("AAPL") == pytest.approx(12.5)


async def test_stream_url_follows_the_configured_feed():
    urls = []

    def connect_fn(url):
        urls.append(url)
        raise AlpacaAuthError("stop here")

    for feed, expected in ((None, "wss://stream.data.alpaca.markets/v2/iex"),
                           ("SIP", "wss://stream.data.alpaca.markets/v2/sip")):
        source = AlpacaMarketDataSource({"key": "k", "secret": "s", "data_feed": feed}, connect_fn=connect_fn)
        await source.connect(["AAPL"], None)  # bad credentials end the loop without retrying
        assert urls[-1] == expected
    with pytest.raises(ValueError):
        AlpacaMarketDataSource({"data_feed": "nasdaq"})
