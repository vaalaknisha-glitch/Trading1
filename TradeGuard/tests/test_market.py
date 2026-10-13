from datetime import timezone

import polars as pl

from backend.market.models import Candle
from backend.market.normalizer import normalize_instrument, normalize_klines, normalize_ticker
from backend.market.storage import ParquetCandleStore


def test_instrument_and_kline_normalization():
    instrument = normalize_instrument({"symbol": "btcUSDT", "quoteCoin": "USDT", "status": "Trading",
                                       "priceFilter": {"tickSize": "0.10"}, "lotSizeFilter": {"qtyStep": "0.001"}})
    assert instrument.symbol == "BTCUSDT"
    assert str(instrument.tick_size) == "0.10"
    candles = normalize_klines([["2000", "2", "3", "1", "2.5", "10", "25"],
                                ["1000", "1", "2", "0.5", "2", "5", "10"]], symbol="ethusdt", interval="1")
    assert [c.timestamp.timestamp() for c in candles] == [1, 2]
    assert candles[0].timestamp.tzinfo == timezone.utc


def test_ticker_normalization():
    ticker = normalize_ticker({"symbol": "ETHUSDT", "lastPrice": "3000", "bid1Price": "2999",
                               "ask1Price": "3001"}, timestamp=1_000)
    assert ticker.symbol == "ETHUSDT"
    assert ticker.last_price == 3000
    assert ticker.timestamp.timestamp() == 1


def test_websocket_kline_object_normalization():
    candle = normalize_klines([{"start": "1000", "open": "1", "high": "2", "low": "0.5",
                               "close": "1.5", "volume": "3", "confirm": True}],
                              symbol="BTCUSDT", interval="1")[0]
    assert candle.confirmed is True
    assert candle.close == 1.5


def test_parquet_store_deduplicates(tmp_path):
    store = ParquetCandleStore(tmp_path)
    candle = Candle(symbol="BTCUSDT", interval="1", timestamp=1000, open=1, high=2, low=0.5, close=1.5, volume=3)
    path = store.write([candle, candle])
    assert path and path.exists()
    store.write([candle.model_copy(update={"close": 2})])
    frame = store.read("BTCUSDT", "1")
    assert frame.height == 1
    assert frame[0, "close"] == 2
