import httpx
import pytest

from backend.market.rest import BybitRESTClient


@pytest.mark.asyncio
async def test_get_klines_uses_v5_payload():
    requests = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"retCode": 0, "result": {"list": [["1000", "1", "2", "0", "1.5", "4", "6"]]}})

    transport = httpx.MockTransport(handler)
    async with BybitRESTClient(client=httpx.AsyncClient(transport=transport, base_url="https://test")) as client:
        candles = await client.get_klines("btcusdt", "5", limit=20)
    assert candles[0].symbol == "BTCUSDT"
    assert requests[0].url.path == "/v5/market/kline"
    assert requests[0].url.params["category"] == "linear"

