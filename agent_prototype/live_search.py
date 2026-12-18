"""Optional read-only Brave search for the interactive CLI."""

from datetime import datetime, timezone
import json
from decimal import Decimal, InvalidOperation

import requests

from data_protection import DisclosureContext, ProtectedData
from tools import ToolResult


class BraveSearchTool:
    name = "live_search"
    endpoint = "https://api.search.brave.com/res/v1/web/search"

    def __init__(self, api_key: str):
        if not isinstance(api_key, str) or not api_key.strip():
            raise ValueError("A Brave Search API key is required.")
        self._api_key = api_key

    def run(self, query: str, *, request_id, data_protection: ProtectedData) -> ToolResult:
        if not isinstance(query, str) or not query.strip() or len(query) > 500:
            raise ValueError("Invalid live search query.")
        payload = json.dumps({"q": query, "count": 5}, ensure_ascii=False,
                             separators=(",", ":")).encode("utf-8")
        data_protection.authorize_external_payload(
            payload, resolved_destination=self.endpoint, purpose="interactive_web_search",
            request_id=request_id,
            context=DisclosureContext(request_id, "local_cli"),
            content_type="application/json",
        )
        response = requests.post(
            self.endpoint,
            data=payload,
            headers={"Accept": "application/json", "Content-Type": "application/json",
                     "X-Subscription-Token": self._api_key},
            timeout=15,
        )
        response.raise_for_status()
        data = response.json()
        entries = data.get("web", {}).get("results", [])
        lines = ["Web search snippets retrieved at " +
                 datetime.now(timezone.utc).isoformat(timespec="seconds") + "."]
        for index, entry in enumerate(entries[:5], 1):
            if not isinstance(entry, dict):
                continue
            title = str(entry.get("title", ""))[:200]
            url = str(entry.get("url", ""))[:500]
            description = str(entry.get("description", ""))[:700]
            lines.append(f"[{index}] {title}\nURL: {url}\nSnippet: {description}")
        if len(lines) == 1:
            lines.append("No web results were returned; the answer cannot be verified live.")
        return ToolResult(self.name, "\n\n".join(lines))


class CoinbaseSpotTool:
    """Fixed public BTC/USD quote; sends no user text to Coinbase."""
    name = "spot_price"
    endpoint = "https://api.coinbase.com/v2/prices/BTC-USD/spot"

    def run(self, pair: str, *, request_id, data_protection: ProtectedData) -> ToolResult:
        if pair != "BTC-USD":
            raise ValueError("Unsupported price pair.")
        data_protection.authorize_external_payload(
            self.endpoint.encode("utf-8"), resolved_destination=self.endpoint,
            purpose="interactive_spot_price", request_id=request_id,
            context=DisclosureContext(request_id, "local_cli"),
        )
        response = requests.get(self.endpoint, timeout=10)
        response.raise_for_status()
        data = response.json().get("data", {})
        if data.get("base") != "BTC" or data.get("currency") != "USD":
            raise ValueError("Unexpected spot price response.")
        try:
            price = Decimal(str(data["amount"]))
        except (KeyError, InvalidOperation) as error:
            raise ValueError("Invalid spot price response.") from error
        if not price.is_finite() or price <= 0:
            raise ValueError("Invalid spot price response.")
        retrieved = datetime.now(timezone.utc).isoformat(timespec="seconds")
        return ToolResult(self.name,
                          f"Coinbase BTC-USD spot quote retrieved at {retrieved}: "
                          f"{price} USD per BTC.\nURL: {self.endpoint}")
