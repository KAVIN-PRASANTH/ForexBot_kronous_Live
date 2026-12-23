"""Reusable asynchronous Deriv v1 Options WebSocket market data client.

Features:
- Correlated request-response multiplexing over a persistent WebSocket
- Dynamic active symbol discovery (`active_symbols`)
- Live tick subscriptions with automatic restoration on reconnect
- Heartbeat keepalive (`ping`) and stale-connection detection
- Exponential backoff with jitter reconnection
- Structured API error handling and graceful shutdown
"""
from __future__ import annotations

import asyncio
import contextlib
import itertools
import json
import random
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Dict, Iterable, List, Optional, Tuple

import httpx
import websockets

from config.settings import Settings, get_settings
from src.utils.logger import get_logger, redact_sensitive, register_secret

logger = get_logger("deriv.client")

FRIENDLY_ALIASES: Dict[str, str] = {
    "EUR/USD": "frxEURUSD",
    "GBP/USD": "frxGBPUSD",
    "USD/JPY": "frxUSDJPY",
    "AUD/USD": "frxAUDUSD",
    "USD/CAD": "frxUSDCAD",
    "USD/CHF": "frxUSDCHF",
    "EUR/GBP": "frxEURGBP",
    "EUR/JPY": "frxEURJPY",
    "XAU/USD": "frxXAUUSD",
}


class DerivAPIError(RuntimeError):
    """Raised when Deriv returns a protocol error or malformed response."""

    def __init__(self, message: str, code: str = "DerivAPIError", details: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.code = code
        self.details = details or {}


@dataclass(frozen=True)
class SymbolInfo:
    symbol: str
    display_name: str
    market: str
    submarket: str
    pip_size: float
    exchange_is_open: bool
    is_trading_suspended: bool

    @property
    def is_24_7(self) -> bool:
        return self.market.lower() in ("synthetic_index", "cryptocurrency")

    @property
    def is_available(self) -> bool:
        return self.exchange_is_open and not self.is_trading_suspended


ReconnectHook = Callable[[], Awaitable[None]]


class DerivWebSocketClient:
    """Async multiplexed Deriv WebSocket client for public market data & symbol discovery."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        *,
        ws_url: Optional[str] = None,
        ws_connect_fn: Optional[Callable[..., Any]] = None,
    ):
        self.settings = settings or get_settings()
        self.ws_url = ws_url or self.settings.deriv_ws_public_url
        self._ws_connect_fn = ws_connect_fn or websockets.connect

        # Register optional secrets so logs never print tokens
        register_secret(self.settings.effective_deriv_token)

        self._ws: Any = None
        self._req_seq = itertools.count(1)
        self._pending: Dict[int, asyncio.Future[Dict[str, Any]]] = {}
        self._send_lock = asyncio.Lock()
        self._connect_lock = asyncio.Lock()

        self._tick_queues: Dict[str, asyncio.Queue[Dict[str, Any]]] = {}
        self._tick_sub_ids: Dict[str, str] = {}
        self._reconnect_hooks: List[ReconnectHook] = []

        self._reader_task: Optional[asyncio.Task[None]] = None
        self._heartbeat_task: Optional[asyncio.Task[None]] = None
        self._reconnect_task: Optional[asyncio.Task[None]] = None

        self._closing = False
        self._connected = False
        self._reconnecting = False
        self._last_pong_utc: Optional[datetime] = None
        self._reconnect_attempts = 0
        self._discovered_symbols: Dict[str, SymbolInfo] = {}

    @property
    def is_connected(self) -> bool:
        return self._connected and self._ws is not None and not self._closing

    @property
    def connection_state(self) -> str:
        if self._closing:
            return "DISCONNECTED"
        if self._reconnecting:
            return "RECONNECTING"
        if self.is_connected:
            return "CONNECTED"
        return "DISCONNECTED"

    @property
    def last_pong_utc(self) -> Optional[datetime]:
        return self._last_pong_utc

    def add_reconnect_hook(self, hook: ReconnectHook) -> None:
        if hook not in self._reconnect_hooks:
            self._reconnect_hooks.append(hook)

    async def __aenter__(self) -> "DerivWebSocketClient":
        await self.connect()
        return self

    async def __aexit__(self, *_args: Any) -> None:
        await self.close()

    async def connect(self) -> None:
        async with self._connect_lock:
            if self.is_connected:
                return
            self._closing = False
            await self._open_socket()

    async def _open_socket(self) -> None:
        logger.info("Connecting to Deriv public WebSocket: %s", self.ws_url)
        ws = await self._ws_connect_fn(
            self.ws_url,
            open_timeout=self.settings.ws_open_timeout_seconds,
            ping_interval=None,  # App-level JSON ping heartbeat handles liveness
        )
        self._ws = ws
        self._connected = True
        self._reconnecting = False
        self._reconnect_attempts = 0
        self._last_pong_utc = datetime.now(timezone.utc)

        if self._reader_task is None or self._reader_task.done():
            self._reader_task = asyncio.create_task(self._reader_loop(), name="deriv-ws-reader")
        if self._heartbeat_task is None or self._heartbeat_task.done():
            self._heartbeat_task = asyncio.create_task(self._heartbeat_loop(), name="deriv-ws-heartbeat")
        logger.info("Connected to Deriv public WebSocket.")

    async def close(self) -> None:
        """Gracefully shut down subscriptions, background tasks, and socket."""
        self._closing = True
        self._connected = False

        if self._ws is not None:
            with contextlib.suppress(Exception):
                await self._ws.send(json.dumps({"forget_all": "ticks"}))

        for task in (self._reconnect_task, self._heartbeat_task, self._reader_task):
            if task is not None and not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task

        self._reconnect_task = None
        self._heartbeat_task = None
        self._reader_task = None

        if self._ws is not None:
            with contextlib.suppress(Exception):
                await self._ws.close()
            self._ws = None

        self._fail_pending(ConnectionError("Deriv WebSocket client closed"))
        self._tick_sub_ids.clear()
        logger.info("Deriv WebSocket client shut down gracefully.")

    def _fail_pending(self, exc: Exception) -> None:
        for req_id, fut in list(self._pending.items()):
            if not fut.done():
                fut.set_exception(exc)
            self._pending.pop(req_id, None)

    async def _reader_loop(self) -> None:
        assert self._ws is not None
        ws = self._ws
        try:
            async for raw in ws:
                if self._closing:
                    break
                try:
                    msg = json.loads(raw)
                except Exception as exc:
                    logger.warning("Ignoring malformed JSON frame from Deriv: %s", redact_sensitive(str(exc)))
                    continue

                if not isinstance(msg, dict):
                    logger.warning("Ignoring non-object JSON frame from Deriv: %s", type(msg).__name__)
                    continue

                req_id = msg.get("req_id")
                if isinstance(req_id, int) and req_id in self._pending:
                    fut = self._pending.pop(req_id)
                    if not fut.done():
                        fut.set_result(msg)

                msg_type = msg.get("msg_type")
                if msg_type == "tick" and isinstance(msg.get("tick"), dict):
                    await self._dispatch_tick(msg)
                elif msg_type == "ping":
                    self._last_pong_utc = datetime.now(timezone.utc)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if not self._closing:
                logger.warning("Deriv WebSocket reader disconnected: %s", redact_sensitive(str(exc)))
        finally:
            if not self._closing and self._ws is ws:
                self._connected = False
                self._fail_pending(ConnectionError("Deriv WebSocket disconnected"))
                self._schedule_reconnect()

    async def _dispatch_tick(self, msg: Dict[str, Any]) -> None:
        tick = msg.get("tick") or {}
        sym = str(tick.get("symbol") or "").strip()
        sub = msg.get("subscription") or {}
        sub_id = sub.get("id")
        if sym and sub_id:
            self._tick_sub_ids[sym] = str(sub_id)

        epoch = tick.get("epoch")
        quote = tick.get("quote")
        if not sym or epoch is None or quote is None:
            logger.warning("Received incomplete tick payload from Deriv: %s", msg)
            return

        try:
            ts = datetime.fromtimestamp(float(epoch), tz=timezone.utc)
            price = float(quote)
        except (TypeError, ValueError):
            logger.warning("Invalid tick numeric values from Deriv: %s", msg)
            return

        queue = self._tick_queues.get(sym)
        if queue is not None:
            event = {"symbol": sym, "timestamp": ts, "price": price, "raw": tick}
            if queue.full():
                with contextlib.suppress(asyncio.QueueEmpty):
                    queue.get_nowait()
            await queue.put(event)

    async def _heartbeat_loop(self) -> None:
        try:
            while not self._closing:
                await asyncio.sleep(self.settings.ws_heartbeat_interval_seconds)
                if self._closing or not self.is_connected:
                    continue
                try:
                    resp = await self.request({"ping": 1}, timeout=self.settings.ws_heartbeat_timeout_seconds)
                    if resp.get("ping") == "pong" or resp.get("msg_type") == "ping":
                        self._last_pong_utc = datetime.now(timezone.utc)
                except Exception as exc:
                    if not self._closing:
                        logger.warning("Deriv heartbeat failed (%s); cycling connection.", redact_sensitive(str(exc)))
                        if self._ws is not None:
                            with contextlib.suppress(Exception):
                                await self._ws.close()
                        break
        except asyncio.CancelledError:
            raise

    def _schedule_reconnect(self) -> None:
        if self._closing:
            return
        if self._reconnect_task is None or self._reconnect_task.done():
            self._reconnect_task = asyncio.create_task(self._reconnect_loop(), name="deriv-ws-reconnect")

    async def _reconnect_loop(self) -> None:
        self._reconnecting = True
        try:
            while not self._closing:
                self._reconnect_attempts += 1
                base = self.settings.ws_reconnect_base_delay * (2 ** min(self._reconnect_attempts - 1, 8))
                delay = min(self.settings.ws_reconnect_max_delay, base) + random.uniform(0.0, 0.5)
                logger.info(
                    "Reconnecting to Deriv WebSocket in %.2fs (attempt %d)...",
                    delay,
                    self._reconnect_attempts,
                )
                await asyncio.sleep(delay)
                if self._closing:
                    break
                try:
                    async with self._connect_lock:
                        if self._ws is not None:
                            with contextlib.suppress(Exception):
                                await self._ws.close()
                            self._ws = None
                        await self._open_socket()
                    await self._restore_subscriptions()
                    for hook in list(self._reconnect_hooks):
                        try:
                            await hook()
                        except Exception as hook_exc:
                            logger.error("Reconnect hook failed: %s", redact_sensitive(str(hook_exc)))
                    logger.info("Deriv WebSocket reconnected and subscriptions restored.")
                    return
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.warning("Deriv reconnect attempt %d failed: %s", self._reconnect_attempts, redact_sensitive(str(exc)))
        finally:
            self._reconnecting = False

    async def _restore_subscriptions(self) -> None:
        for symbol in list(self._tick_queues.keys()):
            try:
                resp = await self.request({"ticks": symbol, "subscribe": 1})
                sub = resp.get("subscription") or {}
                if sub.get("id"):
                    self._tick_sub_ids[symbol] = str(sub["id"])
                logger.info("Restored tick subscription for %s", symbol)
            except Exception as exc:
                logger.error("Failed to restore tick subscription for %s: %s", symbol, redact_sensitive(str(exc)))

    async def request(self, payload: Dict[str, Any], timeout: Optional[float] = None) -> Dict[str, Any]:
        """Send a correlated JSON request with rate-limit retry and return validated response."""
        for attempt in range(3):
            if not self.is_connected:
                await self.connect()

            if self._ws is None:
                raise ConnectionError("Deriv WebSocket is not connected.")

            req_id = next(self._req_seq)
            loop = asyncio.get_running_loop()
            fut: asyncio.Future[Dict[str, Any]] = loop.create_future()
            self._pending[req_id] = fut

            wire = {**payload, "req_id": req_id}
            try:
                async with self._send_lock:
                    if self._ws is None:
                        raise ConnectionError("Deriv WebSocket disconnected before send.")
                    await self._ws.send(json.dumps(wire))

                msg = await asyncio.wait_for(fut, timeout=timeout or self.settings.ws_request_timeout_seconds)
            except Exception:
                self._pending.pop(req_id, None)
                raise

            if not isinstance(msg, dict):
                raise DerivAPIError("Deriv returned a non-object response.", code="InvalidResponse")
            if "error" in msg and msg["error"] is not None:
                err = msg["error"]
                if isinstance(err, dict):
                    code = str(err.get("code") or "DerivError")
                    if attempt < 2 and code in ("RateLimit", "TooManyRequests"):
                        backoff = 0.5 * (2 ** attempt)
                        logger.warning("Deriv rate limit hit (%s); retrying in %.2fs", code, backoff)
                        await asyncio.sleep(backoff)
                        continue
                    raise DerivAPIError(
                        str(err.get("message") or "Deriv API error"),
                        code=code,
                        details=err.get("details") if isinstance(err.get("details"), dict) else {},
                    )
                raise DerivAPIError(str(err))
            return msg
        raise DerivAPIError("Deriv request exhausted rate-limit retries.", code="RateLimit")

    async def discover_symbols(
        self,
        markets: Optional[Iterable[str]] = ("forex", "synthetic_index"),
        open_only: bool = False,
        refresh: bool = False,
    ) -> List[SymbolInfo]:
        """Discover supported trading symbols dynamically via Deriv `active_symbols`."""
        if not self._discovered_symbols or refresh:
            resp = await self.request({"active_symbols": "brief"})
            raw_list = resp.get("active_symbols")
            if not isinstance(raw_list, list):
                raise DerivAPIError("Invalid 'active_symbols' payload from Deriv", code="InvalidResponse")

            parsed: Dict[str, SymbolInfo] = {}
            for item in raw_list:
                if not isinstance(item, dict):
                    continue
                sym = str(item.get("underlying_symbol") or item.get("symbol") or "").strip()
                if not sym:
                    continue
                info = SymbolInfo(
                    symbol=sym,
                    display_name=str(item.get("underlying_symbol_name") or item.get("display_name") or sym),
                    market=str(item.get("market") or "unknown"),
                    submarket=str(item.get("submarket") or "unknown"),
                    pip_size=float(item.get("pip_size") or item.get("pip") or 0.0001),
                    exchange_is_open=bool(item.get("exchange_is_open", 1)),
                    is_trading_suspended=bool(item.get("is_trading_suspended", 0)),
                )
                parsed[sym] = info
            self._discovered_symbols = parsed

        market_set = {m.lower() for m in markets} if markets else None
        out = [
            info
            for info in self._discovered_symbols.values()
            if (market_set is None or info.market.lower() in market_set)
            and (not open_only or info.is_available)
        ]
        out.sort(key=lambda x: (x.market, x.symbol))
        return out

    async def resolve_symbol(self, requested: Optional[str] = None) -> SymbolInfo:
        """Resolve a user symbol or alias against live discovered Deriv symbols."""
        symbols = await self.discover_symbols(markets=("forex", "synthetic_index", "commodities", "indices", "cryptocurrency"))
        by_upper = {s.symbol.upper(): s for s in symbols}

        candidate = (requested or self.settings.deriv_symbol or "").strip()
        if candidate:
            mapped = FRIENDLY_ALIASES.get(candidate.upper(), candidate)
            if mapped.upper() in by_upper:
                return by_upper[mapped.upper()]
            raise DerivAPIError(
                f"Configured Deriv symbol '{candidate}' was not found in active_symbols.",
                code="InvalidSymbol",
            )

        # Auto-select an open synthetic index (24/7) first, then open forex major
        for preferred in ("R_100", "1HZ100V", "R_50", "frxEURUSD"):
            info = by_upper.get(preferred.upper())
            if info and info.is_available:
                return info
        for info in symbols:
            if info.is_available and info.market in ("synthetic_index", "forex"):
                return info
        if not symbols:
            raise DerivAPIError("Deriv returned no active symbols.", code="NoSymbolsAvailable")
        return symbols[0]

    async def subscribe_ticks(self, symbol: str, max_queue_size: int = 1024) -> asyncio.Queue[Dict[str, Any]]:
        """Subscribe to live ticks for `symbol` and return an async queue of tick events."""
        queue = self._tick_queues.get(symbol)
        if queue is None:
            queue = asyncio.Queue(maxsize=max_queue_size)
            self._tick_queues[symbol] = queue

        resp = await self.request({"ticks": symbol, "subscribe": 1})
        sub = resp.get("subscription") or {}
        if sub.get("id"):
            self._tick_sub_ids[symbol] = str(sub["id"])
        return queue

    async def unsubscribe_ticks(self, symbol: str) -> None:
        sub_id = self._tick_sub_ids.pop(symbol, None)
        self._tick_queues.pop(symbol, None)
        if sub_id and self.is_connected:
            with contextlib.suppress(Exception):
                await self.request({"forget": sub_id}, timeout=5.0)

    async def check_demo_account_readonly(self) -> Optional[Dict[str, Any]]:
        """Optionally inspect demo account status if credentials are configured (no trading)."""
        token = self.settings.effective_deriv_token
        app_id = self.settings.deriv_app_id.strip()
        if not app_id or not token:
            return None

        url = f"{self.settings.deriv_rest_base.rstrip('/')}/trading/v1/options/accounts"
        headers = {
            "Deriv-App-ID": app_id,
            "Authorization": f"Bearer {token}",
            "Accept": "application/json",
        }
        async with httpx.AsyncClient(timeout=15.0) as http:
            resp = await http.get(url, headers=headers)
        if not resp.is_success:
            raise DerivAPIError(
                f"Deriv account verification failed (HTTP {resp.status_code})",
                code=f"HTTP_{resp.status_code}",
            )
        accounts = (resp.json() or {}).get("data") or []
        demo_accounts = [a for a in accounts if str(a.get("account_type", "")).lower() == "demo"]
        if not demo_accounts:
            return {"demo_available": False, "accounts_count": len(accounts)}
        chosen = demo_accounts[0]
        return {
            "demo_available": True,
            "account_id": str(chosen.get("account_id")),
            "account_type": "demo",
            "currency": str(chosen.get("currency", "USD")),
            "status": str(chosen.get("status", "unknown")),
            "balance": chosen.get("balance"),
        }

