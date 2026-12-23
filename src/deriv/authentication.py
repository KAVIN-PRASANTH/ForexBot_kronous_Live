"""Deriv v1 demo-only account authentication, positive verification, OTP minting, and balance queries."""
from __future__ import annotations

import itertools
import json
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

import httpx
import websockets

from config.settings import Settings, get_settings
from src.deriv.client import DerivAPIError
from src.utils.logger import get_logger, redact_sensitive, register_secret

logger = get_logger("deriv.authentication")


@dataclass(frozen=True)
class DerivDemoAccount:
    account_id: str
    account_type: str
    currency: str
    status: str
    balance: float


class DerivAuthenticator:
    """Strictly demo-only authenticator; positively verifies account_type=='demo' before purchases."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        *,
        http_client_factory: Optional[Callable[..., Any]] = None,
        ws_connect_fn: Optional[Callable[..., Any]] = None,
    ):
        self.settings = settings or get_settings()
        register_secret(self.settings.effective_deriv_token)
        self._http_client_factory = http_client_factory or httpx.AsyncClient
        self._ws_connect_fn = ws_connect_fn or websockets.connect
        self._req_seq = itertools.count(10000)

        self.account: Optional[DerivDemoAccount] = None
        self.verified: bool = False
        self.verification_error: Optional[str] = None

    def _headers(self) -> Dict[str, str]:
        self.settings.assert_demo_only()
        app_id = self.settings.deriv_app_id.strip()
        token = self.settings.effective_deriv_token
        if not app_id:
            raise PermissionError("DERIV_APP_ID is not configured.")
        if not token:
            raise PermissionError("DERIV_AUTH_TOKEN / DERIV_API_TOKEN is not configured.")
        return {
            "Deriv-App-ID": app_id,
            "Authorization": f"Bearer {token}",
            "Accept": "application/json",
        }

    async def fetch_accounts(self) -> List[Dict[str, Any]]:
        headers = self._headers()
        url = f"{self.settings.deriv_rest_base.rstrip('/')}/trading/v1/options/accounts"
        async with self._http_client_factory(timeout=20.0) as client:
            resp = await client.get(url, headers=headers)
        if resp.status_code in (401, 403):
            raise PermissionError(f"Deriv authentication failed (HTTP {resp.status_code}).")
        if not resp.is_success:
            raise DerivAPIError(
                f"Deriv accounts lookup failed (HTTP {resp.status_code}): {redact_sensitive(resp.text[:250])}"
            )
        data = (resp.json() or {}).get("data")
        return data if isinstance(data, list) else []

    async def verify_demo_account(self, *, refresh: bool = False, strict: bool = False) -> Optional[DerivDemoAccount]:
        """Positively verify an active demo account from authenticated Deriv REST response.

        If `strict=False` and verification fails, marks `verified=False` so forecasting continues
        while all contract purchases remain blocked. Non-demo accounts always raise PermissionError
        when `strict=True` or block verification cleanly.
        """
        self.settings.assert_research_only()
        if self.account is not None and self.verified and not refresh:
            return self.account

        try:
            self.settings.assert_demo_only()
            accounts = await self.fetch_accounts()
            if not accounts:
                raise DerivAPIError("No Options accounts returned by Deriv API.", code="NoAccounts")

            configured_id = (self.settings.deriv_account_id or "").strip()
            if configured_id:
                matched = next((a for a in accounts if str(a.get("account_id", "")).strip() == configured_id), None)
                if matched is None:
                    raise DerivAPIError(f"Configured DERIV_ACCOUNT_ID '{configured_id}' not found.")
                if str(matched.get("account_type", "")).lower() != "demo":
                    raise PermissionError(
                        f"Blocked non-demo account '{configured_id}' "
                        f"(account_type={matched.get('account_type')}). Only demo accounts are permitted."
                    )
                if str(matched.get("status", "")).lower() != "active":
                    raise DerivAPIError(f"Configured demo account '{configured_id}' is not active.")
                chosen = matched
            else:
                demo_accounts = [
                    a
                    for a in accounts
                    if isinstance(a, dict)
                    and a.get("account_id")
                    and str(a.get("account_type", "")).lower() == "demo"
                    and str(a.get("status", "")).lower() == "active"
                ]
                if not demo_accounts:
                    raise PermissionError("No active Deriv Options demo account found on this profile.")
                chosen = next((a for a in demo_accounts if str(a.get("currency", "")).upper() == "USD"), demo_accounts[0])

            if str(chosen.get("account_type", "")).lower() != "demo":
                raise PermissionError("Blocked non-demo Deriv account.")

            self.account = DerivDemoAccount(
                account_id=str(chosen["account_id"]),
                account_type="demo",
                currency=str(chosen.get("currency") or "USD"),
                status=str(chosen.get("status") or "active"),
                balance=float(chosen.get("balance") or 0.0),
            )
            self.verified = True
            self.verification_error = None
            return self.account
        except PermissionError as exc:
            self.account = None
            self.verified = False
            self.verification_error = redact_sensitive(str(exc))
            logger.error("Demo account verification blocked: %s", self.verification_error)
            if strict:
                raise
            return None
        except Exception as exc:
            self.account = None
            self.verified = False
            self.verification_error = redact_sensitive(str(exc))
            logger.warning("Demo account verification failed (purchases blocked): %s", self.verification_error)
            if strict:
                raise
            return None

    def assert_verified_demo(self) -> DerivDemoAccount:
        self.settings.assert_demo_only()
        if not self.verified or self.account is None:
            raise PermissionError(
                f"Demo account is not positively verified: {self.verification_error or 'verification required'}"
            )
        if self.account.account_type.lower() != "demo":
            raise PermissionError("Blocked non-demo Deriv account.")
        return self.account

    async def mint_otp_ws_url(self) -> str:
        acct = self.assert_verified_demo()
        headers = self._headers()
        url = f"{self.settings.deriv_rest_base.rstrip('/')}/trading/v1/options/accounts/{acct.account_id}/otp"
        async with self._http_client_factory(timeout=20.0) as client:
            resp = await client.post(url, headers=headers)
        if resp.status_code in (401, 403):
            raise PermissionError(f"Deriv OTP failed (HTTP {resp.status_code}).")
        if not resp.is_success:
            raise DerivAPIError(f"Deriv OTP failed (HTTP {resp.status_code}): {redact_sensitive(resp.text[:250])}")

        ws_url = ((resp.json() or {}).get("data") or {}).get("url")
        if not ws_url:
            raise DerivAPIError("Deriv OTP response did not include an authenticated WebSocket URL.")
        return str(ws_url)

    async def ws_rpc(self, ws: Any, payload: Dict[str, Any], expected_type: Optional[str] = None) -> Dict[str, Any]:
        req_id = next(self._req_seq)
        await ws.send(json.dumps({**payload, "req_id": req_id}))
        for _ in range(15):
            raw = await ws.recv()
            msg = json.loads(raw)
            if msg.get("req_id") == req_id or (expected_type and msg.get("msg_type") == expected_type):
                return msg
        raise TimeoutError(f"Timed out waiting for Deriv response ({expected_type or req_id})")

    async def refresh_balance(self) -> Optional[float]:
        acct = await self.verify_demo_account(refresh=True, strict=False)
        if acct is None:
            return None
        ws_url = await self.mint_otp_ws_url()
        async with self._ws_connect_fn(ws_url, open_timeout=self.settings.ws_open_timeout_seconds) as ws:
            msg = await self.ws_rpc(ws, {"balance": 1}, expected_type="balance")
            if "error" in msg and msg["error"]:
                err = msg["error"]
                raise DerivAPIError(str(err.get("message", "Balance error")), code=str(err.get("code", "DerivError")))
            bal = msg.get("balance") or {}
            new_bal = float(bal.get("balance", acct.balance))
            self.account = DerivDemoAccount(
                account_id=acct.account_id,
                account_type="demo",
                currency=str(bal.get("currency") or acct.currency),
                status=acct.status,
                balance=new_bal,
            )
            return new_bal

    def update_cached_balance(self, balance: float) -> None:
        if self.account is not None:
            self.account = DerivDemoAccount(
                account_id=self.account.account_id,
                account_type="demo",
                currency=self.account.currency,
                status=self.account.status,
                balance=float(balance),
            )

