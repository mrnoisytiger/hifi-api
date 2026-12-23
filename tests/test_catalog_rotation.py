import asyncio
import importlib.util
import json
import os
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, call, mock_open, patch
from urllib.parse import parse_qs

import httpx
from fastapi import HTTPException


def token_entry(name, *, catalog=False):
    entry = {
        "client_ID": f"client-{name}",
        "client_secret": "test-secret",
        "refresh_token": f"refresh-{name}",
        "userID": name,
    }
    if catalog:
        entry["role"] = "catalog"
    return entry


def load_api(entries=None, **env):
    spec = importlib.util.spec_from_file_location(
        "hifi_api_catalog_tests", Path(__file__).resolve().parents[1] / "main.py"
    )
    api = importlib.util.module_from_spec(spec)
    # Module initialization must not read local credentials or .env files.
    with (
        patch.dict(sys.modules, {spec.name: api}),
        patch.dict(os.environ, {"TOKEN_FILE": "catalog-test-token.json", **env}, clear=True),
        patch("dotenv.load_dotenv"),
        patch("os.path.exists", return_value=entries is not None),
        patch("builtins.open", mock_open(read_data=json.dumps(entries))),
    ):
        spec.loader.exec_module(api)
    return api


class CatalogCredentialTests(unittest.TestCase):
    def test_loads_all_catalog_accounts_and_excludes_duplicates_from_playback(self):
        legacy_catalog = token_entry("b")
        legacy_catalog["catalog"] = True
        api = load_api(
            [
                token_entry("a"),
                token_entry("playback"),
                token_entry("a", catalog=True),
                legacy_catalog,
                token_entry("b"),
                token_entry("a", catalog=True),
            ],
            REFRESH_TOKEN="refresh-b",
        )
        self.assertEqual([cred["user_id"] for cred in api._catalog_creds], ["a", "b"])
        self.assertEqual([cred["user_id"] for cred in api._creds], ["playback"])
        self.assertEqual(api._playback_pool.size, 1)

    def test_single_token_object_is_supported(self):
        entry = token_entry("a", catalog=True)
        entry["access_token"] = "file-token-with-unknown-expiry"
        api = load_api(entry)
        self.assertEqual(len(api._catalog_creds), 1)
        self.assertIsNone(api._catalog_creds[0]["access_token"])
        self.assertEqual(api._catalog_creds[0]["expires_at"], 0)

    def test_file_catalog_accounts_take_precedence_over_environment(self):
        api = load_api(
            [token_entry("a", catalog=True), token_entry("b", catalog=True)],
            CATALOG_REFRESH_TOKEN="refresh-env",
        )
        self.assertEqual([cred["refresh_token"] for cred in api._catalog_creds], ["refresh-a", "refresh-b"])

    def test_environment_catalog_account_is_excluded_from_playback(self):
        api = load_api(
            REFRESH_TOKEN="refresh-env",
            CATALOG_REFRESH_TOKEN="refresh-env",
            CATALOG_CLIENT_ID="catalog-client",
        )
        self.assertEqual(api._catalog_creds[0]["client_id"], "catalog-client")
        self.assertEqual(api._creds, [])
        self.assertEqual(api._playback_pool.size, 0)


class CatalogRequestTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.api = load_api([
            token_entry("playback"),
            token_entry("a", catalog=True),
            token_entry("b", catalog=True),
            token_entry("c", catalog=True),
        ])
        for cred in self.api._creds + self.api._catalog_creds:
            cred["access_token"] = f"token-{cred['user_id']}"
            cred["expires_at"] = time.time() + 3600
        self.requests = []
        self.responses = []

        def handle(request):
            self.requests.append(request)
            if self.responses:
                return self.responses.pop(0)
            return httpx.Response(200, json={"items": []})

        self.client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
        self.api._http_client = self.client

    async def asyncTearDown(self):
        await self.client.aclose()

    def authorizations(self):
        return [request.headers["authorization"] for request in self.requests if request.method == "GET"]

    async def test_search_top_hits_rotates_catalog_accounts_on_each_request(self):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.api.app), base_url="http://test"
        ) as client:
            for query in ["first", "second", "third", "fourth"]:
                response = await client.get("/search/", params={"a": query})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json(), {"version": self.api.API_VERSION, "data": {"items": []}})
        self.assertEqual(
            self.authorizations(),
            ["Bearer token-a", "Bearer token-b", "Bearer token-c", "Bearer token-a"],
        )
        self.assertTrue(all(request.url.path == "/v1/search/top-hits" for request in self.requests))
        self.assertEqual(self.api._playback_pool.available, 1)

    async def test_concurrent_selections_advance_before_token_refresh(self):
        selected = []
        ready = asyncio.Event()

        async def get_token(*, force_refresh=False, cred=None, rejected_token=None):
            selected.append(cred["user_id"])
            if len(selected) == 12:
                ready.set()
            await ready.wait()
            return cred["access_token"], cred

        with patch.object(self.api, "get_tidal_token_for_cred", side_effect=get_token):
            await asyncio.wait_for(
                asyncio.gather(*(self.api.get_catalog_token_for_cred() for _ in range(12))),
                timeout=2,
            )
        self.assertEqual(selected, ["a", "b", "c"] * 4)

    async def test_catalog_requests_succeed_while_playback_account_is_leased(self):
        async with self.api._playback_pool.lease():
            result = await self.api.make_request("https://api.tidal.com/v1/search/top-hits")
            self.assertEqual(result["data"], {"items": []})
            self.assertEqual(self.api._playback_pool.available, 0)
        self.assertEqual(self.authorizations(), ["Bearer token-a"])
        self.assertEqual(self.api._playback_pool.available, 1)

    async def test_album_fanout_reuses_its_selected_catalog_account(self):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.api.app), base_url="http://test"
        ) as client:
            response = await client.get("/album/", params={"id": 123, "limit": 250})
            self.assertEqual(response.status_code, 200)
            response = await client.get("/album/", params={"id": 456})
            self.assertEqual(response.status_code, 200)
        self.assertEqual(self.authorizations(), ["Bearer token-a"] * 4 + ["Bearer token-b"] * 2)
        self.assertEqual(self.api._catalog_cred_index, 2)

    async def test_429_tries_other_catalog_account_without_backoff(self):
        for helper in (self.api.make_request, self.api.authed_get_json):
            with self.subTest(helper=helper.__name__):
                self.api._catalog_cred_index = 0
                self.requests.clear()
                self.responses = [
                    httpx.Response(429, headers={"Retry-After": "30"}),
                    httpx.Response(200, json={"items": []}),
                ]
                with patch.object(self.api.asyncio, "sleep", new_callable=AsyncMock) as sleep:
                    result = await helper("https://api.tidal.com/v1/search/top-hits", params={"query": "artist"})
                self.assertEqual(self.authorizations(), ["Bearer token-a", "Bearer token-b"])
                self.assertTrue(all(request.url.params["query"] == "artist" for request in self.requests))
                sleep.assert_not_awaited()
                self.assertEqual(self.api._catalog_cred_index, 1)
                if helper is self.api.authed_get_json:
                    self.assertEqual(result[1], "token-b")
                    self.assertIs(result[2], self.api._catalog_creds[1])

    async def test_429_failover_walks_from_the_bound_account_and_wraps(self):
        cred = self.api._catalog_creds[1]
        self.responses = [httpx.Response(429), httpx.Response(429), httpx.Response(200, json={"items": []})]
        with patch.object(self.api.asyncio, "sleep", new_callable=AsyncMock) as sleep:
            await self.api.make_request(
                "https://api.tidal.com/v1/search/top-hits", token=cred["access_token"], cred=cred
            )
        self.assertEqual(self.authorizations(), ["Bearer token-b", "Bearer token-c", "Bearer token-a"])
        sleep.assert_not_awaited()
        self.assertEqual(self.api._catalog_cred_index, 0)

    async def test_exhausted_catalog_retries_never_use_playback(self):
        for helper in (self.api.make_request, self.api.authed_get_json):
            with self.subTest(helper=helper.__name__):
                self.api._catalog_cred_index = 0
                self.requests.clear()
                self.responses = [httpx.Response(429) for _ in range(6)]
                request_counts_at_backoff = []

                async def record_backoff(_delay):
                    request_counts_at_backoff.append(len(self.requests))

                with (
                    patch.object(self.api.asyncio, "sleep", side_effect=record_backoff) as sleep,
                    patch.object(self.api.logger, "error"),
                    self.assertRaises(HTTPException) as error,
                ):
                    await helper("https://api.tidal.com/v1/search/top-hits")
                self.assertEqual(error.exception.status_code, 429)
                self.assertEqual(
                    self.authorizations(),
                    ["Bearer token-a", "Bearer token-b"] + ["Bearer token-c"] * 4,
                )
                self.assertEqual(sleep.await_args_list, [call(1.0), call(2.0), call(4.0)])
                self.assertEqual(request_counts_at_backoff, [3, 4, 5])
                self.assertEqual(self.api._playback_pool.available, 1)

    async def test_catalog_pool_larger_than_backoff_budget_can_still_recover(self):
        for name in ("d", "e"):
            self.api._catalog_creds.append({
                **self.api._catalog_creds[0],
                "refresh_token": f"refresh-{name}",
                "access_token": f"token-{name}",
            })
        self.responses = [httpx.Response(429) for _ in range(4)] + [
            httpx.Response(429, headers={"Retry-After": "30"}),
            httpx.Response(200, json={"items": []}),
        ]
        with patch.object(self.api.asyncio, "sleep", new_callable=AsyncMock) as sleep:
            result = await self.api.make_request("https://api.tidal.com/v1/search/top-hits")
        self.assertEqual(result["data"], {"items": []})
        self.assertEqual(self.authorizations(), [f"Bearer token-{name}" for name in "abcdee"])
        sleep.assert_awaited_once_with(30.0)

    async def test_unusable_fallback_catalog_account_does_not_stop_failover(self):
        self.api._catalog_creds[1]["access_token"] = None
        self.responses = [
            httpx.Response(429),
            httpx.Response(400, json={"error": "invalid_grant"}),
            httpx.Response(200, json={"items": []}),
        ]
        with (
            patch.object(self.api.asyncio, "sleep", new_callable=AsyncMock) as sleep,
            patch.object(self.api.logger, "error"),
        ):
            await self.api.make_request("https://api.tidal.com/v1/search/top-hits")
        self.assertEqual(self.authorizations(), ["Bearer token-a", "Bearer token-c"])
        self.assertEqual(parse_qs(self.requests[1].content.decode())["refresh_token"], ["refresh-b"])
        sleep.assert_not_awaited()

    async def test_retry_after_is_not_shortened_or_capped(self):
        self.api._catalog_creds = self.api._catalog_creds[:1]
        for retry_after, expected_delay in [
            ("30", 30.0),
            ("2.5", 2.5),
            ("0", 1.0),
            ("-5", 1.0),
            ("invalid", 1.0),
            ("inf", 1.0),
            ("-inf", 1.0),
            ("nan", 1.0),
            ("1e309", 1.0),
        ]:
            with self.subTest(retry_after=retry_after):
                self.responses = [
                    httpx.Response(429, headers={"Retry-After": retry_after}),
                    httpx.Response(200, json={"items": []}),
                ]
                with patch.object(self.api.asyncio, "sleep", new_callable=AsyncMock) as sleep:
                    await self.api.make_request("https://api.tidal.com/v1/search/top-hits")
                sleep.assert_awaited_once_with(expected_delay)

    async def test_single_catalog_account_retries_without_playback_fallback(self):
        self.api._catalog_creds = self.api._catalog_creds[:1]
        self.responses = [httpx.Response(429), httpx.Response(200, json={"items": []})]
        with patch.object(self.api.asyncio, "sleep", new_callable=AsyncMock):
            await self.api.make_request("https://api.tidal.com/v1/search/top-hits")
        self.assertEqual(self.authorizations(), ["Bearer token-a", "Bearer token-a"])

    async def test_supplied_playback_auth_cannot_override_catalog_pool(self):
        playback = self.api._creds[0]
        for helper in (self.api.make_request, self.api.authed_get_json):
            await helper(
                "https://api.tidal.com/v1/search/top-hits", token=playback["access_token"], cred=playback
            )
        _, selected = await self.api.get_catalog_token_for_cred(cred=playback)
        self.assertEqual(self.authorizations(), ["Bearer token-a", "Bearer token-b"])
        self.assertEqual(selected["user_id"], "c")

    async def test_static_catalog_token_cannot_be_overridden_by_playback_auth(self):
        self.api._catalog_creds = []
        self.api.CATALOG_TOKEN = "static-catalog-token"
        playback = self.api._creds[0]
        for helper in (self.api.make_request, self.api.authed_get_json):
            await helper(
                "https://api.tidal.com/v1/search/top-hits", token=playback["access_token"], cred=playback
            )
        self.assertEqual(self.authorizations(), ["Bearer static-catalog-token"] * 2)

    async def test_catalog_pool_takes_precedence_over_static_token(self):
        self.api.CATALOG_TOKEN = "static-catalog-token"
        await self.api.make_request("https://api.tidal.com/v1/search/top-hits")
        await self.api.make_request("https://api.tidal.com/v1/search/top-hits")
        self.assertEqual(self.authorizations(), ["Bearer token-a", "Bearer token-b"])

    async def test_401_forces_refresh_of_the_same_catalog_account(self):
        self.responses = [
            httpx.Response(401),
            httpx.Response(200, json={"access_token": "refreshed-a", "expires_in": 3600}),
            httpx.Response(200, json={"items": []}),
        ]
        _, token, cred = await self.api.authed_get_json("https://api.tidal.com/v1/search/top-hits")
        self.assertEqual(self.authorizations(), ["Bearer token-a", "Bearer refreshed-a"])
        self.assertEqual(parse_qs(self.requests[1].content.decode())["refresh_token"], ["refresh-a"])
        self.assertEqual(token, "refreshed-a")
        self.assertIs(cred, self.api._catalog_creds[0])
        self.assertEqual(self.api._catalog_cred_index, 1)

    async def test_concurrent_rejected_tokens_refresh_once_even_for_late_responses(self):
        cred = self.api._catalog_creds[0]
        for status in (401, 404):
            with self.subTest(initial_status=status):
                cred["access_token"] = "token-a"
                self.requests.clear()
                rejected_count = 0
                refresh_count = 0
                ready = asyncio.Event()

                async def get(url, *, headers, params=None):
                    nonlocal rejected_count
                    request = httpx.Request("GET", url, headers=headers)
                    self.requests.append(request)
                    if headers["authorization"] == "Bearer token-a":
                        rejected_count += 1
                        if rejected_count == 6:
                            ready.set()
                        await ready.wait()
                        return httpx.Response(status, request=request)
                    return httpx.Response(200, json={"items": []}, request=request)

                async def post(url, *, data, auth):
                    nonlocal refresh_count
                    refresh_count += 1
                    request = httpx.Request("POST", url)
                    if refresh_count > 1:
                        return httpx.Response(429, request=request)
                    return httpx.Response(
                        200,
                        json={"access_token": "refreshed-a", "expires_in": 3600},
                        request=request,
                    )

                with (
                    patch.object(self.client, "get", side_effect=get),
                    patch.object(self.client, "post", side_effect=post),
                ):
                    results = await asyncio.wait_for(
                        asyncio.gather(*(
                            self.api.authed_get_json(
                                "https://api.tidal.com/v1/search/top-hits", token="token-a", cred=cred
                            )
                            for _ in range(6)
                        )),
                        timeout=2,
                    )
                self.assertEqual(refresh_count, 1)
                self.assertTrue(all(result[1] == "refreshed-a" for result in results))
                self.assertEqual(self.authorizations(), ["Bearer token-a"] * 6 + ["Bearer refreshed-a"] * 6)

    async def test_429_after_auth_refresh_still_rotates_catalog_accounts(self):
        for status in (401, 404):
            with self.subTest(initial_status=status):
                self.api._catalog_cred_index = 0
                self.api._catalog_creds[0]["access_token"] = "token-a"
                self.requests.clear()
                self.responses = [
                    httpx.Response(status),
                    httpx.Response(200, json={"access_token": "refreshed-a", "expires_in": 3600}),
                    httpx.Response(429),
                    httpx.Response(200, json={"items": []}),
                ]
                with patch.object(self.api.asyncio, "sleep", new_callable=AsyncMock) as sleep:
                    await self.api.make_request("https://api.tidal.com/v1/search/top-hits")
                self.assertEqual(self.authorizations(), ["Bearer token-a", "Bearer refreshed-a", "Bearer token-b"])
                sleep.assert_not_awaited()

    async def test_playback_429_retries_keep_the_exclusively_leased_account(self):
        for helper in (self.api.make_request, self.api.authed_get_json):
            with self.subTest(helper=helper.__name__):
                self.requests.clear()
                self.responses = [httpx.Response(429), httpx.Response(200, json={"items": []})]
                with patch.object(self.api.asyncio, "sleep", new_callable=AsyncMock) as sleep:
                    async with self.api._playback_pool.lease() as cred:
                        await helper("https://api.tidal.com/v1/tracks/123/playbackinfo", cred=cred, catalog=False)
                        self.assertEqual(self.api._playback_pool.available, 0)
                self.assertEqual(self.authorizations(), ["Bearer token-playback"] * 2)
                sleep.assert_awaited_once_with(1.0)
                self.assertEqual(self.api._playback_pool.available, 1)
                self.assertEqual(self.api._catalog_cred_index, 0)

    async def test_playback_endpoint_does_not_select_catalog_accounts(self):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.api.app), base_url="http://test"
        ) as client:
            response = await client.get("/track/", params={"id": 123})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.authorizations(), ["Bearer token-playback"])
        self.assertEqual(self.api._playback_pool.available, 1)
        self.assertEqual(self.api._catalog_cred_index, 0)

    async def test_no_catalog_auth_preserves_legacy_playback_fallback(self):
        self.api._catalog_creds = []
        await self.api.make_request("https://api.tidal.com/v1/search/top-hits")
        self.assertEqual(self.authorizations(), ["Bearer token-playback"])

    async def test_catalog_refresh_failure_never_falls_back_to_playback(self):
        self.api._catalog_creds[0]["access_token"] = None
        self.responses = [httpx.Response(400, json={"error": "invalid_grant"})]
        with patch.object(self.api.logger, "error"), self.assertRaises(HTTPException) as error:
            await self.api.make_request("https://api.tidal.com/v1/search/top-hits")
        self.assertEqual(error.exception.status_code, 401)
        self.assertEqual(self.authorizations(), [])
        self.assertEqual(parse_qs(self.requests[0].content.decode())["refresh_token"], ["refresh-a"])
        self.assertEqual(self.api._playback_pool.available, 1)

    async def test_request_helpers_preserve_timeout_and_connection_error_responses(self):
        for helper in (self.api.make_request, self.api.authed_get_json):
            for exception, status, detail in (
                (httpx.ReadTimeout("timeout"), 429, "Upstream timeout"),
                (httpx.ConnectError("offline"), 503, "Connection error to Tidal"),
            ):
                with (
                    self.subTest(helper=helper.__name__, exception=type(exception).__name__),
                    patch.object(self.client, "get", side_effect=exception),
                    self.assertRaises(HTTPException) as error,
                ):
                    await helper("https://api.tidal.com/v1/search/top-hits")
                self.assertEqual(error.exception.status_code, status)
                self.assertEqual(error.exception.detail, detail)

    async def test_request_helpers_preserve_upstream_error_responses(self):
        for helper in (self.api.make_request, self.api.authed_get_json):
            self.responses = [httpx.Response(500, json={"error": "failed"})]
            with (
                self.subTest(helper=helper.__name__),
                patch.object(self.api.logger, "error"),
                self.assertRaises(HTTPException) as error,
            ):
                await helper("https://api.tidal.com/v1/search/top-hits")
            self.assertEqual(error.exception.status_code, 500)
            self.assertEqual(error.exception.detail, "Upstream API error")

    async def test_concurrent_catalog_refreshes_are_coalesced_per_account(self):
        for cred in self.api._catalog_creds:
            cred["access_token"] = None
        refreshed = []
        ready = asyncio.Event()

        async def post(url, *, data, auth):
            refreshed.append(data["refresh_token"])
            if len(refreshed) == 3:
                ready.set()
            await ready.wait()
            return httpx.Response(
                200,
                json={"access_token": data["refresh_token"].replace("refresh-", "token-"), "expires_in": 3600},
                request=httpx.Request("POST", url),
            )

        with patch.object(self.client, "post", side_effect=post):
            await asyncio.wait_for(
                asyncio.gather(*(
                    self.api.make_request("https://api.tidal.com/v1/search/top-hits")
                    for _ in range(6)
                )),
                timeout=2,
            )
        self.assertEqual(refreshed, ["refresh-a", "refresh-b", "refresh-c"])
        self.assertEqual(
            sorted(self.authorizations()),
            sorted(["Bearer token-a", "Bearer token-b", "Bearer token-c"] * 2),
        )

    async def test_access_token_cache_is_independent_for_each_catalog_account(self):
        for cred in self.api._catalog_creds:
            cred["access_token"] = None
            self.responses.extend([
                httpx.Response(200, json={"access_token": f"token-{cred['user_id']}", "expires_in": 3600}),
                httpx.Response(200, json={"items": []}),
            ])
        for _ in range(6):
            await self.api.make_request("https://api.tidal.com/v1/search/top-hits")
        self.assertEqual(self.authorizations(), ["Bearer token-a", "Bearer token-b", "Bearer token-c"] * 2)
        refresh_requests = [request for request in self.requests if request.method == "POST"]
        self.assertEqual(len(refresh_requests), 3)
        self.assertEqual(
            [parse_qs(request.content.decode())["refresh_token"] for request in refresh_requests],
            [["refresh-a"], ["refresh-b"], ["refresh-c"]],
        )


if __name__ == "__main__":
    unittest.main()
