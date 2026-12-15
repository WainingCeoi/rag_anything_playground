"""Exercise the provider switch with simulated HTTP responses and no credentials."""

import asyncio
import json
import unittest
from unittest.mock import patch

import httpx2

from lectures import live


class LiveSwitchTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.config = {
            "LLM_MODEL": "example-chat",
            "OPENAI_API_KEY": "test-only-key",
            "OPENAI_BASE_URL": "https://models.invalid/v1",
        }
        settings = patch.object(live, "_settings", return_value=self.config)
        settings.start()
        self.addCleanup(settings.stop)
        self.installed = [live.QWEN]
        self.calls = []

        async def send(client, request, **kwargs):
            payload = json.loads(request.content) if request.content else {}
            self.calls.append((request, payload))
            match request.url.path:
                case "/api/tags":
                    data = {"models": [{"name": name} for name in self.installed]}
                case "/api/chat":
                    data = {"message": {"content": "Local <answer>"}}
                case "/api/embed":
                    data = {"embeddings": [[1.0, 0.0] for _ in payload["input"]]}
                case "/v1/chat/completions":
                    data = {"choices": [{"message": {"role": "assistant", "content": "Cloud answer"}}]}
                case "/v1/embeddings":
                    data = {"data": [{"index": 0, "embedding": [0.0, 1.0]}]}
                case _:
                    raise AssertionError(request.url.path)
            return httpx2.Response(200, json=data, request=request)

        transport = patch.object(httpx2.AsyncClient, "send", send)
        transport.start()
        self.addCleanup(transport.stop)

    async def click(self, button):
        button.click()
        self.assertTrue(button.disabled)
        async with asyncio.timeout(5):
            while button.disabled:
                await asyncio.sleep(0.01)

    async def test_compare_identical_messages_without_embeddings(self):
        provider, mode, _, button, status, results = live.model_switch("evidence", "question").children
        self.assertEqual(provider.value, "local")
        provider.value = "openai"
        mode.value = "full"
        mode.value = "answer"
        provider.value = "local"
        self.assertEqual(self.calls, [])

        await self.click(button)
        self.assertEqual(status.value, "")
        self.assertIn("Local &lt;answer&gt;", results.value)
        provider.value = "openai"
        self.assertIn("paid", button.description)
        await self.click(button)
        self.assertEqual(status.value, "")
        self.assertIn("Cloud answer", results.value)
        self.assertIn("Local &lt;answer&gt;", results.value)
        tags, local, cloud = self.calls
        for request, _ in [tags, local]:
            self.assertEqual(request.url.host, "127.0.0.1")
            self.assertNotIn("Authorization", request.headers)
        self.assertEqual(cloud[0].url.host, "models.invalid")
        self.assertEqual(cloud[0].headers["Authorization"], "Bearer test-only-key")
        self.assertEqual(cloud[1]["messages"], local[1]["messages"])
        self.assertEqual([m["content"] for m in local[1]["messages"]], ["evidence", "question"])
        self.assertEqual(local[1]["model"], live.QWEN)
        self.assertEqual(cloud[1]["model"], self.config["LLM_MODEL"])

    async def test_incomplete_pull_and_missing_key_do_not_fall_back(self):
        self.installed.clear()
        provider, _, _, button, status, _ = live.model_switch("s", "q").children
        await self.click(button)
        self.assertIn("Wait for the download", status.value)
        self.config.clear()
        provider.value = "openai"
        await self.click(button)
        self.assertIn("OPENAI_API_KEY", status.value)
        self.assertEqual([r.url.path for r, _ in self.calls], ["/api/tags"])
        self.installed.append(live.QWEN)
        provider.value = "local"
        await self.click(button)
        self.assertEqual(status.value, "")
        self.assertEqual(self.calls[-1][0].url.path, "/api/chat")

    async def test_local_default_requires_the_exact_embedding_tag(self):
        self.installed.append("embeddinggemma-2:latest")
        local = live._models("local")
        with self.assertRaisesRegex(live.SetupError, "ollama pull embeddinggemma-2:440m"):
            await local.check(index=True)
        self.installed.append("embeddinggemma-2:440m")
        await local.check(index=True)
        self.assertEqual((await local.embed(["a", "b"])).shape, (2, 2))
        self.assertEqual(self.calls[-1][1], {"model": "embeddinggemma-2:440m", "input": ["a", "b"]})

    async def test_local_embedding_override_is_separate_from_openai(self):
        self.config.update(MODEL_PROVIDER="openai", LOCAL_EMBEDDING_MODEL="local-vector",
                           EMBEDDING_MODEL="example-vector", EMBEDDING_DIM="2")
        self.installed.append("local-vector:latest")
        local = live._models("local")
        await local.check(index=True)
        await local.embed(["a"])
        self.assertEqual(self.calls[-1][1], {"model": "local-vector", "input": ["a"]})
        cloud = live._models()
        await cloud.check(index=True)
        self.assertEqual((await cloud.embed(["a"])).shape, (1, 2))
        request, body = self.calls[-1]
        self.assertEqual(request.url.host, "models.invalid")
        self.assertEqual(body["model"], "example-vector")
        self.assertEqual(body["dimensions"], 2)
        self.assertNotIn(self.config["OPENAI_API_KEY"], repr(cloud))
        with self.assertRaises(live.SetupError):
            live._models("unknown")
