"""Optional live experiments. Only an explicit run contacts a model."""

import asyncio
from dataclasses import dataclass, field
from html import escape
from os import environ
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx2
import numpy as np
from dotenv import dotenv_values
from lightrag import LightRAG, QueryParam
from lightrag.llm.openai import openai_complete_if_cache, openai_embed
from lightrag.utils import EmbeddingFunc

if __package__:
    from . import lab
else:
    import lab

ENV_FILE = Path(__file__).with_name(".env")
OLLAMA = "http://127.0.0.1:11434"
QWEN = "qwen4:35b-a3b-dflash2-nvfp4"
EMBEDDING_GEMMA = "embeddinggemma-2:440m"


class SetupError(ValueError):
    """A user-facing message that contains no credentials."""


def _settings():
    # Read edits on the next run. Never replace the kernel's API key or URL.
    return {**environ, **dotenv_values(ENV_FILE)}


async def _ollama(path, body=None):
    # Bypass system proxies and never forward OpenAI credentials to Ollama.
    async with httpx2.AsyncClient(base_url=OLLAMA, trust_env=False, timeout=600) as client:
        try:
            if body is None:
                response = await client.get(path, timeout=5)
            else:
                response = await client.post(path, json=body)
            response.raise_for_status()
        except httpx2.ConnectError as exc:
            raise SetupError("Start Ollama on 127.0.0.1:11434 and click Run again.") from exc
        except httpx2.TimeoutException as exc:
            raise SetupError("Ollama timed out. Check model loading with ‘ollama ps’ and retry.") from exc
        except httpx2.HTTPStatusError as exc:
            raise SetupError(
                f"Ollama returned HTTP {exc.response.status_code}. "
                "Check the Ollama log and available memory, then retry."
            ) from exc
        return response.json()


@dataclass(frozen=True)
class Models:
    provider: str
    chat: str
    embedding: str
    vision: str
    url: str = OLLAMA
    key: str = field(default="", repr=False)
    dimension: str = ""

    async def check(self, *, index=False, vision=False):
        if self.provider == "openai":
            required = {"OPENAI_API_KEY": self.key, "LLM_MODEL": self.chat}
            if index:
                required.update(EMBEDDING_MODEL=self.embedding, EMBEDDING_DIM=self.dimension)
            if vision:
                required["VLM_MODEL"] = self.vision
            missing = [name for name, value in required.items() if not value]
            if missing:
                raise SetupError(f"Set {', '.join(missing)} in lectures/.env and retry.")
            if index and (not self.dimension.isdecimal() or int(self.dimension) < 1):
                raise SetupError("Set EMBEDDING_DIM to a positive integer in lectures/.env.")
            return

        tags = await _ollama("/api/tags")
        installed = {m["name"].removesuffix(":latest") for m in tags["models"]
                     if not m.get("remote_model") and not m.get("remote_host")}
        needed = [self.chat]
        if index:
            needed.append(self.embedding)
        if vision:
            needed.append(self.vision)
        for name in needed:
            if name.endswith((":cloud", "-cloud")):
                raise SetupError("Choose a locally installed model in lectures/.env.")
            if name.removesuffix(":latest") not in installed:
                raise SetupError(
                    f"Ollama has no local copy of {name} yet. Wait for the download "
                    f"or run ‘ollama pull {name}’, then click Run again."
                )

    async def complete(self, prompt, system_prompt=None, history_messages=None,
                       *, model=None, **kwargs):
        model = model or self.chat
        if self.provider == "openai":
            return await openai_complete_if_cache(
                model, prompt, system_prompt, history_messages,
                base_url=self.url, api_key=self.key, **kwargs,
            )

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.extend(history_messages or [])
        user = {"role": "user", "content": prompt}
        if images := kwargs.get("image_inputs"):
            from lightrag.llm._vision_utils import normalize_image_inputs
            user["images"] = [image.base64_str for image in normalize_image_inputs(images)]
        messages.append(user)
        request = {"model": model, "messages": messages, "stream": False, "think": False}
        if kwargs.get("response_format") or kwargs.get("keyword_extraction"):
            request["format"] = "json"
        reply = await _ollama("/api/chat", request)
        content = reply["message"]["content"]
        if reply.get("done_reason") == "length":
            raise SetupError("Ollama cut the reply short. Increase its context length and retry.")
        if not content.strip():
            raise SetupError("Ollama returned an empty reply. Check the chat model and retry.")
        return content

    async def embed(self, texts):
        if self.provider == "openai":
            return await openai_embed.func(
                texts, self.embedding, base_url=self.url, api_key=self.key,
                embedding_dim=int(self.dimension),
            )
        reply = await _ollama("/api/embed", {"model": self.embedding, "input": texts})
        vectors = np.asarray(reply["embeddings"], dtype=np.float32)
        if vectors.ndim != 2 or len(vectors) != len(texts) or not vectors.shape[1]:
            raise SetupError("Expected one vector per input. Check LOCAL_EMBEDDING_MODEL.")
        return vectors


def _models(provider=None):
    cfg = _settings()
    choice = provider if provider is not None else cfg.get("MODEL_PROVIDER") or "local"
    choice = choice.strip().lower()
    if choice == "local":
        chat = cfg.get("LOCAL_LLM_MODEL") or QWEN
        return Models(
            provider=choice, chat=chat,
            embedding=cfg.get("LOCAL_EMBEDDING_MODEL") or EMBEDDING_GEMMA,
            vision=cfg.get("LOCAL_VLM_MODEL") or chat,
        )
    if choice == "openai":
        return Models(
            provider=choice, chat=cfg.get("LLM_MODEL") or "",
            embedding=cfg.get("EMBEDDING_MODEL") or "",
            vision=cfg.get("VLM_MODEL") or "",
            url=cfg.get("OPENAI_BASE_URL") or "https://api.openai.com/v1",
            key=cfg.get("OPENAI_API_KEY") or "",
            dimension=cfg.get("EMBEDDING_DIM") or "",
        )
    raise SetupError("Choose local or openai for MODEL_PROVIDER in lectures/.env.")


async def open_rag(work: Path, *, provider=None, vision=False) -> LightRAG:
    """Open a fresh index. Call await rag.finalize_storages() when finished."""
    models = _models(provider)
    await models.check(index=True, vision=vision)
    roles = {}
    if vision:
        cfg = _settings()
        if not cfg.get("DOCLING_ENDPOINT"):
            raise SetupError("Set DOCLING_ENDPOINT in lectures/.env for the PDF lab.")
        # LightRAG's file pipeline reads these settings from the environment.
        environ["INPUT_DIR"] = str(work.resolve())
        for key in ("DOCLING_ENDPOINT", "DOCLING_DO_OCR", "DOCLING_FORCE_OCR"):
            environ[key] = cfg.get(key) or "false"
        vlm = {"model": models.vision}
        roles["vlm"] = {"kwargs": vlm, "metadata": vlm}

    local = models.provider == "local"
    # Measure the local model's native vector width before creating vector stores.
    dim = (await models.embed(["book"])).shape[1] if local else int(models.dimension)
    # Keep the previous conservative limit for other local embedding models.
    token_limit = 2048 if local and models.embedding != EMBEDDING_GEMMA else 8192
    limits = {}
    if local:
        limits.update(llm_model_max_async=1, max_parallel_insert=1,
                      default_llm_timeout=600, default_embedding_timeout=600)
    window = {"chunk_token_size": 144, "chunk_overlap_token_size": 24}
    rag = LightRAG(
        working_dir=str(work),
        llm_model_name=models.chat,
        llm_model_func=models.complete,
        embedding_func=EmbeddingFunc(
            dim, models.embed, max_token_size=token_limit, model_name=models.embedding,
        ),
        vlm_process_enable=vision,
        role_llm_configs=roles,
        entity_extract_max_gleaning=0,
        addon_params={"language": "English", "chunker": {"fixed_token": window}},
        **limits,
    )
    await rag.initialize_storages()
    return rag


async def run_policies(provider=None, question=lab.QUESTION):
    """Index both source files, retrieve evidence and answer in an isolated workspace."""
    with TemporaryDirectory(prefix="lightrag-live-") as directory:
        rag = await open_rag(Path(directory), provider=provider)
        try:
            names = [lab.STUDENT, lab.RENEWALS]
            texts = [(lab.DATA / name).read_text(encoding="utf-8") for name in names]
            batch = await rag.ainsert(texts, file_paths=names)
            docs = await rag.aget_docs_by_track_id(batch)
            if len(docs) != len(names) or any(d.status != "processed" for d in docs.values()):
                raise SetupError("Indexing failed. Check the chat and embedding models and the lab log.")
            params = QueryParam(mode="mix", top_k=3, chunk_top_k=3, enable_rerank=False)
            result = await rag.aquery_llm(question, params)
            if result["status"] != "success":
                raise SetupError("Retrieval failed. Check the model output and the lab log.")
            return result
        finally:
            await rag.finalize_storages()


def model_switch(system, question):
    """Show Lesson 4's two messages to a model only after the learner clicks Run."""
    import ipywidgets as widgets

    style = {"button_width": "134px", "description_width": "68px"}
    provider = widgets.ToggleButtons(
        description="Model", options=[("Local Qwen", "local"), ("OpenAI", "openai")],
        value=_models().provider, style=style,
    )
    mode = widgets.ToggleButtons(
        description="Run", options=[("Answer only", "answer"), ("Full pipeline", "full")],
        style=style,
    )
    info, status, results = widgets.HTML(), widgets.HTML(), widgets.HTML()
    button = widgets.Button(icon="play", layout=widgets.Layout(width="210px"))
    answers = {}
    # Keep a strong reference to the async task until completion.
    pending = set()

    def refresh(change=None):
        selected = _models(provider.value)
        local = provider.value == "local"
        names = [selected.chat or "Set LLM_MODEL"]
        if mode.value == "full":
            names.append(selected.embedding or "Set EMBEDDING_MODEL")
        location = "Ollama on this computer" if local else "External API · charges may apply"
        info.value = f"<b>{location}</b> · {escape(' + '.join(names))}"
        button.description = "Run locally" if local else "Run OpenAI · paid"
        button.button_style = "success" if local else "warning"
        status.value = ""
        results.value = "".join(
            block for (scope, _), block in answers.items() if scope == mode.value
        )

    async def run():
        try:
            selected = _models(provider.value)
            if mode.value == "full":
                status.value = "Building a new index, retrieving evidence and answering…"
                result = await run_policies(selected.provider, question)
                chunks = result["data"]["chunks"]
                evidence = "\n".join(f'[{c["reference_id"]}] {c["file_path"]} · {c["content"][:120]}'
                                     for c in chunks)
                answer = (f'{result["llm_response"]["content"]}\n\n'
                          f'Keywords · {result["metadata"].get("keywords", {})}\n{evidence}')
            else:
                status.value = "Sending the two messages from this lesson…"
                await selected.check()
                answer = await selected.complete(question, system)
            label = f"{provider.label} · {selected.chat} · {mode.label}"
            answers[mode.value, selected.provider] = (
                f"<hr><b>{escape(label)}</b>"
                f'<div style="white-space:pre-wrap;overflow-wrap:anywhere">{escape(answer)}</div>'
            )
            refresh()
        except SetupError as exc:
            status.value = escape(str(exc))
        except Exception as exc:
            # Provider errors can include part of a credential or a private URL.
            status.value = (f"{escape(type(exc).__name__)}. Check {provider.label}, "
                            "the selected models and the connection, then retry.")
        finally:
            provider.disabled = mode.disabled = button.disabled = False

    def start(_):
        if button.disabled:
            return
        provider.disabled = mode.disabled = button.disabled = True
        task = asyncio.create_task(run())
        pending.add(task)
        task.add_done_callback(pending.discard)

    provider.observe(refresh, names="value")
    mode.observe(refresh, names="value")
    button.on_click(start)
    refresh()
    return widgets.VBox([provider, mode, info, button, status, results])
