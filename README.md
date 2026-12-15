# LightRAG by example

> Someone has reserved my book. Can I keep it for another week?

[**Open the offline reading edition**](outputs/LightRAG.html) in a browser. Download the HTML first if your viewer displays its source. It contains all seven lessons, diagrams, saved results, source policies and worked answers. You can read it without Python or an API key. Expand **Python** to inspect any operation.

![From indexing the policies to retrieving evidence and answering a question](lectures/figures/map.svg)

## Study path

Basic Python is enough. Predict the result before each experiment, then compare your reasoning with the worked answer. Start with lessons **1–4**, then take **7**. The two labs in between are optional.

| Lesson | What you should be able to explain |
| --- | --- |
| [1 · Question](lectures/lecture_1_introduction.ipynb) | Why does the order of two events change the answer? |
| [2 · Index](lectures/lecture_2_insert.ipynb) | How can one graph edge point back to two passages? |
| [3 · Retrieve](lectures/lecture_3_retrieve.ipynb) | How can a lower-scoring passage come first in a graph search? |
| [4 · Answer](lectures/lecture_4_answer.ipynb) | What reached the model, and what does its citation identify? |
| [5 · Maintain · Optional](lectures/lecture_5_maintain.ipynb) | How can an answer cite a deleted file? |
| [6 · Files · Optional](lectures/lecture_6_files.ipynb) | Who wrote the searchable words about a figure? |
| [7 · Review](lectures/lecture_7_recap.ipynb) | Can you diagnose a wrong answer to a new question? |

## Run the notebooks

From the project root with Python 3.14 and uv, install the locked environment. The first installation includes Docling Serve for the optional PDF rebuild.

```sh
uv sync --locked
uv run jupyter lab
```

Open a notebook in `lectures/` and choose **Restart Kernel and Run All Cells**. You can rerun each lesson independently. Once dependencies are installed, the default cells need no network or model credentials. To compare **Local Qwen** and **OpenAI**, use the [model switch](#live-setup) at the end of lesson 4.

- **Lessons 2–5 and 7** use [two](data/student-borrowing.md) [policies](data/renewals-and-reservations.md) and a temporary index per notebook. Real LightRAG 1.5.8 performs chunking, extraction parsing, graph merging, vector search, context assembly and caching. [lab.py](lectures/lab.py) supplies a character tokenizer, word-count embeddings, fixed model records and a reader that quotes a matching sentence. Keep the files and the exercise question fixed for this lab.
- **Lesson 6** reads a previously completed [PDF](data/library-guide.pdf) run in `outputs/library_guide_storage/`. It uses the saved table, figure, graph, descriptions and response. Preserve that directory when running the notebooks.
- **Editing the course** · After executing the notebooks, run `uv run python tools/build_guide.py` to refresh the reading edition. The builder reads saved outputs without executing cells.

## Live setup

In JupyterLab, run [lesson 4](lectures/lecture_4_answer.ipynb) and scroll to **Change the model**. Start with **Local Qwen → Answer only → Run locally**. Switch to **OpenAI** and click **Run OpenAI · paid** to compare both replies. Opening the notebook or changing a selection sends nothing. The HTML edition is for reading.

| Experiment | What changes? | Local Qwen | OpenAI |
| --- | --- | --- | --- |
| **Answer only** | The model sees the same question and two passages. | Qwen alone | Chat model |
| **Full pipeline** | Rebuild the index, search and answer. Compare keywords and cited passages. | Qwen + EmbeddingGemma 2 (440M) | Chat + embedding models |

**Local Qwen** uses [Ollama](https://docs.ollama.com/api/chat) on `127.0.0.1:11434`. For **Answer only**, check that `ollama list` shows [`qwen4:35b-a3b-dflash2-nvfp4`](https://ollama.com/library/qwen4:35b-a3b-dflash2-nvfp4). For **Full pipeline** and the PDF rebuild, also check for [EmbeddingGemma 2 (440M)](https://ollama.com/library/embeddinggemma-2:440m). If it is missing, install it once.

```sh
ollama pull embeddinggemma-2:440m
```

If you set `LOCAL_EMBEDDING_MODEL` in `lectures/.env` earlier, update it to `embeddinggemma-2:440m` or remove that line to follow the default. The switch never pulls a model or falls back to OpenAI.

**OpenAI** sends the selected prompt and evidence to your configured endpoint. Full runs send the policy files and make multiple calls. Charges may apply. To create the file if needed, run `cp -n lectures/.env.example lectures/.env` from the project root. Keep credentials in that file.

| Setting in `lectures/.env` | When to change it |
| --- | --- |
| `MODEL_PROVIDER=local` or `MODEL_PROVIDER=openai` | Choose the default when opening the controls or calling Python. The buttons override it for lesson 4. |
| `LOCAL_LLM_MODEL`, `LOCAL_EMBEDDING_MODEL` | Use other installed Ollama models. The [live adapter](lectures/live.py) measures the vector width automatically. |
| `OPENAI_API_KEY`, `LLM_MODEL`, `OPENAI_BASE_URL` | Set a key and chat model for OpenAI. The default endpoint is `https://api.openai.com/v1`. |
| `EMBEDDING_MODEL`, `EMBEDDING_DIM` | For a full OpenAI run, choose an embedding model and a supported dimension. |

Each full run uses a fresh temporary index with a 144-token window and 24-token overlap. The first run may download tokenizer data. To inspect the complete result in a new notebook inside `lectures/`, run the following cell.

```python
from live import run_policies

result = await run_policies(provider="local")  # "openai" also works and may cost money
print(result["metadata"]["keywords"])
print(result["data"]["chunks"])
print(result["llm_response"]["content"])
```

### Rebuild the PDF example

[Lesson 6](lectures/lecture_6_files.ipynb) also needs a model that accepts images. Local runs use the chat model unless you set `LOCAL_VLM_MODEL`. Set `VLM_MODEL` for OpenAI, which sends the figure to the same endpoint. In `lectures/.env`, use `DOCLING_ENDPOINT=http://127.0.0.1:5001`, `DOCLING_DO_OCR=false` and `DOCLING_FORCE_OCR=false`. Start the parser in another terminal.

```sh
uv run docling-serve run --host 127.0.0.1 --port 5001
```

Wait for startup and follow the optional rebuild at the end of lesson 6. It stages a copy so the parser can move the file safely. Stop the server with **Ctrl+C** when finished.

## Read the implementation

The course targets [LightRAG 1.5.8](https://pypi.org/project/lightrag-hku/1.5.8/), which includes a multimodal file pipeline. The core lessons start with plain text so you can isolate the work that follows parsing.

| To trace | Start in the version used here |
| --- | --- |
| Insert and check a batch | [`ainsert`](https://github.com/HKUDS/LightRAG/blob/v1.5.8/lightrag/lightrag.py#L3213) and [the indexing pipeline](https://github.com/HKUDS/LightRAG/blob/v1.5.8/lightrag/pipeline.py#L5735) |
| Extract and merge | [`extract_entities`](https://github.com/HKUDS/LightRAG/blob/v1.5.8/lightrag/operate.py#L4464) and [`merge_nodes_and_edges`](https://github.com/HKUDS/LightRAG/blob/v1.5.8/lightrag/operate.py#L3897) |
| Select evidence | [`_build_query_context`](https://github.com/HKUDS/LightRAG/blob/v1.5.8/lightrag/operate.py#L6917) |
| Assemble the prompt and check the cache | [`kg_query`](https://github.com/HKUDS/LightRAG/blob/v1.5.8/lightrag/operate.py#L5154) |
