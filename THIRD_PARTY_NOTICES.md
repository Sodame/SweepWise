# Third-party models and services

SweepWise's own code, knowledge-base documents (`data/`) and evaluation datasets
(`evaluation/datasets/`) were written by the repository author. The models and
services below belong to their respective owners. **No third-party model weights
are included in or redistributed by this repository.**

## Models

| Component | Owner | License / terms | How SweepWise uses it |
| --- | --- | --- | --- |
| [`BAAI/bge-reranker-v2-m3`](https://huggingface.co/BAAI/bge-reranker-v2-m3) | Beijing Academy of Artificial Intelligence (BAAI) | Apache-2.0 | Local cross-encoder reranking of hybrid retrieval candidates. Downloaded separately by each user; loaded from `RERANKER_MODEL_PATH` with `local_files_only=True`. |
| Qwen chat models (e.g. `qwen3-max`, `qwen-plus`) | Alibaba Cloud | DashScope service terms | Agent reasoning, tool calling and answer generation, called through the DashScope API with the user's own key. |
| DashScope text embeddings | Alibaba Cloud | DashScope service terms | Dense retrieval embeddings stored in a local Chroma index. |

### Getting the reranker

The weights (about 2.2 GB) are downloaded from the official model page, not from this repository:

```powershell
.\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-reranker-v2-m3', local_dir='../models/bge-reranker-v2-m3')"
```

Then set `RERANKER_MODEL_PATH=../models/bge-reranker-v2-m3` in `.env`. Without it,
retrieval falls back to the fused BM25 + dense ranking and the UI shows a warning.
Automated tests replace the model with a mock and never need the weights.

Each retrieval evaluation run records the reranker path and the SHA-256 of its
`config.json` in `run.json` metadata, so results can be tied to the model files used.

Citation requested by the model authors:

```bibtex
@misc{li2023making,
  title={Making Large Language Models A Better Foundation For Dense Retrieval},
  author={Chaofan Li and Zheng Liu and Shitao Xiao and Yingxia Shao},
  year={2023},
  eprint={2312.15503},
  archivePrefix={arXiv},
  primaryClass={cs.CL}
}
@misc{chen2024bge,
  title={BGE M3-Embedding: Multi-Lingual, Multi-Functionality, Multi-Granularity Text Embeddings Through Self-Knowledge Distillation},
  author={Jianlv Chen and Shitao Xiao and Peitian Zhang and Kun Luo and Defu Lian and Zheng Liu},
  year={2024},
  eprint={2402.03216},
  archivePrefix={arXiv},
  primaryClass={cs.CL}
}
```

## External APIs

| Service | Use |
| --- | --- |
| [WeatherAPI.com](https://www.weatherapi.com/) | Location search and current weather for maintenance advice. Requires the user's own key. |

## Libraries

Python and JavaScript dependencies are installed from package registries and are
not vendored. Their licenses are listed by each package. Main ones:
LangChain / LangGraph (MIT), Chroma (Apache-2.0), rank-bm25 (Apache-2.0),
sentence-transformers (Apache-2.0), FastAPI (MIT), React (MIT),
Ragas (Apache-2.0) and DeepEval (Apache-2.0).
