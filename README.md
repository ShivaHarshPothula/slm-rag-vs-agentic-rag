# Do small language models need agentic RAG?

Four small language models answer 300 multi-hop questions from [HotpotQA](https://hotpotqa.github.io/) in four ways: from their own knowledge, with RAG (5 paragraphs), with RAG (11 paragraphs) and with agentic RAG.

**In short:** retrieval more than doubled F1. The agent did not clearly beat plain RAG with more paragraphs.

## Results

F1 score on 300 questions (higher is better).

| Model | No retrieval | RAG, 5 | RAG, 11 | Agentic RAG |
| --- | --- | --- | --- | --- |
| `qwen3.5:4b` | 0.308 | 0.694 | 0.711 | **0.713** |
| `llama3.2:3b` | 0.270 | 0.657 | 0.651 | **0.660** |
| `phi4-mini` | 0.212 | 0.607 | 0.598 | **0.620** |
| `gemma3:4b` | 0.273 | 0.607 | 0.584 | **0.611** |

The agent's lead over RAG with 11 paragraphs is 0.03 or less for every model, and each 95% bootstrap interval includes zero.

- **Comparison questions:** one search of 5 paragraphs found every needed paragraph.
- **Bridge questions:** all needed paragraphs were found 76% of the time with 5 paragraphs, 82% with the agent (average of four models) and 91% with 11.

## Method

- **Questions:** HotpotQA `distractor` configuration, training split. 50 questions for each combination of level (easy, medium, hard) and type (bridge, comparison), sampled with seed 42. The validation split has only hard questions, so it was not used.
- **Models:** served by [Ollama](https://ollama.com/) with temperature 0 and seed 42. Thinking is turned off for Qwen.
- **Retrieval:** the context paragraphs of all 300 questions (2,940 paragraphs) in one ChromaDB collection, embedded with `nomic-embed-text`, cosine distance.
- **Agentic RAG:** retrieve 5 paragraphs, then ask the model whether they are enough. If not, it writes a new query and up to 3 unseen paragraphs are added. At most 5 extra searches. The final answer uses the same prompt as plain RAG.
- **Scoring:** exact match, token F1 and "contains gold answer", after removing case, punctuation and articles.

## Repository

| Path | Contents |
| --- | --- |
| `Data_Prep.ipynb` | Downloads HotpotQA and writes the 300-question sample |
| `SLM_Run.ipynb` | Runs the models: no retrieval, RAG and agentic RAG |
| `run_rag11.py` | RAG with 11 paragraphs; resumes if interrupted |
| `Results_analysis.ipynb` | Tables and plots (does not yet include RAG with 11 paragraphs) |
| `data/` | The sampled questions |
| `results/` | One row per answer, plus summary tables and plots |

The result files behind the table above:

- `straight_answers.csv` (no retrieval)
- `rag_answers.csv` (RAG, 5)
- `rag11_answers_colab.csv` (RAG, 11)
- `agentic_rag_answers_colab.csv` (agentic RAG, complete)

## Setup

Tested with Python 3.13 and Ollama 0.40.

```bash
pip install ollama chromadb pandas numpy datasets pyarrow matplotlib tqdm jupyter

ollama pull llama3.2:3b
ollama pull phi4-mini
ollama pull gemma3:4b
ollama pull qwen3.5:4b
ollama pull nomic-embed-text
```

## Run

1. `Data_Prep.ipynb` creates `data/hotpot_train_sample.jsonl`. Skip it to use the included sample.
2. `SLM_Run.ipynb` builds the vector store in `vector_store/` and runs the models.
3. `python run_rag11.py` runs the 11-paragraph control. It needs the vector store from step 2.
4. `Results_analysis.ipynb` produces the tables and plots.

A full run takes many hours on a CPU.

## Hardware and limitations

- **Mixed hardware:** runs without retrieval and RAG with 5 paragraphs used a laptop CPU (AMD Ryzen 5 5625U, 16 GB RAM). RAG with 11 paragraphs used a Google Colab T4 GPU. Agentic RAG used both. Answers can differ slightly between them, and timings are not comparable.
- **Small search pool:** the paragraphs come from the questions themselves, so retrieval is easier than searching all of Wikipedia.
- **Simple agent:** it only decides whether to search again and what to search for.
- **One sample, one run:** differences of a few hundredths of F1 are hard to separate from chance.

## Data credit

`data/` contains a sample of [HotpotQA](https://hotpotqa.github.io/) (Yang et al., 2018), distributed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
