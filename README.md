# Lost in the Middle: Long-Context Retrieval Experiment

An experimental study of how question-answering systems behave as the relevant evidence moves through increasingly long input contexts.

The project is inspired by the paper [Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172). It focuses on a practical failure mode that remains important in production AI systems: providing more context does not guarantee that a model or QA pipeline will use the right evidence effectively.

## Research questions

The notebook investigates two core questions:

1. How does answer accuracy change as the number of passages in the input increases?
2. How does performance change when the passage containing the ground-truth answer appears at different positions in the context?

These experiments help separate two related problems:

- **Retrieval quality:** whether the relevant passage is available to the system.
- **Context utilization:** whether the reader can identify and use that passage once it is embedded among distractors.

## Experimental pipeline

```text
Wikipedia passages
      ↓
Document preparation
      ↓
Sentence-transformer embeddings
      ↓
FAISS document store
      ↓
Embedding retriever
      ↓
Extractive QA reader
      ↓
Accuracy by context size and evidence position
```

## Components

- **Data source:** Wikipedia passages
- **Embedding model:** `distilbert-base-nli-stsb-mean-tokens`
- **Vector store:** FAISS through Haystack's `FAISSDocumentStore`
- **Retriever:** Haystack `EmbeddingRetriever`
- **Readers:**
  - `deepset/roberta-base-squad2`
  - `distilbert-base-cased-distilled-squad`
- **Analysis:** accuracy curves and position-based comparisons

## Experiments

### 1. Accuracy versus context size

The number of passages provided to the QA pipeline is varied while tracking answer accuracy. This tests whether additional distractor documents degrade performance even when the relevant evidence remains present.

### 2. Accuracy versus evidence position

The ground-truth passage is inserted at different positions in the context. This tests whether systems exhibit positional bias, such as favoring information near the beginning or end of the input while underusing evidence in the middle.

## Why this matters

Long-context degradation is not only a benchmark concern. It directly affects production systems that assemble large prompts from retrieved documents, conversation history, account activity, tool outputs, or persistent memory.

A system may fail even when retrieval recall is high because:

- the context contains too many distractors;
- relevant evidence is placed in a weak position;
- the reader overweights early or recent information;
- the context is insufficiently structured or ranked.

This distinction matters when diagnosing RAG and agentic systems: improving retrieval alone may not solve failures caused by poor context utilization.

## Repository contents

- `NLP task.ipynb` — experiment setup, retrieval pipeline, evaluation, and visualizations

## Running the notebook

The notebook was designed for Google Colab or a local Jupyter environment.

Install the main dependencies:

```bash
pip install "farm-haystack[faiss]" transformers sentence-transformers langchain wikipedia matplotlib seaborn
```

Then open and execute:

```text
NLP task.ipynb
```

> The repository reflects the library versions used when the experiment was created. Some Haystack and LangChain APIs may require adaptation when running with current releases.

## Limitations

- The pipeline uses extractive QA readers rather than modern generative LLMs.
- The evaluation is intentionally narrow and focuses primarily on answer accuracy.
- The dataset is assembled from Wikipedia rather than a fixed benchmark suite.
- Model and framework versions are not fully pinned.
- The experiment does not isolate every source of degradation, such as retrieval ranking, token truncation, or prompt formatting.

## Natural extensions

- Re-run the experiment with current long-context LLMs.
- Compare full-context prompting with retrieve-then-read pipelines.
- Add exact-match, F1, retrieval recall, and evidence-use metrics.
- Test reranking, contextual compression, and structured context assembly.
- Compare primacy, recency, and middle-position effects across model families.
- Evaluate whether evidence citations accurately correspond to the passages used.

## Reference

Liu et al., [Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172).
