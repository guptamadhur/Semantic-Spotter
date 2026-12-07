# Semantic Spotter

Semantic Spotter is an academic Retrieval-Augmented Generation (RAG) notebook for searching the supplied insurance policy PDFs and answering questions with retrieved policy text as context. Answers are informational, may be incomplete, and should be checked against the cited policy document and schedule.

## Project files

- [`semantic-spotter-langchain-reference_Madhur_Gupta.ipynb`](semantic-spotter-langchain-reference_Madhur_Gupta.ipynb) — notebook implementation, examples, and validation questions.
- `Policy_Documents/` — seven bundled insurance policy PDFs.
- `OPENAI_API_KEY.txt` — local OpenAI credential file used by the notebook. This file is ignored by Git; do not share or commit it.

## Workflow in the notebook

1. Load PDF pages from `Policy_Documents/` with LangChain's `PyPDFDirectoryLoader`.
2. Split the pages into overlapping chunks using `RecursiveCharacterTextSplitter` (1,000 characters with 200 characters of overlap).
3. Generate embeddings with LangChain's OpenAI integration and wrap them with `CacheBackedEmbeddings`.
4. Index chunks in a local FAISS vector store and save the index under `faiss_persistence/`.
5. Retrieve candidate passages with maximal marginal relevance (MMR), then rerank them with the `BAAI/bge-reranker-base` Hugging Face cross-encoder.
6. Pull the `rlm/rag-prompt` prompt from LangSmith and pass the retrieved context to a LangChain `ChatOpenAI` model.
7. Run example and validation questions, then inspect the retrieved evidence and answers.

The notebook currently configures `ChatOpenAI(model="gpt-6-luna")` and OpenAI embeddings. The selected model must be available to the configured OpenAI account. This implementation does **not** use Google Gemini.

## Setup and run

1. Install Python and Jupyter in an environment compatible with the packages listed in the notebook's environment-setup cell.
2. Place the supplied PDFs in `Policy_Documents/`.
3. Put your OpenAI API key in the root-level `OPENAI_API_KEY.txt` file. Keep the key private; do not put it in a notebook cell or notebook output.
4. Start Jupyter with the project root as the working directory. The notebook uses relative paths and changes the process working directory to `./`.
5. Open `semantic-spotter-langchain-reference_Madhur_Gupta.ipynb` and run the cells in order. The setup cell checks for and installs missing packages.

The API key is read from the local key file into the runtime environment. Notebook setup, embedding, prompt retrieval, and model calls require network access. The validation cell is enabled to make live calls; disable `RUN_VALIDATION` before running it if you do not want the full validation question set to run.

## Notes and limitations

- The notebook saves its FAISS index to `faiss_persistence/`, but its current workflow creates the index from the PDFs rather than loading that saved index on a later run. Indexing and embedding calls may therefore run again.
- The cross-encoder runs on CPU and may download its model the first time.
- PDF extraction is text-based; image-only or scanned pages may need OCR, which is not included.
- Retrieved sources and prompt instructions improve traceability but do not guarantee that generated answers are correct. Verify important statements against the cited policy text.
- The notebook's saved historical outputs are not treated as verified policy answers. Its live responses depend on the configured API key, model access, network, and current provider behavior.
