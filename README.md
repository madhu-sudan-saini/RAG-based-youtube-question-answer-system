# RAG-based YouTube Question Answer System

A Retrieval-Augmented Generation (RAG) pipeline built in a single Jupyter notebook (`youtube_chat.ipynb`). It pulls the transcript of a YouTube video, indexes it in a FAISS vector store, and answers questions about the video's content using OpenAI models. The included prompt is tailored to analyze interview-style videos: extracting every question asked, the student's answers, judging correctness, and providing corrected answers.

## Features

- Fetches video transcripts via `youtube-transcript-api` (English).
- Splits transcripts into overlapping chunks with `RecursiveCharacterTextSplitter`.
- Generates embeddings with `text-embedding-3-small` and stores them in a FAISS vector store.
- Retrieves the top-k most relevant chunks for a user question.
- Uses `gpt-4o-mini` to produce a grounded answer strictly from the retrieved context.
- Handles disabled or unavailable transcripts gracefully.

## Tech Stack

- Python (Jupyter Notebook)
- [LangChain](https://python.langchain.com/) (`langchain-community`, `langchain-openai`, `langchain-core`)
- OpenAI Embeddings and Chat models
- FAISS (vector similarity search)
- `youtube-transcript-api`
- `python-dotenv`, `tiktoken`

## Project Structure

```
RAG-based-youtube-question-answer-system/
├── youtube_chat.ipynb          # Main notebook with the full RAG pipeline
├── .ipynb_checkpoints/         # Jupyter autosave checkpoints
└── README.md
```

## Installation

Install the required dependencies:

```bash
pip install -q youtube-transcript-api langchain-community langchain-openai \
    faiss-cpu tiktoken python-dotenv
```

## Configuration

Set your OpenAI API key. The notebook currently assigns it inline:

```python
os.environ["OPENAI_API_KEY"] = "sk-proj-xxxxxxxxxxxxxxxxx"
```

For security, prefer loading it from a `.env` file instead of hardcoding it:

```bash
OPENAI_API_KEY=sk-...
```

```python
from dotenv import load_dotenv
load_dotenv()
```

> Never commit real API keys to the repository.

## Usage

1. Open the notebook:

   ```bash
   jupyter notebook youtube_chat.ipynb
   ```

2. Set the target video by editing the `video_id` variable (the ID from the YouTube URL, e.g. `https://www.youtube.com/watch?v=B7Vz_wNSqr0`):

   ```python
   video_id = "B7Vz_wNSqr0"
   ```

3. Run the cells in order. The notebook will:
   - Fetch and print the transcript.
   - Split it into chunks (`chunk_size=500`, `chunk_overlap=100`).
   - Build embeddings and a FAISS vector store.
   - Create a retriever that returns the top 10 similar chunks.
   - Send the retrieved context and your question to the LLM.

4. Modify the `question` variable to ask anything about the video. The default question asks the model to list all interview questions, the student's answers, their correctness, and corrected answers where needed.

## Pipeline Overview

| Step | Description |
|------|-------------|
| 1. Transcript | Fetch captions with `YouTubeTranscriptApi().fetch(video_id, languages=["en"])` |
| 2. Splitting | `RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)` |
| 3. Embeddings | `OpenAIEmbeddings(model="text-embedding-3-small")` |
| 4. Vector Store | `FAISS.from_documents(chunks, embeddings)` |
| 5. Retriever | Similarity search with `k=10` |
| 6. Generation | `ChatOpenAI(model="gpt-4o-mini", temperature=0.2)` with a custom prompt |

## How the Prompt Works

The prompt instructs the model to answer **only** from the provided transcript context and to:

1. Identify all interview questions asked to the student.
2. Report the total number of questions.
3. List each question with the student's answer.
4. Judge whether each answer is correct.
5. Provide a corrected answer when the response is wrong or incomplete.
6. Fall back to `"I don't know based on the provided transcript."` when context is insufficient.

## Notes and Limitations

- The video must have English captions available; otherwise a `TranscriptsDisabled` or generic error is printed.
- Retrieval quality depends on transcript quality and chunk settings.
- The model can only respond from the fetched transcript; it will not invent information.
- Replace the hardcoded API key with an environment variable before sharing or publishing.

## License

No license specified.
