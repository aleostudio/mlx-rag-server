# MLX + RAG server

A lightweight **RAG** (Retrieval-Augmented Generation) server built with **Python**, **FastAPI**, and **MLX** for efficient local inference on **Apple Silicon M1/M2/M3/M4/M5** chips.

## Index

- [Prerequisites](#prerequisites)
- [Setup with UV](#setup-with-uv)
- [Download MLX models from Hugging Face](#download-mlx-models-from-hugging-face)
- [Configure and run server](#configure-and-run-server)
- [Interactions](#interactions)
  - [Healthcheck](#healthcheck)
  - [Simple interaction](#simple-interaction)
  - [Stream](#stream)
  - [Upload file for RAG](#upload-file-for-rag)
  - [Ask something about the uploaded document](#ask-something-about-the-uploaded-document)
  - [List of uploaded documents](#list-of-uploaded-documents)
  - [Delete an uploaded document](#delete-an-uploaded-document)
- [UI for debug](#ui-for-debug)
- [Start server over LAN](#start-server-over-lan)
- [Debug in VSCode](#debug-in-vscode)

---

## Prerequisites

- macOS Apple Silicon
- Python >= 3.11
- uv and pip installed

[↑ index](#index)

---

## Setup with UV

- Enter into your project dir `rag-server`

```bash
cd rag-server
```

- Init **virtualenv** and install dependencies with:

```bash
uv venv
source .venv/bin/activate
uv sync
```

[↑ index](#index)

---

## Download MLX models from Hugging Face

- Install Hugging Face CLI with:

```bash
uv run python -m pip install huggingface-hub

huggingface-cli login

# or: "hf auth login", depending by the package version
```

- Insert your Hugging Face token generated in [this page](https://huggingface.co/settings/tokens) similar to `hf_xxxxxxxxxx`.

- Download your models with the following command (using `huggingface-cli` or `hf` depending by the package version):

```bash
# Old package version
huggingface-cli download mlx-community/gemma-3-27b-it-qat-4bit --local-dir models/gemma-3-27b-it-qat-4bit --local-dir-use-symlinks False

huggingface-cli download sentence-transformers/all-MiniLM-L6-v2 --local-dir models/all-MiniLM-L6-v2 --local-dir-use-symlinks False

# New package version
hf download mlx-community/gemma-3-27b-it-qat-4bit --local-dir models/gemma-3-27b-it-qat-4bit

hf download sentence-transformers/all-MiniLM-L6-v2 --local-dir models/all-MiniLM-L6-v2
```

[↑ index](#index)

---

## Configure and run server

- Init your `.env` with:

```bash
cp .env.example .env
```

- Edit your desired parameters and set your model

- Run server with:

```bash
uv run uvicorn app.main:app --host ${APP_HOST:-127.0.0.1} --port ${APP_PORT:-9000} --reload
```

or simply run:

```bash
sh run.sh
```

and it will do the job for you!

[↑ index](#index)

---

## Interactions

Once you have the server up & running, you can interact with this simple payload:

### Healthcheck

```bash
curl http://${APP_HOST:-127.0.0.1}:${APP_PORT:-9000}
```

The response will be something like:

```json
{
  "status": "ok"
}
```

[↑ index](#index)

---

### Simple interaction

```bash
curl -X POST http://${APP_HOST:-127.0.0.1}:${APP_PORT:-9000}/chat \
-H "Content-Type: application/json" \
-d '{
  "user_id": "123",
  "message": "Hello, who are you?",
  "rag": false
}'
```

The response will be something like:

```json
{
  "answer": "Hello! I am a helpful assistant running locally. I am designed to provide information and complete tasks based on the context I am given...",
  "retrieved": []
}
```

[↑ index](#index)

---

### Stream

If you prefer **stream mode**, you need to update the call in this way:

```bash
curl -N -X POST http://${APP_HOST:-127.0.0.1}:${APP_PORT:-9000}/chat/stream \
-H "Content-Type: application/json" \
-d '{
  "user_id": "123",
  "message": "Hello, who are you?",
  "rag": false
}'
```

This mode will return several events for each token like this:

```bash
event: meta
data: {"retrieved": []}

event: token
data: {"delta": "Hello"}

event: token
data: {"delta": "I"}

event: token
data: {"delta": "m"}

...

event: done
data: {"ok": true}
```

These events will be "normalized" by UI through **SSE**.

[↑ index](#index)

---

### Upload file for RAG

```bash
curl -X POST http://${APP_HOST:-127.0.0.1}:${APP_PORT:-9000}/upload \
  -H "Content-Type: multipart/form-data" \
  -F "file=@/path/to/manual.pdf"
```

The response will be something like:

```json
{
  "doc_id": "14972363-5712-4cbc-925d-fa9964b44e02",
  "filename": "manual.pdf"
}
```

[↑ index](#index)

---

### Ask something about the uploaded document

```bash
curl -X POST http://${APP_HOST:-127.0.0.1}:${APP_PORT:-9000}/chat \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "123",
    "message": "Do a recap about the upload document and summarize main points",
    "rag": true,
    "top_k": 6,
    "context_size": 16384
  }'
```

The response will be something like:

```json
{
  "answer":"Okay, here's a recap and summary of the document \"manual.pdf\", based on the provided chunks:\n\n**Overall Summary:**\n\nThe document is a ...",
  "retrieved":[
    {
      "doc_id":"14972363-5712-4cbc-925d-fa9964b44e02",
      "chunk_id":10,
      "source_name":"manual.pdf",
      "text":"..."
    },
    {
      "doc_id":"14972363-5712-4cbc-925d-fa9964b44e02",
      "chunk_id":8,
      "source_name":"manual.pdf",
      "text":"..."
    }
  ]
}
```

[↑ index](#index)

---

### List of uploaded documents

```bash
curl http://${APP_HOST:-127.0.0.1}:${APP_PORT:-9000}/rag/docs
```

The response will be something like:

```json
{
  "documents": [
    {
      "doc_id": "14972363-5712-4cbc-925d-fa9964b44e02",
      "source_name": "manual.pdf",
      "chunks": 18
    }
  ]
}
```

[↑ index](#index)

---

### Delete an uploaded document

```bash
curl -X DELETE http://${APP_HOST:-127.0.0.1}:${APP_PORT:-9000}/rag/docs/<DOC_ID>
```

The response will be something like:

```json
{
  "ok": true,
  "deleted": true,
  "doc_id": "14972363-5712-4cbc-925d-fa9964b44e02"
}
```

[↑ index](#index)

---

### UI for debug

If you want to test the RAG server through an UI, there is a built-in ChatGPT-like UI at [this address](http://127.0.0.1:9000/ui).

[↑ index](#index)

---

### Start server over LAN

If you want to expose the server over your entire LAN, launch it with:

```bash
uv run uvicorn app.main:app --host 0.0.0.0 --port ${APP_PORT:-9000} --reload
```

---

### Debug in VSCode

To debug your Python microservice you need to:

- Install **VSCode**
- Ensure you have **Python extension** installed
- Ensure you have selected the **right interpreter with virtualenv** on VSCode
- Click on **Run and Debug** menu and **create a launch.json file**
- From dropdown, select **Python debugger** and **FastAPI**
- Change the ```.vscode/launch.json``` created in the project root with this (customizing host and port if changed):

```json
{
    "version": "0.2.0",
    "configurations": [
        {
            "name": "RAG server debug",
            "type": "debugpy",
            "request": "launch",
            "module": "uvicorn",
            "args": [
                "app.main:app",
                "--host", "0.0.0.0",
                "--port", "9000",
                "--reload"
            ],
            "envFile": "${workspaceFolder}/.env",
            "console": "integratedTerminal",
            "cwd": "${workspaceFolder}",
            "justMyCode": true
        }
    ]
}
```

- Put some breakpoint in the code, then press the **green play button**
- Call the API to debug

---

Made with ♥️ by Alessandro Orrù
