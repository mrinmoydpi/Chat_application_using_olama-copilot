# Localmind — LangGraph, FastAPI, Streamlit, and Ollama

A chat application with a Streamlit UI, FastAPI backend, and LangGraph conversation workflow. The backend connects to the Ollama server at `http://140.238.231.213:3010` by default and uses `gemma4:e2b`.

## Requirements

- Python 3.10+
- An Ollama server reachable by the machine running the FastAPI backend
- The configured Ollama model installed on that server

## Start the app

Run this single command from the project folder:

```sh
./run.sh
```

The script creates `.venv` and installs dependencies on first run, then starts FastAPI and Streamlit together. Open `http://localhost:8501`. Press Ctrl+C in the terminal to stop both services. FastAPI's interactive API documentation is at `http://localhost:8000/docs`.

## Configuration

You can override the defaults before running the script:

| Variable | Default | Description |
| --- | --- | --- |
| `OLLAMA_BASE_URL` | `http://140.238.231.213:3010` | Base URL of the Ollama API |
| `OLLAMA_MODEL` | `gemma4:e2b` | Default model tag |
| `OLLAMA_TIMEOUT` | `600` | Model request timeout in seconds |
| `OLLAMA_API_TIMEOUT` | `10` | Ollama metadata and readiness request timeout in seconds |
| `CHAT_API_TIMEOUT` | `12` | Streamlit-to-backend connect/request timeout in seconds |
| `CHAT_STREAM_TIMEOUT` | `600` | Maximum wait for streamed chat responses in seconds |
| `ALLOWED_ORIGINS` | `http://localhost:8501` | Comma-separated browser origins allowed by FastAPI |
| `CHAT_DATA_DIR` | `<project directory>/data` | Directory for the SQLite history database |
| `CHAT_PERSIST_HISTORY` | `true` | Set to `false` to disable server-side chat persistence |
| `CHAT_SAVE_REASONING` | `true` | Set to `false` to prevent saving model reasoning traces |
| `CHAT_API_KEY` | unset | Optional API key required by FastAPI when configured |
| `STREAMLIT_SERVER_ADDRESS` | `0.0.0.0` | Address where Streamlit listens; set to `127.0.0.1` for local-only access |

For example:

```sh
OLLAMA_BASE_URL=http://140.238.231.213:3010 OLLAMA_MODEL=gemma4:e2b ./run.sh
```

The Streamlit app lists models available on the configured Ollama server. Completed chats are stored in `data/chat_history.sqlite3`; the database uses SQLite transactions and WAL mode for safe concurrent access. On first startup, an existing `data/chat_history.json` file is imported once and kept as a recovery copy. Deleting one chat, clearing history, or restoring with replace removes that legacy copy. Set `CHAT_DATA_DIR` to move the database directory. History is stored on the machine running FastAPI, which may be different from the browser or Streamlit host.

The sidebar lets you reopen and delete conversations, clear all history, and download or restore a JSON backup. Restore can merge conversations without overwriting existing IDs or replace all saved conversations after an explicit confirmation. Treat downloaded backups as sensitive: they can include full prompts, answers, and reasoning traces.

Saved chats can be renamed, searched by title or message text, pinned, archived, sorted, and paginated. Messages have copy controls; regenerate, edit-and-resend, retry after a failure, and stop-generation controls are available in the conversation view. Only completed responses are saved, and retry/edit replace the affected final turn rather than duplicating it.

New assistant replies display client-observed time to first model token and total response duration below the answer. These timings remain in the current Streamlit session and are not included in saved history or exports.

The sidebar lets you choose an installed Ollama model and adjust temperature, top-p, repeat penalty, model context length, and conversation-history trimming. With history persistence enabled, settings are stored per conversation with its first completed response, can be saved explicitly for an existing chat, and are restored when reopening it. Choose a built-in system-prompt profile or edit the prompt, and use prompt templates to start common tasks. The model selector displays Ollama-reported parameter size, quantization, and disk size when available. The comparison panel runs one prompt against two or three selected models without adding those comparison responses to chat history.

Conversations can be grouped into named workspaces and tagged, with sidebar filters for either. A saved conversation can be explicitly downloaded as Markdown, plain text, or JSON; JSON includes binary attachments. These are private downloads only—there are no public share links. Full-history backups also include attached files and should be treated as sensitive.

Attach up to three files to a message, with a 5 MiB per-file and 12 MiB combined limit. PNG/JPEG/WEBP images are sent to Ollama only when `/api/show` reports vision support for the selected model. TXT, Markdown, PDF (up to 200 pages), and DOCX files are extracted and searched locally; relevant excerpts are provided to the model with filename/section or page citations. Extracted document text is capped at 200,000 characters per file; scanned PDFs requiring OCR are not supported. When history is enabled, original attachments are stored in the local SQLite database with their messages and are removed when the chat is deleted. With history disabled, files are only held in the current Streamlit session and are not persisted by the backend.

Optional browser voice controls provide speech recognition and read-aloud. Recognition is handled by the browser and may use its vendor's speech service; voice audio is not uploaded to this app's API. Browser support and secure-context requirements vary, so remote access over plain HTTP may not support voice.

Reasoning traces are streamed to the UI but may be excluded from saved history with the sidebar control. This applies to future responses; previously saved traces remain until those conversations are deleted. Set `CHAT_SAVE_REASONING=false` to prohibit saving reasoning traces server-wide. Set `CHAT_PERSIST_HISTORY=false` to disable server-side storage; in this mode, the current Streamlit session still sends its in-memory messages as model context, but no history, exports, or backups are written. Disabling persistence does not erase history already on disk; use the confirmed clear-history control first if you want to remove it. The server applies a 25 MB request-body limit.

The FastAPI API key is optional for local use. To enable it, set a long, random `CHAT_API_KEY` in the environment before starting the app; requests without the matching `X-API-Key` are rejected. FastAPI also refuses requests on a non-loopback bind unless an API key is configured. `./run.sh` binds FastAPI to localhost and Streamlit to `0.0.0.0` by default so it can be reached from other machines for testing; set `STREAMLIT_SERVER_ADDRESS=127.0.0.1` for local-only access. The API key only protects FastAPI, not the Streamlit UI. Do not expose the UI publicly to untrusted users; use an authenticated HTTPS reverse proxy and appropriate network controls. Keep `ALLOWED_ORIGINS` restricted to trusted browser origins.

Models that support Ollama's reasoning mode can stream their reasoning tokens live in the expanded "Model is thinking…" status panel before the answer. When the response finishes, the panel collapses so only the answer remains visible; expand it to review the trace. The panel shows the trace provided by the model; unsupported models or server configurations may not provide one.

## Docker Compose

Docker Compose is optional. It publishes Streamlit on port 8501 on all host interfaces, keeps chat data in the host's `./data` directory, and connects to Ollama on the host at port 11434 by default. Set `OLLAMA_BASE_URL` in the environment to use a different Ollama server. On Linux, make the data directory writable by the configured container user before starting:

```sh
mkdir -p data
LOCALMIND_UID="$(id -u)" LOCALMIND_GID="$(id -g)" docker compose up --build
```

Set `CHAT_API_KEY` in the environment to protect the internal API as well; Compose passes it to both the backend and UI. The UI itself has no built-in authentication, so do not expose it publicly without an authenticated HTTPS reverse proxy and suitable network controls. See [the operations runbook](docs/operations.md) for backup and restore procedures.

## Network note

Chat prompts are sent from FastAPI to the configured Ollama server. The default `OLLAMA_BASE_URL` is a remote host, so use a trusted server or point it to your own local Ollama instance before sending sensitive content. Chat history stays on the FastAPI machine, but the Ollama server processes the prompt. Keep FastAPI bound to localhost unless you have a reason to expose it, and protect publicly reachable services with authentication, HTTPS, and appropriate network controls.
