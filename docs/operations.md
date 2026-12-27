# Operations and recovery

## Health and diagnostics

- `GET /health` confirms that FastAPI is responding.
- `GET /ready` checks the configured Ollama server and default model. A failed readiness check reports a service-unavailable response; it does not imply the chat-history database is damaged.
- `GET /metrics` reports request counts, status-category counts, average request duration, and SQLite storage size. It does not include prompts, responses, API keys, or request headers.
- Every API response includes `X-Request-ID`. Use this ID to correlate a client-visible failure with the privacy-safe server log.

The API listens on loopback when started with `run.sh`; the Streamlit UI remains bound to `0.0.0.0` by default for remote testing. The Docker Compose configuration publishes only the UI port. Protect any remotely reachable UI with network restrictions and an authenticated HTTPS reverse proxy.

## Back up chat history

The default database is `data/chat_history.sqlite3` (or `$CHAT_DATA_DIR/chat_history.sqlite3` when configured). For a portable backup that includes attachments, use **Download history backup** in the UI and store the resulting JSON securely. Backups contain private prompts, responses, reasoning traces when enabled, and attachments.

For an online SQLite backup that can be restored as a database file, use Python's SQLite backup API; it safely includes committed WAL content while the application is running:

```sh
python3 - <<'PY'
from datetime import datetime, timezone
from pathlib import Path
import os
import sqlite3

data_dir = Path(os.environ.get("CHAT_DATA_DIR", "data"))
source_path = data_dir / "chat_history.sqlite3"
backup_dir = data_dir / "backups"
backup_dir.mkdir(parents=True, exist_ok=True)
backup_path = backup_dir / (
    "chat_history-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + ".sqlite3"
)

with sqlite3.connect(source_path) as source, sqlite3.connect(backup_path) as backup:
    source.backup(backup)
print(f"Database backup created: {backup_path}")
PY
```

Copy the backup off the host or volume. Backing up only the main `.sqlite3` file with a plain file-copy command while the app is running is not a reliable substitute for the SQLite backup API.

## Restore

### Restore a JSON history backup

1. Open **History backup and privacy** in the Streamlit sidebar and upload the JSON backup.
2. Choose **Merge** to preserve current chats, or choose **Replace** only when you intend to delete all current chats.
3. Confirm replacement when prompted, then select **Restore backup**.
4. Reopen a few restored conversations and verify their messages and attachments.

### Restore a SQLite database backup

1. Stop the app (`Ctrl+C` for `run.sh`, or `docker compose stop` for Compose).
2. Keep a copy of the current database and its surrounding data directory before replacing anything.
3. Copy the chosen backup to `$CHAT_DATA_DIR/chat_history.sqlite3` (default: `data/chat_history.sqlite3`). For Compose, the host path is `./data/chat_history.sqlite3`.
4. Start the app and check `/health`, `/ready`, and the conversation list. Startup applies supported schema migrations; it will report an unsupported newer schema rather than overwrite it.
5. Reopen several chats and verify attachment access before treating recovery as complete.

## Periodic recovery test

At least quarterly, restore the latest backup into a separate staging directory or Compose data copy—never over the live database. Start the app against that isolated data directory, verify its health and readiness, and inspect several conversations including one with attachments. Record the backup date, restore date, and result, then remove the staging copy securely. The API backup/import and SQLite persistence paths are also covered by the automated test suite (`make test`).

## Docker Compose

Run `docker compose up --build` to start the app. Compose mounts host `./data` into `/app/data` so the history survives container replacement. On Linux, provide `LOCALMIND_UID` and `LOCALMIND_GID` matching the owner of `./data`; configure `OLLAMA_BASE_URL` if Ollama is not reachable at `http://host.docker.internal:11434`. Only Streamlit's port is published. `CHAT_API_KEY` may be set in the environment to require a key for backend API calls.
