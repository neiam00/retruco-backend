# Retruco backend | [retru.co.ve](https://retru.co.ve)

The server and rules engine for Venezuelan Truco. It supports two- and
four-player matches, guests and accounts, public and private tables,
spectators, chat, voice signaling, and CPU opponents. The
[web client](https://github.com/neiam00/retruco-webapp) provides the interface.

## Getting started

Requirements: Go 1.27.4 or later, Docker with Compose, and PostgreSQL 18.

1. Copy `.env.example` to `.env`. Choose a local URL-safe password and use it in
   both `POSTGRES_PASSWORD` and `DATABASE_URL`.
2. Start PostgreSQL: `docker compose up -d db`.
3. Apply migrations: `APP_ENV=development go run ./cmd/migrate up`.
4. Start the API: `make dev`.
5. Start the frontend at `http://127.0.0.1:5173`; its development proxy forwards
   `/api` and WebSocket connections to `127.0.0.1:8080`.

The server and migration command load `.env` from the working directory only
when `APP_ENV=development` is set. Process environment variables take
precedence. Alternatively, `docker compose up --build` starts the database,
migrations, and API together. Keep database volumes when you need their data.

Login and registration require backend Turnstile keys; guests can play without
them. Voice can use direct browser connections locally; configure the optional
TURN credentials for production relay. See `.env.example` and the
[voice guide](deploy/VOICE.md).

## Checks

```sh
go test -race ./...
go vet ./...
golangci-lint run ./...
make test-wasm
```

The WASM tests require Node. PostgreSQL integration tests require a **disposable**
migrated database supplied in `DATABASE_TEST_URL`; otherwise they are skipped.

## Architecture

- `rules` contains the deterministic game engine; the host supplies shuffled
  decks and timeout choices.
- `internal/game` manages matches, persistence, deadlines, and views filtered
  for each player. CPU moves are validated by the server.
- [`ml`](ml/README.md) contains the Python training and evaluation tools, the Go
  simulator interface, and the Rust evaluator for browser CPU candidates.
- `internal/api` provides HTTP and WebSocket endpoints, sessions, origin checks,
  and voice signaling.
- `internal/store` persists users, sessions, and match snapshots in PostgreSQL.
- `cpu` contains the policy compiled to WASM for CPU-controlled seats. Run
  `make browser-engine` to build the module and its matching Go runtime together.

Run a single API instance: match ownership and WebSocket subscriptions live in
that process, while PostgreSQL provides durability across restarts. Scaling to
multiple instances requires distributed ownership and routing.

### 3D clients

Guests and registered accounts can read and save their wardrobe through
`GET /api/profile/appearance` and `POST /api/profile/appearance`. The POST
body contains an `appearance` object with the catalog IDs for `base`, `hair`,
`hat`, `glasses`, `skin`, and `shirt`. Pass the room `code` when updating an
occupied waiting seat. The server commits that seat and the profile together,
and rejects the edit if the match has already started. Snapshots include the
effective appearance for each occupied seat.

A client requests head movement with `pose=1` on its match WebSocket and
starts sending after `pose_ready`. Poses use normalized integer yaw and pitch
from −100 to 100. The server assigns the seat and coalesces transient updates.
Game state and private señas continue to use the existing per-viewer stream.
Voice participants use the voice roster's seat and user ID to animate the
speaker from the audio they receive.

Lobby SSE, game WebSockets, and voice WebSockets share a concurrent connection
budget of 1,024 per API process and 32 per visitor IP, including all tabs and both
transport versions. Saturated requests receive HTTP 429 with `Retry-After: 5`.
Capacity is released when the handler exits; the minute request-rate window does
not reset active connections. Review these limits when sizing shared-NAT usage
or changing the production file-descriptor budget.

## Deployment

Follow the [VPS deployment guide](DEPLOYMENT-VPS.md) to install or manually
upgrade a backend. Review the host paths and Compose configuration before
running the deployment script. Production Compose
reads frontend origins from `ALLOWED_ORIGINS` in the private environment file;
the backend hostname is configured with `BACKEND_HOST`.

## License

The project code is available under the [MIT License](LICENSE). Dependencies
are subject to their respective licenses.
