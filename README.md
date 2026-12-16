# local-ai

Shared BYOK AI for the Local suite: the user's own keys, one OpenAI-compatible client for every
provider (Gemini, Groq, OpenAI, OpenRouter, the OpenCode gateways). Nothing talks to a server of
ours: there is none.

A connection is a provider preset (editable base URL) + a model fetched from the provider's own
`/models` + a secret in the OS keychain (`keyring`, v1).

Each suite app carries its own identity through [`App`]: config folder
(`<data dir>/<id>/ai-connections.json`), keychain service and the project URL in the OpenRouter
headers. Extracted from `localpdf-ai` (LocalPDF); suite apps wrap it with their identity.

## Where a key may go

- With a key, the address must be `https://` or a server on this machine; redirects are never
  followed.
- The keychain holds each key together with its **destination**: the origin (scheme, host, port)
  of the address the connection had when the key was typed (`Connection::set_key`). Before a
  request, `Connection::key` compares that origin with the connection's current address and refuses
  with a typed `KeyError` when they differ, so an `ai-connections.json` edited by hand never sends a
  key to another host. Another path on the same origin is fine.
- Keys saved before destinations were recorded, and keys copied from an old keychain service
  (`Connection::import_key`), have no destination. One is bound on first use only when the current
  address is a built-in provider preset or this machine; anywhere else the user types the key again.
