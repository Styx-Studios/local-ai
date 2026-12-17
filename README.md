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
  address is the preset of the connection's own provider, or this machine for a custom
  (OpenAI-compatible) connection; anywhere else the user types the key again. An app that imports
  keys does it once (a marker), never on every start: a key the user removed stays removed.
- "Fetch models" in the connections form never writes or removes a key
  (`Connection::key_for_models`): it uses the typed key for that request only, or, with a blank
  field, the saved key when it may go to the form's address, and otherwise no key.
- A keychain entry in a format this version does not know is refused (`KeyError::UnknownFormat`),
  never sent as a key.
- Downgrade: a build from before destinations reads the stored entry (a small JSON object) as the
  key and sends it as the bearer token to the `base_url` in the connections file, where it fails;
  typing the key again fixes it.

## Tests against a real build

Set `LOCAL_AI_TEST_DIR` to an absolute folder path (a relative one is ignored, with a warning) and every app built on this crate reads and writes
`ai-connections.json` there instead of `<data dir>/<app id>/`, and keeps keys in plain text in
`keys.json` in the same folder: the OS keychain is never opened, so the user's real connections and
keys are neither read nor changed (key migrations from an old keychain service included). Unset,
nothing changes. For tests only; an active test folder is logged once as a warning.
