# Qontext AI Examples

Demos and sample projects that use the [Qontext AI](https://qontext.ai) API for retrieval and knowledge grounding. Use them as reference for agents or plugging Qontext into any LLM or workflow.

## What's in this repo

### Examples

- **gemini-agent** ([`examples/gemini-agent`](examples/gemini-agent)) — ADK agent that rewrites follow-up queries and answers prompts grounded in Qontext hybrid search (`POST /v1/search/hybrid`) using the `google-genai` SDK (`gemini-2.5-flash` by default, configurable via `MODEL_NAME`).

  **Setup & Authentication (Python 3.10+):**

  ```bash
  python3 -m venv .venv && source .venv/bin/activate
  pip install -r examples/gemini-agent/requirements.txt
  ```

  Set `QONTEXT_API_KEY` directly (workspace is implicit in the API key; `vault_id` / `QONTEXT_VAULT_ID_SECRET` is no longer used), or set `GCP_PROJECT_ID` to load `QONTEXT_API_KEY_SECRET` from Google Cloud Secret Manager. Optional: `MODEL_NAME` (default `gemini-2.5-flash`), `GCP_LOCATION` (default `us-central1`), `QONTEXT_BASE_URL` (default `https://api.qontext.ai`).

### Skills

[Claude Code skills](https://docs.claude.com/en/docs/claude-code/skills) that drive Qontext through the `qontext-ai` MCP server.

- **import-repo** ([`skills/import-repo`](skills/import-repo)) — Bulk-import a local git repository (or any directory tree) into a Qontext workspace. Interactive: scans the repo, asks about scope, file-type handling, and sensitive-file treatment, then writes everything via the qontext-ai MCP. Single-use — deletes itself on a fully successful import.

  Install with [`skills.sh`](https://skills.sh):

  ```bash
  npx skills add https://github.com/qontext-ai/examples/tree/main/skills/import-repo
  ```

  Then invoke from Claude Code with something like `"import this repo to qontext: /path/to/my-repo"`.

## Resources
- [Qontext AI](https://qontext.ai)
- [Qontext Docs](https://docs.qontext.ai/get-started)
