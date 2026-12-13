# Unsloth Studio Discord Bot

A Discord bot that uses your local **Unsloth Studio** instance as the LLM backend via the OpenAI-compatible `/v1/chat/completions` endpoint.

## Features

- **Streaming responses** — edits a placeholder message live as tokens arrive (configurable)
- **Per-channel conversation memory** — rolling context window per Discord channel
- **Mention or reply to chat** — `@BotName hello` or simply reply to the bot's last message
- **DM support** — responds to all messages in DMs
- **Text commands** — `!clear`, `!history`, `!help`
- **2000-char overflow handling** — long responses are split automatically
- **Startup health check** — pings `/v1/models` on boot and logs available models

## Prerequisites

1. **Unsloth Studio** running with a model loaded (Desktop app or `unsloth run`)
2. **An API key** from Unsloth Studio: Settings → API → Create (`sk-unsloth-…`)
3. **A Discord bot application** — [create one here](https://discord.com/developers/applications)
   - Go to **Bot** settings, copy the token
   - Enable **Message Content Intent** under Privileged Gateway Intents
   - Invite it: OAuth2 → URL Generator → scopes: `bot` → permissions: Send Messages, Read Message History, Embed Links → open the URL and add to your server

## Installation

```bash
cd unsloth-discord-bot
pip install -r requirements.txt
cp .env.example .env
# Edit .env with your tokens
python bot.py
```

## Configuration (`.env`)

| Variable | Default | Description |
|---|---|---|
| `DISCORD_TOKEN` | *(required)* | Discord bot token |
| `UNSLOTH_BASE_URL` | `http://localhost:8888` | Unsloth Studio endpoint |
| `UNSLOTH_API_KEY` | *(required)* | Your `sk-unsloth-…` key |
| `MODEL_ID` | *(empty = loaded model)* | Specific model ID from `/v1/models` |
| `SYSTEM_PROMPT` | built-in | System prompt for all conversations |
| `MAX_CONTEXT_MESSAGES` | `20` | Rolling context window per channel |
| `STREAMING` | `true` | Stream responses with live edits |
| `LOG_LEVEL` | `INFO` | Logging verbosity |

## Usage in Discord

| Action | How |
|---|---|
| Chat | `@BotName what's the meaning of life?` |
| Follow-up | Reply to any bot message |
| DM | Just type — no mention needed |
| Clear context | `!clear` |
| View history | `!history` |
| Help | `!help` |

## Architecture

```
Discord User
    │  @BotName hello
    ▼
bot.py (discord.py)
    │  POST /v1/chat/completions
    │  Authorization: Bearer sk-unsloth-…
    ▼
Unsloth Studio (llama-server)
    │  GGUF model inference
    ▼
Response (streamed or full)
```

Each Discord channel maintains its own rolling conversation history (last N messages). The system prompt + history are sent with every request. Responses are split at Discord's 2000-character limit.

## Troubleshooting

- **`401 Unauthorized`** — API key is wrong or revoked. Create a new one in Settings → API.
- **Connection refused** — Unsloth isn't running, or the port is different. Check the console output for the actual port.
- **Bot doesn't respond to mentions** — Make sure **Message Content Intent** is enabled in the Discord Developer Portal under Bot → Privileged Gateway Intents.
- **`stream: true` returns JSON blob** — You may be behind a Cloudflare tunnel (from `unsloth studio --secure`). Set `STREAMING=false` in `.env`.
