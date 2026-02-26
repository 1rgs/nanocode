# nanocode

Minimal Claude Code alternative. Single Python file, zero dependencies, ~250 lines.

Built using Claude Code, then used to build itself.

![screenshot](screenshot.png)

## Features

- Full agentic loop with tool use
- Tools: `read`, `write`, `edit`, `glob`, `grep`, `bash`
- Conversation history
- Colored terminal output

## Usage

```bash
export ANTHROPIC_API_KEY="your-key"
python nanocode.py
```

### OpenRouter

Use [OpenRouter](https://openrouter.ai) to access any model:

```bash
export OPENROUTER_API_KEY="your-key"
python nanocode.py
```

To use a different model:

```bash
export OPENROUTER_API_KEY="your-key"
export MODEL="openai/gpt-5.2"
python nanocode.py
```

### OpenAI-compatible providers

Use any OpenAI-compatible API (DeepSeek, Groq, Together, Ollama, etc.):

```bash
# DeepSeek (default base URL)
export OPENAI_API_KEY="your-deepseek-key"
python nanocode.py
```

```bash
# Custom provider (e.g. Groq, local Ollama, etc.)
export OPENAI_API_KEY="your-key"
export OPENAI_BASE_URL="https://api.groq.com/openai"
export MODEL="llama-3.3-70b-versatile"
python nanocode.py
```

Use `/models` to list available models from the provider.

## Commands

- `/models` - List available models from provider
- `/c` - Clear conversation
- `/q` or `exit` - Quit

## Tools

| Tool | Description |
|------|-------------|
| `read` | Read file with line numbers, offset/limit |
| `write` | Write content to file |
| `edit` | Replace string in file (must be unique) |
| `glob` | Find files by pattern, sorted by mtime |
| `grep` | Search files for regex |
| `bash` | Run shell command |

## Example

```
────────────────────────────────────────
❯ what files are here?
────────────────────────────────────────

⏺ Glob(**/*.py)
  ⎿  nanocode.py

⏺ There's one Python file: nanocode.py
```

## License

MIT
