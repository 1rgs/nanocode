#!/usr/bin/env python3
"""nanocode - minimal claude code alternative"""

import glob as globlib, json, os, re, subprocess, urllib.request

# --- Provider detection ---
PROVIDER = os.environ.get("NANOCODE_PROVIDER", "").lower()
OPENROUTER_KEY = os.environ.get("OPENROUTER_API_KEY")
OPENAI_KEY = os.environ.get("OPENAI_API_KEY")
OPENAI_BASE = os.environ.get("OPENAI_BASE_URL", "https://api.deepseek.com").rstrip("/")


# Explicit provider via NANOCODE_PROVIDER, otherwise auto-detect from available keys
def _detect_provider():
    if PROVIDER in ("openrouter", "or"):
        return "openrouter"
    if PROVIDER in ("openai", "deepseek", "groq", "together", "ollama"):
        return "openai"
    if PROVIDER in ("anthropic", "claude"):
        return "anthropic"
    # Auto-detect: first key found wins
    if OPENROUTER_KEY:
        return "openrouter"
    if OPENAI_KEY:
        return "openai"
    return "anthropic"


_provider = _detect_provider()

if _provider == "openrouter":
    API_URL = "https://openrouter.ai/api/v1/messages"
    API_FORMAT = "anthropic"
    API_KEY = OPENROUTER_KEY or ""
    DEFAULT_MODEL = "anthropic/claude-opus-4.5"
    PROVIDER_NAME = "OpenRouter"
elif _provider == "openai":
    API_URL = OPENAI_BASE + (
        "/chat/completions" if OPENAI_BASE.endswith("/v1") else "/v1/chat/completions"
    )
    API_FORMAT = "openai"
    API_KEY = OPENAI_KEY or ""
    DEFAULT_MODEL = "deepseek-chat"
    PROVIDER_NAME = "OpenAI-compat"
else:
    API_URL = "https://api.anthropic.com/v1/messages"
    API_FORMAT = "anthropic"
    API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
    DEFAULT_MODEL = "claude-opus-4-5"
    PROVIDER_NAME = "Anthropic"

MODEL = os.environ.get("MODEL", DEFAULT_MODEL)

# ANSI colors
RESET, BOLD, DIM = "\033[0m", "\033[1m", "\033[2m"
BLUE, CYAN, GREEN, YELLOW, RED = (
    "\033[34m",
    "\033[36m",
    "\033[32m",
    "\033[33m",
    "\033[31m",
)


# --- Tool implementations ---


def read(args):
    lines = open(args["path"]).readlines()
    offset = args.get("offset", 0)
    limit = args.get("limit", len(lines))
    selected = lines[offset : offset + limit]
    return "".join(f"{offset + idx + 1:4}| {line}" for idx, line in enumerate(selected))


def write(args):
    with open(args["path"], "w") as f:
        f.write(args["content"])
    return "ok"


def edit(args):
    text = open(args["path"]).read()
    old, new = args["old"], args["new"]
    if old not in text:
        return "error: old_string not found"
    count = text.count(old)
    if not args.get("all") and count > 1:
        return f"error: old_string appears {count} times, must be unique (use all=true)"
    replacement = (
        text.replace(old, new) if args.get("all") else text.replace(old, new, 1)
    )
    with open(args["path"], "w") as f:
        f.write(replacement)
    return "ok"


def glob(args):
    pattern = (args.get("path", ".") + "/" + args["pat"]).replace("//", "/")
    files = globlib.glob(pattern, recursive=True)
    files = sorted(
        files,
        key=lambda f: os.path.getmtime(f) if os.path.isfile(f) else 0,
        reverse=True,
    )
    return "\n".join(files) or "none"


def grep(args):
    pattern = re.compile(args["pat"])
    hits = []
    for filepath in globlib.glob(args.get("path", ".") + "/**", recursive=True):
        try:
            for line_num, line in enumerate(open(filepath), 1):
                if pattern.search(line):
                    hits.append(f"{filepath}:{line_num}:{line.rstrip()}")
        except Exception:
            pass
    return "\n".join(hits[:50]) or "none"


def bash(args):
    proc = subprocess.Popen(
        args["cmd"],
        shell=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    output_lines = []
    try:
        while True:
            line = proc.stdout.readline()
            if not line and proc.poll() is not None:
                break
            if line:
                print(f"  {DIM}│ {line.rstrip()}{RESET}", flush=True)
                output_lines.append(line)
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
        output_lines.append("\n(timed out after 30s)")
    return "".join(output_lines).strip() or "(empty)"


# --- Tool definitions: (description, schema, function) ---

TOOLS = {
    "read": (
        "Read file with line numbers (file path, not directory)",
        {"path": "string", "offset": "number?", "limit": "number?"},
        read,
    ),
    "write": (
        "Write content to file",
        {"path": "string", "content": "string"},
        write,
    ),
    "edit": (
        "Replace old with new in file (old must be unique unless all=true)",
        {"path": "string", "old": "string", "new": "string", "all": "boolean?"},
        edit,
    ),
    "glob": (
        "Find files by pattern, sorted by mtime",
        {"pat": "string", "path": "string?"},
        glob,
    ),
    "grep": (
        "Search files for regex pattern",
        {"pat": "string", "path": "string?"},
        grep,
    ),
    "bash": (
        "Run shell command",
        {"cmd": "string"},
        bash,
    ),
}


def run_tool(name, args):
    try:
        return TOOLS[name][2](args)
    except Exception as err:
        return f"error: {err}"


def make_schema():
    result = []
    for name, (description, params, _fn) in TOOLS.items():
        properties = {}
        required = []
        for param_name, param_type in params.items():
            is_optional = param_type.endswith("?")
            base_type = param_type.rstrip("?")
            properties[param_name] = {
                "type": "integer" if base_type == "number" else base_type
            }
            if not is_optional:
                required.append(param_name)
        result.append(
            {
                "name": name,
                "description": description,
                "input_schema": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                },
            }
        )
    return result


def make_openai_schema():
    """Convert tools to OpenAI function-calling format."""
    result = []
    for name, (description, params, _fn) in TOOLS.items():
        properties = {}
        required = []
        for param_name, param_type in params.items():
            is_optional = param_type.endswith("?")
            base_type = param_type.rstrip("?")
            properties[param_name] = {
                "type": "integer" if base_type == "number" else base_type
            }
            if not is_optional:
                required.append(param_name)
        result.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": description,
                    "parameters": {
                        "type": "object",
                        "properties": properties,
                        "required": required,
                    },
                },
            }
        )
    return result


def to_openai_messages(messages, system_prompt):
    """Convert Anthropic-style messages to OpenAI format."""
    oai_messages = [{"role": "system", "content": system_prompt}]
    for msg in messages:
        role = msg["role"]
        content = msg["content"]

        if isinstance(content, str):
            oai_messages.append({"role": role, "content": content})
        elif isinstance(content, list):
            # Assistant message with tool_use blocks
            if role == "assistant":
                text_parts = [b["text"] for b in content if b.get("type") == "text"]
                tool_calls = []
                for b in content:
                    if b.get("type") == "tool_use":
                        tool_calls.append(
                            {
                                "id": b["id"],
                                "type": "function",
                                "function": {
                                    "name": b["name"],
                                    "arguments": json.dumps(b["input"]),
                                },
                            }
                        )
                m = {"role": "assistant", "content": "\n".join(text_parts) or None}
                if tool_calls:
                    m["tool_calls"] = tool_calls
                oai_messages.append(m)

            # User message with tool_result blocks
            elif role == "user":
                for b in content:
                    if b.get("type") == "tool_result":
                        oai_messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": b["tool_use_id"],
                                "content": b["content"],
                            }
                        )
    return oai_messages


def from_openai_response(data):
    """Convert OpenAI response to Anthropic-style content blocks."""
    choice = data["choices"][0]
    msg = choice["message"]
    content_blocks = []

    if msg.get("content"):
        content_blocks.append({"type": "text", "text": msg["content"]})

    for tc in msg.get("tool_calls") or []:
        content_blocks.append(
            {
                "type": "tool_use",
                "id": tc["id"],
                "name": tc["function"]["name"],
                "input": json.loads(tc["function"]["arguments"]),
            }
        )

    return {"content": content_blocks}


def call_api(messages, system_prompt):
    if API_FORMAT == "openai":
        body = {
            "model": MODEL,
            "max_tokens": 8192,
            "messages": to_openai_messages(messages, system_prompt),
            "tools": make_openai_schema(),
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {API_KEY}",
        }
    else:
        body = {
            "model": MODEL,
            "max_tokens": 8192,
            "system": system_prompt,
            "messages": messages,
            "tools": make_schema(),
        }
        headers = {
            "Content-Type": "application/json",
            "anthropic-version": "2023-06-01",
            **(
                {"Authorization": f"Bearer {API_KEY}"}
                if _provider == "openrouter"
                else {"x-api-key": API_KEY}
            ),
        }

    request = urllib.request.Request(
        API_URL, data=json.dumps(body).encode(), headers=headers
    )
    response = urllib.request.urlopen(request)
    data = json.loads(response.read())

    if API_FORMAT == "openai":
        return from_openai_response(data)
    return data


def separator():
    return f"{DIM}{'─' * min(os.get_terminal_size().columns, 80)}{RESET}"


def render_markdown(text):
    return re.sub(r"\*\*(.+?)\*\*", f"{BOLD}\\1{RESET}", text)


def list_models():
    """Query the provider's /v1/models endpoint and list available models."""
    if _provider == "anthropic":
        print(f"  {DIM}Model listing not supported for Anthropic direct API.{RESET}")
        print(
            f"  {DIM}See: https://docs.anthropic.com/en/docs/about-claude/models{RESET}"
        )
        return
    if _provider == "openrouter":
        models_url = "https://openrouter.ai/api/v1/models"
    else:
        models_url = OPENAI_BASE + (
            "/models" if OPENAI_BASE.endswith("/v1") else "/v1/models"
        )
    auth_header = {"Authorization": f"Bearer {API_KEY}"}

    try:
        req = urllib.request.Request(models_url, headers=auth_header)
        resp = urllib.request.urlopen(req)
        data = json.loads(resp.read())
        models = sorted(m["id"] for m in data.get("data", []))
        print(f"\n{BOLD}Available models ({len(models)}):{RESET}")
        for m in models:
            marker = f" {GREEN}◀ current{RESET}" if m == MODEL else ""
            print(f"  {m}{marker}")
        print(f"\n{DIM}Set MODEL=<id> to use a different model.{RESET}")
    except Exception as err:
        print(f"{RED}⏺ Failed to list models: {err}{RESET}")


def main():
    print(
        f"{BOLD}nanocode{RESET} | {DIM}{MODEL} ({PROVIDER_NAME}) | {os.getcwd()}{RESET}\n"
    )
    messages = []
    system_prompt = f"Concise coding assistant. cwd: {os.getcwd()}"

    while True:
        try:
            print(separator())
            user_input = input(f"{BOLD}{BLUE}❯{RESET} ").strip()
            print(separator())
            if not user_input:
                continue
            if user_input in ("/q", "exit"):
                break
            if user_input == "/c":
                messages = []
                print(f"{GREEN}⏺ Cleared conversation{RESET}")
                continue
            if user_input == "/models":
                list_models()
                continue

            messages.append({"role": "user", "content": user_input})

            # agentic loop: keep calling API until no more tool calls
            while True:
                response = call_api(messages, system_prompt)
                content_blocks = response.get("content", [])
                tool_results = []

                for block in content_blocks:
                    if block["type"] == "text":
                        print(f"\n{CYAN}⏺{RESET} {render_markdown(block['text'])}")

                    if block["type"] == "tool_use":
                        tool_name = block["name"]
                        tool_args = block["input"]
                        arg_preview = str(list(tool_args.values())[0])[:50]
                        print(
                            f"\n{GREEN}⏺ {tool_name.capitalize()}{RESET}({DIM}{arg_preview}{RESET})"
                        )

                        result = run_tool(tool_name, tool_args)
                        result_lines = result.split("\n")
                        preview = result_lines[0][:60]
                        if len(result_lines) > 1:
                            preview += f" ... +{len(result_lines) - 1} lines"
                        elif len(result_lines[0]) > 60:
                            preview += "..."
                        print(f"  {DIM}⎿  {preview}{RESET}")

                        tool_results.append(
                            {
                                "type": "tool_result",
                                "tool_use_id": block["id"],
                                "content": result,
                            }
                        )

                messages.append({"role": "assistant", "content": content_blocks})

                if not tool_results:
                    break
                messages.append({"role": "user", "content": tool_results})

            print()

        except (KeyboardInterrupt, EOFError):
            break
        except Exception as err:
            print(f"{RED}⏺ Error: {err}{RESET}")


if __name__ == "__main__":
    main()
