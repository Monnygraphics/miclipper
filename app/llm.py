"""
Who picks the clips. Either the person's own API key (kept in data/keys.json on
their PC) or a Claude / ChatGPT plan through the official command line tool they
have installed and signed in to. MiClipper never sees a plan password or token.
"""

import json
import os
import shutil
import tempfile

from . import cancel

PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "keys.json")

# name: what the window shows, the environment variable, and the default model
KEYS = {
    "openrouter": dict(label="OpenRouter", env="OPENROUTER_API_KEY", model="openrouter/free",
                       url="https://openrouter.ai/api/v1", get="https://openrouter.ai/settings/keys",
                       note="Free models available"),
    "nvidia": dict(label="NVIDIA", env="NVIDIA_API_KEY", model="nvidia/nemotron-3-ultra-550b-a55b",
                   url="https://integrate.api.nvidia.com/v1", get="https://build.nvidia.com/settings/api-keys",
                   note="Free developer key"),
    "groq": dict(label="Groq", env="GROQ_API_KEY", model="openai/gpt-oss-120b",
                 url="https://api.groq.com/openai/v1", get="https://console.groq.com/keys",
                 note="Free tier, also makes transcription much faster"),
    "anthropic": dict(label="Anthropic (Claude API)", env="ANTHROPIC_API_KEY", model="claude-sonnet-5-6",
                      url="https://api.anthropic.com/v1", get="https://console.anthropic.com/settings/keys",
                      note="Paid per use"),
}
CLIS = {
    "claude-cli": dict(label="Claude plan (Claude Code)", command="claude", signin="claude",
                       get="https://docs.claude.com/en/docs/claude-code/setup"),
    "codex-cli": dict(label="ChatGPT plan (Codex CLI)", command="codex", signin="codex login",
                      get="https://github.com/openai/codex"),
}
# "Automatic" tries these in order
ORDER = ("anthropic", "openrouter", "nvidia", "claude-cli", "codex-cli", "groq")
PICKERS = ("auto",) + ORDER


def _load():
    try:
        with open(PATH, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def save(**changes):
    data = _load()
    data.update(changes)
    os.makedirs(os.path.dirname(PATH), exist_ok=True)
    with open(PATH, "w", encoding="utf-8") as f:
        json.dump(data, f)


def _windows_env(name):
    # A server started from another app may not inherit the user's saved variables.
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
            return winreg.QueryValueEx(k, name)[0]
    except (ImportError, OSError):
        return ""


def lookup(provider):
    """(key, where it came from); ('', '') when there is none."""
    env = KEYS[provider]["env"]
    for key, source in ((_load().get(provider), "pasted here"),
                        (os.environ.get(env), "saved on this PC"),
                        (_windows_env(env), "saved on this PC")):
        if key:
            return key.strip(), source
    return "", ""


def get(provider):
    return lookup(provider)[0]


def picker():
    choice = _load().get("picker")
    return choice if choice in PICKERS else "auto"


def model_for(provider):
    return _load().get(f"{provider}_model") or KEYS[provider]["model"]


def workspace():
    """Workspace ID, needed by Anthropic keys that are not tied to one workspace."""
    return (_load().get("workspace") or os.environ.get("ANTHROPIC_WORKSPACE_ID") or "").strip()


def _headers(provider, key, workspace_id=""):
    if provider != "anthropic":
        return {"Authorization": f"Bearer {key}"}
    headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}
    if workspace_id or workspace():
        headers["anthropic-workspace-id"] = workspace_id or workspace()
    return headers


_checked = {}  # (provider, key, workspace) -> why it is refused ("" when it works)


def problem(provider, key, workspace_id=""):
    """Why the provider refuses this key, or "" if it works or cannot be checked."""
    # NVIDIA and OpenRouter list models to anyone, so OpenRouter has its own check and NVIDIA has none.
    check = {"anthropic": "/models", "groq": "/models", "openrouter": "/key"}.get(provider)
    slot = (provider, key, workspace_id or workspace())
    if key and check and slot not in _checked:
        import requests

        try:
            r = requests.get(KEYS[provider]["url"] + check, timeout=15,
                             headers=_headers(provider, key, workspace_id))
        except requests.RequestException:
            return ""
        if r.status_code in (400, 401, 403):
            try:
                _checked[slot] = r.json()["error"]["message"].replace(key, "[key]")[:240]
            except (ValueError, KeyError, TypeError):
                _checked[slot] = f"{KEYS[provider]['label']} refused this key (error {r.status_code})"
        elif r.status_code == 200:
            _checked[slot] = ""
    return _checked.get(slot, "")


def ready(name):
    """Can this picker be used right now?"""
    if name in CLIS:
        return bool(shutil.which(CLIS[name]["command"]))
    key = get(name)
    return bool(key) and not problem(name, key)


def active():
    """The picker the next job will use, or None."""
    choice = picker()
    for name in ORDER if choice == "auto" else (choice,):
        if ready(name):
            return name
    return None


def label(name):
    return (KEYS.get(name) or CLIS[name])["label"]


def chat(provider, prompt, max_tokens=8000):
    """One question to an API provider. Returns the answer text."""
    import requests

    info = KEYS[provider]
    model = model_for(provider)
    body = {"model": model, "max_tokens": max_tokens, "messages": [{"role": "user", "content": prompt}]}
    if provider == "groq":
        body = {"model": model, "temperature": 0.4, "max_completion_tokens": max_tokens,
                "reasoning_effort": "low", "messages": body["messages"]}
    if provider == "anthropic" and model == info["model"]:  # older models may refuse the setting
        body["output_config"] = {"effort": "low"}
    path = "/messages" if provider == "anthropic" else "/chat/completions"
    for attempt in range(4):
        cancel.check()
        resp = requests.post(info["url"] + path, headers=_headers(provider, get(provider)), json=body, timeout=600)
        if resp.status_code == 200:
            data = resp.json()
            try:
                if provider == "anthropic":
                    return "".join(b.get("text", "") for b in data["content"])
                return data["choices"][0]["message"]["content"] or ""
            except (KeyError, IndexError, TypeError):
                raise RuntimeError(f"{info['label']} sent no answer: {resp.text[:300]}")
        if resp.status_code in (413, 429) and attempt < 3:
            cancel.sleep(float(resp.headers.get("retry-after", 0) or 0) or 30 * (attempt + 1))
            continue
        raise RuntimeError(f"{info['label']} error {resp.status_code}: {resp.text[:300]}")


def ask_cli(name, prompt):
    """Ask through the person's own signed-in Claude Code or Codex CLI."""
    exe = shutil.which(CLIS[name]["command"])
    if not exe:
        raise RuntimeError(f"{CLIS[name]['label']} is not installed on this PC")
    # Drop a parent coding session's variables so the CLI uses its own sign-in.
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CLAUDE", "ANTHROPIC_"))}
    env["CLAUDE_CODE_EFFORT_LEVEL"] = "low"  # picking needs reading, not long thinking
    with tempfile.TemporaryDirectory() as tmp:  # an empty folder: the CLI has nothing to read or change
        answer = os.path.join(tmp, "answer.txt")
        if name == "claude-cli":
            cmd = [exe, "-p", "--model", "sonnet", "--output-format", "text",
                   "--tools", "", "--strict-mcp-config", "--setting-sources", ""]  # no tools or plugins: starts in seconds
        else:
            cmd = [exe, "exec", "--skip-git-repo-check", "--sandbox", "read-only",
                   "--output-last-message", answer, "-"]
        result = cancel.run(cmd, input=prompt, text=True, encoding="utf-8", errors="replace",
                            timeout=900, env=env, cwd=tmp)
        out = (result.stdout or "").strip()
        if os.path.isfile(answer):
            with open(answer, encoding="utf-8", errors="replace") as f:
                out = f.read().strip()
    if result.returncode != 0 or "[" not in out:
        raise RuntimeError(f"{CLIS[name]['label']}: {(result.stderr or out).strip()[-300:]}")
    return out
