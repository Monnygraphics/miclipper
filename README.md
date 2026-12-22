# MiClipper

Turn a long video into short, captioned clips on your own computer.

Paste a YouTube, Google Drive or Dropbox link, or drop a file. MiClipper transcribes it, picks the moments worth posting, frames whoever is speaking and captions every word. Ask for 15, 20, 25 or 30 clips from one video. It is free and open source.

## Install on Windows

1. Install Python 3.12 if you do not have it: `winget install -e --id Python.Python.3.12`
2. [Download MiClipper](https://github.com/Monnygraphics/miclipper/archive/refs/heads/main.zip) and unzip it.
3. Open `start.cmd`. The first run sets everything up and takes a few minutes. If ffmpeg is missing it asks before installing it.

MiClipper opens in its own window. Close the black window to quit.

On macOS or Linux, install Python 3.10+ and ffmpeg, then run `sh start.sh`. I have only tested Windows so far.

## Add a key or use your plan

MiClipper needs an AI model to choose the clips. Press **Keys and plans** and add one of these.

| Option | Cost | Where to get it |
| --- | --- | --- |
| OpenRouter | Free models, with a daily limit | [openrouter.ai/settings/keys](https://openrouter.ai/settings/keys) |
| NVIDIA | Free developer key, rate limited | [build.nvidia.com/settings/api-keys](https://build.nvidia.com/settings/api-keys) |
| Groq | Free tier | [console.groq.com/keys](https://console.groq.com/keys) |
| Anthropic API | Paid per use | [console.anthropic.com](https://console.anthropic.com/settings/keys) |
| Claude plan | Your subscription | Install [Claude Code](https://docs.claude.com/en/docs/claude-code/setup) and sign in |
| ChatGPT plan | Your subscription | Install [Codex CLI](https://github.com/openai/codex), then `codex login` (not yet tested) |

A Groq key also makes transcription much faster. Without one, your computer transcribes with Whisper, which is slower.

Free services change their limits and models. If one stops working, pick another, or change the model name under **Advanced**.

## Video links

- **YouTube** and most video sites, through yt-dlp.
- **Google Drive** and **Dropbox**: share the file so that anyone with the link can view it. Folder links do not work.
- Large downloads show their size, and **Retry** carries on where they stopped.

Only download videos you own or have permission to use.

## Privacy

MiClipper has no account, no server of its own and no tracking. It only answers on the computer it runs on.

- Your videos and clips stay in the `data` folder on your computer.
- Keys are saved in `data/keys.json` as plain text. Do not share that folder.
- The transcript is sent to the service you choose to pick the clips. With a Groq key, the audio is also sent to Groq to be transcribed.
- Setup and first use download Python packages and speech models from the internet.

## Licence

MIT. See [LICENSE](LICENSE).
