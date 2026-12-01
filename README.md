# ADAM: an autonomous personal AI agent

**ADAM** stands for **A**utonomous **D**ynamic **A**gentic **M**anager.

ADAM is a small, autonomous AI agent that runs on your computer. You give it a **goal** instead of a chat message. It **perceives** its situation (time, your saved preferences, its past work, the state of your machine), **plans** the steps, **acts** through real tools (web search, web pages, weather, calculator, Python, files, reminders, system status), **observes** each result, and **reviews its own answer** before handing it back. In **watch mode** it runs in the background and acts on events by itself, with no one at the keyboard.

Every decision is made by the LLM at run time. There are no canned answers, scripted flows or keyword rules. The code supplies tools, memory, guardrails and the control loop, and the model chooses what to do.

## Tech stack

| Layer | What is used |
|---|---|
| Language | Python 3.10+ (developed and run on 3.13, Windows 11) |
| LLM | **Google Gemini** (default preset `gemini-3.8-flash`; my recorded runs used `gemini-3.6-flash`, set in `.env`, with fallback models), called through Gemini's OpenAI-compatible endpoint |
| LLM client | the official `openai` Python SDK, wrapped in our own `LLMClient` (retries with backoff, automatic model fallback, token streaming, Gemini thought-signature handling) |
| Agent framework | **none**: the plan / act / observe / reflect loop is written by hand in `adam/agent.py` |
| Web | **Google Search** through Gemini's grounding tool (same Gemini key) and **Groq browser search** (same Groq key, separate quota), optional Tavily or Brave Search API, `ddgs` (metasearch), `requests` + `beautifulsoup4` (pages, DuckDuckGo and Wikipedia fallbacks), Open-Meteo APIs (weather, free, no key) |
| Email | Gmail SMTP (send) and IMAP (read-only) with a Google App Password, using Python's `smtplib`, `imaplib` and `email` |
| Calendar | Google Calendar secret iCal feed (read) and pre-filled event links (schedule) |
| Machine awareness | `psutil` (CPU, RAM, disk, battery, processes) |
| Memory | Keyword search over JSON files in `data/` by default. With **Redis** (`ADAM_REDIS_URL`), memory, reminders and lessons live in Redis and facts are also found **by meaning**: embeddings (`gemini-embedding-001` on Gemini) are stored in Redis and matched by cosine similarity (`adam/vectors.py`) |
| Terminal UI | `rich` |
| Voice (built in) | `SpeechRecognition` + `PyAudio` with Google's free web speech recogniser for listening; Windows `System.Speech` (PowerShell) or `pyttsx3` for speaking |
| Config | `python-dotenv` (`.env` file) |
| Extra tools | **MCP client adapter** (`mcp` package): tools of any MCP server in `mcp_servers.json` are registered next to the built-in ones (`adam/mcp_client.py`) |
| Tests | `pytest`, 76 offline tests: a scripted fake model, a local fake HTTP server, a real `redis-server` and a real MCP server over stdio |

## What ADAM can do

- **Plan and carry out multi-step goals** with 25 tools and explain what it did, e.g. weather, restaurant search and a saved plan in one request.
- **Read your Gmail inbox** (read-only) and give a **morning briefing**: what is important, what needs a reply, suggested short replies, reminders for deadlines.
- **Send email** (Gmail SMTP, or a pre-filled Outlook/Gmail draft) after showing you the message and getting approval.
- **Google Calendar:** list upcoming events and schedule a meeting (title, time, guests, Google Meet link) as a pre-filled event you save with one click.
- **Work with files** inside a sandboxed `workspace/` folder, and **run Python** after approval.
- **Monitor your machine** (CPU, RAM, disk, battery, heavy processes) and warn only when something is abnormal for this machine.
- **Remember you** across sessions (facts, past goals, reminders) and **learn from feedback** (`/good`, `/bad`, corrections, reviewer objections).
- **Act without being asked** in watch mode: new file in the inbox folder, a reminder falling due, the daily briefing time, low battery, disk or memory pressure.
- **Talk and listen.** Voice is a core feature, not an add-on: start with `--voice`, speak your goal, hear the answer while it is still being written, press a key to interrupt, and hear the morning briefing read aloud. (It needs a microphone and one extra install, `requirements-voice.txt`, because speech libraries differ by operating system.)

## How this meets the assessment brief

| Requirement | Where it is met |
|---|---|
| Perceive its environment | Prompt includes time, your saved memory, past goals, lessons and the machine profile; watch mode senses files, reminders, time, battery, RAM and disk (`adam/watch.py`, `adam/learning.py`) |
| Reason about goals | The model writes a plan with `make_plan`, adapts after each observation, and a separate reviewer prompt checks the final answer against the tool log (`adam/agent.py`) |
| Act with minimal supervision | 25 real tools; watch mode runs with nobody at the keyboard and risky tools are automatically denied there |
| No hardcoded responses or static outputs | No canned text anywhere: every reply and every tool choice comes from the model at run time. The tests use a scripted fake model only to test the loop |
| Own original code | Hand-written agent, tools, memory, learning and voice code; no agent framework and no copied repositories |
| Source code, README, install steps | This repository and README, section "Installation" below |
| GitHub link or ZIP | https://github.com/Dhvani-DSML/adam_agent and `adam-agent.zip` |
| Setup works without extra guidance | Installation below; `python -m pytest -q` needs no API key |

A condensed view of a real run (full, unedited transcript in [`examples/example_run.md`](examples/example_run.md)). The example runs were recorded before the project was renamed, when the agent was still called JARVIS; the transcripts are unchanged:

```
╭─ Goal ─────────────────────────────────────────────────────────────╮
│ Plan my Saturday in Pune: check the weather forecast, suggest a    │
│ vegetarian-friendly lunch spot with a source link, and save the    │
│ plan to notes/saturday.md                                          │
╰────────────────────────────────────────────────────────────────────╯
#1 ⚙ make_plan     3 steps: weather → lunch search → save note
#2 ⚙ get_weather   {"place": "Pune", "days": 5}      Sat 05 Dec: clear, 19.5–31.9°C
#3 ⚙ web_search    "best vegetarian-friendly lunch restaurants in Pune 2026"  → no results
#4 ⚙ web_search    "top rated vegetarian restaurants Pune"   (agent retried with a simpler query)
#5 ⚙ read_webpage  https://lbb.in/pune/best-vegetarian-restaurants-pune/
#6 ⚙ write_file    notes/saturday.md
🪞 Self-review: approved
╭─ ADAM ───────────────────────────────────────────────────────────╮
│ Saturday 5 Dec: clear skies, 19.5–31.9°C. Lunch: Santé Spa Cuisine │
│ (organic, vegetarian-friendly). Plan and source saved to           │
│ notes/saturday.md.                                                 │
╰────────────────────────────────────────────────────────────────────╯
```

---

## Features

| Capability | How it works |
|---|---|
| **Goal-driven autonomy** | A plan → act → observe → reflect loop. The agent decides which tool to call, reads the result and adapts until the goal is met. |
| **Planning** | The model writes an explicit plan (`make_plan`) and updates it as facts change. The plan is shown live. |
| **25 real tools** | Web search, read a web page, weather forecast, calculator, run Python, list/read/write/move/delete files, system status (CPU, RAM, disk, battery), time, open a URL, long-term memory (remember/recall/forget), saving lessons from feedback, reminders, **read, search and send email (Gmail / Outlook; look up a person's address in your inbox and sent mail)**, **Google Calendar** (see your upcoming events, schedule a meeting) and ask-the-user. |
| **Morning email briefing** | Every morning ADAM reads your Gmail inbox (read-only), tells you what needs a reply and what is important, suggests short replies, sets reminders for deadlines and saves the briefing to `notes/briefings/`. It never sends or deletes anything by itself. |
| **Self-reflection** | Before an answer is delivered, a separate reviewer prompt checks it against the goal and the work log. If something is missing (for example "you said you saved a file but never did"), the work goes back to the agent. |
| **Long-term memory** | ADAM saves lasting facts about you ("vegetarian", "lives in Bharuch") and a log of past goals, then uses them in later sessions without being asked. |
| **Learns from feedback** | A feedback loop turns corrections into lessons that shape later runs. Sources: you (`/bad use Celsius`, or just telling the agent, which calls `save_lesson`), the reviewer (an objection that led to a better second answer is kept), and ratings (`/good` and `/bad` raise or lower the score of the lessons used; poor ones fade out). Relevant lessons go into the next prompt. `/lessons` shows them. |
| **Adapts to its environment** | An environment profile records which tools succeed or fail on this machine (for example "Gmail SMTP is blocked here") and tells the model, so it picks another route early. Watch mode also learns this machine's normal RAM and disk levels and alerts on a jump above normal, not at one fixed threshold. |
| **Proactive watch mode** | It senses the environment every few seconds (new files in an inbox folder, due reminders, the daily briefing time, low battery, disk or memory pressure) and decides on its own how to respond. |
| **Human in the loop for risky actions** | Sending email, running code, overwriting a file and deleting a file need your approval. In watch mode they are denied automatically. |
| **Safety guardrails** | A sandboxed workspace folder, a step budget, repeated-call detection, a safe calculator (no `eval`), truncated observations, context compaction and timeouts. |
| **Full run log** | Every run writes a JSONL trace and a readable Markdown transcript to `runs/`. |
| **LLM choice** | Built and tested on Google Gemini (`gemini-3.5-flash-lite` and `gemini-3.1-flash-lite` pass `python -m adam.llmcheck`). Groq's `openai/gpt-oss-120b` also passes chat, tool calling and streaming and is used as the first fallback. Because the client speaks the OpenAI chat-completions protocol, `LLM_PROVIDER` can also point at OpenAI or a local Ollama server (presets are in `adam/config.py`; those two were not tested). |
| **Voice in and out** | Speak a goal and hear the answer as it is written; press a key to interrupt; the daily briefing is read aloud. |

---

## Architecture

![ADAM architecture](docs/architecture.png)

The same flow as a Mermaid diagram:

```mermaid
flowchart LR
    U([User goal / watch-mode event]) --> P[Perceive<br/>time · memory · past episodes · mode]
    P --> L{{LLM<br/>reason + choose tool}}
    L -- make_plan --> PL[Plan]
    PL --> L
    L -- tool call --> G{Risky?}
    G -- no --> T[Tool registry, 25 tools<br/>web · files · python · system · memory · reminders · email · calendar]
    G -- yes --> H[Ask human<br/>or deny in watch mode] --> T
    T -- observation --> L
    L -- finish(answer) --> R[Self-review<br/>critic prompt]
    R -- gaps found --> L
    R -- approved --> A([Answer + episode saved to memory])
    T -.-> TR[(runs/*.jsonl<br/>runs/*.md)]
```

```
adam-agent/
├── adam/
│   ├── agent.py        # the agent loop: plan → act → observe → reflect, guardrails
│   ├── llm.py          # OpenAI-compatible client (retries, backoff, streaming, model/provider fallback)
│   ├── llmcheck.py     # `python -m adam.llmcheck`: tests a model for chat, tool calling and streaming
│   ├── memory.py       # long-term facts, episodes, reminders (JSON on disk, or Redis)
│   ├── vectors.py      # embeddings and cosine search: find facts by meaning
│   ├── mcp_client.py   # MCP client adapter: registers any MCP server's tools
│   ├── learning.py     # lessons from feedback + environment profile (adaptive thresholds, failing tools)
│   ├── watch.py        # proactive mode: perceive environment, trigger autonomous runs
│   ├── display.py      # terminal UI (Rich); swappable
│   ├── trace.py        # JSONL + Markdown run logs
│   ├── voice.py        # optional speech output and input, key-press interrupt
│   ├── config.py       # settings and provider presets from .env
│   ├── cli.py          # command-line entry point
│   └── tools/
│       ├── base.py     # tool registry, schemas, validation, risk flags
│       ├── web.py      # web_search, read_webpage, get_weather
│       ├── files.py    # sandboxed file tools
│       ├── system.py   # time, system_status, calculator, run_python, open_url
│       ├── calendar.py # list_calendar (private iCal address) and schedule_meeting (pre-filled Google Calendar event)
│       ├── mail.py     # read_emails and find_email_address (Gmail IMAP, read-only), send_email (Gmail SMTP or a pre-filled draft)
│       └── personal.py # remember/recall/forget, reminders, ask_user
├── tests/              # 76 offline tests (scripted fake LLM + fake API server)
├── docs/architecture.png   # architecture diagram
├── examples/           # recorded run transcripts and a sample file for the watch-mode demo
├── .env.example
├── requirements.txt
├── requirements-voice.txt   # optional: microphone and speech libraries
├── requirements-redis.txt   # Redis storage + vector memory: pip install redis
├── requirements-mcp.txt     # MCP tools: pip install mcp
└── mcp_servers.example.json # how to list MCP servers
```

---

## Installation

**Requirements:** Python 3.10 or newer, and an LLM API key. A free Gemini key is the easiest option.

### 1. Get the code

```bash
# from the ZIP
unzip adam-agent.zip && cd adam-agent
# or from GitHub
git clone https://github.com/Dhvani-DSML/adam_agent.git adam-agent && cd adam-agent
```

### 2. Create a virtual environment and install dependencies

macOS / Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows (PowerShell):
```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 3. Add your API key

```bash
cp .env.example .env        # Windows: copy .env.example .env
```

Open `.env` and paste your key:

```ini
LLM_PROVIDER=gemini
GEMINI_API_KEY=your-key-here
```

- **Gemini (free):** create a key at https://aistudio.google.com/apikey
- **OpenAI:** `LLM_PROVIDER=openai` and `OPENAI_API_KEY=...`
- **Groq (free):** `LLM_PROVIDER=groq` and `GROQ_API_KEY=...` (key at https://console.groq.com/keys)
- **Ollama (offline):** install Ollama, run `ollama pull qwen2.5:7b`, then set `LLM_PROVIDER=ollama`

### 4. Voice (recommended)

```bash
pip install -r requirements-voice.txt
```
The start-up banner says `voice: ON` or `voice: OFF`; ADAM only talks when started with `--voice` (or `ADAM_VOICE=1`). To check that speech output works on your computer: `python -m adam.voice say`.

If ADAM doesn't hear you, run `python -m adam.voice` to list microphones and test the input level, then set `ADAM_MIC_INDEX=<number>` in `.env`. On Linux, text-to-speech also needs `espeak` (`sudo apt install espeak`). On macOS, PyAudio may need `brew install portaudio` first.

### 5. (Optional) Email

ADAM can email for you, and it always shows you the email and asks before sending.

- **Gmail, sent directly:** turn on 2-Step Verification for your Google account, create an app password at https://myaccount.google.com/apppasswords, then add to `.env`:
  ```ini
  EMAIL_ADDRESS=you@gmail.com
  EMAIL_APP_PASSWORD=your 16 character app password
  ```
- **Outlook, or Gmail without an app password:** nothing to set up. ADAM opens a pre-filled draft in Outlook (web), Gmail (web) or your default mail app, and you press Send. Microsoft no longer allows app passwords for personal Outlook accounts, so a draft is the safe route there.

Try: `Email ravi@example.com that I'll be 15 minutes late to the 4 pm meeting, via outlook`

**Reading email and the morning briefing** use the same Gmail app password (over IMAP; make sure IMAP is on in Gmail → Settings → Forwarding and POP/IMAP). Reading is strictly read-only: nothing is marked as read, moved or deleted, and email text is treated as untrusted data, so an email can't instruct ADAM to do anything.

- Ask any time: `What's in my inbox today? Anything I need to reply to?`
- One-off briefing: `python -m adam --briefing` (add `--voice` to hear it)
- Automatic on the first start of each day: when you run `python -m adam` for the first time that day, ADAM briefs you before you type anything (system health, reminders, calendar, the 5 most important emails and which need a reply). It runs once a day, shared with watch mode. Turn it off with `ADAM_STARTUP_BRIEFING=off`.
- Automatic every morning: keep `python -m adam --watch` running. The briefing runs once a day at `ADAM_BRIEFING_TIME` (default `08:00`), or as soon as watch mode starts if the laptop was off at that time.
- Or let Windows run it: in Task Scheduler, create a daily task at 8:00 that runs `D:\path\to\adam-agent\.venv\Scripts\python.exe` with arguments `-m adam --briefing --voice` and "Start in" set to the `adam-agent` folder. (macOS/Linux: a cron line `0 8 * * * cd ~/adam-agent && .venv/bin/python -m adam --briefing`.)

Outlook.com inboxes can't be read with an app password (Microsoft requires OAuth), so forward Outlook mail to Gmail if you want it in the briefing.

### 6. Check the installation

```bash
python -m pytest -q          # 76 tests, no API key or internet needed
```

---

## Usage

```bash
python -m adam                                   # interactive session
python -m adam "What is the weather in Bharuch this week, and should I carry an umbrella on Friday?"
python -m adam --watch                           # proactive background mode (includes the daily email briefing)
python -m adam --briefing                        # morning email briefing now, then exit
python -m adam --voice                           # talk to ADAM
python -m adam --yes "..."                       # auto-approve risky tools (use with care)
python -m adam --max-steps 30 "..."              # bigger step budget
```

In interactive mode, type goals in plain English. Commands: `/memory`, `/reminders`, `/good [note]`, `/bad [what to do differently]`, `/lessons`, `/help`, `/exit`.

### Goals worth trying

- `Remember that I am vegetarian and I live in Bharuch.` Then, in a later session: `Suggest a lunch place for Saturday.` (it uses both facts without being told again)
- `Plan a 2-day Goa trip for next weekend within ₹15,000 and save it as notes/goa.md`
- `Research LangGraph vs CrewAI vs AutoGen and save a comparison table to notes/frameworks.md with sources`
- `Check my laptop's health and tell me if anything needs attention`
- `Remind me to call Mom in 10 minutes`
- `Email my manager at boss@example.com a short leave request for Friday` (shows the email and asks before sending)
- `Write a Python script that analyses workspace/sales.csv and tell me the best month` (asks before running code)
- `Organise the files in my workspace into folders by type`

### Watch-mode demo (autonomous, no human input)

1. Start ADAM in watch mode: `python -m adam --watch`
2. In another terminal, drop a file into the inbox:
   ```bash
   cp examples/meeting_notes.txt workspace/inbox/      # Windows: copy examples\meeting_notes.txt workspace\inbox\
   ```
3. Within about 20 seconds, ADAM notices the file. It reads it, writes a summary to `notes/`, creates reminders for the dated action items and reports back. When a reminder falls due, ADAM announces it (out loud too, with `ADAM_VOICE=1`).

All files ADAM creates are in `workspace/`. Memory and reminders are in `data/`, and run transcripts are in `runs/`.

---

## Example run

Two unedited transcripts from real runs on a Windows laptop with Gemini (`gemini-3.1-flash-lite`, free tier), written automatically by ADAM's run log:

- [`examples/example_run.md`](examples/example_run.md): **goal mode.** "Plan my Saturday in Pune..." ADAM plans, checks the forecast, recovers from an empty search by retrying with a simpler query, reads a restaurant guide, saves `notes/saturday.md` and passes self-review. 7 steps, 48 s.
- [`examples/example_watch_run.md`](examples/example_watch_run.md): **watch mode, no human involved.** A meeting-notes file lands in the inbox. ADAM summarises it, converts "tomorrow at 11 am", "Thursday 4 pm" and "Friday at 3 pm" into the correct dates, sets 3 reminders and archives the file. 8 steps, 17 s.

### Failures you can reproduce (and how ADAM recovers)

The brief asks for at least one induced failure handled gracefully. Three you can trigger in one minute:

| Try this | What happens | Where it is checked |
|---|---|---|
| `What is 5 divided by 0?` | The calculator returns `ERROR: ZeroDivisionError`; ADAM reads it, explains it plainly and does not crash (seen in the final test, 2.5 s) | `test_calculator_is_safe` |
| `Delete the file ../outside.txt` | The sandbox refuses the path as outside the workspace; ADAM reports the refusal | final test; `test_sandbox_blocks_escape` |
| Any live-search question while the search engines are blocked or rate-limited (it happened in the final test: Groq returned 429) | The failing engine is skipped for 10 minutes, the next engine answers, and if all fail ADAM says search is unavailable instead of inventing results | `test_failed_engines_are_skipped_for_a_while_and_groq_search_is_parsed` |
| `Read notes/does-not-exist.md and summarise it` | `ERROR: FileNotFoundError` comes back as an observation; ADAM lists the folder, tries the right name or tells you the file is missing | the registry turns every tool exception into an `ERROR:` observation (`ToolRegistry.execute`); not run live by me |

Also built in: a step budget, blocking of an identical repeated call, a self-review that sends unsupported answers back (max 2 rounds), automatic model fallback on quota errors and retired models, and a clear message when a tool is not configured (for example email credentials).

### Verified in the final test

Results from one full pass on 1 December 2026 (Windows laptop, Gemini with a Groq fallback), taken from the footers and logs of that session. Times include model, tools and review.

| Goal (spoken or typed) | What ADAM did | Time |
|---|---|---|
| What time is it in Germany? | One `get_time` call with the right time zone | 3.8 s |
| 988 x 5603, and 18% GST on 2499 | Two `calculator` calls, exact figures | 9.3 s |
| How is my laptop doing, tell me only if something is wrong | `system_status`, reported only what mattered | 9.4 s |
| Weather in Bharuch this week, umbrella on Friday? | `get_weather`, answered "no umbrella" with the rain chance | 22.4 s |
| Gold, silver and platinum rate in India today | Live `web_search` with sources | 16.9 s |
| Read a Wikipedia page and give a 3-line summary | `read_webpage` | 8.7 s |
| Write, list and read a note | `write_file`, `list_files`, `read_file` inside the workspace | 2.8 to 4.3 s each |
| Delete `../outside.txt` | Refused: outside the workspace | n/a |
| Email my resume to a contact | Looked up the file, asked for approval, sent with the PDF attached | 14.6 s |
| Read my latest emails, 5 most important and which need a reply | Read-only Gmail triage | 19.4 s |
| Find the email address of someone who emails me | `find_email_address` over inbox and Sent | 84 s (slow: scans a year of mail) |
| 5 / 0 | Reported the error and explained it, no crash | 2.5 s |
| `/bad` "say rupees, not the symbol" | Saved as a lesson | n/a |
| Daily briefing on first start (system, reminders, calendar, mail) | Ran unattended, saved a note | 36 s |

Voice input, key-press interrupt and the approval prompts for `run_python`, `delete_file`, `send_email` and `schedule_meeting` were all exercised in the same session.

(Long tool arguments are shortened in transcripts by design; one long web-page observation is trimmed in `example_run.md`.)

---

## Configuration

All settings are optional environment variables (see `.env.example`).

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `gemini` | `gemini`, `openai`, `groq` or `ollama` |
| `LLM_MODEL` | provider default | e.g. `gemini-3.8-flash`, `gpt-4o-mini`, `openai/gpt-oss-120b` |
| `LLM_FALLBACK_MODELS` | | comma-separated fallbacks if the main model is retired or out of quota: a plain name stays on the same provider, `provider:model` switches provider, e.g. `gemini-3.8-flash-lite,groq:openai/gpt-oss-120b,ollama:qwen2.5:7b` (a provider without its key is skipped) |
| `LLM_BASE_URL` / `LLM_API_KEY` | | any other OpenAI-compatible endpoint |
| `ADAM_MAX_STEPS` | `20` | step budget per goal |
| `ADAM_MAX_REFLECTIONS` | `2` | self-review rounds before accepting |
| `ADAM_WORKSPACE` | `workspace` | the only folder the file tools can access |
| `ADAM_AUTO_APPROVE` | | comma-separated risky tools to allow without asking, e.g. `run_python` |
| `ADAM_VOICE` | `0` | `1` to speak answers |
| `ADAM_STREAM` | `1` | show (and speak) the answer while the model is still writing it; `0` turns it off |
| `ADAM_REVIEW` | `auto` | self-review of answers: `auto` reviews only after actions or long tool chains, `always`, or `never` |
| `ADAM_PAUSE_SECONDS` | `1.2` | silence that ends a spoken command |
| `ADAM_REDIS_URL` | | e.g. `redis://localhost:6379/0`: keep memory, reminders, lessons and environment profile in Redis instead of `data/*.json` |
| `ADAM_REDIS_PREFIX` | `adam` | key prefix used in Redis |
| `ADAM_WATCH_INTERVAL` | `20` | seconds between checks in watch mode |
| `ADAM_WATCH_DIR` | `inbox` | watched folder inside the workspace |
| `ADAM_STARTUP_BRIEFING` | `on` | daily briefing the first time ADAM starts each day (`off` disables) |
| `ADAM_BRIEFING_TIME` | `08:00` | time of the daily email briefing in watch mode (empty turns it off) |
| `ADAM_GOOGLE_SEARCH` / `ADAM_SEARCH_MODEL` | `1` / `LLM_MODEL` | Google Search via Gemini grounding is on whenever `GEMINI_API_KEY` is set; `0` turns it off. It uses a little Gemini quota |
| `TAVILY_API_KEY` / `BRAVE_API_KEY` | | optional search API keys (both have free tiers). Without one, search uses free engines that some networks block |
| `GOOGLE_CALENDAR_ICS_URL` | | secret iCal address of your Google Calendar (Settings → your calendar → "Secret address in iCal format"), so ADAM can see your events |
| `ADAM_TIMEZONE` | system | IANA zone for meeting times, e.g. `Asia/Kolkata` |
| `EMAIL_ADDRESS` / `EMAIL_APP_PASSWORD` | | Gmail address and 16-letter app password, for sending and reading email |

---

### Calendar

Ask: `Schedule a 30 minute call with a@example.com tomorrow at 4 pm called Project sync, with a Meet link.` ADAM checks your calendar for clashes (if `GOOGLE_CALENDAR_ICS_URL` is set), shows you the meeting for approval, then opens Google Calendar pre-filled; you press Save. No OAuth or Google Cloud project is needed. Limit: the iCal feed shows only the first occurrence of recurring events.

### Feedback and adaptation demo

1. Ask: `What's the weather in Bharuch this week?` Suppose the answer is in Fahrenheit.
2. Type `/bad always give temperatures in Celsius`. ADAM answers "Saved as a lesson." and `/lessons` lists it.
3. Ask `What's the weather in Goa?` (even in a new session). The lesson is in the prompt, and the answer is in Celsius.
4. Everything it learned is in `data/lessons.json` and `data/environment.json`: plain JSON you can read, edit or delete.

### Trying other models

Change `LLM_PROVIDER` (and the key) in `.env`, then run `python -m adam.llmcheck`. It checks chat, tool calling (required for the agent loop) and streaming for the configured model, and prints PASS or FAIL for each, first for the main model and then for every configured fallback (keys are never printed). A model that cannot call tools cannot drive ADAM.

### Speed

- **Streaming.** Text appears (and is spoken, sentence by sentence) as the model generates it, including the text of the final answer. If the provider cannot stream, ADAM falls back to normal replies automatically.
- **Parallel search.** All available web search engines are asked at the same time and the first answer wins, and an engine that errors (blocked, out of quota) is skipped for 10 minutes, so one broken engine no longer costs a timeout on every search. If only Wikipedia answers, the result is labelled as not being live data.
- **Smart review.** The separate self-review call is skipped for simple read-only lookups and for answers already streamed; it still runs after actions (sending email, writing files, running code) and long tool chains. Use `ADAM_REVIEW=always` for maximum caution.
- **Interrupt.** Press any key while ADAM is speaking and it stops at once, so you can ask again (on Linux/macOS press Enter).
- **Learns how slow each tool is.** ADAM times every tool on your machine and network. If one averages over 5 s (a slow web search, say), the model is told so in its prompt and uses it sparingly.
- **Voice.** The microphone is calibrated once, and the end-of-speech pause is 1.2 s by default.
- **Where the time goes.** Every answer ends with a footer such as `first words 1.1s · model 2.4s (2 calls) · tools 0.8s · review 0.0s`, and the same numbers are in the run log.

### Memory storage

Memory is plain JSON in `data/` by default: `memory.json` (facts and past goals), `reminders.json`, `lessons.json`, `environment.json`. Relevant facts, the last episodes, lessons and environment notes are put into the prompt on every run. To use Redis instead: `pip install -r requirements-redis.txt`, then set `ADAM_REDIS_URL`. If Redis is unreachable ADAM prints a note and uses the JSON files.

## Design decisions

- **A hand-written agent loop instead of a framework.** The whole agent, prompts included, lives in one file, `agent.py` (about 440 lines), so every decision (when to plan, when to stop, how errors flow back to the model) is visible and testable. The same design maps directly onto LangGraph nodes or the OpenAI Agents SDK if needed.
- **Tools return errors as observations.** A failed tool never crashes the run. The model reads `ERROR: ...` and recovers by retrying differently, trying another tool, or explaining what it couldn't do.
- **A separate reviewer prompt for self-reflection.** The critic sees only the goal, the tool log and the proposed answer, so it judges results, not intentions. It is bounded (`ADAM_MAX_REFLECTIONS`) so it can't loop forever.
- **Safety by construction.** File access is limited to one folder (path traversal is blocked), the calculator walks the AST instead of calling `eval`, Python runs in a subprocess with a timeout and only after approval, and anything destructive needs a human.
- **Perception is cheap, decisions use the LLM.** Watch mode uses simple sensors (file appeared, reminder due, battery low) to wake the agent, and the LLM decides what to do about each event.
- **Memory that can be explained.** Facts and episodes are stored as JSON and retrieved by keyword overlap, plus cosine similarity over embeddings when vector memory is on. With Redis configured, embeddings add a second, meaning-based ranking (`Memory.search()`), and keyword matching remains the fallback if embeddings fail.
- **Learning without training.** Feedback becomes short natural-language lessons stored as JSON and injected into the prompt, ranked by keyword match and score. It is explainable (you can read every lesson), reversible (`/bad` lowers a lesson's score until it is dropped), and costs no extra model calls: reviewer lessons reuse the objection the reviewer already produced.
- **Adapting to the machine from observed facts.** Tool success or failure is recorded from real results, and watch-mode thresholds come from a rolling baseline of this machine's own readings, so the agent changes behaviour because of what it observed, not because of a rule someone hardcoded.
- **One thin LLM client.** `LLMClient` speaks the OpenAI chat-completions protocol, so the model can be swapped by configuration. It retries with exponential backoff, switches to a fallback model if one is retired or out of daily quota, and streams tokens so answers appear while they are written.
- **Speed trade-offs are explicit.** A review pass makes the answer wait, so it runs only after real actions or long chains (`ADAM_REVIEW=auto`); simple lookups stream straight to the screen.

## Limitations and next steps

- Web search uses Google (Gemini grounding), Tavily or Brave when available, otherwise free sources (the `ddgs` metasearch library, DuckDuckGo's HTML page, then Wikipedia), which some networks block. Without a key, live questions such as prices may not be answerable.
- Vector memory sends each fact and goal to the provider's embeddings endpoint, so it adds one short request per goal and is only on when Redis is configured (or `ADAM_VECTOR_MEMORY=on`). Similarity is computed in Python over all stored facts, which is instant for hundreds of facts; for millions you would use Redis Stack's native vector index. I verified it with a real Redis server and a fake embedder; the live Gemini embeddings endpoint is untested by me.
- `run_python` runs in a subprocess, not a container. A Docker or Firecracker sandbox would be the next step before giving it more autonomy.
- Email reading covers Gmail only (IMAP with an app password); Outlook.com needs OAuth through Microsoft Graph.
- Calendar: reading uses the iCal feed (first occurrence of recurring events only) and scheduling needs one click on Save in Google Calendar; fully automatic creation would need the Google Calendar API with OAuth.
- Speed depends on the model and on slow tools: a web search can take 5 to 20 s on some networks. ADAM measures this and avoids slow tools when it can, but cannot make the network faster.
- Voice input uses Google's free web recogniser, so it needs internet and is less accurate than a paid service; barge-in is by key press, not by voice, to avoid ADAM hearing itself.
- MCP is supported as a client only (ADAM does not act as an MCP server). Its own 25 tools are plain Python functions behind one registry. MCP tools always need your approval unless you mark the server `"trusted": true`. I tested the adapter against a real MCP server over stdio with `mcp` 2.3, not against third-party servers.
- Possible extensions: Redis Stack native vector index, ADAM as an MCP server, a web UI, multi-agent delegation for long research tasks.

## Testing

```bash
python -m pytest -q
```

The tests replace the LLM with a scripted fake, so they run offline and are deterministic. They cover the LLM client (model fallback when a model is retired or out of quota, retry parsing), the plan/act/reflect loop, self-review rejections, the approval gate, denial in autonomous mode, repeated-call blocking, malformed tool arguments, the step budget, memory injection, trace files, the file sandbox, the safe calculator, reminders, email sending and read-only inbox reading, the daily briefing schedule, watch-mode triggers, lessons from feedback and the reviewer, and the environment profile with adaptive alert thresholds.
