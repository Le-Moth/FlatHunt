# FlatHunt quick start (no programming needed)

FlatHunt runs free on your own computer. You need about 10 minutes the first
time: install Python, download FlatHunt, get a free Groq key, double-click.

## 1. Install Python (once)

1. Open <https://www.python.org/downloads/> and download Python 3.11 or newer.
2. **Windows:** in the first installer screen, tick **"Add python.exe to PATH"**, then click *Install Now*.
3. **Mac:** run the downloaded installer with the default options.

## 2. Download FlatHunt

1. Open <https://github.com/Le-Moth/FlatHunt>.
2. Click the green **Code** button → **Download ZIP**.
3. Unzip it anywhere, for example on your Desktop.

## 3. Get a free Groq API key (about 2 minutes)

FlatHunt reads listings with the Qwen model through Groq. Groq has a free tier:
you are on it automatically after signing up, and no credit card is needed.

1. Open <https://console.groq.com/keys> and sign in with Google, GitHub or e-mail.
2. Click **Create API Key**, type any name (for example "FlatHunt"), and confirm.
3. **Copy the key now.** It starts with `gsk_`, and Groq shows it only once.

Keep the key private, like a password. FlatHunt stores it only in the `.env`
file inside the FlatHunt folder on your computer.

## 4. Start FlatHunt

- **Windows:** double-click **`start_windows.bat`**.
  If Windows shows "Windows protected your PC", click *More info* → *Run anyway*.
- **Mac:** right-click **`start_mac_linux.sh`** → *Open With* → *Terminal*
  (or open Terminal in the folder and type `bash start_mac_linux.sh`).
- **Linux:** run `bash start_mac_linux.sh` in the folder.

The first start installs what FlatHunt needs (2–3 minutes). Then it asks for
your Groq key once: paste it and press Enter. It checks the key with Groq,
and your browser opens FlatHunt at <http://127.0.0.1:8000/>.

Keep the black window open while you use FlatHunt; close it to stop.
Next time, just double-click again: it starts in seconds.

## 5. Use it

1. **Add listings:** paste 3–6 listings, or a screenshot of each, or press *Load demo set*.
   Add each flat's address if you want commute times.
2. **Places & budget:** your monthly budget, where you go every week, and what an hour of your time is worth (0 to compare money only).
3. **Analysis:** wait while each flat is read; if one fails, press *Retry failed only*.
4. **Compare:** use the chart, the priority sliders, the table and the risk list.
   Amber cells are unknown: ask the landlord, type the real number, everything updates.

## Troubleshooting

| Problem | What to do |
|---|---|
| "Python is not installed" | Install it (step 1). On Windows, tick "Add python.exe to PATH", then start again. |
| Windows opens the Microsoft Store instead | Install Python from python.org (step 1), then start again. |
| "Groq rejected this key" | The key was mistyped or deleted. Create a new one at console.groq.com/keys and paste it. |
| "Could not reach Groq" | Check your internet connection. FlatHunt still opens; the AI analysis needs the connection. |
| Analysis says the AI service is unavailable | The free tier has per-minute limits. Wait a minute and press *Retry failed only*: finished flats are kept. |
| The browser did not open | Open <http://127.0.0.1:8000/> yourself. |
| Port busy | FlatHunt picks the next free port (8001–8010) and opens it automatically. |
| Change the key later | Open `.env` in the FlatHunt folder with Notepad and edit the `QWEN_API_KEY=` line, or delete the line and start again. |

The risk notes describe common rental practices; they are not legal advice.
