# NEXUS for Claude

Ask Claude to transcribe a recording or analyse how people spoke, using NEXUS.

> "Get me the transcript of `C:\Recordings\standup.mp4`"
> "Analyse the audio of this client call and tell me where the conversation got tense"
> "Get the transcript and the audio analysis of this interview"

You choose the **transcript**, the **audio analysis** or both. If you don't say which, Claude asks. Video files work too,
but only their sound is used; face and body-language analysis is in the NEXUS dashboard, not here.

There are two ways to connect:

- **Hosted for the team**: add a URL in Claude and sign in with Auth0. Works in the browser and on phones; recordings
  are given as links. See [HOSTING.md](HOSTING.md).
- **On your own computer**: the steps below. Can also read files straight from your disk.

## Set up on your computer

You need Python 3.10 or newer. [ffmpeg](https://ffmpeg.org) is optional but recommended: with it, only the sound of a
video is uploaded, which is much faster.

1. **Create your API key** in the NEXUS dashboard: Settings → API Tokens. It is shown once. Don't share it; you see
   only your own recordings with it (admins see everyone's).

2. **Install** into its own environment, so it can't disturb your other Python programs. From the repository folder:

   ```
   python -m venv mcp_server/.venv
   mcp_server/.venv/Scripts/python -m pip install ./mcp_server        (Windows)
   mcp_server/.venv/bin/python -m pip install ./mcp_server            (Mac, Linux)
   ```

3. **Connect Claude Code** (terminal or VS Code), using the full path to that environment:

   ```
   claude mcp add nexus --scope user -e NEXUS_API_URL=https://your-nexus-server -e NEXUS_API_KEY=nxs_your_key -- C:/path/to/behaviour-analysis/mcp_server/.venv/Scripts/python.exe -m nexus_mcp
   ```

   **Or Claude Desktop:** Settings → Developer → Edit Config, add this, then restart the app:

   ```json
   {
     "mcpServers": {
       "nexus": {
         "command": "C:/path/to/behaviour-analysis/mcp_server/.venv/Scripts/python.exe",
         "args": ["-m", "nexus_mcp"],
         "env": {
           "NEXUS_API_URL": "https://your-nexus-server",
           "NEXUS_API_KEY": "nxs_your_key"
         }
       }
     }
   }
   ```

4. Start a new chat and ask: *"List my NEXUS recordings."*

claude.ai in the browser can't run programs on your computer. For that, use the hosted version.

## Good to know

- **Time:** a transcript or audio analysis takes a few minutes.
- **Files:** .wav .mp3 .m4a .flac .ogg .mp4 .webm, up to 2 GB. .mov, .mkv and .avi usually work if you have ffmpeg.
- **Files attached to a chat:** Claude gives you a private upload page that works once, for 30 minutes. The file goes
  straight into your NEXUS account and nothing is made public. Claude can also send the file itself if you allow your
  NEXUS address in Claude under Settings → Capabilities → network access.
- **Links:** you can give an https link instead of a file: a direct download, or a Google Drive or Dropbox file that
  anyone with the link can open.
- **YouTube, Facebook, Instagram and X links** to public videos work, for videos that are yours or that you have
  permission to use; Claude asks first. Only the audio is downloaded, unless you ask for the video too:
  the hosted version then gives you a private download link, and on your own computer it's saved in your Downloads folder. If a site refuses, or wants a login, it stops; use the file.
  On your own computer this needs two free programs: `winget install --source winget --id yt-dlp.yt-dlp` and
  `winget install --source winget --id DenoLand.Deno` (Mac: `brew install yt-dlp deno`). The hosted version has them.
- **Privacy:** the recording is deleted from the server after the analysis unless you ask to keep it. The transcript
  and results stay in NEXUS, and whatever you ask Claude to read is sent to Claude.
- **Meaning:** results are indications with a confidence, compared with each person's own normal. They don't show that
  someone is lying or what they feel.

## Development

```
cd mcp_server
python -m pip install -e ".[test]" -r ../backend/requirements.txt
python -m pytest
```

The tests call the tools through a real MCP client against the backend's own routes. They don't need a database.
