# Hosting NEXUS for Claude

People add one URL in Claude (web, desktop or phone), sign in with Auth0, and see their own NEXUS recordings. It runs
as one more container next to the NEXUS backend and goes out with the same deployment. The sign-in works like
`keyword-research-mcp` and uses the same Auth0 tenant.

```
Claude ── HTTPS + Auth0 token ──▶ web server ──┬─ /mcp ─────────▶ mcp container ──▶ backend container
                                               └─ everything else ─────────────────▶ backend container
```

- **Auth0 decides who gets in.** This server never issues tokens. It checks each one's signature, issuer, expiry and
  that it was made for this server.
- **The email in the token decides whose recordings they see.** Someone new gets a NEXUS account on their first
  sign-in if `MCP_AUTO_CREATE_ACCOUNTS` covers their email; otherwise they must already have one.
- **Admins are treated as members here**, so they see only their own recordings through Claude.
- **The Auth0 token is never sent to NEXUS.** The two containers share a separate secret, `MCP_SERVICE_TOKEN`, over
  Docker's private network.

The container is off until you set `COMPOSE_PROFILES=mcp`, so this code can be deployed before Auth0 is ready.

## 1. Auth0

Everything from `keyword-research-mcp` is reused: the same tenant, the same people and logins, and the same application
(Client ID and secret) in Claude. Only two things are added, an API entry and an action.

1. **Create an API:** Applications → APIs → Create API, with identifier `https://analysis-be.pathtodeal.com/mcp`.
   In its settings turn on **Allow Offline Access**, or people have to sign in again whenever their token expires.

2. **Add the email to the token:** Actions → Library → create a custom action on the **Login** flow, deploy it, and
   add it to the flow:

   ```javascript
   exports.onExecutePostLogin = async (event, api) => {
     if (event.user.email_verified) {
       api.accessToken.setCustomClaim('https://analysis-be.pathtodeal.com/email', event.user.email);
     }
   };
   ```

   Keep the `email_verified` check. Without it, someone could register a colleague's address and read their recordings.

3. **Let the existing application use the new API.** Open the application whose Client ID you use for the keyword
   connector and check that `https://claude.ai/api/mcp/auth_callback` is an allowed callback URL. If the new API limits
   which applications can use it, authorise this one.

4. **Check Settings → General → Default Audience.** If it is set to the keyword API, Auth0 may issue tokens for that API
   instead, and they will be refused here with "wrong audience" in the log. Don't just clear it: the keyword connector
   may rely on it. Turn on **Resource Parameter Compatibility Profile** (Settings → Advanced) first and check both work.

5. **Check the team-only rule is in the Login flow**, if you use one. It covers every app in the tenant.

## 2. The server's `.env`

```bash
COMPOSE_PROFILES=mcp
MCP_SERVICE_TOKEN=nxm_…        # python3 -c "import secrets; print('nxm_' + secrets.token_urlsafe(48))"
MCP_OAUTH_ISSUER=https://dev-oe53okgxxpnoyjzu.us.auth0.com/   # same as keyword-research-mcp
MCP_OAUTH_AUDIENCE=https://analysis-be.pathtodeal.com/mcp
MCP_EMAIL_CLAIM=https://analysis-be.pathtodeal.com/email
MCP_REQUIRED_SCOPES=openid,profile,email
# Who gets a NEXUS account automatically: email domains and/or full addresses.
MCP_AUTO_CREATE_ACCOUNTS=pathtodeal.com,someone@gmail.com
# Optional: refuse every other email domain. Leave out if anyone signs in with Gmail or similar.
# MCP_ALLOWED_DOMAINS=pathtodeal.com
```

**Keep `MCP_AUTO_CREATE_ACCOUNTS` to people you know.** Each account can spend transcription and AI credit, and if your
Auth0 tenant allows public sign-up, the team-only rule in step 1 may be the only other thing in the way. `*` allows
anyone Auth0 lets in; leaving it empty turns this off. Removing someone from the list doesn't remove their account.

These accounts have no password. To use the dashboard as well, people choose **Forgot password** on its sign-in page.

Then run `bash deploy.sh`. It checks these settings first, and restarts the backend too, which reads the same
`MCP_SERVICE_TOKEN`.

## 3. The web server

Send two paths to the new container and leave the rest as it is. Use one of these.

**nginx**, inside the existing `server` block for `analysis-be.pathtodeal.com`:

```nginx
location ~ ^/(mcp|\.well-known/oauth-protected-resource/mcp)$ {
    proxy_pass http://127.0.0.1:8082;
    proxy_http_version 1.1;
    proxy_set_header Host $host;
    proxy_buffering off;
    proxy_read_timeout 120s;
}
```

**Caddy**, inside the existing site block, above the current `reverse_proxy`:

```
@mcp path /mcp /.well-known/oauth-protected-resource/mcp
reverse_proxy @mcp 127.0.0.1:8082 {
    flush_interval -1
}
```

If the web server is itself a container, `127.0.0.1` means that container. Put it on the same Docker network and use
`mcp:8082` instead.

Check from any computer:

```bash
# JSON naming dev-oe53okgxxpnoyjzu.us.auth0.com
curl -s https://analysis-be.pathtodeal.com/.well-known/oauth-protected-resource/mcp
# 401
curl -i -X POST https://analysis-be.pathtodeal.com/mcp -H 'Content-Type: application/json' -d '{}'
```

The site is behind Cloudflare. If these work but Claude can't connect, look in Cloudflare → Security → Events for
blocked requests to `/mcp`, and add a rule that skips bot checks for that path.

## 4. Claude

Each person: Settings → Connectors → Add custom connector → `https://analysis-be.pathtodeal.com/mcp` → Connect,
and sign in with the same Auth0 login as for the keyword connector. If you entered a Client ID and secret under
Advanced settings there, enter the same ones here. The email must match their NEXUS account. On Team and Enterprise plans an owner adds it once.

## Links to YouTube, Facebook, Instagram and X

On by default: people can give Claude a link to a public video and NEXUS fetches it. Nothing has to be set. To change
it, put any of these in `.env` and run `bash deploy.sh`:

```bash
VIDEO_SITES=youtube,facebook,instagram,x   # the sites that are allowed; leave one out to switch it off, "off" = none
YTDLP_VERSION=2026.12.6                    # the download program's version
```

- **Permission.** These sites' terms don't generally allow downloads without permission. For a transcript or audio analysis
  Claude doesn't ask, and the file is deleted afterwards. To keep a copy of the video or its sound, the person has to say
  that it's theirs or that the owner agreed. NEXUS logs who fetched which video.
- **Only the audio is fetched**, unless someone asks for the video too. Then NEXUS fetches the full video (up to 1080p and
  2 GB) and Claude gives them a private download link that works for 24 hours. The file is deleted after
  `RECORDING_RETENTION_DAYS` (3 unless you change it). One download runs at a time, up to 3 hours long. A video over 2 GB
  is fetched in a smaller size, and none is fetched when the disk has less than 6 GB free.
- **Only public videos.** Anything that needs a login, or that a site refuses, isn't fetched. NEXUS doesn't sign in or
  try to get around a check. Sites refuse servers more often than home computers, so some links that play in a browser
  won't work; people can upload the file instead.
- **When links stop working**, the site has usually changed something. Set `YTDLP_VERSION` to the newest release on
  [PyPI](https://pypi.org/project/yt-dlp/) and deploy.

After the first deploy with this, people reconnect the connector in Claude to see the new tool.

## Big files and Cloudflare

- **Uploads:** Cloudflare refuses a request over 100 MB (Free and Pro plans), so the upload page sends files in 20 MB
  pieces, up to 2 GB. An upload that has started keeps its link alive for up to 6 hours.
- **Downloads:** Cloudflare doesn't limit the size, and an interrupted download can continue where it stopped.
- **Cloudflare's terms** for Free, Pro and Business plans say video and other large files should go through one of its paid
  services, and that it may limit sites that don't. A few videos for your team is a small amount, but for regular use
  put them in storage meant for it, such as Cloudflare R2.

## Missing speech

AssemblyAI can leave out parts of fast speech, mostly Hindi. For recordings started from Claude, NEXUS looks for stretches
where someone speaks but AssemblyAI returned nothing, and asks Deepgram for those. Claude then says so and marks the lines.
This needs `DEEPGRAM_API_KEY` in `.env`; without it the transcript stays as AssemblyAI returned it.

## If something is wrong

`docker logs behaviour-analysis-mcp` says which check failed.

| What you see | Cause |
|---|---|
| Container keeps restarting | A setting in step 2 is missing. The log names it. |
| `404` on `/mcp` | The web server still sends it to the backend (step 3). |
| `421` or "Invalid Host header" | The web server isn't passing the original `Host`. |
| Endless sign-in, or 401 after signing in | The Auth0 API identifier, `MCP_OAUTH_AUDIENCE` and the URL in Claude aren't identical. |
| "Your sign-in doesn't include an email address" | The Auth0 action isn't in the Login flow, `MCP_EMAIL_CLAIM` differs from it, or the email isn't verified. |
| "No active NEXUS account for …" | Their email isn't covered by `MCP_AUTO_CREATE_ACCOUNTS` and has no NEXUS account, or the account was deactivated. |
| "NEXUS rejected the sign-in" | The backend wasn't recreated after `MCP_SERVICE_TOKEN` was set. |
| Signed out every day | Allow Offline Access is off on the Auth0 API. |
| Claude can't send an attached file itself | Claude's own computer may only reach approved sites. Add your NEXUS address under Settings → Capabilities, or use the upload page it gives you. |
| "The link opens a web page" | The file isn't shared with "anyone with the link". |

**Removing someone:** block them in Auth0. Access ends when their current token expires, so keep its lifetime short on
the API (one hour is typical). Deactivating their NEXUS account cuts them off at once.

**Turning it off:** remove `COMPOSE_PROFILES=mcp` and run `docker rm -f behaviour-analysis-mcp`.
