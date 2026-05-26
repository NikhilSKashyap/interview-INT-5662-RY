
## interview skill
- **interview** — AI-native interview platform.
  - `/interview <CODE>` — Start a candidate session.
  - `/submit` — Seal the active session and send the report.
  - Hiring managers use `interview dashboard` in a terminal.

When the user types `/interview <CODE>`, immediately run:
  `python -m interview.core.session start --code <CODE>`
Then show the command's stdout verbatim and wait for the candidate's next message.

When the user types `/submit`, run:
  `python -m interview.core.session seal`
  `python -m interview.core.report generate --code <CODE>`
  `python -m interview.core.transport send --code <CODE>`

While a session is active, the Codex hooks capture prompts and tool calls.
Before substantive work on each candidate turn, log your plan:
  `python -m interview.core.session log --event-type thinking --payload '{"plan":"YOUR APPROACH"}'`
