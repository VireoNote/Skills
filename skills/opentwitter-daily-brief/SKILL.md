---
name: opentwitter-daily-brief
description: Fetch tweets from up to 100 X users via opentwitter-mcp compatible APIs, filter the last 24 hours, summarize with an LLM, and send a daily brief to a Feishu bot webhook. Use when Codex needs repeatable social monitoring, daily intelligence reports, OpenTwitter data collection troubleshooting, or Feishu briefing delivery.
---

# OpenTwitter Daily Brief

## Overview

Run a deterministic workflow for daily social monitoring. Collect tweets for a configured account list, summarize major narratives with an LLM, and deliver the report to Feishu.

## Prepare Inputs

1. Edit `references/users.txt` and keep one account per line.
2. Use either plain handle or profile format:
`@handle - Display Name - Description`.
3. Keep exactly 100 usernames when the user asks for a top-100 workflow.
4. Configure secrets with environment variables when needed:
`OPENTWITTER_TOKEN`, `OPENAI_API_KEY`, and `FEISHU_WEBHOOK_URL`.

## Run Daily Brief Generation

Use the bundled script:

```bash
python3 scripts/daily_brief.py \
  --users-file references/users.txt \
  --hours 24 \
  --output-dir reports
```

Run from the skill directory for the default relative paths, or provide absolute paths.

## Adjust Execution Options

- Tune collection volume with `--max-results` and `--workers`.
- Enable staged fetching with `--batch-size` and `--batch-sleep-seconds`.
- Smooth request rate with `--request-delay-seconds`.
- Use automatic 429 recovery with `--rate-limit-retry-rounds` and `--rate-limit-base-wait-seconds`.
- Extend per-user pagination with `--max-pages-per-user` when cursor paging is exposed by the API.
- Force dry runs with `--dry-run` to skip Feishu sending.
- Change model settings with `--openai-model` and `--openai-base-url`.
- Switch language output with `--report-lang zh` or `--report-lang en`.
- Keep 100-account checks active via `--expected-users 100`.
- Override defaults safely by passing CLI args instead of modifying script constants.

## Inspect Outputs

- Read raw tweet data in `reports/tweets_*.json`.
- Read rendered report in `reports/daily_brief_*.md`.
- Output is optimized for readability: zero metrics are hidden, links are removed, and `重点账号` is omitted.
- Re-send a report manually by running the script with `--dry-run` disabled.

## Troubleshoot Failures

- If tweet fetching fails, confirm token validity and endpoint reachability:
`https://ai.6551.io/open/twitter_user_tweets`.
- If LLM summary fails, verify `OPENAI_API_KEY` and API base URL.
- If Feishu sending fails, verify webhook URL and bot permissions.
- If the report is too long for Feishu, rely on the saved markdown file and keep Feishu as a short headline alert.

## Resources

- `scripts/daily_brief.py`: End-to-end collector, summarizer, and Feishu sender.
- `references/users.txt`: Top-100 monitored accounts with name and description.
